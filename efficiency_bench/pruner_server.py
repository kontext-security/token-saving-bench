"""Serve the pinned SWE-Pruner model to the swe-pruner hook arms from the VM host.

One process per arm VM; run-arm.py starts it before the arm and stops it after.
Task containers reach it at 172.30.0.1 only. POST /prune takes the authors'
request fields (query, code, threshold, always_keep_first_frags,
chunk_overlap_tokens) and returns their response fields plus timing. At most
`concurrency` requests run the model; the rest wait up to `max_wait_seconds`,
then get 503. Every request is logged to JSONL by size, hash, latency and kept
ratio, never by its text. The model loads once, from local pinned files only.
"""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid


SOURCE = Path(__file__).resolve().parents[1]
VENDOR = SOURCE / 'methods/vendor/swe-pruner'
HOST, PORT = '172.30.0.1', 8790
URL = 'http://%s:%d' % (HOST, PORT)
MAX_BODY = 8 * 1024 * 1024


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def pins():
    return json.loads((VENDOR / 'SOURCE.json').read_text())


def verify_model(model_dir):
    """Check every pinned weight/tokenizer file and the vendored base config."""
    source, model_dir = pins(), Path(model_dir)
    for name, pin in source['weights']['files'].items():
        path = model_dir / name
        if not path.is_file() or path.stat().st_size != pin['size'] or sha_file(path) != pin['sha256']:
            raise RuntimeError('Pruner model file differs from its pin: %s' % path)
    base = source['base_config']
    if sha_file(VENDOR / base['path']) != base['sha256']:
        raise RuntimeError('Vendored base config differs from its pin')
    return {'source': source['repository'] + '@' + source['commit'],
            'weights': source['weights']['repository'] + '@' + source['weights']['revision'],
            'weights_sha256': source['weights']['files']['model.safetensors']['sha256'],
            'base_config': base['repository'] + '@' + base['revision'], 'model_dir': str(model_dir)}


def vendored():
    spec = importlib.util.spec_from_file_location('swe_pruner_infer', VENDOR / 'swe_pruner_infer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pruner(model_dir, precision='fp32', pad=False, device='cpu', threads=0, attn='sdpa'):
    """Verify pins, then load the vendored model once with Hub access disabled."""
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    info = verify_model(model_dir)
    import torch
    import transformers
    if threads:
        torch.set_num_threads(threads)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pruner = vendored().load(model_dir, VENDOR / pins()['base_config']['path'], precision=precision,
                             pad=pad, device=device, attn=attn)
    info.update(precision=precision, pad=pad, device=device, attn=attn, threads=torch.get_num_threads(),
                torch=torch.__version__, transformers=transformers.__version__,
                python=sys.version.split()[0])
    return pruner, info


def parse_request(body):
    """The authors' PruneRequest fields; include_token_scores=false trims the reply."""
    request = json.loads(body.decode('utf-8'))
    if not isinstance(request, dict) or not isinstance(request.get('query'), str) \
            or not request['query'].strip() or not isinstance(request.get('code'), str):
        raise ValueError('query (non-empty) and code must be strings')
    threshold = request.get('threshold', 0.5)
    overlap = request.get('chunk_overlap_tokens', 50)
    keep_first = request.get('always_keep_first_frags', False)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be a number in [0, 1]')
    if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap <= 1024:
        raise ValueError('chunk_overlap_tokens must be an integer in [0, 1024]')
    if not isinstance(keep_first, bool):
        raise ValueError('always_keep_first_frags must be a boolean')
    return ({'query': request['query'], 'code': request['code'], 'threshold': float(threshold),
             'always_keep_first_frags': keep_first, 'chunk_overlap_tokens': overlap},
            request.get('include_token_scores', True) is not False)


class PrunerServer:
    def __init__(self, pruner, log_path, info=None, bind=HOST, port=PORT, concurrency=1, max_wait_seconds=300):
        if concurrency < 1 or max_wait_seconds <= 0:
            raise ValueError('Pruner concurrency and queue wait must be positive')
        self.pruner, self.info = pruner, dict(info or {})
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.slots = threading.BoundedSemaphore(concurrency)
        self.concurrency, self.max_wait_seconds = concurrency, max_wait_seconds
        self.lock = threading.Lock()
        self.counts = {'served': 0, 'pruner_errors': 0, 'failed': 0, 'rejected': 0, 'waiting': 0, 'running': 0}
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass  # Request text never reaches the journal.

            def do_GET(self):
                if self.path == '/health':
                    server.reply(self, 200, server.health())
                else:
                    server.reply(self, 404, {'error_msg': 'Not found'})

            def do_POST(self):
                size = int(self.headers.get('Content-Length') or 0)
                if self.path != '/prune':
                    server.reply(self, 404, {'error_msg': 'Not found'})
                elif not 0 < size <= MAX_BODY:
                    server.reply(self, 413, {'error_msg': 'Request body must be 1 byte to 8 MiB'})
                else:
                    server.reply(self, *server.prune(self.rfile.read(size), self.client_address[0]))

        self.httpd = ThreadingHTTPServer((bind, port), Handler)
        self.httpd.daemon_threads = True
        self.url = 'http://%s:%s' % self.httpd.server_address[:2]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def health(self):
        with self.lock:
            counts = dict(self.counts)
        return {'status': 'healthy', 'model_loaded': self.pruner is not None, **self.info,
                'concurrency': self.concurrency, 'max_wait_seconds': self.max_wait_seconds, **counts}

    def log(self, entry):
        line = (json.dumps(entry, sort_keys=True) + '\n').encode()
        with self.lock, open(self.log_path, 'ab') as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    def count(self, **changes):
        with self.lock:
            for key, change in changes.items():
                self.counts[key] += change

    def prune(self, body, client):
        started = time.monotonic()
        entry = {'at': time.time(), 'id': uuid.uuid4().hex, 'client': client, 'body_bytes': len(body)}
        try:
            request, token_scores = parse_request(body)
        except (ValueError, UnicodeDecodeError) as error:
            entry.update(status=400, error=str(error))
            self.log(entry)
            return 400, {'error_msg': str(error)}
        query, code = request['query'], request['code']
        entry.update(query_chars=len(query), query_sha256=hashlib.sha256(query.encode()).hexdigest(),
                     code_chars=len(code), code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                     code_lines=len(code.splitlines()), threshold=request['threshold'])
        self.count(waiting=1)
        acquired = self.slots.acquire(timeout=self.max_wait_seconds)
        self.count(waiting=-1, running=1 if acquired else 0, rejected=0 if acquired else 1)
        admitted = time.monotonic()
        entry['queue_ms'] = (admitted - started) * 1000
        if not acquired:
            entry.update(status=503, error='queue wait exceeded %ss' % self.max_wait_seconds)
            self.log(entry)
            return 503, {'error_msg': 'Pruner busy: queue wait exceeded %ss' % self.max_wait_seconds}
        failure = None
        try:
            response = dict(self.pruner.prune(request))
        except Exception as error:  # A model failure is reported to the hook, which fails open.
            failure = '%s: %s' % (type(error).__name__, error)
        finally:
            self.slots.release()
            self.count(running=-1)
        finished = time.monotonic()
        entry.update(infer_ms=(finished - admitted) * 1000, total_ms=(finished - started) * 1000)
        if failure:
            self.count(failed=1)
            entry.update(status=500, error=failure)
            self.log(entry)
            return 500, {'error_msg': failure}
        response.pop('line_scores', None)
        if not token_scores:
            response['token_scores'] = []
        origin, left = response.get('origin_token_cnt'), response.get('left_token_cnt')
        entry.update(status=200, origin_tokens=origin, left_tokens=left,
                     model_input_tokens=response.get('model_input_token_cnt'),
                     kept_ratio=left / origin if origin else None, kept_lines=len(response.get('kept_frags') or []),
                     pruned_chars=len(response.get('pruned_code') or ''), chunks=response.get('chunks'),
                     score=response.get('score'), error=response.get('error_msg'))
        self.count(served=1, pruner_errors=1 if response.get('error_msg') else 0)
        self.log(entry)
        response.update(request_id=entry['id'], queue_ms=entry['queue_ms'], infer_ms=entry['infer_ms'],
                        server_ms=entry['total_ms'])
        return 200, response

    @staticmethod
    def reply(handler, status, body):
        data = json.dumps(body).encode()
        try:
            handler.send_response(status)
            handler.send_header('Content-Type', 'application/json')
            handler.send_header('Content-Length', str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The hook timed out; its own audit records that.

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def health(url, timeout=5):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url.rstrip('/') + '/health', timeout=timeout) as response:
        return json.loads(response.read())


def launch(python, model_dir, log_dir, threads=8, concurrency=1, bind=HOST, port=PORT, timeout=900):
    """Start the server for one arm on this VM and wait until healthy: (process, health)."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    argv = [str(python), '-m', 'efficiency_bench.pruner_server', '--model', str(model_dir), '--bind', bind,
            '--port', str(port), '--threads', str(threads), '--concurrency', str(concurrency),
            '--log', str(log_dir / 'requests.jsonl')]
    with open(log_dir / 'server.log', 'ab') as log:
        process = subprocess.Popen(argv, cwd=str(SOURCE), stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('Pruner server exited during startup (%s); see %s'
                               % (process.returncode, log_dir / 'server.log'))
        try:
            return process, health('http://%s:%d' % (bind, port))
        except (OSError, ValueError):
            time.sleep(2)
    stop(process)
    raise RuntimeError('Pruner server did not become healthy within %ss' % timeout)


class Relay:
    """Forward the containers' pruner address to a pruner server on another VM (e.g. a GPU)."""

    def __init__(self, target_host, target_port, bind=HOST, port=PORT):
        self.target = (target_host, target_port)
        self.listener = socket.create_server((bind, port), reuse_port=False)
        self.listener.settimeout(1)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        while not self.closed.is_set():
            try:
                client, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self.connect, args=(client,), daemon=True).start()

    def connect(self, client):
        try:
            upstream = socket.create_connection(self.target, timeout=10)
        except OSError:
            client.close()
            return
        with client, upstream:
            upstream.settimeout(None)
            outbound = threading.Thread(target=self.pump, args=(client, upstream), daemon=True)
            outbound.start()
            self.pump(upstream, client)
            outbound.join()

    @staticmethod
    def pump(source, sink):
        try:
            while True:
                data = source.recv(65536)
                if not data:
                    break
                sink.sendall(data)
        except OSError:
            pass
        finally:
            for s in (source, sink):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def close(self):
        self.closed.set()
        self.listener.close()
        self.thread.join(timeout=5)


def stop(process, timeout=30):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    return process.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', required=True, type=Path, help='local pinned code-pruner directory')
    parser.add_argument('--log', required=True, type=Path, help='request JSONL (append)')
    parser.add_argument('--bind', default=HOST)
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--threads', type=int, default=0, help='torch intra-op threads; 0 keeps the torch default')
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--max-wait-seconds', type=float, default=300)
    parser.add_argument('--precision', choices=('fp32', 'bf16', 'upstream'), default='fp32')
    parser.add_argument('--pad', action='store_true', help='pad every chunk to 8192 tokens as the authors do')
    parser.add_argument('--device', default='cpu', help='cpu, cuda or auto')
    parser.add_argument('--attn', default='sdpa', choices=('sdpa', 'eager'))
    args = parser.parse_args(argv)
    pruner, info = load_pruner(args.model, args.precision, args.pad, args.device, args.threads, args.attn)
    server = PrunerServer(pruner, args.log, info, args.bind, args.port, args.concurrency, args.max_wait_seconds)
    print(json.dumps({'listening': server.url, **info}), flush=True)
    stopping = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stopping.set())
    while not stopping.wait(1):
        pass
    server.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
