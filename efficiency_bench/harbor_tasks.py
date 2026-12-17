"""Harbor-format tasks from the non-coding sources (AA-LCR, DABstep, SpreadsheetBench Verified).

Harbor's adapters (harbor-framework/harbor `adapters/`) generate these tasks in the Terminal-Bench 2 layout
that the harness already grades: `environment/Dockerfile`, `instruction.md`, `solution/solve.sh`,
`tests/test.sh` writing `/logs/verifier/reward.txt`, and `task.toml` limits. scripts/prepare-noncoding.py
generates them from pinned revisions; suites/candidates/noncoding-v1.json lists the candidates.

AA-LCR's verifier asks an OpenAI judge (gpt-5-mini, the official AA-LCR equality prompt). Its key never enters a
container: the grader gets a placeholder key and the address of a JudgeRelay on the controller, which admits only
the task's fixed judge model, adds the real key and books every call in the ledger (receipts under
`grader/judge/`, where compare.py already counts grading calls).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .artifacts import save
from .providers import GPT5_MINI, request_upper, usage_cost


HARBOR_SOURCES = ('aa-lcr', 'dabstep', 'spreadsheetbench-verified')
# Sources whose grade is the task's own /tests/test.sh and /logs/verifier/reward.txt.
NATIVE_VERIFIER_SOURCES = ('terminal-bench',) + HARBOR_SOURCES
NONCODING_SOURCES = HARBOR_SOURCES
JUDGE_MODELS = (GPT5_MINI,)
JUDGE_KEY_FILE = os.environ.get('EFFICIENCY_JUDGE_KEY_FILE', '/opt/efficiency-secrets/openai.key')
JUDGE_UPSTREAM = 'https://api.openai.com'
JUDGE_PLACEHOLDER_KEY = 'controller-placeholder'
JUDGE_OWNER_LIMIT_USD = 2.0  # configs/profiles.json max_usd_per_ticket_grading
MAX_BODY = 1024 * 1024


def task_config(task_dir):
    import tomllib
    return tomllib.loads((Path(task_dir) / 'task.toml').read_text())


def memory_mb(environment, default=2048):
    """task.toml memory: `memory_mb = 4096` (Terminal-Bench, AA-LCR) or `memory = "4G"` (DABstep)."""
    if 'memory_mb' in environment:
        return int(environment['memory_mb'])
    value = environment.get('memory')
    if value is None:
        return default
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([KMGT]?)i?B?\s*', str(value), re.IGNORECASE)
    if not match:
        raise ValueError('Unreadable task memory: %r' % value)
    scale = {'': 1 / (1024 * 1024), 'K': 1 / 1024, 'M': 1, 'G': 1024, 'T': 1024 * 1024}[match.group(2).upper()]
    return int(float(match.group(1)) * scale)


def agent_seconds(task, task_dir, default):
    """The agent's wall-clock limit: Terminal-Bench keeps the suite's 900 s; Harbor sources use their own
    task.toml `[agent] timeout_sec` (AA-LCR 3600, DABstep 1800, SpreadsheetBench 600)."""
    if task['source'] == 'terminal-bench':
        return 900
    if task['source'] in HARBOR_SOURCES:
        return int(float(task_config(task_dir)['agent']['timeout_sec']))
    return default


def verifier_environment(task_dir, relay=None):
    """task.toml `[verifier.env]` for `docker exec`, with host references resolved to the relay.

    Harbor fills `${OPENAI_API_KEY}` and `${OPENAI_BASE_URL}` from the host. Here the key is a placeholder and the
    base URL is the controller's JudgeRelay; literal values (MODEL_NAME) pass through unchanged and must name the
    relay's model. Any other host reference is refused rather than guessed."""
    declared = (task_config(task_dir).get('verifier') or {}).get('env') or {}
    if not declared:
        return {}
    if relay is None:
        raise RuntimeError('This verifier calls a judge; grade it through a JudgeRelay')
    resolved = {}
    for name, value in declared.items():
        value = str(value)
        if value == '${OPENAI_API_KEY}':
            resolved[name] = JUDGE_PLACEHOLDER_KEY
        elif value == '${OPENAI_BASE_URL}':
            resolved[name] = relay.url + '/v1'
        elif '${' in value:
            raise RuntimeError('Unsupported verifier host variable in ' + name)
        else:
            resolved[name] = value
    if resolved.get('MODEL_NAME', relay.model) != relay.model:
        raise RuntimeError('Verifier judge model differs from the fixed judge')
    return resolved


def bridge_gateway():
    """The host's address on Docker's default bridge, where grader containers run."""
    out = subprocess.run(['docker', 'network', 'inspect', 'bridge', '--format',
                          '{{range .IPAM.Config}}{{.Gateway}} {{end}}'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60).stdout.decode()
    addresses = [a for a in out.split() if re.fullmatch(r'\d+\.\d+\.\d+\.\d+', a)]
    if not addresses:
        raise RuntimeError('Docker bridge gateway not found')
    return addresses[0]


class JudgeRelay:
    """One grade's OpenAI Responses relay on the controller; the real key stays here.

    Admits POST /v1/responses for the fixed judge model only (no streaming), reserves an upper bound in the
    ledger before forwarding, settles each call from the native usage, and writes request, response and receipt
    files (`call-NNNN.*`). A failed call keeps its whole reservation, like providers.Provider."""

    def __init__(self, ledger, owner, log_dir, model=GPT5_MINI, key_file=None, bind=None,
                 upstream=JUDGE_UPSTREAM, owner_limit=JUDGE_OWNER_LIMIT_USD, timeout=180):
        if model not in JUDGE_MODELS:
            raise ValueError('Not an admitted judge model: ' + str(model))
        if ledger is None or not owner:
            raise ValueError('A judge relay books every call; ledger and owner are required')
        self.model, self.ledger, self.owner, self.owner_limit = model, ledger, owner, owner_limit
        self.log_dir, self.upstream, self.timeout = Path(log_dir), upstream.rstrip('/'), timeout
        self.key_file = key_file or JUDGE_KEY_FILE
        self.sequence = 0
        self.lock = threading.Lock()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                status, body = relay.handle(self.path, self.headers.get('Content-Length'), self.rfile)
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.send_response(404)
                self.send_header('Content-Length', '0')
                self.end_headers()

        self.server = ThreadingHTTPServer((bind or bridge_gateway(), 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://%s:%s' % self.server.server_address

    def _refuse(self, status, reason):
        return status, json.dumps({'error': {'message': reason, 'type': 'judge_relay'}}).encode()

    def handle(self, path, length, stream):
        if path.split('?')[0].rstrip('/') != '/v1/responses':
            return self._refuse(404, 'Only /v1/responses is relayed')
        try:
            size = int(length or 0)
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BODY:
            return self._refuse(413, 'Request body missing or too large')
        raw = stream.read(size)
        try:
            request = json.loads(raw)
        except ValueError:
            return self._refuse(400, 'Request body is not JSON')
        if not isinstance(request, dict) or request.get('model') != self.model or request.get('stream'):
            return self._refuse(403, 'Only non-streaming %s requests are relayed' % self.model)
        with self.lock:
            self.sequence += 1
            path = self.log_dir / ('call-%04d' % self.sequence)
        max_output = request.get('max_output_tokens') or 16384
        upper = request_upper(self.model, request, max_output)
        try:
            reservation = self.ledger.reserve(self.owner, 'grading', upper, self.owner_limit)
        except Exception as exc:
            save(path.with_suffix('.refused.json'), {'type': type(exc).__name__, 'dispatched': False})
            return self._refuse(402, 'Judge call not funded; grade stays incomplete')
        save(path.with_suffix('.request.json'), {'request': request, 'reservation': reservation,
                                                 'reserved_usd': upper, 'started_at': time.time()})
        started = time.monotonic()
        try:
            key = Path(self.key_file).read_text().strip()
            forward = urllib.request.Request(self.upstream + '/v1/responses', data=raw, method='POST',
                                             headers={'Authorization': 'Bearer ' + key,
                                                      'Content-Type': 'application/json'})
            with urllib.request.urlopen(forward, timeout=self.timeout) as response:
                body, request_id = response.read(), response.headers.get('x-request-id')
            native = json.loads(body)
            usage = native.get('usage')
            if not usage:
                raise RuntimeError('Missing provider usage')
            receipt = dict(usage_cost(self.model, usage), model=self.model)
            save(path.with_suffix('.response.json'), {'response': native, 'request_id': request_id,
                                                      'wall_seconds': time.monotonic() - started})
            save(path.with_suffix('.receipt.json'), receipt)
            self.ledger.settle(reservation, receipt['upper_usd'], receipt)
            return 200, body
        except BaseException as exc:
            # Never record the exception text: it may echo request headers. The charge is unknown, so the whole
            # reservation is booked (as Provider does for transient Vertex errors) rather than left 'unknown',
            # which would stop every later dispatch of the arm over a judge call worth about a cent.
            status = getattr(exc, 'code', None)
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            failure = {'type': type(exc).__name__, 'reservation': reservation,
                       'status_code': status if type(status) is int else None, 'model': self.model,
                       'native_usage_available': False, 'actual_charge_unknown': True,
                       'charge_status': 'unknown; booked at full reservation'}
            self.ledger.settle(reservation, upper, failure)
            save(path.with_suffix('.error.json'), failure)
            save(path.with_suffix('.receipt.json'), {'model': self.model, 'lower_usd': 0.0, 'upper_usd': upper,
                                                     'input_tokens': 0, 'cached_input_tokens': 0, 'output_tokens': 0,
                                                     'actual_charge_unknown': True})
            return self._refuse(502, 'Judge request failed upstream')

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)
