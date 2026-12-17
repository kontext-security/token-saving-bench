"""Offline check of the Claude Code SWE-Pruner arm: the real pinned Claude Code and pruner, no paid calls.

Runs one ticket of stock Claude Code 2.1.296 with the arm's hooks in a task image, against a scripted
local Messages server instead of the API. The first reply runs a Bash command that ends with a context
focus question, the second a command without one, the third ends the turn. The check passes when the
authors' instructions reached the first request, the questioned output reached the model pruned with the
authors' framing, the other output arrived unchanged, and both were audited. The pruner is the arm's
(--pruner-remote host:port, relayed to the containers' address as in the arm). No credential broker,
ledger or key is involved, so nothing can be forwarded or billed.

    python3 scripts/check-claude-pruner.py --out /tmp/pruner-check --pruner-remote pruner.example.org:8790
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench import pruner_server
from efficiency_bench.artifacts import save
from efficiency_bench.native_claude import ClaudeAgent, PrunerMethod
from efficiency_bench.providers import OPUS
from efficiency_bench.sandbox import Sandbox

QUESTION = 'Which line of this listing says where the configuration is loaded from?'
ASKED = ('for i in $(seq 1 60); do echo "filler line $i: nothing about configuration here"; done; '
         'echo "config.load() reads its settings from /etc/app.conf"\n# context_focus_question: ' + QUESTION)
PLAIN = 'for i in $(seq 1 40); do echo "plain line $i"; done'
PRUNED = 'Filtered some unrelevant parts judged by your context_focus_question, good try! Filtered Output:\n'
GUIDE = '# context_focus_question: <your question>'


def stream(blocks, stop):
    """An Anthropic Messages SSE stream with the given content blocks."""
    events = [{'type': 'message_start', 'message': {'id': 'msg_check', 'type': 'message', 'role': 'assistant',
               'model': OPUS, 'content': [], 'stop_reason': None, 'stop_sequence': None,
               'usage': {'input_tokens': 1, 'output_tokens': 1}}}]
    for index, block in enumerate(blocks):
        if block['type'] == 'tool_use':
            events += [{'type': 'content_block_start', 'index': index, 'content_block': dict(block, input={})},
                       {'type': 'content_block_delta', 'index': index,
                        'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}}]
        else:
            events += [{'type': 'content_block_start', 'index': index, 'content_block': {'type': 'text', 'text': ''}},
                       {'type': 'content_block_delta', 'index': index,
                        'delta': {'type': 'text_delta', 'text': block['text']}}]
        events.append({'type': 'content_block_stop', 'index': index})
    events += [{'type': 'message_delta', 'delta': {'stop_reason': stop, 'stop_sequence': None},
                'usage': {'output_tokens': 10}}, {'type': 'message_stop'}]
    return b''.join(b'event: %s\ndata: %s\n\n' % (e['type'].encode(), json.dumps(e).encode()) for e in events)


def tool_results(body):
    found = []
    for message in body.get('messages') or []:
        for block in message.get('content') if isinstance(message.get('content'), list) else []:
            if isinstance(block, dict) and block.get('type') == 'tool_result':
                content = block.get('content')
                found.append(content if isinstance(content, str) else ''.join(
                    part.get('text', '') for part in content or [] if isinstance(part, dict)))
    return found


class Script:
    """A local stand-in for the Messages API: scripted replies; every request is saved."""

    def __init__(self, directory, bind):
        self.directory, self.requests = Path(directory), []
        script = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                data, kind = script.reply(self.path, json.loads(body or b'{}'))
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer((bind, 0), Handler)
        self.url = 'http://%s:%s' % self.httpd.server_address[:2]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def reply(self, path, body):
        self.requests.append({'path': path, 'body': body})
        save(self.directory / ('request-%02d.json' % len(self.requests)), self.requests[-1])
        if path.split('?')[0].endswith('/count_tokens'):
            return json.dumps({'input_tokens': 100}).encode(), 'application/json'
        done = len(tool_results(body))
        if body.get('model') != OPUS or done >= 2:
            blocks, stop = [{'type': 'text', 'text': 'Done.'}], 'end_turn'
        else:
            command = ASKED if done == 0 else PLAIN
            blocks, stop = [{'type': 'tool_use', 'id': 'toolu_check_%d' % done, 'name': 'Bash',
                             'input': {'command': command, 'description': 'Print a listing'}}], 'tool_use'
        if not body.get('stream'):
            message = {'id': 'msg_check', 'type': 'message', 'role': 'assistant', 'model': OPUS, 'content': blocks,
                       'stop_reason': stop, 'stop_sequence': None, 'usage': {'input_tokens': 1, 'output_tokens': 10}}
            return json.dumps(message).encode(), 'application/json'
        return stream(blocks, stop), 'text/event-stream'

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Gateway:
    """ClaudeAgent's broker interface, pointed at the scripted server; nothing is forwarded."""

    def __init__(self, url):
        self.url = url

    def register(self, owner, cap, directory):
        return self.url + '/check'

    def ticket_limits(self, endpoint, seconds, max_steps):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--pruner-remote', required=True, help='host:port of the arm\'s pruner server')
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--task', default='swe-bench-sympy__sympy-12096', help='Task whose image to run in')
    parser.add_argument('--runtime', default='/opt/efficiency-claude-runtime')
    parser.add_argument('--node-runtime', default='/opt/efficiency-native-runtime')
    parser.add_argument('--bind', default='172.30.0.1', help='The native bridge address the containers reach')
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    image = {r['task_id']: r for r in json.loads(args.controls.read_text())['tasks']}[args.task]['image']
    host, port = args.pruner_remote.rsplit(':', 1)
    health = pruner_server.health('http://%s:%s' % (host, port))
    relay = pruner_server.Relay(host, int(port))
    server = Script(args.out / 'requests', args.bind)
    try:
        agent = ClaudeAgent(Gateway(server.url), 'check', 0, args.out / 'trial', args.runtime,
                            method=PrunerMethod('swe-pruner', source, args.node_runtime), cache_marker=False)
        box = Sandbox(**image, log_dir=args.out / 'environment', network='efficiency-native', mounts=agent.mounts)
        try:
            record = agent.ticket('Run the commands you are given, then stop.', box, args.out / 'trial/ticket-00', 600)
        finally:
            box.stop()
    finally:
        server.close()
        relay.close()
    main_requests = [r['body'] for r in server.requests if r['body'].get('model') == OPUS
                     and not r['path'].split('?')[0].endswith('/count_tokens')]
    results = tool_results(main_requests[-1]) if main_requests else []
    audits = sorted((json.loads(p.read_text()) for p in (args.out / 'trial/native-home/method-artifacts').glob(
        '*/audit.json')), key=lambda a: a['tool_use_id'])
    checks = {
        'agent_finished': record['agent_status'] == 'finished',
        'instructions_in_first_request': bool(main_requests) and GUIDE in json.dumps(main_requests[0]),
        'questioned_output_pruned_with_framing': len(results) == 2 and results[0].startswith(PRUNED)
            and 'config.load()' in results[0] and results[0].count('filler line') < 60,
        'plain_output_unchanged': len(results) == 2 and 'plain line 40' in results[1] and 'Filtered' not in results[1],
        'audits': [(a['tool_use_id'], a['reason']) for a in audits] == [('toolu_check_0', 'pruned'),
                                                                     ('toolu_check_1', 'no_question')],
    }
    report = {'passed': all(checks.values()), 'checks': checks, 'pruner': dict(health, remote=args.pruner_remote),
              'requests': len(server.requests), 'tool_results': results, 'audits': audits,
              'paid_calls': 0, 'task_image': args.task}
    save(args.out / 'check.json', report)
    print(json.dumps({'passed': report['passed'], 'checks': checks}, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
