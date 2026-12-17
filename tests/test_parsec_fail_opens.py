"""scripts/parsec-fail-opens.py on a synthetic trial: no network, keys or archive."""

from datetime import datetime, timedelta, timezone
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('parsec_fail_opens', ROOT / 'scripts' / 'parsec-fail-opens.py')
fail_opens = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fail_opens)

T0 = datetime(2026, 11, 16, 16, 7, 0, tzinfo=timezone.utc)
TIMEOUT = 'parsec_scorer_timeout'


def brain_line(seconds, text):
    return (T0 + timedelta(seconds=seconds)).strftime('%Y-%m-%d %H:%M:%S,%f')[:23] + ' INFO parsec_brain.app ' + text


def proxy_line(seconds, text):
    return (T0 + timedelta(seconds=seconds)).strftime('%Y-%m-%dT%H:%M:%S.%fZ') + '  INFO parsec_proxy::server: ' + text


class ParsecFailOpenTest(unittest.TestCase):
    def trial(self, root):
        """A cold brain: the tool-roster call blocks it for 70 s, so the next call waits and times out."""
        proxy = root / 'claude-opus-5-5' / 'aa-lcr-4-r1' / 'proxy'
        (proxy / 'scorer').mkdir(parents=True)
        node = lambda text, head='h': {'text': text, 'cmd': 'c', 'head': head}
        calls = [(None, 0.05, None),  # GET /v1/bundle: empty body
                 ({'tools': [{'schema_text': 'A'}, {'schema_text': 'B'}], 'nodes': [node('n1')],
                   'task_text': 't', 'sys_text': 's'}, 10.0, TIMEOUT),
                 ({'nodes': [node('n1'), node('n2', 'h2')], 'task_text': 't', 'sys_text': 's'}, 10.0, TIMEOUT),
                 ({'nodes': [node('n1'), node('n2', 'h2'), node('n3')], 'task_text': 't'}, 0.5, None)]
        for number, (body, seconds, kind) in enumerate(calls, 1):
            stem = proxy / 'scorer' / ('brain-%04d' % number)
            raw = gzip.compress(json.dumps(body).encode()) if body else b''
            stem.with_suffix('.input.bin').write_bytes(raw)
            stem.with_suffix('.timing.json').write_text(json.dumps({'seconds': seconds, 'fail_open': kind}))
        at = lambda seconds: (T0 + timedelta(seconds=seconds)).timestamp()
        (proxy / 'fail-open.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in (
            {'at': at(10), 'kind': TIMEOUT, 'seconds': 10.0, 'sequence': 2},
            {'at': at(25), 'kind': TIMEOUT, 'seconds': 10.0, 'sequence': 3})))
        (proxy / 'brain.log').write_text('\n'.join((
            brain_line(70, 'score/tools contract=v2 n_tools=2 status=200'),
            brain_line(70.02, 'score/trace contract=v1 n_nodes=2 status=200'),
            brain_line(80.5, 'score/trace contract=v1 n_nodes=3 status=200'))) + '\n')
        (proxy / 'proxy.log').write_text('\n'.join((
            proxy_line(10, 'tool-prune: scorer unavailable at roster freeze'),
            proxy_line(12, 'request served'), proxy_line(27, 'request served'),
            proxy_line(81, 'request served'))) + '\n')
        return proxy

    def test_cold_brain_block_queue_and_new_texts(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = fail_opens.trial(self.trial(Path(tmp)))
        self.assertEqual([c['new_texts'] for c in row['calls']], [7, 2, 1])
        self.assertEqual(row['before_first_answer'], 2)
        self.assertFalse(row['answered_after_last_request'])
        self.assertTrue(row['roster_frozen'])
        self.assertAlmostEqual(row['first_answer_delay'], 70.0, places=3)
        self.assertTrue(row['queue_matched'])
        self.assertAlmostEqual(row['calls'][0]['work'], 70.0, places=3)
        self.assertAlmostEqual(row['calls'][1]['queued'], 55.0, places=3)
        self.assertAlmostEqual(row['calls'][2]['queued'], 0.0, places=3)
        summary = fail_opens.summarize([row])
        self.assertEqual((summary['scoring_calls'], summary['scoring_fail_opens']), (3, 2))
        self.assertEqual(summary['fail_open_kinds'], {TIMEOUT: 2})
        self.assertEqual((summary['queue']['timed_out'], summary['queue']['timed_out_waiting']), (2, 1))
        self.assertEqual(summary['new_texts']['5-16'], {'calls': 1, 'timed_out': 1})

    def test_unanswered_calls_are_not_matched(self):
        with tempfile.TemporaryDirectory() as tmp:
            proxy = self.trial(Path(tmp))
            log = proxy / 'brain.log'
            log.write_text(log.read_text().splitlines()[0] + '\n')  # the brain was stopped with two calls queued
            row = fail_opens.trial(proxy)
        self.assertFalse(row['queue_matched'])
        self.assertEqual(fail_opens.summarize([row])['queue']['trials'], 0)


if __name__ == '__main__':
    unittest.main()
