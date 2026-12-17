"""Check the pinned SWE-Pruner model on this machine before a pruner arm runs.

Usage: pruner-smoke.py --model DIR [--threads 8] [--precisions fp32,bf16] [--record out.json]
                       [--compare earlier.json] [--url http://172.30.0.1:8790]
(a) verifies every pinned weight/tokenizer file and the vendored base config;
(b) prunes fixed fixtures and compares kept lines and line scores with the served
    mode (fp32, unpadded): fp32 with the authors' 8192-token padding, and bf16. On
    CUDA, --precisions fp32,upstream adds the authors' exact numerics (padded, bf16
    weights, fp16 autocast); --record/--compare carry kept lines between machines;
(c) prints a latency profile of the served mode at 1, 10 and 30 KB (and over HTTP
    with --url). Exits 1 if a hash differs or padding changes a line away from the
    threshold. Local files only; no model API.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from efficiency_bench import pruner_server

THRESHOLD = 0.5
# (name, source, bytes, question). Numbered like `cat -n`, as the authors recommend.
FIXTURES = [
    ('source-1k', 'efficiency_bench/native_agent.py', 1024,
     'Where does the agent decide which native hook events to install for a method, and how are the hook commands built?'),
    ('source-10k', 'efficiency_bench/native_gateway.py', 10240,
     'How does the gateway reject requests that exceed the capture limit, and what status does it return?'),
    ('source-30k', 'efficiency_bench/native_proxy.py', 30720,
     'Where does the proxy decide to fail open and forward the original request unchanged?'),
    ('pytest-log-10k', None, 10240,
     'Which test failed, and what assertion error and values did it report?'),
]
# Lines whose served score lies this close to the threshold may flip with rounding.
TOLERANCE = {'pad': 0.01, 'precision': 0.05}
# Padding is compared in fp32; 'upstream' runs only as the authors do (padded, CUDA).
PADS = {'fp32': (False, True), 'bf16': (False,), 'upstream': (True,)}


def numbered(path, limit):
    text = ''
    for number, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        row = '%6d\t%s\n' % (number, line)
        if len(text) + len(row) > limit:
            break
        text += row
    return text


def pytest_log(limit):
    rows, number = ['============================= test session starts =============================='], 0
    while sum(len(r) + 1 for r in rows) < limit - 900:
        number += 1
        rows.append('tests/test_ledger.py::LedgerTests::test_case_%03d PASSED%s[%3d%%]'
                    % (number, ' ' * 20, min(99, number // 2)))
        if number == 97:
            rows.append('tests/test_ledger.py::LedgerTests::test_refund_after_overrun FAILED' + ' ' * 20 + '[ 48%]')
    rows += ['=================================== FAILURES ===================================',
             '___________________ LedgerTests.test_refund_after_overrun ______________________',
             '    def test_refund_after_overrun(self):',
             '        ledger = Ledger(cap=10)',
             '        ledger.charge(12)',
             '>       self.assertEqual(ledger.refund(), 2)',
             'E       AssertionError: 0 != 2',
             'tests/test_ledger.py:88: AssertionError',
             '=========================== short test summary info ============================',
             'FAILED tests/test_ledger.py::LedgerTests::test_refund_after_overrun - AssertionError: 0 != 2',
             '==================== 1 failed, %d passed in 4.21s ====================' % number]
    return '\n'.join(rows) + '\n'


def fixtures():
    result = []
    for name, source, size, question in FIXTURES:
        text = numbered(source, size) if source else pytest_log(size)
        result.append({'name': name, 'question': question, 'text': text, 'chars': len(text),
                       'sha256': hashlib.sha256((question + '\0' + text).encode()).hexdigest()})
    return result


def run(pruner, fixture, pad):
    started = time.perf_counter()
    response = pruner.prune({'query': fixture['question'], 'code': fixture['text'], 'threshold': THRESHOLD,
                             'always_keep_first_frags': False, 'chunk_overlap_tokens': 50}, pad=pad)
    return {'ms': (time.perf_counter() - started) * 1000, 'kept': response['kept_frags'],
            'line_scores': {str(k): v for k, v in response['line_scores'].items()},
            'tokens': response['origin_token_cnt'], 'left_tokens': response['left_token_cnt'],
            'chunks': response['chunks'], 'pruned_sha256': hashlib.sha256(response['pruned_code'].encode()).hexdigest()}


def compare(reference, other, tolerance):
    scores = reference['line_scores']
    flipped = sorted(set(reference['kept']) ^ set(other['kept']))
    far = [line for line in flipped if abs(scores.get(str(line), 0.0) - THRESHOLD) > tolerance]
    shared = set(scores) & set(other['line_scores'])
    return {'same_kept_lines': not flipped, 'flipped_lines': flipped, 'flipped_far_from_threshold': far,
            'max_line_score_diff': max((abs(scores[k] - other['line_scores'][k]) for k in shared), default=0.0),
            'near_threshold_lines': sum(1 for v in scores.values() if abs(v - THRESHOLD) <= tolerance)}


def http_latency(url, fixture, repeats):
    body = json.dumps({'query': fixture['question'], 'code': fixture['text'], 'threshold': THRESHOLD,
                       'include_token_scores': False}).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    times = []
    for _ in range(repeats):
        request = urllib.request.Request(url.rstrip('/') + '/prune', body, {'Content-Type': 'application/json'})
        started = time.perf_counter()
        with opener.open(request, timeout=600) as response:
            json.loads(response.read())
        times.append((time.perf_counter() - started) * 1000)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--precisions', default='fp32,bf16', help='fp32 first; add upstream on CUDA')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--record', type=Path)
    parser.add_argument('--compare', type=Path, help='an earlier --record file (e.g. from a CUDA machine)')
    parser.add_argument('--url', help='also time a running pruner server over HTTP')
    args = parser.parse_args()
    precisions = args.precisions.split(',')
    if precisions[0] != 'fp32' or not set(precisions) <= set(PADS):
        raise SystemExit('Precisions are fp32 (first, served), bf16 and upstream (CUDA)')
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    ok = True
    try:
        pins = pruner_server.verify_model(args.model)
        print('(a) hashes: OK', json.dumps(pins))
    except RuntimeError as error:
        print('(a) hashes: FAILED', error)
        return 1
    import torch
    import transformers
    torch.set_num_threads(args.threads)
    infer = pruner_server.vendored()
    base = pruner_server.VENDOR / pruner_server.pins()['base_config']['path']
    cases = fixtures()
    record = {'pins': pins, 'torch': torch.__version__, 'transformers': transformers.__version__,
              'threads': torch.get_num_threads(), 'device': args.device, 'fixtures': {}, 'latency_ms': {}}
    results = {}
    for precision in precisions:
        started = time.perf_counter()
        pruner = infer.load(args.model, base, precision=precision, device=args.device)
        print('loaded %s on %s in %.1f s' % (precision, args.device, time.perf_counter() - started))
        for fixture in cases:
            for pad in PADS[precision]:
                mode = '%s-%s' % (precision, 'padded' if pad else 'unpadded')
                results[(fixture['name'], mode)] = run(pruner, fixture, pad)
        if precision == 'fp32':
            for fixture in cases[:3]:
                times = [run(pruner, fixture, False)['ms'] for _ in range(args.repeats)]
                record['latency_ms'][fixture['name']] = times
        del pruner
    print('(b) kept-line equivalence vs fp32-unpadded (served):')
    for fixture in cases:
        reference = results[(fixture['name'], 'fp32-unpadded')]
        record['fixtures'][fixture['name']] = {'sha256': fixture['sha256'], 'chars': fixture['chars'], 'modes': {
            mode: results[(fixture['name'], mode)] for name, mode in results if name == fixture['name']}}
        for name, mode in results:
            if name != fixture['name'] or mode == 'fp32-unpadded':
                continue
            kind = 'pad' if mode == 'fp32-padded' else 'precision'
            check = compare(reference, results[(name, mode)], TOLERANCE[kind])
            if check['flipped_far_from_threshold']:
                ok = False
            print('  %-15s %-18s same=%s flipped=%s max_diff=%.2g near_threshold=%d' % (
                name, mode, check['same_kept_lines'], check['flipped_lines'][:10], check['max_line_score_diff'],
                check['near_threshold_lines']))
    if args.compare:
        earlier = json.loads(args.compare.read_text())
        print('    vs %s (%s, torch %s):' % (args.compare, earlier.get('device'), earlier.get('torch')))
        for fixture in cases:
            prior = earlier['fixtures'].get(fixture['name'])
            if not prior or prior['sha256'] != fixture['sha256']:
                print('  %-15s fixture differs or missing; skipped' % fixture['name'])
                continue
            reference = results[(fixture['name'], 'fp32-unpadded')]
            for mode, other in sorted(prior['modes'].items()):
                check = compare(reference, other, TOLERANCE['precision'])
                print('  %-15s %-18s same=%s flipped=%s max_diff=%.2g' % (
                    fixture['name'], 'earlier ' + mode, check['same_kept_lines'], check['flipped_lines'][:10],
                    check['max_line_score_diff']))
    print('(c) latency, fp32 unpadded, %d threads:' % record['threads'])
    for fixture in cases[:3]:
        served = results[(fixture['name'], 'fp32-unpadded')]
        times = record['latency_ms'][fixture['name']]
        line = '  %-15s %6d chars %6d tokens %d chunk(s) kept %5.1f%% tokens  median %8.0f ms (min %.0f)' % (
            fixture['name'], fixture['chars'], served['tokens'], served['chunks'],
            100.0 * served['left_tokens'] / served['tokens'], statistics.median(times), min(times))
        if args.url:
            remote = http_latency(args.url, fixture, args.repeats)
            record['latency_ms'][fixture['name'] + '-http'] = remote
            line += '  http median %.0f ms' % statistics.median(remote)
        print(line)
    if args.record:
        args.record.write_text(json.dumps(record, indent=2) + '\n')
    print('smoke:', 'PASS' if ok else 'FAILED (a kept line changed away from the threshold)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
