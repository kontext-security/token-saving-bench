"""Run one five-repetition treatment arm on this VM.

Uses the revised suite, the revised baseline's paired controls and its Flash
Atlas judge. One arm per VM; the VM's ledger caps this arm's API spend.
SWE-Pruner arms start the VM's pruner model server first and stop it afterwards;
its request log is archived with the run (docs/running.md).
"""

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench import pruner_server, runner
from efficiency_bench.arm_run import (REVISED_SUITE_SHA256, bind_flash_judge, coverage,
                                      retire_interrupted, load_suite, revised_suite, sessions_only)
from efficiency_bench.artifacts import save
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.native_agent import PRUNER_METHODS, PRUNER_URL, validate_native_method
from efficiency_bench.native_gateway import NativeGateway
from efficiency_bench.providers import ASTRA, FLASH, SOL, SONNET
from efficiency_bench.session_user import Reviewer, Workday




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--controls', required=True, type=Path,
                        help='Revised baseline preflight-summary.json')
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--runtime', default='/opt/efficiency-native-runtime')
    parser.add_argument('--key-file', required=True)
    parser.add_argument('--api-cap-usd', type=float, required=True)
    parser.add_argument('--suite', help='Another suite manifest (e.g. suites/selection-noncoding.json) instead of '
                        'the revised coding suite; needs --suite-sha256')
    parser.add_argument('--suite-sha256', help='Expected SHA-256 of --suite')
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--hours', type=float, default=20)
    parser.add_argument('--retry-interrupted', action='store_true')
    parser.add_argument('--repetitions', default='1,2,3,4,5',
                        help='Comma-separated repetition IDs this VM runs (an arm may span VMs)')
    parser.add_argument('--pruner-python', default='/opt/efficiency-pruner/venv/bin/python',
                        help='Python with torch and transformers for SWE-Pruner arms')
    parser.add_argument('--pruner-model', default='/opt/efficiency-pruner/code-pruner-863cee3')
    parser.add_argument('--pruner-threads', type=int, default=8)
    parser.add_argument('--pruner-remote', help='host:port of a pruner server on another VM (e.g. a GPU); '
                        'the containers keep using the local address, which is relayed there')
    parser.add_argument('--model', default=SOL, choices=(SOL, ASTRA),
                        help='The OpenAI model behind the same pinned Codex harness')
    parser.add_argument('--campaign-tag', help='Label a separate rerun (e.g. sol-20261019); a tagged rerun may '
                        'include a fresh Sol baseline')
    parser.add_argument('--long-sessions', action='store_true',
                        help='The long bench: only the 5-ticket sessions, with idle gaps and a reviewing user')
    parser.add_argument('--idle-seconds', type=float, default=360)
    parser.add_argument('--review-rounds', type=int, default=2)
    parser.add_argument('--reviewer-model', default=SONNET)
    parser.add_argument('--reviewer-key-file',
                        help='Long bench: the controller-only Anthropic key the reviewer uses')
    args = parser.parse_args()
    if args.long_sessions and not args.reviewer_key_file:
        parser.error("--long-sessions requires --reviewer-key-file")
    repetitions = sorted({int(r) for r in args.repetitions.split(',')})
    if not repetitions or not set(repetitions) <= {1, 2, 3, 4, 5}:
        raise RuntimeError('Repetitions must be drawn from 1-5')
    source = Path(__file__).resolve().parents[1]
    config = json.loads((source / 'configs/compression-campaign.json').read_text())
    if config['model'] != SOL or config['codex_version'] != '0.162.0':
        raise RuntimeError('Campaign model or pinned harness changed')
    definitions = {a['id']: a for a in config['arms'] + config['optional_arms']}
    if args.arm not in definitions or (args.arm == 'baseline' and args.model == SOL and not args.campaign_tag):
        raise RuntimeError('Choose one configured treatment arm (the Sol baseline is the revised baseline run, '
                           'or a fresh one in a tagged rerun)')
    definition = definitions[args.arm]
    if definition['type'] == 'api-proxy':
        raise RuntimeError('Proxy arms use run-proxy-arm.py')
    method = None if args.arm == 'baseline' else validate_native_method(definition, source)
    suite, suite_sha256 = load_suite(source, args.suite, args.suite_sha256)
    if args.suite and args.long_sessions:
        raise RuntimeError('--long-sessions runs the coding suite\'s sessions')
    if args.long_sessions:
        suite = sessions_only(suite)

    run_root = args.run_root
    run_root.mkdir(parents=True, exist_ok=True)
    controls = args.controls.read_bytes()
    proof = run_root / 'preflight-summary.json'
    if proof.exists() and proof.read_bytes() != controls:
        raise RuntimeError('This arm already uses different paired controls')
    proof.write_bytes(controls)

    model_root = run_root / args.model
    if args.retry_interrupted and model_root.exists():
        moved = retire_interrupted(model_root, run_root / 'retired-attempts', suite, repetitions)
        if moved:
            save(run_root / ('retry-%d.json' % int(time.time())), {'retired': moved})

    campaign = config['campaign'] + ('' if args.model == SOL else '-' + args.model) + \
        ('-' + args.campaign_tag if args.campaign_tag else '') + ('-long' if args.long_sessions else '')
    prefix = campaign + '/' + args.arm + '/'
    ledger = CampaignLedger(run_root / 'budget.sqlite', args.api_cap_usd, 0)
    ledger.register_arm(prefix, args.api_cap_usd)
    ledger.restrict_dispatch_until(time.monotonic() + args.hours * 3600)
    if args.retry_interrupted:
        # Failed judge calls left unknown would block every dispatch; book them in full first.
        booked = ledger.book_unresolved_grading()
        if booked:
            save(run_root / ('booked-unknown-grading-%d.json' % int(time.time())), {'booked': booked})
    bind_flash_judge()
    workday = None
    if args.long_sessions:
        workday = Workday(Reviewer(ledger, args.reviewer_key_file, model=args.reviewer_model),
                          idle_seconds=args.idle_seconds, rounds=args.review_rounds)
    save(run_root / ('start-%d.json' % int(time.time())),
         {'arm': args.arm, 'pid': os.getpid(), 'suite_sha256': suite_sha256, 'suite_file': args.suite,
          'api_cap_usd': args.api_cap_usd, 'concurrency': args.concurrency,
          'hours': args.hours, 'judge_model': FLASH, 'method': method})

    stop = threading.Event()

    def progress():
        while True:
            save(run_root / 'progress.json', {'arm': args.arm, 'at': time.time(),
                 'coverage': coverage(model_root, suite, repetitions),
                 'budget': ledger.snapshot()})
            if stop.wait(60):
                return

    monitor = threading.Thread(target=progress, daemon=True)
    monitor.start()
    gateway = NativeGateway(args.model, ledger, key_file=args.key_file,
                            campaign_runtime_seconds=args.hours * 3600)
    aliases = json.loads((source / 'configs/native-harness.json').read_text())['gemini_model_aliases']
    manifest = {'harness': 'codex', 'version': '0.162.0', 'campaign': campaign,
                'arm': args.arm, 'method_type': definition['type'], 'repetitions': len(repetitions), 'repetition_ids': repetitions,
                'model': args.model, 'reasoning': 'medium', 'judge_model': FLASH,
                'judge_thinking_level': 'MEDIUM', 'suite_sha256': suite_sha256, 'suite_file': args.suite,
                'common_credential_broker': 'native protocol capture, no agent loop',
                'ledger_prefix': prefix, 'long_sessions': workday.describe() if workday else None,
                'method': method}
    pruner = relay = None
    try:
        if args.arm in PRUNER_METHODS and args.pruner_remote:
            host, port = args.pruner_remote.rsplit(':', 1)
            health = pruner_server.health('http://%s:%s' % (host, port))
            relay = pruner_server.Relay(host, int(port))
            save(run_root / 'pruner' / ('health-start-%d.json' % int(time.time())),
                 dict(health, remote=args.pruner_remote))
            manifest['pruner'] = dict(health, remote=args.pruner_remote)
        elif args.arm in PRUNER_METHODS:
            pruner, health = pruner_server.launch(args.pruner_python, args.pruner_model, run_root / 'pruner',
                                                  threads=args.pruner_threads)
            save(run_root / 'pruner' / ('health-start-%d.json' % int(time.time())), health)
            manifest['pruner'] = health
        runner.baseline(source, args.data_root, run_root, args.model, concurrency=args.concurrency,
            native={'gateway': gateway, 'runtime': args.runtime, 'gemini_aliases': aliases, 'workday': workday,
                    'manifest': manifest},
            campaign={'ledger': ledger, 'repetition_ids': repetitions, 'owner_prefix': prefix,
                      'calibrated_arm_cap_usd': args.api_cap_usd},
            suite=suite)
    finally:
        gateway.close()
        if relay is not None:
            relay.close()
        if pruner is not None:
            try:
                save(run_root / 'pruner' / ('health-stop-%d.json' % int(time.time())),
                     pruner_server.health(PRUNER_URL))
            except OSError:
                pass  # The request log and server.log still hold every served call.
            pruner_server.stop(pruner)
        stop.set()
        monitor.join()
        status = coverage(model_root, suite, repetitions)
        save(run_root / 'arm-status.json', {'arm': args.arm, 'at': time.time(),
             'coverage': status, 'budget': ledger.snapshot()})
    return 0 if status['complete'] else 1


if __name__ == '__main__':
    sys.exit(main())
