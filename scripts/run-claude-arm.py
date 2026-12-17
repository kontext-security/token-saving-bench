"""Run one Claude Code arm (stock baseline or a method) on this VM.

Same revised suite, paired controls, Flash Atlas judge, trial matrix and
per-VM ledger cap as the Codex arms (scripts/run-arm.py); the agent is stock
Claude Code with Opus 5.5 at medium effort (efficiency_bench/native_claude.py)
behind the controller's Anthropic credential broker. The SWE-Pruner arm starts
the VM's pruner model server (or relays to one on a GPU VM) and stops it
afterwards, as run-arm.py does (docs/running.md).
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
                                      retire_interrupted, load_suite, revised_suite)
from efficiency_bench.artifacts import save
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.claude_proxy import ClaudeProxyAdapter
from efficiency_bench.native_agent import PRUNER_URL
from efficiency_bench.native_claude import (EFFORT, HOOK_ARMS, VERSION, ClaudeAgent, HookMethod,
                                            PrunerMethod, RtkMethod, SkillMethod, runtime_manifest)
from efficiency_bench.native_gateway import NativeGateway
from efficiency_bench.providers import FLASH, OPUS, SONNET
from efficiency_bench.session_user import Reviewer, Workday
from efficiency_bench.proxy_arm import ArmProcess, ArmRuntime, fail_open_totals

PROXY_ARMS = ('headroom', 'parsec')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--controls', required=True, type=Path,
                        help='Revised baseline preflight-summary.json')
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--runtime', default='/opt/efficiency-claude-runtime')
    parser.add_argument('--key-file', required=True)
    parser.add_argument('--rtk-binary', default='tools/rtk-0.51.0', help='The reviewed RTK 0.51.0 linux binary')
    parser.add_argument('--proxy-runtime', type=Path, help='Proxy arms: VM runtime JSON (docs/running.md)')
    parser.add_argument('--node-runtime', default='/opt/efficiency-native-runtime',
                        help='Node runtime mounted for hook arms (the Codex arms\' runtime)')
    parser.add_argument('--pruner-python', default='/opt/efficiency-pruner/venv/bin/python',
                        help='SWE-Pruner arm: Python with torch and transformers')
    parser.add_argument('--pruner-model', default='/opt/efficiency-pruner/code-pruner-863cee3')
    parser.add_argument('--pruner-threads', type=int, default=8)
    parser.add_argument('--pruner-remote', help='SWE-Pruner arm: host:port of a pruner server on another VM (e.g. a '
                        'GPU); the containers keep using the local address, which is relayed there')
    parser.add_argument('--api-cap-usd', type=float, required=True)
    parser.add_argument('--suite', help='Another suite manifest (e.g. suites/selection-noncoding.json) instead of '
                        'the revised coding suite; needs --suite-sha256')
    parser.add_argument('--suite-sha256', help='Expected SHA-256 of --suite')
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--hours', type=float, default=20)
    parser.add_argument('--retry-interrupted', action='store_true')
    parser.add_argument('--campaign-tag', help='Label a separate campaign (e.g. noncoding-20261109) in the ledger '
                        'and manifest instead of the 13 Oct campaign name')
    parser.add_argument('--gateway-port', type=int, default=8765,
                        help='Controller API gateway port; give a second runner on the same VM another one')
    parser.add_argument('--no-cache-marker', action='store_true',
                        help='Omit the per-trial marker that keeps arms from sharing cached first requests '
                             '(reproduces the 13 Oct 2026 protocol)')
    parser.add_argument('--long-sessions', action='store_true',
                        help='Only the 5-ticket sessions, with workday idle gaps and a simulated reviewer')
    parser.add_argument('--idle-seconds', type=float, default=360)
    parser.add_argument('--review-rounds', type=int, default=2)
    parser.add_argument('--reviewer-model', default=SONNET)
    parser.add_argument('--repetitions', default='1,2,3,4,5',
                        help='Comma-separated repetition IDs this VM runs (an arm may span VMs)')
    args = parser.parse_args()
    repetitions = sorted({int(r) for r in args.repetitions.split(',')})
    if not repetitions or not set(repetitions) <= {1, 2, 3, 4, 5}:
        raise RuntimeError('Repetitions must be drawn from 1-5')
    source = Path(__file__).resolve().parents[1]
    config = json.loads((source / 'configs/claude-code-campaign.json').read_text())
    if (config['model'], config['claude_code_version'], config['effort']) != (OPUS, VERSION, EFFORT):
        raise RuntimeError('Campaign model, pinned harness or effort changed')
    definitions = {a['id']: a for a in config['arms']}
    if args.arm not in definitions:
        raise RuntimeError('Choose one configured Claude Code arm')
    proxy_runtime = None
    proxy_process = ArmProcess
    if args.arm == 'baseline':
        method = None
    elif args.arm in PROXY_ARMS:
        method = None  # The agent is unchanged; each trial gets its own proxy in front of the broker.
        proxy_runtime = ArmRuntime(args.proxy_runtime, args.arm)
    elif args.arm in HOOK_ARMS:
        method = HookMethod(args.arm, source, args.node_runtime)
    elif args.arm == 'caveman-skill':
        method = SkillMethod(args.arm, source)
    elif args.arm == 'rtk':
        method = RtkMethod(args.arm, source, args.rtk_binary)
    elif args.arm == 'swe-pruner':
        method = PrunerMethod(args.arm, source, args.node_runtime)
    else:
        raise RuntimeError('No Claude Code integration admitted yet for ' + args.arm)
    label = args.arm
    runtime = runtime_manifest(args.runtime)
    suite, suite_sha256 = load_suite(source, args.suite, args.suite_sha256)
    if args.suite and args.long_sessions:
        raise RuntimeError('--long-sessions runs the coding suite\'s sessions')
    if args.long_sessions:
        # Sessions only: their tickets carry no profile of their own, so no single-ticket units remain.
        tickets = {t for session in suite['sessions'] for t in session['ticket_ids']}
        suite = dict(suite, tasks=[t for t in suite['tasks'] if t['id'] in tickets])

    run_root = args.run_root
    run_root.mkdir(parents=True, exist_ok=True)
    controls = args.controls.read_bytes()
    proof = run_root / 'preflight-summary.json'
    if proof.exists() and proof.read_bytes() != controls:
        raise RuntimeError('This arm already uses different paired controls')
    proof.write_bytes(controls)

    model_root = run_root / OPUS
    if args.retry_interrupted and model_root.exists():
        moved = retire_interrupted(model_root, run_root / 'retired-attempts', suite, repetitions)
        if moved:
            save(run_root / ('retry-%d.json' % int(time.time())), {'retired': moved})

    campaign_name = args.campaign_tag or config['campaign']
    prefix = campaign_name + ('-long' if args.long_sessions else '') + '/' + label + '/'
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
        workday = Workday(Reviewer(ledger, args.key_file, model=args.reviewer_model),
                          idle_seconds=args.idle_seconds, rounds=args.review_rounds)
    save(run_root / ('start-%d.json' % int(time.time())),
         {'arm': args.arm, 'label': label, 'pid': os.getpid(), 'suite_sha256': suite_sha256, 'suite_file': args.suite,
          'api_cap_usd': args.api_cap_usd, 'concurrency': args.concurrency,
          'hours': args.hours, 'judge_model': FLASH, 'method': definitions[args.arm], 'runtime': runtime,
          'method_files_sha256': method.sha256 if method else None,
          'proxy_runtime': proxy_runtime.validate() if proxy_runtime else None,
          'long_sessions': workday.describe() if workday else None})

    stop = threading.Event()

    def progress():
        while True:
            save(run_root / 'progress.json', {'arm': args.arm, 'at': time.time(),
                 'coverage': coverage(model_root, suite, repetitions),
                 'fail_opens': fail_open_totals(model_root), 'budget': ledger.snapshot()})
            if stop.wait(60):
                return

    monitor = threading.Thread(target=progress, daemon=True)
    monitor.start()
    gateway = NativeGateway(OPUS, ledger, key_file=args.key_file, port=args.gateway_port,
                            campaign_runtime_seconds=args.hours * 3600)
    manifest = {'harness': 'claude-code', 'version': VERSION, 'campaign': campaign_name,
                'arm': label, 'ledger_prefix': prefix, 'method_type': definitions[args.arm]['type'],
                'repetitions': len(repetitions), 'repetition_ids': repetitions,
                'model': OPUS, 'reasoning': EFFORT, 'helper_models': config['helper_models'],
                'judge_model': FLASH, 'judge_thinking_level': 'MEDIUM', 'suite_sha256': suite_sha256, 'suite_file': args.suite,
                'common_credential_broker': 'native protocol capture, no agent loop',
                'runtime': runtime, 'long_sessions': workday.describe() if workday else None,
                'cache_marker': not args.no_cache_marker,
                'method': dict(definitions[args.arm],
                    files_sha256=method.sha256 if method else None)}

    adapters = {}

    def factory(model, gateway, owner, cap, directory, runtime, gemini_aliases, method=None):
        if proxy_runtime is not None:
            adapters[owner] = gateway = ClaudeProxyAdapter(gateway, proxy_runtime, proxy_process)
        return ClaudeAgent(gateway, owner, cap, directory, runtime, method=arm_method, workday=workday,
                           cache_marker=not args.no_cache_marker)

    def finalizer(agent, *, owner, directory):
        adapter = adapters.pop(owner, None)
        if adapter is not None:
            adapter.close()  # Waits for live requests; refuses to stop a proxy mid-call.
            summary = Path(directory) / 'proxy/fail-open-summary.json'
            save(Path(directory) / 'proxy-finalizer.json', dict(owner=owner, drained=True,
                 fail_opens=json.loads(summary.read_bytes()) if summary.exists() else None))

    arm_method = method
    pruner = pruner_relay = None

    try:
        if args.arm == 'swe-pruner' and args.pruner_remote:
            host, port = args.pruner_remote.rsplit(':', 1)
            health = pruner_server.health('http://%s:%s' % (host, port))
            pruner_relay = pruner_server.Relay(host, int(port))
            save(run_root / 'pruner' / ('health-start-%d.json' % int(time.time())),
                 dict(health, remote=args.pruner_remote))
            manifest['pruner'] = dict(health, remote=args.pruner_remote)
        elif args.arm == 'swe-pruner':
            pruner, health = pruner_server.launch(args.pruner_python, args.pruner_model, run_root / 'pruner',
                                                  threads=args.pruner_threads)
            save(run_root / 'pruner' / ('health-start-%d.json' % int(time.time())), health)
            manifest['pruner'] = health
        runner.baseline(source, args.data_root, run_root, OPUS, concurrency=args.concurrency,
            native={'gateway': gateway, 'runtime': args.runtime, 'gemini_aliases': [],
                    'manifest': manifest, 'agent_factory': factory, 'agent_finalizer': finalizer},
            campaign={'ledger': ledger, 'repetition_ids': repetitions, 'owner_prefix': prefix,
                      'calibrated_arm_cap_usd': args.api_cap_usd},
            suite=suite)
    finally:
        gateway.close()
        if pruner_relay is not None:
            pruner_relay.close()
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
