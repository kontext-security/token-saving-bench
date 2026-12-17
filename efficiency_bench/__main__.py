"""Plan, preflight and run trace-complete efficiency baselines."""

import argparse
import json
from pathlib import Path
import sys

from .arm_run import REVISED_SUITE_FILE, revised_suite
from .planning import (ConfigurationError, NONCODING_SUITES, build_plan, load_json, validate_configuration,
                       validate_noncoding_suite)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="checkout containing configs/ and suites/")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="validate the profile and task manifest")
    plan = commands.add_parser("plan", help="print a free comparison-matrix plan")
    plan.add_argument("--suite", choices=["suites/selection.json", REVISED_SUITE_FILE],
                      default="suites/selection.json", help="coding task selection")
    plan.add_argument("--profile", default="iterate")
    plan.add_argument("--model", action="append", required=True, help="model label; repeat for multiple models")
    arms = plan.add_mutually_exclusive_group()
    arms.add_argument("--method", action="append", help="candidate label; repeat for multiple methods")
    arms.add_argument("--baseline-only", action="store_true", help="plan baseline calibration without candidates")
    plan.add_argument("--seed", type=int, default=0)
    for name in ['prepare','preflight','run','sequence','status','report']:
        cmd = commands.add_parser(name)
        cmd.add_argument('--data-root',type=Path,default=Path('data'))
        cmd.add_argument('--run-root',type=Path,default=Path('runs/baseline-20261009'))
        if name=='preflight':
            cmd.add_argument('--suite',default='suites/selection.json',
                             help='suite manifest to control (e.g. suites/pilot-noncoding.json)')
        if name=='run':
            cmd.add_argument('--model',required=True,choices=['gpt-6.1-sol','gemini-3.8-flash'])
            cmd.add_argument('--profile',default='baseline')
    args = parser.parse_args(argv)
    try:
        config = load_json(args.root / "configs/profiles.json")
        suite = (revised_suite(args.root) if getattr(args, "suite", None) == REVISED_SUITE_FILE
                 else load_json(args.root / "suites/selection.json"))
        validate_configuration(config, suite)
        if args.command not in ['check','plan']:
            from .budget import Ledger
            from .prepare import prepare
            from .runner import preflight,baseline,sequence
            if args.command=='prepare': prepare(args.root,args.data_root)
            elif args.command=='preflight':
                if args.suite not in ('suites/selection.json', REVISED_SUITE_FILE):
                    validate_noncoding_suite(config, load_json(args.root/args.suite))
                return 0 if preflight(args.root,args.data_root,args.run_root,suite_path=args.suite) else 2
            elif args.command=='run': baseline(args.root,args.data_root,args.run_root,args.model,args.profile)
            elif args.command=='sequence': return sequence(args.root,args.data_root,args.run_root)
            elif args.command=='status':
                print(json.dumps(Ledger(args.run_root/'budget.sqlite').snapshot(),indent=2))
            elif args.command=='report':
                from .report import report
                print(json.dumps(report(args.run_root),indent=2))
            return 0
        if args.command == "check":
            result = {"valid": True, "suite_status": suite["status"],
                      "tasks": len(suite["tasks"]), "sessions": len(suite["sessions"]),
                      "live_runner_available": True}
            revised = revised_suite(args.root)
            validate_configuration(config, revised)
            result[REVISED_SUITE_FILE] = {"status": revised["status"], "tasks": len(revised["tasks"])}
            for name in NONCODING_SUITES:
                if (args.root / name).exists():
                    other = load_json(args.root / name)
                    validate_noncoding_suite(config, other)
                    result[name] = {"status": other["status"], "tasks": len(other["tasks"])}
            print(json.dumps(result, indent=2))
            return 0
        methods = [] if args.baseline_only else args.method or ["candidate"]
        result = build_plan(config, suite, args.profile, args.model, methods, args.seed)
        print(json.dumps(result, indent=2))
        return 0 if result["full_matrix_fits_cost_ceiling"] else 2
    except (ConfigurationError, RuntimeError) as exc:
        print("configuration error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
