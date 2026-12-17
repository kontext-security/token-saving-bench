"""Preflight and complete baseline scheduling, fresh environments per ticket."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback
import uuid

from .agent import Agent
from .artifacts import save, inventory
from .budget import Ledger, BudgetExceeded
from .grading import grade
from .harbor_tasks import NATIVE_VERIFIER_SOURCES, agent_seconds
from .providers import Provider, SOL, ASTRA, FLASH, OPUS
from .sandbox import Sandbox, prepare_image, task_directory
from .session_user import acceptance_criteria


def instruction(task, data_root):
    if task['source']=='swe-bench':
        return json.loads((Path(data_root)/'swe-rows.json').read_text())[task['upstream_id']]['problem_statement']
    return (task_directory(task,data_root)/'instruction.md').read_text()


def initial_commit(box, directory):
    result = box.execute('git rev-parse HEAD',directory/'initial-head')
    return result['stdout'].strip() if result['exit_code']==0 else None


def oracle(task, box, data_root, directory):
    if task['source']=='swe-bench':
        row = json.loads((Path(data_root)/'swe-rows.json').read_text())[task['upstream_id']]
        patch = directory/'reference.patch'
        patch.write_text(row['patch'])
        box.upload(patch,'/reference.patch')
        result = box.execute('git apply /reference.patch',directory/'oracle')
    else:
        source = task_directory(task,data_root)/'solution'
        box.upload(source,'/solution')
        # Oracle may install dependencies; agent sandboxes remain offline.
        box.grading_network()
        result = box.execute('/bin/bash /solution/solve.sh',directory/'oracle',timeout=1800)
        # Avoid connecting the same network twice in grade().
        box.grading_network = lambda: None
    if result['exit_code']:
        raise RuntimeError('Reference solution failed to apply')


def preflight(root, data_root, run_root, concurrency=2, suite_path='suites/selection.json'):
    root, data_root, run_root = Path(root),Path(data_root),Path(run_root)
    suite = json.loads((root/suite_path).read_text())
    ledger = Ledger(run_root/'budget.sqlite')
    ledger.assert_reconciled()
    tasks = suite['tasks']
    def one(task):
        directory = run_root/'preflight'/task['id']
        if (directory/'result.json').exists():
            return json.loads((directory/'result.json').read_text())
        directory.mkdir(parents=True,exist_ok=True)
        save(directory/'task.json',task)
        images = prepare_image(task,data_root,directory/'build')
        results = {}
        try:
            for mode in ['gold','unchanged']:
                subdir = directory/mode
                box = Sandbox(**images,log_dir=subdir/'environment')
                try:
                    if mode=='gold': oracle(task,box,data_root,subdir)
                    results[mode] = grade(task,box,data_root,subdir/'grader',ledger,
                                          'preflight/'+task['id']+'/'+mode)
                    save(subdir/'result.json',results[mode])
                finally:
                    box.stop()
            passed = results['gold'].get('strict_success') is True and results['unchanged'].get('strict_success') is False
            # The negative control must execute successfully, not fail through a
            # missing dependency, missing tests or malformed judge response.
            passed = passed and all(v.get('grade_complete') is True for v in results.values())
            record = {"task_id":task['id'],"passed":passed,"controls":results,"image":images}
        except Exception as exc:
            record = {"task_id":task['id'],"passed":False,"error_type":type(exc).__name__}
            save(directory/'error-frames.json',traceback.format_list(traceback.extract_tb(exc.__traceback__)))
        save(directory/'result.json',record)
        inventory(directory)
        print(json.dumps({"preflight": task['id'],"passed":record['passed']}),flush=True)
        return record
    records = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in as_completed([pool.submit(one,t) for t in tasks]):
            records.append(future.result())
            save(run_root/'preflight-summary.json',{"complete":len(records)==len(tasks),"tasks":records,"budget":ledger.snapshot()})
    return len(records)==len(tasks) and all(r['passed'] for r in records)


def admitted_model(model, native, native_factory):
    """Sol and Flash on every path; Astra only through native Codex; Opus only with its agent factory."""
    return model in (SOL, FLASH) or (model == ASTRA and bool(native)) or (model == OPUS and native_factory is not None)


def trial_owner(prefix, model, trial_id, model_root):
    """Ledger owner of one trial attempt. Earlier attempts (under retired-attempts) stay charged to the arm,
    but the per-trial limit bounds this attempt alone, so a retry books under its own owner."""
    owner = prefix + model + '/' + trial_id
    earlier = len(list((Path(model_root).parent / 'retired-attempts').glob(trial_id + '-attempt-*')))
    return owner + '/attempt-%d' % (earlier + 1) if earlier else owner


def baseline(root, data_root, run_root, model, profile='baseline', concurrency=2, native=None, campaign=None,
             suite=None):
    root,data_root,run_root = Path(root),Path(data_root),Path(run_root)
    # Existing stock/hook NativeAgent construction remains the default. A
    # separately admitted proxy supplies both seams so constructor failures
    # can also drain/export an owner already registered during startup.
    native_factory = native.get('agent_factory') if native else None
    native_finalizer = native.get('agent_finalizer') if native else None
    if ((native_factory is None) != (native_finalizer is None)
            or native_factory is not None and
            (not callable(native_factory) or not callable(native_finalizer))):
        raise ValueError('An optional native factory requires its callable trial finalizer')
    # A treatment arm may pass the explicitly revised selection; the default
    # remains the frozen manifest in suites/selection.json.
    suite = suite if suite is not None else json.loads((root/'suites/selection.json').read_text())
    proof = json.loads((run_root/'preflight-summary.json').read_text())
    proven = {r['task_id']:r for r in proof['tasks']}
    if not proof['complete'] or any(not proven.get(t['id'],{}).get('passed') for t in suite['tasks']):
        raise RuntimeError('All selected tasks must pass both preflight controls')
    frozen_path=run_root/'frozen-suite.json'
    frozen=dict(suite,status='frozen')
    if frozen_path.exists() and json.loads(frozen_path.read_text())!=frozen:
        raise RuntimeError('Selected suite changed after freezing; start a separate benchmark operation')
    save(frozen_path,frozen)
    suite=frozen
    if profile != 'baseline':
        raise ValueError('Only the calibrated baseline profile supports live execution; other profiles are draft plans')
    if not admitted_model(model, native, native_factory):
        raise ValueError('Unsupported baseline model')
    config = dict(json.loads((root/'configs/profiles.json').read_text())['profiles'][profile])
    ledger = campaign['ledger'] if campaign else Ledger(run_root/'budget.sqlite')
    if not campaign:
        ledger.assert_reconciled()
    repeats = campaign['repetition_ids'] if campaign else list(range(1, config['repetitions']+1))
    if not repeats or len(set(repeats)) != len(repeats) or any(type(r) is not int or r < 1 for r in repeats):
        raise ValueError('Repetition IDs must be unique positive integers')
    config['repetitions'] = len(repeats)
    selected = [t for t in suite['tasks'] if profile in t['profiles']]
    sessions = [s for s in suite['sessions'] if profile in s['profiles']]
    by_id = {t['id']:t for t in suite['tasks']}
    units = [{'id': t['id'],'ticket_ids':[t['id']],'kind':'isolated'} for t in selected]
    units += [dict(s,kind='session') for s in sessions]
    jobs = [(unit,rep) for rep in repeats for unit in units]
    random.Random(20261009).shuffle(jobs)
    # Validate the real provider/tool/trace path on one actual suite trial before
    # expanding concurrency. This is part of the pass, not an extra repetition.
    # The sympy trial checks the provider trace first; a sessions-only suite starts with its first job.
    first=next((j for j in jobs if j[0]['id']=='swe-bench-sympy__sympy-12096' and j[1] == min(repeats)),jobs[0])
    jobs.remove(first)
    jobs.insert(0,first)
    # Reserve all worst-case trial caps conceptually before admitting a complete
    # model pass; per-request reservations still enforce the global hard limit.
    worst = config['repetitions']*(len(selected)*config['max_usd_per_task_trial']+
        len(sessions)*config['max_usd_per_session_trial']+(len(selected)+5*len(sessions))*config['max_usd_per_ticket_grading'])
    if campaign:
        # An explicit calibrated whole-arm funding hold covers all repetitions.
        # It is a financial stop, not a promise that every possible trajectory
        # fits. A bound/deadline stop remains an incomplete arm.
        if not campaign.get('calibrated_arm_cap_usd'):
            raise ValueError('Campaign requires an admitted whole-arm allocation')
    elif worst > ledger.snapshot()['remaining_usd']:
        raise BudgetExceeded('A complete model pass does not fit; no partial matrix dispatched')
    model_root = run_root/model
    model_root.mkdir(parents=True,exist_ok=True)
    if not (model_root/'manifest.json').exists():
        save(model_root/'manifest.json',{"suite":suite,"profile":profile,"settings":config,"model":model,
            "jobs":[{"unit":u['id'],"repeat":r} for u,r in jobs],"started_at":time.time(),
            "seed":20261009,"agent_scaffold":native['manifest']['harness'] if native else 'efficiency shell v1',
            "reasoning":'native CLI configuration; captured per request' if native else 'medium',
            "network":'agent offline except controller API gateway; grader package downloads allowed' if native else 'agent offline; grader package downloads allowed',
            "compaction":'stock native CLI policy' if native else False,
            "native_harness": native['manifest'] if native else None})
        with (model_root / 'dependencies.txt').open('w') as dependencies:
            subprocess.run(['python3', '-m', 'pip', 'freeze'], stdout=dependencies, check=True)
    def one(unit,rep):
        trial_id = unit['id']+'-r'+str(rep)
        directory = model_root/trial_id
        if (directory/'result.json').exists():
            return json.loads((directory/'result.json').read_text())
        directory.mkdir(parents=True,exist_ok=True)
        cap = config['max_usd_per_session_trial'] if unit['kind']=='session' else config['max_usd_per_task_trial']
        owner = trial_owner(campaign['owner_prefix'] if campaign else 'native-cli-20261009/' if native else '',
                            model, trial_id, model_root)
        results = []
        def finalize_native(agent):
            if native_finalizer is None:
                return
            try:
                native_finalizer(agent, owner=owner, directory=directory)
            except BaseException as exc:
                previous = directory/'result.json'
                if previous.exists():
                    save(directory/'interruption-before-native-finalizer.json',
                         json.loads(previous.read_bytes()))
                save(directory/'native-finalizer-error.json',{"error_type":type(exc).__name__,
                     "owner":owner,"paid_requests_not_replayed":True})
                save(directory/'result.json',{"trial_id":trial_id,"model":model,
                     "status":'interrupted',"error_type":type(exc).__name__,
                     "error_phase":'native_finalizer',"tickets":results})
                inventory(directory)
                raise
        if native:
            from .native_agent import NativeAgent
            # Long sessions: idle gaps and a reviewing user (efficiency_bench/session_user.py).
            day = {'workday': native['workday']} if native.get('workday') is not None else {}
            if native_factory is None:
                agent = NativeAgent(model,native['gateway'],owner,cap,directory,
                                    native['runtime'],native['gemini_aliases'],
                                    method=native['manifest'].get('method'),**day)
            else:
                try:
                    agent = native_factory(model,native['gateway'],owner,cap,directory,
                                           native['runtime'],native['gemini_aliases'],
                                           method=native['manifest'].get('method'),**day)
                except BaseException as exc:
                    save(directory/'result.json',{"trial_id":trial_id,"model":model,
                         "status":'interrupted',"error_type":type(exc).__name__,
                         "error_phase":'native_constructor',"tickets":results})
                    save(directory/'error-frames.json',traceback.format_list(traceback.extract_tb(exc.__traceback__)))
                    try:
                        finalize_native(None)
                    finally:
                        inventory(directory)
                    raise
        else:
            provider = Provider(model,ledger,model+'/'+trial_id,cap,directory/'provider')
            agent = Agent(provider,uuid.uuid4().hex)
        try:
            for index,task_id in enumerate(unit['ticket_ids']):
                task = by_id[task_id]
                subdir = directory/('ticket-%02d'%index)
                options = {'network': 'efficiency-native', 'mounts': agent.mounts} if native else {}
                box = Sandbox(**proven[task_id]['image'],log_dir=subdir/'environment',**options)
                base=None
                try:
                    base = initial_commit(box,subdir)
                    prompt = instruction(task,data_root)
                    if index:
                        prompt = 'Next ticket. The filesystem has been reset to this ticket\'s historical snapshot; your conversation history remains.\n'+prompt
                    save(subdir/'task.json',task)
                    save(subdir/'instruction.json',{"text":prompt})
                    seconds = agent_seconds(task, task_directory(task,data_root), config['max_task_seconds'])
                    if hasattr(agent,'current_base'):agent.current_base=base  # A reviewing user diffs against it.
                    if hasattr(agent,'current_criteria'):agent.current_criteria=acceptance_criteria(task_directory(task,data_root))
                    record = agent.ticket(prompt,box,subdir,seconds)
                    if base: box.patch(subdir/'candidate.patch',base)
                    if base:
                        # Native Atlas uses HEAD as its baseline. Preserve edits
                        # while restoring that baseline if an agent committed.
                        normalize=box.execute('git reset --mixed '+base,subdir/'normalize-head')
                        if normalize['exit_code']:raise RuntimeError('Unable to restore grader base commit')
                    if task['source'] in NATIVE_VERIFIER_SOURCES:
                        snapshot = box.execute('tar --exclude=.git -czf /tmp/efficiency-workspace.tar.gz -C '+box.workspace+' .',subdir/'snapshot',timeout=180)
                        if snapshot['exit_code']:
                            raise RuntimeError('Workspace artifact collection failed')
                        box.download('/tmp/efficiency-workspace.tar.gz',subdir/'workspace.tar.gz')
                    record['grade'] = grade(task,box,data_root,subdir/'grader',ledger,owner+'/grade-'+str(index))
                    record['task_id'] = task_id
                    results.append(record)
                    save(subdir/'result.json',record)
                    inventory(subdir)
                finally:
                    # Keep partial solutions on failed API calls as well. A
                    # completed grader may reset the workspace, so never
                    # overwrite the patch captured before grading.
                    try:
                        if base and not (subdir/'candidate.patch').exists():
                            box.patch(subdir/'candidate.patch',base)
                        if task['source'] in NATIVE_VERIFIER_SOURCES and not (subdir/'workspace.tar.gz').exists():
                            snapshot=box.execute('tar --exclude=.git -czf /tmp/efficiency-workspace.tar.gz -C '+box.workspace+' .',subdir/'failed-snapshot',timeout=180)
                            if snapshot['exit_code']==0:box.download('/tmp/efficiency-workspace.tar.gz',subdir/'workspace.tar.gz')
                    except Exception as exc:
                        save(subdir/'artifact-error.json',{"type":type(exc).__name__})
                    box.stop()
            outcome = {"trial_id":trial_id,"model":model,"kind":unit['kind'],"tickets":results,
                       "strict_success": all(t['grade']['strict_success'] for t in results),
                       "status": 'interrupted' if native and any(t['agent_status']!='finished' for t in results) else 'completed'}
        except Exception as exc:
            outcome = {"trial_id":trial_id,"model":model,"status":'interrupted',"error_type":type(exc).__name__,"tickets":results}
            save(directory/'result.json',outcome)
            save(directory/'error-frames.json',traceback.format_list(traceback.extract_tb(exc.__traceback__)))
            inventory(directory)
            raise
        finally:
            if native_finalizer is not None:
                finalize_native(agent)
                inventory(directory)
        save(directory/'result.json',outcome)
        inventory(directory)
        print(json.dumps({"model":model,"trial":trial_id,"status":outcome['status'],"strict_success":outcome['strict_success'],"budget":ledger.snapshot()}),flush=True)
        return outcome
    records=[one(*jobs[0])]
    first_dir=model_root/records[0]['trial_id']/'provider'
    requests=list(first_dir.glob('*.request.json'))
    if records[0]['status']!='completed' or not requests:
        raise RuntimeError('Initial provider trial did not complete; matrix not expanded')
    for request in requests:
        prefix=request.name.removesuffix('.request.json')
        row=json.loads(request.read_text())
        if native and not row.get('paid',True):continue
        # An unbilled upstream rejection (Claude: 429/529 before generation) has no receipt.
        if (first_dir/(prefix+'.rejected.json')).exists():continue
        if not all((first_dir/(prefix+suffix)).exists() for suffix in ['.response.json','.receipt.json']):
            raise RuntimeError('Initial provider trace is incomplete; matrix not expanded')
    save(model_root/'initial-trace-check.json',{"passed":True,"trial_id":records[0]['trial_id'],"requests":len(requests)})
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in as_completed([pool.submit(one,u,r) for u,r in jobs[1:]]):
            records.append(future.result())
            save(model_root/'summary.json',{"complete":len(records)==len(jobs),"trials":records,"budget":ledger.snapshot()})
    return records


def sequence(root,data_root,run_root):
    """OpenAI first, Google second. Never switch providers after a partial pass."""
    run_root = Path(run_root)
    if not preflight(root,data_root,run_root):
        save(run_root/'status.json',{"state":'preflight_failed',"baseline_started":False})
        return 2
    # Freeze only after the whole reviewed selection passes both controls. This
    # signed content snapshot belongs with artifacts; Git promotion is separate.
    suite_path = Path(root)/'suites/selection.json'
    suite = json.loads(suite_path.read_text())
    suite['status'] = 'frozen'
    save(run_root/'frozen-suite.json',suite)
    if not os.environ.get('OPENAI_API_KEY') and not os.environ.get('EFFICIENCY_OPENAI_KEY_FILE'):
        save(run_root/'status.json',{"state":'waiting_for_openai_key',"baseline_started":False})
        return 3
    for model in (SOL,FLASH):
        save(run_root/'status.json',{"state":'running',"model":model})
        records=baseline(root,data_root,run_root,model)
        if any(r['status']!='completed' for r in records):
            save(run_root/'status.json',{"state":'incomplete',"model":model})
            return 4
    save(run_root/'status.json',{"state":'completed',"models":[SOL,FLASH],"budget":Ledger(run_root/'budget.sqlite').snapshot()})
    inventory(run_root)
    return 0
