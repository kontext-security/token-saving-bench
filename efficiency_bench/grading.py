"""Native grading with explicit completeness guards; no success inferred from prose."""

import importlib.util
import json
from pathlib import Path
import types

from .artifacts import save
from .harbor_tasks import (HARBOR_SOURCES, NATIVE_VERIFIER_SOURCES, JudgeRelay, task_config,
                           verifier_environment)
from .providers import Provider, JUDGE
from .sandbox import task_directory
from .verifier_capture import install_capture


def atlas_guard(comparison, rubrics, relevant):
    filtered = comparison.get('filtered_comparison',{})
    full = comparison.get('full_comparison',{})
    seen = set()
    for key in ('pass_to_pass','pass_to_fail','fail_to_pass','fail_to_fail','missing_to_pass','missing_to_fail'):
        seen.update(filtered.get(key,[]))
    # Native filtering permits substrings, which cannot prove that a nested
    # test or a similarly named test actually ran. Match exact names or complete
    # node IDs with a file/package prefix for this additional completeness guard.
    def matches(name, short):
        return name==short or name.endswith('::'+short) or name.endswith('/'+short)
    names = [t['name'] for t in relevant.get('tests',[]) if t.get('name')]
    missing = [r for r in names if not any(matches(n,r) for n in seen)]
    test_complete = bool(names) and not missing
    items = rubrics.get('rubric_scores',[])
    mandatory = [r for r in items if r.get('importance')=='must have']
    rubric_complete = bool(mandatory) and all(r.get('evaluable') is True for r in mandatory)
    return {"relevant_tests_complete": test_complete, "mandatory_rubrics_complete": rubric_complete,
            "missing_relevant_tests":missing,
            "full_suite_regressions": len(full.get('pass_to_fail',[]))+len(full.get('missing_to_fail',[])),
            "full_suite_missing": len(full.get('pass_to_missing',[]))+len(full.get('fail_to_missing',[]))}


def grade(task, sandbox, data_root, directory, ledger=None, owner=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sandbox.grading_network()
    if task['source']=='swe-bench':
        from swebench.harness.utils import make_test_spec
        from swebench.harness.grading import get_eval_report
        row = json.loads((Path(data_root)/'swe-rows.json').read_text())[task['upstream_id']]
        spec = make_test_spec(row)
        script = directory/'eval.sh'
        script.write_text(spec.eval_script)
        sandbox.upload(script,'/eval.sh')
        result = sandbox.execute('/bin/bash /eval.sh 2>&1', directory/'test', timeout=1800)
        # Official parser expects the textual full combined test log.
        log = directory/'test_output.txt'
        log.write_text(result['stdout']+'\n'+result['stderr'])
        report = get_eval_report(spec, {"instance_id": task['upstream_id'],"model_patch": 'captured separately'}, str(log), include_tests_status=True)
        save(directory/'native_report.json',report)
        native = report[task['upstream_id']]
        complete = result['exit_code'] not in (124,137) and bool(native.get('tests_status'))
        return {"native_success": bool(native['resolved']), "strict_success": bool(native['resolved']) and complete,
                "grade_complete": complete, "method": 'pinned official SWE-bench F2P/P2P parser'}
    root = task_directory(task,data_root)
    sandbox.upload(root/'tests','/tests')
    sandbox.execute('mkdir -p /logs/verifier',directory/'mkdir')
    if task['source'] in NATIVE_VERIFIER_SOURCES:
        return native_verifier_grade(task, sandbox, root, directory, ledger, owner)
    # Run the exact upstream programmatic portion, then the exact rubric
    # evaluator on the controller. Only its API transport and file paths change;
    # this keeps provider credentials and usage receipts outside the sandbox.
    marker = '# ── Rubric evaluation (LLM-graded)'
    text = (root/'tests/test.sh').read_text()
    if text.count(marker)!=1:
        raise RuntimeError('Unknown Atlas grading layout')
    script = directory/'programmatic.sh'
    script.write_text(text.split(marker)[0])
    sandbox.upload(script,'/programmatic.sh')
    go_task=task.get('repository')=='grafana_k6'
    command='/bin/bash /programmatic.sh'
    if go_task:
        install_capture(sandbox,directory)
        command='PATH=/efficiency-verifier-tools:$PATH '+command
    result = sandbox.execute(command,directory/'test',timeout=7200)
    if go_task:
        # An outer timeout can stop the native script before its cleanup hook.
        # Recover any remaining stream without changing or deleting its bytes.
        sandbox.execute('/bin/bash /efficiency-capture-rm.sh --capture-only /tmp/tmp.*',
                        directory/'recover-streams',timeout=60)
        sandbox.execute('go version; (chromium --version || chromium-browser --version) 2>/dev/null',
                        directory/'grader-versions',timeout=30)
    sandbox.download('/logs/verifier',directory/'native')
    capture_ok=not (directory/'native/capture-error.txt').exists()
    raw_streams=list((directory/'native/raw-tests').rglob('*.ndjson'))
    return atlas_rubric_grade(root, directory, ledger, owner, result['exit_code'], capture_ok,
                              go_task, raw_streams)


def native_verifier_grade(task, sandbox, root, directory, ledger, owner):
    """Run the task's own /tests/test.sh and read /logs/verifier/reward.txt (Terminal-Bench and Harbor tasks).

    A verifier that declares a judge (AA-LCR) reaches it only through a JudgeRelay on the controller."""
    relay = None
    try:
        declared = (task_config(root).get('verifier') or {}).get('env') if task['source'] in HARBOR_SOURCES else None
        if declared:
            relay = JudgeRelay(ledger, owner, directory/'judge', model=declared.get('MODEL_NAME'))
        env = verifier_environment(root, relay) if relay else None
        result = sandbox.execute('/bin/bash /tests/test.sh',directory/'test',timeout=1800,env=env)
    finally:
        if relay is not None:
            relay.close()
    sandbox.download('/logs/verifier',directory/'native')
    reward = directory/'native/reward.txt'
    try:
        value = float(reward.read_text()) if reward.exists() else None
    except ValueError:
        value = None
    complete = value is not None and result['exit_code'] not in (124,137)
    if task['source'] == 'terminal-bench':
        method = 'pinned native Terminal-Bench verifier'
    else:
        method = 'pinned Harbor %s verifier' % task['source']
    grade = {"native_success": value==1, "strict_success": value==1 and complete,
             "grade_complete": complete, "method": method}
    if task['source'] in HARBOR_SOURCES:
        grade['reward'] = value  # The source's own score; strict success is reward 1.
    if relay is not None:
        # Not 'judge_model': that key marks Atlas rubric grades (arm_run.bind_flash_judge).
        grade['verifier_judge_model'] = relay.model
        grade['verifier_judge_calls'] = relay.sequence
    return grade


def atlas_rubric_grade(root, directory, ledger, owner, exit_code, capture_ok, go_task, raw_streams, suffix=''):
    """Upstream rubric evaluation and the final Atlas grade from saved programmatic results."""
    spec = importlib.util.spec_from_file_location('native_atlas_rubrics',root/'tests/evaluate_rubrics.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TESTS_DIR = str(root/'tests')
    patch = (directory/'native/agent.patch').read_text()
    if not patch.strip():
        # Native Atlas rejects an empty patch before test comparison. This is
        # a definitive no-solution outcome, rather than a missing-dependency
        # error. No rubric API requests are needed to reject it.
        save(directory/'native/reward.json',{"reward":0.0,"overall_pass":False,"reason":'empty patch'})
        return {"native_success":False,"strict_success":False,"grade_complete":capture_ok,
                "tests_executed":False,"reason":'empty patch rejected by native Atlas',
                "method":'native Atlas empty-patch rejection'}
    if ledger is None:
        return {"grade_complete": False,"tests_only": True,"reason": 'Rubric evaluator not invoked'}
    provider = Provider(JUDGE,ledger,owner,2,directory/('judge'+suffix),'grading')
    class Completions:
        def create(self, model, messages, **kwargs):
            response = provider.call([{"role": 'user',"parts": [{"text":messages[1]['content']}]}],
                                     messages[0]['content'],max_output=8192)
            parts = response.get('candidates',[{}])[0].get('content',{}).get('parts',[])
            text = ''.join(p.get('text','') for p in parts if not p.get('thought'))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])
    # Disable native retries: any ambiguous paid call halts the whole run. A
    # malformed successful judge response remains an unevaluable rubric.
    def one_call(client, model, system_prompt, user_content):
        return client.chat.completions.create(model=model,messages=[{"role":"system","content":system_prompt},
            {"role":"user","content":user_content}]).choices[0].message.content
    module.llm_call = one_call
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
    rubrics = json.loads((root/'tests/rubrics.json').read_text())
    rubric_list = rubrics if isinstance(rubrics,list) else rubrics.get('rubrics',[])
    rubric_result = module.evaluate_rubrics(client,JUDGE,(root/'tests/prompt.txt').read_text(),patch,rubric_list)
    save(directory/('native/rubrics_results%s.json' % suffix),rubric_result)
    comparison = json.loads((directory/'native/comparison_results.json').read_text())
    guard = atlas_guard(comparison,rubric_result,json.loads((root/'tests/relevant_test_names.json').read_text()))
    modified = json.loads((directory/'native/test_files_modified.json').read_text())
    native_success = comparison.get('tests_reward')==1 and rubric_result.get('must_have_pass') is True
    save(directory/('native/reward%s.json' % suffix),{"reward":1.0 if native_success else 0.0,
        "tests_reward":comparison.get('tests_reward',0),"must_have_pass":rubric_result.get('must_have_pass',False),
        "rubrics_agg_score":rubric_result.get('agg_score',0),"overall_pass":native_success})
    artifacts_complete=capture_ok and (not go_task or len(raw_streams)>=2)
    complete = guard['relevant_tests_complete'] and guard['mandatory_rubrics_complete'] and exit_code not in (124,137) and artifacts_complete
    return {"native_success":native_success,"strict_success": native_success and complete and not modified['test_files_modified'],
            "grade_complete":complete,"artifacts_complete":artifacts_complete,"guards":guard,"rubrics_agg_score":rubric_result.get('agg_score'),
            "method": 'native Atlas relevant tests plus mandatory rubrics; fixed Gemini 3.1 Pro judge',
            "judge_model": JUDGE}


def regrade_atlas_rubrics(task, data_root, directory, ledger, owner, attempt):
    """Re-run only the rubric judge on a saved Atlas solution; earlier files stay untouched."""
    directory = Path(directory)
    test = json.loads((directory/'test.json').read_text())
    return atlas_rubric_grade(task_directory(task,data_root), directory, ledger, owner, test['exit_code'],
        not (directory/'native/capture-error.txt').exists(), task.get('repository')=='grafana_k6',
        list((directory/'native/raw-tests').rglob('*.ndjson')), suffix='-regrade-%d' % attempt)
