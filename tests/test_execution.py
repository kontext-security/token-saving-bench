from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
import copy
import subprocess
import os
import shutil
import shlex
import sqlite3
import hashlib
from unittest.mock import Mock,patch

from efficiency_bench.agent import Agent
from efficiency_bench.artifacts import inventory,save,sqlite_backup
from efficiency_bench.budget import Ledger,BudgetExceeded
from efficiency_bench.grading import atlas_guard
from efficiency_bench.providers import SOL,FLASH,Provider,usage_cost,request_upper
from efficiency_bench.report import report
from efficiency_bench.sandbox import Sandbox,atlas_workspace
from efficiency_bench.verifier_capture import RM_CAPTURE


class ExecutionTests(unittest.TestCase):
    def test_report_keeps_conservative_interruption_cost_separate_from_native_usage(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ledger=Ledger(root/'budget.sqlite',10,1)
            identifier=ledger.reserve('model/task','agent',.44,1)
            ledger.settle(identifier,.44,{'native_usage_available':False,'reason':'Interrupted process; full reservation counted'})
            result=report(root)
            self.assertEqual(result['usage_by_model_and_purpose'],{})
            self.assertEqual(result['requests_without_native_usage'],[{'reservation':identifier,'owner':'model/task',
                'conservative_upper_usd':.44,'native_usage_available':False}])

    def test_archive_backup_includes_live_wal_and_keeps_published_bytes_stable(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=sqlite3.connect(root/'ledger.sqlite')
            try:
                source.execute('PRAGMA journal_mode=WAL')
                source.execute('CREATE TABLE receipts (id INTEGER, amount REAL)')
                source.execute('INSERT INTO receipts VALUES (1, 4.179212)')
                source.commit()
                self.assertTrue((root/'ledger.sqlite-wal').exists())
                backup=root/'archive.sqlite'
                sqlite_backup(root/'ledger.sqlite',backup)
                digest=hashlib.sha256(backup.read_bytes()).hexdigest()
                reader=sqlite3.connect(backup)
                try:
                    self.assertEqual(reader.execute('PRAGMA integrity_check').fetchone()[0],'ok')
                    self.assertEqual(reader.execute('PRAGMA journal_mode').fetchone()[0],'delete')
                    self.assertEqual(reader.execute('SELECT * FROM receipts').fetchall(),[(1,4.179212)])
                finally:
                    reader.close()
            finally:
                source.close()
            self.assertEqual(hashlib.sha256(backup.read_bytes()).hexdigest(),digest)
            self.assertFalse(list(root.glob('archive.sqlite-*')))
            self.assertFalse(list(root.glob('*.tmp')))

    def test_grader_preserves_the_agent_process_allowance(self):
        with tempfile.TemporaryDirectory() as temp:
            def fake_command(args,**kwargs):
                if args[1]=='inspect':return '[]'
                if args[1]=='commit':return 'sha256:captured'
                return 'container'
            with patch('efficiency_bench.sandbox.command',side_effect=fake_command) as call, \
                 patch('efficiency_bench.sandbox.subprocess.run'):
                box=Sandbox('sha256:initial','/src',16,16384,Path(temp),pids_limit=32768)
                box.grading_network()
            launches=[c.args[0] for c in call.call_args_list if c.args[0][1]=='run']
            self.assertEqual(len(launches),2)
            self.assertTrue(all(args[args.index('--pids-limit')+1]=='32768' for args in launches))
            self.assertEqual(box.pids_limit,32768)

    def test_atlas_uses_each_native_workspace_instead_of_a_common_default(self):
        for path in ['/code','/app','/workspace','/grafana','/src']:
            self.assertEqual(atlas_workspace({'mount_path':path}),path)
        for config in [{},{'mount_path':'code'},{'mount_path':'/'},{'mount_path':'/app/../root'}]:
            with self.assertRaises(ValueError):atlas_workspace(config)

    def test_parallel_reservations_never_overbook_global_ceiling(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger=Ledger(Path(temp)/'budget.sqlite',10,1)
            def claim(i):
                try: return ledger.reserve(str(i),'agent',2,10)
                except BudgetExceeded:return None
            with ThreadPoolExecutor(max_workers=8) as pool:
                claimed=list(pool.map(claim,range(20)))
            self.assertEqual(sum(c is not None for c in claimed),4)
            self.assertEqual(ledger.snapshot()['remaining_usd'],1)

    def test_ambiguous_request_keeps_cost_and_blocks_new_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger=Ledger(Path(temp)/'budget.sqlite',10,1)
            identifier=ledger.reserve('trial','agent',2,3)
            ledger.uncertain(identifier)
            self.assertEqual(ledger.snapshot()['remaining_usd'],7)
            with self.assertRaises(BudgetExceeded):ledger.reserve('other','agent',.1,3)

    def test_restart_refuses_a_crashed_pending_request(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger=Ledger(Path(temp)/'budget.sqlite',10,1)
            identifier=ledger.reserve('trial','agent',2,3)
            with self.assertRaises(BudgetExceeded):ledger.assert_reconciled()
            ledger.settle(identifier,.2,{})
            ledger.assert_reconciled()

    def test_settlement_release_and_per_trial_cap_survive_reopen(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'budget.sqlite'
            ledger=Ledger(path,10,1)
            identifier=ledger.reserve('trial','agent',2,3)
            ledger.settle(identifier,.2,{'usage':'preserved'})
            ledger=Ledger(path,10,1)
            self.assertEqual(ledger.snapshot()['remaining_usd'],8.8)
            with self.assertRaises(BudgetExceeded):ledger.reserve('trial','agent',3,3)
            with self.assertRaises(ValueError):Ledger(path,1000,80)

    def test_price_thresholds_and_reasoning_not_double_counted(self):
        receipt=usage_cost(SOL,{'input_tokens':300000,'output_tokens':1000,
            'input_tokens_details':{'cached_tokens':100000,'cache_write_tokens':50000},
            'output_tokens_details':{'reasoning_tokens':700}})
        self.assertAlmostEqual(receipt['upper_usd'],.885)
        flash=usage_cost(FLASH,{'promptTokenCount':100000,'cachedContentTokenCount':50000,
                            'candidatesTokenCount':100,'thoughtsTokenCount':900})
        self.assertAlmostEqual(flash['upper_usd'],.045)
        self.assertEqual(flash['output_tokens'],1000)
        self.assertGreater(request_upper(SOL,{'input':'x'*300000},8192),receipt['upper_usd'])

    def test_empty_tests_and_unevaluable_mandatory_rubrics_cannot_pass(self):
        relevant={'tests':[{'name':'test_real'}]}
        comparison={'filtered_comparison':{},'full_comparison':{}}
        rubrics={'rubric_scores':[{'importance':'must have','evaluable':False,'passes':True}]}
        guard=atlas_guard(comparison,rubrics,relevant)
        self.assertFalse(guard['relevant_tests_complete'])
        self.assertFalse(guard['mandatory_rubrics_complete'])
        comparison['filtered_comparison']={'pass_to_pass':['file.py::test_real']}
        rubrics['rubric_scores'][0]['evaluable']=True
        guard=atlas_guard(comparison,rubrics,relevant)
        self.assertTrue(guard['relevant_tests_complete'])
        self.assertTrue(guard['mandatory_rubrics_complete'])

    def test_parent_and_similarly_named_tests_do_not_prove_missing_cases_executed(self):
        rubrics={'rubric_scores':[{'importance':'must have','evaluable':True}]}
        for seen,required in [('less than tests','less than tests 2'),
                              ('pkg/TestLocator','TestLocator/Check')]:
            comparison={'filtered_comparison':{'pass_to_pass':[seen]}}
            guard=atlas_guard(comparison,rubrics,{'tests':[{'name':required}]})
            self.assertFalse(guard['relevant_tests_complete'])
            self.assertEqual(guard['missing_relevant_tests'],[required])

    def test_native_go_stream_is_retained_while_original_cleanup_still_deletes_it(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            root=Path(temp)
            source=root/'go-output.json'
            payload=b'{"Time":"now","Action":"output","Output":"failure details"}\n'+b'x'*2000000
            source.write_bytes(payload)
            script=root/'rm'
            script.write_text(RM_CAPTURE.replace('/logs/verifier',str(root/'verifier')))
            subprocess.run(['/bin/bash',str(script),'-f',str(source)],check=True)
            self.assertFalse(source.exists())
            copies=list((root/'verifier/raw-tests').rglob('*.ndjson'))
            self.assertEqual(len(copies),1)
            self.assertEqual(copies[0].read_bytes(),payload)

    def test_interrupted_go_stream_is_preserved_without_deleting_source(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            root=Path(temp)
            source=root/'go-output.json'
            payload=b'{"Action":"output","Output":"partial stream"}\n'
            source.write_bytes(payload)
            script=root/'rm'
            script.write_text(RM_CAPTURE.replace('/logs/verifier',str(root/'verifier')))
            subprocess.run(['/bin/bash',str(script),'--capture-only',str(source)],check=True)
            self.assertEqual(source.read_bytes(),payload)
            copies=list((root/'verifier/raw-tests').rglob('*.ndjson'))
            self.assertEqual(len(copies),1)
            self.assertEqual(copies[0].read_bytes(),payload)

    def test_capture_supports_busybox_mktemp_template_restrictions(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            root=Path(temp)
            real_mktemp=shutil.which('mktemp')
            utility=root/'bin/mktemp';utility.parent.mkdir()
            utility.write_text('#!/bin/bash\ncase "${@: -1}" in\n'
                '*XXXXXX) exec '+shlex.quote(real_mktemp)+' "$@" ;;\n'
                '*) printf "%s\\n" "Invalid BusyBox template" >&2; exit 1 ;;\nesac\n')
            utility.chmod(0o755)
            source=root/'go-output.json'
            payload=b'{"Action":"pass","Test":"real test"}\n'
            source.write_bytes(payload)
            script=root/'rm';script.write_text(RM_CAPTURE.replace('/logs/verifier',str(root/'verifier')))
            environment=dict(os.environ,PATH=str(utility.parent)+os.pathsep+os.environ['PATH'])
            subprocess.run(['/bin/bash',str(script),'-f',str(source)],env=environment,check=True)
            copies=list((root/'verifier/raw-tests').rglob('*.ndjson'))
            self.assertEqual(len(copies),1)
            self.assertEqual(copies[0].read_bytes(),payload)
            self.assertFalse((root/'verifier/capture-error.txt').exists())

    def test_inventory_preserves_large_binary_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            payload=b'\x00\xff'+b'x'*2000000
            (root/'stdout.bin').write_bytes(payload)
            save(root/'meta.json',{'trace':'完整'})
            inventory(root)
            index=json.loads((root/'inventory.json').read_text())
            item=next(x for x in index['files'] if x['path']=='stdout.bin')
            self.assertEqual(item['bytes'],len(payload))
            self.assertEqual((root/'stdout.bin').read_bytes(),payload)

    def test_agent_sends_full_large_tool_result_and_retains_session_history(self):
        with tempfile.TemporaryDirectory() as temp:
            class FakeProvider:
                model=SOL
                def __init__(self):self.calls=[]
                def call(self,history,system,tools):
                    self.calls.append(copy.deepcopy(history))
                    if len(self.calls)==1:
                        return {'status':'completed','output':[{'type':'function_call','name':'shell',
                            'call_id':'tool1','arguments':json.dumps({'command':'cat logs'})}]}
                    return {'status':'completed','output':[{'type':'message','role':'assistant',
                        'content':[{'type':'output_text','text':'Done'}]}]}
            provider=FakeProvider()
            box=Mock()
            box.execute.return_value={'exit_code':0,'stdout':'x'*2000000,'stderr':''}
            agent=Agent(provider,'stable-trial')
            agent.ticket('first',box,Path(temp)/'first',60)
            output=next(i['output'] for i in provider.calls[1] if i.get('type')=='function_call_output')
            self.assertEqual(len(json.loads(output)['stdout']),2000000)
            agent.ticket('second filesystem snapshot',box,Path(temp)/'second',60)
            self.assertIn('first',[i.get('content') for i in provider.calls[2]])
            self.assertTrue(any(i.get('type')=='function_call_output' for i in provider.calls[2]))

    def test_missing_native_usage_persists_response_and_holds_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            provider=Provider.__new__(Provider)
            provider.model=SOL
            provider.ledger=Ledger(root/'budget.sqlite',10,1)
            provider.owner='trial';provider.owner_limit=3
            provider.log_dir=root/'api';provider.category='agent';provider.sequence=0
            provider.client=Mock()
            provider.client.responses.create.return_value.model_dump.return_value={'output':[], 'status':'completed'}
            provider.client.responses.create.return_value._request_id='test-request-id'
            with self.assertRaises(RuntimeError):provider.call([{'role':'user','content':'test'}],'system')
            self.assertTrue((root/'api/call-0001.response.json').exists())
            states=provider.ledger.snapshot()['calls_by_state']
            self.assertEqual(states['unknown']['count'],1)
            with self.assertRaises(BudgetExceeded):provider.call([],'next')
            self.assertEqual(provider.client.responses.create.call_count,1)
