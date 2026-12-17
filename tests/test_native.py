import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from efficiency_bench.budget import Ledger
from efficiency_bench.native_gateway import NativeGateway, stream_response
from efficiency_bench.native_agent import session_id, NativeAgent
from efficiency_bench.providers import SOL, FLASH


class NativeTests(unittest.TestCase):
    def test_sse_usage_is_native_and_raw_tool_events_are_not_a_usage_estimate(self):
        payload = b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        payload += b'data: {"type":"response.completed","response":{"usage":{"input_tokens":100,"output_tokens":20},"output":[]}}\n\n'
        usage, native = stream_response(payload, SOL)
        self.assertEqual(usage, {'input_tokens':100,'output_tokens':20})
        self.assertEqual(native['output'], [])
        usage, _ = stream_response(b'data: {"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":5,"thoughtsTokenCount":9}}\n', FLASH)
        self.assertEqual(usage['thoughtsTokenCount'],9)
        with self.assertRaises(ValueError):stream_response(b'{"error":{"code":400}}',FLASH)

    def test_native_session_identity_can_be_reused_across_fresh_filesystems(self):
        self.assertEqual(session_id('{"type":"thread.started","thread_id":"same-thread"}\n',SOL),'same-thread')
        self.assertEqual(session_id('{"type":"init","session_id":"same-session"}\n',FLASH),'same-session')
        self.assertIsNone(session_id('unstructured CLI failure',SOL))

    def test_failed_request_retains_full_exposure_and_is_never_replayed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);key=root/'key';key.write_text('fake-test-key')
            ledger=Ledger(root/'budget.sqlite',10,1)
            gateway=NativeGateway(SOL,ledger,bind='127.0.0.1',port=0,key_file=key)
            try:
                endpoint=gateway.register('trial',3,root/'provider')
                route=endpoint.split('/api/')[1]
                handler=Mock(path='/api/'+route+'/v1/responses',command='POST',headers={'X-OpenAI-Internal-Codex-Responses-Lite':'true','Authorization':'placeholder'})
                payload=json.dumps({'model':SOL,'input':'hello','max_output_tokens':100}).encode()
                response=Mock(status_code=400,headers={'Content-Type':'application/json'})
                response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False)
                response.iter_content.return_value=[b'{"error":{"code":"context_length_exceeded"}}']
                requests=types.SimpleNamespace(request=Mock(return_value=response))
                with patch.dict(sys.modules,{'requests':requests}):
                    gateway.handle(handler,payload)
                    gateway.handle(handler,payload)
                self.assertEqual(requests.request.call_count,1)
                self.assertEqual(requests.request.call_args.kwargs['headers']['X-OpenAI-Internal-Codex-Responses-Lite'],'true')
                captured=json.loads((root/'provider/call-0001.request.json').read_text())
                self.assertNotIn('Authorization',captured['forwarded_headers_without_credentials'])
                snapshot=ledger.snapshot()
                self.assertEqual(snapshot['calls_by_state']['settled']['count'],1)
                self.assertGreater(snapshot['model_and_grading_upper_usd'],0)
                self.assertFalse(list((root/'provider').glob('*.receipt.json')))
                self.assertEqual((root/'provider/call-0001.response.bin').read_bytes(),b'{"error":{"code":"context_length_exceeded"}}')
                self.assertEqual(json.loads((root/'provider/call-0001.http.json').read_text())['status'],400)
                ledger.assert_reconciled()
            finally:gateway.close()

    @patch.dict('os.environ', GOOGLE_CLOUD_PROJECT='example-project')
    def test_gateway_refuses_model_substitution_before_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            gateway=NativeGateway(FLASH,Ledger(Path(temp)/'budget.sqlite',10,1),bind='127.0.0.1',port=0)
            try:
                with self.assertRaises(ValueError):gateway.destination('/v1/models/gemini-3-pro:generateContent',{})
                target=gateway.destination('/v1/models/'+FLASH+':streamGenerateContent?alt=sse',{})
                self.assertIn('/projects/example-project/locations/global/',target)
                self.assertIn(FLASH,target)
            finally:gateway.close()

    def test_funded_campaign_cutoff_refuses_generation_without_charging(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = Ledger(root / 'budget.sqlite', 10, 1)
            gateway = NativeGateway(SOL, ledger, bind='127.0.0.1', port=0,
                                    campaign_runtime_seconds=60)
            try:
                endpoint = gateway.register('trial', 3, root / 'provider')
                gateway.campaign_deadline = 0
                handler = Mock(path=endpoint[len(gateway.url):] + '/v1/responses',
                               command='POST', headers={})
                requests = types.SimpleNamespace(request=Mock())
                with patch.dict(sys.modules, {'requests': requests}):
                    gateway.handle(handler, json.dumps({'model': SOL, 'input': 'test'}).encode())
                requests.request.assert_not_called()
                self.assertEqual(ledger.snapshot()['model_and_grading_upper_usd'], 0)
                proof = json.loads((root / 'provider/call-0001.admission-error.json').read_text())
                self.assertFalse(proof['dispatched'])
                self.assertIn('campaign cutoff', proof['message'])
            finally: gateway.close()

    def test_resume_uses_the_original_codex_thread_and_no_real_key(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);gateway=Mock()
            gateway.register.return_value='http://gateway/api/opaque'
            agent=NativeAgent(SOL,gateway,'trial',20,root,'/runtime',[])
            box=Mock()
            box.execute.return_value={'exit_code':0,'stdout':'{"type":"thread.started","thread_id":"thread-1"}\n','stderr':''}
            agent.ticket('first ticket',box,root/'first',60)
            agent.ticket('fresh snapshot, second ticket',box,root/'second',60)
            self.assertIn('resume thread-1',box.execute.call_args.args[0])
            self.assertIn('CODEX_API_KEY=controller-placeholder',box.execute.call_args.args[0])
            self.assertEqual(agent.session,'thread-1')
            self.assertTrue(all('/opt/efficiency-secrets' not in str(m) for m in agent.mounts))


if __name__ == '__main__':unittest.main()
