"""Same simple shell agent on both providers; raw full-history baseline."""

import json
import time
from .artifacts import save
from .providers import SOL


PARAMETERS = {"type": 'object', "properties": {"command": {"type": 'string'}},
              "required": ['command'], "additionalProperties": False}
SYSTEM = ('You are solving software and terminal tasks in an isolated Linux container. '
          'Use the shell tool to inspect files, edit code, and run checks. Each command runs '
          'in a fresh shell in the workspace; filesystem changes persist. '
          'Do not modify tests or grader infrastructure. Do not seek reference solutions. '
          'When finished, give a short final answer. Complete the task rather than only explaining it.')


class Agent:
    def __init__(self, provider, conversation_id):
        self.provider = provider
        self.history = []
        # Run-specific first instruction separates the prefix, but cache isolation
        # is not claimed: provider receipts are the evidence.
        self.system = 'Run identifier: ' + conversation_id + '\n' + SYSTEM

    def ticket(self, instruction, sandbox, output_dir, seconds, max_steps=150):
        sol = self.provider.model == SOL
        self.history.append({"role": 'user', "content": instruction} if sol else
                            {"role": 'user', "parts": [{"text": instruction}]})
        tool = ({"type": 'function', "name": 'shell', "description": 'Execute a shell command in the workspace.',
                 "parameters": PARAMETERS, "strict": True} if sol else
                {"name": 'shell', "description": 'Execute a shell command in the workspace.', "parameters": PARAMETERS})
        start = time.monotonic()
        outcome = 'step_limit'
        for step in range(max_steps):
            if time.monotonic()-start >= seconds:
                outcome = 'timeout'
                break
            response = self.provider.call(self.history, self.system, [tool])
            if sol:
                items = response.get('output', [])
                self.history.extend(items)
                calls = [i for i in items if i['type'] == 'function_call']
            else:
                candidate = response.get('candidates', [{}])[0]
                content = candidate.get('content')
                if not content:
                    raise RuntimeError('No model content')
                self.history.append(content)
                calls = [p for p in content.get('parts', []) if 'functionCall' in p]
            if not calls:
                if sol and response.get('status') == 'incomplete':
                    outcome = 'output_limit'
                elif not sol and candidate.get('finishReason') not in ('STOP', None):
                    outcome = 'output_limit'
                else:
                    outcome = 'finished'
                break
            outputs = []
            for index, call in enumerate(calls):
                if sol:
                    name = call['name']
                    args = json.loads(call['arguments'])
                else:
                    name = call['functionCall']['name']
                    args = call['functionCall']['args']
                if name != 'shell' or not isinstance(args.get('command'), str):
                    raise RuntimeError('Malformed function call')
                remaining = max(1, seconds-(time.monotonic()-start))
                result = sandbox.execute(args['command'], output_dir / ('tool-%03d-%02d' % (step,index)),
                                         timeout=min(180,remaining))
                # Persist full bytes before decoding to the provider's text format.
                payload = json.dumps(result, ensure_ascii=False)
                outputs.append({"type": 'function_call_output', "call_id": call['call_id'], "output": payload}
                    if sol else {"functionResponse": {"name": name, "response": result}})
                if not sol and call['functionCall'].get('id'):
                    outputs[-1]['functionResponse']['id']=call['functionCall']['id']
            if sol:
                self.history.extend(outputs)
            else:
                self.history.append({"role": 'user', "parts": outputs})
            save(output_dir/'history.json', self.history)
        save(output_dir/'history.json', self.history)
        return {"agent_status": outcome, "wall_seconds": time.monotonic()-start,
                "history_policy": 'full history, untruncated tool results; no compaction',
                "cache_isolation": 'unverified; inspect native usage per request'}
