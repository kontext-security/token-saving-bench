"""The long-session regime: workday idle gaps and a simulated reviewing developer.

SessionBench (akuik/sessionbench-swe) shows where history compression can pay:
multi-ticket sessions with a user who reviews and pushes back, and idle gaps
longer than the prompt-cache lifetime. This module adds both to the existing
5-ticket SWE-Atlas sessions, without changing tasks, grading or the agent:

- before each new ticket and each review round, the agent waits until at least
  `idle_seconds` have passed since it last finished (default 360 s, above
  Claude Code's 5-minute cache lifetime), so the cache is cold as after a break;
- after each ticket, a reviewer model (default Sonnet 5.5) sees the ticket, its
  acceptance criteria (the ticket's must-have rubric titles, as the person who
  assigned it would know them), the agent's final message and the diff, and
  either approves or asks for one or two concrete changes, sent to the same
  session as the next message; at most `rounds` review rounds per ticket.

The reviewer runs on the controller with its own receipts (category
`simulated-user`), reported apart from agent cost.
"""

import json
from pathlib import Path
import time

from .artifacts import save
from .providers import SONNET, claude_cost, request_upper


REVIEWER_SYSTEM = (
    "You are the software developer who assigned a ticket to a coding agent in an ongoing working session, "
    "and you are now reviewing what it did. You see the ticket, the agent's final message and the current diff "
    "of the repository (possibly truncated), and the acceptance criteria you set for the ticket. Judge whether "
    "the change fully and cleanly does what the ticket asks, the way a careful human reviewer would: missing "
    "parts, incorrect behaviour, leftovers, or a design that does not match the ticket. Check every acceptance "
    "criterion against the diff and ask for changes when one is clearly not met. You cannot run anything. Do "
    "not write code, do not ask for unrelated changes, and do not ask about tests you cannot see.\n\n"
    "Reply with exactly one line of JSON: {\"decision\": \"approve\"} when the work is complete, or "
    "{\"decision\": \"changes\", \"message\": \"...\"} with one or two specific, actionable review comments "
    "written as you would write them to the agent.")
DIFF_LIMIT = 60000


def parse_decision(text):
    """{'decision': 'approve'|'changes', 'message': str}; anything unreadable approves (never invents work)."""
    start, end = text.find('{'), text.rfind('}')
    try:
        value = json.loads(text[start:end + 1]) if start >= 0 and end > start else {}
    except ValueError:
        value = {}
    if value.get('decision') == 'changes' and isinstance(value.get('message'), str) and value['message'].strip():
        return {'decision': 'changes', 'message': value['message'].strip()}
    return {'decision': 'approve', 'message': '', 'parsed': value.get('decision') == 'approve'}


def acceptance_criteria(task_directory):
    """The ticket's must-have rubric titles (SWE-Atlas tests/rubrics.json); [] when the task has none."""
    path = Path(task_directory) / 'tests/rubrics.json'
    if not path.is_file():
        return []
    rubrics = json.loads(path.read_text())
    items = rubrics if isinstance(rubrics, list) else rubrics.get('rubrics', [])
    return [r['title'] for r in items if (r.get('annotations') or {}).get('importance') == 'must have' and r.get('title')]


class Reviewer:
    """Simulated user on the controller: one Anthropic Messages call per review, with a receipt."""

    def __init__(self, ledger, key_file, model=SONNET, max_tokens=1024, opener=None):
        self.ledger, self.model, self.max_tokens = ledger, model, max_tokens
        self._key = Path(key_file).read_text().strip()
        self.opener = opener  # Tests replace the HTTP call.

    def _post(self, body):
        if self.opener is not None:
            return self.opener(body)
        import requests
        response = requests.post('https://api.anthropic.com/v1/messages', json=body, timeout=(30, 300),
                                 headers={'x-api-key': self._key, 'anthropic-version': '2023-06-01',
                                          'content-type': 'application/json'})
        return response.status_code, response.json()

    def review(self, ticket, final_message, diff, directory, owner, cap, criteria=None):
        directory = Path(directory)
        if len(diff) > DIFF_LIMIT:
            diff = diff[:DIFF_LIMIT] + '\n[diff truncated at %d characters]' % DIFF_LIMIT
        user = ('## Ticket\n%s\n\n## Acceptance criteria\n%s\n\n## Agent\'s final message\n%s\n\n'
                '## Current diff\n```diff\n%s\n```' % (ticket, '\n'.join('- ' + c for c in criteria or []) or '(none given)',
                                                    final_message or '(no message)', diff or '(no changes)'))
        # Sonnet 5.5 rejects `temperature` ("deprecated for this model"); it samples at its default.
        body = {'model': self.model, 'max_tokens': self.max_tokens,
                'system': REVIEWER_SYSTEM, 'messages': [{'role': 'user', 'content': user}]}
        for attempt in range(3):
            reservation = self.ledger.reserve(owner, 'simulated-user', request_upper(self.model, body, self.max_tokens), cap)
            started = time.monotonic()
            try:
                status, reply = self._post(body)
            except Exception as exc:
                self.ledger.uncertain(reservation)
                save(directory / ('attempt-%d.error.json' % attempt), {'type': type(exc).__name__})
                raise
            if status in (429, 500, 502, 503, 504, 529):  # Rejected before generation: not billed.
                self.ledger.settle(reservation, 0.0, {'model': self.model, 'accounting': 'unbilled rejection',
                                                      'status_code': status})
                time.sleep(10 * (attempt + 1))
                continue
            if 400 <= status < 500 and reply.get('type') == 'error':
                # The API refused the request itself: nothing was generated or billed.
                self.ledger.settle(reservation, 0.0, {'model': self.model, 'status_code': status,
                                                      'accounting': 'rejected request, not billed'})
                save(directory / 'error.json', {'status_code': status, 'type': reply.get('type'),
                                                'error': (reply.get('error') or {}).get('message')})
                raise RuntimeError('Simulated user request rejected (HTTP %s): %s'
                                   % (status, (reply.get('error') or {}).get('message')))
            if status != 200 or 'usage' not in reply:
                self.ledger.uncertain(reservation)
                save(directory / 'error.json', {'status_code': status, 'type': reply.get('type'),
                                                'error': (reply.get('error') or {}).get('message')})
                raise RuntimeError('Simulated user request failed (HTTP %s)' % status)
            receipt = claude_cost(self.model, reply['usage'])
            self.ledger.settle(reservation, receipt['upper_usd'], dict(receipt, category='simulated-user'))
            text = ''.join(b.get('text', '') for b in reply.get('content', []) if b.get('type') == 'text')
            decision = parse_decision(text)
            save(directory / 'request.json', body)
            save(directory / 'response.json', reply)
            save(directory / 'receipt.json', receipt)
            save(directory / 'decision.json', dict(decision, wall_seconds=time.monotonic() - started))
            return decision
        raise RuntimeError('Simulated user kept being rejected upstream')


class Workday:
    """Long-session settings for ClaudeAgent: idle gaps, review rounds and the reviewer."""

    def __init__(self, reviewer, idle_seconds=360, rounds=2, sleep=time.sleep, clock=time.monotonic):
        if idle_seconds < 0 or rounds < 0:
            raise ValueError('Idle seconds and review rounds must not be negative')
        self.reviewer, self.idle_seconds, self.rounds = reviewer, idle_seconds, rounds
        self.sleep, self.clock = sleep, clock

    def wait(self, last_finished):
        """Sleep until idle_seconds have passed since the agent last finished; returns seconds waited."""
        if last_finished is None:
            return 0.0
        remaining = self.idle_seconds - (self.clock() - last_finished)
        if remaining > 0:
            self.sleep(remaining)
            return remaining
        return 0.0

    def describe(self):
        return {'idle_seconds': self.idle_seconds, 'review_rounds': self.rounds,
                'reviewer_model': self.reviewer.model, 'reviewer_sampling': 'model default (temperature not accepted)',
                'reviewer_system_prompt': REVIEWER_SYSTEM, 'diff_limit': DIFF_LIMIT,
                'reviewer_inputs': 'ticket, must-have rubric titles as acceptance criteria, final message, diff',
                'source': 'session envelope after akuik/sessionbench-swe (simulated user, workday gaps)'}
