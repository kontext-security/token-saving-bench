"""Transient judge failures: booked in full and retried; restarts book leftover unknown judge rows."""

from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from efficiency_bench import providers
from efficiency_bench.budget import BudgetExceeded
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.providers import FLASH, Provider


class ServerError(Exception):
    code = 503


class Models:
    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def generate_content(self, **request):
        self.calls += 1
        if self.calls <= self.failures:
            raise ServerError('upstream unavailable')
        usage = {'promptTokenCount': 100, 'candidatesTokenCount': 10}
        return types.SimpleNamespace(model_dump=lambda **kw: {'usageMetadata': usage})


def provider(root, failures):
    ledger = CampaignLedger(root / 'budget.sqlite', 10, 0)
    ledger.register_arm('arm/', 10)
    with patch.object(Provider, '__init__', lambda self, *a, **k: None):
        p = Provider()
    p.model, p.ledger, p.owner, p.owner_limit, p.log_dir, p.category = FLASH, ledger, 'arm/t/grade-0', 2, root / 'judge', 'grading'
    p.sequence, p.prior_output_tokens = 0, 0
    p.client = types.SimpleNamespace(models=Models(failures))
    return p, ledger


class JudgeRetryTests(unittest.TestCase):
    def test_transient_errors_are_booked_and_retried(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(providers, 'GOOGLE_RETRIES', (0, 0)):
            p, ledger = provider(Path(temp), failures=2)
            p.call([], 'judge')
            states = ledger.snapshot()['calls_by_state']
            self.assertEqual((states['settled']['count'], p.client.models.calls), (3, 3))
            self.assertEqual(len(list((Path(temp) / 'judge').glob('*.error.json'))), 2)
            ledger.reserve('arm/t/next', 'agent', 0.01, 2)  # Dispatch is not blocked.

    def test_persistent_errors_stop_and_restart_books_them(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(providers, 'GOOGLE_RETRIES', (0, 0)):
            p, ledger = provider(Path(temp), failures=5)
            with self.assertRaises(providers.ProviderFailure):
                p.call([], 'judge')
            with self.assertRaises(BudgetExceeded):
                ledger.reserve('arm/t/next', 'agent', 0.01, 2)
            booked = ledger.book_unresolved_grading()
            self.assertEqual(len(booked), 1)
            ledger.reserve('arm/t/next', 'agent', 0.01, 2)


if __name__ == '__main__':
    unittest.main()
