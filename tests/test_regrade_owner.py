"""The judge-only regrade books its calls under the prefix the arm registered in the ledger."""

import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('regrade_incomplete',
    Path(__file__).resolve().parents[1] / 'scripts/regrade-incomplete.py')
REGRADE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REGRADE)


class LedgerPrefixTests(unittest.TestCase):
    def test_recorded_prefix_wins(self):
        self.assertEqual(REGRADE.ledger_prefix({'campaign': 'c', 'arm': 'a', 'ledger_prefix': 'c-long/a/'}), 'c-long/a/')

    def test_older_manifests_fall_back_to_the_registered_form(self):
        self.assertEqual(REGRADE.ledger_prefix({'campaign': 'c', 'arm': 'a'}), 'c/a/')
        self.assertEqual(REGRADE.ledger_prefix({'campaign': 'c', 'arm': 'a', 'long_sessions': {'idle_seconds': 360}}),
                         'c-long/a/')
        self.assertEqual(REGRADE.ledger_prefix({'campaign': 'c', 'arm': 'a', 'long_sessions': None}), 'c/a/')


if __name__ == '__main__':
    unittest.main()
