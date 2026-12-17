"""Offline cross-checks of the study manifests, paired comparisons and CLI."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from efficiency_bench import __main__ as cli
from efficiency_bench.arm_run import REVISED_SUITE_FILE, revised_suite
from test_compare import fake_arm

ROOT = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    def test_preflight_validates_the_revised_selection_as_coding(self):
        with patch("efficiency_bench.runner.preflight", return_value=True) as preflight:
            self.assertEqual(cli.main(["--root", str(ROOT), "preflight", "--suite", REVISED_SUITE_FILE]), 0)
        self.assertEqual(preflight.call_args.kwargs["suite_path"], REVISED_SUITE_FILE)

    def test_tasks_match_pinned_manifests(self):
        with (ROOT / 'results/tasks.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 36)
        for group, suite in [('coding', revised_suite(ROOT)),
                             ('documents_and_data', json.loads((ROOT / 'suites/selection-noncoding.json').read_text()))]:
            expected = {(t['source'], t['id'], t['upstream_id'], suite['sources'][t['source']]['revision'])
                        for t in suite['tasks']}
            self.assertEqual(expected, {(r['source'], r['task_id'], r['upstream_id'], r['revision'])
                                         for r in rows if r['suite'] == group})

    def test_bundled_integrations_are_pinned(self):
        config = json.loads((ROOT / 'configs/compression-campaign.json').read_text())
        self.assertEqual(config['suite_sha256'], hashlib.sha256((ROOT / REVISED_SUITE_FILE).read_bytes()).hexdigest())
        for arm in config['arms']:
            for key in ('helper', 'skill'):
                if key + '_path' in arm:
                    digest = hashlib.sha256((ROOT / arm[key + '_path']).read_bytes()).hexdigest()
                    self.assertEqual(arm[key + '_sha256'], digest, arm['id'])

    def test_fresh_comparison_uses_its_own_grades(self):
        suite = revised_suite(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_arm(root / 'stock', suite, 1000, True)
            fake_arm(root / 'control', suite, 1000, True)
            subprocess.run([sys.executable, str(ROOT / 'scripts/compare-arms.py'),
                            '--baseline-trials', str(root / 'stock'), '--arm', 'wrapper-off=' + str(root / 'control'),
                            '--out', str(root / 'out')], check=True, stdout=subprocess.DEVNULL)
            data = json.loads((root / 'out/comparison.json').read_text())
            self.assertEqual(data['arms']['wrapper-off']['summary']['strict_passes'], 110)
            self.assertEqual(data['arms']['wrapper-off']['bootstrap']['agent_cost_change_95'], [0, 0])
