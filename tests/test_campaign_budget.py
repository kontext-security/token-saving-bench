import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from efficiency_bench.artifacts import sqlite_backup
from efficiency_bench.budget import BudgetExceeded, Ledger
from efficiency_bench.campaign_budget import CampaignLedger


def process_reserve(path, index):
    ledger = CampaignLedger(path, 100, 10)
    try:
        return ledger.reserve('campaign/baseline/process-' + str(index), 'agent', 1, 2)
    except BudgetExceeded:
        return None


class CampaignBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source_count = 0

    def tearDown(self):
        self.temp.cleanup()

    def ledger(self, ceiling=1000, infra=100):
        return CampaignLedger(self.root / 'campaign.sqlite', ceiling, infra)

    def source(self, unresolved=False):
        self.source_count += 1
        source = Ledger(self.root / ('source-live-' + str(self.source_count) + '.sqlite'), 1000, 80)
        metadata = {'native_usage_available': True, 'input_tokens': 123,
                    'cached_input_tokens': 100, 'output_tokens': 7,
                    'native_usage': {'input_tokens': 123, 'output_tokens': 7}}
        agent = source.reserve('native-cli-20261009/gpt-6.1-sol/task-r1', 'agent', 1, 20)
        source.settle(agent, 0.4, metadata)
        judge = source.reserve('native-cli-20261009/gpt-6.1-sol/task-r1/grade-0', 'grading', 1, 2)
        if not unresolved:
            source.settle(judge, 0.5, metadata)
        historical = source.reserve('gpt-6.1-sol/old-task-r1', 'agent', 10, 20)
        source.settle(historical, 9, {'native_usage_available': False, 'actual_charge_unknown': True})
        similar = source.reserve('native-cli-20261009-other/ignore', 'agent', 2, 20)
        source.settle(similar, 2, metadata)
        if unresolved:
            source.uncertain(judge)
        backup = self.root / ('source-standalone-' + str(self.source_count) + '.sqlite')
        sqlite_backup(source.path, backup)
        return backup, hashlib.sha256(backup.read_bytes()).hexdigest(), [agent, judge]

    def import_source(self, ledger, source, digest, **kwargs):
        return ledger.import_native_cohort(source, digest, expected_count=2,
                                          expected_upper_usd=0.9, **kwargs)

    def test_funded_cutoff_blocks_agent_grading_and_compression_without_new_rows(self):
        ledger = self.ledger()
        ledger.register_arm('campaign/baseline/', 80)
        ledger.restrict_dispatch_until(10)
        ledger.restrict_dispatch_until(20)
        with patch('efficiency_bench.campaign_budget.time.monotonic', return_value=1):
            identifier = ledger.reserve('campaign/baseline/early', 'agent', 1, 20)
        with patch('efficiency_bench.campaign_budget.time.monotonic', return_value=10):
            for category in ('agent', 'grading', 'compression'):
                with self.assertRaises(BudgetExceeded):
                    ledger.reserve('campaign/baseline/late', category, 1, 20)
        self.assertEqual(ledger.snapshot()['calls_by_state']['pending']['count'], 1)
        ledger.settle(identifier, 1, {'native_usage_available': False})
        self.assertEqual(ledger.snapshot()['calls_by_state']['settled']['count'], 1)
        for invalid in (True, 0, -1, float('nan'), float('inf'), '10'):
            with self.assertRaises(ValueError):
                ledger.restrict_dispatch_until(invalid)

    def test_registration_holds_complete_allocations_without_borrowing(self):
        ledger = self.ledger(100, 20)
        ledger.register_arm('campaign/baseline', 40)
        ledger.register_arm('campaign/method/', 40)
        ledger.register_arm('campaign/baseline/', 40)
        reservation = ledger.reserve('campaign/baseline/task-r1', 'agent', 1, 20)
        ledger.settle(reservation, 0.01, {'native_usage_available': True})
        with self.assertRaises(BudgetExceeded):
            ledger.register_arm('campaign/extra/', 1)
        with self.assertRaises(ValueError):
            ledger.register_arm('campaign/baseline/', 41)
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot['unallocated_usd'], 0)
        self.assertEqual(snapshot['remaining_usd'], 79.99)
        self.assertEqual(snapshot['admitted_arms']['campaign/baseline/']['remaining_usd'], 39.99)

    def test_overlapping_and_unsafe_arm_prefixes_are_rejected(self):
        ledger = self.ledger()
        ledger.register_arm('campaign/arm/', 80)
        for prefix in ('campaign/', 'campaign/arm/nested/'):
            with self.assertRaises(ValueError):
                ledger.register_arm(prefix, 80)
        for prefix in ('', '/campaign/arm/', 'campaign/../arm/', 'campaign//arm/', 'campaign/%/'):
            with self.assertRaises(ValueError):
                ledger.register_arm(prefix, 80)

    def test_concurrent_admission_cannot_overallocate_the_campaign(self):
        ledger = self.ledger(100, 10)
        ledgers = [CampaignLedger(ledger.path, 100, 10) for _ in range(18)]

        def admit(index):
            try:
                ledgers[index].register_arm('campaign/arm-' + str(index), 10)
                return True
            except BudgetExceeded:
                return False

        with ThreadPoolExecutor(max_workers=9) as pool:
            outcomes = list(pool.map(admit, range(18)))
        self.assertEqual(sum(outcomes), 9)
        self.assertEqual(ledger.snapshot()['unallocated_usd'], 0)

    def test_concurrent_requests_count_inflight_agent_judge_and_method_exposure(self):
        ledger = self.ledger(100, 10)
        ledger.register_arm('campaign/baseline/', 12)
        ledgers = [CampaignLedger(ledger.path, 100, 10) for _ in range(30)]

        def reserve(index):
            category = ('agent', 'grading', 'compression')[index % 3]
            try:
                return ledgers[index].reserve('campaign/baseline/task-' + str(index), category, 1, 2)
            except BudgetExceeded:
                return None

        with ThreadPoolExecutor(max_workers=10) as pool:
            outcomes = list(pool.map(reserve, range(30)))
        self.assertEqual(sum(identifier is not None for identifier in outcomes), 12)
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot['calls_by_state']['pending']['upper_usd'], 12)
        self.assertEqual(snapshot['admitted_arms']['campaign/baseline/']['remaining_usd'], 0)

    def test_owner_and_grading_limits_are_preserved_inside_arm(self):
        ledger = self.ledger()
        ledger.register_arm('campaign/baseline/', 80)
        owner = 'campaign/baseline/task-r2/grade-0'
        first = ledger.reserve(owner, 'grading', 1.5, 2)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve(owner, 'grading', 0.6, 2)
        ledger.settle(first, 1, {'native_usage_available': True})
        ledger.reserve(owner, 'grading', 1, 2)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve('campaign/not-admitted/task', 'agent', 1, 20)
        self.assertEqual(ledger.snapshot()['calls_by_state']['pending']['count'], 1)

    def test_independent_processes_share_one_atomic_arm_budget(self):
        ledger = self.ledger(100, 10)
        ledger.register_arm('campaign/baseline/', 8)
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
            outcomes = list(pool.map(process_reserve, [str(ledger.path)] * 20, range(20)))
        self.assertEqual(sum(identifier is not None for identifier in outcomes), 8)
        self.assertEqual(ledger.snapshot()['calls_by_state']['pending']['upper_usd'], 8)

    def test_global_ceiling_still_covers_exposure_outside_an_arm(self):
        ledger = self.ledger(100, 10)
        ledger.register_arm('campaign/baseline/', 80)
        # An imported legacy writer must not evade the authoritative global cap.
        legacy = Ledger(ledger.path, 100, 10)
        old = legacy.reserve('outside-arm/prior-cost', 'agent', 85, 85)
        legacy.settle(old, 85, {'native_usage_available': True})
        with self.assertRaises(BudgetExceeded):
            ledger.reserve('campaign/baseline/task-r2', 'agent', 6, 20)
        self.assertEqual(ledger.snapshot()['calls_by_state']['settled']['count'], 1)

    def test_unknown_or_overrun_blocks_every_arm_before_new_reservation(self):
        for state in ('unknown', 'overrun'):
            path = self.root / (state + '.sqlite')
            ledger = CampaignLedger(path, 100, 10)
            ledger.register_arm('campaign/one/', 40)
            ledger.register_arm('campaign/two/', 40)
            reservation = ledger.reserve('campaign/one/task', 'agent', 1, 20)
            if state == 'unknown':
                ledger.uncertain(reservation)
            else:
                with self.assertRaises(RuntimeError):
                    ledger.settle(reservation, 2, {'native_usage_available': True})
            with self.assertRaises(BudgetExceeded):
                ledger.reserve('campaign/two/task', 'agent', 1, 20)
            self.assertEqual(sum(row['count'] for row in ledger.snapshot()['calls_by_state'].values()), 1)

    def test_import_selects_only_native_rows_and_preserves_metadata_and_ids(self):
        source, digest, ids = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 80)
        imported = self.import_source(ledger, source, digest,
                                      source_uri='file:///example/native/budget-archive.sqlite')
        self.assertTrue(imported['imported'])
        self.assertEqual(imported['rows'], 2)
        self.assertEqual(imported['upper_usd'], 0.9)
        self.assertEqual(ledger.snapshot()['model_and_grading_upper_usd'], 0.9)
        with ledger.transaction() as db:
            rows = db.execute('SELECT id,owner,category,metadata FROM calls ORDER BY category').fetchall()
        self.assertEqual({row[0] for row in rows}, set(ids))
        self.assertEqual({row[2] for row in rows}, {'agent', 'grading'})
        self.assertTrue(all(row[1].startswith('compression-20261010/baseline/gpt-6.1-sol/') for row in rows))
        for identifier, owner, category, value in rows:
            metadata = json.loads(value)
            self.assertEqual(metadata['input_tokens'], 123)
            self.assertEqual(metadata['native_usage'], {'input_tokens': 123, 'output_tokens': 7})
            self.assertTrue(metadata['native_usage_available'])
            self.assertEqual(metadata['campaign_import']['source_reservation_id'], identifier)
            self.assertEqual(metadata['campaign_import']['source_sha256'], digest)

    def test_import_is_idempotent_even_when_two_controllers_import_concurrently(self):
        source, digest, _ = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 80)
        other = CampaignLedger(ledger.path)
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda target: self.import_source(target, source, digest), [ledger, other]))
        self.assertEqual(sum(result['imported'] for result in outcomes), 1)
        self.assertEqual(ledger.snapshot()['calls_by_state']['settled']['count'], 2)
        self.assertEqual(outcomes[0]['rows_sha256'], outcomes[1]['rows_sha256'])

    def test_import_rejects_bad_hash_unresolved_and_unverified_count_or_cost(self):
        source, digest, _ = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 80)
        with self.assertRaises(ValueError):
            self.import_source(ledger, source, '0' * 64)
        with self.assertRaises(ValueError):
            ledger.import_native_cohort(source, digest, expected_count=3, expected_upper_usd=0.9)
        with self.assertRaises(ValueError):
            ledger.import_native_cohort(source, digest, expected_count=2, expected_upper_usd=0.8)
        source, digest, _ = self.source(unresolved=True)
        with self.assertRaises(BudgetExceeded):
            self.import_source(ledger, source, digest)
        self.assertEqual(ledger.snapshot()['calls_by_state'], {})

    def test_import_rejects_collision_and_previously_imported_row_mutation(self):
        source, digest, ids = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 80)
        with ledger.transaction() as db:
            db.execute("INSERT INTO calls VALUES (?,?,?,1,1,'settled',0,NULL)",
                       (ids[0], 'compression-20261010/baseline/collision', 'agent'))
        with self.assertRaises(ValueError):
            self.import_source(ledger, source, digest)
        with ledger.transaction() as db:
            db.execute('DELETE FROM calls')
        self.import_source(ledger, source, digest)
        with ledger.transaction() as db:
            db.execute('UPDATE calls SET charged=charged+1 WHERE id=?', (ids[0],))
        with self.assertRaises(ValueError):
            self.import_source(ledger, source, digest)

    def test_import_cannot_duplicate_baseline_cost_in_another_arm(self):
        source, digest, _ = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 80)
        ledger.register_arm('compression-20261010/method/', 80)
        self.import_source(ledger, source, digest)
        with self.assertRaises(ValueError):
            self.import_source(ledger, source, digest, target_owner_prefix='compression-20261010/method/')
        self.assertEqual(ledger.snapshot()['model_and_grading_upper_usd'], 0.9)

    def test_import_requires_arm_capacity_and_reconciled_campaign(self):
        source, digest, _ = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 0.8)
        with self.assertRaises(BudgetExceeded):
            self.import_source(ledger, source, digest)
        second = CampaignLedger(self.root / 'second-campaign.sqlite')
        second.register_arm('compression-20261010/baseline/', 80)
        second.reserve('compression-20261010/baseline/current-live-request', 'agent', 1, 20)
        with self.assertRaises(BudgetExceeded):
            self.import_source(second, source, digest)
        self.assertEqual(second.snapshot()['calls_by_state']['pending']['count'], 1)

    def test_default_import_contract_is_366_rows_and_4937349_micros(self):
        source = Ledger(self.root / 'exact-source.sqlite', 1000, 80)
        with source.transaction() as db:
            for index in range(366):
                charged = 13500 if index < 365 else 9849
                db.execute("INSERT INTO calls VALUES (?,?,?,25000,?,'settled',0,?)",
                           ('native-reservation-' + str(index),
                            'native-cli-20261009/gpt-6.1-sol/trial-' + str(index),
                            'agent' if index < 210 else 'grading', charged,
                            json.dumps({'native_usage_available': True, 'output_tokens': 1})))
            db.execute("INSERT INTO calls VALUES ('historic','old/owner','agent',9000000,9000000,'settled',0,NULL)")
        backup = self.root / 'exact-source-backup.sqlite'
        sqlite_backup(source.path, backup)
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/')
        result = ledger.import_native_cohort(backup, hashlib.sha256(backup.read_bytes()).hexdigest())
        self.assertEqual(result['rows'], 366)
        self.assertEqual(result['upper_usd'], 4.937349)
        self.assertEqual(ledger.snapshot()['calls_by_state']['settled']['count'], 366)
        self.assertEqual(ledger.snapshot()['model_and_grading_upper_usd'], 4.937349)

    def test_import_rejects_live_wal_and_changed_source_bytes(self):
        source, digest, _ = self.source()
        ledger = self.ledger()
        ledger.register_arm('compression-20261010/baseline/', 80)
        sidecar = Path(str(source) + '-wal')
        sidecar.write_bytes(b'not-a-standalone-backup')
        with self.assertRaises(ValueError):
            self.import_source(ledger, source, digest)
        sidecar.unlink()
        with source.open('ab') as out:
            out.write(b'changed-after-verification')
        with self.assertRaises(ValueError):
            self.import_source(ledger, source, digest)


if __name__ == '__main__':
    unittest.main()
