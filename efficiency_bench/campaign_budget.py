"""One local, atomic campaign ledger with non-borrowable calibrated arm budgets.

Arm allocations are financial bounds, not promises that a matrix will complete.
Every request still requires its original owner limit and a pre-dispatch reserve.
SQLite is shared by processes on one VM; this is not a distributed ledger.
"""

import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time
import uuid

from .budget import BudgetExceeded, Ledger, micros


def _prefix(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Arm prefix must be a nonempty relative path')
    value = value if value.endswith('/') else value + '/'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]*/', value):
        raise ValueError('Invalid arm prefix')
    if any(part in ('', '.', '..') for part in value[:-1].split('/')):
        raise ValueError('Invalid arm prefix')
    return value


def _held(db, prefix=None):
    query = 'SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) FROM calls'
    if prefix is None:
        return db.execute(query).fetchone()[0]
    return db.execute(query + ' WHERE substr(owner,1,?)=?',
                      (len(prefix), prefix)).fetchone()[0]


class CampaignLedger(Ledger):
    """Keep admitted arm caps held until a future explicit release audit."""

    def __init__(self, path, limit_usd=1000, infrastructure_reserve_usd=100):
        super().__init__(path, limit_usd, infrastructure_reserve_usd)
        with self.transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS campaign_arms '
                       '(prefix TEXT PRIMARY KEY, cap INTEGER NOT NULL, created REAL NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS campaign_imports '
                       '(source_sha256 TEXT NOT NULL, source_prefix TEXT NOT NULL, '
                       'target_prefix TEXT NOT NULL, rows_sha256 TEXT NOT NULL, '
                       'row_count INTEGER NOT NULL, upper INTEGER NOT NULL, '
                       'provenance TEXT NOT NULL, created REAL NOT NULL, '
                       'PRIMARY KEY(source_sha256,source_prefix))')

    @staticmethod
    def _arm(db, owner):
        matches = db.execute('SELECT prefix,cap FROM campaign_arms '
                             'WHERE substr(?,1,length(prefix))=prefix', (owner,)).fetchall()
        if len(matches) != 1:
            raise BudgetExceeded('Owner has no unique admitted campaign arm; request not dispatched')
        return matches[0]

    def restrict_dispatch_until(self, monotonic_deadline):
        """Apply one non-extendable deadline to agent, grading and method calls."""
        if (isinstance(monotonic_deadline, bool)
                or not isinstance(monotonic_deadline, (int, float))
                or not math.isfinite(monotonic_deadline) or monotonic_deadline <= 0):
            raise ValueError('Campaign dispatch deadline must be finite and positive')
        self.dispatch_deadline = min(getattr(self, 'dispatch_deadline', float('inf')),
                                     monotonic_deadline)

    def register_arm(self, prefix, calibrated_cap_usd=80):
        """Atomically admit a full arm allocation, including its grading costs.

        Registration is idempotent for the same prefix and cap. Caps cannot be
        raised, released or borrowed by this API, even after an arm finishes.
        """
        prefix = _prefix(prefix)
        amount = micros(calibrated_cap_usd)
        if amount <= 0:
            raise ValueError('An arm allocation must be positive')
        with self.transaction() as db:
            row = db.execute('SELECT cap FROM campaign_arms WHERE prefix=?', (prefix,)).fetchone()
            if row is not None:
                if row[0] != amount:
                    raise ValueError('Cannot change an admitted arm allocation')
            else:
                existing = db.execute('SELECT prefix,cap FROM campaign_arms').fetchall()
                if any(prefix.startswith(p) or p.startswith(prefix) for p, _ in existing):
                    raise ValueError('Arm allocations must have disjoint owner prefixes')
                ceiling, infra = db.execute('SELECT ceiling,infrastructure FROM settings WHERE id=1').fetchone()
                if sum(cap for _, cap in existing) + amount + infra > ceiling:
                    raise BudgetExceeded('Complete arm allocation does not fit the campaign ceiling')
                if _held(db, prefix) > amount:
                    raise BudgetExceeded('Existing arm exposure exceeds its proposed allocation')
                db.execute('INSERT INTO campaign_arms VALUES (?,?,?)', (prefix, amount, time.time()))
        return {'prefix': prefix, 'calibrated_cap_usd': amount / 1e6,
                'bound_is_calibrated_not_completion_guarantee': True}

    def reserve(self, owner, category, upper_usd, owner_limit_usd):
        """Reserve before dispatch, enforcing campaign, arm and owner bounds."""
        if not isinstance(owner, str) or not owner:
            raise ValueError('A request owner is required')
        amount = micros(upper_usd)
        owner_cap = micros(owner_limit_usd)
        with self.transaction() as db:
            if time.monotonic() >= getattr(self, 'dispatch_deadline', float('inf')):
                raise BudgetExceeded('Funded campaign cutoff reached; no new paid request reserved')
            if db.execute("SELECT COUNT(*) FROM calls WHERE state IN ('unknown','overrun')").fetchone()[0]:
                raise BudgetExceeded('Run stopped: audit unresolved provider charges before dispatch')
            prefix, arm_cap = self._arm(db, owner)
            ceiling, infra = db.execute('SELECT ceiling,infrastructure FROM settings WHERE id=1').fetchone()
            local = db.execute('SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) '
                               'FROM calls WHERE owner=?', (owner,)).fetchone()[0]
            if _held(db) + infra + amount > ceiling:
                raise BudgetExceeded('Campaign ceiling reached; request not dispatched')
            if _held(db, prefix) + amount > arm_cap:
                raise BudgetExceeded('Arm allocation reached; request not dispatched; arm remains incomplete')
            if local + amount > owner_cap:
                raise BudgetExceeded('Owner limit reached; request not dispatched')
            identifier = str(uuid.uuid4())
            db.execute("INSERT INTO calls VALUES (?,?,?,?,NULL,'pending',?,NULL)",
                       (identifier, owner, category, amount, time.time()))
            return identifier

    def book_unresolved_grading(self):
        """Book failed judge and simulated-user calls (state unknown) at their full reservation so a retry can dispatch.

        Their charge stays unknown and is never released; only these controller-side rows
        are booked, so an unresolved agent call still stops the arm for a manual audit.
        """
        with self.transaction() as db:
            rows = db.execute("SELECT id,owner,reserved FROM calls WHERE state='unknown' "
                              "AND category IN ('grading','simulated-user')").fetchall()
            for identifier, owner, reserved in rows:
                db.execute("UPDATE calls SET charged=?,state='settled',metadata=? WHERE id=?",
                           (reserved, json.dumps({'accounting': 'failed judge call; charge unknown; booked at full '
                                                  'reservation before retrying interrupted trials',
                                                  'actual_charge_unknown': True}), identifier))
        return [{'id': i, 'owner': o, 'booked_usd': r / 1e6} for i, o, r in rows]

    def import_native_cohort(self, source_path, expected_sha256,
                             source_owner_prefix='native-cli-20261009/',
                             target_owner_prefix='compression-20261010/baseline/',
                             expected_count=366, expected_upper_usd=4.937349,
                             source_uri=None):
        """Import only a SHA-verified standalone native-cohort ledger subset.

        Original reservation IDs and all native metadata are retained. Owners
        are rewritten into the baseline arm and each row records its source.
        Exact re-imports verify existing rows; changed or colliding imports fail.
        Unrelated historical expenses are not copied.
        """
        source = Path(source_path).resolve()
        source_prefix, target_prefix = _prefix(source_owner_prefix), _prefix(target_owner_prefix)
        if not isinstance(expected_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256):
            raise ValueError('A verified source SHA256 is required')
        if type(expected_count) is not int or expected_count <= 0:
            raise ValueError('Expected imported row count must be positive')
        expected_upper = micros(expected_upper_usd)
        if source == self.path.resolve():
            raise ValueError('Import requires a distinct standalone source backup')
        if Path(str(source) + '-wal').exists():
            raise ValueError('Import requires a standalone backup without a WAL sidecar')
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if source_hash != expected_sha256:
            raise ValueError('Source ledger SHA256 mismatch')
        connection = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)
        try:
            if connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                raise ValueError('Source ledger failed integrity check')
            if connection.execute("SELECT COUNT(*) FROM calls WHERE state!='settled'").fetchone()[0]:
                raise BudgetExceeded('Source ledger has unresolved charges; import rejected')
            rows = connection.execute('SELECT id,owner,category,reserved,charged,state,created,metadata '
                                      'FROM calls WHERE substr(owner,1,?)=? ORDER BY id',
                                      (len(source_prefix), source_prefix)).fetchall()
        finally:
            connection.close()
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
            raise ValueError('Source ledger changed during verification')
        if len(rows) != expected_count:
            raise ValueError('Imported native-cohort row count does not match verified expectation')
        prepared = []
        for identifier, owner, category, reserved, charged, state, created, metadata in rows:
            if not identifier or type(reserved) is not int or reserved < 0 or type(charged) is not int or charged < 0 or charged > reserved:
                raise ValueError('Source native-cohort row has invalid settled accounting')
            audit = json.loads(metadata) if metadata else {}
            if not isinstance(audit, dict) or 'campaign_import' in audit:
                raise ValueError('Source native metadata is invalid or already imported')
            audit['campaign_import'] = {'source_sha256': source_hash, 'source_reservation_id': identifier,
                                        'source_owner': owner, 'source_owner_prefix': source_prefix,
                                        'source_uri': source_uri, 'target_owner_prefix': target_prefix}
            prepared.append((identifier, target_prefix + owner[len(source_prefix):], category,
                             reserved, charged, state, created,
                             json.dumps(audit, sort_keys=True, separators=(',', ':'))))
        upper = sum(row[4] for row in prepared)
        if upper != expected_upper:
            raise ValueError('Imported native-cohort cost does not match verified expectation')
        rows_hash = hashlib.sha256(json.dumps(prepared, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        provenance = json.dumps({'source_path': str(source), 'source_uri': source_uri,
                                 'source_sha256': source_hash, 'source_owner_prefix': source_prefix,
                                 'target_owner_prefix': target_prefix}, sort_keys=True)
        with self.transaction() as db:
            arm, cap = self._arm(db, target_prefix)
            if arm != target_prefix:
                raise ValueError('Import target must be an explicitly registered baseline arm')
            prior = db.execute('SELECT target_prefix,rows_sha256,row_count,upper FROM campaign_imports '
                               'WHERE source_sha256=? AND source_prefix=?', (source_hash, source_prefix)).fetchone()
            if prior is not None:
                if tuple(prior) != (target_prefix, rows_hash, len(prepared), upper):
                    raise ValueError('Existing import differs from verified source and target')
                for row in prepared:
                    actual = db.execute('SELECT id,owner,category,reserved,charged,state,created,metadata '
                                        'FROM calls WHERE id=?', (row[0],)).fetchone()
                    if actual != row:
                        raise ValueError('Previously imported row changed or is missing')
                imported = False
            else:
                if db.execute("SELECT COUNT(*) FROM calls WHERE state!='settled'").fetchone()[0]:
                    raise BudgetExceeded('Campaign must be reconciled before importing costs')
                if any(db.execute('SELECT 1 FROM calls WHERE id=?', (row[0],)).fetchone() for row in prepared):
                    raise ValueError('Source reservation collides with an existing campaign row')
                ceiling, infra = db.execute('SELECT ceiling,infrastructure FROM settings WHERE id=1').fetchone()
                if _held(db, arm) + upper > cap or _held(db) + infra + upper > ceiling:
                    raise BudgetExceeded('Verified native-cohort cost exceeds its admitted allocation')
                db.executemany('INSERT INTO calls VALUES (?,?,?,?,?,?,?,?)', prepared)
                db.execute('INSERT INTO campaign_imports VALUES (?,?,?,?,?,?,?,?)',
                           (source_hash, source_prefix, target_prefix, rows_hash,
                            len(prepared), upper, provenance, time.time()))
                imported = True
        return {'imported': imported, 'source_sha256': source_hash,
                'source_owner_prefix': source_prefix, 'target_owner_prefix': target_prefix,
                'rows_sha256': rows_hash, 'rows': len(prepared), 'upper_usd': upper / 1e6}

    def snapshot(self):
        """Read spend and all held allocations in one SQLite transaction."""
        with self.transaction() as db:
            ceiling, infra = db.execute('SELECT ceiling,infrastructure FROM settings WHERE id=1').fetchone()
            states = db.execute('SELECT state,COUNT(*),SUM(COALESCE(charged,reserved)) '
                                'FROM calls GROUP BY state').fetchall()
            arms = db.execute('SELECT prefix,cap FROM campaign_arms ORDER BY prefix').fetchall()
            allocations = {}
            for prefix, cap in arms:
                held = _held(db, prefix)
                allocations[prefix] = {'calibrated_cap_usd': cap / 1e6,
                                       'held_upper_usd': held / 1e6,
                                       'remaining_usd': (cap - held) / 1e6}
        held = sum(row[2] for row in states)
        return {'ceiling_usd': ceiling / 1e6, 'infrastructure_reserved_usd': infra / 1e6,
                'model_and_grading_upper_usd': held / 1e6,
                'remaining_usd': (ceiling - infra - held) / 1e6,
                'calls_by_state': {state: {'count': count, 'upper_usd': cost / 1e6}
                                  for state, count, cost in states},
                'admitted_arms': allocations,
                'unallocated_usd': (ceiling - infra - sum(cap for _, cap in arms)) / 1e6,
                'arm_allocations_are_held': True}
