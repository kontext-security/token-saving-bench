"""Durable, process-safe reservations. Unknown API charges keep their reservation."""

from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
import sqlite3
import time
import uuid


class BudgetExceeded(RuntimeError):
    pass


def micros(value):
    n = Decimal(str(value))
    if not n.is_finite() or n < 0:
        raise ValueError("cost must be finite and nonnegative")
    return int((n * 1000000).to_integral_value(rounding=ROUND_CEILING))


class Ledger:
    def __init__(self, path, limit_usd=1000, infrastructure_reserve_usd=80):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, ceiling INTEGER, infrastructure INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, owner TEXT, category TEXT, reserved INTEGER, charged INTEGER, state TEXT, created REAL, metadata TEXT)")
            expected = (micros(limit_usd), micros(infrastructure_reserve_usd))
            row = db.execute("SELECT ceiling, infrastructure FROM settings WHERE id=1").fetchone()
            if row is None:
                db.execute("INSERT INTO settings VALUES (1,?,?)", expected)
            elif tuple(row) != expected:
                raise ValueError("Cannot change an existing run's financial ceiling")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(str(self.path), timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def reserve(self, owner, category, upper_usd, owner_limit_usd):
        amount = micros(upper_usd)
        with self.transaction() as db:
            if db.execute("SELECT COUNT(*) FROM calls WHERE state IN ('unknown','overrun')").fetchone()[0]:
                raise BudgetExceeded("Run stopped: audit unresolved provider charges before dispatch")
            ceiling, infra = db.execute("SELECT ceiling,infrastructure FROM settings WHERE id=1").fetchone()
            used = db.execute("SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) FROM calls").fetchone()[0]
            local = db.execute("SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) FROM calls WHERE owner=?", (owner,)).fetchone()[0]
            if used + infra + amount > ceiling or local + amount > micros(owner_limit_usd):
                raise BudgetExceeded("Insufficient unreserved budget; request not dispatched")
            identifier = str(uuid.uuid4())
            db.execute("INSERT INTO calls VALUES (?,?,?,?,NULL,'pending',?,NULL)",
                       (identifier, owner, category, amount, time.time()))
            return identifier

    def uncertain(self, identifier):
        with self.transaction() as db:
            db.execute("UPDATE calls SET state='unknown' WHERE id=? AND state='pending'",(identifier,))

    def assert_reconciled(self):
        with self.transaction() as db:
            unresolved=db.execute("SELECT COUNT(*) FROM calls WHERE state!='settled'").fetchone()[0]
        if unresolved:
            raise BudgetExceeded('Unresolved requests from a previous execution; audit receipts before restarting')

    def settle(self, identifier, upper_usd, metadata):
        amount = micros(upper_usd)
        with self.transaction() as db:
            row = db.execute("SELECT reserved,state FROM calls WHERE id=?", (identifier,)).fetchone()
            if row is None or row[1] != 'pending':
                raise ValueError("Reservation is absent or already settled")
            if amount > row[0]:
                # Record the actual charge even on an invariant failure, then stop.
                db.execute("UPDATE calls SET charged=?,state='overrun',metadata=? WHERE id=?",
                           (amount, json.dumps(metadata), identifier))
            else:
                db.execute("UPDATE calls SET charged=?,state='settled',metadata=? WHERE id=?",
                           (amount, json.dumps(metadata), identifier))
        if amount > row[0]:
            raise RuntimeError("Provider charge exceeded reservation; stop and audit pricing")

    def snapshot(self):
        with self.transaction() as db:
            ceiling, infra = db.execute("SELECT ceiling,infrastructure FROM settings WHERE id=1").fetchone()
            rows = db.execute("SELECT state,COUNT(*),SUM(COALESCE(charged,reserved)) FROM calls GROUP BY state").fetchall()
        held = sum(r[2] for r in rows)
        return {"ceiling_usd": ceiling/1e6, "infrastructure_reserved_usd": infra/1e6,
                "model_and_grading_upper_usd": held/1e6,
                "remaining_usd": (ceiling-infra-held)/1e6,
                "calls_by_state": {r[0]: {"count": r[1], "upper_usd": r[2]/1e6} for r in rows}}
