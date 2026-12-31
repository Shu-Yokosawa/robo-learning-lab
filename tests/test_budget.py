import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import budget


DECEMBER = datetime(2026, 12, 31, 14, 59, 59, tzinfo=UTC)
JANUARY = datetime(2026, 12, 31, 15, tzinfo=UTC)


class BudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "test.sqlite3"
        budget.initialize(self.path)
        self.db = budget.connect(self.path)
        self.addCleanup(self.db.close)
        self.provider = Mock()

    def run_job(self, operation, maximum, when=DECEMBER, **overrides):
        options = dict(approval=f"ok-{operation}", kind="charge", maximum=maximum,
                       clock=lambda: when)
        options.update(overrides)
        budget.run_once(self.db, operation, self.provider, **options)

    def test_missing_approval_or_unknown_maximum_never_starts(self):
        for approval in (None, "", "  "):
            with self.assertRaises(budget.Blocked):
                self.run_job("job", 1, approval=approval)
        for value in (None, -1, 1.5, True, "0", 0, 3001):
            with self.assertRaises(budget.Blocked):
                self.run_job("job", value)
        self.provider.assert_not_called()
        self.assertEqual(budget.status(self.db, "2026-12")["remaining_yen"], 3000)

    def test_settled_and_pending_allow_exact_limit_but_not_one_more_yen(self):
        self.run_job("first", 1800)
        budget.settle(self.db, "first", 1100)
        self.run_job("second", 1900)
        with self.assertRaises(budget.Blocked):
            self.run_job("third", 1)
        self.assertEqual(self.provider.call_count, 2)
        balance = budget.status(self.db, "2026-12")
        self.assertEqual((balance["spent_yen"], balance["pending_yen"],
                          balance["remaining_yen"]), (1100, 1900, 0))
        with self.assertRaises(budget.Blocked):
            budget.settle(self.db, "second", -1)
        self.assertEqual(budget.settle(self.db, "second", 0)["remaining_yen"], 1900)
        with self.assertRaises(budget.Blocked):
            budget.settle(self.db, "second", 0)

    def test_overrun_is_reported_and_blocks_new_charges(self):
        self.run_job("job", 3000)
        result = budget.settle(self.db, "job", 3001)
        self.assertEqual(result["overrun_yen"], 1)
        self.assertEqual(result["remaining_yen"], -1)
        with self.assertRaises(budget.Blocked):
            self.run_job("more", 1)

    def test_jst_midnight_and_late_confirmation(self):
        self.run_job("dec", 3000)
        self.run_job("jan", 3000, JANUARY)
        self.assertEqual(budget.settle(self.db, "dec", 2999)["month_jst"], "2026-12")
        self.assertEqual(budget.status(self.db, "2026-12")["remaining_yen"], 1)
        self.assertEqual(budget.status(self.db, "2027-01")["pending_yen"], 3000)

    def test_purchase_month_and_next_month_use_without_double_counting(self):
        self.run_job("pack", 2500, kind="purchase", units=10)
        with self.assertRaises(budget.Blocked):
            self.run_job("extra", 1, kind="purchase", units=1)
        with self.assertRaises(budget.Blocked):
            self.run_job("use", 0, kind="consume", purchase_id="pack", units=1)
        budget.settle(self.db, "pack", 2500)
        self.run_job("use", 0, JANUARY, kind="consume", purchase_id="pack", units=4)
        self.assertEqual(budget.available_units(self.db, "pack"), 6)
        self.assertEqual(budget.status(self.db, "2026-12")["spent_yen"], 2500)
        self.assertEqual(budget.status(self.db, "2027-01")["remaining_yen"], 3000)
        with self.assertRaises(budget.Blocked):
            budget.settle(self.db, "use", 1)

    def test_no_top_up_or_paid_fallback(self):
        self.run_job("pack", 100, kind="purchase", units=1)
        budget.settle(self.db, "pack", 100)
        self.provider.reset_mock()
        for options in (dict(units=2), dict(units=1, approval=None), dict(units=0)):
            with self.assertRaises(budget.Blocked):
                self.run_job("use", 0, kind="consume", purchase_id="pack", **options)
        with self.assertRaises(budget.Blocked):
            self.run_job("use", 1, kind="consume", purchase_id="pack", units=1)
        for kind in ("auto-purchase", "paid-fallback", "auto-retry"):
            with self.assertRaises(budget.Blocked):
                self.run_job("auto", 1, kind=kind)
        self.provider.assert_not_called()
        self.assertEqual(budget.available_units(self.db, "pack"), 1)

    def test_provider_failure_preserves_reservation_and_no_replay(self):
        self.provider.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.run_job("job", 500)
        with self.assertRaises(budget.Blocked):
            self.run_job("different", 500, approval="ok-job")
        with self.assertRaises(budget.Blocked):
            self.run_job("job", 500, approval="another")
        self.provider.assert_called_once_with("job")
        self.assertEqual(budget.status(self.db, "2026-12")["pending_yen"], 500)

    def test_competing_reservations_cannot_both_succeed(self):
        barrier = Barrier(2)

        def attempt(name):
            with closing(budget.connect(self.path)) as db:
                barrier.wait(timeout=5)
                try:
                    budget.reserve(db, name, kind="charge", maximum=1501,
                                   approval=name, clock=lambda: DECEMBER)
                    return True
                except budget.Blocked:
                    return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(attempt, ("a", "b"))), 1)
        self.assertEqual(budget.status(self.db, "2026-12")["remaining_yen"], 1499)

    def test_cli_missing_or_corrupt_ledger_never_resets(self):
        script = self.root / "tools" / "budget.py"
        script.parent.mkdir()
        shutil.copyfile(TOOLS / script.name, script)

        def cli(*args, code=0):
            proc = subprocess.run([sys.executable, "-I", script, *args], cwd=self.root,
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, code, proc.stderr)
            if code == 0:
                return json.loads(proc.stdout)

        cli("status", code=2)
        cli("init")
        args = ("reserve", "job", "--kind", "charge", "--max-yen", "10")
        cli(*args, code=2)
        cli(*args, "--approval", "ok")
        cli("init", code=2)
        self.assertEqual(cli("status")["pending_operations"][0]["operation"], "job")
        self.assertEqual(cli("settle", "job", "--actual-yen", "7")["remaining_yen"], 2993)
        (self.root / ".local/ledger.sqlite3").write_bytes(b"not a database")
        cli(*args, "--approval", "new", code=2)
