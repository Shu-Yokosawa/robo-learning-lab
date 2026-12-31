"""Local, manual spending ledger. The CLI never contacts a provider."""

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path


LEDGER = Path(__file__).resolve().parents[1] / ".local" / "ledger.sqlite3"
JST = timezone(timedelta(hours=9))
MONTHLY_LIMIT = 3000
PURCHASE_LIMIT = 2500


class Blocked(ValueError):
    """The requested operation must not start."""


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=False)
    with closing(connect(path)) as db:
        db.execute("""
            CREATE TABLE entries (
                operation TEXT PRIMARY KEY NOT NULL,
                approval TEXT UNIQUE NOT NULL,
                started TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('charge','purchase','consume')),
                maximum INTEGER NOT NULL CHECK(maximum >= 0),
                actual INTEGER CHECK(actual >= 0),
                units INTEGER NOT NULL CHECK(units >= 0),
                purchase_id TEXT REFERENCES entries(operation)
            ) STRICT
        """)


def connect(path):
    # An absent or unreadable ledger must never silently reset the balance.
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)
    db.row_factory = sqlite3.Row
    return db


def status(db, month):
    totals = db.execute("""
        SELECT coalesce(sum(actual), 0) AS spent,
               coalesce(sum(maximum) FILTER (WHERE actual IS NULL), 0) AS pending,
               coalesce(sum(coalesce(actual, maximum))
                        FILTER (WHERE kind = 'purchase'), 0) AS purchases
        FROM entries WHERE substr(started, 1, 7) = ?
    """, (month,)).fetchone()
    return {
        "month_jst": month,
        "spent_yen": totals["spent"],
        "pending_yen": totals["pending"],
        "remaining_yen": MONTHLY_LIMIT - totals["spent"] - totals["pending"],
        "purchase_remaining_yen": PURCHASE_LIMIT - totals["purchases"],
    }


def available_units(db, purchase_id):
    row = db.execute("""
        SELECT units - (SELECT coalesce(sum(units), 0) FROM entries WHERE purchase_id = ?)
        FROM entries WHERE operation = ? AND kind = 'purchase' AND actual > 0
    """, (purchase_id, purchase_id)).fetchone()
    if row is None:
        raise Blocked("A settled purchase is required")
    return row[0]


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise Blocked("Operation and explicit user approval references are required")
    return value.strip()


def nonnegative(value):
    if type(value) is not int or value < 0:
        raise Blocked("Expected a known non-negative integer")
    return value


def reserve(db, operation, *, approval=None, kind, maximum=None, units=0,
            purchase_id=None, clock=lambda: datetime.now(JST)):
    """Commit a single manual authorization before any simulated work starts."""
    operation, approval = identifier(operation), identifier(approval)
    nonnegative(maximum)
    nonnegative(units)
    if kind == "consume":
        purchase_id = identifier(purchase_id)
        if maximum != 0 or not units:
            raise Blocked("Prepaid use requires units and zero extra cost")
    elif kind in ("charge", "purchase"):
        if not maximum or purchase_id is not None or (kind == "purchase") != bool(units):
            raise Blocked("Specify a positive maximum and units only for a purchase")
    else:
        raise Blocked("Unsupported operation")

    with db:
        # Serialize the balance check and insertion across CLI processes.
        db.execute("BEGIN IMMEDIATE")
        started = clock().astimezone(JST).isoformat()
        month = started[:7]
        balance = status(db, month)
        if maximum > balance["remaining_yen"]:
            raise Blocked("Monthly budget exceeded")
        if kind == "purchase" and maximum > balance["purchase_remaining_yen"]:
            raise Blocked("Monthly prepaid purchase limit exceeded")
        if kind == "consume" and units > available_units(db, purchase_id):
            raise Blocked("Insufficient prepaid units")
        try:
            db.execute("""
                INSERT INTO entries
                (operation, approval, started, kind, maximum, actual, units, purchase_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (operation, approval, started, kind, maximum,
                  0 if kind == "consume" else None, units, purchase_id))
        except sqlite3.IntegrityError as exc:
            raise Blocked("Operation or approval already used") from exc
        return status(db, month)


def run_once(db, operation, start, **request):
    """Invoke a simulator once. On error keep the reservation for reconciliation."""
    reserve(db, operation, **request)
    return start(operation)


def settle(db, operation, actual):
    """Keep the original month, even for late confirmations or overruns."""
    nonnegative(actual)
    with db:
        entry = db.execute("""
            UPDATE entries SET actual = ? WHERE operation = ? AND actual IS NULL
            RETURNING started, maximum
        """, (actual, identifier(operation))).fetchone()
        if entry is None:
            raise Blocked("No pending operation with this ID")
        result = status(db, entry["started"][:7])
        result["overrun_yen"] = max(0, actual - entry["maximum"])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="initialize a new empty ledger once")
    show = commands.add_parser("status")
    show.add_argument("--purchase-id")
    start = commands.add_parser("reserve", allow_abbrev=False)
    start.add_argument("operation")
    start.add_argument("--kind", choices=("charge", "purchase", "consume"), required=True)
    start.add_argument("--approval", required=True, help="unique reference to user approval")
    start.add_argument("--max-yen", type=int, required=True)
    start.add_argument("--units", type=int, default=0)
    start.add_argument("--purchase-id")
    finish = commands.add_parser("settle")
    finish.add_argument("operation")
    finish.add_argument("--actual-yen", type=int, required=True)
    args = parser.parse_args()
    try:
        if args.command == "init":
            initialize(LEDGER)
        with closing(connect(LEDGER)) as db:
            if args.command == "reserve":
                result = reserve(db, args.operation, approval=args.approval, kind=args.kind,
                                 maximum=args.max_yen, units=args.units,
                                 purchase_id=args.purchase_id)
            elif args.command == "settle":
                result = settle(db, args.operation, args.actual_yen)
            else:
                result = status(db, datetime.now(JST).strftime("%Y-%m"))
                if args.command == "status":
                    result["pending_operations"] = [dict(row) for row in db.execute("""
                        SELECT operation, started, maximum AS max_yen
                        FROM entries WHERE actual IS NULL ORDER BY started
                    """)]
                    if args.purchase_id:
                        result["remaining_units"] = available_units(db, args.purchase_id)
        print(json.dumps(result, indent=2))
    except (Blocked, sqlite3.Error, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
