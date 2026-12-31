"""Record local development handoffs. No model calls or command execution."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path


def nonempty(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("expected non-empty text")
    return value.strip()


def token_count(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("token counts cannot be negative")
    return count


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="create a plan or replan after review")
    record = commands.add_parser("record", help="report one implementation or fix")
    show = commands.add_parser("show", help="print the handoff and usage totals")
    for command in (plan, record, show):
        command.add_argument("issue", type=int)
    for command in (plan, record):
        command.add_argument("--model", required=True, type=nonempty)
        command.add_argument("--input-tokens", type=token_count)
        command.add_argument("--output-tokens", type=token_count)
    plan.add_argument("--goal", required=True, type=nonempty)
    plan.add_argument("--file", dest="files", required=True, action="append", type=nonempty)
    plan.add_argument("--accept", required=True, type=nonempty)
    record.add_argument("--result", required=True, type=nonempty, help="short test summary")
    outcome = record.add_mutually_exclusive_group(required=True)
    outcome.add_argument("--pass", dest="passed", action="store_true")
    outcome.add_argument("--failure", type=nonempty, help="stable failure ID")
    args = parser.parse_args()
    if args.issue < 1:
        parser.error("expected a positive GitHub issue number")
    return args


def next_step(attempts):
    if not attempts:
        return "implement"
    if attempts[-1]["passed"]:
        return "done"
    # One implementation and at most two corrective attempts per plan.
    if len(attempts) >= 3:
        return "review"
    if len(attempts) >= 2 and attempts[-1]["failure"] == attempts[-2]["failure"]:
        return "review"
    return "fix"


def usage(events):
    totals = {}
    for event in events:
        counts = totals.setdefault(
            event["model"], {"input_tokens": 0, "output_tokens": 0, "fixes": 0}
        )
        counts["fixes"] += int(event["role"] == "fix")
        for key in ("input_tokens", "output_tokens"):
            # An unknown component makes the total unknown, even across replans.
            if event[key] is None:
                counts[key] = None
            elif counts[key] is not None:
                counts[key] += event[key]
    return totals


def handoff(events):
    start = max(i for i, event in enumerate(events) if event["role"] == "plan")
    attempts = events[start + 1 :]
    return {
        "next": next_step(attempts),
        "plan": events[start],
        "attempts": attempts,
        "usage": usage(events),
    }


def main():
    args = arguments()
    path = Path(".local/handoffs") / f"{args.issue}.jsonl"
    events = []
    if path.exists():
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    step = handoff(events)["next"] if events else "plan"
    if args.command == "show":
        if not events:
            raise SystemExit("No plan for this issue")
    else:
        allowed = ("plan", "review") if args.command == "plan" else ("implement", "fix")
        if step not in allowed:
            raise SystemExit(f"Cannot {args.command}. Next step: {step}")
        event = vars(args).copy()
        event.pop("command")
        event["role"] = "plan" if args.command == "plan" else step
        event["time"] = datetime.now(UTC).isoformat()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        events.append(event)
    result = handoff(events)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["next"] == "review":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
