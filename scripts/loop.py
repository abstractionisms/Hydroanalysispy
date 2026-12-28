"""
Run the checks as a bounded repair loop.

    python -m scripts.loop --start "Fix the X" --done "Y matches the agency file"
    python -m scripts.loop                  # one attempt: run every check
    python -m scripts.loop --only tests app # one attempt with some checks
    python -m scripts.loop --status         # is the last full pass for this exact code?

Each attempt ends in one state, saved in runs/loop.json so that a later session
can pick up without the conversation:

- accepted   every check passed
- repair     something failed; the defects are the work order for the next attempt
- blocked    only outside causes: no network, a rate limit, a service that is down
- exhausted  three attempts used, or the same defects on unchanged code

A pass counts only for the code it ran on. A full pass is written to
docs/validation/last-check.json with a fingerprint of the code, and --status
says when the code has changed since.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "runs" / "loop.json"
LAST_PASS = ROOT / "docs" / "validation" / "last-check.json"
MAX_ATTEMPTS = 3
CHECKS = {
    "tests": ["-m", "pytest", "-q", "tests"],
    "stations": ["-m", "scripts.check_stations"],
    "ratings": ["-m", "scripts.check_ratings"],
    "sense": ["-m", "scripts.check_sense"],
    "app": ["-m", "scripts.check_app"],
}
CODE = ["hydrology", "scripts", "tests", "requirements.txt", "nwis_inventory_filtered_data_only.txt"]
OUTSIDE = re.compile(r"rate ?limit|HTTP (429|5\d\d)|Connection|Timeout|timed out|did not respond|could not be reached", re.I)
FAILURE = re.compile(r"^(?:FAILED|ERROR|FAIL|Fail)\s+(.+)$")


def fingerprint(root: Path = ROOT) -> str:
    """A short hash of the code, the same whatever the line endings."""
    digest = hashlib.sha256()
    for name in CODE:
        top = root / name
        files = sorted(top.rglob("*")) if top.is_dir() else [top]
        for path in files:
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                digest.update(path.relative_to(root).as_posix().encode())
                digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def find_defects(check: str, output: str, exit_code: int) -> list:
    """What failed, one entry each, with the line after it when that explains it."""
    lines = [line.rstrip() for line in output.splitlines()]
    defects = []
    for i, line in enumerate(lines):
        found = FAILURE.match(line.strip())
        if found:
            follow = lines[i + 1].strip() if i + 1 < len(lines) and lines[i + 1].startswith("      ") else ""
            defects.append({"check": check, "defect": found.group(1)[:300], "detail": follow[:300]})
    if exit_code and not defects:
        last = next((line for line in reversed(lines) if line.strip()), "no output")
        defects.append({"check": check, "defect": f"stopped with exit code {exit_code}", "detail": last[:300]})
    return defects


def judge(defects: list, attempt: int, code: str, previous: dict) -> str:
    """The state after an attempt."""
    if not defects:
        return "accepted"
    if all(OUTSIDE.search(f"{d['defect']} {d['detail']}") for d in defects):
        return "blocked"
    same = previous.get("defects") == defects and previous.get("code") == code
    return "exhausted" if attempt >= MAX_ATTEMPTS or same else "repair"


def run_attempt(checks: list, state: dict) -> dict:
    """Run the checks once and return the new state."""
    code, attempt = fingerprint(), state.get("attempt", 0) + 1
    defects, summary = [], {}
    for name in checks:
        print(f"Running {name}...", flush=True)
        done = subprocess.run([sys.executable, *CHECKS[name]], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        defects += find_defects(name, done.stdout + done.stderr, done.returncode)
        summary[name] = next((line.strip("= ") for line in reversed(done.stdout.splitlines()) if line.strip()), "no output")
    return {**state, "attempt": attempt, "code": code, "status": judge(defects, attempt, code, state),
            "repeated": [d for d in defects if d in state.get("defects", [])], "defects": defects, "checks": summary,
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def report(state: dict) -> str:
    """The state as a work order, or as what a reviewer needs."""
    lines = [f"{state['status'].upper()}  attempt {state['attempt']} of {MAX_ATTEMPTS}, code {state['code']}"]
    if state.get("task"):
        lines.append(f"Task: {state['task']}\nDone when: {state.get('done') or 'every check passes'}")
    lines += [f"  {name}: {text}" for name, text in state["checks"].items()]
    lines += [f"- [{d['check']}] {d['defect']}" + (f"\n    {d['detail']}" if d["detail"] else "") for d in state["defects"]]
    if state["repeated"] and state["status"] == "repair":
        lines.append(f"{len(state['repeated'])} of these also failed last time. Try a different approach, not the same one again.")
    lines.append({
        "accepted": "Ready for review. The checks passed; a person still approves.",
        "repair": "Fix these defects, not the checks, then run again.",
        "blocked": "Nothing here can fix this. Try again later, or say what access is missing.",
        "exhausted": "Stop. Hand back these defects and what was tried, or choose a smaller task.",
    }[state["status"]])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", metavar="TASK", help="begin a new task with three attempts")
    parser.add_argument("--done", metavar="TEXT", help="with --start: what must be true at the end")
    parser.add_argument("--only", nargs="+", choices=list(CHECKS), help="run only these checks")
    parser.add_argument("--status", action="store_true", help="compare the last full pass with the code")
    options = parser.parse_args()

    if options.status:
        last = json.loads(LAST_PASS.read_text(encoding="utf-8")) if LAST_PASS.exists() else {}
        fresh = last.get("code") == fingerprint()
        print(f"Last full pass: {last.get('when', 'never')}. " + ("It is for this exact code." if fresh else
              "The code has changed since, so it proves nothing about this version. Run python -m scripts.loop"))
        return 0 if fresh else 1

    STATE.parent.mkdir(exist_ok=True)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    if options.start:
        state = {"task": options.start, "done": options.done, "attempt": 0, "status": "started"}
        STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"Started: {options.start}")
        return 0
    if state.get("status") == "exhausted":
        print("This task used its attempts. Begin another with --start, smaller if you can.")
        return 1
    if state.get("status") == "accepted":
        state = {**state, "attempt": 0, "defects": []}
    checks = options.only or list(CHECKS)
    state = run_attempt(checks, state)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if state["status"] == "accepted" and set(checks) == set(CHECKS):
        LAST_PASS.write_text(json.dumps({key: state[key] for key in ("code", "when", "checks")}, indent=2) + "\n", encoding="utf-8")
    print(report(state))
    return 0 if state["status"] == "accepted" else 1


if __name__ == "__main__":
    sys.exit(main())
