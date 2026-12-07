"""Vendor-neutral demonstration of a host-owned question event stream."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

MAX_EVENT_BYTES = 4096
TURN_ID = re.compile(r"[a-zA-Z0-9._-]{1,64}")


def forward(event, collection, seen, run=subprocess.run):
    response = {"action": "continue", "references": []}
    if not isinstance(event, dict) or set(event) != {"event", "turn", "question"}:
        return response
    turn, question = event["turn"], event["question"]
    if (event["event"] != "before_first_answer" or not isinstance(turn, str) or not TURN_ID.fullmatch(turn)
            or turn in seen or len(seen) >= 256 or not isinstance(question, str)
            or not question.strip() or len(question.encode()) > 1024):
        return response
    seen.add(turn)
    try:
        result = run(
            [sys.executable, "-I", "-B", "-m", "foliolamp_adapter", str(collection), "--", question],
            timeout=0.4,
            capture_output=True,
            check=True,
            env={"LANG": "C.UTF-8", "PATH": os.defpath},
        )
        if len(result.stdout) > MAX_EVENT_BYTES:
            return response
        decoded = json.loads(result.stdout)
        if decoded["version"] == 1 and decoded["operation"] == "search" and decoded["status"] == "ok":
            response["references"] = decoded["references"]
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path, help="catalog passed by the host at launch")
    args = parser.parse_args()
    collection = args.collection.resolve()
    seen = set()
    while line := sys.stdin.buffer.readline(MAX_EVENT_BYTES + 1):
        if len(line) > MAX_EVENT_BYTES:
            print(json.dumps({"action": "continue", "references": []}), flush=True)
            break
        try:
            event = json.loads(line)
            answer = forward(event, collection, seen)
        except (ValueError, UnicodeError, RecursionError):
            answer = {"action": "continue", "references": []}
        print(json.dumps(answer, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
