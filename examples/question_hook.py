"""Vendor-neutral demonstration of a host-owned question event stream."""

import argparse
import json
import math
import os
from collections import OrderedDict
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

MAX_EVENT_BYTES = 4096
TURN_ID = re.compile(r"[a-zA-Z0-9._-]{1,64}")


class RecentTurns:
    """One serial conversation's bounded lookup-attempt history."""

    def __init__(self, capacity=256, ttl_seconds=None, *, clock=monotonic):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")

        if ttl_seconds is not None:
            if type(ttl_seconds) not in (int, float):
                raise ValueError(
                    "ttl_seconds must be finite and positive, or None"
                )
            try:
                ttl_seconds = float(ttl_seconds)
            except OverflowError as exc:
                raise ValueError("ttl_seconds is too large") from exc

            if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
                raise ValueError(
                    "ttl_seconds must be finite and positive, or None"
                )

        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._turns = OrderedDict()

    def __len__(self):
        return len(self._turns)

    def claim(self, turn):
        # forward() validates the ID before calling this method.
        now = self._clock() if self._ttl is not None else None

        if self._ttl is not None:
            while self._turns:
                oldest = next(iter(self._turns))
                if self._turns[oldest] > now:
                    break
                self._turns.popitem(last=False)

        # Duplicate events change neither FIFO order nor expiry.
        if turn in self._turns:
            return False

        # Evict before inserting, so the count never exceeds capacity.
        if len(self._turns) >= self._capacity:
            self._turns.popitem(last=False)

        self._turns[turn] = (
            None if self._ttl is None else now + self._ttl
        )
        return True


def forward(event, collection, seen, run=subprocess.run):
    response = {"action": "continue", "references": []}
    if not isinstance(event, dict) or set(event) != {"event", "turn", "question"}:
        return response
    turn, question = event["turn"], event["question"]
    if (event["event"] != "before_first_answer" or not isinstance(turn, str) or not TURN_ID.fullmatch(turn)
            or not isinstance(question, str) or not question.strip()):
        return response

    try:
        if len(question.encode("utf-8")) > 1024:
            return response
    except UnicodeError:
        return response

    if not seen.claim(turn):
        return response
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
    seen = RecentTurns()
    stream = sys.stdin.buffer
    while line := stream.readline(MAX_EVENT_BYTES + 1):
        if len(line) > MAX_EVENT_BYTES:
            print(json.dumps({"action": "continue", "references": []}), flush=True)
            # One reply per physical line. The first chunk may already end in LF.
            while not line.endswith(b"\n"):
                line = stream.readline(MAX_EVENT_BYTES + 1)
                if not line:
                    return
            continue
        try:
            event = json.loads(line)
            answer = forward(event, collection, seen)
        except (ValueError, UnicodeError, RecursionError):
            answer = {"action": "continue", "references": []}
        print(json.dumps(answer, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
