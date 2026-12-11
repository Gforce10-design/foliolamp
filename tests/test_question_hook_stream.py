"""Regressions for byte-bounded JSON Lines input in the demonstration hook."""

import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import question_hook as hook

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample.json"
EMPTY = {"action": "continue", "references": []}
MATCH = {"id": "orchard-1", "reference": "examples/sample.json#orchard-1"}
HIT = {"action": "continue", "references": [MATCH]}
OK = json.dumps({"version": 1, "operation": "search", "status": "ok",
                 "references": [MATCH]}).encode()


def line(turn, size=None, end=b"\n", question="blue orchard"):
    obj = {"event": "before_first_answer", "turn": turn, "question": question}
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    if size is not None:
        if size < len(raw) + len(end):
            raise ValueError("test line is too short")
        raw = raw.ljust(size - len(end))
    return raw + end


class BoundedInput:
    def __init__(self, data):
        self.stream = io.BytesIO(data)

    def readline(self, size):
        if not 0 < size <= 4097:
            raise AssertionError(f"unexpected readline size {size}")
        return self.stream.readline(size)


class HookStreamTests(unittest.TestCase):
    def check_stream(self, data, expected, searches):
        source = BoundedInput(data)
        output = io.StringIO()
        calls = []
        real_forward = hook.forward

        def forward(event, collection, seen):
            def run(args, **kwargs):
                calls.append(event["turn"])
                return SimpleNamespace(stdout=OK)
            return real_forward(event, collection, seen, run)

        with patch.object(sys, "argv", ["question_hook.py", str(SAMPLE)]), \
                patch.object(sys, "stdin", SimpleNamespace(buffer=source)), \
                patch.object(sys, "stdout", output), \
                patch.object(hook, "forward", forward):
            hook.main()

        replies = [json.loads(s) for s in output.getvalue().splitlines()]
        self.assertEqual(replies, expected)
        self.assertEqual(calls, searches)
        self.assertEqual(source.stream.tell(), len(data))

    def test_lf_included_in_limit(self):
        for size in (4095, 4096):
            with self.subTest(size=size):
                self.check_stream(line("A", size) + line("B"), [HIT, HIT], ["A", "B"])

    def test_first_chunk_already_ends_with_lf(self):
        self.check_stream(line("B", 4097) + line("B"), [EMPTY, HIT], ["B"])

    def test_crlf_at_and_across_read_boundary(self):
        for size in (4096, 4097, 4098):
            with self.subTest(size=size):
                data = line("A", size, b"\r\n") + line("B")
                if size == 4096:
                    self.check_stream(data, [HIT, HIT], ["A", "B"])
                else:
                    self.check_stream(data, [EMPTY, HIT], ["B"])

    def test_empty_reply_is_flushed_before_wait_for_line_end(self):
        output = io.StringIO()
        source = BoundedInput(b" " * 4097 + b"\n")
        with patch.object(output, "flush", wraps=output.flush) as flush:
            def read(size):
                if source.stream.tell() == 4097:
                    self.assertTrue(flush.called)
                    self.assertEqual([json.loads(x) for x in output.getvalue().splitlines()], [EMPTY])
                return source.readline(size)

            stdin = SimpleNamespace(buffer=SimpleNamespace(readline=read))
            with patch.object(sys, "argv", ["question_hook.py", str(SAMPLE)]), \
                    patch.object(sys, "stdin", stdin), patch.object(sys, "stdout", output):
                hook.main()
        self.assertEqual(source.stream.tell(), 4098)
        self.assertEqual([json.loads(x) for x in output.getvalue().splitlines()], [EMPTY])

    def test_json_shaped_suffix_is_not_an_event(self):
        # Leading whitespace and the JSON object form ONE oversized JSON line.
        data = (b" " * (4097 * 3)) + line("tail") + line("B")
        self.check_stream(data, [EMPTY, HIT], ["B"])

    def test_consecutive_overflows_including_exact_chunk_multiple(self):
        data = line("A", 4097 * 2) + line("B", 4097 * 4 + 1) + line("C")
        self.check_stream(data, [EMPTY, EMPTY, HIT], ["C"])

    def test_oversized_eof_without_lf(self):
        for size in (4097, 4097 * 2, 4097 * 2 + 3):
            with self.subTest(size=size):
                self.check_stream(line("A", size, b""), [EMPTY], [])

    def test_valid_eof_without_lf_after_overflow(self):
        data = line("A", 5000) + line("B", 4096, b"")
        self.check_stream(data, [EMPTY, HIT], ["B"])

    def test_multibyte_character_split_in_first_chunk(self):
        row = line("A", question="집")
        prefix = b" " * (4096 - row.index("집".encode()))
        self.check_stream(prefix + row + line("B"), [EMPTY, HIT], ["B"])

    def test_invalid_input_and_question_limit_are_separate(self):
        data = (b"bad\n" + b"\xff\n" + line("A", question="전" * 342)
                + line("A", question="전" * 341 + "x"))
        self.check_stream(data, [EMPTY, EMPTY, EMPTY, HIT], ["A"])

    def test_history_survives_without_claim_or_eviction(self):
        turns = [f"t-{i}" for i in range(256)]
        data = b"".join(line(t) for t in turns)
        # The oversized line must neither evict t-0 nor claim the 257th turn.
        data += line("next", 8000) + line("t-0") + line("next") + line("t-0")
        self.check_stream(data, [HIT] * 256 + [EMPTY, EMPTY, HIT, HIT],
                          turns + ["next", "t-0"])


if __name__ == "__main__":
    unittest.main()
