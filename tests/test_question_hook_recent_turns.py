import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from examples import question_hook
from examples.question_hook import RecentTurns, forward

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample.json"
MATCH = {"id": "orchard-1", "reference": "examples/sample.json#orchard-1"}
OK = json.dumps({"version": 1, "operation": "search", "status": "ok",
                 "references": [MATCH]}).encode()
EMPTY = {"action": "continue", "references": []}


def event(turn, question="blue orchard"):
    return {"event": "before_first_answer", "turn": turn, "question": question}


class CountingRun:
    def __init__(self, stdout=OK):
        self.calls = 0
        self.stdout = stdout
        self.last_args = None
        self.last_kwargs = None

    def __call__(self, args, **kwargs):
        self.calls += 1
        self.last_args = args
        self.last_kwargs = kwargs
        if isinstance(self.stdout, BaseException):
            raise self.stdout
        return Mock(stdout=self.stdout)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class AttemptHistoryTests(unittest.TestCase):
    def test_255_through_258_all_search_and_record_stays_bounded(self):
        run = CountingRun()
        seen = RecentTurns()
        for i in range(258):
            response = forward(event(f"t-{i}"), SAMPLE, seen, run)
            self.assertEqual(response["references"], [MATCH], f"turn {i}")
        self.assertEqual(run.calls, 258)
        self.assertEqual(len(seen), 256)

    def test_ten_thousand_turns_all_search_bounded(self):
        run = CountingRun()
        seen = RecentTurns()
        for i in range(10_000):
            forward(event(f"t-{i}"), SAMPLE, seen, run)
        self.assertEqual(run.calls, 10_000)
        self.assertEqual(len(seen), 256)

    def test_full_state_duplicate_blocked_before_eviction(self):
        seen = RecentTurns(capacity=3)
        for turn in ("t-1", "t-2", "t-3"):
            self.assertTrue(seen.claim(turn))
        # 가득 찬 상태에서 가장 오래된 턴 재전달: 중복 확인이 먼저이므로 차단
        # (제거가 먼저였다면 t-1이 지워졌다가 다시 허용됐을 것)
        self.assertFalse(seen.claim("t-1"))
        # 중복이 순서를 갱신하지 않으므로 다음 신규 턴이 t-1을 제거한다
        self.assertTrue(seen.claim("t-4"))
        self.assertFalse(seen.claim("t-2"))
        self.assertTrue(seen.claim("t-5"))
        self.assertTrue(seen.claim("t-2"))

    def test_duplicate_does_not_refresh_fifo_order(self):
        seen = RecentTurns(capacity=3)
        seen.claim("t-1")
        seen.claim("t-2")
        seen.claim("t-3")
        self.assertFalse(seen.claim("t-1"))
        self.assertTrue(seen.claim("t-4"))
        self.assertTrue(seen.claim("t-1"))
        self.assertFalse(seen.claim("t-3"))
        self.assertTrue(seen.claim("t-5"))
        self.assertTrue(seen.claim("t-3"))

    def test_evicted_turn_is_searched_again(self):
        run = CountingRun()
        seen = RecentTurns(capacity=2)
        forward(event("t-1"), SAMPLE, seen, run)
        forward(event("t-2"), SAMPLE, seen, run)
        forward(event("t-1"), SAMPLE, seen, run)
        self.assertEqual(run.calls, 2)
        forward(event("t-3"), SAMPLE, seen, run)
        forward(event("t-1"), SAMPLE, seen, run)
        self.assertEqual(run.calls, 4)

    def test_invalid_construction_rejected(self):
        for kwargs in ({"capacity": 0}, {"capacity": -1}, {"capacity": 2.5},
                       {"ttl_seconds": 0}, {"ttl_seconds": -1},
                       {"ttl_seconds": float("inf")}, {"ttl_seconds": float("nan")},
                       {"ttl_seconds": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RecentTurns(**kwargs)


class TtlTests(unittest.TestCase):
    def test_without_ttl_retained_turn_stays_blocked(self):
        seen = RecentTurns()
        self.assertTrue(seen.claim("t-1"))
        self.assertFalse(seen.claim("t-1"))

    def test_ttl_boundary_exact_expiry_allows_again(self):
        clock = Clock()
        seen = RecentTurns(ttl_seconds=10, clock=clock)
        self.assertTrue(seen.claim("t-1"))
        clock.now = 9.999
        self.assertFalse(seen.claim("t-1"))
        clock.now = 10.0
        self.assertTrue(seen.claim("t-1"))

    def test_ttl_duplicate_does_not_extend_expiry(self):
        clock = Clock()
        seen = RecentTurns(ttl_seconds=10, clock=clock)
        seen.claim("t-1")
        clock.now = 5
        self.assertFalse(seen.claim("t-1"))
        clock.now = 10
        self.assertTrue(seen.claim("t-1"))

    def test_ttl_and_capacity_eviction_together(self):
        clock = Clock()
        seen = RecentTurns(capacity=256, ttl_seconds=3600, clock=clock)
        for i in range(257):
            self.assertTrue(seen.claim(f"t-{i}"))
            clock.now += 1
        self.assertEqual(len(seen), 256)


class ForwardContractTests(unittest.TestCase):
    def test_first_256_timeouts_then_257th_searches(self):
        seen = RecentTurns()
        timeout_run = CountingRun(stdout=subprocess.TimeoutExpired("x", 0.4))
        for i in range(256):
            self.assertEqual(forward(event(f"t-{i}"), SAMPLE, seen, timeout_run), EMPTY)
        good = CountingRun()
        response = forward(event("t-256"), SAMPLE, seen, good)
        self.assertEqual(response["references"], [MATCH])
        self.assertEqual(good.calls, 1)

    def test_failed_attempt_is_recorded_no_immediate_retry(self):
        seen = RecentTurns()
        bad = CountingRun(stdout=subprocess.TimeoutExpired("x", 0.4))
        forward(event("t-1"), SAMPLE, seen, bad)
        forward(event("t-1"), SAMPLE, seen, bad)
        self.assertEqual(bad.calls, 1)

    def test_invalid_events_never_record_or_evict(self):
        run = CountingRun()
        seen = RecentTurns(capacity=2)
        forward(event("t-1"), SAMPLE, seen, run)
        bad_events = (
            {"event": "after_answer", "turn": "t-2", "question": "blue orchard"},
            {"event": "before_first_answer", "turn": "bad id!", "question": "blue orchard"},
            {"event": "before_first_answer", "turn": "t-2", "question": "   "},
            {"event": "before_first_answer", "turn": "t-2", "question": "전" * 342},
            {"event": "before_first_answer", "turn": "t-2", "question": "\ud800"},
            {"event": "before_first_answer", "turn": "t-2", "question": "blue orchard", "extra": 1},
        )
        for bad_event in bad_events:
            with self.subTest(event=bad_event.get("turn")):
                self.assertEqual(forward(bad_event, SAMPLE, seen, run), EMPTY)
        self.assertEqual(len(seen), 1)
        self.assertEqual(run.calls, 1)
        forward(event("t-2"), SAMPLE, seen, run)
        self.assertEqual(run.calls, 2)

    def test_question_utf8_byte_boundary_1024(self):
        question = "전" * 341 + "x"
        self.assertEqual(len(question.encode("utf-8")), 1024)
        run = CountingRun()
        forward(event("t-1", question), SAMPLE, RecentTurns(), run)
        self.assertEqual(run.calls, 1)

    def test_run_arguments_and_environment_unchanged(self):
        run = CountingRun()
        forward(event("t-1"), SAMPLE, RecentTurns(), run)
        args, kwargs = run.last_args, run.last_kwargs
        self.assertEqual(args[-3:], [str(SAMPLE), "--", "blue orchard"])
        self.assertIn("-I", args)
        self.assertIn("-B", args)
        self.assertEqual(kwargs["timeout"], 0.4)
        self.assertEqual(kwargs["env"], {"LANG": "C.UTF-8", "PATH": os.defpath})

    def test_same_turn_id_in_separate_sessions_searches_once_each(self):
        run = CountingRun()
        forward(event("t-1"), SAMPLE, RecentTurns(), run)
        forward(event("t-1"), SAMPLE, RecentTurns(), run)
        self.assertEqual(run.calls, 2)


class MainLoopTests(unittest.TestCase):
    def test_main_jsonl_300_new_and_one_duplicate(self):
        lines = [json.dumps(event(f"t-{i}")).encode() + b"\n" for i in range(300)]
        # 중복은 보관 중인 최근 턴(256개 용량 안)으로 고른다
        lines.append(json.dumps(event("t-299")).encode() + b"\n")
        stdout = io.StringIO()
        calls = {"n": 0}

        def fake_run(args, **kwargs):
            calls["n"] += 1
            return Mock(stdout=OK)

        real_forward = question_hook.forward

        class FakeStdin:
            def __init__(self, data):
                self.buffer = io.BytesIO(data)

        with patch.object(sys, "argv", ["question_hook.py", str(SAMPLE)]), \
                patch.object(sys, "stdin", FakeStdin(b"".join(lines))), \
                patch.object(sys, "stdout", stdout), \
                patch.object(question_hook, "forward",
                             lambda e, c, s: real_forward(e, c, s, fake_run)):
            question_hook.main()

        responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(responses), 301)
        self.assertEqual(calls["n"], 300)
        self.assertEqual(responses[0]["references"], [MATCH])
        self.assertEqual(responses[-1]["references"], [])


if __name__ == "__main__":
    unittest.main()