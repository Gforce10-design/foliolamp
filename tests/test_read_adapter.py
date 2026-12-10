import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock

from examples.question_hook import RecentTurns, forward
from foliolamp_adapter import find, JsonCollection


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples/sample.json"
MATCH = {"id": "orchard-1", "reference": "examples/sample.json#orchard-1"}
EVENT = {"event": "before_first_answer", "turn": "test-1", "question": "blue orchard"}
EMPTY = {"action": "continue", "references": []}


class AdapterTests(unittest.TestCase):
    def test_contract_match_and_miss(self):
        adapter = JsonCollection(SAMPLE)
        self.assertEqual(find(adapter, "blue orchard"), {
            "version": 1, "operation": "search", "status": "ok", "references": [MATCH],
        })
        self.assertEqual(find(adapter, "unknown")["status"], "no_results")

    def test_request_scope_errors_and_unsafe_references(self):
        adapter = Mock()
        for query, limit in (("", 3), ("x" * 1025, 3), ("blue orchard", 4), ("blue orchard", True)):
            with self.subTest(query=query[:10], limit=limit):
                self.assertEqual(find(adapter, query, limit)["status"], "invalid_request")
        adapter.search.assert_not_called()
        adapter.search.side_effect = PermissionError
        self.assertEqual(find(adapter, "blue orchard")["status"], "access_denied")
        adapter.search.side_effect = None
        for value in ("../secret", "/absolute", "https://example.test/", "safe.md\ncommand"):
            adapter.search.return_value = [{"id": "record", "reference": value}]
            self.assertEqual(find(adapter, "blue orchard")["status"], "unavailable")

    def test_hook_event_handoff_and_duplicate(self):
        runner = Mock(return_value=Mock(stdout=json.dumps(find(JsonCollection(SAMPLE), "blue orchard")).encode()))
        seen = RecentTurns()
        self.assertEqual(forward(EVENT, SAMPLE, seen, runner), {"action": "continue", "references": [MATCH]})
        self.assertEqual(forward(EVENT, SAMPLE, seen, runner), EMPTY)
        self.assertEqual(forward(dict(EVENT, collection="/other"), SAMPLE, seen, runner), EMPTY)
        runner.assert_called_once()
        self.assertEqual(runner.call_args.args[0][-3:], [str(SAMPLE), "--", EVENT["question"]])

    def test_hook_timeout_and_bad_output_continue(self):
        for runner in (Mock(side_effect=subprocess.TimeoutExpired("fixture", 0.4)),
                       Mock(return_value=Mock(stdout=b"{}"))):
            self.assertEqual(forward(EVENT, SAMPLE, RecentTurns(), runner), EMPTY)
        self.assertEqual(forward(dict(EVENT, event="after_answer"), SAMPLE, RecentTurns(), Mock()), EMPTY)


if __name__ == "__main__":
    unittest.main()
