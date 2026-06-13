from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.trip_planner_agent import _timed_node  # noqa: E402


class LangGraphTimingTests(unittest.TestCase):
    def test_timed_node_logs_success_elapsed_time(self) -> None:
        def node(_state):
            return {"current_step": "done"}

        output = io.StringIO()
        with redirect_stdout(output):
            result = _timed_node("sample_node", node)({})

        logs = output.getvalue()
        self.assertEqual({"current_step": "done"}, result)
        self.assertIn("[LANGGRAPH][TIMING] node=sample_node start", logs)
        self.assertIn("[LANGGRAPH][TIMING] node=sample_node done elapsed_ms=", logs)
        self.assertIn("current_step=done", logs)

    def test_timed_node_logs_failure_and_reraises(self) -> None:
        def node(_state):
            raise RuntimeError("boom")

        output = io.StringIO()
        with self.assertRaises(RuntimeError), redirect_stdout(output):
            _timed_node("bad_node", node)({})

        logs = output.getvalue()
        self.assertIn("[LANGGRAPH][TIMING] node=bad_node start", logs)
        self.assertIn("[LANGGRAPH][TIMING] node=bad_node failed elapsed_ms=", logs)
        self.assertIn("error=boom", logs)


if __name__ == "__main__":
    unittest.main()
