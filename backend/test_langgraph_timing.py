from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.graph.trip_planner import LangGraphTripPlanner, _timed_node  # noqa: E402
from app.graph.actor_runtime import timed_actor_node  # noqa: E402
from app.config import (  # noqa: E402
    Settings,
    build_langchain_run_config,
    configure_langsmith_environment,
    get_observability_status,
)
from app.models.schemas import TripRequest  # noqa: E402


class LangGraphTimingTests(unittest.TestCase):
    def test_langsmith_workspace_id_rejects_project_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a workspace UUID"):
            Settings(langsmith_workspace_id="trip-planner", _env_file=None)

    def test_langsmith_environment_uses_trip_planner_project(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ENABLE_LANGSMITH_TRACING": "true",
                "LANGSMITH_TRACING": "",
                "LANGSMITH_TRACING_V2": "",
                "LANGSMITH_API_KEY": "test-langsmith-key",
                "LANGSMITH_PROJECT": "",
            },
            clear=False,
        ):
            settings = Settings()
            configure_langsmith_environment(settings)
            status = get_observability_status(settings)

            self.assertEqual(os.environ["LANGSMITH_TRACING"], "true")
            self.assertEqual(os.environ["LANGSMITH_PROJECT"], "trip-planner")
            self.assertTrue(status["trace_enabled"])
            self.assertEqual(status["project"], "trip-planner")

    def test_langsmith_requested_without_key_is_disabled(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ENABLE_LANGSMITH_TRACING": "true",
                "LANGSMITH_TRACING": "",
                "LANGSMITH_TRACING_V2": "",
                "LANGSMITH_API_KEY": "",
            },
            clear=False,
        ):
            settings = Settings()
            configure_langsmith_environment(settings)
            status = get_observability_status(settings)

            self.assertTrue(status["trace_requested"])
            self.assertFalse(status["trace_enabled"])
            self.assertEqual(os.environ["LANGSMITH_TRACING"], "false")

    def test_langchain_run_config_tags_trip_planner_components(self) -> None:
        config = build_langchain_run_config("Route Strategist LLM", model="test-model")

        self.assertEqual(config["run_name"], "Route Strategist LLM")
        self.assertIn("trip-planner", config["tags"])
        self.assertEqual(config["metadata"]["app"], "trip-planner")
        self.assertEqual(config["metadata"]["langsmith_project"], "trip-planner")
        self.assertEqual(config["metadata"]["ls_model_name"], "test-model")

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

    @patch("app.graph.actor_runtime.is_langsmith_tracing_enabled", return_value=False)
    def test_timed_actor_node_logs_success_elapsed_time(self, _tracing_enabled) -> None:
        @timed_actor_node("Sample Actor")
        def actor(_state):
            return {"current_step": "actor_done"}

        output = io.StringIO()
        with redirect_stdout(output):
            result = actor({})

        logs = output.getvalue()
        self.assertEqual({"current_step": "actor_done"}, result)
        self.assertIn("[ACTOR][TIMING] actor=Sample Actor start", logs)
        self.assertIn("[ACTOR][TIMING] actor=Sample Actor done elapsed_ms=", logs)
        self.assertIn("current_step=actor_done", logs)

    @patch("app.graph.actor_runtime.is_langsmith_tracing_enabled", return_value=False)
    def test_timed_actor_node_logs_failure_and_reraises(self, _tracing_enabled) -> None:
        @timed_actor_node("Bad Actor")
        def actor(_state):
            raise RuntimeError("actor boom")

        output = io.StringIO()
        with self.assertRaises(RuntimeError), redirect_stdout(output):
            actor({})

        logs = output.getvalue()
        self.assertIn("[ACTOR][TIMING] actor=Bad Actor start", logs)
        self.assertIn("[ACTOR][TIMING] actor=Bad Actor failed elapsed_ms=", logs)
        self.assertIn("error=actor boom", logs)

    @patch("app.graph.trip_planner.build_agent_diagnostics", return_value={})
    def test_plan_trip_with_diagnostics_logs_total_elapsed_time(self, _diagnostics) -> None:
        class FakeApp:
            def __init__(self):
                self.initial_state = None

            def invoke(self, initial_state):
                self.initial_state = initial_state
                return {
                    **initial_state,
                    "loop_count": 1,
                    "verify_count": 0,
                    "violations": None,
                    "current_step": "quality_passed",
                    "gathered_context": {"weather": [], "attractions": []},
                    "final_plan": {
                        "city": "Shanghai",
                        "start_date": "2026-04-20",
                        "end_date": "2026-04-20",
                        "days": [
                            {
                                "date": "2026-04-20",
                                "day_index": 0,
                                "description": "Easy day",
                                "transportation": "public transit",
                                "accommodation": "hotel",
                                "hotel": None,
                                "attractions": [],
                                "meals": [],
                            }
                        ],
                        "weather_info": [],
                        "overall_suggestions": "Keep the pace light.",
                        "budget": {
                            "total_attractions": 0,
                            "total_hotels": 0,
                            "total_meals": 0,
                            "total_transportation": 0,
                            "total": 0,
                        },
                    },
                }

        request = TripRequest(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-20",
            travel_days=1,
            transportation="public transit",
            accommodation="hotel",
            preferences=[],
        )
        fake_app = FakeApp()
        planner = LangGraphTripPlanner.__new__(LangGraphTripPlanner)
        planner.app = fake_app

        output = io.StringIO()
        with redirect_stdout(output):
            trip_plan, diagnostics = planner.plan_trip_with_diagnostics(request)

        logs = output.getvalue()
        self.assertEqual("Shanghai", trip_plan.city)
        self.assertEqual({}, diagnostics)
        self.assertEqual({}, fake_app.initial_state["actor_timing"])
        self.assertIn("[LANGGRAPH][TOTAL_TIMING] trip_planning start", logs)
        self.assertIn("[LANGGRAPH][TOTAL_TIMING] trip_planning done elapsed_ms=", logs)
        self.assertIn("current_step=quality_passed", logs)


if __name__ == "__main__":
    unittest.main()
