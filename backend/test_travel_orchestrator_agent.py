from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.travel_orchestrator_agent import (  # noqa: E402
    TravelOrchestratorDecision,
    orchestrate_next_agent,
)


def _working_context(*, ready: bool = False, missing: list[str] | None = None, current_step: str = "memory_curated") -> dict:
    return {
        "trip": {"city": "Shanghai", "travel_days": 1},
        "constraints": {},
        "memory_context": {"prompt_summary": "User prefers relaxed pacing."},
        "collection_status": {
            "ready_for_planning": ready,
            "missing_steps": list(missing or []),
            "required": {"weather_required": True, "attractions_required": True},
            "completed": {"weather_done": ready, "attractions_done": ready},
        },
        "gathered_context": {
            "attractions": [{"name": "Museum"}] if ready else [],
            "weather": [{"date": "2026-06-14"}] if ready else None,
            "hotels": [],
            "local_events": [],
            "transit_evidence": [],
        },
        "evidence_facts": [],
        "info_scout": {"evidence_count": 2 if ready else 0},
        "route_strategy": {},
        "scheduler": {},
        "quality_report": {},
        "route_decision_points": [],
        "route_experience_cards": [],
        "decision_state": {"current_step": current_step, "loop_count": 0, "max_loops": 5},
        "decision_log": [],
        "warnings": [],
    }


class TravelOrchestratorAgentTests(unittest.TestCase):
    def test_llm_routes_ready_context_to_route_strategist(self):
        decision = TravelOrchestratorDecision(
            next_agent="route_strategist",
            confidence=0.91,
            reason="Info collection is complete; route tradeoffs are next.",
            handoff_summary="Prepare route decision points.",
        )
        with (
            patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=True, llm_api_key="k")),
            patch("app.services.travel_orchestrator_agent._call_travel_orchestrator_llm", return_value=decision),
        ):
            result = orchestrate_next_agent(working_context=_working_context(ready=True))

        self.assertEqual(result.evaluation_mode, "llm")
        self.assertEqual(result.decision.next_agent, "route_strategist")
        self.assertFalse(result.diagnostics["guarded"])

    def test_guardrail_blocks_route_strategist_when_info_is_missing(self):
        decision = TravelOrchestratorDecision(
            next_agent="route_strategist",
            confidence=0.95,
            reason="Jump to semantic routing.",
            handoff_summary="Route now.",
        )
        with (
            patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=True, llm_api_key="k")),
            patch("app.services.travel_orchestrator_agent._call_travel_orchestrator_llm", return_value=decision),
        ):
            result = orchestrate_next_agent(working_context=_working_context(missing=["weather_required"]))

        self.assertEqual(result.evaluation_mode, "llm")
        self.assertEqual(result.decision.next_agent, "info_scout")
        self.assertTrue(result.diagnostics["guarded"])
        self.assertIn("weather_required", result.decision.required_context_gaps)

    def test_fallback_routes_missing_context_to_info_scout(self):
        with patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=False, llm_api_key="")):
            result = orchestrate_next_agent(working_context=_working_context(missing=["attractions_required"]))

        self.assertEqual(result.evaluation_mode, "fallback")
        self.assertEqual(result.decision.next_agent, "info_scout")
        self.assertIn("attractions_required", result.decision.blocked_by)

    def test_fallback_routes_after_route_strategy_to_hybrid_scheduler(self):
        context = _working_context(ready=True, current_step="route_strategy_ready")
        context["route_strategy"] = {"has_skeleton": True, "day_count": 1, "decision_count": 2}
        with patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=False, llm_api_key="")):
            result = orchestrate_next_agent(working_context=context)

        self.assertEqual(result.decision.next_agent, "hybrid_scheduler")
        self.assertIn("Route Strategist", result.decision.reason)


if __name__ == "__main__":
    unittest.main()
