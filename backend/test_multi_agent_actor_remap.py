from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.info_scout import (  # noqa: E402
    InfoScoutPlan,
    InfoScoutStage,
    InfoScoutToolCall,
    _sanitize_info_scout_plan,
    info_scout_collect_node,
)
from app.agents.quality_critic.actor import (  # noqa: E402
    QualityIssue,
    _guard_quality_repair_diff,
    _repair_plan_within_quality_boundary,
)
from app.agents.route_strategist.actor import (  # noqa: E402
    _fallback_itinerary_skeleton,
    _skeleton_to_trip_plan_draft,
)
from app.graph.nodes import (  # noqa: E402
    RepairAction,
    _attach_actor_run,
    _new_actor_run,
    build_agent_diagnostics,
    build_working_context,
)
from app.models.schemas import TripRequest  # noqa: E402


class MultiAgentActorRemapTests(unittest.TestCase):
    def build_request(self) -> TripRequest:
        return TripRequest(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-21",
            travel_days=2,
            transportation="public transit",
            accommodation="hotel",
            preferences=["museum", "relaxed pace"],
            free_text_input="Please keep walking light.",
        )

    def base_state(self) -> dict:
        request = self.build_request()
        return {
            "request": request,
            "sop_required": {
                "weather_required": True,
                "attractions_required": True,
                "hotels_required": True,
                "transit_required": True,
                "local_events_optional": False,
            },
            "sop_completed": {
                "weather_done": False,
                "attractions_done": False,
                "hotels_done": False,
                "transit_done": False,
            },
            "gathered_context": {
                "attractions": [],
                "weather": None,
                "hotels": [],
                "local_events": [],
                "transit_evidence": [],
            },
            "evidence_facts": [],
            "info_scout_plan_id": 0,
            "info_scout_stage_index": 0,
            "info_scout_processed_call_ids": [],
            "info_scout_worker_results": [],
            "info_scout_worker_call": None,
            "working_context": {},
            "decision_ledger": [],
            "tool_call_history": [],
            "candidate_filter_notes": [],
            "loop_count": 0,
            "max_loops": 5,
        }

    def test_info_scout_guardrail_adds_required_tools_and_defers_transit(self):
        state = self.base_state()
        weak_plan = InfoScoutPlan(
            stages=[
                InfoScoutStage(
                    stage_id="single",
                    parallel_calls=[
                        InfoScoutToolCall(
                            tool_name="search_attractions_tool",
                            tool_input={},
                            purpose="Only attractions.",
                        ),
                        InfoScoutToolCall(
                            tool_name="estimate_transit_time_tool",
                            tool_input={},
                            purpose="Too early transit.",
                        ),
                    ],
                )
            ],
            reason="Incomplete draft plan.",
            ready_after_execution=True,
        )

        sanitized = _sanitize_info_scout_plan(state, weak_plan)
        stages = sanitized.model_dump(mode="json")["stages"]
        tools_by_stage = [[call["tool_name"] for call in stage["parallel_calls"]] for stage in stages]
        flattened = [tool for stage_tools in tools_by_stage for tool in stage_tools]

        self.assertIn("search_attractions_tool", flattened)
        self.assertIn("query_weather_tool", flattened)
        self.assertIn("search_hotels_tool", flattened)
        transit_stage_index = next(
            idx for idx, stage_tools in enumerate(tools_by_stage) if "estimate_transit_time_tool" in stage_tools
        )
        self.assertGreater(transit_stage_index, 0)

    def test_info_scout_collect_ignores_previous_plan_worker_results(self):
        state = self.base_state()
        state["info_scout_plan_id"] = 2
        state["info_scout_plan"] = {"stages": [{"stage_id": "weather", "parallel_calls": []}]}
        state["info_scout_worker_results"] = [
            {
                "plan_id": 1,
                "call_id": "old-weather-call",
                "stage_index": 0,
                "tool_name": "query_weather_tool",
                "tool_result": {
                    "tool_name": "query_weather_tool",
                    "tool_input": {"city": "Shanghai"},
                    "success": True,
                    "text": "old",
                    "items": [{"date": "2026-04-20", "day_weather": "old"}],
                    "warning": None,
                    "meta": {},
                },
            },
            {
                "plan_id": 2,
                "call_id": "new-weather-call",
                "stage_index": 0,
                "tool_name": "query_weather_tool",
                "tool_result": {
                    "tool_name": "query_weather_tool",
                    "tool_input": {"city": "Shanghai"},
                    "success": True,
                    "text": "new",
                    "items": [{"date": "2026-04-20", "day_weather": "new"}],
                    "warning": None,
                    "meta": {},
                },
            },
        ]

        result = info_scout_collect_node(state)

        self.assertEqual(len(result["tool_call_history"]), 1)
        self.assertEqual(result["tool_call_history"][0]["summary"], "new")
        self.assertEqual(result["info_scout_processed_call_ids"], ["new-weather-call"])
        self.assertEqual(result["actor_runs"][-1]["actor_name"], "Info Scout")
        self.assertEqual(result["decision_ledger"][-1]["decision_type"], "actor_run_decision")
        self.assertEqual(result["working_context"]["actor_runs"][-1]["actor_name"], "Info Scout")

    def test_actor_run_attaches_trace_and_decision_ledger(self):
        state = self.base_state()
        actor_run = _new_actor_run(
            actor_name="Route Strategist",
            goal="Make route tradeoffs.",
            summary="kept one core attraction",
            reason="The attraction matched real-time evidence and the user's pace.",
            decision={"action": "build_itinerary_skeleton", "kept": 1},
            evidence_refs=["fact_attraction_1"],
            confidence=0.81,
            evaluation_mode="llm",
            current_step="route_strategy_done",
        )
        result = {"current_step": "route_strategy_done"}

        _attach_actor_run(state, result, actor_run)
        merged_state = {**state, **result}
        diagnostics = build_agent_diagnostics(merged_state)

        self.assertEqual(result["actor_runs"][0]["actor_name"], "Route Strategist")
        self.assertEqual(result["decision_ledger"][0]["decision_type"], "actor_run_decision")
        self.assertEqual(result["decision_ledger"][0]["evidence_fact_ids"], ["fact_attraction_1"])
        self.assertEqual(diagnostics["actor_runs"][0]["summary"], "kept one core attraction")
        self.assertEqual(diagnostics["agent_trace"][0]["goal"], "Make route tradeoffs.")

    def test_working_context_is_derived_from_state_not_stale_snapshot(self):
        state = self.base_state()
        state["working_context"] = {
            "collection_status": {"ready_for_planning": True},
            "evidence_facts": [{"fact_id": "stale_fact"}],
            "info_scout": {"evidence_count": 99},
            "scheduler": {"schedule_applied": True},
            "decision_log": [{"kind": "stale"}],
        }

        context = build_working_context(state)

        self.assertFalse(context["collection_status"]["ready_for_planning"])
        self.assertEqual(context["evidence_facts"], [])
        self.assertEqual(context["info_scout"]["evidence_count"], 0)
        self.assertFalse(context["scheduler"]["schedule_applied"])
        self.assertEqual(context["decision_log"], [])

    def test_route_strategist_skeleton_adapter_has_no_timeline_until_scheduler(self):
        state = self.base_state()
        state["evidence_facts"] = [
            {
                "fact_id": "fact_attraction_1",
                "fact_type": "attraction_candidate",
                "subject": "Shanghai Museum",
                "claim": "Museum evidence.",
                "data": {
                    "name": "Shanghai Museum",
                    "address": "People Square",
                    "location": {"longitude": 121.48, "latitude": 31.23},
                },
            }
        ]

        skeleton = _fallback_itinerary_skeleton(state)
        skeleton_payload = skeleton.model_dump(mode="json")
        self.assertNotIn("timeline", skeleton_payload["days"][0])
        self.assertEqual(skeleton_payload["days"][0]["ordered_items"][0]["decision"], "keep")
        self.assertTrue(skeleton_payload["days"][0]["ordered_items"][0]["reason"])

        draft = _skeleton_to_trip_plan_draft(skeleton, state)
        self.assertIn("attractions", draft["days"][0])
        self.assertNotIn("timeline", draft["days"][0])

    def test_quality_critic_repair_only_patches_failed_day_and_requests_reschedule(self):
        request = self.build_request()
        plan = {
            "city": request.city,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "days": [
                {
                    "date": request.start_date,
                    "day_index": 0,
                    "description": "Already good.",
                    "transportation": request.transportation,
                    "accommodation": request.accommodation,
                    "attractions": [{"name": "Kept attraction", "address": "A", "location": {"longitude": 0, "latitude": 0}, "visit_duration": 90, "description": "ok"}],
                    "meals": [{"type": "lunch", "name": "Lunch"}],
                    "timeline": [{"activity_name": "Do not edit timeline"}],
                },
                {
                    "date": request.end_date,
                    "day_index": 1,
                    "description": "",
                    "transportation": request.transportation,
                    "accommodation": request.accommodation,
                    "attractions": [],
                    "meals": [],
                    "timeline": [{"activity_name": "Old invalid timeline"}],
                },
            ],
        }
        issues = [
            QualityIssue(
                issue_id="missing_day_1_content",
                severity="critical",
                dimension="structure",
                message="Day 1 is missing attractions and meals.",
                day_index=1,
                fixable=True,
            )
        ]

        state = {
            "request": request,
            "final_plan": plan,
            "evidence_facts": [
                {
                    "fact_id": "real_attraction_1",
                    "fact_type": "attraction_candidate",
                    "subject": "Shanghai Museum",
                    "claim": "Real attraction evidence.",
                    "data": {
                        "name": "Shanghai Museum",
                        "address": "People Square",
                        "location": {"longitude": 121.48, "latitude": 31.23},
                        "visit_duration": 90,
                    },
                }
            ],
            "gathered_context": {"attractions": [], "hotels": []},
        }
        repaired, actions, needs_reschedule = _repair_plan_within_quality_boundary(state, issues)

        self.assertTrue(needs_reschedule)
        self.assertEqual(actions[0].action, "patch_day")
        self.assertEqual(actions[0].day_index, 1)
        self.assertEqual(repaired["days"][0]["attractions"][0]["name"], "Kept attraction")
        self.assertEqual(repaired["days"][0]["timeline"][0]["activity_name"], "Do not edit timeline")
        self.assertNotIn("timeline", repaired["days"][1])
        self.assertEqual(repaired["days"][1]["attractions"][0]["name"], "Shanghai Museum")
        self.assertTrue(repaired["days"][1]["attractions"])
        self.assertTrue(repaired["days"][1]["meals"])

    def test_quality_critic_repair_does_not_invent_attractions_without_evidence(self):
        request = self.build_request()
        plan = {
            "city": request.city,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "days": [
                {
                    "date": request.start_date,
                    "day_index": 0,
                    "description": "",
                    "transportation": request.transportation,
                    "accommodation": request.accommodation,
                    "attractions": [],
                    "meals": [],
                }
            ],
        }
        issues = [
            QualityIssue(
                issue_id="missing_content",
                severity="critical",
                dimension="structure",
                message="Missing attractions.",
                day_index=0,
                fixable=True,
            )
        ]

        repaired, actions, needs_reschedule = _repair_plan_within_quality_boundary(
            {"request": request, "final_plan": plan, "evidence_facts": [], "gathered_context": {}},
            issues,
        )

        self.assertIsNone(repaired)
        self.assertFalse(needs_reschedule)
        self.assertEqual(actions[0].action, "no_action")
        self.assertIn("No real attraction evidence", actions[0].reason)

    def test_quality_repair_diff_guard_forces_reschedule_on_attraction_order_change(self):
        original = {
            "days": [
                {
                    "day_index": 0,
                    "attractions": [{"name": "A"}, {"name": "B"}],
                    "meals": [{"name": "Lunch"}],
                    "timeline": [{"activity_name": "A"}, {"activity_name": "B"}],
                }
            ]
        }
        repaired = {
            "days": [
                {
                    "day_index": 0,
                    "attractions": [{"name": "B"}, {"name": "A"}],
                    "meals": [{"name": "Lunch"}],
                    "timeline": [{"activity_name": "A"}, {"activity_name": "B"}],
                }
            ]
        }
        guarded, actions, needs_reschedule = _guard_quality_repair_diff(
            original,
            repaired,
            [RepairAction(action="patch_day", day_index=0, reason="test", changed_fields=[])],
            False,
        )

        self.assertIsNotNone(guarded)
        self.assertTrue(needs_reschedule)
        self.assertEqual(actions[0].action, "patch_day")

    def test_quality_repair_diff_guard_rejects_changes_to_unfailed_day(self):
        original = {
            "days": [
                {"day_index": 0, "description": "keep me", "attractions": [{"name": "A"}]},
                {"day_index": 1, "description": "failed", "attractions": []},
            ]
        }
        repaired = {
            "days": [
                {"day_index": 0, "description": "changed unexpectedly", "attractions": [{"name": "A"}]},
                {"day_index": 1, "description": "failed", "attractions": [{"name": "B"}]},
            ]
        }
        guarded, actions, needs_reschedule = _guard_quality_repair_diff(
            original,
            repaired,
            [RepairAction(action="patch_day", day_index=1, reason="test", changed_fields=[])],
            False,
        )

        self.assertIsNone(guarded)
        self.assertFalse(needs_reschedule)
        self.assertEqual(actions[-1].action, "no_action")
        self.assertIn("outside the failed day", actions[-1].reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
