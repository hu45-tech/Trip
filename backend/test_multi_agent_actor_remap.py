from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.info_scout import (  # noqa: E402
    InfoScoutPlan,
    InfoScoutStage,
    InfoScoutToolCall,
    _sanitize_info_scout_plan,
    info_scout_collect_node,
    info_scout_tool_worker_node,
)
from app.agents.hybrid_scheduler.rhythm import apply_rhythm_aware_schedule  # noqa: E402
from app.agents.tools.hotels_tool import _build_hotel_search_keywords, _normalize_hotel_item  # noqa: E402
from app.agents.tools.restaurants_tool import _normalize_restaurant  # noqa: E402
from app.agents.quality_critic.actor import (  # noqa: E402
    QualityIssue,
    _guard_quality_repair_diff,
    _repair_plan_within_quality_boundary,
)
from app.agents.route_strategist.actor import (  # noqa: E402
    _fallback_itinerary_skeleton,
    _skeleton_to_trip_plan_draft,
    _unwrap_itinerary_skeleton_payload,
)
from app.graph.contracts import ItinerarySkeleton, SkeletonCandidate, SkeletonDay  # noqa: E402
from app.graph.nodes import (  # noqa: E402
    RepairAction,
    _attach_actor_run,
    _new_actor_run,
    _rebuild_budget,
    build_agent_diagnostics,
    build_working_context,
    _tool_input_for_step,
)
from app.graph.travel_intent import build_travel_intent_profile  # noqa: E402
from app.models.schemas import TripRequest  # noqa: E402


class MultiAgentActorRemapTests(unittest.TestCase):
    def test_family_hotel_guard_rejects_hostel_and_estimates_party_room(self):
        profile = {
            "party_type": "family",
            "party_size": 3,
            "hotel_quality_floor": "family_friendly_comfort",
        }

        rejected = _normalize_hotel_item(
            {"name": "Shanghai Youth Hostel", "type": "hostel"},
            "luxury hotel",
            profile,
        )
        accepted = _normalize_hotel_item(
            {"name": "Family Garden Hotel", "type": "hotel", "address": "Downtown"},
            "luxury hotel",
            profile,
        )

        self.assertIsNone(rejected)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted["room_count"], 1)
        self.assertEqual(accepted["estimated_cost"], 620)
        self.assertEqual(accepted["type"], "hotel")

    def test_restaurant_candidate_has_verified_poi_and_party_total_estimate(self):
        restaurant = _normalize_restaurant(
            {
                "id": "poi-r1",
                "name": "Family Kitchen",
                "type": "restaurant",
                "address": "People Road",
                "location": {"longitude": 121.4, "latitude": 31.2},
            },
            party_size=3,
            intent_profile={"dining_preference": "family_friendly"},
        )

        self.assertIsNotNone(restaurant)
        self.assertEqual(restaurant["poi_id"], "poi-r1")
        self.assertEqual(restaurant["per_person_estimate"], 80)
        self.assertEqual(restaurant["estimated_cost"], 240)

    def test_budget_rebuild_uses_party_size_nights_and_transport_estimate(self):
        request = self.build_request().model_copy(update={"party_size": 3, "max_budget": 5000})
        meal = {
            "name": "Family Kitchen",
            "estimated_cost": 240,
            "per_person_cost": 80,
            "party_size": 3,
            "evidence_status": "verified",
        }
        hotel = {"name": "Family Hotel", "estimated_cost": 620, "room_count": 1}
        plan = {
            "days": [
                {"attractions": [{"ticket_price": 10}], "meals": [dict(meal)], "hotel": dict(hotel), "timeline": []},
                {"attractions": [{"ticket_price": 10}], "meals": [dict(meal)], "hotel": dict(hotel), "timeline": []},
            ]
        }

        _rebuild_budget(plan, request)

        self.assertEqual(plan["party_size"], 3)
        self.assertEqual(plan["budget"]["total_attractions"], 60)
        self.assertEqual(plan["budget"]["total_hotels"], 620)
        self.assertEqual(plan["budget"]["total_meals"], 480)
        self.assertEqual(plan["budget"]["total_transportation"], 180)
        self.assertEqual(plan["budget_usage"]["remaining_budget"], 3660)

    def test_route_strategist_grounds_meals_in_restaurant_evidence(self):
        request = self.build_request().model_copy(update={"party_size": 3})
        state = self.base_state()
        state["request"] = request
        state["evidence_facts"] = [
            {
                "fact_id": f"restaurant:{index}",
                "fact_type": "restaurant_candidate",
                "subject": name,
                "data": {
                    "name": name,
                    "address": f"Address {index}",
                    "per_person_estimate": 80,
                    "location": {"longitude": 121.4 + index * 0.01, "latitude": 31.2},
                },
            }
            for index, name in enumerate(("Breakfast House", "Family Kitchen", "Dinner Garden"))
        ]

        skeleton = _fallback_itinerary_skeleton(state)
        draft = _skeleton_to_trip_plan_draft(skeleton, state)

        first_day_meals = draft["days"][0]["meals"]
        self.assertEqual([meal["name"] for meal in first_day_meals], ["Breakfast House", "Family Kitchen", "Dinner Garden"])
        self.assertTrue(all(meal["evidence_status"] == "verified" for meal in first_day_meals))
        self.assertTrue(all(meal["source_fact_ids"] for meal in first_day_meals))
        self.assertGreater(draft["budget"]["total_meals"], 340)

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
                "restaurants_required": True,
                "transit_required": True,
                "local_events_optional": False,
            },
            "sop_completed": {
                "weather_done": False,
                "attractions_done": False,
                "hotels_done": False,
                "restaurants_done": False,
                "transit_done": False,
            },
            "gathered_context": {
                "attractions": [],
                "weather": None,
                "hotels": [],
                "restaurants": [],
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
        self.assertIn("search_restaurants_tool", flattened)
        transit_stage_index = next(
            idx for idx, stage_tools in enumerate(tools_by_stage) if "estimate_transit_time_tool" in stage_tools
        )
        self.assertGreater(transit_stage_index, 0)

    def test_travel_intent_profile_prioritizes_current_family_comfort_request(self):
        request = TripRequest(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-20",
            travel_days=1,
            transportation="public transit",
            accommodation="\u8212\u9002\u578b\u9152\u5e97",
            preferences=["\u4eb2\u5b50\u6e38"],
            free_text_input="\u9884\u7b97\u5145\u8db3\uff0c\u5e26\u5b69\u5b50\uff0c\u4e0d\u8981\u592a\u8d76",
            budget_per_day=1000,
        )
        profile = build_travel_intent_profile(
            request,
            {
                "prompt_summary": "Historical weak memory: user once accepted a hostel.",
                "selected_memories": [{"content": "hostel"}],
            },
        )

        self.assertEqual(profile["party_type"], "family")
        self.assertEqual(profile["budget_posture"], "comfortable")
        self.assertEqual(profile["hotel_quality_floor"], "family_friendly_comfort")
        self.assertNotEqual(profile["hotel_quality_floor"], "hostel_ok")

    def test_working_context_and_hotel_tool_input_include_travel_intent(self):
        state = self.base_state()
        state["request"] = TripRequest(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-20",
            travel_days=1,
            transportation="public transit",
            accommodation="\u8212\u9002\u578b\u9152\u5e97",
            preferences=["family"],
            free_text_input="Family trip with enough budget.",
            budget_per_day=1000,
        )

        working_context = build_working_context(state)
        hotel_input = _tool_input_for_step("search_hotels_tool", state)

        self.assertEqual(working_context["travel_intent"]["party_type"], "family")
        self.assertEqual(hotel_input["intent_profile"]["hotel_quality_floor"], "family_friendly_comfort")

    def test_hotel_keywords_use_family_intent_without_defaulting_to_hostel(self):
        keywords = _build_hotel_search_keywords(
            "Shanghai",
            "\u7ecf\u6d4e\u578b\u9152\u5e97",
            {
                "party_type": "family",
                "budget_posture": "comfortable",
                "hotel_quality_floor": "family_friendly_comfort",
            },
        )

        self.assertTrue(any("\u4eb2\u5b50" in keyword or "\u5bb6\u5ead\u623f" in keyword for keyword in keywords))
        self.assertFalse(any("\u9752\u65c5" in keyword or "hostel" in keyword.lower() for keyword in keywords))

    @patch("app.agents.info_scout.actor._execute_capability_tool_with_input")
    def test_info_scout_worker_does_not_write_current_step_in_parallel(self, tool_mock):
        tool_mock.return_value = {
            "tool_name": "query_weather_tool",
            "tool_input": {"city": "Shanghai"},
            "success": True,
            "text": "weather ok",
            "items": [],
            "warning": None,
            "meta": {},
        }
        state = self.base_state()
        state["info_scout_worker_call"] = {
            "plan_id": 3,
            "call_id": "weather-call",
            "stage_index": 0,
            "tool_name": "query_weather_tool",
            "tool_input": {"city": "Shanghai"},
            "purpose": "Collect weather evidence.",
        }

        result = info_scout_tool_worker_node(state)

        self.assertNotIn("current_step", result)
        self.assertEqual(result["info_scout_worker_results"][0]["call_id"], "weather-call")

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

    def test_route_strategist_adapter_reserves_attractions_above_daily_limit(self):
        state = self.base_state()
        state["request"] = state["request"].model_copy(update={"travel_days": 1, "max_attractions_per_day": 4})
        candidates = [
            SkeletonCandidate(
                candidate_id=f"attraction-{index}",
                name=f"Attraction {index}",
                item_type="attraction",
                decision="keep",
                priority=100 - index,
                location={"longitude": 121.4 + index / 100, "latitude": 31.2},
            )
            for index in range(5)
        ]
        skeleton = ItinerarySkeleton(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-20",
            travel_days=1,
            days=[
                SkeletonDay(
                    date="2026-04-20",
                    day_index=0,
                    theme="Dense day",
                    transportation="public transit",
                    accommodation="hotel",
                    ordered_items=candidates,
                )
            ],
        )

        draft = _skeleton_to_trip_plan_draft(skeleton, state)

        self.assertEqual(len(draft["days"][0]["attractions"]), 4)
        backups = draft["days"][0]["scheduler_hints"]["backup_items"]
        self.assertEqual([item["name"] for item in backups], ["Attraction 4"])

    def test_route_strategist_adapter_backfills_hotel_and_meals_when_llm_omits_them(self):
        state = self.base_state()
        state["gathered_context"]["hotels"] = [
            {
                "name": "Bund Riverside Hotel",
                "address": "The Bund",
                "location": {"longitude": 121.49, "latitude": 31.24},
                "price_range": "500-800",
                "rating": "4.6",
                "distance": "Near metro",
                "type": "comfort hotel",
                "estimated_cost": 600,
            }
        ]
        attraction = SkeletonCandidate(
            candidate_id="fact_attraction_1",
            source_fact_ids=["fact_attraction_1"],
            name="Shanghai Museum",
            item_type="attraction",
            decision="keep",
            priority=90,
            reason="Strong match.",
            estimated_duration_minutes=90,
            location={"longitude": 121.48, "latitude": 31.23},
            raw_data={"address": "People Square"},
        )
        skeleton = ItinerarySkeleton(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-21",
            travel_days=2,
            days=[
                SkeletonDay(
                    date="2026-04-20",
                    day_index=0,
                    theme="Museum day",
                    transportation="public transit",
                    accommodation="hotel",
                    hotel_candidate=None,
                    ordered_items=[attraction],
                    meals=[],
                    day_decisions=[],
                )
            ],
            global_decisions=[],
            overall_strategy="Keep route compact.",
        )

        draft = _skeleton_to_trip_plan_draft(skeleton, state)

        self.assertEqual(draft["days"][0]["hotel"]["name"], "Bund Riverside Hotel")
        self.assertEqual(draft["days"][0]["hotel"]["estimated_cost"], 600)
        self.assertEqual([meal["type"] for meal in draft["days"][0]["meals"]], ["breakfast", "lunch", "dinner"])

    def test_route_strategist_accepts_wrapped_itinerary_skeleton_payload(self):
        payload = _unwrap_itinerary_skeleton_payload(
            {
                "itinerary_skeleton": {
                    "city": "Shanghai",
                    "start_date": "2026-04-20",
                    "end_date": "2026-04-21",
                    "travel_days": 2,
                    "days": [],
                    "global_decisions": [],
                    "overall_strategy": "Keep route compact.",
                    "warnings": [],
                }
            }
        )

        self.assertEqual("Shanghai", payload["city"])
        self.assertEqual("Keep route compact.", payload["overall_strategy"])

    def test_hybrid_scheduler_extends_family_day_with_rhythm_assessment(self):
        state = self.base_state()
        state["request"] = TripRequest(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-20",
            travel_days=1,
            transportation="public transit",
            accommodation="comfort hotel",
            preferences=["family"],
            free_text_input="Family trip with kids; keep the evening light.",
            daily_start_time="09:00",
            daily_end_time="21:00",
        )
        plan = {
            "days": [
                {
                    "day_index": 0,
                    "hotel": {"name": "Family Hotel", "address": "Downtown"},
                    "attractions": [{"name": "Museum"}],
                    "scheduler_hints": {
                        "rhythm_intent": {
                            "day_index": 0,
                            "desired_intensity": "balanced",
                            "evening_preference": "light_activity",
                            "reason": "Family day should close gently.",
                        }
                    },
                    "timeline": [
                        {"start_time": "09:00", "end_time": "10:30", "activity_type": "attraction", "activity_name": "Museum", "duration": 90, "cost": 0},
                        {"start_time": "12:00", "end_time": "13:00", "activity_type": "meal", "activity_name": "Lunch", "duration": 60, "cost": 0},
                        {"start_time": "18:00", "end_time": "19:00", "activity_type": "meal", "activity_name": "Dinner", "duration": 60, "cost": 0},
                    ],
                }
            ]
        }

        updated, assessments, notes = apply_rhythm_aware_schedule(plan, state)

        self.assertTrue(assessments[0]["should_extend"])
        self.assertTrue(assessments[0]["extended"])
        self.assertEqual(assessments[0]["extension_style"], "family_activity")
        self.assertTrue(notes)
        last_item = updated["days"][0]["timeline"][-1]
        self.assertEqual(last_item["activity_type"], "flexible")
        self.assertGreater(last_item["end_time"], "19:00")
        self.assertLessEqual(last_item["end_time"], "21:00")

    def test_hybrid_scheduler_rhythm_threshold_tracks_late_daily_end_time(self):
        state = self.base_state()
        state["request"] = TripRequest(
            city="Shanghai",
            start_date="2026-04-20",
            end_date="2026-04-20",
            travel_days=1,
            transportation="public transit",
            accommodation="comfort hotel",
            preferences=["night view"],
            free_text_input="Prefer an active evening but finish before the selected latest end time.",
            daily_start_time="09:00",
            daily_end_time="23:00",
        )
        plan = {
            "days": [
                {
                    "day_index": 0,
                    "hotel": {"name": "Central Hotel", "address": "Downtown"},
                    "attractions": [{"name": "Museum"}, {"name": "Gallery"}],
                    "scheduler_hints": {
                        "rhythm_intent": {
                            "day_index": 0,
                            "desired_intensity": "balanced",
                            "evening_preference": "active_evening",
                            "reason": "User selected a later end time and night-view preference.",
                        }
                    },
                    "timeline": [
                        {"start_time": "09:00", "end_time": "10:30", "activity_type": "attraction", "activity_name": "Museum", "duration": 90, "cost": 0},
                        {"start_time": "14:00", "end_time": "15:30", "activity_type": "attraction", "activity_name": "Gallery", "duration": 90, "cost": 0},
                        {"start_time": "19:00", "end_time": "20:00", "activity_type": "meal", "activity_name": "Dinner", "duration": 60, "cost": 0},
                    ],
                }
            ]
        }

        updated, assessments, _notes = apply_rhythm_aware_schedule(plan, state)

        self.assertTrue(assessments[0]["should_extend"])
        self.assertTrue(assessments[0]["extended"])
        self.assertEqual(assessments[0]["latest_end_time"], "23:00")
        last_item = updated["days"][0]["timeline"][-1]
        self.assertGreater(last_item["start_time"], "20:00")
        self.assertLessEqual(last_item["end_time"], "23:00")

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
