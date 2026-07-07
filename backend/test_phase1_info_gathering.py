"""Minimal phase-1 verification for the info-gathering subgraph."""

from __future__ import annotations

import bz2
import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.graph.nodes import (  # noqa: E402
    _build_info_gathering_decision_prompt,
    build_agent_diagnostics,
    forced_exit_with_best_effort_node,
    info_gathering_agent_node,
    info_gathering_router,
    init_info_gathering_node,
    memory_curator_node,
    merge_tool_result_node,
    normalize_trip_plan_payload,
    plan_trip_node,
    query_weather_node,
    route_experience_postschedule_node,
    route_experience_preplan_node,
    router_warning_node,
    schedule_plan_node,
    search_attractions_node,
    search_hotels_node,
    sop_bootstrap_node,
    travel_orchestrator_node,
    travel_orchestrator_router,
    verify_plan_node,
)
from app.agents.tools import get_capability_tool  # noqa: E402
from app.services.amap_service import _extract_poi_list  # noqa: E402
from app.models.schemas import PlanDraft, TripPlan, TripRequest  # noqa: E402
from app.services.route_experience_service import (  # noqa: E402
    MAX_GENERATED_ROUTE_CONFIDENCE,
    MAX_NEGATIVE_ROUTE_CONFIDENCE,
    MAX_REPAIRED_ROUTE_CONFIDENCE,
    extract_route_experience_memories,
    retrieve_external_route_experience_cards,
    route_cards_to_evidence_facts,
    summarize_route_experience_cards,
)
from app.services.route_experience_sources import (  # noqa: E402
    BlogGuideRouteExperienceProvider,
    WikivoyageSeedRouteExperienceProvider,
)
from app.services.wikivoyage_dump_index_service import (  # noqa: E402
    build_wikivoyage_route_index_cards,
    load_wikivoyage_route_index_cards,
    read_wikivoyage_articles_dump_titles,
    write_wikivoyage_route_index_cards,
)


class FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    def __init__(self, content: str) -> None:
        self._content = content

    def invoke(self, _messages):
        return FakeLLMResponse(self._content)


class CapturingLLM(FakeLLM):
    def __init__(self, content: str) -> None:
        super().__init__(content)
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return FakeLLMResponse(self._content)


class FakeAmapService:
    def get_weather(self, _city: str):
        return [
            {
                "date": "2026-04-20",
                "day_weather": "sunny",
                "night_weather": "cloudy",
                "day_temp": 25,
                "night_temp": 18,
                "wind_direction": "east",
                "wind_power": "3",
            }
        ]

    def geocode(self, _address: str, city: str | None = None):
        return {
            "longitude": 121.47,
            "latitude": 31.23,
            "city": city,
        }

    def search_poi(self, keyword: str, _city: str, citylimit: bool = True):
        if "閰掑簵" not in keyword and "hotel" not in keyword.lower():
            return [
                {
                    "id": "spot-1",
                    "name": "澶栨哗",
                    "address": "Shanghai Huangpu Road 1",
                    "location": {"longitude": 121.49, "latitude": 31.24},
                    "type": "鏅偣",
                }
            ]
        return [
            {
                "id": "hotel-1",
                "name": "闈欏畨閰掑簵",
                "address": "Shanghai Test Road 1",
                "location": {"longitude": 121.47, "latitude": 31.23},
                "type": "budget hotel",
                "rating": "4.5",
            }
        ]


class EmptyAmapService(FakeAmapService):
    def get_weather(self, _city: str):
        return []

    def search_poi(self, _keyword: str, _city: str, citylimit: bool = True):
        return []


class MultiKeywordAmapService(FakeAmapService):
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search_poi_with_raw(self, keyword: str, _city: str, citylimit: bool = True):
        self.queries.append(keyword)
        if "museum" not in keyword:
            return [], f"raw empty for {keyword}"
        return [
            {
                "id": "museum-1",
                "name": "City Museum",
                "address": "Test Road 1",
                "location": {"longitude": 121.49, "latitude": 31.24},
                "type": "museum",
            }
        ], None


class RawFailureAmapService(FakeAmapService):
    def search_poi_with_raw(self, keyword: str, _city: str, citylimit: bool = True):
        return [], f"raw failure for {keyword}: MCP disconnected"


class HotelKeywordAmapService(FakeAmapService):
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search_poi_with_raw(self, keyword: str, _city: str, citylimit: bool = True):
        self.queries.append(keyword)
        if keyword != "鍟嗗姟閰掑簵":
            return [], f"raw empty for {keyword}"
        return [
            {
                "id": "hotel-business-1",
                "name": "鍟嗗姟閰掑簵",
                "address": "Test Road 2",
                "location": {"longitude": 121.47, "latitude": 31.23},
                "type": "閰掑簵",
                "rating": "4.6",
            }
        ], None


class InfoGatheringPhase1Tests(unittest.TestCase):
    def build_request(self, *, accommodation: str = "budget hotel", free_text: str = "", **overrides) -> TripRequest:
        payload = {
            "city": "涓婃捣",
            "start_date": "2026-04-20",
            "end_date": "2026-04-20",
            "travel_days": 1,
            "transportation": "public transit",
            "accommodation": accommodation,
            "preferences": ["缇庨", "鍩庡競婕"],
            "free_text_input": free_text,
        }
        payload.update(overrides)
        return TripRequest(**payload)

    def base_state(self, *, accommodation: str = "budget hotel", free_text: str = "") -> dict:
        request = self.build_request(accommodation=accommodation, free_text=free_text)
        state = {
            "request": request,
            "memory_summary": "",
            "base_constraints": {},
            "attractions_data": None,
            "weather_data": None,
            "hotel_data": None,
            "inferred_preferences": None,
            "memory_candidates": [],
            "memory_context": {},
            "travel_orchestration": {},
            "info_scout_plan": {},
            "info_scout_plan_id": 0,
            "info_scout_stage_index": 0,
            "info_scout_worker_call": None,
            "info_scout_worker_results": [],
            "info_scout_processed_call_ids": [],
            "route_strategy": {},
            "scheduled_plan": None,
            "quality_report": {},
            "quality_attempts": 0,
            "sop_required": {
                "weather_required": True,
                "attractions_required": True,
                "hotels_required": accommodation not in {"\u65e0\u9700\u4f4f\u5bbf", "\u65e0\u987b\u4f4f\u5bbf", "\u4e0d\u4f4f\u5bbf"},
                "transit_required": False,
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
            "route_decision_points": [],
            "route_experience_cards": [],
            "decision_ledger": [],
            "working_context": {},
            "context_summary": "",
            "last_tool_result": None,
            "tool_call_history": [],
            "candidate_filter_notes": [],
            "agent_output": None,
            "ready_for_planning": False,
            "loop_count": 0,
            "max_loops": 5,
            "router_warning": None,
            "forced_exit": False,
            "force_exit_reason": None,
            "final_plan_raw": None,
            "final_plan": None,
            "violations": None,
            "verify_count": 0,
            "parse_retry_count": 0,
            "schedule_applied": False,
            "schedule_retry_count": 0,
            "schedule_notes": [],
            "days_to_reschedule": None,
            "current_step": "initialized",
            "error": None,
        }
        return state

    def test_memory_curator_node_writes_working_context_before_sop(self):
        state = self.base_state(free_text="relaxed pace, less walking")
        state.update(init_info_gathering_node(state))
        state["memory_candidates"] = [
            {
                "memory_id": "relaxed",
                "memory_type": "habit",
                "content": "User prefers relaxed pacing and less walking.",
                "source": "edit",
                "signal": "pace_relaxed",
                "weight": 0.9,
            }
        ]

        with patch("app.services.memory_curator_agent.get_settings", return_value=SimpleNamespace(memory_curator_use_llm=False, llm_api_key="", memory_curator_min_weight=0.15)):
            result = memory_curator_node(state)

        self.assertEqual(result["current_step"], "memory_curated")
        self.assertIn("User prefers relaxed pacing", result["memory_context"]["prompt_summary"])
        self.assertEqual(result["working_context"]["memory_context"], result["memory_context"])
        self.assertEqual(result["working_context"]["decision_log"][-1]["kind"], "memory_curated")

    def test_travel_orchestrator_routes_initial_context_to_info_scout(self):
        state = self.base_state()
        state.update(init_info_gathering_node(state))
        state["memory_context"] = {"prompt_summary": "User prefers relaxed pacing."}
        state["working_context"] = {**state["working_context"], "memory_context": state["memory_context"]}

        with patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=False, llm_api_key="")):
            result = travel_orchestrator_node(state)

        self.assertEqual(result["current_step"], "travel_orchestrated")
        self.assertEqual(result["travel_orchestration"]["decision"]["next_agent"], "info_scout")
        self.assertEqual(result["working_context"]["travel_orchestration"], result["travel_orchestration"])
        self.assertEqual(result["working_context"]["decision_log"][-1]["kind"], "travel_orchestrated")
        self.assertEqual(travel_orchestrator_router({**state, **result}), "info_scout_agent")

    def test_travel_orchestrator_routes_ready_context_to_route_strategist(self):
        state = self.base_state()
        state.update(init_info_gathering_node(state))
        state["sop_completed"] = {
            "weather_done": True,
            "attractions_done": True,
            "hotels_done": True,
            "restaurants_done": True,
            "transit_done": True,
        }
        state["ready_for_planning"] = True
        state["evidence_facts"] = [
            {"fact_id": "weather:1", "fact_type": "weather_forecast", "subject": "weather"},
            {"fact_id": "attraction:1", "fact_type": "attraction_candidate", "subject": "museum"},
        ]
        state["current_step"] = "info_gathering_decided"
        state["working_context"] = {
            **state["working_context"],
            "collection_status": {"ready_for_planning": True, "missing_steps": []},
            "info_scout": {"evidence_count": 2},
        }

        with patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=False, llm_api_key="")):
            result = travel_orchestrator_node(state)

        self.assertEqual(result["travel_orchestration"]["decision"]["next_agent"], "route_strategist")
        self.assertEqual(travel_orchestrator_router({**state, **result}), "route_strategist_agent")

    def test_travel_orchestrator_routes_after_route_strategy_to_hybrid_scheduler(self):
        state = self.base_state()
        state.update(init_info_gathering_node(state))
        state["sop_completed"] = {
            "weather_done": True,
            "attractions_done": True,
            "hotels_done": True,
            "transit_done": True,
        }
        state["ready_for_planning"] = True
        state["current_step"] = "route_strategy_ready"
        state["route_strategy"] = {
            "itinerary_skeleton": {"days": [{"day_index": 0}], "global_decisions": []},
            "evaluation_mode": "fallback",
        }
        state["working_context"] = {
            **state["working_context"],
            "collection_status": {"ready_for_planning": True, "missing_steps": []},
            "info_scout": {"evidence_count": 2},
            "route_strategy": {"has_skeleton": True, "day_count": 1, "decision_count": 0},
        }

        with patch("app.services.travel_orchestrator_agent.get_settings", return_value=SimpleNamespace(travel_orchestrator_use_llm=False, llm_api_key="")):
            result = travel_orchestrator_node(state)

        self.assertEqual(result["travel_orchestration"]["decision"]["next_agent"], "hybrid_scheduler")
        self.assertEqual(travel_orchestrator_router({**state, **result}), "hybrid_scheduler_agent")

    def test_init_info_gathering_sets_structured_defaults(self):
        state = self.base_state(accommodation="\u65e0\u9700\u4f4f\u5bbf", free_text="relaxed pace, less transfer")
        result = init_info_gathering_node(state)
        self.assertIn("sop_required", result)
        self.assertFalse(result["sop_required"]["hotels_required"])
        self.assertTrue(result["sop_required"]["transit_required"])
        self.assertEqual(result["loop_count"], 0)
        self.assertEqual(result["max_loops"], 5)
        working_context = result["working_context"]
        self.assertEqual(working_context["trip"]["city"], state["request"].city)
        self.assertTrue(working_context["collection_status"]["required"]["weather_required"])
        self.assertEqual(working_context["decision_log"][-1]["kind"], "context_initialized")

    def test_plan_preview_optional_transit_filter_marks_transit_required(self):
        request = self.build_request(
            transportation="姝ヨ",
            free_text="",
            approved_plan_draft=PlanDraft(
                request_summary="Shanghai 1 day",
                assumptions=[],
                required_sop=["鏌ヨ澶╂皵", "鎼滅储鏅偣"],
                optional_tools=["\u4ea4\u901a\u65f6\u95f4\u8fc7\u6ee4"],
                day_outline=["Day 1: city experience"],
                risk_notes=[],
            ),
        )
        result = init_info_gathering_node({**self.base_state(), "request": request})
        self.assertTrue(result["sop_required"]["transit_required"])

    def test_confirmed_preview_feedback_marks_transit_required(self):
        request = self.build_request(
            transportation="姝ヨ",
            free_text="",
            accepted_plan_feedbacks=["\u5e0c\u671b\u5c11\u8d70\u8def\uff0c\u9700\u8981\u4ea4\u901a\u65f6\u95f4\u8fc7\u6ee4"],
        )
        result = init_info_gathering_node({**self.base_state(), "request": request})
        self.assertTrue(result["sop_required"]["transit_required"])

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=False))
    def test_no_stay_accommodation_skips_hotel_sop(self, _settings):
        state = self.base_state(accommodation="\u4e0d\u4f4f\u5bbf")
        result = init_info_gathering_node(state)
        self.assertFalse(result["sop_required"]["hotels_required"])

        state.update(result)
        state["sop_completed"].update(
            {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": False,
                "transit_done": True,
            }
        )
        state["gathered_context"]["attractions"] = [{"name": f"spot-{idx}"} for idx in range(4)]
        decision = info_gathering_agent_node(state)
        self.assertNotEqual(decision["agent_output"]["tool_name"], "search_hotels_tool")

    def test_normalize_trip_plan_payload_makes_llm_plan_schema_compatible(self):
        request = self.build_request(accommodation="\u4e0d\u4f4f\u5bbf")
        raw_plan = {
            "days": [
                {
                    "attractions": [
                        {
                            "name": "Spot",
                            "location": {"lng": "121.49", "lat": "31.24"},
                            "rating": "",
                        }
                    ],
                    "meals": [{"type": "breakfast", "name": "breakfast"}],
                    "hotel": {"name": "Model hotel"},
                }
            ],
            "warnings": "model output is incomplete",
        }
        normalized = normalize_trip_plan_payload(raw_plan, request)
        trip_plan = TripPlan(**normalized)

        self.assertEqual(trip_plan.city, request.city)
        self.assertIsNone(trip_plan.days[0].hotel)
        self.assertEqual(trip_plan.budget.total_hotels, 0)
        self.assertEqual(trip_plan.days[0].attractions[0].visit_duration, 90)
        self.assertEqual(trip_plan.days[0].attractions[0].location.longitude, 121.49)

    def test_normalize_trip_plan_payload_prefers_tool_weather(self):
        request = self.build_request()
        raw_plan = {
            "days": [],
            "weather_info": [{"date": request.start_date, "day_weather": "澶氫簯"}],
        }
        tool_weather = [
            {
                "date": request.start_date,
                "day_weather": "thunderstorm",
                "night_weather": "thunderstorm",
                "day_temp": 28,
                "night_temp": 19,
                "wind_direction": "north",
                "wind_power": "1-3",
            }
        ]
        normalized = normalize_trip_plan_payload(raw_plan, request, tool_weather)
        trip_plan = TripPlan(**normalized)
        self.assertEqual(trip_plan.weather_info[0].day_weather, "thunderstorm")
        self.assertEqual(trip_plan.weather_info[0].day_temp, 28)
        self.assertEqual(trip_plan.weather_info[0].night_temp, 19)

    def test_normalize_trip_plan_payload_backfills_attraction_location_from_tool_context(self):
        request = self.build_request()
        raw_plan = {
            "days": [
                {
                    "attractions": [
                        {
                            "name": "Shenzhen Bay Park",
                            "address": "",
                            "location": {"longitude": 0, "latitude": 0},
                        }
                    ],
                    "meals": [],
                }
            ]
        }
        source_attractions = [
            {
                "name": "Shenzhen Bay Park",
                "address": "娣卞湷甯傚崡灞卞尯婊ㄦ捣澶ч亾",
                "location": {"longitude": 113.948, "latitude": 22.528},
                "poi_id": "sz-bay-park",
            }
        ]

        normalized = normalize_trip_plan_payload(raw_plan, request, source_attractions=source_attractions)
        trip_plan = TripPlan(**normalized)

        attraction = trip_plan.days[0].attractions[0]
        self.assertEqual(attraction.location.longitude, 113.948)
        self.assertEqual(attraction.location.latitude, 22.528)
        self.assertEqual(attraction.address, "娣卞湷甯傚崡灞卞尯婊ㄦ捣澶ч亾")

    def test_normalize_trip_plan_payload_enforces_daily_attraction_limit_and_timeline(self):
        request = self.build_request(max_attractions_per_day=4)
        attractions = [
            {
                "name": f"Spot {index}",
                "location": {"longitude": 121.4 + index / 100, "latitude": 31.2},
            }
            for index in range(5)
        ]
        raw_plan = {
            "days": [
                {
                    "attractions": attractions,
                    "meals": [],
                    "timeline": [
                        {
                            "start_time": f"{9 + index:02d}:00",
                            "end_time": f"{10 + index:02d}:00",
                            "activity_type": "attraction",
                            "activity_name": attraction["name"],
                        }
                        for index, attraction in enumerate(attractions)
                    ],
                }
            ]
        }

        normalized = normalize_trip_plan_payload(raw_plan, request)

        self.assertEqual(len(normalized["days"][0]["attractions"]), 4)
        self.assertEqual(len(normalized["days"][0]["timeline"]), 4)
        self.assertNotIn("Spot 4", [item["activity_name"] for item in normalized["days"][0]["timeline"]])

    def test_verify_plan_rejects_daily_attraction_limit_violation(self):
        request = self.build_request(max_attractions_per_day=4)
        attractions = [
            {
                "name": f"Spot {index}",
                "description": "verified",
                "location": {"longitude": 121.4, "latitude": 31.2},
            }
            for index in range(5)
        ]
        state = {
            "request": request,
            "final_plan": {
                "city": request.city,
                "start_date": request.start_date,
                "end_date": request.end_date,
                "days": [
                    {
                        "date": request.start_date,
                        "day_index": 0,
                        "attractions": attractions,
                        "meals": [
                            {"type": "breakfast"},
                            {"type": "lunch"},
                            {"type": "dinner"},
                        ],
                    }
                ],
                "budget": {},
            },
        }

        result = verify_plan_node(state)

        violation = next(item for item in result["violations"] if item["type"] == "attraction_limit_exceeded")
        self.assertEqual(violation["severity"], "high")
        self.assertEqual(violation["expected"], 4)
        self.assertEqual(violation["actual"], 5)

    def test_tool_results_are_wrapped_as_evidence_facts(self):
        state = self.base_state()
        tool_results = [
            {
                "tool_name": "search_attractions_tool",
                "tool_input": {"city": "Shanghai"},
                "success": True,
                "text": "ok",
                "items": [{"name": "Museum", "address": "Road 1", "poi_id": "poi-1"}],
                "warning": None,
                "meta": {"source": "amap"},
            },
            {
                "tool_name": "query_weather_tool",
                "tool_input": {"city": "Shanghai", "date_range": ["2026-04-20", "2026-04-20"]},
                "success": True,
                "text": "ok",
                "items": [{"date": "2026-04-20", "day_weather": "sunny", "day_temp": 25}],
                "warning": None,
                "meta": {"source": "amap"},
            },
            {
                "tool_name": "search_local_events_tool",
                "tool_input": {"city": "Shanghai"},
                "success": True,
                "text": "ok",
                "items": [{"name": "Jazz Night", "date": "2026-04-20", "time_window": "19:00-21:00"}],
                "warning": None,
                "meta": {"source": "predicthq"},
            },
            {
                "tool_name": "estimate_transit_time_tool",
                "tool_input": {"city": "Shanghai", "route_type": "transit", "threshold_minutes": 60},
                "success": True,
                "text": "ok",
                "items": [
                    {
                        "origin_name": "Hotel",
                        "destination_name": "Museum",
                        "duration_minutes": 75,
                        "decision": "drop_candidate",
                        "reason": "Travel time exceeds threshold.",
                    }
                ],
                "warning": None,
                "meta": {"source": "amap"},
            },
        ]

        for tool_result in tool_results:
            state.update(merge_tool_result_node({**state, "last_tool_result": tool_result}))

        fact_types = {fact["fact_type"] for fact in state["evidence_facts"]}
        self.assertEqual(
            fact_types,
            {"attraction_candidate", "weather_forecast", "local_event_candidate", "transit_time"},
        )
        self.assertEqual(
            [fact["source_tool"] for fact in state["evidence_facts"]],
            [
                "search_attractions_tool",
                "query_weather_tool",
                "search_local_events_tool",
                "estimate_transit_time_tool",
            ],
        )
        self.assertEqual(state["working_context"]["evidence_facts"], state["evidence_facts"])
        filter_entries = [
            item for item in state["decision_ledger"]
            if item["decision_type"] == "candidate_filter_decision"
        ]
        self.assertEqual(len(filter_entries), 1)
        self.assertEqual(filter_entries[0]["subject"], "Museum")
        self.assertEqual(filter_entries[0]["action"], "drop_candidate")
        self.assertTrue(filter_entries[0]["evidence_fact_ids"])

        before_count = len(state["evidence_facts"])
        state.update(merge_tool_result_node({**state, "last_tool_result": tool_results[0]}))
        self.assertEqual(len(state["evidence_facts"]), before_count)

    def test_route_experience_card_to_evidence_fact_is_low_priority(self):
        card = {
            "card_id": "route-card-1",
            "city": "Shanghai",
            "scenario": "route_sequence_check",
            "route_pattern": "Hotel -> Museum -> Park",
            "route_type": "transit",
            "pace_tags": ["normal"],
            "weather_tags": ["rain"],
            "claim": "This sequence is feasible if the museum is visited before the park.",
            "risk_signals": [],
            "positive_signals": ["same_area"],
            "counterexample": None,
            "source_quality": "system_generated_verified",
            "support_count": 1,
            "confidence": 0.95,
        }
        decision_point = {
            "scenario": "route_sequence_check",
            "city": "Shanghai",
            "day_index": 0,
            "route_sequence": ["Hotel", "Museum", "Park"],
            "weather_tags": ["rain"],
            "pace_tags": ["normal"],
            "route_type": "transit",
            "reason": "test",
            "generated_by": "rules",
        }

        facts = route_cards_to_evidence_facts([card], decision_point)

        self.assertEqual(facts[0]["fact_type"], "route_experience")
        self.assertEqual(facts[0]["source_type"], "route_experience")
        self.assertEqual(facts[0]["source_tool"], "route_experience_retrieval")
        self.assertLess(facts[0]["confidence"], 0.92)
        self.assertEqual(facts[0]["scope"]["priority"], "below_realtime_tool_evidence")

    def test_wikivoyage_provider_reads_local_offline_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "wikivoyage_route_index.jsonl"
            write_wikivoyage_route_index_cards(
                [
                    {
                        "card_id": "wikivoyage:testopolis:compact-core",
                        "city": "Testopolis",
                        "city_aliases": ["Testopolis"],
                        "scenario": "same_area_day_check",
                        "route_pattern": "Old Town -> Riverside",
                        "route_type": "walking",
                        "pace_tags": ["low_walking"],
                        "weather_tags": ["cloudy"],
                        "claim": "Old Town and Riverside are a compact same-area pair.",
                        "risk_signals": [],
                        "positive_signals": ["same_area"],
                        "counterexample": None,
                        "source_quality": "wikivoyage_offline_light_index",
                        "source": "wikivoyage",
                        "source_url": "https://en.wikivoyage.org/wiki/Testopolis",
                        "support_count": 1,
                        "confidence": 0.74,
                    }
                ],
                index_path,
            )

            provider = WikivoyageSeedRouteExperienceProvider(index_path=index_path)
            cards = provider.retrieve(
                {
                    "city": "Testopolis",
                    "scenario": "same_area_day_check",
                    "route_type": "walking",
                    "pace_tags": ["low_walking"],
                    "weather_tags": ["cloudy"],
                    "route_sequence": ["Old Town", "Riverside"],
                },
                limit=3,
            )

        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["card_id"], "wikivoyage:testopolis:compact-core")
        self.assertEqual(cards[0]["source_access"], "offline_dump_light_index")

    def test_build_wikivoyage_route_index_from_title_dump(self):
        seed_card = {
            "card_id": "wikivoyage:test-city:classic-line",
            "city": "Test City",
            "city_aliases": ["Test City"],
            "scenario": "route_sequence_check",
            "route_pattern": "Station -> Museum -> River",
            "route_type": "transit",
            "pace_tags": ["normal"],
            "weather_tags": ["sunny"],
            "claim": "The classic line is feasible with transit buffers.",
            "risk_signals": ["transfer_buffer"],
            "positive_signals": ["classic_sequence"],
            "source": "wikivoyage",
            "source_url": "https://en.wikivoyage.org/wiki/Test_City",
            "support_count": 1,
            "confidence": 0.74,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            titles_path = tmp_path / "enwikivoyage-latest-all-titles-in-ns0"
            titles_path.write_text("Other_Page\nTest_City\n", encoding="utf-8")
            categorylinks_path = tmp_path / "enwikivoyage-latest-categorylinks.sql.gz"
            pagelinks_path = tmp_path / "enwikivoyage-latest-pagelinks.sql.gz"
            cards = build_wikivoyage_route_index_cards(
                [seed_card],
                titles_path=titles_path,
                categorylinks_path=categorylinks_path,
                pagelinks_path=pagelinks_path,
            )
            output_path = tmp_path / "wikivoyage_route_index.jsonl"
            write_wikivoyage_route_index_cards(cards, output_path)
            loaded_cards = load_wikivoyage_route_index_cards(output_path)

        self.assertEqual(len(loaded_cards), 1)
        self.assertEqual(loaded_cards[0]["schema_version"], 1)
        self.assertEqual(loaded_cards[0]["source_access"], "offline_dump_light_index")
        self.assertTrue(loaded_cards[0]["dump_signals"]["title_match"])
        self.assertIn("categorylinks", loaded_cards[0]["dump_files"])
        self.assertIn("pagelinks", loaded_cards[0]["dump_files"])

    def test_build_wikivoyage_route_index_from_zh_page_redirect_and_articles_dumps(self):
        seed_card = {
            "card_id": "wikivoyage:hong-kong:zh-core",
            "city": "棣欐腐",
            "city_aliases": ["棣欐腐"],
            "scenario": "route_sequence_check",
            "route_pattern": "Central -> Taipingshan -> Tsim Sha Tsui",
            "route_type": "transit",
            "pace_tags": ["normal"],
            "weather_tags": ["cloudy"],
            "claim": "Central, Taipingshan, and Tsim Sha Tsui can form a classic Hong Kong route.",
            "risk_signals": ["peak_queue"],
            "positive_signals": ["classic_sequence"],
            "source": "wikivoyage",
            "source_url": "https://zh.wikivoyage.org/wiki/棣欐腐",
            "support_count": 1,
            "confidence": 0.74,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            articles_path = tmp_path / "zhwikivoyage-latest-pages-articles.xml.bz2"
            articles_xml = """<mediawiki>
  <page><title>棣欐腐</title><ns>0</ns><revision><text>棣欐腐 travel page</text></revision></page>
  <page><title>Template:璺宠繃</title><ns>10</ns><revision><text>skip</text></revision></page>
</mediawiki>"""
            articles_path.write_bytes(bz2.compress(articles_xml.encode("utf-8")))
            page_sql_path = tmp_path / "zhwikivoyage-latest-page.sql.gz"
            with gzip.open(page_sql_path, "wt", encoding="utf-8") as handle:
                handle.write(
                    "INSERT INTO `page` VALUES (1,0,'棣欐腐',0,0,0,0,0,0,0,0,0),(2,0,'棣欐腐鏃呰',0,0,0,0,0,0,0,0,0);\n"
                )
            redirect_sql_path = tmp_path / "zhwikivoyage-latest-redirect.sql.gz"
            with gzip.open(redirect_sql_path, "wt", encoding="utf-8") as handle:
                handle.write("INSERT INTO `redirect` VALUES (2,0,'棣欐腐','','');\n")

            article_titles = read_wikivoyage_articles_dump_titles(articles_path)
            cards = build_wikivoyage_route_index_cards(
                [seed_card],
                articles_path=articles_path,
                page_sql_path=page_sql_path,
                redirect_sql_path=redirect_sql_path,
            )

        self.assertIn("棣欐腐".lower(), article_titles)
        self.assertEqual(len(cards), 1)
        self.assertTrue(cards[0]["dump_signals"]["articles_manifested"])
        self.assertTrue(cards[0]["dump_signals"]["page_sql_manifested"])
        self.assertTrue(cards[0]["dump_signals"]["redirect_sql_manifested"])
        self.assertIn("棣欐腐鏃呰", cards[0]["city_aliases"])

    def test_wikivoyage_external_route_experience_retrieval_hits_popular_city(self):
        decision_point = {
            "scenario": "route_sequence_check",
            "city": "Hong Kong",
            "day_index": 0,
            "route_sequence": ["Central", "Victoria Peak", "Tsim Sha Tsui"],
            "weather_tags": ["cloudy"],
            "pace_tags": ["normal"],
            "route_type": "transit",
            "reason": "Need route sequence experience.",
            "generated_by": "rules",
        }

        cards = retrieve_external_route_experience_cards(decision_point, limit=3)

        self.assertTrue(cards)
        self.assertTrue(any(card.get("source") == "wikivoyage" for card in cards))
        self.assertTrue(any("wikivoyage.org" in str(card.get("source_url")) for card in cards))
        self.assertTrue(any("Peak" in card["route_pattern"] or "Tsim Sha Tsui" in card["route_pattern"] for card in cards))

    def test_route_experience_summary_extracts_source_mix_and_risks(self):
        decision_point = {
            "scenario": "fatigue_check",
            "city": "\u4e0a\u6d77",
            "day_index": 0,
            "route_sequence": ["The Bund", "Pudong"],
            "weather_tags": ["rain"],
            "pace_tags": ["low_walking"],
            "route_type": "transit",
            "reason": "Need fatigue check.",
            "generated_by": "rules",
        }
        raw_cards = retrieve_external_route_experience_cards(decision_point, limit=3)

        summaries = summarize_route_experience_cards(raw_cards, decision_point, limit=2)

        self.assertTrue(summaries)
        summary = summaries[0]
        self.assertEqual(summary["source"], "wikivoyage")
        self.assertIn("wikivoyage", summary["source_mix"])
        self.assertTrue(summary["source_urls"])
        self.assertTrue(summary["risk_signals"])
        self.assertLessEqual(summary["confidence"], 0.78)

    def test_blog_guide_provider_is_interface_only_in_v1(self):
        provider = BlogGuideRouteExperienceProvider()

        cards = provider.retrieve({"city": "棣欐腐", "scenario": "route_sequence_check"}, limit=3)

        self.assertEqual(cards, [])

    @patch("app.graph.nodes.create_llm", side_effect=AssertionError("Route JIT must not call LLM"))
    @patch("app.graph.nodes.retrieve_route_experience_cards", return_value=[])
    def test_preplan_route_decision_points_are_rule_generated(self, _retrieve, _llm):
        state = self.base_state(free_text="relaxed pace, less walking")
        state["gathered_context"]["weather"] = [
            {"date": "2026-04-20", "day_weather": "rain", "day_temp": 22}
        ]
        state["gathered_context"]["attractions"] = [
            {"name": "Museum"},
            {"name": "Gallery"},
            {"name": "Park"},
        ]

        result = route_experience_preplan_node(state)

        scenarios = {item["scenario"] for item in result["route_decision_points"]}
        self.assertIn("rainy_day_alternative", scenarios)
        self.assertIn("fatigue_check", scenarios)
        self.assertIn("same_area_day_check", scenarios)
        self.assertTrue(all(item["generated_by"] == "rules" for item in result["route_decision_points"]))
        ledger_entries = [
            item for item in result["decision_ledger"]
            if item["decision_type"] == "route_experience_retrieval_decision"
        ]
        self.assertEqual(len(ledger_entries), len(result["route_decision_points"]))
        self.assertTrue(all(item["outcome"] == "empty" for item in ledger_entries))

    @patch(
        "app.graph.nodes.retrieve_route_experience_cards",
        return_value=[
            {
                "card_id": "route-card-hit",
                "city": "Shanghai",
                "scenario": "same_area_day_check",
                "route_pattern": "Museum -> Gallery",
                "route_type": "transit",
                "pace_tags": ["normal"],
                "weather_tags": [],
                "claim": "Museum and Gallery are suitable for the same day.",
                "risk_signals": [],
                "positive_signals": ["same_area"],
                "counterexample": None,
                "source_quality": "system_generated_verified",
                "support_count": 1,
                "confidence": 0.65,
            }
        ],
    )
    def test_preplan_route_experience_hit_writes_ledger_and_evidence(self, _retrieve):
        state = self.base_state()
        state["gathered_context"]["attractions"] = [{"name": "Museum"}, {"name": "Gallery"}]

        result = route_experience_preplan_node(state)

        route_facts = [item for item in result["evidence_facts"] if item["fact_type"] == "route_experience"]
        ledger_entries = [
            item for item in result["decision_ledger"]
            if item["decision_type"] == "route_experience_retrieval_decision"
        ]
        self.assertTrue(route_facts)
        self.assertTrue(ledger_entries)
        self.assertTrue(any(str(item["outcome"]).startswith("hit:") for item in ledger_entries))
        self.assertEqual(result["working_context"]["route_experience_cards"], result["route_experience_cards"])

    @patch("app.graph.nodes.retrieve_route_experience_cards", side_effect=RuntimeError("vector unavailable"))
    def test_route_experience_failure_still_writes_decision_ledger(self, _retrieve):
        state = self.base_state()
        state["gathered_context"]["attractions"] = [{"name": "Museum"}, {"name": "Gallery"}]

        result = route_experience_preplan_node(state)

        ledger_entries = [
            item for item in result["decision_ledger"]
            if item["decision_type"] == "route_experience_retrieval_decision"
        ]
        self.assertTrue(ledger_entries)
        self.assertTrue(all(item["outcome"] == "failed" for item in ledger_entries))
        self.assertIn("vector unavailable", result["working_context"]["warnings"][-1])

    @patch("app.graph.nodes.retrieve_route_experience_cards", return_value=[])
    def test_postschedule_route_decision_points_use_day_sequence(self, _retrieve):
        state = self.base_state()
        state["final_plan"] = {
            "city": state["request"].city,
            "start_date": state["request"].start_date,
            "end_date": state["request"].end_date,
            "days": [
                {
                    "date": state["request"].start_date,
                    "day_index": 0,
                    "description": "scheduled",
                    "transportation": state["request"].transportation,
                    "accommodation": state["request"].accommodation,
                    "hotel": None,
                    "attractions": [{"name": "Museum"}, {"name": "Park"}],
                    "meals": [],
                    "timeline": [
                        {"activity_type": "attraction", "activity_name": "Museum"},
                        {"activity_type": "attraction", "activity_name": "Park"},
                    ],
                }
            ],
        }

        result = route_experience_postschedule_node(state)

        self.assertEqual(result["route_decision_points"][-1]["scenario"], "route_sequence_check")
        self.assertEqual(result["route_decision_points"][-1]["route_sequence"], ["Museum", "Park"])

    def test_extract_route_experience_memories_lowers_generated_confidence(self):
        request = self.build_request()
        plan_payload = {
            "city": request.city,
            "days": [
                {
                    "date": request.start_date,
                    "day_index": 0,
                    "attractions": [{"name": "Museum"}, {"name": "Park"}],
                }
            ],
        }

        generated_memories = extract_route_experience_memories(request, plan_payload, {"decision_ledger": []})
        repaired_memories = extract_route_experience_memories(
            request,
            plan_payload,
            {"decision_ledger": [{"node": "fix_plan"}]},
        )

        self.assertTrue(generated_memories)
        self.assertLessEqual(float(generated_memories[0].weight), MAX_GENERATED_ROUTE_CONFIDENCE)
        self.assertLessEqual(
            generated_memories[0].metadata["route_experience_card"]["confidence"],
            MAX_GENERATED_ROUTE_CONFIDENCE,
        )
        self.assertLessEqual(float(repaired_memories[0].weight), MAX_REPAIRED_ROUTE_CONFIDENCE)

    def test_extract_route_experience_memories_from_drop_candidate_is_capped(self):
        request = self.build_request()
        memories = extract_route_experience_memories(
            request,
            {"city": request.city, "days": []},
            {
                "decision_ledger": [
                    {
                        "decision_type": "candidate_filter_decision",
                        "action": "drop_candidate",
                        "subject": "Far Event",
                        "reason": "Transit takes 95 minutes.",
                        "affected_items": ["Far Event"],
                        "evidence_fact_ids": ["fact-1"],
                    }
                ]
            },
        )

        self.assertTrue(memories)
        self.assertLessEqual(float(memories[0].weight), MAX_NEGATIVE_ROUTE_CONFIDENCE)
        self.assertEqual(memories[0].metadata["route_experience_card"]["scenario"], "fatigue_check")

    @patch("app.graph.nodes.create_llm")
    def test_plan_trip_prompt_uses_working_context_snapshot(self, _create_llm):
        fake_llm = CapturingLLM('{"days": []}')
        _create_llm.return_value = fake_llm
        state = self.base_state()
        state["request"] = self.build_request(max_attractions_per_day=2, max_budget=1200)
        state.update(init_info_gathering_node(state))
        state["memory_context"] = {
            "prompt_summary": "Memory Curator selected recent behavior evidence:\n- User prefers relaxed pacing and less walking. (weight=0.9)",
            "diagnostics": {"status": "completed", "selected_count": 1, "suppressed_count": 0},
        }
        state["gathered_context"]["attractions"] = [{"name": "spot-a"}]
        state["gathered_context"]["weather"] = [{"date": "2026-04-20", "day_weather": "sunny"}]
        state["route_experience_cards"] = [
            {
                "card_id": "route-card-prompt",
                "scenario": "route_sequence_check",
                "route_pattern": "spot-a -> spot-b",
                "claim": "spot-a and spot-b are commonly sequenced together.",
                "risk_signals": [],
                "positive_signals": ["same_area"],
                "confidence": 0.65,
            }
        ]
        state["evidence_facts"] = [
            {
                "fact_id": "route_experience:prompt",
                "fact_type": "route_experience",
                "source_type": "route_experience",
                "source_tool": "route_experience_retrieval",
                "subject": "spot-a -> spot-b",
                "claim": "spot-a and spot-b are commonly sequenced together.",
                "supports": ["route_experience_jit"],
                "confidence": 0.65,
            }
        ]
        state["sop_completed"].update(
            {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": True,
                "transit_done": False,
            }
        )

        result = plan_trip_node(state)

        user_prompt = fake_llm.messages[1].content
        self.assertIn("Treat WorkingContext as the source of truth", user_prompt)
        self.assertIn("**WorkingContext snapshot:**", user_prompt)
        self.assertIn('"max_attractions_per_day": 2', user_prompt)
        self.assertIn('"attractions": 1', user_prompt)
        self.assertIn("Route Experience usage rule", user_prompt)
        self.assertIn("spot-a -> spot-b", user_prompt)
        self.assertIn('"route_experience"', user_prompt)
        self.assertIn("Memory Curator", user_prompt)
        self.assertIn("User prefers relaxed pacing", user_prompt)
        self.assertEqual(result["working_context"]["decision_log"][-1]["kind"], "trip_planned")

    @patch("app.graph.nodes.schedule_day_plan")
    def test_schedule_plan_records_decision_ledger(self, _schedule_day):
        state = self.base_state(accommodation="\u4e0d\u4f4f\u5bbf")
        request = state["request"]
        scheduled_day = {
            "date": request.start_date,
            "day_index": 0,
            "description": "scheduled",
            "transportation": request.transportation,
            "accommodation": request.accommodation,
            "hotel": None,
            "attractions": [],
            "meals": [],
        }
        _schedule_day.return_value = (scheduled_day, ["shifted timeline"])
        state["final_plan"] = {
            "city": request.city,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "days": [
                {
                    "date": request.start_date,
                    "day_index": 0,
                    "description": "raw",
                    "transportation": request.transportation,
                    "accommodation": request.accommodation,
                    "hotel": None,
                    "attractions": [],
                    "meals": [],
                }
            ],
            "weather_info": [],
            "overall_suggestions": "",
            "budget": {
                "total_attractions": 0,
                "total_hotels": 0,
                "total_meals": 0,
                "total_transportation": 0,
                "total": 0,
            },
        }

        result = schedule_plan_node(state)

        ledger_entry = result["decision_ledger"][-1]
        self.assertEqual(ledger_entry["decision_type"], "schedule_adjustment_decision")
        self.assertEqual(ledger_entry["node"], "schedule_plan")
        self.assertEqual(ledger_entry["action"], "schedule_days")
        self.assertEqual(ledger_entry["affected_items"], ["day:1"])
        self.assertEqual(ledger_entry["inputs"]["schedule_notes"], ["Day 1: shifted timeline"])
        self.assertEqual(result["working_context"]["decision_ledger"], result["decision_ledger"])

    def test_router_warning_blocks_early_submit_with_specific_reason(self):
        state = self.base_state()
        state["agent_output"] = {
            "action": "submit_context",
            "tool_name": None,
            "tool_input": {},
            "reasoning_summary": "done",
            "ready_for_planning": True,
            "checklist_update": {
                "weather_done": False,
                "attractions_done": True,
                "hotels_done": False,
                "transit_done": False,
            },
        }
        routed = info_gathering_router(state)
        warned = router_warning_node(state)
        self.assertEqual(routed, "router_warning")
        self.assertIn("\u5929\u6c14\u4fe1\u606f\u5c1a\u672a\u5b8c\u6210", warned["router_warning"])
        self.assertIn("\u9152\u5e97\u5019\u9009\u4fe1\u606f\u5c1a\u672a\u5b8c\u6210", warned["router_warning"])

    def test_forced_exit_reason_contains_missing_steps_and_history(self):
        state = self.base_state()
        state["loop_count"] = 5
        state["max_loops"] = 5
        state["tool_call_history"] = [
            {"tool_name": "search_attractions_tool"},
            {"tool_name": "query_weather_tool"},
        ]
        result = forced_exit_with_best_effort_node(state)
        self.assertTrue(result["forced_exit"])
        self.assertIn("5/5", result["force_exit_reason"])
        self.assertIn("\u666f\u70b9\u5019\u9009\u4fe1\u606f\u5c1a\u672a\u5b8c\u6210", result["force_exit_reason"])
        self.assertIn("search_attractions_tool", result["force_exit_reason"])

    @patch("app.agents.tools.weather_tool.get_amap_service", return_value=FakeAmapService())
    def test_query_weather_updates_sop_and_tool_history(self, _amap):
        state = self.base_state()
        tool_result = query_weather_node(state)
        self.assertIn("last_tool_result", tool_result)
        self.assertNotIn("tool_call_history", tool_result)
        result = merge_tool_result_node({**state, **tool_result})
        self.assertTrue(result["sop_completed"]["weather_done"])
        self.assertEqual(result["tool_call_history"][-1]["tool_name"], "query_weather_tool")
        working_context = result["working_context"]
        self.assertEqual(working_context["gathered_context"]["weather"][0]["date"], "2026-04-20")
        self.assertEqual(working_context["decision_log"][-1]["kind"], "tool_result")
        self.assertEqual(working_context["decision_log"][-1]["tool_name"], "query_weather_tool")
        self.assertEqual(json.loads(result["weather_data"])[0]["day_weather"], "sunny")

    @patch("app.agents.tools.hotels_tool.get_amap_service", return_value=FakeAmapService())
    def test_search_hotels_updates_sop_and_tool_history(self, _amap):
        state = self.base_state()
        tool_result = search_hotels_node(state)
        result = merge_tool_result_node({**state, **tool_result})
        self.assertTrue(result["sop_completed"]["hotels_done"])
        self.assertEqual(result["tool_call_history"][-1]["tool_name"], "search_hotels_tool")
        self.assertTrue(json.loads(result["hotel_data"]))

    def test_info_gathering_agent_selects_required_tool_first(self):
        state = self.base_state()
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "search_attractions_tool")

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=False))
    def test_info_gathering_does_not_repeat_failed_required_tool(self, _settings):
        state = self.base_state()
        state["tool_call_history"] = [
            {
                "tool_name": "search_attractions_tool",
                "success": False,
                "warning": "AMap returned no attraction candidates.",
            }
        ]
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["tool_name"], "query_weather_tool")

        state["sop_completed"]["weather_done"] = True
        state["sop_completed"]["hotels_done"] = True
        state["sop_required"]["hotels_required"] = True
        result = info_gathering_agent_node(state)
        self.assertIsNone(result["agent_output"]["tool_name"])
        self.assertIn("force_exit_reason", result)

    def test_registry_returns_weather_and_hotels_tools(self):
        self.assertIsNotNone(get_capability_tool("search_attractions_tool"))
        self.assertIsNotNone(get_capability_tool("query_weather_tool"))
        self.assertIsNotNone(get_capability_tool("search_hotels_tool"))

    @patch("app.agents.tools.attractions_tool.get_amap_service")
    def test_search_attractions_uses_multiple_keywords(self, _amap):
        service = MultiKeywordAmapService()
        _amap.return_value = service
        result = get_capability_tool("search_attractions_tool").invoke(
            {"city": "Shenzhen", "keywords": ["museum"]}
        )
        self.assertEqual(len(result["items"]), 1)
        self.assertGreater(len(service.queries), 1)
        self.assertIn("museum", service.queries)

    @patch("app.agents.tools.attractions_tool.get_amap_service", return_value=RawFailureAmapService())
    def test_search_attractions_warning_contains_raw_failure(self, _amap):
        result = get_capability_tool("search_attractions_tool").invoke(
            {"city": "Shenzhen", "keywords": ["museum"]}
        )
        self.assertEqual(result["items"], [])
        self.assertIn("raw failure", result["warning"])
        self.assertIn("MCP disconnected", result["warning"])

    @patch("app.agents.tools.attractions_tool.get_amap_service", return_value=RawFailureAmapService())
    def test_search_attractions_normalizes_shopping_keyword(self, _amap):
        result = get_capability_tool("search_attractions_tool").invoke(
            {"city": "Shenzhen", "keywords": ["shopping"]}
        )
        search_keywords = result["meta"]["search_keywords"]
        self.assertTrue(search_keywords)
        self.assertTrue(any("shopping" in item.lower() or "\u8d2d\u7269" in item for item in search_keywords))
        self.assertTrue(any("\u666f\u70b9" in item or "attraction" in item.lower() or "shopping" in item.lower() for item in search_keywords))

    @patch("app.agents.tools.hotels_tool.get_amap_service")
    def test_search_hotels_normalizes_comfort_preference(self, _amap):
        service = HotelKeywordAmapService()
        _amap.return_value = service
        result = get_capability_tool("search_hotels_tool").invoke(
            {"city": "Shenzhen", "accommodation": "comfort hotel"}
        )
        search_keywords = result["meta"]["search_keywords"]
        self.assertNotIn("comfort hotel", search_keywords)
        self.assertIn("\u9152\u5e97", search_keywords)
        self.assertIn("\u5bbe\u9986", search_keywords)
        self.assertTrue(any("Shenzhen" in item or "\u6df1\u5733" in item for item in search_keywords))
        self.assertGreaterEqual(len(result["items"]), 0)

    def test_extract_poi_list_keeps_raw_pois_without_location(self):
        payload = {
            "suggestion": {"keywords": [], "cities": []},
            "pois": [
                {
                    "id": "B02F306L5G",
                    "name": "Lotus Hill Park",
                    "address": "娣卞湷甯傜鐢板尯",
                }
            ],
        }
        pois = _extract_poi_list(payload)
        self.assertEqual(len(pois), 1)
        self.assertEqual(pois[0].name, "Lotus Hill Park")
        self.assertEqual(pois[0].location.longitude, 0.0)

    @patch("app.agents.tools.attractions_tool.get_amap_service", return_value=FakeAmapService())
    @patch("app.agents.tools.weather_tool.get_amap_service", return_value=FakeAmapService())
    @patch("app.agents.tools.hotels_tool.get_amap_service", return_value=FakeAmapService())
    def test_sop_bootstrap_runs_base_required_tools_without_llm_loop(self, _hotels, _weather, _attractions):
        state = self.base_state()
        result = sop_bootstrap_node(state)
        self.assertTrue(result["sop_completed"]["attractions_done"])
        self.assertTrue(result["sop_completed"]["weather_done"])
        self.assertTrue(result["sop_completed"]["hotels_done"])
        self.assertEqual(result["loop_count"] if "loop_count" in result else state["loop_count"], 0)
        self.assertEqual(
            [record["tool_name"] for record in result["tool_call_history"]],
            ["search_attractions_tool", "query_weather_tool", "search_hotels_tool"],
        )
        self.assertIn("SOP bootstrap", result["tool_call_history"][0]["reason"])
        self.assertEqual(result["working_context"]["decision_log"][-1]["kind"], "sop_bootstrap_completed")

    @patch("app.agents.tools.attractions_tool.get_amap_service", return_value=FakeAmapService())
    @patch("app.agents.tools.weather_tool.get_amap_service", return_value=FakeAmapService())
    @patch("app.agents.tools.hotels_tool.get_amap_service", side_effect=AssertionError("Hotels should be skipped"))
    def test_sop_bootstrap_skips_hotels_for_no_stay(self, _hotels, _weather, _attractions):
        state = self.base_state(accommodation="\u4e0d\u4f4f\u5bbf")
        state.update(init_info_gathering_node(state))
        result = sop_bootstrap_node(state)
        self.assertTrue(result["sop_completed"]["attractions_done"])
        self.assertTrue(result["sop_completed"]["weather_done"])
        self.assertFalse(result["sop_required"]["hotels_required"])
        self.assertNotIn(
            "search_hotels_tool",
            [record["tool_name"] for record in result["tool_call_history"]],
        )

    def test_info_gathering_prompt_contains_tool_guidance(self):
        state = self.base_state()
        messages = _build_info_gathering_decision_prompt(state)
        system_prompt = messages[0].content
        self.assertIn("real AMap POI data", system_prompt)
        self.assertIn("real AMap weather data", system_prompt)
        self.assertIn("cannot_be_replaced_by", system_prompt)
        self.assertIn("invent_weather", system_prompt)
        self.assertIn("invent_hotels", system_prompt)
        self.assertIn("required SOP complete", system_prompt)

    @patch("app.agents.tools.attractions_tool.get_amap_service", return_value=FakeAmapService())
    def test_search_attractions_updates_sop_and_tool_history(self, _amap):
        state = self.base_state()
        state["agent_output"] = {
            "action": "call_tool",
            "tool_name": "search_attractions_tool",
            "tool_input": {},
            "reasoning_summary": "Need baseline attractions before planning.",
            "ready_for_planning": False,
            "checklist_update": {
                "weather_done": False,
                "attractions_done": False,
                "hotels_done": False,
                "transit_done": False,
            },
        }
        tool_result = search_attractions_node(state)
        result = merge_tool_result_node({**state, **tool_result})
        self.assertTrue(result["sop_completed"]["attractions_done"])
        self.assertEqual(result["tool_call_history"][-1]["tool_name"], "search_attractions_tool")
        self.assertIn("baseline attractions", result["tool_call_history"][-1]["reason"])
        self.assertEqual(json.loads(result["attractions_data"])[0]["name"], "澶栨哗")

    def test_build_agent_diagnostics_exposes_existing_state(self):
        state = self.base_state(free_text="wants exhibitions and a relaxed pace")
        state["sop_completed"] = {
            "weather_done": True,
            "attractions_done": True,
            "hotels_done": False,
            "transit_done": True,
        }
        state["sop_required"] = {
            "weather_required": True,
            "attractions_required": True,
            "hotels_required": False,
            "transit_required": True,
            "local_events_optional": True,
        }
        state["gathered_context"]["transit_evidence"] = [
            {
                "origin_name": "閰掑簵",
                "destination_name": "杩滈儕娲诲姩",
                "duration_minutes": 95,
                "decision": "drop_candidate",
                "reason": "exceeds threshold",
            }
        ]
        state["candidate_filter_notes"] = ["Hotel -> remote event transit 95 minutes; recommend dropping from same-day candidates."]
        state["tool_call_history"] = [
            {
                "tool_name": "estimate_transit_time_tool",
                "tool_input": {},
                "success": True,
                "reason": "Need transit evidence before submitting context.",
                "summary": "Collected 1 transit evidence items.",
                "result_count": 1,
            },
            {
                "tool_name": "search_local_events_tool",
                "tool_input": {},
                "success": False,
                "reason": "Optional local events may improve the itinerary.",
                "summary": "Local events lookup failed.",
                "result_count": 0,
                "warning": "search_local_events_tool failed",
            },
        ]
        state["router_warning"] = "Required information is still missing."
        state["memory_context"] = {
            "prompt_summary": "User memory:\n- Prefers relaxed pacing and avoids overloaded itineraries.",
            "diagnostics": {
                "status": "completed",
                "reason": "Curated behavior memories by resolving conflicts and adjusting injection weights.",
                "selected_count": 1,
                "suppressed_count": 0,
            },
            "conflicts": [],
            "selected_memories": [{"memory_id": "profile", "content": "鑺傚锛氬亸杞绘澗", "adjusted_weight": 1.0}],
        }
        state["travel_orchestration"] = {
            "evaluation_mode": "fallback",
            "decision": {
                "next_agent": "info_scout",
                "confidence": 0.76,
                "reason": "Working Context is not complete enough for planning.",
                "handoff_summary": "Collect missing required facts.",
                "required_context_gaps": ["transit_required"],
                "blocked_by": ["transit_required"],
            },
            "diagnostics": {
                "status": "completed",
                "next_agent": "info_scout",
                "reason": "Working Context is not complete enough for planning.",
            },
        }
        diagnostics = build_agent_diagnostics(state)
        self.assertTrue(diagnostics["sop_required"]["transit_required"])
        self.assertEqual(len(diagnostics["tool_calls"]), 2)
        self.assertEqual(len(diagnostics["tool_failures"]), 1)
        self.assertEqual(diagnostics["router_warning"], "Required information is still missing.")
        self.assertEqual(diagnostics["transit_filtered_candidates"][0]["destination_name"], "杩滈儕娲诲姩")
        self.assertEqual(diagnostics["local_events"]["status"], "triggered")
        self.assertIn("estimate_transit_time_tool", diagnostics["info_gathering_policy"]["conditional_required_tools"])
        self.assertEqual(
            diagnostics["info_gathering_policy"]["last_agent_decision"],
            {},
        )
        self.assertIn("working_context", diagnostics)
        self.assertEqual(diagnostics["observability"]["provider"], "langsmith")
        self.assertEqual(diagnostics["observability"]["project"], "trip-planner")
        self.assertIn("memory_curator", diagnostics)
        self.assertIn("travel_orchestrator", diagnostics)
        self.assertIn("agent_trace", diagnostics)
        self.assertEqual(diagnostics["agent_trace"][0]["agent_name"], "Memory Curator")
        self.assertEqual(diagnostics["agent_trace"][1]["agent_name"], "Travel Orchestrator")
        self.assertEqual(diagnostics["working_context"]["memory_context"], state["memory_context"])
        self.assertEqual(diagnostics["working_context"]["travel_orchestration"], state["travel_orchestration"])
        self.assertTrue(diagnostics["working_context"]["collection_status"]["required"]["transit_required"])
        self.assertEqual(
            diagnostics["working_context"]["decision_state"]["candidate_filter_notes"],
            state["candidate_filter_notes"],
        )

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=True))
    @patch(
        "app.graph.nodes.create_llm",
        return_value=FakeLLM(
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "query_weather_tool",
                    "reasoning_summary": "Need weather after attractions are ready.",
                    "ready_for_planning": False,
                },
                ensure_ascii=False,
            )
        ),
    )
    def test_info_gathering_llm_decision_selects_weather_when_allowed(self, _llm, _settings):
        state = self.base_state()
        state["sop_completed"]["attractions_done"] = True
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "query_weather_tool")
        self.assertEqual(
            result["agent_output"]["tool_input"],
            {"city": state["request"].city, "date_range": [state["request"].start_date, state["request"].end_date]},
        )

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=True))
    @patch(
        "app.graph.nodes.create_llm",
        return_value=FakeLLM(
            json.dumps(
                {
                    "action": "submit_context",
                    "tool_name": None,
                    "reasoning_summary": "Looks ready.",
                    "ready_for_planning": True,
                },
                ensure_ascii=False,
            )
        ),
    )
    def test_info_gathering_llm_cannot_submit_before_required_sop(self, _llm, _settings):
        state = self.base_state()
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "search_attractions_tool")
        self.assertFalse(result["agent_output"]["ready_for_planning"])

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=True))
    @patch(
        "app.graph.nodes.create_llm",
        return_value=FakeLLM(
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_local_events_tool",
                    "reasoning_summary": "Optional local events sound useful.",
                    "ready_for_planning": False,
                },
                ensure_ascii=False,
            )
        ),
    )
    def test_info_gathering_llm_cannot_use_local_events_to_skip_required_sop(self, _llm, _settings):
        state = self.base_state()
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "search_attractions_tool")
        ledger_entry = result["decision_ledger"][-1]
        self.assertEqual(ledger_entry["decision_type"], "tool_call_decision")
        self.assertEqual(ledger_entry["subject"], "search_attractions_tool")
        self.assertIn("Need baseline attractions", ledger_entry["reason"])
        self.assertEqual(result["working_context"]["decision_ledger"], result["decision_ledger"])

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=True))
    @patch(
        "app.graph.nodes.create_llm",
        return_value=FakeLLM(
            json.dumps(
                {
                    "action": "submit_context",
                    "tool_name": None,
                    "reasoning_summary": "Required evidence is enough; skip optional events.",
                    "ready_for_planning": True,
                },
                ensure_ascii=False,
            )
        ),
    )
    def test_info_gathering_llm_can_submit_instead_of_optional_local_events(self, _llm, _settings):
        state = self.base_state(free_text="鎯崇湅婕斿嚭鍜岄煶涔愪細")
        state["sop_completed"].update(
            {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": True,
                "transit_done": False,
            }
        )
        state["gathered_context"]["attractions"] = [{"name": f"spot-{idx}"} for idx in range(4)]

        result = info_gathering_agent_node(state)

        self.assertEqual(result["agent_output"]["action"], "submit_context")
        self.assertIsNone(result["agent_output"]["tool_name"])
        self.assertTrue(result["agent_output"]["ready_for_planning"])

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=True))
    @patch(
        "app.graph.nodes.create_llm",
        return_value=FakeLLM(
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_local_events_tool",
                    "reasoning_summary": "Optional event search matches the confirmed interest.",
                    "ready_for_planning": False,
                },
                ensure_ascii=False,
            )
        ),
    )
    def test_info_gathering_llm_can_choose_optional_local_events_after_required_sop(self, _llm, _settings):
        state = self.base_state(free_text="exhibition")
        state["sop_completed"].update(
            {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": True,
                "transit_done": False,
            }
        )
        state["gathered_context"]["attractions"] = [{"name": f"spot-{idx}"} for idx in range(4)]

        result = info_gathering_agent_node(state)

        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "search_local_events_tool")

    @patch("app.graph.nodes.get_settings", return_value=SimpleNamespace(info_gathering_use_llm=True))
    @patch("app.graph.nodes.create_llm", return_value=FakeLLM("not json"))
    def test_info_gathering_llm_bad_json_falls_back_to_rules(self, _llm, _settings):
        state = self.base_state()
        state["sop_completed"]["attractions_done"] = True
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "query_weather_tool")

    @patch("app.graph.nodes.create_llm", side_effect=AssertionError("LLM fallback should not be used"))
    @patch("app.agents.tools.attractions_tool.get_amap_service", return_value=EmptyAmapService())
    def test_search_attractions_no_result_does_not_fallback_to_llm(self, _amap, _llm):
        state = self.base_state()
        tool_result = search_attractions_node(state)
        result = merge_tool_result_node({**state, **tool_result})
        self.assertFalse(result["sop_completed"]["attractions_done"])
        self.assertEqual(json.loads(result["attractions_data"]), [])
        self.assertIn("warning", result["tool_call_history"][-1])

    @patch("app.graph.nodes.create_llm", side_effect=AssertionError("LLM fallback should not be used"))
    @patch("app.agents.tools.weather_tool.get_amap_service", return_value=EmptyAmapService())
    def test_query_weather_no_result_does_not_fallback_to_llm(self, _amap, _llm):
        state = self.base_state()
        tool_result = query_weather_node(state)
        result = merge_tool_result_node({**state, **tool_result})
        self.assertFalse(result["sop_completed"]["weather_done"])
        self.assertEqual(json.loads(result["weather_data"]), [])
        self.assertIn("warning", result["tool_call_history"][-1])

    @patch("app.graph.nodes.create_llm", side_effect=AssertionError("LLM fallback should not be used"))
    @patch("app.agents.tools.hotels_tool.get_amap_service", return_value=EmptyAmapService())
    def test_search_hotels_no_result_does_not_fallback_to_llm(self, _amap, _llm):
        state = self.base_state()
        tool_result = search_hotels_node(state)
        result = merge_tool_result_node({**state, **tool_result})
        self.assertFalse(result["sop_completed"]["hotels_done"])
        self.assertEqual(json.loads(result["hotel_data"]), [])
        self.assertIn("warning", result["tool_call_history"][-1])

    def test_info_gathering_agent_triggers_local_events_for_keyword_hit(self):
        state = self.base_state(free_text="exhibition")
        state["sop_completed"].update(
            {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": True,
                "transit_done": False,
            }
        )
        state["gathered_context"]["attractions"] = [{"name": f"spot-{idx}"} for idx in range(4)]
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "search_local_events_tool")

    def test_info_gathering_agent_triggers_local_events_when_attractions_are_insufficient(self):
        state = self.base_state(accommodation="鏃犻渶浣忓")
        state["sop_required"]["hotels_required"] = False
        state["sop_completed"].update(
            {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": False,
                "transit_done": False,
            }
        )
        state["gathered_context"]["attractions"] = [{"name": "spot-1"}]
        result = info_gathering_agent_node(state)
        self.assertEqual(result["agent_output"]["action"], "call_tool")
        self.assertEqual(result["agent_output"]["tool_name"], "search_local_events_tool")


if __name__ == "__main__":
    unittest.main(verbosity=2)
