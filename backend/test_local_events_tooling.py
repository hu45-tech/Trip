"""Verification for the local-events capability wrapper."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import ValidationError

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.agents import graph_nodes as graph_nodes_module  # noqa: E402
from app.agents.graph_nodes import merge_tool_result_node, search_local_events_node  # noqa: E402
from app.agents.graph_nodes import plan_trip_node  # noqa: E402
from app.agents.tools import CAPABILITY_TOOLS, get_capability_tool  # noqa: E402
from app.agents.tools.local_events_tool import (  # noqa: E402
    SearchLocalEventsInput,
    search_local_events_tool,
)
from app.models.schemas import Location, TripRequest  # noqa: E402
from app.services.local_events_service import LocalEventsService  # noqa: E402


class CapturingLLM:
    def __init__(self, content: str) -> None:
        self._content = content
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=self._content)


_DEFAULT_LOCATION = object()


class FakeAmapService:
    def __init__(
        self,
        location: Location | None | object = _DEFAULT_LOCATION,
        pois: list[object] | None = None,
    ) -> None:
        self.location = Location(longitude=121.47, latitude=31.23) if location is _DEFAULT_LOCATION else location
        self.pois = pois or []
        self.calls: list[tuple[str, str | None]] = []
        self.search_calls: list[tuple[str, str, bool]] = []

    def geocode(self, address: str, city: str | None = None):
        self.calls.append((address, city))
        return self.location

    def search_poi(self, keywords: str, city: str, citylimit: bool = True):
        self.search_calls.append((keywords, city, citylimit))
        return self.pois


class FakePredictHQResponse:
    def __init__(self, payload: object, *, status_code: int = 200, json_error: Exception | None = None) -> None:
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", "https://api.predicthq.com/v1/events/")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("PredictHQ failed", request=request, response=response)

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class CapturingHTTPClient:
    def __init__(self, response: FakePredictHQResponse, **kwargs) -> None:
        self.response = response
        self.kwargs = kwargs
        self.requests: list[dict[str, object]] = []

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        return False

    def get(self, url: str, *, headers: dict[str, str], params: dict[str, object]):
        self.requests.append({"url": url, "headers": headers, "params": params})
        return self.response


class LocalEventsToolingTests(unittest.TestCase):
    def build_request(self) -> TripRequest:
        return TripRequest(
            city="上海",
            start_date="2026-04-20",
            end_date="2026-04-21",
            travel_days=2,
            transportation="公共交通",
            accommodation="经济型酒店",
            preferences=["美食"],
            free_text_input="希望安排得轻松一些",
        )

    def base_state(self) -> dict:
        return {
            "request": self.build_request(),
            "memory_summary": "用户过往偏好：展览、亲子活动",
            "base_constraints": {},
            "attractions_data": None,
            "weather_data": None,
            "hotel_data": None,
            "inferred_preferences": "展览, 亲子",
            "sop_required": {
                "weather_required": True,
                "attractions_required": True,
                "hotels_required": True,
                "transit_required": False,
                "local_events_optional": True,
            },
            "sop_completed": {
                "weather_done": True,
                "attractions_done": True,
                "hotels_done": True,
                "transit_done": False,
            },
            "gathered_context": {
                "attractions": [{"name": "spot-1"}, {"name": "spot-2"}, {"name": "spot-3"}, {"name": "spot-4"}],
                "weather": None,
                "hotels": [],
                "local_events": [],
                "transit_evidence": [],
            },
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

    def test_search_local_events_input_rejects_empty_keywords(self):
        with self.assertRaises(ValidationError):
            SearchLocalEventsInput(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=[],
            )

    def test_search_local_events_input_rejects_invalid_date_range(self):
        with self.assertRaises(ValidationError):
            SearchLocalEventsInput(
                city="上海",
                start_date="2026-04-22",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

    def test_tool_description_mentions_on_demand_and_conflict_check(self):
        description = getattr(search_local_events_tool, "description", "") or ""
        self.assertIn("按需触发", description)
        self.assertIn("惊喜感创造工具", description)
        self.assertIn("冲突", description)

    def test_registry_returns_search_local_events_tool(self):
        self.assertIs(get_capability_tool("search_local_events_tool"), CAPABILITY_TOOLS["search_local_events_tool"])

    def test_legacy_local_events_symbol_is_removed(self):
        self.assertFalse(hasattr(graph_nodes_module, "_legacy_search_local_events_node"))

    def predicthq_settings(self, **overrides):
        payload = {
            "predicthq_api_key": "phq-token",
            "predicthq_base_url": "https://api.predicthq.com",
            "predicthq_radius_km": 30,
            "predicthq_limit": 5,
            "predicthq_timeout": 10,
            "predicthq_event_categories": "concerts,festivals",
        }
        payload.update(overrides)
        return SimpleNamespace(**payload)

    def test_service_queries_predicthq_with_auth_categories_and_lat_lng_order(self):
        response = FakePredictHQResponse(
            {
                "count": 1,
                "overflow": False,
                "results": [
                    {
                        "id": "evt-1",
                        "title": "Shanghai Jazz Night",
                        "category": "concerts",
                        "labels": ["music"],
                        "description": "Live jazz performance",
                        "start_local": "2026-04-20T19:30:00",
                        "end_local": "2026-04-20T21:30:00",
                        "rank": 72,
                        "local_rank": 80,
                        "phq_attendance": 1200,
                        "geo": {
                            "address": {"formatted_address": "上海音乐厅"},
                            "geometry": {"coordinates": [121.49, 31.24]},
                        },
                    }
                ],
            }
        )
        client = CapturingHTTPClient(response)
        amap = FakeAmapService(Location(longitude=121.47, latitude=31.23))
        service = LocalEventsService(amap_service=amap, http_client_factory=lambda **kwargs: client)

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["音乐"],
                daily_start_time="09:00",
                daily_end_time="23:00",
            )

        request = client.requests[0]
        self.assertEqual(request["headers"]["Authorization"], "Bearer phq-token")
        self.assertEqual(request["params"]["category"], "concerts,festivals")
        self.assertEqual(request["params"]["within"], "30km@31.23,121.47")
        self.assertEqual(request["params"]["active.gte"], "2026-04-20")
        self.assertEqual(request["params"]["active.lte"], "2026-04-21")
        self.assertEqual(result["items"][0]["source"], "predicthq")
        self.assertEqual(result["items"][0]["source_id"], "evt-1")
        self.assertEqual(result["items"][0]["location"], {"longitude": 121.49, "latitude": 31.24})

    def test_service_uses_predicted_end_local_when_end_equals_start(self):
        response = FakePredictHQResponse(
            {
                "count": 1,
                "overflow": False,
                "results": [
                    {
                        "id": "evt-2",
                        "title": "Katy Perry",
                        "category": "concerts",
                        "labels": ["music"],
                        "start_local": "2026-04-20T19:30:00",
                        "end_local": "2026-04-20T19:30:00",
                        "predicted_end_local": "2026-04-20T23:40:00",
                        "geo": {"address": {"formatted_address": "上海体育馆"}},
                    }
                ],
            }
        )
        service = LocalEventsService(
            amap_service=FakeAmapService(),
            http_client_factory=lambda **kwargs: CapturingHTTPClient(response),
        )

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["音乐"],
                daily_start_time="09:00",
                daily_end_time="23:59",
            )

        self.assertEqual(result["items"][0]["date"], "2026-04-20")
        self.assertEqual(result["items"][0]["time_window"], "19:30-23:40")
        self.assertEqual(result["items"][0]["conflict_status"], "feasible")

    def test_service_returns_unknown_when_end_time_is_not_available(self):
        response = FakePredictHQResponse(
            {
                "count": 1,
                "overflow": False,
                "results": [
                    {
                        "id": "evt-3",
                        "title": "Open Gallery Day",
                        "category": "community",
                        "start_local": "2026-04-20T10:00:00",
                        "end_local": "2026-04-20T10:00:00",
                    }
                ],
            }
        )
        service = LocalEventsService(
            amap_service=FakeAmapService(),
            http_client_factory=lambda **kwargs: CapturingHTTPClient(response),
        )

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
                daily_start_time="09:00",
                daily_end_time="21:00",
            )

        self.assertEqual(result["items"][0]["time_window"], "")
        self.assertEqual(result["items"][0]["conflict_status"], "unknown")

    def test_service_returns_warning_without_api_key_and_skips_http(self):
        client = CapturingHTTPClient(FakePredictHQResponse({"results": []}))
        service = LocalEventsService(
            amap_service=FakeAmapService(),
            http_client_factory=lambda **kwargs: client,
        )

        with patch(
            "app.services.local_events_service.get_settings",
            return_value=self.predicthq_settings(predicthq_api_key=""),
        ):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

        self.assertEqual(result["items"], [])
        self.assertIn("API key", result["warning"])
        self.assertEqual(client.requests, [])

    def test_service_returns_warning_when_geocode_fails(self):
        service = LocalEventsService(amap_service=FakeAmapService(location=None))

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="不存在城市",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

        self.assertEqual(result["items"], [])
        self.assertIn("geocode", result["warning"])

    def test_service_uses_city_center_fallback_when_shanghai_geocode_fails(self):
        response = FakePredictHQResponse({"results": []})
        client = CapturingHTTPClient(response)
        service = LocalEventsService(
            amap_service=FakeAmapService(location=None),
            http_client_factory=lambda **kwargs: client,
        )

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

        self.assertEqual(result["items"], [])
        self.assertIn("No PredictHQ", result["warning"])
        self.assertEqual(client.requests[0]["params"]["within"], "30km@31.2304,121.4737")

    def test_service_uses_city_center_fallback_when_shenzhen_geocode_fails(self):
        response = FakePredictHQResponse({"results": []})
        client = CapturingHTTPClient(response)
        service = LocalEventsService(
            amap_service=FakeAmapService(location=None),
            http_client_factory=lambda **kwargs: client,
        )

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="深圳",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

        self.assertEqual(result["items"], [])
        self.assertIn("No PredictHQ", result["warning"])
        self.assertEqual(client.requests[0]["params"]["within"], "30km@22.5431,114.0579")

    def test_service_uses_generic_city_center_poi_fallback_for_unlisted_city(self):
        response = FakePredictHQResponse({"results": []})
        client = CapturingHTTPClient(response)
        amap = FakeAmapService(
            location=None,
            pois=[SimpleNamespace(location=Location(longitude=120.5853, latitude=31.2989))],
        )
        service = LocalEventsService(
            amap_service=amap,
            http_client_factory=lambda **kwargs: client,
        )

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="苏州",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

        self.assertEqual(result["items"], [])
        self.assertIn("No PredictHQ", result["warning"])
        self.assertEqual(client.requests[0]["params"]["within"], "30km@31.2989,120.5853")
        self.assertEqual(amap.search_calls[0], ("苏州市政府", "苏州", True))

    def test_service_returns_warning_for_http_and_invalid_payload_failures(self):
        cases = [
            FakePredictHQResponse({"results": []}, status_code=403),
            FakePredictHQResponse({}, json_error=ValueError("bad json")),
            FakePredictHQResponse({"count": 1}),
        ]
        for response in cases:
            service = LocalEventsService(
                amap_service=FakeAmapService(),
                http_client_factory=lambda response=response, **kwargs: CapturingHTTPClient(response),
            )
            with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
                result = service.search_local_events(
                    city="上海",
                    start_date="2026-04-20",
                    end_date="2026-04-21",
                    interest_keywords=["展览"],
                )
            self.assertEqual(result["items"], [])
            self.assertIsNotNone(result["warning"])

    def test_service_returns_clear_warning_for_predicthq_auth_failure(self):
        service = LocalEventsService(
            amap_service=FakeAmapService(),
            http_client_factory=lambda **kwargs: CapturingHTTPClient(
                FakePredictHQResponse({"error": "unauthorized"}, status_code=401)
            ),
        )

        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览"],
            )

        self.assertEqual(result["items"], [])
        self.assertIn("API key is invalid or unauthorized", result["warning"])

    def test_service_marks_conflicting_and_unknown_statuses(self):
        response = FakePredictHQResponse(
            {
                "count": 2,
                "overflow": False,
                "results": [
                    {
                        "id": "evt-4",
                        "title": "过期展览",
                        "category": "expos",
                        "start_local": "2026-04-25T10:00:00",
                        "end_local": "2026-04-25T12:00:00",
                    },
                    {
                        "id": "evt-5",
                        "title": "周末亲子市集",
                        "category": "community",
                        "start_local": "2026-04-20T10:00:00",
                        "end_local": "2026-04-20T10:00:00",
                    },
                ],
            }
        )
        service = LocalEventsService(
            amap_service=FakeAmapService(),
            http_client_factory=lambda **kwargs: CapturingHTTPClient(response),
        )
        with patch("app.services.local_events_service.get_settings", return_value=self.predicthq_settings()):
            result = service.search_local_events(
                city="上海",
                start_date="2026-04-20",
                end_date="2026-04-21",
                interest_keywords=["展览", "亲子"],
                daily_start_time="09:00",
                daily_end_time="21:00",
            )
        self.assertEqual(result["items"][0]["conflict_status"], "conflicting")
        self.assertEqual(result["items"][1]["conflict_status"], "unknown")

    def test_search_local_events_node_uses_memory_keywords_and_writes_items(self):
        state = self.base_state()
        captured: dict[str, object] = {}

        def fake_invoke(payload):
            captured["payload"] = payload
            return {
                "text": "Found 1 optional local event candidate.",
                "items": [
                    {
                        "name": "城市亲子展",
                        "category": "展览",
                        "date": "2026-04-20",
                        "time_window": "10:00-12:00",
                        "address": "上海展览中心",
                        "description": "适合亲子家庭",
                        "interest_match_terms": ["展览", "亲子"],
                        "conflict_status": "feasible",
                        "conflict_reason": "No obvious schedule conflict was detected.",
                    }
                ],
                "warning": None,
            }

        with patch("app.agents.graph_nodes._get_capability_tool", return_value=SimpleNamespace(invoke=fake_invoke)):
            tool_result = search_local_events_node(state)
            result = merge_tool_result_node({**state, **tool_result})

        payload = captured["payload"]
        self.assertIn("展览", payload["interest_keywords"])
        self.assertIn("亲子", payload["interest_keywords"])
        self.assertEqual(result["gathered_context"]["local_events"][0]["name"], "城市亲子展")
        self.assertEqual(result["tool_call_history"][-1]["tool_name"], "search_local_events_tool")

    def test_plan_trip_prefers_non_conflicting_local_events(self):
        state = self.base_state()
        state["gathered_context"]["local_events"] = [
            {
                "name": "冲突演出",
                "category": "演出",
                "date": "2026-04-20",
                "time_window": "23:00-23:30",
                "address": "上海剧场",
                "description": "很晚开始",
                "interest_match_terms": ["演出"],
                "conflict_status": "conflicting",
                "conflict_reason": "Outside daily schedule.",
            },
            {
                "name": "白天展览",
                "category": "展览",
                "date": "2026-04-20",
                "time_window": "10:00-12:00",
                "address": "上海展览馆",
                "description": "白天可插入",
                "interest_match_terms": ["展览"],
                "conflict_status": "feasible",
                "conflict_reason": "No obvious schedule conflict was detected.",
            },
        ]
        llm = CapturingLLM("{}")

        with patch("app.agents.graph_nodes.create_llm", return_value=llm):
            plan_trip_node(state)

        user_query = llm.messages[1].content
        self.assertIn("白天展览", user_query)
        self.assertNotIn("冲突演出", user_query)

    def test_plan_trip_falls_back_to_all_local_events_when_filtered_list_is_empty(self):
        state = self.base_state()
        state["gathered_context"]["local_events"] = [
            {
                "name": "仅冲突活动",
                "category": "演出",
                "date": "2026-04-20",
                "time_window": "23:00-23:30",
                "address": "上海剧场",
                "description": "唯一候选",
                "interest_match_terms": ["演出"],
                "conflict_status": "conflicting",
                "conflict_reason": "Outside daily schedule.",
            }
        ]
        llm = CapturingLLM("{}")

        with patch("app.agents.graph_nodes.create_llm", return_value=llm):
            plan_trip_node(state)

        user_query = llm.messages[1].content
        self.assertIn("仅冲突活动", user_query)


if __name__ == "__main__":
    unittest.main(verbosity=2)
