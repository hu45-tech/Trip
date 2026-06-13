from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.amap_service import AmapService  # noqa: E402


class FakeAmapMcpTool:
    def __init__(self) -> None:
        self.run_count = 0
        self.calls: list[dict] = []

    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        return {
            "pois": [
                {
                    "id": "poi-1",
                    "name": "故宫",
                    "type": "景点",
                    "address": "北京市东城区景山前街4号",
                    "location": "116.397128,39.916527",
                }
            ]
        }


class FlakyAmapMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        if self.run_count == 1:
            raise RuntimeError("temporary mcp failure")
        return {
            "pois": [
                {
                    "id": "poi-2",
                    "name": "天坛",
                    "type": "景点",
                    "address": "北京市东城区天坛路甲1号",
                    "location": "116.410886,39.881949",
                }
            ]
        }


class SlowAmapMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        time.sleep(0.2)
        return {"duration": 900, "distance": 12000}


class WeatherForecastMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        return (
            "工具 'maps_weather' 执行结果:\n"
            "[TextContent(type='text', text='{\"forecasts\":[{\"casts\":["
            "{\"date\":\"2026-04-20\",\"dayweather\":\"晴\",\"nightweather\":\"多云\","
            "\"daytemp\":\"25\",\"nighttemp\":\"18\",\"daywind\":\"东\",\"daypower\":\"3\"}"
            "]}]}', annotations=None)]"
        )


class HongKongWeatherAliasMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        city = payload["arguments"]["city"]
        if city != "810000":
            return {"forecasts": []}
        return {
            "forecasts": [
                {
                    "casts": [
                        {
                            "date": "2026-06-09",
                            "dayweather": "多云",
                            "nightweather": "阵雨",
                            "daytemp": "29",
                            "nighttemp": "26",
                            "daywind": "东南",
                            "daypower": "3",
                        }
                    ]
                }
            ]
        }


class RoutePolylineMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        return {
            "route": {
                "paths": [
                    {
                        "duration": "900",
                        "distance": "12000",
                        "steps": [
                            {"polyline": "121.490000,31.240000;121.500000,31.250000"},
                            {"polyline": "121.500000,31.250000;121.510000,31.260000"},
                        ],
                    }
                ]
            }
        }


class GeocodeListMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        return {"geocodes": [{"location": "114.0579,22.5431"}]}


class GeocodeReturnMcpTool(FakeAmapMcpTool):
    def run(self, payload: dict):
        self.run_count += 1
        self.calls.append(payload)
        return {"return": [{"location": "121.473667,31.230525"}]}


class AmapCacheTests(unittest.TestCase):
    def test_search_poi_with_raw_reuses_cached_mcp_result(self) -> None:
        fake_tool = FakeAmapMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        first, first_warning = service.search_poi_with_raw("景点", "北京")
        second, second_warning = service.search_poi_with_raw("景点", "北京")

        self.assertIsNone(first_warning)
        self.assertIsNone(second_warning)
        self.assertEqual("故宫", first[0].name)
        self.assertEqual("故宫", second[0].name)
        self.assertEqual(1, fake_tool.run_count)
        self.assertEqual("maps_text_search", fake_tool.calls[0]["tool_name"])

    def test_search_poi_cache_key_includes_arguments(self) -> None:
        fake_tool = FakeAmapMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        service.search_poi_with_raw("景点", "北京")
        service.search_poi_with_raw("酒店", "北京")

        self.assertEqual(2, fake_tool.run_count)

    def test_failed_mcp_call_is_not_cached(self) -> None:
        fake_tool = FlakyAmapMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        first, first_warning = service.search_poi_with_raw("景点", "北京")
        second, second_warning = service.search_poi_with_raw("景点", "北京")

        self.assertEqual([], first)
        self.assertIn("temporary mcp failure", first_warning or "")
        self.assertIsNone(second_warning)
        self.assertEqual("天坛", second[0].name)
        self.assertEqual(2, fake_tool.run_count)

    def test_timed_out_mcp_call_opens_tool_circuit_breaker(self) -> None:
        fake_tool = SlowAmapMcpTool()
        settings = SimpleNamespace(amap_mcp_timeout=0.01, amap_mcp_circuit_breaker_seconds=30.0)
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        with patch("app.services.amap_service.get_settings", return_value=settings):
            first = service.plan_route(
                origin_address="A",
                destination_address="B",
                origin_city="上海",
                destination_city="上海",
                route_type="transit",
            )
            second = service.plan_route(
                origin_address="A",
                destination_address="C",
                origin_city="上海",
                destination_city="上海",
                route_type="transit",
            )

        self.assertEqual(0, first["duration"])
        self.assertEqual(0, second["duration"])
        self.assertEqual(1, fake_tool.run_count)

    def test_weather_forecast_casts_are_parsed_from_mcp_text(self) -> None:
        fake_tool = WeatherForecastMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        weather = service.get_weather("上海")

        self.assertEqual(1, len(weather))
        self.assertEqual("2026-04-20", weather[0].date)
        self.assertEqual("晴", weather[0].day_weather)
        self.assertEqual(25, weather[0].day_temp)

    def test_hong_kong_weather_falls_back_to_adcode(self) -> None:
        fake_tool = HongKongWeatherAliasMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        weather = service.get_weather("香港")

        self.assertEqual(1, len(weather))
        self.assertEqual("多云", weather[0].day_weather)
        self.assertEqual(29, weather[0].day_temp)
        self.assertEqual(["香港", "香港特别行政区", "810000"], [call["arguments"]["city"] for call in fake_tool.calls])

    def test_plan_route_exposes_polyline_path(self) -> None:
        fake_tool = RoutePolylineMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        route = service.plan_route(
            origin_address="A",
            destination_address="B",
            origin_city="上海",
            destination_city="上海",
            route_type="walking",
        )

        self.assertEqual(15, route["duration"])
        self.assertEqual(12.0, route["distance"])
        self.assertEqual(3, len(route["path"]))
        self.assertEqual(121.49, route["path"][0]["longitude"])
        self.assertIn("121.510000,31.260000", route["polyline"])

    def test_geocode_extracts_location_from_geocodes_list(self) -> None:
        fake_tool = GeocodeListMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        location = service.geocode("深圳", city="深圳")

        self.assertIsNotNone(location)
        self.assertEqual(114.0579, location.longitude)
        self.assertEqual(22.5431, location.latitude)

    def test_geocode_extracts_location_from_mcp_return_list(self) -> None:
        fake_tool = GeocodeReturnMcpTool()
        with patch("app.services.amap_service.get_amap_mcp_tool", return_value=fake_tool):
            service = AmapService()

        location = service.geocode("上海", city="上海")

        self.assertIsNotNone(location)
        self.assertEqual(121.473667, location.longitude)
        self.assertEqual(31.230525, location.latitude)


if __name__ == "__main__":
    unittest.main()
