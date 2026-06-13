"""高德地图 MCP 服务封装。"""

from __future__ import annotations

import ast
import json
from queue import Empty, Queue
import re
from threading import RLock, Thread
import time
from typing import Any, Optional

from hello_agents.tools import MCPTool

from ..config import get_settings
from ..models.schemas import Location, POIInfo, WeatherInfo

_amap_mcp_tool: MCPTool | None = None
_amap_service: "AmapService | None" = None

AMAP_CACHE_TTL_SECONDS = {
    "maps_weather": 3600,
    "maps_text_search": 24 * 3600,
    "maps_geo": 24 * 3600,
    "maps_search_detail": 24 * 3600,
    "maps_direction_walking_by_address": 24 * 3600,
    "maps_direction_driving_by_address": 24 * 3600,
    "maps_direction_transit_integrated_by_address": 6 * 3600,
}

AMAP_WEATHER_CITY_ALIASES = {
    "香港": ["香港", "香港特别行政区", "810000"],
    "香港特别行政区": ["香港特别行政区", "香港", "810000"],
    "澳门": ["澳门", "澳门特别行政区", "820000"],
    "澳门特别行政区": ["澳门特别行政区", "澳门", "820000"],
    "台湾": ["台湾", "台湾省", "710000"],
    "台湾省": ["台湾省", "台湾", "710000"],
}


class AmapMcpTimeoutError(TimeoutError):
    """Raised when an AMap MCP tool call exceeds the configured timeout."""


class AmapMcpCircuitOpenError(RuntimeError):
    """Raised when a recently timed-out AMap MCP tool is cooling down."""


def get_amap_mcp_tool() -> MCPTool:
    """获取高德地图 MCPTool 单例。"""
    global _amap_mcp_tool

    if _amap_mcp_tool is not None:
        return _amap_mcp_tool

    settings = get_settings()
    if not settings.amap_api_key:
        raise ValueError("AMAP_API_KEY 未配置，请在 .env 中设置后重试")

    _amap_mcp_tool = MCPTool(
        name="amap",
        description="高德地图服务，支持 POI、路线和天气相关工具",
        server_command=["uvx", "amap-mcp-server"],
        env={"AMAP_MAPS_API_KEY": settings.amap_api_key},
        auto_expand=True,
    )
    print(f"[AMAP] MCP 初始化完成，可用工具数: {len(_amap_mcp_tool._available_tools)}")
    return _amap_mcp_tool


class AmapService:
    """高德地图服务封装。"""

    def __init__(self) -> None:
        self.mcp_tool = get_amap_mcp_tool()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._circuit_open_until: dict[str, float] = {}
        self._cache_lock = RLock()

    def _run_cached_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        cache_key = _build_amap_cache_key(tool_name, arguments)
        ttl = AMAP_CACHE_TTL_SECONDS.get(tool_name, 24 * 3600)
        now = time.monotonic()

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                expires_at, result = cached
                if expires_at > now:
                    print(f"[AMAP_CACHE] hit tool={tool_name}", flush=True)
                    return result
                self._cache.pop(cache_key, None)

            circuit_open_until = self._circuit_open_until.get(tool_name, 0.0)
            if circuit_open_until > now:
                remaining = circuit_open_until - now
                raise AmapMcpCircuitOpenError(
                    f"AMap MCP tool {tool_name} is cooling down for {remaining:.1f}s after a timeout"
                )

        print(f"[AMAP_CACHE] miss tool={tool_name}", flush=True)
        result = self._run_mcp_tool_with_timeout(tool_name, arguments)

        with self._cache_lock:
            self._cache[cache_key] = (time.monotonic() + ttl, result)
            self._circuit_open_until.pop(tool_name, None)
        return result

    def _run_mcp_tool_with_timeout(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        settings = get_settings()
        timeout = max(float(getattr(settings, "amap_mcp_timeout", 15.0) or 15.0), 0.1)
        cooldown = max(
            float(getattr(settings, "amap_mcp_circuit_breaker_seconds", 60.0) or 60.0),
            timeout,
        )
        payload = {
            "action": "call_tool",
            "tool_name": tool_name,
            "arguments": arguments,
        }
        result_queue: Queue[tuple[str, Any]] = Queue(maxsize=1)

        def run_tool() -> None:
            try:
                result_queue.put(("ok", self.mcp_tool.run(payload)))
            except Exception as exc:
                result_queue.put(("error", exc))

        started_at = time.monotonic()
        worker = Thread(target=run_tool, name=f"amap-mcp-{tool_name}", daemon=True)
        worker.start()
        try:
            status, value = result_queue.get(timeout=timeout)
        except Empty as exc:
            elapsed_ms = (time.monotonic() - started_at) * 1000
            with self._cache_lock:
                self._circuit_open_until[tool_name] = time.monotonic() + cooldown
            message = f"AMap MCP tool {tool_name} timed out after {timeout:.1f}s"
            print(
                f"[AMAP_TIMEOUT] tool={tool_name} elapsed_ms={elapsed_ms:.1f} "
                f"cooldown_s={cooldown:.1f}",
                flush=True,
            )
            raise AmapMcpTimeoutError(message) from exc

        if status == "error":
            raise value
        return value

    def search_poi(self, keywords: str, city: str, citylimit: bool = True) -> list[POIInfo]:
        try:
            result = self._run_cached_tool(
                "maps_text_search",
                {"keywords": keywords, "city": city, "citylimit": str(citylimit).lower()},
            )
            payload = _normalize_mcp_result(result)
            pois = _extract_poi_list(payload)
            return pois
        except Exception as exc:
            print(f"[AMAP] POI 搜索失败: {exc}")
            return []

    def search_poi_with_raw(self, keywords: str, city: str, citylimit: bool = True) -> tuple[list[POIInfo], str | None]:
        try:
            result = self._run_cached_tool(
                "maps_text_search",
                {"keywords": keywords, "city": city, "citylimit": str(citylimit).lower()},
            )
            raw_text = str(result)
            payload = _normalize_mcp_result(result)
            raw_pois = _extract_raw_poi_items(payload)
            pois = _extract_poi_list(payload)
            if pois:
                return pois, None
            if payload:
                return [], (
                    f"AMap returned {len(raw_pois)} raw POIs but 0 parsed POIs for keyword '{keywords}'. "
                    f"First raw POI: {_truncate_raw_result(raw_pois[0] if raw_pois else raw_text)}"
                )
            return [], f"AMap MCP returned unparseable result for keyword '{keywords}': {_truncate_raw_result(raw_text)}"
        except Exception as exc:
            print(f"[AMAP] POI search failed: {exc}")
            return [], f"AMap POI search failed for keyword '{keywords}': {exc}"

    def get_weather(self, city: str) -> list[WeatherInfo]:
        for weather_city in _weather_city_candidates(city):
            try:
                result = self._run_cached_tool("maps_weather", {"city": weather_city})
                payload = _normalize_mcp_result(result)
                weather = _extract_weather_list(payload)
                if weather:
                    if weather_city != city:
                        print(f"[AMAP] weather fallback city={city} resolved_by={weather_city}", flush=True)
                    return weather
            except Exception as exc:
                print(f"[AMAP] 天气查询失败: {exc}")
        return []

    def plan_route(
        self,
        origin_address: str,
        destination_address: str,
        origin_city: Optional[str] = None,
        destination_city: Optional[str] = None,
        route_type: str = "walking",
    ) -> dict[str, Any]:
        """
        规划路线。

        返回字段兼容 RouteInfo:
        - distance: km
        - duration: 分钟
        - route_type
        - description
        """
        tool_map = {
            "walking": "maps_direction_walking_by_address",
            "driving": "maps_direction_driving_by_address",
            "transit": "maps_direction_transit_integrated_by_address",
        }
        tool_name = tool_map.get(route_type, "maps_direction_walking_by_address")
        arguments: dict[str, Any] = {
            "origin_address": origin_address,
            "destination_address": destination_address,
        }
        if origin_city:
            arguments["origin_city"] = origin_city
        if destination_city:
            arguments["destination_city"] = destination_city

        try:
            result = self._run_cached_tool(tool_name, arguments)

            raw_text = str(result)
            payload = _normalize_mcp_result(result)
            duration_minutes = _extract_duration_minutes(payload, raw_text)
            distance_km = _extract_distance_km(payload, raw_text)
            polyline, path = _extract_route_path(payload)
            return {
                "distance": distance_km,
                "duration": duration_minutes,
                "route_type": route_type,
                "description": f"{route_type} route from {origin_address} to {destination_address}",
                "path": [point.model_dump(mode="json") for point in path],
                "polyline": polyline,
                "raw": payload if payload else raw_text,
            }
        except Exception as exc:
            print(f"[AMAP] 路线规划失败: {exc}")
            return {
                "distance": 0.0,
                "duration": 0,
                "route_type": route_type,
                "description": "route unavailable",
            }

    def geocode(self, address: str, city: Optional[str] = None) -> Optional[Location]:
        try:
            arguments: dict[str, Any] = {"address": address}
            if city:
                arguments["city"] = city
            result = self._run_cached_tool("maps_geo", arguments)
            payload = _normalize_mcp_result(result)
            return _extract_location(payload)
        except Exception as exc:
            print(f"[AMAP] 地理编码失败: {exc}")
            return None

    def get_poi_detail(self, poi_id: str) -> dict[str, Any]:
        try:
            result = self._run_cached_tool("maps_search_detail", {"id": poi_id})
            payload = _normalize_mcp_result(result)
            return payload if payload else {"raw": str(result)}
        except Exception as exc:
            print(f"[AMAP] POI 详情查询失败: {exc}")
            return {}


def get_amap_service() -> AmapService:
    """获取 AmapService 单例。"""
    global _amap_service
    if _amap_service is None:
        _amap_service = AmapService()
    return _amap_service


def _build_amap_cache_key(tool_name: str, arguments: dict[str, Any]) -> str:
    return json.dumps(
        {"tool_name": tool_name, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _weather_city_candidates(city: str) -> list[str]:
    normalized = str(city or "").strip()
    if not normalized:
        return []
    base = normalized[:-1] if normalized.endswith("市") and len(normalized) > 1 else normalized
    candidates = AMAP_WEATHER_CITY_ALIASES.get(normalized) or AMAP_WEATHER_CITY_ALIASES.get(base) or [normalized]
    result: list[str] = []
    seen: set[str] = set()
    for candidate in [*candidates, normalized, base]:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result


def _normalize_mcp_result(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        for item in result:
            if isinstance(item, dict):
                parsed = _normalize_mcp_result(item)
                if parsed:
                    return parsed
            text = getattr(item, "text", None)
            if text:
                parsed = _normalize_mcp_result(text)
                if parsed:
                    return parsed
        return {"data": result}

    raw = str(result)
    stripped = raw.strip()
    if stripped.startswith(("{", "[")):
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                return data
            if isinstance(data, list):
                return {"data": data}
        except Exception:
            pass

    text_match = re.search(r"text=(?P<value>(?:'[^']*')|(?:\"[^\"]*\"))", raw, re.DOTALL)
    if text_match:
        try:
            text_value = ast.literal_eval(text_match.group("value"))
            parsed = _normalize_mcp_result(text_value)
            if parsed:
                return parsed
        except Exception:
            pass

    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if json_match:
        candidate = json_match.group()
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
            if isinstance(data, list):
                return {"data": data}
        except Exception:
            pass
        try:
            unescaped = ast.literal_eval(f'"{candidate}"')
            data = json.loads(unescaped)
            if isinstance(data, dict):
                return data
            if isinstance(data, list):
                return {"data": data}
        except Exception:
            pass
    return {}


def _truncate_raw_result(raw_text: str, limit: int = 500) -> str:
    text = " ".join(str(raw_text or "").split())
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _extract_raw_poi_items(payload: dict[str, Any]) -> list[Any]:
    return _find_first_list(payload, {"pois", "data", "results"}) or []


def _extract_poi_list(payload: dict[str, Any]) -> list[POIInfo]:
    items = _extract_raw_poi_items(payload)
    pois: list[POIInfo] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        location = _extract_location(item) or Location(longitude=0.0, latitude=0.0)
        try:
            pois.append(
                POIInfo(
                    id=str(item.get("id") or item.get("poi_id") or ""),
                    name=name,
                    type=str(item.get("type") or ""),
                    address=str(item.get("address") or ""),
                    location=location,
                    tel=str(item.get("tel") or "") or None,
                )
            )
        except Exception:
            continue
    return pois


def _extract_weather_list(payload: dict[str, Any]) -> list[WeatherInfo]:
    items = _find_first_list(payload, {"forecasts", "lives", "data", "results"}) or []
    expanded_items: list[Any] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("casts"), list):
            expanded_items.extend(item["casts"])
        else:
            expanded_items.append(item)
    weather_list: list[WeatherInfo] = []
    for item in expanded_items:
        if not isinstance(item, dict):
            continue
        try:
            day_weather = item.get("dayweather") or item.get("day_weather") or item.get("weather") or ""
            day_temp = item.get("daytemp") or item.get("day_temp") or item.get("temperature") or 0
            weather_list.append(
                WeatherInfo(
                    date=str(item.get("date") or str(item.get("reporttime") or "")[:10]),
                    day_weather=str(day_weather),
                    night_weather=str(item.get("nightweather") or item.get("night_weather") or day_weather),
                    day_temp=day_temp,
                    night_temp=item.get("nighttemp") or item.get("night_temp") or day_temp,
                    wind_direction=str(item.get("daywind") or item.get("wind_direction") or item.get("winddirection") or ""),
                    wind_power=str(item.get("daypower") or item.get("wind_power") or item.get("windpower") or ""),
                )
            )
        except Exception:
            continue
    return weather_list


def _extract_location(payload: dict[str, Any]) -> Optional[Location]:
    for key in ("geocodes", "pois", "data", "results", "return"):
        nested_items = payload.get(key)
        if not isinstance(nested_items, list):
            continue
        for item in nested_items:
            if not isinstance(item, dict):
                continue
            nested_location = _extract_location(item)
            if nested_location is not None:
                return nested_location

    location = payload.get("location")
    if isinstance(location, str) and "," in location:
        lng_text, lat_text = re.split(r"\s*,\s*", location.strip(), maxsplit=1)
        try:
            return Location(longitude=float(lng_text), latitude=float(lat_text))
        except (TypeError, ValueError):
            return None

    if isinstance(location, dict):
        lng = location.get("longitude") or location.get("lng") or location.get("lon") or location.get("x")
        lat = location.get("latitude") or location.get("lat") or location.get("y")
        try:
            if lng is not None and lat is not None:
                return Location(longitude=float(lng), latitude=float(lat))
        except (TypeError, ValueError):
            return None

    lng = (
        payload.get("longitude")
        or payload.get("lng")
        or payload.get("lon")
        or payload.get("x")
        or payload.get("entr_location")
    )
    lat = payload.get("latitude") or payload.get("lat") or payload.get("y")
    if isinstance(lng, str) and "," in lng and lat is None:
        return _extract_location({"location": lng})
    try:
        if lng is not None and lat is not None:
            return Location(longitude=float(lng), latitude=float(lat))
    except (TypeError, ValueError):
        return None
    return None


def _extract_duration_minutes(payload: dict[str, Any], raw_text: str) -> int:
    value = _find_first_numeric_by_keys(payload, {"duration", "duration_sec", "duration_seconds", "time", "耗时"})
    if value is None:
        value = _extract_number_from_text(raw_text, [r"duration[\"']?\s*[:=]\s*(\d+)", r"耗时[^\d]*(\d+)"])
    if value is None:
        return 0
    if value >= 300:
        return max(1, int(round(value / 60)))
    return int(round(value))


def _extract_distance_km(payload: dict[str, Any], raw_text: str) -> float:
    value = _find_first_numeric_by_keys(payload, {"distance", "distance_m", "distance_meter", "距离"})
    if value is None:
        value = _extract_number_from_text(raw_text, [r"distance[\"']?\s*[:=]\s*(\d+)", r"距离[^\d]*(\d+)"])
    if value is None:
        return 0.0
    if value > 50:
        return round(float(value) / 1000.0, 2)
    return round(float(value), 2)


def _extract_route_path(payload: dict[str, Any]) -> tuple[str | None, list[Location]]:
    polylines = _find_values_by_key(payload, "polyline")
    raw_parts: list[str] = []
    points: list[Location] = []
    for value in polylines:
        if isinstance(value, list):
            value = ";".join(str(item) for item in value)
        text = str(value or "").strip()
        if not text:
            continue
        raw_parts.append(text)
        for pair in text.split(";"):
            if "," not in pair:
                continue
            lng_text, lat_text = re.split(r"\s*,\s*", pair.strip(), maxsplit=1)
            try:
                point = Location(longitude=float(lng_text), latitude=float(lat_text))
            except (TypeError, ValueError):
                continue
            if not points or points[-1] != point:
                points.append(point)
    return (";".join(raw_parts) if raw_parts else None, points)


def _find_values_by_key(data: Any, candidate_key: str) -> list[Any]:
    values: list[Any] = []
    lowered = candidate_key.lower()
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).lower() == lowered:
                values.append(value)
            values.extend(_find_values_by_key(value, candidate_key))
    elif isinstance(data, list):
        for item in data:
            values.extend(_find_values_by_key(item, candidate_key))
    return values


def _find_first_list(data: Any, candidate_keys: set[str]) -> list[Any] | None:
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).lower() in {item.lower() for item in candidate_keys} and isinstance(value, list):
                return value
            nested = _find_first_list(value, candidate_keys)
            if nested is not None:
                return nested
    elif isinstance(data, list):
        for item in data:
            nested = _find_first_list(item, candidate_keys)
            if nested is not None:
                return nested
    return None


def _find_first_numeric_by_keys(data: Any, candidate_keys: set[str]) -> float | None:
    lowered = {item.lower() for item in candidate_keys}
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).lower() in lowered:
                numeric = _to_float(value)
                if numeric is not None:
                    return numeric
            nested = _find_first_numeric_by_keys(value, candidate_keys)
            if nested is not None:
                return nested
    elif isinstance(data, list):
        for item in data:
            nested = _find_first_numeric_by_keys(item, candidate_keys)
            if nested is not None:
                return nested
    return None


def _extract_number_from_text(raw_text: str, patterns: list[str]) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, raw_text, re.IGNORECASE)
        if not match:
            continue
        numeric = _to_float(match.group(1))
        if numeric is not None:
            return numeric
    return None


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
