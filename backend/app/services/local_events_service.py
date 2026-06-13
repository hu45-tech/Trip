"""Local events service backed by PredictHQ."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable

import httpx

from ..config import get_settings
from ..models.schemas import Location
from .amap_service import get_amap_service

_local_events_service: "LocalEventsService | None" = None

CITY_CENTER_FALLBACKS: dict[str, Location] = {
    "北京": Location(longitude=116.4074, latitude=39.9042),
    "上海": Location(longitude=121.4737, latitude=31.2304),
    "广州": Location(longitude=113.2644, latitude=23.1291),
    "深圳": Location(longitude=114.0579, latitude=22.5431),
    "杭州": Location(longitude=120.1551, latitude=30.2741),
    "成都": Location(longitude=104.0665, latitude=30.5728),
    "武汉": Location(longitude=114.3054, latitude=30.5931),
    "西安": Location(longitude=108.9402, latitude=34.3416),
    "南京": Location(longitude=118.7969, latitude=32.0603),
    "重庆": Location(longitude=106.5516, latitude=29.5630),
}

CITY_CENTER_POI_KEYWORDS = ("市政府", "人民政府", "行政中心", "市中心")


class LocalEventsService:
    """Provide normalized local event candidates for optional discovery."""

    def __init__(
        self,
        *,
        amap_service: Any | None = None,
        http_client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._amap_service = amap_service
        self._http_client_factory = http_client_factory or httpx.Client

    def search_local_events(
        self,
        *,
        city: str,
        start_date: str,
        end_date: str,
        interest_keywords: list[str],
        daily_start_time: str | None = None,
        daily_end_time: str | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        token = str(getattr(settings, "predicthq_api_key", "") or "").strip()
        if not token:
            return _empty_result("PredictHQ API key is not configured.")

        location = self._geocode_city(city)
        if location is None:
            return _empty_result(f"Could not geocode city '{city}' for PredictHQ event search.")

        params = _build_predicthq_params(
            settings=settings,
            location=location,
            start_date=start_date,
            end_date=end_date,
        )
        url = f"{str(settings.predicthq_base_url).rstrip('/')}/v1/events/"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

        try:
            with self._http_client_factory(timeout=float(settings.predicthq_timeout)) as client:
                response = client.get(url, headers=headers, params=params)
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            return _empty_result(_predicthq_http_error_warning(status_code))
        except Exception as exc:
            return _empty_result(f"PredictHQ event search failed: {exc}")

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            return _empty_result("PredictHQ event search returned an invalid response shape.")

        items = [
            _normalize_predicthq_event(
                event,
                interest_keywords=interest_keywords,
                start_date=start_date,
                end_date=end_date,
                daily_start_time=daily_start_time,
                daily_end_time=daily_end_time,
            )
            for event in payload["results"]
            if isinstance(event, dict)
        ]
        normalized_items = [item for item in items if item is not None][: int(settings.predicthq_limit)]
        warning = None if normalized_items else "No PredictHQ local event candidates were returned."
        return {
            "items": normalized_items,
            "warning": warning,
            "meta": {
                "source": "predicthq",
                "count": len(normalized_items),
                "total_count": payload.get("count"),
                "overflow": payload.get("overflow"),
            },
        }

    def _geocode_city(self, city: str) -> Any | None:
        service = self._amap_service or get_amap_service()
        normalized_city = _normalize_city_name(city)
        for address in _city_geocode_candidates(city):
            location = service.geocode(address, city=normalized_city)
            if location is not None:
                return location
        fallback = _resolve_city_center_fallback(service, normalized_city)
        if fallback is not None:
            print(f"[LOCAL_EVENTS] using city center fallback for {city}", flush=True)
        return fallback


def get_local_events_service() -> LocalEventsService:
    """Return the LocalEventsService singleton."""
    global _local_events_service
    if _local_events_service is None:
        _local_events_service = LocalEventsService()
    return _local_events_service


def _empty_result(warning: str) -> dict[str, Any]:
    return {
        "items": [],
        "warning": warning,
        "meta": {"source": "predicthq", "count": 0},
    }


def _predicthq_http_error_warning(status_code: int | str) -> str:
    if status_code == 401:
        return "PredictHQ event search failed with HTTP 401: API key is invalid or unauthorized."
    if status_code == 402:
        return "PredictHQ event search failed with HTTP 402: account plan, quota, or billing does not allow this request."
    if status_code == 403:
        return "PredictHQ event search failed with HTTP 403: API key lacks permission for this request."
    return f"PredictHQ event search failed with HTTP {status_code}."


def _normalize_city_name(city: str) -> str:
    normalized = str(city or "").strip()
    return normalized[:-1] if normalized.endswith("市") and len(normalized) > 1 else normalized


def _city_geocode_candidates(city: str) -> list[str]:
    normalized = _normalize_city_name(city)
    candidates = [normalized, f"{normalized}市", f"{normalized}市中心"]
    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result


def _resolve_city_center_fallback(service: Any, normalized_city: str) -> Location | None:
    location = _search_city_center_poi_location(service, normalized_city)
    if location is not None:
        return location
    return CITY_CENTER_FALLBACKS.get(normalized_city)


def _search_city_center_poi_location(service: Any, normalized_city: str) -> Location | None:
    search_poi = getattr(service, "search_poi", None)
    if not callable(search_poi):
        return None

    for keyword in _city_center_poi_candidates(normalized_city):
        try:
            pois = search_poi(keyword, normalized_city, citylimit=True)
        except Exception as exc:
            print(f"[LOCAL_EVENTS] city center POI fallback failed for {normalized_city}: {exc}", flush=True)
            return None

        for poi in pois or []:
            location = _extract_poi_location(poi)
            if _is_usable_location(location):
                return location
    return None


def _city_center_poi_candidates(normalized_city: str) -> list[str]:
    candidates = [
        *[f"{normalized_city}{keyword}" for keyword in CITY_CENTER_POI_KEYWORDS],
        *CITY_CENTER_POI_KEYWORDS,
    ]
    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result


def _extract_poi_location(poi: Any) -> Location | None:
    location = getattr(poi, "location", None)
    if location is None and isinstance(poi, dict):
        location = poi.get("location")
    if isinstance(location, Location):
        return location
    if isinstance(location, dict):
        longitude = location.get("longitude") or location.get("lng") or location.get("lon")
        latitude = location.get("latitude") or location.get("lat")
        try:
            if longitude is not None and latitude is not None:
                return Location(longitude=float(longitude), latitude=float(latitude))
        except (TypeError, ValueError):
            return None
    return None


def _is_usable_location(location: Location | None) -> bool:
    if location is None:
        return False
    return not (float(location.longitude) == 0.0 and float(location.latitude) == 0.0)


def _build_predicthq_params(
    *,
    settings: Any,
    location: Any,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "active.gte": start_date,
        "active.lte": end_date,
        "within": _format_within(
            radius_km=float(settings.predicthq_radius_km),
            latitude=float(location.latitude),
            longitude=float(location.longitude),
        ),
        "limit": int(settings.predicthq_limit),
        "sort": "-rank,start",
    }
    categories = _parse_category_config(settings.predicthq_event_categories)
    if categories:
        params["category"] = ",".join(categories)
    return params


def _format_within(*, radius_km: float, latitude: float, longitude: float) -> str:
    radius_text = str(int(radius_km)) if radius_km.is_integer() else str(radius_km)
    return f"{radius_text}km@{latitude},{longitude}"


def _parse_category_config(value: Any) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, list):
        return [str(part).strip() for part in value if str(part).strip()]
    return []


def _normalize_predicthq_event(
    event: dict[str, Any],
    *,
    interest_keywords: list[str],
    start_date: str,
    end_date: str,
    daily_start_time: str | None,
    daily_end_time: str | None,
) -> dict[str, Any] | None:
    name = str(event.get("title") or event.get("name") or "").strip()
    if not name:
        return None

    category = str(event.get("category") or "local_event").strip() or "local_event"
    date_text = _date_from_datetime_text(_first_text(event, "start_local", "start"))
    time_window = _build_time_window(event)
    address = _extract_address(event)
    description = str(event.get("description") or "").strip()
    haystack = " ".join(
        [
            name,
            category,
            description,
            " ".join(str(label) for label in event.get("labels") or []),
            " ".join(str(label.get("label")) for label in event.get("phq_labels") or [] if isinstance(label, dict)),
        ]
    )
    interest_match_terms = _normalize_interest_match_terms(
        event.get("labels"),
        interest_keywords=interest_keywords,
        haystack=haystack,
    )
    conflict_status, conflict_reason = _evaluate_conflict(
        date_text=date_text,
        time_window=time_window,
        start_date=start_date,
        end_date=end_date,
        daily_start_time=daily_start_time,
        daily_end_time=daily_end_time,
    )
    location = _extract_location(event)
    return {
        "name": name,
        "category": category,
        "date": date_text,
        "time_window": time_window,
        "address": address,
        "description": description,
        "interest_match_terms": interest_match_terms,
        "conflict_status": conflict_status,
        "conflict_reason": conflict_reason,
        "source": "predicthq",
        "source_id": event.get("id"),
        "rank": event.get("rank"),
        "local_rank": event.get("local_rank"),
        "phq_attendance": event.get("phq_attendance"),
        "location": location,
        "raw_category": event.get("category"),
    }


def _first_text(data: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = data.get(key)
        if value:
            return str(value)
    return ""


def _date_from_datetime_text(value: str) -> str:
    parsed = _parse_datetime_text(value)
    return parsed.strftime("%Y-%m-%d") if parsed else ""


def _build_time_window(event: dict[str, Any]) -> str:
    start_text = _first_text(event, "start_local", "start")
    end_text = _first_text(event, "predicted_end_local", "end_local", "predicted_end", "end")
    start_clock = _clock_from_datetime_text(start_text)
    end_clock = _clock_from_datetime_text(end_text)
    if not start_clock or not end_clock:
        return ""
    if start_clock == end_clock:
        return ""
    return f"{start_clock}-{end_clock}"


def _clock_from_datetime_text(value: str) -> str:
    parsed = _parse_datetime_text(value)
    return parsed.strftime("%H:%M") if parsed else ""


def _parse_datetime_text(value: str) -> datetime | None:
    value = str(value or "").strip()
    if not value:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        try:
            return datetime.strptime(value[:10], "%Y-%m-%d")
        except ValueError:
            return None


def _extract_address(event: dict[str, Any]) -> str:
    geo = event.get("geo")
    if isinstance(geo, dict):
        address = geo.get("address")
        if isinstance(address, dict) and address.get("formatted_address"):
            return str(address["formatted_address"]).strip()
    for entity in event.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        if entity.get("type") == "venue":
            return str(entity.get("formatted_address") or entity.get("name") or "").strip()
    return ""


def _extract_location(event: dict[str, Any]) -> dict[str, float] | None:
    coordinates = None
    geo = event.get("geo")
    if isinstance(geo, dict):
        geometry = geo.get("geometry")
        if isinstance(geometry, dict):
            coordinates = geometry.get("coordinates")
    if coordinates is None:
        coordinates = event.get("location")
    if not isinstance(coordinates, list) or len(coordinates) < 2:
        return None
    try:
        longitude = float(coordinates[0])
        latitude = float(coordinates[1])
    except (TypeError, ValueError):
        return None
    return {"longitude": longitude, "latitude": latitude}


def _normalize_interest_match_terms(
    raw_terms: Any,
    *,
    interest_keywords: list[str],
    haystack: str,
) -> list[str]:
    if isinstance(raw_terms, list):
        terms = [str(term).strip() for term in raw_terms if str(term).strip()]
        matched_terms = [
            keyword
            for keyword in interest_keywords
            if any(keyword.lower() in term.lower() or term.lower() in keyword.lower() for term in terms)
        ]
        if matched_terms:
            return matched_terms
    if isinstance(raw_terms, str) and raw_terms.strip():
        terms = [part.strip() for part in re.split(r"[,/|，、]", raw_terms) if part.strip()]
        if terms:
            return terms

    lowered_haystack = haystack.lower()
    matched = [keyword for keyword in interest_keywords if keyword and keyword.lower() in lowered_haystack]
    return matched or list(interest_keywords[:2])


def _evaluate_conflict(
    *,
    date_text: str,
    time_window: str,
    start_date: str,
    end_date: str,
    daily_start_time: str | None,
    daily_end_time: str | None,
) -> tuple[str, str]:
    if not _is_date_in_range(date_text, start_date, end_date):
        return "conflicting", "Event date is outside the requested travel range."

    parsed_window = _parse_time_window(time_window)
    if not time_window.strip():
        return "unknown", "Event time window is missing."
    if parsed_window is None:
        return "unknown", "Event time window could not be parsed."

    daily_window = _parse_time_window(f"{daily_start_time}-{daily_end_time}") if daily_start_time and daily_end_time else None
    if daily_window is not None:
        event_start, event_end = parsed_window
        daily_start, daily_end = daily_window
        if event_start < daily_start or event_end > daily_end:
            return "conflicting", "Event time window falls outside the daily schedule."

    return "feasible", "No obvious schedule conflict was detected."


def _is_date_in_range(date_text: str, start_date: str, end_date: str) -> bool:
    try:
        target = datetime.strptime(date_text, "%Y-%m-%d").date()
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        end = datetime.strptime(end_date, "%Y-%m-%d").date()
    except ValueError:
        return False
    return start <= target <= end


def _parse_time_window(time_window: str) -> tuple[int, int] | None:
    match = re.search(r"(\d{1,2}:\d{2})\s*[-~至]\s*(\d{1,2}:\d{2})", time_window)
    if not match:
        return None

    start_minutes = _parse_clock_to_minutes(match.group(1))
    end_minutes = _parse_clock_to_minutes(match.group(2))
    if start_minutes is None or end_minutes is None or end_minutes < start_minutes:
        return None
    return start_minutes, end_minutes


def _parse_clock_to_minutes(clock_text: str) -> int | None:
    try:
        parsed = datetime.strptime(clock_text, "%H:%M")
    except ValueError:
        return None
    return parsed.hour * 60 + parsed.minute
