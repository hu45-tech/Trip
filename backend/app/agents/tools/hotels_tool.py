"""Tool wrapper for real hotel candidate lookup."""

from __future__ import annotations

import math
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from ...services.amap_service import get_amap_service


class SearchHotelsInput(BaseModel):
    """Schema for search_hotels_tool."""

    city: str = Field(..., description="Target city")
    accommodation: str | None = Field(default=None, description="Accommodation preference")
    intent_profile: dict[str, Any] | None = Field(default=None, description="Derived travel intent profile")

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("city must not be empty")
        return value


def _model_to_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json")
    if isinstance(item, dict):
        return item
    return dict(item)


def _hotel_price_estimate(intent_profile: dict[str, Any]) -> tuple[int, int, str]:
    floor = str(intent_profile.get("hotel_quality_floor") or "economy")
    party_type = str(intent_profile.get("party_type") or "unknown")
    party_size = max(1, int(intent_profile.get("party_size") or 1))
    capacity = 3 if floor == "family_friendly_comfort" or party_type == "family" else 2
    room_count = max(1, math.ceil(party_size / capacity))
    per_room = {
        "hostel_ok": 140,
        "economy": 280,
        "comfort": 480,
        "family_friendly_comfort": 620,
        "premium": 1000,
    }.get(floor, 320)
    total = per_room * room_count
    return total, room_count, f"estimated {room_count} room(s) at {per_room} CNY/night"


def _is_allowed_for_intent(item: dict[str, Any], intent_profile: dict[str, Any]) -> bool:
    floor = str(intent_profile.get("hotel_quality_floor") or "")
    party_type = str(intent_profile.get("party_type") or "")
    if floor not in {"family_friendly_comfort", "comfort", "premium"} and party_type != "family":
        return True
    text = f"{item.get('name', '')} {item.get('type', '')}".lower()
    excluded = ("\u9752\u65c5", "\u9752\u5e74\u65c5\u820d", "\u9752\u5e74\u65c5\u9986", "\u80cc\u5305\u5ba2", "\u5ba2\u6808", "hostel")
    return not any(keyword in text for keyword in excluded)


def _normalize_hotel_item(
    item: dict[str, Any],
    accommodation: str | None,
    intent_profile: dict[str, Any],
) -> dict[str, Any] | None:
    name = str(item.get("name") or "").strip()
    if not name or not _is_allowed_for_intent(item, intent_profile):
        return None
    estimated_cost, room_count, pricing_basis = _hotel_price_estimate(intent_profile)
    source_cost = item.get("estimated_cost")
    if source_cost not in (None, "", 0, "0"):
        try:
            estimated_cost = int(float(source_cost))
            pricing_basis = "provider estimate for party stay"
        except (TypeError, ValueError):
            pass
    return {
        "name": name,
        "address": item.get("address", ""),
        "location": item.get("location"),
        "price_range": item.get("price_range", ""),
        "rating": item.get("rating", ""),
        "distance": item.get("distance", ""),
        "type": item.get("type") or "hotel",
        "estimated_cost": estimated_cost,
        "room_count": room_count,
        "pricing_basis": pricing_basis,
        "poi_id": item.get("id", ""),
    }


def _render_hotels_text(city: str, items: list[dict[str, Any]], warning: str | None) -> str:
    if not items:
        base = f"No real hotel candidates were returned for {city}."
        return f"{base} Warning: {warning}" if warning else base

    lines = [f"Found {len(items)} real hotel candidates for {city}."]
    for index, item in enumerate(items, start=1):
        lines.append(
            f"{index}. {item.get('name', 'unknown')} | {item.get('type', 'hotel')} | "
            f"{item.get('address', '')} | rating: {item.get('rating', '')}"
        )
    if warning:
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def _build_hotel_search_keywords(
    city: str,
    accommodation: str | None,
    intent_profile: dict[str, Any] | None = None,
) -> list[str]:
    """Convert lodging preference and travel intent into concrete AMap POI search terms."""

    text = str(accommodation or "").strip().lower()
    profile = intent_profile if isinstance(intent_profile, dict) else {}
    party_type = str(profile.get("party_type") or "")
    budget_posture = str(profile.get("budget_posture") or "")
    hotel_floor = str(profile.get("hotel_quality_floor") or "")

    generic_terms = ["\u9152\u5e97", "\u5bbe\u9986", "\u4f4f\u5bbf", f"{city} \u9152\u5e97"]
    terms = list(generic_terms)
    explicit_hostel = any(keyword in text for keyword in ("\u9752\u65c5", "\u9752\u5e74\u65c5\u820d", "hostel"))
    no_stay = hotel_floor == "none" or any(keyword in text for keyword in ("\u5f53\u5929\u5f80\u8fd4", "\u4e0d\u4f4f\u5bbf", "no stay"))

    if no_stay:
        terms = ["\u4f4f\u5bbf", "\u9152\u5e97"]
    elif hotel_floor == "hostel_ok" or explicit_hostel:
        terms = ["\u9752\u65c5", "\u9752\u5e74\u65c5\u820d", "\u5ba2\u6808", "\u7ecf\u6d4e\u9152\u5e97", f"{city} \u9752\u65c5"]
    elif hotel_floor == "family_friendly_comfort" or party_type == "family":
        terms = ["\u4eb2\u5b50\u9152\u5e97", "\u5bb6\u5ead\u623f\u9152\u5e97", "\u513f\u7ae5\u53cb\u597d\u9152\u5e97", "\u8212\u9002\u578b\u9152\u5e97", *generic_terms]
    elif hotel_floor == "premium" or budget_posture == "premium":
        terms = ["\u9ad8\u7aef\u9152\u5e97", "\u4e94\u661f\u7ea7\u9152\u5e97", "\u5ea6\u5047\u9152\u5e97", *generic_terms]
    elif hotel_floor == "comfort" or budget_posture == "comfortable":
        terms = ["\u8212\u9002\u578b\u9152\u5e97", "\u5546\u52a1\u9152\u5e97", "\u4e2d\u6863\u9152\u5e97", *generic_terms]
    elif any(keyword in text for keyword in ("\u6c11\u5bbf", "\u5ba2\u6808", "\u516c\u5bd3")):
        terms = ["\u6c11\u5bbf", "\u5ba2\u6808", "\u9152\u5e97\u5f0f\u516c\u5bd3", "\u4f4f\u5bbf", f"{city} \u6c11\u5bbf"]
    elif hotel_floor == "economy" or budget_posture == "tight" or any(keyword in text for keyword in ("\u7ecf\u6d4e", "\u5feb\u6377", "\u4fbf\u5b9c", "\u9884\u7b97", "budget")):
        terms = ["\u5feb\u6377\u9152\u5e97", "\u8fde\u9501\u9152\u5e97", "\u7ecf\u6d4e\u9152\u5e97", *generic_terms]

    result: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if not term or term in seen:
            continue
        seen.add(term)
        result.append(term)
        if len(result) >= 6:
            break
    return result


def _search_poi_with_warning(service: Any, keyword: str, city: str) -> tuple[list[Any], str | None]:
    if hasattr(service, "search_poi_with_raw"):
        return service.search_poi_with_raw(keyword, city, citylimit=True)
    return service.search_poi(keyword, city, citylimit=True), None


@tool("search_hotels_tool", args_schema=SearchHotelsInput)
def search_hotels_tool(
    city: str,
    accommodation: str | None = None,
    intent_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Use this tool to query real hotel candidates for the target city."""

    warning = None
    search_keywords = _build_hotel_search_keywords(city, accommodation, intent_profile)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    warnings: list[str] = []
    try:
        service = get_amap_service()
        for keyword in search_keywords:
            pois, query_warning = _search_poi_with_warning(service, keyword, city)
            if query_warning:
                warnings.append(query_warning)
            for poi in pois:
                normalized = _normalize_hotel_item(_model_to_dict(poi), accommodation, intent_profile or {})
                if normalized is None:
                    continue
                dedupe_key = str(normalized.get("poi_id") or normalized.get("name") or "")
                if not dedupe_key or dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                items.append(normalized)
                if len(items) >= 5:
                    break
            if len(items) >= 5:
                break
    except Exception as exc:
        items = []
        warning = f"AMap hotel search failed: {exc}"

    if not items and warning is None:
        warning = " | ".join(warnings) if warnings else "AMap returned no hotel candidates."

    return {
        "text": _render_hotels_text(city, items, warning),
        "items": items,
        "warning": warning,
        "meta": {
            "source": "amap",
            "accommodation": accommodation,
            "intent_profile": intent_profile or {},
            "search_keywords": search_keywords,
        },
    }
