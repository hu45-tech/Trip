"""Tool wrapper for real restaurant candidate lookup."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from ...services.amap_service import get_amap_service


class SearchRestaurantsInput(BaseModel):
    """Schema for search_restaurants_tool."""

    city: str = Field(..., description="Target city")
    party_size: int = Field(default=1, ge=1, le=20)
    intent_profile: dict[str, Any] | None = Field(default=None)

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


def _per_person_estimate(intent_profile: dict[str, Any]) -> int:
    dining = str(intent_profile.get("dining_preference") or "unknown")
    return {
        "budget": 40,
        "local": 65,
        "comfort": 110,
        "family_friendly": 80,
        "unknown": 60,
    }.get(dining, 60)


def _search_keywords(city: str, intent_profile: dict[str, Any]) -> list[str]:
    dining = str(intent_profile.get("dining_preference") or "unknown")
    party_type = str(intent_profile.get("party_type") or "unknown")
    preferred: list[str] = []
    if party_type == "family" or dining == "family_friendly":
        preferred.extend(["亲子餐厅", "家庭餐厅", "商场餐厅"])
    if dining == "local":
        preferred.extend(["本地特色餐厅", "老字号餐厅", "特色小吃"])
    elif dining == "comfort":
        preferred.extend(["高评分餐厅", "环境好的餐厅"])
    elif dining == "budget":
        preferred.extend(["平价餐厅", "特色小吃"])
    preferred.extend(["早餐店", "餐厅", f"{city} 特色餐厅"])

    result: list[str] = []
    for keyword in preferred:
        if keyword and keyword not in result:
            result.append(keyword)
    return result[:7]


def _normalize_restaurant(
    item: dict[str, Any],
    *,
    party_size: int,
    intent_profile: dict[str, Any],
) -> dict[str, Any] | None:
    name = str(item.get("name") or "").strip()
    if not name:
        return None
    per_person = _per_person_estimate(intent_profile)
    return {
        "name": name,
        "address": str(item.get("address") or ""),
        "location": item.get("location"),
        "category": str(item.get("type") or "餐饮服务"),
        "tel": item.get("tel"),
        "poi_id": str(item.get("id") or ""),
        "per_person_estimate": per_person,
        "estimated_cost": per_person * party_size,
        "party_size": party_size,
        "pricing_basis": f"AMap POI verified; estimated at {per_person} CNY/person for {party_size} people",
    }


@tool("search_restaurants_tool", args_schema=SearchRestaurantsInput)
def search_restaurants_tool(
    city: str,
    party_size: int = 1,
    intent_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Query real restaurant POIs and attach transparent party-level cost estimates."""

    profile = intent_profile if isinstance(intent_profile, dict) else {}
    keywords = _search_keywords(city, profile)
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen: set[str] = set()
    try:
        service = get_amap_service()
        for keyword in keywords:
            if hasattr(service, "search_poi_with_raw"):
                pois, warning = service.search_poi_with_raw(keyword, city, citylimit=True)
            else:
                pois, warning = service.search_poi(keyword, city, citylimit=True), None
            if warning:
                warnings.append(warning)
            for poi in pois:
                normalized = _normalize_restaurant(
                    _model_to_dict(poi),
                    party_size=party_size,
                    intent_profile=profile,
                )
                if normalized is None:
                    continue
                key = str(normalized.get("poi_id") or normalized["name"])
                if key in seen:
                    continue
                seen.add(key)
                items.append(normalized)
                if len(items) >= 12:
                    break
            if len(items) >= 12:
                break
    except Exception as exc:
        warnings.append(f"AMap restaurant search failed: {exc}")

    warning = " | ".join(warnings) if not items and warnings else None
    text = (
        f"Found {len(items)} real restaurant candidates for {city}."
        if items
        else f"No real restaurant candidates were returned for {city}."
    )
    return {
        "text": text,
        "items": items,
        "warning": warning,
        "meta": {
            "source": "amap",
            "party_size": party_size,
            "intent_profile": profile,
            "search_keywords": keywords,
            "pricing": "estimated_party_total",
        },
    }
