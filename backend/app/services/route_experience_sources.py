from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from .wikivoyage_dump_index_service import (
    DEFAULT_WIKIVOYAGE_ROUTE_INDEX_PATH,
    load_wikivoyage_route_index_cards,
)


class RouteExperienceSourceProvider(Protocol):
    """Provider interface for external route experience sources."""

    source_name: str

    def retrieve(self, decision_point: dict[str, Any], *, limit: int = 3) -> list[dict[str, Any]]:
        """Return normalized Route Experience Card candidates."""


class WikivoyageSeedRouteExperienceProvider:
    """Wikivoyage v1 provider backed by a local offline light index."""

    source_name = "wikivoyage"

    def __init__(self, index_path: str | Path | None = None) -> None:
        self.index_path = Path(index_path) if index_path else DEFAULT_WIKIVOYAGE_ROUTE_INDEX_PATH

    def retrieve(self, decision_point: dict[str, Any], *, limit: int = 3) -> list[dict[str, Any]]:
        city = _normalize_city(decision_point.get("city"))
        indexed_cards = load_wikivoyage_route_index_cards(self.index_path)
        source_cards = indexed_cards or WIKIVOYAGE_ROUTE_EXPERIENCE_SEEDS
        candidates = [
            dict(card)
            for card in source_cards
            if city in {_normalize_city(alias) for alias in card.get("city_aliases", [])}
        ]
        candidates.sort(key=lambda card: _score_seed_card(card, decision_point), reverse=True)
        return [
            _strip_seed_only_fields(card)
            for card in candidates[:limit]
            if _score_seed_card(card, decision_point) > 0
        ]


class BlogGuideRouteExperienceProvider:
    """Reserved provider for future blog / guide article ingestion."""

    source_name = "blog_guide"

    def retrieve(self, decision_point: dict[str, Any], *, limit: int = 3) -> list[dict[str, Any]]:
        del decision_point, limit
        return []


WIKIVOYAGE_ROUTE_EXPERIENCE_SEEDS: list[dict[str, Any]] = [
    {
        "card_id": "wikivoyage:hong-kong:central-peak-tsim-sha-tsui",
        "city": "香港",
        "city_aliases": ["香港", "Hong Kong", "hong kong", "HK"],
        "scenario": "route_sequence_check",
        "route_pattern": "Central -> Victoria Peak -> Star Ferry -> Tsim Sha Tsui",
        "route_type": "transit",
        "pace_tags": ["normal", "iconic_route"],
        "weather_tags": ["sunny", "cloudy"],
        "claim": (
            "Central, Victoria Peak, Star Ferry, and Tsim Sha Tsui can form an iconic Hong Kong day, "
            "but Peak access and waterfront timing should leave buffer around late afternoon."
        ),
        "risk_signals": ["peak_queue", "evening_transit_buffer"],
        "positive_signals": ["iconic_sequence", "harbour_crossing", "same_day_feasible"],
        "counterexample": None,
        "source_quality": "wikivoyage_city_guide",
        "source": "wikivoyage",
        "source_url": "https://en.wikivoyage.org/wiki/Hong_Kong",
        "support_count": 2,
        "confidence": 0.78,
    },
    {
        "card_id": "wikivoyage:hong-kong:kowloon-waterfront",
        "city": "香港",
        "city_aliases": ["香港", "Hong Kong", "hong kong", "HK"],
        "scenario": "same_area_day_check",
        "route_pattern": "Star Ferry Terminal -> Tsim Sha Tsui Waterfront -> Kowloon evening",
        "route_type": "walking",
        "pace_tags": ["low_walking", "normal"],
        "weather_tags": ["sunny", "cloudy"],
        "claim": (
            "Tsim Sha Tsui waterfront and nearby Kowloon stops are good same-area candidates; "
            "keep the day compact if the user wants lower walking."
        ),
        "risk_signals": ["waterfront_crowds"],
        "positive_signals": ["same_area", "waterfront_views", "low_transfer"],
        "counterexample": None,
        "source_quality": "wikivoyage_district_guide",
        "source": "wikivoyage",
        "source_url": "https://en.wikivoyage.org/wiki/Hong_Kong/Kowloon",
        "support_count": 1,
        "confidence": 0.76,
    },
    {
        "card_id": "wikivoyage:shanghai:old-city-bund-pudong",
        "city": "上海",
        "city_aliases": ["上海", "Shanghai", "shanghai"],
        "scenario": "route_sequence_check",
        "route_pattern": "Yu Garden -> Old City -> The Bund -> Pudong / Lujiazui",
        "route_type": "transit",
        "pace_tags": ["normal", "classic_route"],
        "weather_tags": ["sunny", "cloudy", "rain"],
        "claim": (
            "Yu Garden / Old City, the Bund, and Pudong work as a classic Shanghai route; "
            "cross-river movement should use metro or ferry rather than assuming a walkable crossing."
        ),
        "risk_signals": ["cross_river_transfer", "bund_crowds"],
        "positive_signals": ["classic_sequence", "same_core_area", "metro_or_ferry_available"],
        "counterexample": None,
        "source_quality": "wikivoyage_city_guide",
        "source": "wikivoyage",
        "source_url": "https://en.wikivoyage.org/wiki/Shanghai",
        "support_count": 3,
        "confidence": 0.78,
    },
    {
        "card_id": "wikivoyage:shanghai:pudong-cross-river",
        "city": "上海",
        "city_aliases": ["上海", "Shanghai", "shanghai"],
        "scenario": "fatigue_check",
        "route_pattern": "The Bund -> Pudong / Lujiazui",
        "route_type": "transit",
        "pace_tags": ["normal", "low_walking"],
        "weather_tags": ["rain", "sunny", "cloudy"],
        "claim": (
            "Bund to Pudong is visually close but needs a transport crossing; keep transfer time explicit, "
            "especially for relaxed or low-walking trips."
        ),
        "risk_signals": ["not_pedestrian_crossing", "transfer_time"],
        "positive_signals": ["metro_available", "ferry_available"],
        "counterexample": "Do not schedule it as a casual walk across the river.",
        "source_quality": "wikivoyage_district_guide",
        "source": "wikivoyage",
        "source_url": "https://en.wikivoyage.org/wiki/Shanghai/Pudong",
        "support_count": 1,
        "confidence": 0.76,
    },
    {
        "card_id": "wikivoyage:shenzhen:nanshan-oct-shekou",
        "city": "深圳",
        "city_aliases": ["深圳", "Shenzhen", "shenzhen"],
        "scenario": "same_area_day_check",
        "route_pattern": "OCT-LOFT -> OCT / Nanshan culture stops -> Shekou Sea World",
        "route_type": "transit",
        "pace_tags": ["normal", "culture_design"],
        "weather_tags": ["sunny", "cloudy", "rain"],
        "claim": (
            "Nanshan clusters OCT-LOFT, design / culture stops, and Shekou; it is a strong same-day area "
            "when the plan avoids bouncing back to Luohu or Futian too often."
        ),
        "risk_signals": ["cross_district_bounce"],
        "positive_signals": ["same_area", "design_culture_cluster", "metro_connected"],
        "counterexample": None,
        "source_quality": "wikivoyage_district_guide",
        "source": "wikivoyage",
        "source_url": "https://en.wikivoyage.org/wiki/Shenzhen/Nanshan",
        "support_count": 2,
        "confidence": 0.77,
    },
    {
        "card_id": "wikivoyage:shenzhen:center-nanshan-split",
        "city": "深圳",
        "city_aliases": ["深圳", "Shenzhen", "shenzhen"],
        "scenario": "fatigue_check",
        "route_pattern": "Futian / Luohu center -> Nanshan / Shekou",
        "route_type": "transit",
        "pace_tags": ["relaxed", "low_walking", "normal"],
        "weather_tags": ["rain", "sunny", "cloudy"],
        "claim": (
            "Central Shenzhen and Nanshan are both metro-connected, but a relaxed itinerary should avoid "
            "too many center-to-Nanshan round trips in one day."
        ),
        "risk_signals": ["cross_district_transfer", "fatigue"],
        "positive_signals": ["metro_connected"],
        "counterexample": "Split center and Nanshan into different days when the route already has many stops.",
        "source_quality": "wikivoyage_city_guide",
        "source": "wikivoyage",
        "source_url": "https://en.wikivoyage.org/wiki/Shenzhen",
        "support_count": 2,
        "confidence": 0.74,
    },
]


def _score_seed_card(card: dict[str, Any], decision_point: dict[str, Any]) -> float:
    score = 0.0
    if card.get("scenario") == decision_point.get("scenario"):
        score += 3.0
    elif decision_point.get("scenario") in {"route_sequence_check", "same_area_day_check"} and card.get("scenario") in {
        "route_sequence_check",
        "same_area_day_check",
    }:
        score += 1.5

    route_type = str(decision_point.get("route_type") or "")
    if route_type and route_type == str(card.get("route_type") or ""):
        score += 1.0

    score += _overlap_score(card.get("pace_tags"), decision_point.get("pace_tags")) * 0.8
    score += _overlap_score(card.get("weather_tags"), decision_point.get("weather_tags")) * 0.5
    score += _route_sequence_overlap(card.get("route_pattern"), decision_point.get("route_sequence")) * 1.2
    score += float(card.get("confidence") or 0.0)
    return score


def _route_sequence_overlap(route_pattern: Any, route_sequence: Any) -> float:
    pattern = str(route_pattern or "").lower()
    if not isinstance(route_sequence, list):
        return 0.0
    matches = 0
    for item in route_sequence:
        token = str(item or "").strip().lower()
        if token and token in pattern:
            matches += 1
    return matches / max(len(route_sequence), 1)


def _overlap_score(left: Any, right: Any) -> float:
    left_set = {str(item).lower() for item in left or [] if str(item).strip()}
    right_set = {str(item).lower() for item in right or [] if str(item).strip()}
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def _normalize_city(value: Any) -> str:
    return str(value or "").strip().lower()


def _strip_seed_only_fields(card: dict[str, Any]) -> dict[str, Any]:
    card = dict(card)
    card.pop("city_aliases", None)
    return card
