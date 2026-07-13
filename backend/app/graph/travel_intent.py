"""Derived travel intent profile for actorized graph routing and prompts."""

from __future__ import annotations

from typing import Any

from .contracts import TravelIntentProfile


FAMILY_KEYWORDS = (
    "\u4eb2\u5b50",
    "\u513f\u7ae5",
    "\u5b69\u5b50",
    "\u5e26\u5a03",
    "family",
    "kid",
    "kids",
    "child",
    "children",
)
ELDERLY_KEYWORDS = ("\u8001\u4eba", "\u7236\u6bcd", "\u957f\u8f88", "elderly", "senior")
COUPLE_KEYWORDS = ("\u60c5\u4fa3", "\u592b\u59bb", "\u871c\u6708", "couple", "honeymoon")
FRIENDS_KEYWORDS = ("\u670b\u53cb", "\u95fa\u871c", "\u540c\u5b66", "friends")
SOLO_KEYWORDS = ("\u72ec\u81ea", "\u4e00\u4e2a\u4eba", "solo", "alone")

NO_STAY_KEYWORDS = ("\u5f53\u5929\u5f80\u8fd4", "\u4e0d\u4f4f\u5bbf", "\u65e0\u4f4f\u5bbf", "no stay", "no hotel")
HOSTEL_KEYWORDS = ("\u9752\u65c5", "\u9752\u5e74\u65c5\u820d", "hostel")
TIGHT_BUDGET_KEYWORDS = ("\u7ecf\u6d4e", "\u4fbf\u5b9c", "\u7701\u94b1", "\u63a7\u5236\u9884\u7b97", "budget", "cheap")
COMFORT_BUDGET_KEYWORDS = ("\u9884\u7b97\u5145\u8db3", "\u8212\u9002", "\u54c1\u8d28", "\u4e2d\u9ad8\u7aef", "comfort", "comfortable", "quality")
PREMIUM_BUDGET_KEYWORDS = ("\u8c6a\u534e", "\u9ad8\u7aef", "\u4e94\u661f", "\u5ea6\u5047", "luxury", "premium", "five-star")

RELAXED_KEYWORDS = ("\u8f7b\u677e", "\u4f11\u95f2", "\u5c11\u8d70\u8def", "relaxed", "slow", "easy", "low walking")
FULL_KEYWORDS = ("\u9ad8\u5bc6\u5ea6", "\u591a\u5b89\u6392", "\u5145\u5b9e", "packed", "full", "intensive")
ACTIVE_EVENING_KEYWORDS = ("\u591c\u6e38", "\u591c\u666f", "\u6f14\u51fa", "\u665a\u95f4", "\u591c\u751f\u6d3b", "night", "evening show")
EARLY_REST_KEYWORDS = ("\u65e9\u70b9\u4f11\u606f", "\u65e9\u56de\u9152\u5e97", "early rest", "rest early")
LOCAL_DINING_KEYWORDS = ("\u7f8e\u98df", "\u672c\u5730\u9910\u5385", "\u5c0f\u5403", "food", "local dining")


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return " ".join(_safe_text(item) for item in value)
    return str(value)


def _request_text(request: Any) -> str:
    return " ".join(
        [
            _safe_text(getattr(request, "accommodation", "")),
            _safe_text(getattr(request, "preferences", []) or []),
            _safe_text(getattr(request, "free_text_input", "") or ""),
        ]
    ).lower()


def _memory_text(memory_context: dict[str, Any] | None) -> str:
    if not isinstance(memory_context, dict):
        return ""
    parts = [
        memory_context.get("prompt_summary"),
        memory_context.get("hard_constraints"),
        memory_context.get("soft_preferences"),
        memory_context.get("contextual_experiences"),
        memory_context.get("selected_memories"),
        memory_context.get("weight_adjustments"),
    ]
    return " ".join(_safe_text(item) for item in parts).lower()


def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)


def _budget_per_day(request: Any) -> int | None:
    value = getattr(request, "budget_per_day", None)
    party_size = max(1, int(getattr(request, "party_size", 1) or 1))
    if value:
        return int(value / party_size)
    max_budget = getattr(request, "max_budget", None)
    travel_days = getattr(request, "travel_days", None) or 0
    if max_budget and travel_days:
        return int(max_budget / max(1, int(travel_days)) / party_size)
    return None


def _derive_party_type(current_text: str, combined_text: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    text = current_text or combined_text
    if _has_any(text, FAMILY_KEYWORDS):
        signals.append("party:family")
        return "family", signals
    if _has_any(text, ELDERLY_KEYWORDS):
        signals.append("party:elderly")
        return "elderly", signals
    if _has_any(text, COUPLE_KEYWORDS):
        signals.append("party:couple")
        return "couple", signals
    if _has_any(text, FRIENDS_KEYWORDS):
        signals.append("party:friends")
        return "friends", signals
    if _has_any(text, SOLO_KEYWORDS):
        signals.append("party:solo")
        return "solo", signals
    return "unknown", signals


def _derive_budget_posture(request: Any, current_text: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    per_day = _budget_per_day(request)
    if _has_any(current_text, PREMIUM_BUDGET_KEYWORDS) or (per_day is not None and per_day >= 1500):
        signals.append("budget:premium")
        return "premium", signals
    if _has_any(current_text, COMFORT_BUDGET_KEYWORDS) or (per_day is not None and per_day >= 800):
        signals.append("budget:comfortable")
        return "comfortable", signals
    if _has_any(current_text, TIGHT_BUDGET_KEYWORDS) or (per_day is not None and per_day <= 300):
        signals.append("budget:tight")
        return "tight", signals
    if per_day is not None:
        signals.append("budget:balanced")
        return "balanced", signals
    return "unknown", signals


def _derive_pace(request: Any, current_text: str, party_type: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    max_attractions = getattr(request, "max_attractions_per_day", None)
    max_walking = getattr(request, "max_walking_time", None)
    if _has_any(current_text, RELAXED_KEYWORDS) or (max_walking is not None and int(max_walking) <= 20):
        signals.append("pace:light")
        return "light", signals
    if _has_any(current_text, FULL_KEYWORDS) or (max_attractions is not None and int(max_attractions) >= 5):
        signals.append("pace:full")
        return "full", signals
    if party_type in {"family", "elderly"}:
        signals.append("pace:balanced_for_party")
    return "balanced", signals


def _derive_hotel_floor(party_type: str, budget_posture: str, current_text: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    if _has_any(current_text, NO_STAY_KEYWORDS):
        signals.append("hotel:none")
        return "none", signals
    if _has_any(current_text, HOSTEL_KEYWORDS):
        signals.append("hotel:hostel_explicit")
        return "hostel_ok", signals
    if budget_posture == "premium":
        signals.append("hotel:premium")
        return "premium", signals
    if party_type == "family":
        signals.append("hotel:family_friendly_comfort")
        return "family_friendly_comfort", signals
    if budget_posture == "comfortable":
        signals.append("hotel:comfort")
        return "comfort", signals
    if budget_posture == "tight":
        signals.append("hotel:economy")
        return "economy", signals
    return "economy", signals


def _derive_rhythm(current_text: str, party_type: str, pace: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    if _has_any(current_text, ACTIVE_EVENING_KEYWORDS):
        signals.append("rhythm:active_evening")
        return "active_evening", signals
    if _has_any(current_text, EARLY_REST_KEYWORDS) or pace == "light" or party_type == "elderly":
        signals.append("rhythm:early_rest")
        return "early_rest", signals
    signals.append("rhythm:light_evening")
    return "light_evening", signals


def _derive_dining(current_text: str, party_type: str, budget_posture: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    if party_type == "family":
        signals.append("dining:family_friendly")
        return "family_friendly", signals
    if _has_any(current_text, LOCAL_DINING_KEYWORDS):
        signals.append("dining:local")
        return "local", signals
    if budget_posture == "tight":
        signals.append("dining:budget")
        return "budget", signals
    if budget_posture in {"comfortable", "premium"}:
        signals.append("dining:comfort")
        return "comfort", signals
    return "unknown", signals


def _curated_memory_strings(memory_context: dict[str, Any] | None, key: str) -> list[str]:
    if not isinstance(memory_context, dict):
        return []
    values = memory_context.get(key)
    if not isinstance(values, list):
        return []
    return [str(value).strip() for value in values if str(value).strip()]


def _append_unique(items: list[str], values: list[str]) -> None:
    for value in values:
        if value not in items:
            items.append(value)


def build_travel_intent_profile(request: Any, memory_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the single derived travel-intent profile shared by actor prompts."""

    if request is None:
        return TravelIntentProfile(reason="No request available.").model_dump(mode="json")

    current_text = _request_text(request)
    combined_text = " ".join([current_text, _memory_text(memory_context)])
    party_type, party_signals = _derive_party_type(current_text, combined_text)
    budget_posture, budget_signals = _derive_budget_posture(request, current_text)
    pace, pace_signals = _derive_pace(request, current_text, party_type)
    hotel_floor, hotel_signals = _derive_hotel_floor(party_type, budget_posture, current_text)
    rhythm, rhythm_signals = _derive_rhythm(current_text, party_type, pace)
    dining, dining_signals = _derive_dining(current_text, party_type, budget_posture)

    curated_hard_constraints = _curated_memory_strings(memory_context, "hard_constraints")
    curated_soft_preferences = _curated_memory_strings(memory_context, "soft_preferences")
    hard_constraints: list[str] = []
    party_size = max(1, int(getattr(request, "party_size", 1) or 1))
    hard_constraints.append(f"party_size={party_size}")
    if getattr(request, "max_budget", None):
        hard_constraints.append(f"total_budget<={int(request.max_budget)}")
    if getattr(request, "budget_per_day", None):
        hard_constraints.append(f"daily_budget<={int(request.budget_per_day)}")
    if getattr(request, "daily_end_time", None):
        hard_constraints.append(f"latest_daily_end_time={request.daily_end_time}")
    if getattr(request, "max_walking_time", None):
        hard_constraints.append(f"max_walking_time={int(request.max_walking_time)}m")
    if getattr(request, "max_attractions_per_day", None):
        hard_constraints.append(f"max_attractions_per_day={int(request.max_attractions_per_day)}")
    if hotel_floor == "none":
        hard_constraints.append("no_overnight_hotel_required")
    _append_unique(hard_constraints, curated_hard_constraints)

    soft_preferences = [
        f"party_type={party_type}",
        f"party_size={party_size}",
        f"budget_posture={budget_posture}",
        f"pace={pace}",
        f"hotel_quality_floor={hotel_floor}",
        f"rhythm_preference={rhythm}",
        f"dining_preference={dining}",
    ]
    _append_unique(soft_preferences, curated_soft_preferences)
    signals = [
        *party_signals,
        *budget_signals,
        *pace_signals,
        *hotel_signals,
        *rhythm_signals,
        *dining_signals,
        f"memory_curator:hard={len(curated_hard_constraints)}",
        f"memory_curator:soft={len(curated_soft_preferences)}",
    ]
    reason = (
        "Derived from current request fields first; curated memory is used only as supporting context. "
        f"party={party_type}({party_size}), budget={budget_posture}, hotel_floor={hotel_floor}, rhythm={rhythm}."
    )
    profile = TravelIntentProfile(
        party_type=party_type,  # type: ignore[arg-type]
        party_size=party_size,
        budget_posture=budget_posture,  # type: ignore[arg-type]
        pace=pace,  # type: ignore[arg-type]
        hotel_quality_floor=hotel_floor,  # type: ignore[arg-type]
        rhythm_preference=rhythm,  # type: ignore[arg-type]
        dining_preference=dining,  # type: ignore[arg-type]
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences,
        signals=signals,
        reason=reason,
    )
    return profile.model_dump(mode="json")
