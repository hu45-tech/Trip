from __future__ import annotations

from typing import Any

from ...graph.contracts import DayRhythmAssessment, DayRhythmIntent
from ...graph.state import TripPlannerState
from ...graph.travel_intent import build_travel_intent_profile

FAMILY_KEYWORDS = ("\u4eb2\u5b50", "\u513f\u7ae5", "\u5b69\u5b50", "family", "kid", "kids", "child", "children")
RELAXED_KEYWORDS = ("\u8f7b\u677e", "\u4f11\u95f2", "\u5c11\u8d70\u8def", "relaxed", "slow", "easy", "low walking")
EVENING_KEYWORDS = ("\u591c\u6e38", "\u591c\u666f", "\u6f14\u51fa", "\u665a\u95f4", "\u591c\u751f\u6d3b", "night", "evening show")
SHOPPING_KEYWORDS = ("\u8d2d\u7269", "\u5546\u5708", "shopping")


def _to_minutes(value: Any, fallback: int) -> int:
    try:
        hour, minute = str(value or "").split(":", 1)
        return int(hour) * 60 + int(minute)
    except Exception:
        return fallback


def _to_hhmm(value: int) -> str:
    value = max(0, min(23 * 60 + 59, int(value)))
    return f"{value // 60:02d}:{value % 60:02d}"


def _request_text(state: TripPlannerState) -> str:
    request = state["request"]
    travel_intent = _travel_intent(state)
    return " ".join(
        [
            str(request.accommodation or ""),
            str(getattr(request, "free_text_input", "") or ""),
            " ".join(str(item) for item in (request.preferences or [])),
            str(travel_intent.get("party_type") or ""),
            str(travel_intent.get("pace") or ""),
            str(travel_intent.get("rhythm_preference") or ""),
            " ".join(str(item) for item in travel_intent.get("signals") or []),
        ]
    ).lower()


def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)


def _travel_intent(state: TripPlannerState) -> dict[str, Any]:
    intent = state.get("travel_intent")
    if not isinstance(intent, dict) or not intent:
        intent = (state.get("working_context") or {}).get("travel_intent")
    if isinstance(intent, dict) and intent:
        return dict(intent)
    return build_travel_intent_profile(state.get("request"), state.get("memory_context") if isinstance(state.get("memory_context"), dict) else {})


def _rhythm_intent_for_day(day: dict[str, Any], state: TripPlannerState) -> DayRhythmIntent:
    hints = day.get("scheduler_hints") if isinstance(day.get("scheduler_hints"), dict) else {}
    raw_intent = hints.get("rhythm_intent")
    if isinstance(raw_intent, dict):
        try:
            return DayRhythmIntent.model_validate(raw_intent)
        except Exception:
            pass

    profile = _travel_intent(state)
    party_type = str(profile.get("party_type") or "")
    pace = str(profile.get("pace") or "")
    rhythm_preference = str(profile.get("rhythm_preference") or "")
    day_index = int(day.get("day_index", 0) or 0)
    if rhythm_preference == "active_evening":
        return DayRhythmIntent(day_index=day_index, desired_intensity="full" if pace == "full" else "balanced", evening_preference="active_evening", reason="Travel Intent Profile indicates active evening rhythm.")
    if party_type == "family":
        return DayRhythmIntent(day_index=day_index, desired_intensity="balanced" if pace != "light" else "light", evening_preference="light_activity", reason="Travel Intent Profile indicates family-friendly light evening rhythm.")
    if rhythm_preference == "early_rest" or pace == "light" or party_type == "elderly":
        return DayRhythmIntent(day_index=day_index, desired_intensity="light", evening_preference="early_rest", reason="Travel Intent Profile indicates relaxed rhythm.")

    text = _request_text(state)
    family = _has_any(text, FAMILY_KEYWORDS)
    relaxed = _has_any(text, RELAXED_KEYWORDS)
    active_evening = _has_any(text, EVENING_KEYWORDS)
    if active_evening:
        return DayRhythmIntent(day_index=day_index, desired_intensity="full", evening_preference="active_evening", reason="Inferred active evening preference from request.")
    if family:
        return DayRhythmIntent(day_index=day_index, desired_intensity="balanced", evening_preference="light_activity", reason="Inferred family-friendly light evening rhythm.")
    if relaxed:
        return DayRhythmIntent(day_index=day_index, desired_intensity="light", evening_preference="early_rest", reason="Inferred relaxed rhythm from request.")
    return DayRhythmIntent(day_index=day_index, desired_intensity="balanced", evening_preference="light_activity", reason="Default balanced rhythm.")


def _timeline_finish_minutes(day: dict[str, Any], fallback: int) -> int:
    timeline = day.get("timeline") if isinstance(day.get("timeline"), list) else []
    if not timeline:
        return fallback
    last = timeline[-1] if isinstance(timeline[-1], dict) else {}
    return _to_minutes(last.get("end_time"), fallback)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _fatigue_score(day: dict[str, Any], day_start: int, day_end: int) -> float:
    timeline = day.get("timeline") if isinstance(day.get("timeline"), list) else []
    span = max(1, day_end - day_start)
    activity_minutes = sum(
        _safe_int(item.get("duration"), 0)
        for item in timeline
        if isinstance(item, dict) and item.get("activity_type") != "transport"
    )
    attraction_count = len(day.get("attractions") or [])
    score = (activity_minutes / max(1, span * 0.72)) + max(0, attraction_count - 3) * 0.08
    return round(min(1.0, max(0.0, score)), 3)


def _dynamic_gap_threshold(intent: DayRhythmIntent, *, day_start: int, day_end: int, family_trip: bool) -> int:
    span = max(180, day_end - day_start)
    threshold = min(150, max(75, int(span * 0.18)))
    if intent.evening_preference == "active_evening":
        threshold = max(60, threshold - 30)
    elif intent.evening_preference == "early_rest":
        threshold = min(210, threshold + 45)
    elif family_trip:
        threshold = max(90, threshold - 15)
    return threshold


def _extension_style(intent: DayRhythmIntent, state: TripPlannerState) -> str:
    text = _request_text(state)
    profile = _travel_intent(state)
    family_trip = str(profile.get("party_type") or "") == "family" or _has_any(text, FAMILY_KEYWORDS)
    if intent.evening_preference == "early_rest":
        return "hotel_rest"
    if family_trip:
        return "family_activity"
    if _has_any(text, SHOPPING_KEYWORDS):
        return "shopping_walk"
    if _has_any(text, ("\u591c\u666f", "\u591c\u6e38", "night view")):
        return "night_view"
    return "light_evening"


def _assess_day_rhythm(day: dict[str, Any], state: TripPlannerState) -> DayRhythmAssessment:
    request = state["request"]
    day_start = _to_minutes(getattr(request, "daily_start_time", None), 9 * 60)
    day_end = _to_minutes(getattr(request, "daily_end_time", None), 21 * 60)
    if day_end <= day_start:
        day_end = day_start + 12 * 60

    finish = _timeline_finish_minutes(day, day_start)
    span = max(1, day_end - day_start)
    evening_gap = max(0, day_end - finish)
    fullness = round(min(1.0, max(0.0, (finish - day_start) / span)), 3)
    fatigue = _fatigue_score(day, day_start, day_end)
    intent = _rhythm_intent_for_day(day, state)
    text = _request_text(state)
    profile = _travel_intent(state)
    family_trip = str(profile.get("party_type") or "") == "family" or _has_any(text, FAMILY_KEYWORDS)
    threshold = _dynamic_gap_threshold(intent, day_start=day_start, day_end=day_end, family_trip=family_trip)
    fatigue_limit = 0.82 if intent.evening_preference == "active_evening" else 0.72
    if intent.evening_preference == "early_rest":
        fatigue_limit = 0.52
    should_extend = evening_gap >= threshold and fatigue < fatigue_limit
    style = _extension_style(intent, state) if should_extend else "none"
    family_suitability = 0.88 if family_trip and style in {"family_activity", "hotel_rest", "light_evening"} else 0.62
    reason = (
        f"finish={_to_hhmm(finish)}, latest={_to_hhmm(day_end)}, gap={evening_gap}m, "
        f"threshold={threshold}m, fatigue={fatigue}, intent={intent.evening_preference}"
    )
    if not should_extend:
        reason += "; keep existing finish because rhythm is sufficient or fatigue is high."
    return DayRhythmAssessment(
        day_index=int(day.get("day_index", 0) or 0),
        latest_end_time=_to_hhmm(day_end),
        actual_finish_time=_to_hhmm(finish),
        fullness_score=fullness,
        evening_gap_minutes=evening_gap,
        fatigue_score=fatigue,
        family_suitability=family_suitability,
        should_extend=should_extend,
        extension_style=style,  # type: ignore[arg-type]
        reason=reason,
    )


def _first_rhythm_candidate(day: dict[str, Any], state: TripPlannerState) -> dict[str, Any] | None:
    hints = day.get("scheduler_hints") if isinstance(day.get("scheduler_hints"), dict) else {}
    backups = hints.get("backup_items") if isinstance(hints.get("backup_items"), list) else []
    for item in backups:
        if isinstance(item, dict) and item.get("name"):
            return item
    gathered = state.get("gathered_context") or {}
    local_events = gathered.get("local_events") if isinstance(gathered.get("local_events"), list) else []
    for item in local_events:
        if isinstance(item, dict) and item.get("name"):
            return {
                "name": item.get("name"),
                "item_type": "local_event",
                "location": item.get("location"),
                "raw_data": dict(item),
                "reason": "Selected from local event evidence for rhythm-aware evening closure.",
            }
    return None


def _extension_duration_minutes(style: str, gap: int) -> int:
    cap = 90 if style in {"active_evening", "night_view", "shopping_walk"} else 75
    if style in {"family_activity", "hotel_rest"}:
        cap = 60
    return max(35, min(cap, max(35, gap - 45)))


def _append_rhythm_extension(day: dict[str, Any], state: TripPlannerState, assessment: DayRhythmAssessment) -> bool:
    request = state["request"]
    day_start = _to_minutes(getattr(request, "daily_start_time", None), 9 * 60)
    day_end = _to_minutes(getattr(request, "daily_end_time", None), 21 * 60)
    if day_end <= day_start:
        day_end = day_start + 12 * 60

    finish = _timeline_finish_minutes(day, day_start)
    gap = max(0, day_end - finish)
    duration = _extension_duration_minutes(assessment.extension_style, gap)
    end_buffer = 35 if assessment.extension_style in {"family_activity", "hotel_rest"} else 25
    start = max(finish + int(getattr(request, "min_rest_time", None) or 15), day_end - duration - end_buffer)
    end = min(day_end, start + duration)
    if end - start < 30 or start < finish:
        return False

    candidate = _first_rhythm_candidate(day, state)
    if candidate:
        raw = candidate.get("raw_data") if isinstance(candidate.get("raw_data"), dict) else {}
        activity_name = str(candidate.get("name"))
        activity_type = "local_event" if candidate.get("item_type") == "local_event" else "optional"
        location = candidate.get("location") or raw.get("location")
        cost = _safe_int(raw.get("estimated_cost") or raw.get("cost"), 0)
    else:
        activity_name = {
            "family_activity": "Family-friendly light evening time near the hotel",
            "hotel_rest": "Hotel rest and flexible recovery time",
            "night_view": "Light night-view walk near the hotel",
            "shopping_walk": "Light shopping walk near the hotel",
        }.get(assessment.extension_style, "Flexible light evening time near the hotel")
        activity_type = "flexible"
        hotel = day.get("hotel") if isinstance(day.get("hotel"), dict) else {}
        location = hotel.get("location") if isinstance(hotel, dict) else None
        cost = 0

    timeline = day.get("timeline") if isinstance(day.get("timeline"), list) else []
    timeline.append(
        {
            "start_time": _to_hhmm(start),
            "end_time": _to_hhmm(end),
            "activity_type": activity_type,
            "activity_name": activity_name,
            "duration": end - start,
            "location": location,
            "cost": cost,
        }
    )
    day["timeline"] = timeline
    day["total_duration"] = sum(_safe_int(item.get("duration"), 0) for item in timeline if isinstance(item, dict))
    day["total_cost"] = sum(_safe_int(item.get("cost"), 0) for item in timeline if isinstance(item, dict))
    return True


def apply_rhythm_aware_schedule(final_plan: dict[str, Any], state: TripPlannerState) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    days = final_plan.get("days") if isinstance(final_plan.get("days"), list) else []
    assessments: list[dict[str, Any]] = []
    notes: list[str] = []
    for day in days:
        if not isinstance(day, dict):
            continue
        assessment = _assess_day_rhythm(day, state)
        extended = False
        if assessment.should_extend:
            extended = _append_rhythm_extension(day, state, assessment)
            if extended:
                notes.append(f"Day {assessment.day_index + 1} rhythm extended with {assessment.extension_style}: {assessment.reason}")
            else:
                notes.append(f"Day {assessment.day_index + 1} rhythm kept unchanged: extension was not feasible before {assessment.latest_end_time}")
        day["rhythm_assessment"] = assessment.model_dump(mode="json")
        day["rhythm_assessment"]["extended"] = extended
        assessments.append(day["rhythm_assessment"])
    return final_plan, assessments, notes
