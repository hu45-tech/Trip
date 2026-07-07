from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run, timed_actor_node
from ...graph.contracts import (
    DayRhythmIntent,
    ItinerarySkeleton,
    RouteSemanticDecision,
    SkeletonCandidate,
    SkeletonDay,
    SkeletonMeal,
)
from ...graph.nodes import (
    _attach_actor_run,
    _build_working_context,
    _compact_working_context_for_planner,
    _copy_evidence_facts,
    _copy_travel_intent,
    _dedupe_text_list,
    _extract_json_object,
    _is_no_hotel_accommodation,
    create_llm,
    get_settings,
    normalize_trip_plan_payload,
    route_experience_preplan_node,
)


def _candidate_from_fact(fact: dict[str, Any], *, priority: int) -> SkeletonCandidate | None:
    fact_type = str(fact.get("fact_type") or "")
    data = fact.get("data") if isinstance(fact.get("data"), dict) else {}
    if fact_type not in {"attraction_candidate", "local_event_candidate", "hotel_candidate"}:
        return None
    item_type = {
        "attraction_candidate": "attraction",
        "local_event_candidate": "local_event",
        "hotel_candidate": "hotel",
    }[fact_type]
    name = str(data.get("name") or fact.get("subject") or "")
    if not name:
        return None
    location = data.get("location") if isinstance(data.get("location"), dict) else None
    return SkeletonCandidate(
        candidate_id=str(fact.get("fact_id") or name),
        source_fact_ids=[str(fact.get("fact_id"))] if fact.get("fact_id") else [],
        name=name,
        item_type=item_type,  # type: ignore[arg-type]
        decision="keep",
        priority=priority,
        reason=str(fact.get("claim") or "Selected from real-time evidence."),
        estimated_duration_minutes=int(data.get("visit_duration") or 90) if item_type == "attraction" else None,
        location=location,
        raw_data=dict(data),
    )


def _default_skeleton_meals(party_size: int = 1) -> list[SkeletonMeal]:
    party_size = max(1, int(party_size or 1))
    return [
        SkeletonMeal(type="breakfast", name="\u9644\u8fd1\u65e9\u9910\uff08\u5f85\u786e\u8ba4\uff09", estimated_cost=35 * party_size, per_person_cost=35, party_size=party_size, reason="No verified breakfast POI was available."),
        SkeletonMeal(type="lunch", name="\u9644\u8fd1\u5348\u9910\uff08\u5f85\u786e\u8ba4\uff09", estimated_cost=65 * party_size, per_person_cost=65, party_size=party_size, reason="No verified lunch POI was available."),
        SkeletonMeal(type="dinner", name="\u9644\u8fd1\u665a\u9910\uff08\u5f85\u786e\u8ba4\uff09", estimated_cost=80 * party_size, per_person_cost=80, party_size=party_size, reason="No verified dinner POI was available."),
    ]


def _restaurant_meal_from_fact(
    fact: dict[str, Any],
    meal_type: str,
    party_size: int,
) -> SkeletonMeal | None:
    raw = fact.get("data") if isinstance(fact.get("data"), dict) else {}
    name = str(raw.get("name") or fact.get("subject") or "").strip()
    if not name:
        return None
    base_per_person = int(raw.get("per_person_estimate") or 60)
    factor = {"breakfast": 0.65, "lunch": 1.0, "dinner": 1.2}.get(meal_type, 1.0)
    per_person = max(20, int(round(base_per_person * factor / 5) * 5))
    return SkeletonMeal(
        type=meal_type,  # type: ignore[arg-type]
        name=name,
        source_fact_ids=[str(fact.get("fact_id"))] if fact.get("fact_id") else [],
        estimated_cost=per_person * party_size,
        per_person_cost=per_person,
        party_size=party_size,
        reason="Selected from verified AMap restaurant evidence; price is an explicit estimate.",
        address=str(raw.get("address") or ""),
        location=raw.get("location") if isinstance(raw.get("location"), dict) else None,
        evidence_status="verified",
    )


def _restaurant_meals_for_day(state: TripPlannerState, day_index: int) -> list[SkeletonMeal]:
    party_size = max(1, int(getattr(state["request"], "party_size", 1) or 1))
    facts = [fact for fact in _copy_evidence_facts(state) if fact.get("fact_type") == "restaurant_candidate"]
    if not facts:
        return _default_skeleton_meals(party_size)
    meals: list[SkeletonMeal] = []
    for offset, meal_type in enumerate(("breakfast", "lunch", "dinner")):
        fact = facts[(day_index * 3 + offset) % len(facts)]
        meal = _restaurant_meal_from_fact(fact, meal_type, party_size)
        if meal is not None:
            meals.append(meal)
    return meals or _default_skeleton_meals(party_size)


def _request_text(state: TripPlannerState) -> str:
    request = state["request"]
    parts = [
        str(request.accommodation or ""),
        str(getattr(request, "free_text_input", "") or ""),
        " ".join(str(item) for item in (request.preferences or [])),
    ]
    memory_summary = (state.get("memory_context") or {}).get("prompt_summary")
    if memory_summary:
        parts.append(str(memory_summary))
    travel_intent = _copy_travel_intent(state)
    if travel_intent:
        parts.extend(
            [
                str(travel_intent.get("party_type") or ""),
                str(travel_intent.get("pace") or ""),
                str(travel_intent.get("rhythm_preference") or ""),
                " ".join(str(item) for item in travel_intent.get("signals") or []),
            ]
        )
    return " ".join(parts).lower()


def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)


def _infer_day_rhythm_intent(state: TripPlannerState, day_index: int, core_item_count: int) -> DayRhythmIntent:
    travel_intent = _copy_travel_intent(state)
    party_type = str(travel_intent.get("party_type") or "")
    pace = str(travel_intent.get("pace") or "")
    rhythm_preference = str(travel_intent.get("rhythm_preference") or "")
    if rhythm_preference == "active_evening":
        return DayRhythmIntent(
            day_index=day_index,
            desired_intensity="full" if core_item_count >= 3 or pace == "full" else "balanced",
            evening_preference="active_evening",
            reason="Travel Intent Profile indicates an active evening preference.",
        )
    if party_type == "family":
        return DayRhythmIntent(
            day_index=day_index,
            desired_intensity="balanced" if pace != "light" else "light",
            evening_preference="light_activity",
            reason="Travel Intent Profile indicates a family trip with gentle evening pacing.",
        )
    if rhythm_preference == "early_rest" or pace == "light" or party_type == "elderly":
        return DayRhythmIntent(
            day_index=day_index,
            desired_intensity="light",
            evening_preference="early_rest",
            reason="Travel Intent Profile indicates relaxed pacing or early rest.",
        )

    text = _request_text(state)
    family = _has_any(text, ("亲子", "儿童", "孩子", "family", "kid", "kids", "child", "children"))
    relaxed = _has_any(text, ("轻松", "休闲", "少走路", "relaxed", "slow", "easy", "low walking"))
    active_evening = _has_any(text, ("夜游", "夜景", "演出", "晚间", "夜生活", "night", "evening show"))

    if active_evening:
        return DayRhythmIntent(
            day_index=day_index,
            desired_intensity="full" if core_item_count >= 3 else "balanced",
            evening_preference="active_evening",
            reason="User expressed an evening or night activity preference.",
        )
    if family:
        return DayRhythmIntent(
            day_index=day_index,
            desired_intensity="balanced",
            evening_preference="light_activity",
            reason="Family trip rhythm should leave recovery room while avoiding an overly early finish.",
        )
    if relaxed:
        return DayRhythmIntent(
            day_index=day_index,
            desired_intensity="light",
            evening_preference="early_rest",
            reason="Relaxed or low-walking preference should avoid forcing a full evening.",
        )
    return DayRhythmIntent(
        day_index=day_index,
        desired_intensity="balanced" if core_item_count <= 3 else "full",
        evening_preference="light_activity",
        reason="Default balanced rhythm: complete the day with a gentle evening close when useful.",
    )


def _fallback_itinerary_skeleton(state: TripPlannerState) -> ItinerarySkeleton:
    request = state["request"]
    max_attractions = max(1, int(getattr(request, "max_attractions_per_day", 4) or 4))
    facts = _copy_evidence_facts(state)
    attraction_candidates = [
        candidate
        for idx, fact in enumerate(f for f in facts if f.get("fact_type") == "attraction_candidate")
        for candidate in [_candidate_from_fact(fact, priority=100 - idx)]
        if candidate is not None
    ]
    local_event_candidates = [
        candidate.model_copy(update={"decision": "reserve_as_backup", "priority": 30, "reason": "Optional enrichment, not a core attraction."})
        for idx, fact in enumerate(f for f in facts if f.get("fact_type") == "local_event_candidate")
        for candidate in [_candidate_from_fact(fact, priority=30 - idx)]
        if candidate is not None
    ]
    hotel_candidates = [
        candidate
        for idx, fact in enumerate(f for f in facts if f.get("fact_type") == "hotel_candidate")
        for candidate in [_candidate_from_fact(fact, priority=80 - idx)]
        if candidate is not None
    ]
    if not attraction_candidates:
        for idx, item in enumerate((state.get("gathered_context") or {}).get("attractions") or []):
            fact_id = f"fallback_attraction:{idx}"
            attraction_candidates.append(
                SkeletonCandidate(
                    candidate_id=fact_id,
                    source_fact_ids=[],
                    name=str(item.get("name") or f"{request.city}景点{idx + 1}"),
                    item_type="attraction",
                    decision="keep",
                    priority=80 - idx,
                    reason="Selected from gathered attraction context.",
                    estimated_duration_minutes=int(item.get("visit_duration") or 90),
                    location=item.get("location") if isinstance(item.get("location"), dict) else None,
                    raw_data=dict(item),
                )
            )
    days: list[SkeletonDay] = []
    for day_index in range(request.travel_days):
        base_date = datetime.strptime(request.start_date, "%Y-%m-%d") + timedelta(days=day_index)
        day_items = [
            item
            for idx, item in enumerate(attraction_candidates)
            if idx % max(1, request.travel_days) == day_index
        ][:max_attractions]
        if not day_items and attraction_candidates:
            day_items = attraction_candidates[: min(max_attractions, 2, len(attraction_candidates))]
        backup_items = local_event_candidates[:1] if day_index == 0 else []
        subject_ids = [item.candidate_id for item in day_items]
        days.append(
            SkeletonDay(
                date=base_date.strftime("%Y-%m-%d"),
                day_index=day_index,
                theme=f"{request.city} Day {day_index + 1}",
                area_hint=None,
                transportation=request.transportation,
                accommodation=request.accommodation,
                hotel_candidate=hotel_candidates[0] if hotel_candidates else None,
                ordered_items=[*day_items, *backup_items],
                meals=_restaurant_meals_for_day(state, day_index),
                day_decisions=[
                    RouteSemanticDecision(
                        decision_id=f"day:{day_index}:keep_core",
                        action="keep",
                        subject_ids=subject_ids,
                        reason="Keep core candidates from real-time evidence; optional local events remain backup only.",
                        evidence_fact_ids=[fid for item in day_items for fid in item.source_fact_ids],
                        confidence=0.72,
                    )
                ],
                rhythm_intent=_infer_day_rhythm_intent(state, day_index, len(day_items)),
                scheduler_hints={"pace": "balanced"},
            )
        )
    return ItinerarySkeleton(
        city=request.city,
        start_date=request.start_date,
        end_date=request.end_date,
        travel_days=request.travel_days,
        days=days,
        global_decisions=[
            RouteSemanticDecision(
                decision_id="global:route_strategy",
                action="keep",
                subject_ids=[item.candidate_id for item in attraction_candidates[:6]],
                reason="Build an itinerary skeleton from real-time evidence before deterministic scheduling.",
                evidence_fact_ids=[fid for item in attraction_candidates[:6] for fid in item.source_fact_ids],
                confidence=0.72,
            )
        ],
        overall_strategy="Prioritize real-time evidence; keep local events as optional backup candidates.",
        warnings=[],
    )


def _call_route_strategist_llm(state: TripPlannerState) -> ItinerarySkeleton:
    request = state["request"]
    llm = create_llm()
    payload = {
        "request": {
            "city": request.city,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "travel_days": request.travel_days,
            "party_size": max(1, int(getattr(request, "party_size", 1) or 1)),
            "transportation": request.transportation,
            "accommodation": request.accommodation,
            "preferences": list(request.preferences or []),
            "free_text_input": getattr(request, "free_text_input", "") or "",
            "max_attractions_per_day": max(1, int(getattr(request, "max_attractions_per_day", 4) or 4)),
        },
        "hard_constraints": list((_copy_travel_intent(state) or {}).get("hard_constraints") or []),
        "working_context": _compact_working_context_for_planner(_build_working_context(state)),
        "contract": (
            "Return ItinerarySkeleton JSON only. Do not include timeline/start_time/end_time. "
            "Use keep/degrade/drop/reserve_as_backup semantic decisions. "
            f"Each day must keep no more than {max(1, int(getattr(request, 'max_attractions_per_day', 4) or 4))} attractions or local events; mark extras as reserve_as_backup or drop. "
            "Every named meal must reference restaurant_candidate evidence through source_fact_ids; "
            "do not invent restaurant names or prices. "
            "For each day include rhythm_intent with desired_intensity "
            "(light/balanced/full) and evening_preference "
            "(early_rest/light_activity/active_evening)."
        ),
    }
    response = llm.invoke(
        [
            SystemMessage(content="You are Route Strategist Agent. Produce an ItinerarySkeleton, not a schedule."),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
        ]
    )
    parsed = _extract_json_object(str(response.content))
    if not isinstance(parsed, dict):
        raise ValueError("Route Strategist did not return JSON.")
    parsed = _unwrap_itinerary_skeleton_payload(parsed)
    return ItinerarySkeleton.model_validate(parsed)


def _unwrap_itinerary_skeleton_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    """Accept the raw skeleton or the common wrapper produced by LLMs."""
    skeleton = parsed.get("itinerary_skeleton")
    if isinstance(skeleton, dict):
        return skeleton
    return parsed


def _hotel_candidate_from_raw(raw: dict[str, Any], request: Any, *, source_id: str) -> SkeletonCandidate | None:
    name = str(raw.get("name") or raw.get("hotel_name") or "").strip()
    if not name:
        return None
    location = raw.get("location") if isinstance(raw.get("location"), dict) else None
    return SkeletonCandidate(
        candidate_id=source_id,
        source_fact_ids=[source_id] if source_id.startswith("fact_") else [],
        name=name,
        item_type="hotel",
        decision="keep",
        priority=70,
        reason="Selected from hotel evidence because the skeleton omitted a hotel candidate.",
        location=location,
        raw_data=dict(raw),
    )


def _fallback_hotel_candidate_for_day(day: SkeletonDay, state: TripPlannerState) -> SkeletonCandidate | None:
    request = state["request"]
    if _is_no_hotel_accommodation(request.accommodation):
        return None

    gathered = state.get("gathered_context") or {}
    hotels = gathered.get("hotels") if isinstance(gathered.get("hotels"), list) else []
    if hotels:
        hotel_raw = hotels[0]
        if isinstance(hotel_raw, dict):
            candidate = _hotel_candidate_from_raw(
                hotel_raw,
                request,
                source_id=f"fallback_hotel:{day.day_index}",
            )
            if candidate is not None:
                return candidate

    facts = _copy_evidence_facts(state)
    hotel_facts = [fact for fact in facts if fact.get("fact_type") == "hotel_candidate"]
    if hotel_facts:
        fact = hotel_facts[0]
        raw = fact.get("data") if isinstance(fact.get("data"), dict) else {}
        candidate = _hotel_candidate_from_raw(
            raw,
            request,
            source_id=str(fact.get("fact_id") or f"fallback_hotel_fact:{day.day_index}"),
        )
        if candidate is not None:
            return candidate

    return None


def _complete_skeleton_meals(
    meals: list[SkeletonMeal],
    state: TripPlannerState,
    day_index: int,
) -> list[SkeletonMeal]:
    existing_by_type = {meal.type: meal for meal in meals}
    grounded = _restaurant_meals_for_day(state, day_index)
    grounded_by_type = {meal.type: meal for meal in grounded}
    completed: list[SkeletonMeal] = []
    for meal_type in ("breakfast", "lunch", "dinner"):
        existing = existing_by_type.get(meal_type)
        evidence_meal = grounded_by_type.get(meal_type)
        if evidence_meal and evidence_meal.evidence_status == "verified":
            completed.append(evidence_meal)
        elif existing:
            completed.append(existing)
        elif evidence_meal:
            completed.append(evidence_meal)
    return completed


def _skeleton_to_trip_plan_draft(skeleton: ItinerarySkeleton, state: TripPlannerState) -> dict[str, Any]:
    request = state["request"]
    max_attractions = max(1, int(getattr(request, "max_attractions_per_day", 4) or 4))
    days: list[dict[str, Any]] = []
    warnings = list(skeleton.warnings or [])
    for day in skeleton.days:
        attractions = []
        backup_items: list[dict[str, Any]] = []
        for item in sorted(day.ordered_items, key=lambda candidate: candidate.priority, reverse=True):
            if item.item_type not in {"attraction", "local_event"}:
                continue
            if item.decision in {"drop", "degrade", "reserve_as_backup"}:
                warnings.append(f"{item.name}: {item.decision} - {item.reason}")
                if item.decision in {"degrade", "reserve_as_backup"}:
                    backup_items.append(
                        {
                            "candidate_id": item.candidate_id,
                            "source_fact_ids": list(item.source_fact_ids or []),
                            "name": item.name,
                            "item_type": item.item_type,
                            "reason": item.reason,
                            "location": item.location,
                            "raw_data": dict(item.raw_data or {}),
                        }
                    )
                continue
            raw = dict(item.raw_data or {})
            if len(attractions) >= max_attractions:
                warnings.append(
                    f"{item.name}: reserve_as_backup - daily attraction limit is {max_attractions}."
                )
                backup_items.append(
                    {
                        "candidate_id": item.candidate_id,
                        "source_fact_ids": list(item.source_fact_ids or []),
                        "name": item.name,
                        "item_type": item.item_type,
                        "reason": f"Daily attraction limit is {max_attractions}.",
                        "location": item.location,
                        "raw_data": raw,
                    }
                )
                continue
            attractions.append(
                {
                    "name": item.name,
                    "address": str(raw.get("address") or request.city),
                    "location": item.location or raw.get("location") or {"longitude": 0.0, "latitude": 0.0},
                    "visit_duration": item.estimated_duration_minutes or int(raw.get("visit_duration") or 90),
                    "description": str(raw.get("description") or item.reason or item.name),
                    "category": str(raw.get("category") or "景点"),
                    "rating": raw.get("rating"),
                    "photos": raw.get("photos") if isinstance(raw.get("photos"), list) else [],
                    "poi_id": str(raw.get("poi_id") or raw.get("id") or item.candidate_id),
                    "image_url": raw.get("image_url"),
                    "ticket_price": int(raw.get("ticket_price") or 0),
                    "opening_hours": raw.get("opening_hours"),
                }
            )
        hotel = None
        hotel_candidate = _fallback_hotel_candidate_for_day(day, state)
        if hotel_candidate and not _is_no_hotel_accommodation(request.accommodation):
            raw_hotel = dict(hotel_candidate.raw_data or {})
            hotel = {
                "name": hotel_candidate.name,
                "address": str(raw_hotel.get("address") or request.city),
                "location": hotel_candidate.location or raw_hotel.get("location"),
                "price_range": str(raw_hotel.get("price_range") or ""),
                "rating": str(raw_hotel.get("rating") or ""),
                "distance": str(raw_hotel.get("distance") or ""),
                "type": str(raw_hotel.get("type") or request.accommodation),
                "estimated_cost": int(raw_hotel.get("estimated_cost") or 0),
                "room_count": int(raw_hotel.get("room_count") or 1),
                "pricing_basis": str(raw_hotel.get("pricing_basis") or ""),
            }
        completed_meals = _complete_skeleton_meals(list(day.meals or []), state, day.day_index)
        rhythm_intent = day.rhythm_intent or _infer_day_rhythm_intent(state, day.day_index, len(attractions))
        scheduler_hints = dict(day.scheduler_hints or {})
        scheduler_hints["rhythm_intent"] = rhythm_intent.model_dump(mode="json")
        if backup_items:
            scheduler_hints["backup_items"] = backup_items
        days.append(
            {
                "date": day.date,
                "day_index": day.day_index,
                "description": day.theme,
                "transportation": day.transportation,
                "accommodation": day.accommodation,
                "hotel": hotel,
                "attractions": attractions,
                "scheduler_hints": scheduler_hints,
                "meals": [
                    {
                        "type": meal.type,
                        "name": meal.name,
                        "description": meal.reason or meal.name,
                        "estimated_cost": meal.estimated_cost,
                        "per_person_cost": meal.per_person_cost,
                        "party_size": meal.party_size,
                        "source_fact_ids": list(meal.source_fact_ids or []),
                        "evidence_status": meal.evidence_status,
                        "address": meal.address or None,
                        "location": meal.location,
                    }
                    for meal in completed_meals
                ],
            }
        )
    gathered = state.get("gathered_context") or {}
    plan = {
        "city": skeleton.city,
        "start_date": skeleton.start_date,
        "end_date": skeleton.end_date,
        "days": days,
        "weather_info": gathered.get("weather") if isinstance(gathered.get("weather"), list) else [],
        "overall_suggestions": skeleton.overall_strategy or "Use the scheduled timeline as the execution plan.",
        "warnings": _dedupe_text_list(warnings) if warnings else None,
    }
    return normalize_trip_plan_payload(plan, request, gathered.get("weather"), gathered.get("attractions"))


@timed_actor_node("Route Strategist")
def route_strategist_agent_node(state: TripPlannerState) -> Dict[str, Any]:
    print("[GRAPH] running Route Strategist Agent...")
    route_result = route_experience_preplan_node(state)
    strategy_state = {**state, **route_result}
    skeleton: ItinerarySkeleton | None = None
    evaluation_mode = "fallback"
    settings = get_settings()
    if bool(getattr(settings, "route_strategist_use_llm", True)) and getattr(settings, "llm_api_key", ""):
        try:
            skeleton = _call_route_strategist_llm(strategy_state)
            evaluation_mode = "llm"
        except Exception as exc:
            print(f"[GRAPH] Route Strategist LLM failed, using fallback skeleton: {exc}")
    if skeleton is None:
        skeleton = _fallback_itinerary_skeleton(strategy_state)
    route_strategy = {
        "itinerary_skeleton": skeleton.model_dump(mode="json"),
        "evaluation_mode": evaluation_mode,
        "diagnostics": {
            "actor": "Route Strategist",
            "status": "completed",
            "day_count": len(skeleton.days),
            "decision_count": len(skeleton.global_decisions) + sum(len(day.day_decisions) for day in skeleton.days),
            "route_experience_cards": len(strategy_state.get("route_experience_cards") or []),
        },
    }
    result = {
        **route_result,
        "route_strategy": route_strategy,
        "current_step": "route_strategy_done",
    }
    all_decisions = [
        *skeleton.global_decisions,
        *(decision for day in skeleton.days for decision in day.day_decisions),
    ]
    evidence_refs = [
        fact_id
        for decision in all_decisions
        for fact_id in decision.evidence_fact_ids
    ]
    actor_run = _new_actor_run(
        actor_name="Route Strategist",
        goal="Make semantic keep/degrade/drop decisions before scheduling.",
        summary=f"built {len(skeleton.days)} skeleton days with {route_strategy['diagnostics']['decision_count']} decisions",
        reason=skeleton.overall_strategy or "Used evidence and route experience to produce an itinerary skeleton.",
        decision={
            "action": "build_itinerary_skeleton",
            "day_count": len(skeleton.days),
            "decision_count": route_strategy["diagnostics"]["decision_count"],
            "warnings": list(skeleton.warnings or []),
        },
        evidence_refs=evidence_refs,
        confidence=max([decision.confidence for decision in all_decisions], default=None),
        evaluation_mode=evaluation_mode,
        current_step="route_strategy_done",
    )
    _attach_actor_run(
        state,
        result,
        actor_run,
        decision_event={
            "kind": "route_strategy",
            "agent_name": "Route Strategist",
            "day_count": len(skeleton.days),
            "decision_count": route_strategy["diagnostics"]["decision_count"],
        },
    )
    return result
