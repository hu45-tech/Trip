from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run
from ...graph.contracts import (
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


def _default_skeleton_meals() -> list[SkeletonMeal]:
    return [
        SkeletonMeal(type="breakfast", name="早餐", estimated_cost=30, reason="Required daily meal."),
        SkeletonMeal(type="lunch", name="午餐", estimated_cost=60, reason="Required daily meal."),
        SkeletonMeal(type="dinner", name="晚餐", estimated_cost=80, reason="Required daily meal."),
    ]


def _fallback_itinerary_skeleton(state: TripPlannerState) -> ItinerarySkeleton:
    request = state["request"]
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
        ]
        if not day_items and attraction_candidates:
            day_items = attraction_candidates[: min(2, len(attraction_candidates))]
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
                hotel_candidate=hotel_candidates[min(day_index, len(hotel_candidates) - 1)] if hotel_candidates else None,
                ordered_items=[*day_items, *backup_items],
                meals=_default_skeleton_meals(),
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
            "transportation": request.transportation,
            "accommodation": request.accommodation,
            "preferences": list(request.preferences or []),
            "free_text_input": getattr(request, "free_text_input", "") or "",
        },
        "working_context": _compact_working_context_for_planner(_build_working_context(state)),
        "contract": "Return ItinerarySkeleton JSON only. Do not include timeline/start_time/end_time. Use keep/degrade/drop/reserve_as_backup semantic decisions.",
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
    return ItinerarySkeleton.model_validate(parsed)


def _skeleton_to_trip_plan_draft(skeleton: ItinerarySkeleton, state: TripPlannerState) -> dict[str, Any]:
    request = state["request"]
    days: list[dict[str, Any]] = []
    warnings = list(skeleton.warnings or [])
    for day in skeleton.days:
        attractions = []
        for item in sorted(day.ordered_items, key=lambda candidate: candidate.priority, reverse=True):
            if item.item_type not in {"attraction", "local_event"}:
                continue
            if item.decision in {"drop", "degrade", "reserve_as_backup"}:
                warnings.append(f"{item.name}: {item.decision} - {item.reason}")
                continue
            raw = dict(item.raw_data or {})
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
        if day.hotel_candidate and not _is_no_hotel_accommodation(request.accommodation):
            raw_hotel = dict(day.hotel_candidate.raw_data or {})
            hotel = {
                "name": day.hotel_candidate.name,
                "address": str(raw_hotel.get("address") or request.city),
                "location": day.hotel_candidate.location or raw_hotel.get("location"),
                "price_range": str(raw_hotel.get("price_range") or ""),
                "rating": str(raw_hotel.get("rating") or ""),
                "distance": str(raw_hotel.get("distance") or ""),
                "type": str(raw_hotel.get("type") or request.accommodation),
                "estimated_cost": int(raw_hotel.get("estimated_cost") or 0),
            }
        days.append(
            {
                "date": day.date,
                "day_index": day.day_index,
                "description": day.theme,
                "transportation": day.transportation,
                "accommodation": day.accommodation,
                "hotel": hotel,
                "attractions": attractions,
                "meals": [
                    {
                        "type": meal.type,
                        "name": meal.name,
                        "description": meal.reason or meal.name,
                        "estimated_cost": meal.estimated_cost,
                    }
                    for meal in day.meals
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
