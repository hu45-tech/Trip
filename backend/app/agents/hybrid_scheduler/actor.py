from __future__ import annotations

from typing import Any, Dict

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run, timed_actor_node
from ...graph.contracts import ItinerarySkeleton
from ...graph.nodes import (
    _attach_actor_run,
    _copy_route_strategy,
    route_experience_postschedule_node,
    schedule_plan_node,
)
from ..route_strategist.actor import _fallback_itinerary_skeleton, _skeleton_to_trip_plan_draft
from .rhythm import apply_rhythm_aware_schedule


@timed_actor_node("Hybrid Scheduler")
def hybrid_scheduler_agent_node(state: TripPlannerState) -> Dict[str, Any]:
    print("[GRAPH] running Hybrid Scheduler Agent...")
    scheduler_state = dict(state)
    if not isinstance(scheduler_state.get("final_plan"), dict):
        strategy = _copy_route_strategy(scheduler_state)
        skeleton_payload = (strategy.get("itinerary_skeleton") if isinstance(strategy, dict) else None) or {}
        try:
            skeleton = ItinerarySkeleton.model_validate(skeleton_payload)
            scheduler_state["final_plan"] = _skeleton_to_trip_plan_draft(skeleton, scheduler_state)
        except Exception as exc:
            print(f"[GRAPH] Skeleton adapter failed, using fallback skeleton: {exc}")
            skeleton = _fallback_itinerary_skeleton(scheduler_state)
            scheduler_state["final_plan"] = _skeleton_to_trip_plan_draft(skeleton, scheduler_state)

    schedule_result = schedule_plan_node(scheduler_state)
    rhythm_assessments: list[dict[str, Any]] = []
    rhythm_notes: list[str] = []
    if isinstance(schedule_result.get("final_plan"), dict):
        rhythm_plan, rhythm_assessments, rhythm_notes = apply_rhythm_aware_schedule(schedule_result["final_plan"], scheduler_state)
        schedule_result["final_plan"] = rhythm_plan
        if rhythm_notes:
            schedule_result["schedule_notes"] = [*list(schedule_result.get("schedule_notes") or []), *rhythm_notes]
    post_state = {**scheduler_state, **schedule_result}
    post_result = route_experience_postschedule_node(post_state)
    final_plan = post_result.get("final_plan") or schedule_result.get("final_plan")
    result = {
        **schedule_result,
        **post_result,
        "final_plan": final_plan,
        "scheduled_plan": final_plan if isinstance(final_plan, dict) else None,
        "schedule_applied": bool(schedule_result.get("schedule_applied")),
        "schedule_notes": list(schedule_result.get("schedule_notes") or []),
        "rhythm_assessments": rhythm_assessments,
        "current_step": "hybrid_scheduled",
    }
    final_days = final_plan.get("days") if isinstance(final_plan, dict) else []
    actor_run = _new_actor_run(
        actor_name="Hybrid Scheduler",
        goal="Convert the route skeleton into an executable timeline.",
        summary=f"scheduled {len(final_days or [])} days with {len(result['schedule_notes'])} warnings",
        reason="Applied deterministic scheduling rules and recorded post-schedule route experience notes.",
        status="completed" if result["schedule_applied"] else "partial",
        decision={
            "action": "schedule_timeline",
            "schedule_applied": result["schedule_applied"],
            "schedule_notes": list(result["schedule_notes"]),
            "rhythm_assessments": rhythm_assessments,
            "route_experience_cards": len(result.get("route_experience_cards") or []),
        },
        current_step="hybrid_scheduled",
    )
    _attach_actor_run(
        scheduler_state,
        result,
        actor_run,
        decision_event={
            "kind": "hybrid_scheduled",
            "agent_name": "Hybrid Scheduler",
            "schedule_applied": result["schedule_applied"],
            "schedule_notes": len(result["schedule_notes"]),
            "rhythm_extensions": sum(1 for item in rhythm_assessments if item.get("extended")),
            "route_experience_cards": len(result.get("route_experience_cards") or []),
        },
    )
    return result
