from __future__ import annotations

from typing import Any, Dict

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run, timed_actor_node
from ...services.travel_orchestrator_agent import orchestrate_next_agent
from ...graph.nodes import _attach_actor_run, _copy_travel_orchestration, build_working_context


@timed_actor_node("Travel Orchestrator")
def travel_orchestrator_node(state: TripPlannerState) -> Dict[str, Any]:
    """Route to the next specialist actor from Working Context."""

    print("[GRAPH] running Travel Orchestrator Agent...")
    working_context = build_working_context(state)
    result = orchestrate_next_agent(working_context=working_context)
    travel_orchestration = result.to_state()
    decision = travel_orchestration.get("decision") if isinstance(travel_orchestration.get("decision"), dict) else {}
    node_result: dict[str, Any] = {
        "travel_orchestration": travel_orchestration,
        "current_step": "travel_orchestrated",
    }
    actor_run = _new_actor_run(
        actor_name="Travel Orchestrator",
        goal="Route the next specialist actor from Working Context.",
        summary=f"next actor: {decision.get('next_agent') or 'unknown'}",
        reason=decision.get("reason") or "Routed the next actor from Working Context.",
        decision={
            "action": "route_next_actor",
            "next_agent": decision.get("next_agent"),
            "required_context_gaps": list(decision.get("required_context_gaps") or []),
            "blocked_by": list(decision.get("blocked_by") or []),
        },
        confidence=decision.get("confidence"),
        evaluation_mode=travel_orchestration.get("evaluation_mode"),
        next_actor_hint=decision.get("next_agent"),
        current_step="travel_orchestrated",
    )
    _attach_actor_run(
        state,
        node_result,
        actor_run,
        decision_event={
            "kind": "travel_orchestrated",
            "agent_name": "Travel Orchestrator",
            "next_agent": decision.get("next_agent"),
            "confidence": decision.get("confidence"),
            "evaluation_mode": travel_orchestration.get("evaluation_mode"),
            "reason": decision.get("reason"),
        },
    )
    return node_result


def travel_orchestrator_router(state: TripPlannerState) -> str:
    orchestration = _copy_travel_orchestration(state)
    decision = orchestration.get("decision") if isinstance(orchestration.get("decision"), dict) else {}
    next_agent = decision.get("next_agent")
    if next_agent == "info_scout":
        return "info_scout_agent"
    if next_agent == "route_strategist":
        return "route_strategist_agent"
    if next_agent == "hybrid_scheduler":
        return "hybrid_scheduler_agent"
    if next_agent == "quality_critic":
        return "quality_critic_agent"
    if next_agent == "finish":
        return "END"
    return "router_warning"
