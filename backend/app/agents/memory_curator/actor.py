from __future__ import annotations

from typing import Any, Dict

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run, timed_actor_node
from ...services.memory_curator_agent import curate_memory_context
from ...graph.nodes import _attach_actor_run


@timed_actor_node("Memory Curator")
def memory_curator_node(state: TripPlannerState) -> Dict[str, Any]:
    """Run the explicit Memory Curator Agent before tool-facing actors."""

    print("[GRAPH] running Memory Curator Agent...")
    request = state["request"]
    candidates = list(state.get("memory_candidates") or [])
    result = curate_memory_context(request=request, memory_candidates=candidates)
    memory_context = result.to_state()
    prompt_summary = memory_context.get("prompt_summary") or state.get("inferred_preferences") or ""
    node_result: dict[str, Any] = {
        "memory_context": memory_context,
        "memory_summary": prompt_summary,
        "inferred_preferences": prompt_summary,
        "current_step": "memory_curated",
    }
    selected = memory_context.get("selected_memories") or []
    suppressed = memory_context.get("suppressed_memories") or []
    conflicts = memory_context.get("conflicts") or []
    diagnostics = memory_context.get("diagnostics") if isinstance(memory_context.get("diagnostics"), dict) else {}
    actor_run = _new_actor_run(
        actor_name="Memory Curator",
        goal="Resolve behavior memory conflicts before tool and planning actors.",
        summary=f"selected {len(selected)} behavior memories, suppressed {len(suppressed)}",
        reason=diagnostics.get("reason") or "Curated behavior memory before injecting it into Working Context.",
        decision={
            "action": "curate_memory_context",
            "selected_count": len(selected),
            "suppressed_count": len(suppressed),
            "conflict_count": len(conflicts),
        },
        evidence_refs=[
            str(item.get("memory_id"))
            for item in selected
            if isinstance(item, dict) and item.get("memory_id")
        ],
        evaluation_mode=memory_context.get("evaluation_mode"),
        current_step="memory_curated",
    )
    _attach_actor_run(
        state,
        node_result,
        actor_run,
        decision_event={
            "kind": "memory_curated",
            "agent_name": "Memory Curator",
            "evaluation_mode": memory_context.get("evaluation_mode"),
            "selected_count": len(selected),
            "suppressed_count": len(suppressed),
            "conflict_count": len(conflicts),
        },
    )
    return node_result
