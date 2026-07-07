from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run, _print_actor_timing_done, _start_actor_timer
from ...graph.contracts import (
    INFO_GATHERING_TOOL_NAMES,
    REQUIRED_INFO_TOOL_BY_FLAG,
    InfoScoutPlan,
    InfoScoutStage,
    InfoScoutToolCall,
)
from ...graph.nodes import (
    _attach_actor_run,
    _build_working_context,
    _compact_working_context_for_planner,
    _default_sop_completed,
    _default_sop_required,
    _execute_capability_tool_with_input,
    _extract_json_object,
    _failed_info_tool_names,
    _merge_tool_result_into_state,
    _missing_required_tool_names,
    _optional_info_tool_allowed,
    _should_search_local_events,
    _tool_input_for_step,
    all_required_sop_completed,
    create_llm,
    get_settings,
)


def _info_scout_failure_text(tool_name: str) -> str:
    return {
        "search_attractions_tool": "Attraction lookup failed.",
        "query_weather_tool": "Weather lookup failed.",
        "search_hotels_tool": "Hotel lookup failed.",
        "search_restaurants_tool": "Restaurant lookup failed.",
        "search_local_events_tool": "Local events lookup failed.",
        "estimate_transit_time_tool": "Transit estimation failed.",
    }.get(tool_name, "Tool execution failed.")


def _call_id_for_info_scout(plan_id: int, stage_index: int, call_index: int, call: InfoScoutToolCall) -> str:
    digest = hashlib.sha1(
        json.dumps(
            {
                "plan_id": plan_id,
                "stage_index": stage_index,
                "call_index": call_index,
                "tool_name": call.tool_name,
                "tool_input": call.tool_input,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:10]
    return f"info-scout:{plan_id}:{stage_index}:{call.tool_name}:{digest}"


def _rule_based_info_scout_plan(state: TripPlannerState) -> InfoScoutPlan:
    stages: list[InfoScoutStage] = []
    required = state.get("sop_required") or _default_sop_required(state["request"])
    completed = state.get("sop_completed") or _default_sop_completed()
    failed_tools = _failed_info_tool_names(state)
    first_stage_calls: list[InfoScoutToolCall] = []

    for required_key, (completed_key, tool_name) in REQUIRED_INFO_TOOL_BY_FLAG.items():
        if tool_name == "estimate_transit_time_tool":
            continue
        if required.get(required_key) and not completed.get(completed_key) and tool_name not in failed_tools:
            first_stage_calls.append(
                InfoScoutToolCall(
                    tool_name=tool_name,
                    tool_input=_tool_input_for_step(tool_name, state),
                    purpose=f"Collect required evidence for {required_key}.",
                )
            )

    if first_stage_calls:
        stages.append(InfoScoutStage(stage_id="required_context", parallel_calls=first_stage_calls))

    if required.get("transit_required") and not completed.get("transit_done") and "estimate_transit_time_tool" not in failed_tools:
        stages.append(
            InfoScoutStage(
                stage_id="transit_after_candidates",
                parallel_calls=[
                    InfoScoutToolCall(
                        tool_name="estimate_transit_time_tool",
                        tool_input=_tool_input_for_step("estimate_transit_time_tool", state),
                        purpose="Collect transit feasibility after attraction or hotel candidates exist.",
                    )
                ],
                depends_on_evidence=["attraction_candidate", "hotel_candidate"],
            )
        )

    if _should_search_local_events(state) and "search_local_events_tool" not in failed_tools:
        stages.append(
            InfoScoutStage(
                stage_id="optional_enrichment",
                parallel_calls=[
                    InfoScoutToolCall(
                        tool_name="search_local_events_tool",
                        tool_input=_tool_input_for_step("search_local_events_tool", state),
                        purpose="Collect optional local events as non-blocking enrichment.",
                    )
                ],
            )
        )

    return InfoScoutPlan(
        stages=stages,
        reason="LLM unavailable or guarded; using required evidence collection plan.",
        ready_after_execution=not bool(stages),
    )


def _build_info_scout_plan_prompt(state: TripPlannerState) -> list[Any]:
    request = state["request"]
    working_context = _build_working_context(state)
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
        },
        "working_context": _compact_working_context_for_planner(working_context),
        "sop_required": state.get("sop_required") or {},
        "sop_completed": state.get("sop_completed") or {},
        "valid_tool_names": sorted(INFO_GATHERING_TOOL_NAMES),
        "contract": {
            "role": "Info Scout only plans tool execution. It does not call tools and does not plan the itinerary.",
            "stage_rule": "Stages run serially; parallel_calls in one stage run via Send fan-out.",
            "transit_rule": "estimate_transit_time_tool must be in a later stage when it depends on attraction/hotel evidence.",
            "meal_rule": "search_restaurants_tool provides the only grounded restaurant candidates for meals.",
        },
    }
    system_prompt = (
        "You are Info Scout Agent. Return only an InfoScoutPlan JSON. "
        "Plan evidence collection tools; do not invent tool results and do not generate an itinerary. "
        "Never skip required tools, including restaurant evidence. Use local events only as optional enrichment."
    )
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
    ]


def _call_info_scout_llm_plan(state: TripPlannerState) -> InfoScoutPlan:
    llm = create_llm()
    response = llm.invoke(_build_info_scout_plan_prompt(state))
    payload = _extract_json_object(str(response.content))
    if not isinstance(payload, dict):
        raise ValueError("Info Scout LLM did not return a JSON object.")
    return InfoScoutPlan.model_validate(payload)


def _sanitize_tool_input(tool_name: str, state: TripPlannerState, proposed: dict[str, Any] | None) -> dict[str, Any]:
    default_input = _tool_input_for_step(tool_name, state)
    if not isinstance(proposed, dict) or not proposed:
        return default_input
    merged = {**default_input, **proposed}
    if tool_name in {"search_hotels_tool", "search_restaurants_tool"}:
        merged["intent_profile"] = default_input.get("intent_profile") or {}
    if tool_name == "search_restaurants_tool":
        merged["party_size"] = default_input["party_size"]
    return merged


def _sanitize_info_scout_plan(state: TripPlannerState, plan: InfoScoutPlan) -> InfoScoutPlan:
    fallback = _rule_based_info_scout_plan(state)
    required_missing = _missing_required_tool_names(state)
    planned_required = {
        call.tool_name
        for stage in plan.stages
        for call in stage.parallel_calls
        if call.tool_name in required_missing
    }
    sanitized_stages: list[InfoScoutStage] = []
    for stage in plan.stages:
        calls: list[InfoScoutToolCall] = []
        for call in stage.parallel_calls:
            if call.tool_name not in INFO_GATHERING_TOOL_NAMES:
                continue
            if call.tool_name == "search_local_events_tool" and not _optional_info_tool_allowed(state, call.tool_name):
                continue
            if call.tool_name == "estimate_transit_time_tool":
                continue
            calls.append(
                InfoScoutToolCall(
                    tool_name=call.tool_name,
                    tool_input=_sanitize_tool_input(call.tool_name, state, call.tool_input),
                    purpose=call.purpose,
                )
            )
        if calls:
            sanitized_stages.append(
                InfoScoutStage(
                    stage_id=stage.stage_id or f"stage_{len(sanitized_stages)}",
                    parallel_calls=calls,
                    depends_on_evidence=list(stage.depends_on_evidence or []),
                )
            )

    if required_missing and not required_missing.issubset(planned_required):
        sanitized_stages = [*fallback.stages, *sanitized_stages]

    needs_transit = "estimate_transit_time_tool" in required_missing
    has_transit = any(
        call.tool_name == "estimate_transit_time_tool"
        for stage in sanitized_stages
        for call in stage.parallel_calls
    )
    if needs_transit and not has_transit:
        sanitized_stages.extend(
            [
                stage
                for stage in fallback.stages
                if any(call.tool_name == "estimate_transit_time_tool" for call in stage.parallel_calls)
            ]
        )

    deduped_stages: list[InfoScoutStage] = []
    seen_tools: set[str] = set()
    for stage in sanitized_stages:
        calls = []
        for call in stage.parallel_calls:
            if call.tool_name in seen_tools:
                continue
            seen_tools.add(call.tool_name)
            calls.append(call)
        if calls:
            deduped_stages.append(
                InfoScoutStage(
                    stage_id=stage.stage_id,
                    parallel_calls=calls,
                    depends_on_evidence=list(stage.depends_on_evidence or []),
                )
            )

    return InfoScoutPlan(
        stages=deduped_stages,
        reason=plan.reason or fallback.reason,
        ready_after_execution=not bool(deduped_stages) and all_required_sop_completed(state),
    )


def info_scout_agent_node(state: TripPlannerState) -> Dict[str, Any]:
    """Plan Info Scout tool execution; actual tools run via Send workers."""

    existing_plan = state.get("info_scout_plan")
    stage_index = int(state.get("info_scout_stage_index", 0) or 0)
    if isinstance(existing_plan, dict) and stage_index < len(existing_plan.get("stages") or []):
        return {"current_step": "info_scout_dispatch_ready"}

    settings = get_settings()
    plan: InfoScoutPlan | None = None
    evaluation_mode = "fallback"
    if bool(getattr(settings, "info_scout_use_llm", True)) and getattr(settings, "llm_api_key", ""):
        try:
            plan = _sanitize_info_scout_plan(state, _call_info_scout_llm_plan(state))
            evaluation_mode = "llm"
        except Exception as exc:
            print(f"[GRAPH] Info Scout LLM plan failed, using fallback: {exc}")
    if plan is None:
        plan = _rule_based_info_scout_plan(state)

    plan_id = int(state.get("info_scout_plan_id", 0) or 0) + 1
    actor_started_at = _start_actor_timer("Info Scout")
    actor_timing = dict(state.get("actor_timing") or {})
    actor_timing["info_scout_started_at"] = actor_started_at
    actor_timing["info_scout_plan_id"] = plan_id
    result = {
        "info_scout_plan": plan.model_dump(mode="json"),
        "info_scout_plan_id": plan_id,
        "info_scout_stage_index": 0,
        "info_scout_processed_call_ids": list(state.get("info_scout_processed_call_ids") or []),
        "actor_timing": actor_timing,
        "current_step": "info_scout_planned",
    }
    planned_tools = [
        call.tool_name
        for stage in plan.stages
        for call in stage.parallel_calls
    ]
    actor_run = _new_actor_run(
        actor_name="Info Scout",
        goal="Plan evidence collection without generating the itinerary.",
        summary=f"planned {len(plan.stages)} stages and {len(planned_tools)} tool calls",
        reason=plan.reason or "Prepared a guarded tool execution plan from Working Context.",
        decision={
            "action": "plan_evidence_collection",
            "stage_count": len(plan.stages),
            "tool_names": planned_tools,
            "ready_after_execution": plan.ready_after_execution,
        },
        evaluation_mode=evaluation_mode,
        current_step="info_scout_planned",
    )
    _attach_actor_run(
        state,
        result,
        actor_run,
        decision_event={
            "kind": "info_scout_planned",
            "agent_name": "Info Scout",
            "stage_count": len(plan.stages),
            "reason": plan.reason,
        },
    )
    return result


def info_scout_dispatch_router(state: TripPlannerState):
    plan = state.get("info_scout_plan") if isinstance(state.get("info_scout_plan"), dict) else {}
    stages = list(plan.get("stages") or [])
    plan_id = int(state.get("info_scout_plan_id", 0) or 0)
    stage_index = int(state.get("info_scout_stage_index", 0) or 0)
    if stage_index >= len(stages):
        return "info_scout_collect"
    stage = stages[stage_index] if isinstance(stages[stage_index], dict) else {}
    sends = []
    for call_index, raw_call in enumerate(stage.get("parallel_calls") or []):
        if not isinstance(raw_call, dict):
            continue
        call = InfoScoutToolCall.model_validate(raw_call)
        if call.tool_name == "estimate_transit_time_tool":
            call.tool_input = _tool_input_for_step("estimate_transit_time_tool", state)
        call_id = _call_id_for_info_scout(plan_id, stage_index, call_index, call)
        sends.append(
            Send(
                "info_scout_tool_worker",
                {
                    **state,
                    "info_scout_worker_call": {
                        "plan_id": plan_id,
                        "call_id": call_id,
                        "stage_index": stage_index,
                        **call.model_dump(mode="json"),
                    },
                },
            )
        )
    return sends or "info_scout_collect"


def info_scout_tool_worker_node(state: TripPlannerState) -> Dict[str, Any]:
    call = state.get("info_scout_worker_call") if isinstance(state.get("info_scout_worker_call"), dict) else {}
    tool_name = str(call.get("tool_name") or "")
    tool_input = dict(call.get("tool_input") or {})
    reason = str(call.get("purpose") or "Info Scout evidence collection.")
    tool_result = _execute_capability_tool_with_input(
        tool_name=tool_name,
        tool_input=tool_input,
        failure_text=_info_scout_failure_text(tool_name),
        reason=reason,
    )
    return {
        "info_scout_worker_results": [
            {
                "plan_id": int(call.get("plan_id", 0) or 0),
                "call_id": str(call.get("call_id") or ""),
                "stage_index": int(call.get("stage_index", 0) or 0),
                "tool_name": tool_name,
                "tool_result": tool_result,
            }
        ],
    }


def info_scout_collect_node(state: TripPlannerState) -> Dict[str, Any]:
    current_plan_id = int(state.get("info_scout_plan_id", 0) or 0)
    processed = set(state.get("info_scout_processed_call_ids") or [])
    worker_results = [
        item
        for item in list(state.get("info_scout_worker_results") or [])
        if (
            isinstance(item, dict)
            and int(item.get("plan_id", -1) or -1) == current_plan_id
            and item.get("call_id")
            and item.get("call_id") not in processed
        )
    ]
    result: dict[str, Any] = {}
    merged_state = dict(state)
    for item in worker_results:
        tool_result = item.get("tool_result") if isinstance(item.get("tool_result"), dict) else {}
        merge_result = _merge_tool_result_into_state(merged_state, tool_result, increment_loop=True)
        merged_state.update(merge_result)
        processed.add(str(item.get("call_id")))

    plan = state.get("info_scout_plan") if isinstance(state.get("info_scout_plan"), dict) else {}
    stage_index = int(state.get("info_scout_stage_index", 0) or 0) + 1
    result.update(
        {
            "gathered_context": merged_state.get("gathered_context", state.get("gathered_context")),
            "evidence_facts": merged_state.get("evidence_facts", state.get("evidence_facts")),
            "sop_completed": merged_state.get("sop_completed", state.get("sop_completed")),
            "sop_required": merged_state.get("sop_required", state.get("sop_required")),
            "candidate_filter_notes": merged_state.get("candidate_filter_notes", state.get("candidate_filter_notes")),
            "tool_call_history": merged_state.get("tool_call_history", state.get("tool_call_history")),
            "context_summary": merged_state.get("context_summary", state.get("context_summary", "")),
            "ready_for_planning": all_required_sop_completed(merged_state),
            "loop_count": merged_state.get("loop_count", state.get("loop_count", 0)),
            "info_scout_stage_index": stage_index,
            "info_scout_processed_call_ids": sorted(processed),
            "current_step": "info_scout_stage_collected",
        }
    )
    for legacy_key in ("attractions_data", "weather_data", "hotel_data", "decision_ledger"):
        if legacy_key in merged_state:
            result[legacy_key] = merged_state[legacy_key]
    evidence_facts = [
        item for item in list(result.get("evidence_facts") or []) if isinstance(item, dict)
    ]
    remaining_stages = max(0, len(plan.get("stages") or []) - stage_index)
    actor_timing = dict(state.get("actor_timing") or {})
    actor_started_at = actor_timing.get("info_scout_started_at")
    if actor_started_at is not None and int(actor_timing.get("info_scout_plan_id", current_plan_id) or 0) == current_plan_id:
        timing_status = "done" if remaining_stages == 0 else "partial"
        _print_actor_timing_done(
            "Info Scout",
            actor_started_at,
            status=timing_status,
            current_step=result["current_step"],
            extra=f"stage={stage_index - 1} remaining_stages={remaining_stages}",
        )
        if remaining_stages == 0:
            actor_timing.pop("info_scout_started_at", None)
            actor_timing.pop("info_scout_plan_id", None)
        result["actor_timing"] = actor_timing
    actor_run = _new_actor_run(
        actor_name="Info Scout",
        goal="Collect normalized travel evidence from approved tools.",
        summary=f"collected {len(evidence_facts)} evidence facts after stage {stage_index - 1}",
        reason=result.get("context_summary") or "Merged tool worker results into unified EvidenceFact context.",
        status="completed" if result["ready_for_planning"] else "partial",
        decision={
            "action": "collect_evidence",
            "stage_index": stage_index - 1,
            "tool_calls": len(worker_results),
            "ready_for_planning": result["ready_for_planning"],
            "remaining_stages": max(0, len(plan.get("stages") or []) - stage_index),
        },
        evidence_refs=[
            str(item.get("fact_id"))
            for item in evidence_facts
            if item.get("fact_id")
        ],
        current_step="info_scout_stage_collected",
    )
    _attach_actor_run(
        state,
        result,
        actor_run,
        decision_event={
            "kind": "info_scout_evidence",
            "agent_name": "Info Scout",
            "stage_index": stage_index - 1,
            "tool_calls": len(worker_results),
            "ready_for_planning": result["ready_for_planning"],
            "remaining_stages": remaining_stages,
        },
    )
    return result


def info_scout_collect_router(state: TripPlannerState) -> str:
    plan = state.get("info_scout_plan") if isinstance(state.get("info_scout_plan"), dict) else {}
    stages = list(plan.get("stages") or [])
    stage_index = int(state.get("info_scout_stage_index", 0) or 0)
    if stage_index < len(stages):
        return "info_scout_agent"
    return "travel_orchestrator"
