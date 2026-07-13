"""LangGraph node implementations for the trip planner."""

from typing import Dict, Any, Literal
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from .state import TripPlannerState
from .contracts import (
    INFO_GATHERING_TOOL_NAMES,
    REQUIRED_INFO_TOOL_BY_FLAG,
    InfoGatheringDecision,
    InfoScoutPlan,
    InfoScoutStage,
    InfoScoutToolCall,
    ItinerarySkeleton,
    QualityIssue,
    QualityReport,
    RepairAction,
    RouteSemanticDecision,
    SkeletonCandidate,
    SkeletonDay,
    SkeletonMeal,
)
from .actor_runtime import (
    _actor_run_to_decision_ledger_entry,
    _append_actor_runs,
    _append_decision_ledger,
    _copy_actor_runs,
    _copy_decision_ledger,
    _new_actor_run,
    _new_decision_ledger_entry,
)
from .travel_intent import build_travel_intent_profile
from ..agents.tools import get_capability_tool
from ..config import build_langchain_run_config, get_observability_status, get_settings
from ..db.session import SessionLocal
from ..services.route_experience_service import (
    build_postschedule_route_decision_points,
    build_preplan_route_decision_points,
    retrieve_route_experience_cards,
    route_cards_to_evidence_facts,
)
from ..services.scheduler_service import ScheduleConfig, schedule_day_plan
import hashlib
import json
import re


__all__ = [
    "INFO_GATHERING_TOOL_NAMES",
    "REQUIRED_INFO_TOOL_BY_FLAG",
    "InfoGatheringDecision",
    "InfoScoutPlan",
    "InfoScoutStage",
    "InfoScoutToolCall",
    "ItinerarySkeleton",
    "QualityIssue",
    "QualityReport",
    "RepairAction",
    "RouteSemanticDecision",
    "SkeletonCandidate",
    "SkeletonDay",
    "SkeletonMeal",
    "_new_actor_run",
]


def create_llm():
    """Create the configured chat model."""
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    run_config = build_langchain_run_config("Trip Planner LLM", model=settings.llm_model)
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0.7,
        tags=run_config["tags"],
        metadata=run_config["metadata"],
    ).with_config(run_config)


def _get_capability_tool(tool_name: str):
    """Resolve a capability tool from the shared registry."""
    return get_capability_tool(tool_name)


LOCAL_EVENT_HINTS = ("展", "展览", "exhibition", "演出", "音乐", "亲子", "活动", "show", "live", "event")
LOW_TRANSIT_HINTS = ("relaxed", "easy", "slow", "轻松", "不折腾", "老人", "小孩", "带娃", "少走路", "less walking")
NO_HOTEL_HINTS = ("no hotel", "no accommodation", "same day return", "day trip", "无需住宿", "无须住宿", "不住宿", "不住酒店")
TRANSIT_MODE_HINTS = ("public transport", "transit", "metro", "subway", "bus", "shuttle", "公共交通", "公交", "地铁", "巴士")
TRANSIT_TOOL_HINTS = ("transit time", "commute", "route", "transfer", "less walking", "交通时间", "交通测算", "交通时间过滤", "通勤", "路线", "转场")


def _is_no_hotel_accommodation(accommodation: Any) -> bool:
    return any(keyword in str(accommodation or "").lower() for keyword in NO_HOTEL_HINTS)


def _request_wants_local_events(request: Any) -> bool:
    trigger_hints = LOCAL_EVENT_HINTS + (
        "festival",
        "performance",
        "music",
        "children",
        "activity",
    )
    haystack = " ".join(_iter_request_signal_texts(request)).lower()
    return any(keyword.lower() in haystack for keyword in trigger_hints)


def _iter_plan_draft_texts(plan_draft: Any) -> list[str]:
    if not plan_draft:
        return []
    fields = ("required_sop", "optional_tools", "day_outline", "assumptions", "risk_notes", "plan_feedback_summary")
    texts: list[str] = []
    for field in fields:
        value = getattr(plan_draft, field, None)
        if isinstance(value, list):
            texts.extend(str(item) for item in value if str(item).strip())
        elif value:
            texts.append(str(value))
    return texts


def _iter_request_signal_texts(request: Any) -> list[str]:
    texts = [
        " ".join(str(preference) for preference in (getattr(request, "preferences", []) or [])),
        str(getattr(request, "free_text_input", "") or ""),
        str(getattr(request, "transportation", "") or ""),
        str(getattr(request, "accommodation", "") or ""),
    ]
    texts.extend(str(item) for item in (getattr(request, "accepted_plan_feedbacks", []) or []))
    texts.extend(_iter_plan_draft_texts(getattr(request, "approved_plan_draft", None)))
    return [text for text in texts if text.strip()]


def _request_wants_transit_evidence(request: Any) -> bool:
    haystack = " ".join(_iter_request_signal_texts(request)).lower()
    if any(keyword.lower() in haystack for keyword in (*LOW_TRANSIT_HINTS, *TRANSIT_MODE_HINTS, *TRANSIT_TOOL_HINTS)):
        return True
    max_walking_time = getattr(request, "max_walking_time", None)
    try:
        return max_walking_time is not None and int(max_walking_time) <= 20
    except (TypeError, ValueError):
        return False


def _iter_local_event_signal_texts(state: TripPlannerState) -> list[str]:
    request = state["request"]
    texts = [
        *_iter_request_signal_texts(request),
        str(state.get("inferred_preferences") or ""),
        str(state.get("memory_summary") or ""),
    ]
    return [text for text in texts if text.strip()]

def _has_local_event_interest_signal(state: TripPlannerState) -> bool:
    hints = (
        "expo",
        "exhibition",
        "gallery",
        "museum",
        "show",
        "live",
        "event",
        "concert",
        "festival",
        "performance",
        "music",
        "family",
        "kids",
        "children",
    )
    return any(any(hint in text.lower() for hint in hints) for text in _iter_local_event_signal_texts(state))


def _has_slow_pace_signal(state: TripPlannerState) -> bool:
    hints = LOW_TRANSIT_HINTS + ("slow travel", "light pace", "citywalk")
    return any(any(hint in text.lower() for hint in hints) for text in _iter_local_event_signal_texts(state))


def _extract_local_event_interest_keywords(state: TripPlannerState) -> list[str]:
    keyword_groups = {
        "exhibition": ("expo", "exhibition", "gallery", "museum"),
        "performance": ("show", "live", "event", "performance"),
        "music": ("music", "concert", "festival"),
        "family": ("family", "kids", "children"),
    }
    texts = _iter_local_event_signal_texts(state)
    keywords: list[str] = []
    for label, hints in keyword_groups.items():
        if any(any(hint in text.lower() for hint in hints) for text in texts):
            keywords.append(label)

    if keywords:
        return keywords

    request = state["request"]
    fallback_preferences = [str(item).strip() for item in (getattr(request, "preferences", []) or []) if str(item).strip()]
    if fallback_preferences:
        return fallback_preferences[:3]
    return ["local events"]


def _get_local_event_activation_reason(state: TripPlannerState) -> str:
    if _has_slow_pace_signal(state):
        return "slow_pace"
    if _attractions_insufficient(state):
        return "candidate_gap"
    return "interest_match"


def _minimum_attraction_candidates(request: Any) -> int:
    travel_days = max(int(getattr(request, "travel_days", 1) or 1), 1)
    return max(4, travel_days * 2)


def _attractions_insufficient(state: TripPlannerState) -> bool:
    gathered_context = state.get("gathered_context") or {}
    attractions = [item for item in (gathered_context.get("attractions") or []) if isinstance(item, dict)]
    return len(attractions) < _minimum_attraction_candidates(state["request"])


def _should_search_local_events(state: TripPlannerState) -> bool:
    gathered_context = state.get("gathered_context") or {}
    if gathered_context.get("local_events"):
        return False
    return (
        _has_local_event_interest_signal(state)
        or _has_slow_pace_signal(state)
        or _attractions_insufficient(state)
    )


def _default_sop_required(request: Any) -> dict[str, bool]:
    accommodation = str(getattr(request, "accommodation", "") or "")
    hotels_required = bool(accommodation) and not _is_no_hotel_accommodation(accommodation)
    local_events_optional = _request_wants_local_events(request)
    return {
        "weather_required": True,
        "attractions_required": True,
        "hotels_required": hotels_required,
        "restaurants_required": True,
        "transit_required": _request_wants_transit_evidence(request),
        "local_events_optional": local_events_optional,
    }


def _default_sop_completed() -> dict[str, bool]:
    return {
        "weather_done": False,
        "attractions_done": False,
        "hotels_done": False,
        "restaurants_done": False,
        "transit_done": False,
    }


def _default_gathered_context() -> dict[str, Any]:
    return {
        "attractions": [],
        "weather": None,
        "hotels": [],
        "restaurants": [],
        "local_events": [],
        "transit_evidence": [],
    }


def _default_checklist_update(state: TripPlannerState) -> dict[str, bool]:
    completed = state.get("sop_completed") or _default_sop_completed()
    return {
        "weather_done": bool(completed.get("weather_done")),
        "attractions_done": bool(completed.get("attractions_done")),
        "hotels_done": bool(completed.get("hotels_done")),
        "restaurants_done": bool(completed.get("restaurants_done")),
        "transit_done": bool(completed.get("transit_done")),
    }


def _copy_gathered_context(state: TripPlannerState) -> dict[str, Any]:
    current = state.get("gathered_context") or _default_gathered_context()
    return {
        "attractions": list(current.get("attractions") or []),
        "weather": current.get("weather"),
        "hotels": list(current.get("hotels") or []),
        "restaurants": list(current.get("restaurants") or []),
        "local_events": list(current.get("local_events") or []),
        "transit_evidence": list(current.get("transit_evidence") or []),
    }


def _model_to_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json")
    if isinstance(item, dict):
        return item
    return dict(item)


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    if not text:
        return []

    payload = text.strip()
    try:
        if "```json" in payload:
            start = payload.find("```json") + 7
            end = payload.find("```", start)
            payload = payload[start:end].strip()
        elif "```" in payload:
            start = payload.find("```") + 3
            end = payload.find("```", start)
            payload = payload[start:end].strip()
        elif "[" in payload and "]" in payload:
            start = payload.find("[")
            end = payload.rfind("]") + 1
            payload = payload[start:end]
        data = json.loads(payload)
    except Exception:
        return []

    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def _append_tool_history(
    state: TripPlannerState,
    *,
    tool_name: str,
    tool_input: dict[str, Any],
    success: bool,
    summary: str,
    result_count: int = 0,
    reason: str | None = None,
    warning: str | None = None,
) -> list[dict[str, Any]]:
    history = list(state.get("tool_call_history") or [])
    agent_output = state.get("agent_output") or {}
    record = {
        "tool_name": tool_name,
        "tool_input": tool_input,
        "success": success,
        "reason": str(reason if reason is not None else agent_output.get("reasoning_summary") or ""),
        "summary": summary,
        "result_count": result_count,
    }
    if warning:
        record["warning"] = warning
    history.append(record)
    return history


def _normalize_tool_result(
    *,
    tool_name: str,
    tool_input: dict[str, Any],
    raw_result: dict[str, Any] | None,
    failure_text: str,
    reason: str = "",
    warning: str | None = None,
) -> dict[str, Any]:
    """Normalize any capability tool response into one graph-level ToolResult."""
    raw_result = raw_result or {}
    items = [item for item in list(raw_result.get("items") or []) if isinstance(item, dict)]
    merged_warning = warning or raw_result.get("warning")
    text = str(raw_result.get("text") or failure_text)
    return {
        "tool_name": tool_name,
        "tool_input": tool_input,
        "success": bool(items),
        "reason": reason,
        "text": text,
        "items": items,
        "warning": merged_warning,
        "meta": dict(raw_result.get("meta") or {}),
    }


def _execute_capability_tool(
    state: TripPlannerState,
    *,
    tool_name: str,
    failure_text: str,
    reason: str = "",
) -> dict[str, Any]:
    """Call one registered tool and return a normalized ToolResult."""
    tool_input = _tool_input_for_step(tool_name, state)
    try:
        tool = _get_capability_tool(tool_name)
        raw_result = tool.invoke(tool_input)
        tool_result = _normalize_tool_result(
            tool_name=tool_name,
            tool_input=tool_input,
            raw_result=raw_result,
            failure_text=failure_text,
            reason=reason,
        )
    except Exception as exc:
        tool_result = _normalize_tool_result(
            tool_name=tool_name,
            tool_input=tool_input,
            raw_result=None,
            failure_text=failure_text,
            reason=reason,
            warning=f"{tool_name} failed: {exc}",
        )
    return tool_result


def _execute_capability_tool_with_input(
    *,
    tool_name: str,
    tool_input: dict[str, Any],
    failure_text: str,
    reason: str = "",
) -> dict[str, Any]:
    """Call one registered tool with a pre-planned input and return a normalized ToolResult."""

    try:
        tool = _get_capability_tool(tool_name)
        raw_result = tool.invoke(tool_input)
        return _normalize_tool_result(
            tool_name=tool_name,
            tool_input=tool_input,
            raw_result=raw_result,
            failure_text=failure_text,
            reason=reason,
        )
    except Exception as exc:
        return _normalize_tool_result(
            tool_name=tool_name,
            tool_input=tool_input,
            raw_result=None,
            failure_text=failure_text,
            reason=reason,
            warning=f"{tool_name} failed: {exc}",
        )


def _run_capability_tool_node(
    state: TripPlannerState,
    *,
    tool_name: str,
    failure_text: str,
    current_step: str,
) -> dict[str, Any]:
    """Executor-node adapter: call one registered tool and return only ToolResult."""
    tool_result = _execute_capability_tool(
        state,
        tool_name=tool_name,
        failure_text=failure_text,
        reason=str((state.get("agent_output") or {}).get("reasoning_summary") or ""),
    )
    return {
        "last_tool_result": tool_result,
        "router_warning": None,
        "current_step": current_step,
    }


def _append_tool_history_from_result(
    state: TripPlannerState,
    tool_result: dict[str, Any],
) -> list[dict[str, Any]]:
    return _append_tool_history(
        state,
        tool_name=str(tool_result.get("tool_name") or ""),
        tool_input=dict(tool_result.get("tool_input") or {}),
        success=bool(tool_result.get("success")),
        summary=str(tool_result.get("text") or ""),
        result_count=len(tool_result.get("items") or []),
        reason=str(tool_result.get("reason") or ""),
        warning=tool_result.get("warning"),
    )


def _extract_region_tag(address: str) -> str:
    # Region extraction is best-effort; return empty when address format is unknown.
    for marker in (" district", " area", " zone"):
        idx = address.lower().find(marker)
        if idx > 0:
            return address[: idx + len(marker)].strip()
    return ""


def _has_fixed_time_local_events(state: TripPlannerState) -> bool:
    context = state.get("gathered_context") or {}
    local_events = context.get("local_events") or []
    return any(
        isinstance(item, dict)
        and str(item.get("date") or "").strip()
        and str(item.get("time_window") or "").strip()
        for item in local_events
    )


def _derive_transit_required(state: TripPlannerState) -> bool:
    request = state["request"]
    if _request_wants_transit_evidence(request):
        return True
    if _has_fixed_time_local_events(state):
        return True

    context = state.get("gathered_context") or {}
    attractions = context.get("attractions") or []
    hotels = context.get("hotels") or []
    region_tags = {
        _extract_region_tag(str(item.get("address") or ""))
        for item in [*attractions, *hotels]
        if isinstance(item, dict)
    }
    region_tags.discard("")
    return len(region_tags) >= 2


def _build_transit_drop_targets(state: TripPlannerState) -> set[str]:
    context = state.get("gathered_context") or {}
    evidence = context.get("transit_evidence") or []
    return {
        str(item.get("destination_name") or "").strip()
        for item in evidence
        if isinstance(item, dict)
        and item.get("decision") == "drop_candidate"
        and str(item.get("destination_name") or "").strip()
    }


def _filter_planning_candidates(
    state: TripPlannerState,
    *,
    attractions: list[dict[str, Any]],
    local_events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    drop_targets = _build_transit_drop_targets(state)
    if not drop_targets:
        return attractions, local_events

    filtered_local_events = [
        item for item in local_events if str(item.get("name") or "").strip() not in drop_targets
    ]
    filtered_attractions = [
        item for item in attractions if str(item.get("name") or "").strip() not in drop_targets
    ]
    minimum_keep = max(2, int(getattr(state["request"], "travel_days", 1) or 1) + 1)
    attractions_for_planning = filtered_attractions if len(filtered_attractions) >= minimum_keep else attractions
    return attractions_for_planning, filtered_local_events


def _build_transit_checkpoints(state: TripPlannerState) -> list[dict[str, Any]]:
    gathered_context = _copy_gathered_context(state)
    attractions = [item for item in gathered_context.get("attractions") or [] if isinstance(item, dict)]
    hotels = [item for item in gathered_context.get("hotels") or [] if isinstance(item, dict)]
    local_events = [item for item in gathered_context.get("local_events") or [] if isinstance(item, dict)]
    checkpoints: list[dict[str, Any]] = []
    if hotels:
        checkpoints.append(hotels[0])
    checkpoints.extend(attractions[:3])
    fixed_time_events = [
        item
        for item in local_events
        if str(item.get("date") or "").strip() and str(item.get("time_window") or "").strip()
    ]
    if fixed_time_events:
        checkpoints.append(fixed_time_events[0])
    return checkpoints


def _transit_threshold_minutes(state: TripPlannerState) -> int:
    request = state["request"]
    return 45 if any(
        keyword in str(getattr(request, "free_text_input", "") or "")
        for keyword in LOW_TRANSIT_HINTS
    ) else 60


def all_required_sop_completed(state: TripPlannerState) -> bool:
    required = state.get("sop_required") or {}
    completed = state.get("sop_completed") or {}
    for required_key, completed_key in (
        ("weather_required", "weather_done"),
        ("attractions_required", "attractions_done"),
        ("hotels_required", "hotels_done"),
        ("restaurants_required", "restaurants_done"),
        ("transit_required", "transit_done"),
    ):
        if required.get(required_key) and not completed.get(completed_key):
            return False
    return True


def _missing_required_steps(state: TripPlannerState) -> list[str]:
    required = state.get("sop_required") or {}
    completed = state.get("sop_completed") or {}
    messages: list[str] = []
    if required.get("attractions_required") and not completed.get("attractions_done"):
        messages.append("景点候选信息尚未完成")
    if required.get("weather_required") and not completed.get("weather_done"):
        messages.append("天气信息尚未完成")
    if required.get("hotels_required") and not completed.get("hotels_done"):
        messages.append("酒店候选信息尚未完成")
    if required.get("restaurants_required") and not completed.get("restaurants_done"):
        messages.append("餐厅候选信息尚未完成")
    if required.get("transit_required") and not completed.get("transit_done"):
        messages.append("交通信息尚未完成")
    return messages


def _build_router_warning_message(state: TripPlannerState) -> str:
    output = state.get("agent_output") or {}
    missing_steps = _missing_required_steps(state)
    action = output.get("action")

    if action == "submit_context" and missing_steps:
        missing_text = ", ".join(missing_steps)
        return f"Cannot submit context before required steps finish: {missing_text}."
    if action == "call_tool" and output.get("tool_name") not in INFO_GATHERING_TOOL_NAMES:
        tool_name = output.get("tool_name") or "unknown"
        return f"Unknown info tool: {tool_name}."
    if action not in {"call_tool", "continue", "submit_context", None}:
        return f"Unknown agent action: {action}."
    if (
        (state.get("sop_required") or {}).get("transit_required")
        and not (state.get("sop_completed") or {}).get("transit_done")
        and output.get("ready_for_planning") is True
    ):
        return "Transit evidence is required before planning."
    if missing_steps:
        missing_text = ", ".join(missing_steps)
        return f"Required evidence missing: {missing_text}."
    return "Info gathering is not ready yet."


def _build_forced_exit_reason(state: TripPlannerState) -> str:
    loop_count = int(state.get("loop_count", 0))
    max_loops = int(state.get("max_loops", 5))
    missing_steps = _missing_required_steps(state)
    history = state.get("tool_call_history") or []
    called_tools = [str(item.get("tool_name")) for item in history if isinstance(item, dict) and item.get("tool_name")]
    if missing_steps:
        missing_text = ", ".join(missing_steps)
    else:
        missing_text = "none"
    tool_text = ", ".join(called_tools[-5:]) if called_tools else "none"
    return f"Info gathering reached loop limit {loop_count}/{max_loops}; missing: {missing_text}; recent tools: {tool_text}."

def _request_to_working_trip(request: Any) -> dict[str, Any]:
    fields = (
        "city",
        "start_date",
        "end_date",
        "travel_days",
        "party_size",
        "transportation",
        "accommodation",
        "preferences",
        "free_text_input",
        "max_budget",
        "budget_per_day",
        "daily_start_time",
        "daily_end_time",
        "max_walking_time",
        "min_rest_time",
        "max_attractions_per_day",
        "avoid_rush_hour",
    )
    trip: dict[str, Any] = {}
    for field in fields:
        value = getattr(request, field, None)
        if value is not None:
            trip[field] = list(value) if field == "preferences" else value
    return trip


def _request_constraints(request: Any) -> dict[str, Any]:
    fields = (
        "max_budget",
        "party_size",
        "budget_per_day",
        "daily_start_time",
        "daily_end_time",
        "max_walking_time",
        "min_rest_time",
        "max_attractions_per_day",
        "avoid_rush_hour",
    )
    constraints: dict[str, Any] = {}
    for field in fields:
        value = getattr(request, field, None)
        if value is not None:
            constraints[field] = value
    return constraints


def _model_dump_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return dict(value)
    return value


def _copy_evidence_facts(state: TripPlannerState) -> list[dict[str, Any]]:
    facts = state.get("evidence_facts")
    if facts is None:
        facts = (state.get("working_context") or {}).get("evidence_facts") or []
    return [dict(item) for item in facts if isinstance(item, dict)]


def _copy_route_decision_points(state: TripPlannerState) -> list[dict[str, Any]]:
    points = state.get("route_decision_points")
    if points is None:
        points = (state.get("working_context") or {}).get("route_decision_points") or []
    return [dict(item) for item in points if isinstance(item, dict)]


def _copy_route_experience_cards(state: TripPlannerState) -> list[dict[str, Any]]:
    cards = state.get("route_experience_cards")
    if cards is None:
        cards = (state.get("working_context") or {}).get("route_experience_cards") or []
    return [dict(item) for item in cards if isinstance(item, dict)]


def _copy_memory_context(state: TripPlannerState) -> dict[str, Any]:
    memory_context = state.get("memory_context")
    if not isinstance(memory_context, dict):
        memory_context = (state.get("working_context") or {}).get("memory_context")
    return dict(memory_context or {})


def _copy_travel_intent(state: TripPlannerState) -> dict[str, Any]:
    request = state.get("request")
    if request is None:
        intent = state.get("travel_intent")
        if not isinstance(intent, dict):
            intent = (state.get("working_context") or {}).get("travel_intent")
        return dict(intent or {})
    return build_travel_intent_profile(request, _copy_memory_context(state))


def _copy_travel_orchestration(state: TripPlannerState) -> dict[str, Any]:
    orchestration = state.get("travel_orchestration")
    if not isinstance(orchestration, dict):
        orchestration = (state.get("working_context") or {}).get("travel_orchestration")
    return dict(orchestration or {})


def _copy_info_scout_context(state: TripPlannerState) -> dict[str, Any]:
    plan = state.get("info_scout_plan")
    plan = plan if isinstance(plan, dict) else {}
    evidence_facts = _copy_evidence_facts(state)
    return {
        "plan": dict(plan),
        "stage_index": int(state.get("info_scout_stage_index", 0) or 0),
        "processed_call_ids": list(state.get("info_scout_processed_call_ids") or []),
        "evidence_facts": evidence_facts,
        "evidence_count": len(evidence_facts),
        "ready_for_planning": bool(state.get("ready_for_planning", False)),
        "reason": str(plan.get("reason") or state.get("context_summary") or ""),
    }


def _copy_route_strategy(state: TripPlannerState) -> dict[str, Any]:
    strategy = state.get("route_strategy")
    if not isinstance(strategy, dict):
        strategy = (state.get("working_context") or {}).get("route_strategy")
    return dict(strategy or {})


def _copy_scheduler_context(state: TripPlannerState) -> dict[str, Any]:
    return {
        "scheduled_plan": state.get("scheduled_plan") if isinstance(state.get("scheduled_plan"), dict) else None,
        "schedule_applied": bool(state.get("schedule_applied", False)),
        "schedule_notes": list(state.get("schedule_notes") or []),
        "rhythm_assessments": list(state.get("rhythm_assessments") or []),
        "days_to_reschedule": list(state.get("days_to_reschedule") or []),
    }


def _copy_quality_report(state: TripPlannerState) -> dict[str, Any]:
    report = state.get("quality_report")
    if not isinstance(report, dict):
        report = (state.get("working_context") or {}).get("quality_report")
    return dict(report or {})


def _merge_route_experience_cards(existing: list[dict[str, Any]], new_cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {
        str(item.get("card_id")): dict(item)
        for item in existing
        if isinstance(item, dict) and item.get("card_id")
    }
    for card in new_cards:
        card_id = str(card.get("card_id") or "")
        if not card_id:
            continue
        merged[card_id] = dict(card)
    return list(merged.values())[-20:]


def _merge_route_decision_points(existing: list[dict[str, Any]], new_points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for point in [*existing, *new_points]:
        if not isinstance(point, dict):
            continue
        key = json.dumps(
            {
                "scenario": point.get("scenario"),
                "day_index": point.get("day_index"),
                "route_sequence": point.get("route_sequence") or [],
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        merged[key] = dict(point)
    return list(merged.values())[-20:]


def _evidence_fact_id(tool_name: str, item: dict[str, Any], index: int, tool_input: dict[str, Any]) -> str:
    if tool_name == "query_weather_tool":
        natural_key = f"{tool_input.get('city', '')}:{item.get('date', index)}"
    elif tool_name in {"search_attractions_tool", "search_hotels_tool", "search_restaurants_tool", "search_local_events_tool"}:
        natural_key = ":".join(
            str(part)
            for part in (
                tool_input.get("city", ""),
                item.get("poi_id") or item.get("id") or item.get("name") or index,
                item.get("date", ""),
                item.get("time_window", ""),
            )
        )
    elif tool_name == "estimate_transit_time_tool":
        natural_key = ":".join(
            str(part)
            for part in (
                tool_input.get("city", ""),
                item.get("origin_name") or index,
                item.get("destination_name") or "",
                item.get("duration_minutes") or "",
            )
        )
    else:
        natural_key = str(index)
    digest = hashlib.sha1(
        json.dumps(
            {"tool": tool_name, "key": natural_key, "item": item},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:12]
    return f"{tool_name}:{digest}"


def _build_evidence_fact_claim(tool_name: str, item: dict[str, Any]) -> str:
    if tool_name == "query_weather_tool":
        return (
            f"Weather on {item.get('date', 'unknown date')}: "
            f"day {item.get('day_weather', '')} {item.get('day_temp', '')}, "
            f"night {item.get('night_weather', '')} {item.get('night_temp', '')}."
        )
    if tool_name == "search_attractions_tool":
        return f"Attraction candidate {item.get('name', 'unknown')} at {item.get('address', '')}."
    if tool_name == "search_hotels_tool":
        return f"Hotel candidate {item.get('name', 'unknown')} at {item.get('address', '')}."
    if tool_name == "search_restaurants_tool":
        return (
            f"Restaurant candidate {item.get('name', 'unknown')} at {item.get('address', '')}; "
            f"estimated party cost {item.get('estimated_cost', 0)} CNY."
        )
    if tool_name == "search_local_events_tool":
        return (
            f"Optional local event {item.get('name', 'unknown')} on "
            f"{item.get('date', 'unknown date')} {item.get('time_window', '')}."
        )
    if tool_name == "estimate_transit_time_tool":
        return (
            f"Transit from {item.get('origin_name', 'unknown')} to "
            f"{item.get('destination_name', 'unknown')} takes "
            f"{item.get('duration_minutes', 0)} minutes; decision={item.get('decision', 'unknown')}."
        )
    return str(item)


def _build_evidence_fact_scope(tool_name: str, item: dict[str, Any], tool_input: dict[str, Any]) -> dict[str, Any]:
    city = tool_input.get("city")
    if tool_name == "query_weather_tool":
        return {"city": city, "date": item.get("date"), "date_range": tool_input.get("date_range")}
    if tool_name in {"search_attractions_tool", "search_hotels_tool", "search_restaurants_tool"}:
        return {"city": city, "location": item.get("location"), "poi_id": item.get("poi_id") or item.get("id")}
    if tool_name == "search_local_events_tool":
        return {
            "city": city,
            "date": item.get("date"),
            "time_window": item.get("time_window"),
            "conflict_status": item.get("conflict_status"),
        }
    if tool_name == "estimate_transit_time_tool":
        return {
            "city": city,
            "origin_name": item.get("origin_name"),
            "destination_name": item.get("destination_name"),
            "route_type": tool_input.get("route_type"),
            "threshold_minutes": tool_input.get("threshold_minutes"),
        }
    return {"city": city}


def _tool_result_to_evidence_facts(tool_result: dict[str, Any]) -> list[dict[str, Any]]:
    tool_name = str(tool_result.get("tool_name") or "")
    fact_config = {
        "search_attractions_tool": ("attraction_candidate", ["candidate_pool", "itinerary_generation"]),
        "query_weather_tool": ("weather_forecast", ["outdoor_feasibility", "daily_schedule"]),
        "search_hotels_tool": ("hotel_candidate", ["accommodation_selection", "budget_estimation"]),
        "search_restaurants_tool": ("restaurant_candidate", ["meal_selection", "budget_estimation"]),
        "search_local_events_tool": ("local_event_candidate", ["optional_enrichment", "time_window_check"]),
        "estimate_transit_time_tool": ("transit_time", ["route_feasibility", "candidate_filtering"]),
    }
    if tool_name not in fact_config:
        return []

    fact_type, supports = fact_config[tool_name]
    tool_input = dict(tool_result.get("tool_input") or {})
    meta = dict(tool_result.get("meta") or {})
    source = str(meta.get("source") or meta.get("provider") or "tool")
    warning = tool_result.get("warning")
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    facts: list[dict[str, Any]] = []
    for index, item in enumerate(tool_result.get("items") or []):
        if not isinstance(item, dict):
            continue
        subject = str(
            item.get("name")
            or item.get("date")
            or f"{item.get('origin_name', '')}->{item.get('destination_name', '')}"
            or f"{tool_name}-{index}"
        )
        facts.append(
            {
                "fact_id": _evidence_fact_id(tool_name, item, index, tool_input),
                "fact_type": fact_type,
                "source_tool": tool_name,
                "source_type": "tool",
                "source": source,
                "subject": subject,
                "claim": _build_evidence_fact_claim(tool_name, item),
                "scope": _build_evidence_fact_scope(tool_name, item, tool_input),
                "data": dict(item),
                "confidence": 0.92 if bool(tool_result.get("success")) else 0.45,
                "collected_at": collected_at,
                "supports": list(supports),
                "warning": warning,
            }
        )
    return facts


def _merge_evidence_facts(existing: list[dict[str, Any]], new_facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {
        str(item.get("fact_id")): dict(item)
        for item in existing
        if isinstance(item, dict) and item.get("fact_id")
    }
    for fact in new_facts:
        fact_id = str(fact.get("fact_id") or "")
        if not fact_id:
            continue
        merged[fact_id] = dict(fact)
    return list(merged.values())



def _evidence_fact_ids_for_item(
    evidence_facts: list[dict[str, Any]],
    *,
    source_tool: str,
    item: dict[str, Any],
) -> list[str]:
    return [
        str(fact.get("fact_id"))
        for fact in evidence_facts
        if isinstance(fact, dict)
        and fact.get("source_tool") == source_tool
        and isinstance(fact.get("data"), dict)
        and fact.get("data") == item
        and fact.get("fact_id")
    ]


def _build_working_context(
    state: TripPlannerState,
    *,
    decision_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request = state.get("request")
    required = dict(state.get("sop_required") or {})
    completed = dict(state.get("sop_completed") or {})
    ready_for_planning = bool(state.get("ready_for_planning", False) or all_required_sop_completed(state))
    warnings = [
        str(item)
        for item in list(state.get("warnings") or [])
        if str(item).strip()
    ]
    for warning in (state.get("router_warning"), state.get("force_exit_reason")):
        if warning and str(warning) not in warnings:
            warnings.append(str(warning))
    for record in state.get("tool_call_history") or []:
        if not isinstance(record, dict):
            continue
        warning = record.get("warning")
        if warning and str(warning) not in warnings:
            warnings.append(str(warning))

    decision_log = [
        dict(item)
        for item in list(state.get("decision_log") or [])
        if isinstance(item, dict)
    ]
    if decision_event:
        event = dict(decision_event)
        event.setdefault("at", datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"))
        event.setdefault("current_step", state.get("current_step"))
        decision_log.append(event)

    constraints = dict(state.get("base_constraints") or {})
    if request:
        constraints.update(_request_constraints(request))

    return {
        "trip": _request_to_working_trip(request) if request else {},
        "constraints": constraints,
        "memory_context": _copy_memory_context(state),
        "travel_intent": _copy_travel_intent(state),
        "travel_orchestration": _copy_travel_orchestration(state),
        "info_scout": _copy_info_scout_context(state),
        "route_strategy": _copy_route_strategy(state),
        "scheduler": _copy_scheduler_context(state),
        "quality_report": _copy_quality_report(state),
        "confirmed_plan": _model_dump_jsonable(getattr(request, "approved_plan_draft", None)) if request else None,
        "accepted_feedbacks": list(getattr(request, "accepted_plan_feedbacks", []) or []) if request else [],
        "collection_status": {
            "required": required,
            "completed": completed,
            "ready_for_planning": ready_for_planning,
            "missing_steps": _missing_required_steps(state),
        },
        "gathered_context": _copy_gathered_context(state),
        "evidence_facts": _copy_evidence_facts(state),
        "route_decision_points": _copy_route_decision_points(state),
        "route_experience_cards": _copy_route_experience_cards(state),
        "decision_state": {
            "current_step": state.get("current_step"),
            "loop_count": int(state.get("loop_count", 0)),
            "max_loops": int(state.get("max_loops", 5)),
            "router_warning": state.get("router_warning"),
            "forced_exit": bool(state.get("forced_exit", False)),
            "force_exit_reason": state.get("force_exit_reason"),
            "candidate_filter_notes": list(state.get("candidate_filter_notes") or []),
            "last_agent_decision": dict(state.get("agent_output") or {}),
        },
        "decision_ledger": _copy_decision_ledger(state),
        "actor_runs": _copy_actor_runs(state),
        "decision_log": decision_log[-20:],
        "warnings": warnings[-20:],
    }


def build_working_context(
    state: TripPlannerState,
    *,
    decision_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure Working Context projection from TripPlannerState."""

    return _build_working_context(state, decision_event=decision_event)


def _append_decision_log(
    state: TripPlannerState,
    decision_event: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    decision_log = [
        dict(item)
        for item in list(state.get("decision_log") or [])
        if isinstance(item, dict)
    ]
    if decision_event:
        event = dict(decision_event)
        event.setdefault("at", datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"))
        event.setdefault("current_step", state.get("current_step"))
        decision_log.append(event)
    return decision_log[-20:]


def _attach_decision_ledger(
    state: TripPlannerState,
    result: dict[str, Any],
    entries: list[dict[str, Any]],
    *,
    decision_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not entries:
        return result
    if decision_event:
        result["decision_log"] = _append_decision_log(state, decision_event)
    result["decision_ledger"] = _append_decision_ledger(state, entries)
    next_state = {**state, **result}
    result["working_context"] = build_working_context(next_state)
    return result


def _attach_actor_run(
    state: TripPlannerState,
    result: dict[str, Any],
    actor_run: dict[str, Any],
    *,
    decision_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not actor_run.get("current_step"):
        actor_run["current_step"] = result.get("current_step") or state.get("current_step")
    if decision_event:
        result["decision_log"] = _append_decision_log(state, decision_event)
    result["actor_runs"] = _append_actor_runs(state, [actor_run])
    merged_state = {**state, **result}
    result["decision_ledger"] = _append_decision_ledger(
        merged_state,
        [_actor_run_to_decision_ledger_entry(actor_run)],
    )
    result["working_context"] = build_working_context({**state, **result})
    return result


def _compact_working_context_for_planner(working_context: dict[str, Any]) -> dict[str, Any]:
    gathered_context = working_context.get("gathered_context") or {}
    evidence_facts = [
        item for item in (working_context.get("evidence_facts") or [])
        if isinstance(item, dict)
    ]
    route_experience_cards = [
        item for item in (working_context.get("route_experience_cards") or [])
        if isinstance(item, dict)
    ]
    route_decision_points = [
        item for item in (working_context.get("route_decision_points") or [])
        if isinstance(item, dict)
    ]
    weather = gathered_context.get("weather")
    weather_count = len(weather) if isinstance(weather, list) else int(bool(weather))
    decision_state = dict(working_context.get("decision_state") or {})
    decision_ledger = [
        item for item in (working_context.get("decision_ledger") or [])
        if isinstance(item, dict)
    ]
    actor_runs = [
        item for item in (working_context.get("actor_runs") or [])
        if isinstance(item, dict)
    ]
    return {
        "trip": dict(working_context.get("trip") or {}),
        "constraints": dict(working_context.get("constraints") or {}),
        "memory_context": dict(working_context.get("memory_context") or {}),
        "travel_intent": dict(working_context.get("travel_intent") or {}),
        "travel_orchestration": dict(working_context.get("travel_orchestration") or {}),
        "info_scout": dict(working_context.get("info_scout") or {}),
        "route_strategy": dict(working_context.get("route_strategy") or {}),
        "scheduler": dict(working_context.get("scheduler") or {}),
        "quality_report": dict(working_context.get("quality_report") or {}),
        "confirmed_plan": working_context.get("confirmed_plan"),
        "accepted_feedbacks": list(working_context.get("accepted_feedbacks") or []),
        "collection_status": dict(working_context.get("collection_status") or {}),
        "decision_state": decision_state,
        "route_decision_points": route_decision_points[-6:],
        "route_experience_cards": [
            {
                "card_id": item.get("card_id"),
                "scenario": item.get("scenario"),
                "route_pattern": item.get("route_pattern"),
                "claim": item.get("claim"),
                "risk_signals": item.get("risk_signals"),
                "positive_signals": item.get("positive_signals"),
                "confidence": item.get("confidence"),
                "priority": "below_realtime_tool_evidence",
            }
            for item in route_experience_cards[-9:]
        ],
        "gathered_context_counts": {
            "attractions": len(gathered_context.get("attractions") or []),
            "weather": weather_count,
            "hotels": len(gathered_context.get("hotels") or []),
            "restaurants": len(gathered_context.get("restaurants") or []),
            "local_events": len(gathered_context.get("local_events") or []),
            "transit_evidence": len(gathered_context.get("transit_evidence") or []),
        },
        "evidence_fact_counts": {
            fact_type: sum(1 for item in evidence_facts if item.get("fact_type") == fact_type)
            for fact_type in sorted({str(item.get("fact_type")) for item in evidence_facts if item.get("fact_type")})
        },
        "evidence_claims": [
            {
                "fact_type": item.get("fact_type"),
                "subject": item.get("subject"),
                "claim": item.get("claim"),
                "supports": item.get("supports"),
            }
            for item in evidence_facts[:20]
        ],
        "recent_decisions": [
            {
                "decision_type": item.get("decision_type"),
                "action": item.get("action"),
                "subject": item.get("subject"),
                "reason": item.get("reason"),
                "outcome": item.get("outcome"),
                "evidence_fact_ids": item.get("evidence_fact_ids"),
            }
            for item in decision_ledger[-10:]
        ],
        "recent_actor_runs": [
            {
                "actor_name": item.get("actor_name"),
                "goal": item.get("goal"),
                "summary": item.get("summary"),
                "reason": item.get("reason"),
                "status": item.get("status"),
                "confidence": item.get("confidence"),
                "evaluation_mode": item.get("evaluation_mode"),
                "next_actor_hint": item.get("next_actor_hint"),
            }
            for item in actor_runs[-10:]
        ],
        "warnings": list(working_context.get("warnings") or []),
    }


def _build_local_events_diagnostic(state: TripPlannerState) -> dict[str, Any]:
    context = state.get("gathered_context") or {}
    local_events = [item for item in (context.get("local_events") or []) if isinstance(item, dict)]
    was_called = any(
        isinstance(item, dict) and item.get("tool_name") == "search_local_events_tool"
        for item in state.get("tool_call_history") or []
    )
    interest_signal = _has_local_event_interest_signal(state)
    slow_pace_signal = _has_slow_pace_signal(state)
    candidate_gap = _attractions_insufficient(state)
    if was_called:
        status = "triggered"
        reason = _get_local_event_activation_reason(state)
    elif local_events:
        status = "triggered"
        reason = "existing_context"
    elif not all_required_sop_completed(state):
        status = "not_triggered"
        reason = "required_sop_first"
    elif not (interest_signal or slow_pace_signal or candidate_gap):
        status = "not_triggered"
        reason = "no_interest_or_pace_signal"
    else:
        status = "not_triggered"
        reason = "not_reached_before_planning"
    return {
        "status": status,
        "reason": reason,
        "interest_signal": interest_signal,
        "slow_pace_signal": slow_pace_signal,
        "candidate_gap": candidate_gap,
        "interest_keywords": _extract_local_event_interest_keywords(state) if (was_called or interest_signal) else [],
        "items_count": len(local_events),
    }


def _build_agent_trace(
    state: TripPlannerState,
    memory_context: dict[str, Any],
    travel_orchestration: dict[str, Any],
) -> list[dict[str, Any]]:
    actor_runs = _copy_actor_runs(state)
    if actor_runs:
        return [
            {
                "agent_name": run.get("actor_name"),
                "status": run.get("status") or "completed",
                "summary": run.get("summary") or "",
                "reason": run.get("reason") or "",
                "current_step": run.get("current_step"),
                "goal": run.get("goal") or "",
                "decision": dict(run.get("decision") or {}),
                "evidence_refs": list(run.get("evidence_refs") or []),
                "confidence": run.get("confidence"),
                "evaluation_mode": run.get("evaluation_mode"),
                "next_actor_hint": run.get("next_actor_hint"),
                "actor_run_id": run.get("actor_run_id"),
            }
            for run in actor_runs
        ]

    trace: list[dict[str, Any]] = []
    if memory_context:
        diagnostics = memory_context.get("diagnostics") if isinstance(memory_context.get("diagnostics"), dict) else {}
        trace.append(
            {
                "agent_name": "Memory Curator",
                "status": diagnostics.get("status") or "completed",
                "summary": (
                    f"selected {diagnostics.get('selected_count', 0)} behavior memories, "
                    f"suppressed {diagnostics.get('suppressed_count', 0)}"
                ),
                "reason": diagnostics.get("reason") or "Curated behavior memory before tool and planning actors.",
                "current_step": "memory_curated",
            }
        )
    if travel_orchestration:
        decision = travel_orchestration.get("decision") if isinstance(travel_orchestration.get("decision"), dict) else {}
        diagnostics = (
            travel_orchestration.get("diagnostics")
            if isinstance(travel_orchestration.get("diagnostics"), dict)
            else {}
        )
        trace.append(
            {
                "agent_name": "Travel Orchestrator",
                "status": diagnostics.get("status") or "completed",
                "summary": f"next actor: {decision.get('next_agent') or diagnostics.get('next_agent') or 'unknown'}",
                "reason": decision.get("reason") or diagnostics.get("reason") or "Routed the next actor from Working Context.",
                "current_step": diagnostics.get("current_step") or state.get("current_step"),
            }
        )
    info_scout_context = _copy_info_scout_context(state)
    if info_scout_context or state.get("tool_call_history"):
        evidence_count = info_scout_context.get("evidence_count")
        if evidence_count is None:
            evidence_count = len(state.get("evidence_facts") or [])
        trace.append(
            {
                "agent_name": "Info Scout",
                "status": "completed" if state.get("ready_for_planning") else "partial",
                "summary": f"{evidence_count} evidence facts from {len(state.get('tool_call_history') or [])} tool calls",
                "reason": info_scout_context.get("reason") or state.get("context_summary") or "Collected required tool evidence for planning.",
                "current_step": state.get("current_step"),
            }
        )
    route_strategy = _copy_route_strategy(state)
    if route_strategy or state.get("route_decision_points") or state.get("route_experience_cards"):
        skeleton = route_strategy.get("itinerary_skeleton") if isinstance(route_strategy.get("itinerary_skeleton"), dict) else {}
        trace.append(
            {
                "agent_name": "Route Strategist",
                "status": "completed",
                "summary": (
                    f"{len(skeleton.get('days') or [])} skeleton days, "
                    f"{len(skeleton.get('global_decisions') or [])} global decisions"
                ),
                "reason": skeleton.get("overall_strategy") or "Used evidence and route experience to make semantic keep/degrade/drop decisions.",
                "current_step": state.get("current_step"),
            }
        )
    if state.get("schedule_applied") or state.get("schedule_notes"):
        trace.append(
            {
                "agent_name": "Hybrid Scheduler",
                "status": "completed" if state.get("schedule_applied") else "partial",
                "summary": f"{len(state.get('schedule_notes') or [])} schedule warnings",
                "reason": "Converted the plan into an executable timeline with deterministic scheduling rules.",
                "current_step": "plan_scheduled",
            }
        )
    quality_report = _copy_quality_report(state)
    if quality_report or state.get("violations") is not None:
        violations = state.get("violations") or []
        passed = bool(quality_report.get("passed")) if quality_report else not violations
        score = quality_report.get("overall_score")
        trace.append(
            {
                "agent_name": "Quality Critic",
                "status": "passed" if passed else "needs_attention",
                "summary": f"score {score}/10" if score is not None else ("quality passed" if not violations else f"{len(violations)} validation issues"),
                "reason": "Scored structure and trip quality, with one bounded local repair when needed.",
                "current_step": state.get("current_step"),
            }
        )
    return trace


def build_agent_diagnostics(state: TripPlannerState) -> dict[str, Any]:
    """Build a public diagnostics snapshot from existing graph runtime state."""
    context = state.get("gathered_context") or {}
    request = state.get("request")
    approved_plan_draft = getattr(request, "approved_plan_draft", None) if request else None
    working_context = _build_working_context(state)
    transit_evidence = [
        item for item in (context.get("transit_evidence") or []) if isinstance(item, dict)
    ]
    filtered_by_transit = [
        {
            "origin_name": item.get("origin_name"),
            "destination_name": item.get("destination_name"),
            "duration_minutes": item.get("duration_minutes"),
            "reason": item.get("reason"),
        }
        for item in transit_evidence
        if item.get("decision") == "drop_candidate"
    ]
    tool_history = [item for item in (state.get("tool_call_history") or []) if isinstance(item, dict)]
    memory_context = _copy_memory_context(state)
    travel_orchestration = _copy_travel_orchestration(state)
    info_scout_context = _copy_info_scout_context(state)
    route_strategy = _copy_route_strategy(state)
    scheduler_context = _copy_scheduler_context(state)
    quality_report = _copy_quality_report(state)
    actor_runs = _copy_actor_runs(state)
    return {
        "sop_required": dict(state.get("sop_required") or {}),
        "sop_completed": dict(state.get("sop_completed") or {}),
        "tool_calls": tool_history,
        "tool_failures": [
            item for item in tool_history if not item.get("success") or item.get("warning")
        ],
        "router_warning": state.get("router_warning"),
        "forced_exit": bool(state.get("forced_exit", False)),
        "force_exit_reason": state.get("force_exit_reason"),
        "candidate_filter_notes": list(state.get("candidate_filter_notes") or []),
        "evidence_facts": _copy_evidence_facts(state),
        "route_decision_points": _copy_route_decision_points(state),
        "route_experience_cards": _copy_route_experience_cards(state),
        "decision_ledger": _copy_decision_ledger(state),
        "transit_filtered_candidates": filtered_by_transit,
        "local_events": _build_local_events_diagnostic(state),
        "info_gathering_policy": {
            "base_required_tools": ["search_attractions_tool", "query_weather_tool"],
            "conditional_required_tools": [
                tool_name
                for required_key, (_completed_key, tool_name) in REQUIRED_INFO_TOOL_BY_FLAG.items()
                if (state.get("sop_required") or {}).get(required_key)
            ],
            "preview_required_sop": list(getattr(approved_plan_draft, "required_sop", []) or []),
            "preview_optional_tools": list(getattr(approved_plan_draft, "optional_tools", []) or []),
            "accepted_plan_feedbacks": list(getattr(request, "accepted_plan_feedbacks", []) or []) if request else [],
            "last_agent_decision": dict(state.get("agent_output") or {}),
        },
        "memory_curator": memory_context,
        "travel_orchestrator": travel_orchestration,
        "info_scout": info_scout_context,
        "route_strategy": route_strategy,
        "scheduler": scheduler_context,
        "quality_report": quality_report,
        "actor_runs": actor_runs,
        "agent_trace": _build_agent_trace(state, memory_context, travel_orchestration),
        "observability": get_observability_status(),
        "context_summary": state.get("context_summary") or "",
        "ready_for_planning": bool(state.get("ready_for_planning", False)),
        "working_context": working_context,
    }


def _build_context_summary(state: TripPlannerState) -> str:
    context = state.get("gathered_context") or _default_gathered_context()
    weather = context.get("weather")
    weather_count = len(weather) if isinstance(weather, list) else int(bool(weather))
    parts = [
        f"attractions {len(context.get('attractions') or [])}",
        f"weather {weather_count}",
        f"hotels {len(context.get('hotels') or [])}",
        f"restaurants {len(context.get('restaurants') or [])}",
        f"local events {len(context.get('local_events') or [])}",
        f"transit evidence {len(context.get('transit_evidence') or [])}",
    ]
    notes = list(state.get("candidate_filter_notes") or [])
    if notes:
        parts.append(f"filter notes {len(notes)}")
    if state.get("router_warning"):
        parts.append(f"router warning: {state['router_warning']}")
    if state.get("forced_exit"):
        parts.append(f"forced exit: {state.get('force_exit_reason') or 'best effort'}")
    return "; ".join(parts)

def _tool_input_for_step(tool_name: str, state: TripPlannerState) -> dict[str, Any]:
    request = state["request"]
    if tool_name == "search_attractions_tool":
        return {"city": request.city, "keywords": list(request.preferences or [])}
    if tool_name == "query_weather_tool":
        return {"city": request.city, "date_range": [request.start_date, request.end_date]}
    if tool_name == "search_hotels_tool":
        return {
            "city": request.city,
            "accommodation": request.accommodation,
            "intent_profile": _copy_travel_intent(state),
        }
    if tool_name == "search_restaurants_tool":
        return {
            "city": request.city,
            "party_size": max(1, int(getattr(request, "party_size", 1) or 1)),
            "intent_profile": _copy_travel_intent(state),
        }
    if tool_name == "search_local_events_tool":
        return {
            "city": request.city,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "interest_keywords": _extract_local_event_interest_keywords(state),
            "activation_reason": _get_local_event_activation_reason(state),
            "travel_days": request.travel_days,
            "daily_start_time": getattr(request, "daily_start_time", None),
            "daily_end_time": getattr(request, "daily_end_time", None),
        }
    return {
        "city": request.city,
        "route_type": _infer_route_type(request.transportation),
        "checkpoints": _build_transit_checkpoints(state),
        "threshold_minutes": _transit_threshold_minutes(state),
    }





def init_info_gathering_node(state: TripPlannerState) -> Dict[str, Any]:
    request = state["request"]
    gathered_context = _copy_gathered_context(state)
    sop_required = _default_sop_required(request)
    sop_required["transit_required"] = _derive_transit_required(
        {
            **state,
            "gathered_context": gathered_context,
            "sop_required": sop_required,
        }
    )
    result = {
        "sop_required": sop_required,
        "sop_completed": state.get("sop_completed") or _default_sop_completed(),
        "gathered_context": gathered_context,
        "evidence_facts": _copy_evidence_facts(state),
        "context_summary": state.get("context_summary") or "",
        "last_tool_result": state.get("last_tool_result"),
        "tool_call_history": list(state.get("tool_call_history") or []),
        "candidate_filter_notes": list(state.get("candidate_filter_notes") or []),
        "agent_output": state.get("agent_output"),
        "ready_for_planning": bool(state.get("ready_for_planning", False)),
        "loop_count": int(state.get("loop_count", 0)),
        "max_loops": int(state.get("max_loops", 5)),
        "router_warning": state.get("router_warning"),
        "forced_exit": bool(state.get("forced_exit", False)),
        "force_exit_reason": state.get("force_exit_reason"),
        "memory_summary": state.get("memory_summary", ""),
        "memory_candidates": list(state.get("memory_candidates") or []),
        "memory_context": _copy_memory_context(state),
        "travel_orchestration": _copy_travel_orchestration(state),
        "base_constraints": state.get("base_constraints", {}),
        "current_step": "info_gathering_initialized",
    }
    next_state = {**state, **result}
    result["working_context"] = _build_working_context(
        next_state,
        decision_event={"kind": "context_initialized"},
    )
    return result




























def _build_info_gathering_node_result(
    state: TripPlannerState,
    *,
    action: str,
    tool_name: str | None,
    reasoning_summary: str,
    ready_for_planning: bool,
) -> Dict[str, Any]:
    safe_tool_name = tool_name if action == "call_tool" and tool_name in INFO_GATHERING_TOOL_NAMES else None
    ready = bool(ready_for_planning and all_required_sop_completed(state))
    output = {
        "action": action,
        "tool_name": safe_tool_name,
        "tool_input": _tool_input_for_step(safe_tool_name, state) if safe_tool_name else {},
        "reasoning_summary": reasoning_summary,
        "ready_for_planning": ready,
        "checklist_update": _default_checklist_update(state),
    }
    result = {
        "agent_output": output,
        "ready_for_planning": ready,
        "current_step": "info_gathering_decided",
    }
    if safe_tool_name:
        result["decision_ledger"] = _append_decision_ledger(
            state,
            [
                _new_decision_ledger_entry(
                    decision_type="tool_call_decision",
                    node="info_gathering_agent",
                    action="call_tool",
                    subject=safe_tool_name,
                    reason=reasoning_summary,
                    outcome="selected",
                    affected_items=[safe_tool_name],
                    inputs={
                        "tool_input": output["tool_input"],
                        "sop_required": dict(state.get("sop_required") or {}),
                        "sop_completed": dict(state.get("sop_completed") or {}),
                    },
                )
            ],
        )
    next_state = {**state, **result}
    result["working_context"] = _build_working_context(
        next_state,
        decision_event={
            "kind": "info_gathering_decision",
            "action": action,
            "tool_name": safe_tool_name,
            "ready_for_planning": ready,
        },
    )
    return result


def _failed_info_tool_names(state: TripPlannerState) -> set[str]:
    failed: set[str] = set()
    for record in state.get("tool_call_history") or []:
        if not isinstance(record, dict):
            continue
        tool_name = str(record.get("tool_name") or "")
        if tool_name in INFO_GATHERING_TOOL_NAMES and (record.get("success") is False or record.get("warning")):
            failed.add(tool_name)
    return failed


def _rule_based_info_gathering_decision(state: TripPlannerState) -> Dict[str, Any]:
    sop_required = state.get("sop_required") or _default_sop_required(state["request"])
    sop_completed = state.get("sop_completed") or _default_sop_completed()
    failed_tools = _failed_info_tool_names(state)
    skipped_failed_tools: list[str] = []

    next_tool: str | None = None
    reason = "All mandatory information has been collected."

    required_steps = [
        ("attractions_required", "attractions_done", "search_attractions_tool", "Need baseline attractions before planning."),
        ("weather_required", "weather_done", "query_weather_tool", "Need weather to validate outdoor feasibility."),
        ("hotels_required", "hotels_done", "search_hotels_tool", "User needs hotel options before planning."),
        ("restaurants_required", "restaurants_done", "search_restaurants_tool", "Need real restaurant options before planning meals."),
        ("transit_required", "transit_done", "estimate_transit_time_tool", "Need transit evidence before submitting context."),
    ]
    for required_key, completed_key, tool_name, tool_reason in required_steps:
        if not sop_required.get(required_key) or sop_completed.get(completed_key):
            continue
        if tool_name in failed_tools:
            skipped_failed_tools.append(tool_name)
            continue
        next_tool = tool_name
        reason = tool_reason
        break

    if next_tool is None and not skipped_failed_tools and _should_search_local_events(state):
        if "search_local_events_tool" in failed_tools:
            skipped_failed_tools.append("search_local_events_tool")
        else:
            next_tool = "search_local_events_tool"
            reason = "Optional local events may improve the itinerary."

    if next_tool is not None and state.get("loop_count", 0) < state.get("max_loops", 10):
        return _build_info_gathering_node_result(
            state,
            action="call_tool",
            tool_name=next_tool,
            reasoning_summary=reason,
            ready_for_planning=False,
        )

    if skipped_failed_tools and not next_tool:
        result = _build_info_gathering_node_result(
            state,
            action="continue",
            tool_name=None,
            reasoning_summary=f"Skipped repeated failed tools: {', '.join(skipped_failed_tools)}.",
            ready_for_planning=False,
        )
        result["force_exit_reason"] = (
            "All available tools failed; missing: "
            + ", ".join(_missing_required_steps(state))
            + f"; failed tools: {', '.join(skipped_failed_tools)}."
        )
        return result

    ready = all_required_sop_completed(state)
    return _build_info_gathering_node_result(
        state,
        action="submit_context" if ready else "continue",
        tool_name=None,
        reasoning_summary=state.get("router_warning") or reason,
        ready_for_planning=ready,
    )


def _build_info_gathering_decision_prompt(state: TripPlannerState) -> list[Any]:
    request = state["request"]
    request_payload = {
        "city": request.city,
        "start_date": request.start_date,
        "end_date": request.end_date,
        "travel_days": request.travel_days,
        "transportation": request.transportation,
        "accommodation": request.accommodation,
        "preferences": list(request.preferences or []),
        "free_text_input": getattr(request, "free_text_input", "") or "",
        "daily_start_time": getattr(request, "daily_start_time", None),
        "daily_end_time": getattr(request, "daily_end_time", None),
        "approved_plan_draft": (
            request.approved_plan_draft.model_dump()
            if getattr(request, "approved_plan_draft", None)
            else None
        ),
        "accepted_plan_feedbacks": list(getattr(request, "accepted_plan_feedbacks", []) or []),
    }
    system_prompt = """You are the info-gathering decision agent for a trip planner.
Decide the next information-gathering action only. Do not answer the user, do not plan the trip, and do not invent tool results.

Available tools:
- search_attractions_tool: collect baseline attraction candidates from real AMap POI data. It cannot be replaced by local events.
- query_weather_tool: collect real weather context from AMap. Never invent or estimate weather.
- search_hotels_tool: collect real hotel candidates from AMap POI data when accommodation is required.
- search_restaurants_tool: collect real restaurant candidates from AMap POI data for grounded meal choices.
- estimate_transit_time_tool: collect transit evidence when transit is required.
- search_local_events_tool: optional surprise candidates only.
Base SOP tools (attractions, weather, and required hotels) are normally executed by SOP bootstrap before you are called. Only call them again when their required completion flag is still false and鐞涖儲鐓?is needed.
{
  "tools": [
    {
      "name": "search_attractions_tool",
      "type": "required",
      "use_when": "attractions_required=true and attractions_done=false",
      "data_source": "real AMap POI data",
      "cannot_be_replaced_by": ["search_local_events_tool"],
      "must_not": ["invent_attractions"]
    },
    {
      "name": "query_weather_tool",
      "type": "required",
      "use_when": "weather_required=true and weather_done=false",
      "data_source": "real AMap weather data",
      "must_not": ["invent_weather", "estimate_weather"]
    },
    {
      "name": "search_hotels_tool",
      "type": "conditional_required",
      "use_when": "hotels_required=true and hotels_done=false",
      "data_source": "real AMap POI data",
      "must_not": ["invent_hotels"]
    },
    {
      "name": "estimate_transit_time_tool",
      "type": "conditional_required",
      "use_when": "transit_required=true and transit_done=false",
      "use_after": ["search_attractions_tool", "search_hotels_tool"]
    },
    {
      "name": "search_local_events_tool",
      "type": "optional",
      "use_when": "required SOP complete and local event trigger exists",
      "must_not": ["replace_attractions", "block_planning"]
    }
  ]
}

Rules:
1. Required SOP steps cannot be skipped.
2. Never set ready_for_planning=true unless all required SOP steps are complete.
3. Local events are optional and must not make required SOP look complete.
4. After bootstrap, prefer deciding optional local events, transit evidence, submit_context, or鐞涖儲鐓?missing required tools.
5. If unsure, choose continue.
6. Output JSON only, with keys: action, tool_name, reasoning_summary, ready_for_planning.
"""
    user_prompt = {
        "request": request_payload,
        "sop_required": state.get("sop_required") or {},
        "sop_completed": state.get("sop_completed") or {},
        "context_summary": state.get("context_summary") or "",
        "recent_tool_call_history": list(state.get("tool_call_history") or [])[-5:],
        "candidate_filter_notes": list(state.get("candidate_filter_notes") or []),
        "inferred_preferences": state.get("inferred_preferences") or "",
        "valid_actions": ["call_tool", "continue", "submit_context"],
        "valid_tool_names": sorted(INFO_GATHERING_TOOL_NAMES),
    }
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=json.dumps(user_prompt, ensure_ascii=False, indent=2)),
    ]


def _call_info_gathering_llm(state: TripPlannerState) -> InfoGatheringDecision:
    llm = create_llm()
    response = llm.invoke(_build_info_gathering_decision_prompt(state))
    payload = _extract_json_object(str(response.content))
    if not isinstance(payload, dict):
        raise ValueError("Info gathering LLM did not return a JSON object.")
    return InfoGatheringDecision.model_validate(payload)


def _missing_required_tool_names(state: TripPlannerState) -> set[str]:
    required = state.get("sop_required") or {}
    completed = state.get("sop_completed") or {}
    missing_tools: set[str] = set()
    for required_key, (completed_key, tool_name) in REQUIRED_INFO_TOOL_BY_FLAG.items():
        if required.get(required_key) and not completed.get(completed_key):
            missing_tools.add(tool_name)
    return missing_tools


def _optional_info_tool_allowed(state: TripPlannerState, tool_name: str | None) -> bool:
    if tool_name == "search_local_events_tool":
        failed_tools = _failed_info_tool_names(state)
        return tool_name not in failed_tools and _should_search_local_events(state)
    if tool_name == "estimate_transit_time_tool":
        context = state.get("gathered_context") or {}
        failed_tools = _failed_info_tool_names(state)
        return tool_name not in failed_tools and not context.get("transit_evidence")
    return False


def _sanitize_info_gathering_decision(
    state: TripPlannerState,
    decision: InfoGatheringDecision,
) -> Dict[str, Any]:
    fallback = _rule_based_info_gathering_decision(state)
    fallback_output = fallback.get("agent_output") or {}
    fallback_action = fallback_output.get("action")
    fallback_tool = fallback_output.get("tool_name")
    missing_required_tools = _missing_required_tool_names(state)

    if decision.action == "call_tool" and decision.tool_name not in INFO_GATHERING_TOOL_NAMES:
        return fallback
    if decision.action == "submit_context" and not all_required_sop_completed(state):
        return fallback
    if decision.action == "continue" and _missing_required_steps(state):
        return fallback

    if missing_required_tools:
        if decision.action != "call_tool" or decision.tool_name not in missing_required_tools:
            return fallback
        if fallback_action == "call_tool" and fallback_tool in missing_required_tools and decision.tool_name != fallback_tool:
            return fallback
    elif decision.action == "call_tool" and not _optional_info_tool_allowed(state, decision.tool_name):
        return fallback

    return _build_info_gathering_node_result(
        state,
        action=decision.action,
        tool_name=decision.tool_name,
        reasoning_summary=decision.reasoning_summary or str(fallback_output.get("reasoning_summary") or ""),
        ready_for_planning=all_required_sop_completed(state) if decision.action == "submit_context" else decision.ready_for_planning,
    )


def info_gathering_agent_node(state: TripPlannerState) -> Dict[str, Any]:
    if getattr(get_settings(), "info_gathering_use_llm", False):
        try:
            decision = _call_info_gathering_llm(state)
            return _sanitize_info_gathering_decision(state, decision)
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"[GRAPH] info gathering LLM decision failed, using rule fallback: {exc}")
        except Exception as exc:
            print(f"[GRAPH] info gathering LLM unavailable, using rule fallback: {exc}")

    return _rule_based_info_gathering_decision(state)


def _build_hard_restraints_block(state: TripPlannerState) -> str:
    request = state["request"]

    must_rules = [
        f"Daily attraction count must be <= {request.max_attractions_per_day}.",
        f"Adjacent attractions or events must leave >= {request.min_rest_time} minutes for rest or transfer.",
        f"Each day must stay within {request.daily_start_time} - {request.daily_end_time}.",
    ]

    if request.accommodation:
        if _is_no_hotel_accommodation(request.accommodation):
            must_rules.append(
                f"Accommodation is '{request.accommodation}': do not recommend hotels and keep hotel budget at 0."
            )
        else:
            must_rules.append(
                f"Accommodation type must match '{request.accommodation}'; do not silently upgrade or replace it."
            )

    if request.max_budget is not None:
        must_rules.append(f"Total budget must be <= {request.max_budget} CNY.")
    if request.budget_per_day is not None:
        must_rules.append(f"Daily budget must be <= {request.budget_per_day} CNY.")
    if request.max_walking_time is not None:
        must_rules.append(f"Single walking segment must be <= {request.max_walking_time} minutes.")

    memory_context = state.get("memory_context") if isinstance(state.get("memory_context"), dict) else {}
    curated_hard_constraints = [
        str(item).strip()
        for item in (memory_context.get("hard_constraints") or [])
        if str(item).strip()
    ]
    for item in curated_hard_constraints:
        rendered = f"Curated memory constraint: {item}"
        if rendered not in must_rules:
            must_rules.append(rendered)

    prefer_rules = [
        f"Curated memory preference: {item}"
        for item in (memory_context.get("soft_preferences") or [])
        if str(item).strip()
    ]
    if request.avoid_rush_hour:
        prefer_rules.append("Avoid cross-area transfers during rush hour when possible.")
    if request.free_text_input:
        prefer_rules.append(f"Respect user free-text preference: {request.free_text_input}")

    must_text = "\n".join(f"- {item}" for item in must_rules)
    prefer_text = "\n".join(f"- {item}" for item in prefer_rules) if prefer_rules else "- none"

    return f"""[HARD_CONSTRAINTS]
Satisfy MUST before optimizing PREFER. Never weaken, ignore, or trade away a MUST rule.

MUST:
{must_text}

PREFER:
{prefer_text}
"""


def _build_hard_constraints_block(state: TripPlannerState) -> str:
    """Backward-compatible alias for older call sites."""
    return _build_hard_restraints_block(state)


def search_attractions_node(state: TripPlannerState) -> Dict[str, Any]:
    """Search attractions through the registered tool adapter."""
    print("[GRAPH] searching attractions...")
    return _run_capability_tool_node(
        state,
        tool_name="search_attractions_tool",
        failure_text="Attraction lookup failed.",
        current_step="attractions_tool_executed",
    )


def query_weather_node(state: TripPlannerState) -> Dict[str, Any]:
    """Query weather through the registered tool adapter."""
    print("[GRAPH] querying weather...")
    return _run_capability_tool_node(
        state,
        tool_name="query_weather_tool",
        failure_text="Weather lookup failed.",
        current_step="weather_tool_executed",
    )


def search_hotels_node(state: TripPlannerState) -> Dict[str, Any]:
    """Search hotels through the registered tool adapter."""
    print("[GRAPH] searching hotels...")
    return _run_capability_tool_node(
        state,
        tool_name="search_hotels_tool",
        failure_text="Hotel lookup failed.",
        current_step="hotels_tool_executed",
    )

def search_local_events_node(state: TripPlannerState) -> Dict[str, Any]:
    """Search optional local events as an enhancement source."""
    print("[GRAPH] searching local events...")
    return _run_capability_tool_node(
        state,
        tool_name="search_local_events_tool",
        failure_text="Local events lookup failed.",
        current_step="local_events_tool_executed",
    )


def estimate_transit_time_node(state: TripPlannerState) -> Dict[str, Any]:
    """Estimate transit time and keep/drop risky cross-region candidates."""
    print("[GRAPH] estimating transit...")
    return _run_capability_tool_node(
        state,
        tool_name="estimate_transit_time_tool",
        failure_text="Transit estimation failed.",
        current_step="transit_tool_executed",
    )


def _merge_tool_result_into_state(
    state: TripPlannerState,
    tool_result: dict[str, Any],
    *,
    increment_loop: bool,
) -> dict[str, Any]:
    tool_name = str(tool_result.get("tool_name") or "")
    items = [item for item in list(tool_result.get("items") or []) if isinstance(item, dict)]
    gathered_context = _copy_gathered_context(state)
    new_evidence_facts = _tool_result_to_evidence_facts(tool_result)
    evidence_facts = _merge_evidence_facts(
        _copy_evidence_facts(state),
        new_evidence_facts,
    )
    sop_completed = dict(state.get("sop_completed") or _default_sop_completed())
    candidate_filter_notes = list(state.get("candidate_filter_notes") or [])
    decision_ledger_entries: list[dict[str, Any]] = []
    legacy_updates: dict[str, Any] = {}

    if tool_name == "search_attractions_tool":
        gathered_context["attractions"] = items
        sop_completed["attractions_done"] = bool(items)
        legacy_updates["attractions_data"] = json.dumps(items, ensure_ascii=False)
    elif tool_name == "query_weather_tool":
        gathered_context["weather"] = items
        sop_completed["weather_done"] = bool(items)
        legacy_updates["weather_data"] = json.dumps(items, ensure_ascii=False)
    elif tool_name == "search_hotels_tool":
        gathered_context["hotels"] = items
        if (state.get("sop_required") or {}).get("hotels_required"):
            sop_completed["hotels_done"] = bool(items)
        legacy_updates["hotel_data"] = json.dumps(items, ensure_ascii=False)
    elif tool_name == "search_restaurants_tool":
        gathered_context["restaurants"] = items
        sop_completed["restaurants_done"] = bool(items)
    elif tool_name == "search_local_events_tool":
        gathered_context["local_events"] = items
    elif tool_name == "estimate_transit_time_tool":
        gathered_context["transit_evidence"] = items
        sop_completed["transit_done"] = bool(items)
        for item in items:
            if item.get("decision") != "drop_candidate":
                continue
            destination = str(item.get("destination_name") or "unknown")
            decision_ledger_entries.append(
                _new_decision_ledger_entry(
                    decision_type="candidate_filter_decision",
                    node="merge_tool_result",
                    action="drop_candidate",
                    subject=destination,
                    reason=str(item.get("reason") or "Transit evidence marked this candidate as risky."),
                    outcome="dropped_from_same_day_candidates",
                    affected_items=[destination],
                    evidence_fact_ids=_evidence_fact_ids_for_item(
                        new_evidence_facts,
                        source_tool=tool_name,
                        item=item,
                    ),
                    inputs={
                        "origin_name": item.get("origin_name"),
                        "destination_name": item.get("destination_name"),
                        "duration_minutes": item.get("duration_minutes"),
                        "decision": item.get("decision"),
                    },
                )
            )
            candidate_filter_notes.append(
                f"{item.get('origin_name') or 'unknown'} -> {item.get('destination_name') or 'unknown'} transit {item.get('duration_minutes') or 0} minutes; recommend dropping from same-day candidates."
            )

    sop_required = dict(state.get("sop_required") or _default_sop_required(state["request"]))
    next_state = {
        **state,
        "gathered_context": gathered_context,
        "evidence_facts": evidence_facts,
        "sop_completed": sop_completed,
        "candidate_filter_notes": candidate_filter_notes,
        "sop_required": sop_required,
    }
    next_state["sop_required"]["transit_required"] = _derive_transit_required(next_state)
    next_state = {
        **next_state,
        "context_summary": _build_context_summary(next_state),
    }
    tool_history = (
        _append_tool_history_from_result(state, tool_result)
        if tool_result
        else list(state.get("tool_call_history") or [])
    )
    result = {
        **legacy_updates,
        "gathered_context": gathered_context,
        "evidence_facts": evidence_facts,
        "sop_completed": sop_completed,
        "sop_required": next_state["sop_required"],
        "candidate_filter_notes": candidate_filter_notes,
        "tool_call_history": tool_history,
        "context_summary": next_state["context_summary"],
        "ready_for_planning": all_required_sop_completed(next_state),
        "loop_count": int(state.get("loop_count", 0)) + (1 if increment_loop and tool_result else 0),
        "last_tool_result": None,
        "router_warning": None,
        "current_step": "tool_result_merged",
    }
    if decision_ledger_entries:
        result["decision_ledger"] = _append_decision_ledger(next_state, decision_ledger_entries)
    next_state = {**next_state, **result}
    result["working_context"] = _build_working_context(
        next_state,
        decision_event={
            "kind": "tool_result",
            "tool_name": tool_name,
            "success": bool(tool_result.get("success")),
            "result_count": len(items),
            "warning": tool_result.get("warning"),
            "reason": tool_result.get("reason"),
        },
    )
    return result


def merge_tool_result_node(state: TripPlannerState) -> Dict[str, Any]:
    """Merge one unified ToolResult into graph state and history."""
    return _merge_tool_result_into_state(
        state,
        state.get("last_tool_result") or {},
        increment_loop=True,
    )


def sop_bootstrap_node(state: TripPlannerState) -> Dict[str, Any]:
    """Run mandatory SOP tools before LLM info-gathering decisions.

    AMap MCP uses a stdio subprocess per tool call in hello_agents.MCPTool.run().
    Keep these bootstrap calls sequential to avoid concurrent MCP connections
    closing each other on Windows.
    """
    print("[GRAPH] bootstrapping SOP tools...")
    required = state.get("sop_required") or _default_sop_required(state["request"])
    tool_specs: list[tuple[str, str, str]] = [
        (
            "search_attractions_tool",
            "Attraction lookup failed.",
            "SOP bootstrap: attractions are required base evidence.",
        ),
        (
            "query_weather_tool",
            "Weather lookup failed.",
            "SOP bootstrap: weather is required base evidence.",
        ),
    ]
    if required.get("hotels_required"):
        tool_specs.append(
            (
                "search_hotels_tool",
                "Hotel lookup failed.",
                "SOP bootstrap: hotels are required for this accommodation request.",
            )
        )

    working_state: dict[str, Any] = dict(state)
    for tool_name, failure_text, reason in tool_specs:
        working_state["decision_ledger"] = _append_decision_ledger(
            working_state,
            [
                _new_decision_ledger_entry(
                    decision_type="tool_call_decision",
                    node="sop_bootstrap",
                    action="call_tool",
                    subject=tool_name,
                    reason=reason,
                    outcome="selected",
                    affected_items=[tool_name],
                    inputs={"tool_input": _tool_input_for_step(tool_name, working_state)},
                )
            ],
        )
        tool_result = _execute_capability_tool(
            working_state,
            tool_name=tool_name,
            failure_text=failure_text,
            reason=reason,
        )
        merged = _merge_tool_result_into_state(
            working_state,
            tool_result,
            increment_loop=False,
        )
        working_state.update(merged)

    result = {
        "attractions_data": working_state.get("attractions_data"),
        "weather_data": working_state.get("weather_data"),
        "hotel_data": working_state.get("hotel_data"),
        "gathered_context": working_state.get("gathered_context"),
        "evidence_facts": working_state.get("evidence_facts"),
        "decision_ledger": working_state.get("decision_ledger"),
        "sop_completed": working_state.get("sop_completed"),
        "sop_required": working_state.get("sop_required"),
        "candidate_filter_notes": working_state.get("candidate_filter_notes"),
        "tool_call_history": working_state.get("tool_call_history"),
        "context_summary": working_state.get("context_summary"),
        "ready_for_planning": working_state.get("ready_for_planning"),
        "last_tool_result": None,
        "router_warning": None,
        "current_step": "sop_bootstrapped",
    }
    final_state = {**working_state, **result}
    result["working_context"] = _build_working_context(
        final_state,
        decision_event={
            "kind": "sop_bootstrap_completed",
            "tool_count": len(tool_specs),
            "ready_for_planning": bool(result.get("ready_for_planning")),
        },
    )
    return result


def router_warning_node(state: TripPlannerState) -> Dict[str, Any]:
    """Inject a corrective warning and send the flow back to the agent loop."""
    warning = state.get("router_warning") or _build_router_warning_message(state)
    result = {
        "router_warning": warning,
        "context_summary": _build_context_summary({**state, "router_warning": warning}),
        "current_step": "router_warning",
    }
    next_state = {**state, **result}
    result["working_context"] = _build_working_context(
        next_state,
        decision_event={"kind": "router_warning", "warning": warning},
    )
    return result


def forced_exit_with_best_effort_node(state: TripPlannerState) -> Dict[str, Any]:
    """Stop the loop after max retries and continue with the best available context."""
    reason = state.get("force_exit_reason") or _build_forced_exit_reason(state)
    result = {
        "forced_exit": True,
        "force_exit_reason": reason,
        "ready_for_planning": True,
        "context_summary": _build_context_summary(
            {
                **state,
                "forced_exit": True,
                "force_exit_reason": reason,
            }
        ),
        "current_step": "forced_exit_with_best_effort",
    }
    next_state = {**state, **result}
    result["working_context"] = _build_working_context(
        next_state,
        decision_event={"kind": "forced_exit", "reason": reason},
    )
    return result


def _run_route_experience_jit_node(
    state: TripPlannerState,
    *,
    node_name: str,
    decision_points: list[dict[str, Any]],
    current_step: str,
) -> dict[str, Any]:
    points = [dict(item) for item in decision_points[:3] if isinstance(item, dict)]
    warnings: list[str] = []
    retrieved_cards: list[dict[str, Any]] = []
    retrieved_facts: list[dict[str, Any]] = []
    ledger_entries: list[dict[str, Any]] = []

    if points:
        db = SessionLocal()
        try:
            for point in points:
                scenario = str(point.get("scenario") or "route_experience")
                try:
                    cards = retrieve_route_experience_cards(db, point, limit=3)
                    facts = route_cards_to_evidence_facts(cards, point)
                    retrieved_cards.extend(cards)
                    retrieved_facts.extend(facts)
                    ledger_entries.append(
                        _new_decision_ledger_entry(
                            decision_type="route_experience_retrieval_decision",
                            node=node_name,
                            action="jit_retrieve",
                            subject=scenario,
                            reason=str(point.get("reason") or "Route decision point needs experience retrieval."),
                            outcome=f"hit:{len(cards)}" if cards else "empty",
                            affected_items=[str(card.get("card_id")) for card in cards if card.get("card_id")],
                            evidence_fact_ids=[str(fact.get("fact_id")) for fact in facts if fact.get("fact_id")],
                            inputs={
                                "decision_point": point,
                                "limit": 3,
                                "priority_rule": "realtime_tool_evidence_over_route_experience",
                            },
                        )
                    )
                except Exception as exc:
                    warning = f"{node_name} failed for {scenario}: {exc}"
                    warnings.append(warning)
                    ledger_entries.append(
                        _new_decision_ledger_entry(
                            decision_type="route_experience_retrieval_decision",
                            node=node_name,
                            action="jit_retrieve",
                            subject=scenario,
                            reason=str(point.get("reason") or "Route decision point needs experience retrieval."),
                            outcome="failed",
                            inputs={
                                "decision_point": point,
                                "limit": 3,
                                "warning": warning,
                                "priority_rule": "realtime_tool_evidence_over_route_experience",
                            },
                        )
                    )
        finally:
            db.close()

    evidence_facts = _merge_evidence_facts(_copy_evidence_facts(state), retrieved_facts)
    route_experience_cards = _merge_route_experience_cards(
        _copy_route_experience_cards(state),
        retrieved_cards,
    )
    route_decision_points = _merge_route_decision_points(
        _copy_route_decision_points(state),
        points,
    )
    merged_warnings = [
        str(item)
        for item in list(state.get("warnings") or [])
        if str(item).strip()
    ]
    for warning in warnings:
        if warning and str(warning) not in merged_warnings:
            merged_warnings.append(str(warning))

    result: dict[str, Any] = {
        "route_decision_points": route_decision_points,
        "route_experience_cards": route_experience_cards,
        "evidence_facts": evidence_facts,
        "warnings": merged_warnings[-20:],
        "current_step": current_step,
    }
    if ledger_entries:
        result["decision_ledger"] = _append_decision_ledger(
            state,
            ledger_entries,
        )

    next_state = {**state, **result}
    result["working_context"] = _build_working_context(
        next_state,
        decision_event={
            "kind": node_name,
            "decision_points": len(points),
            "route_experience_cards": len(retrieved_cards),
            "route_experience_facts": len(retrieved_facts),
            "warnings": warnings,
        },
    )
    return result


def route_experience_preplan_node(state: TripPlannerState) -> Dict[str, Any]:
    """Run rule-based Route Experience JIT retrieval before plan generation."""
    print("[GRAPH] retrieving pre-plan route experience...")
    points = build_preplan_route_decision_points(
        state["request"],
        state.get("gathered_context") or {},
        max_points=3,
    )
    return _run_route_experience_jit_node(
        state,
        node_name="route_experience_preplan",
        decision_points=points,
        current_step="route_experience_preplan_done",
    )


def route_experience_postschedule_node(state: TripPlannerState) -> Dict[str, Any]:
    """Run rule-based Route Experience JIT retrieval after schedule generation."""
    print("[GRAPH] retrieving post-schedule route experience...")
    points = build_postschedule_route_decision_points(
        state["request"],
        state.get("final_plan") if isinstance(state.get("final_plan"), dict) else None,
        state.get("gathered_context") or {},
        max_points=3,
    )
    return _run_route_experience_jit_node(
        state,
        node_name="route_experience_postschedule",
        decision_points=points,
        current_step="route_experience_postschedule_done",
    )














def plan_trip_node(state: TripPlannerState) -> Dict[str, Any]:
    """Generate the final trip plan with the LLM."""
    print("[GRAPH] generating final trip plan...")
    
    request = state["request"]
    planning_state = {**state, "current_step": "planning_context_prepared"}
    working_context = _build_working_context(
        planning_state,
        decision_event={"kind": "planning_context_prepared"},
    )
    planning_state["working_context"] = working_context
    trip_context = dict(working_context.get("trip") or {})
    gathered_context = _copy_gathered_context(
        {"gathered_context": working_context.get("gathered_context") or state.get("gathered_context")}
    )
    planner_working_context_data = json.dumps(
        _compact_working_context_for_planner(working_context),
        ensure_ascii=False,
        indent=2,
    )
    context_summary = state.get("context_summary", "")
    attractions_data = state.get("attractions_data", "")
    weather_data = state.get("weather_data", "")
    hotel_data = state.get("hotel_data", "")
    memory_context = dict(working_context.get("memory_context") or {})
    inferred_preferences = str(memory_context.get("prompt_summary") or state.get("inferred_preferences") or "")
    city = trip_context.get("city", request.city)
    start_date = trip_context.get("start_date", request.start_date)
    end_date = trip_context.get("end_date", request.end_date)
    travel_days = trip_context.get("travel_days", request.travel_days)
    transportation = trip_context.get("transportation", request.transportation)
    accommodation = trip_context.get("accommodation", request.accommodation)
    preferences = list(trip_context.get("preferences") or request.preferences or [])
    free_text_input = str(trip_context.get("free_text_input") or getattr(request, "free_text_input", "") or "")

    planning_attractions, planning_local_events = _filter_planning_candidates(
        state,
        attractions=list(gathered_context.get("attractions") or []),
        local_events=list(gathered_context.get("local_events") or []),
    )

    if planning_attractions:
        attractions_data = json.dumps(planning_attractions, ensure_ascii=False, indent=2)
    if gathered_context.get("weather"):
        weather_data = json.dumps(gathered_context["weather"], ensure_ascii=False, indent=2)
    if gathered_context.get("hotels"):
        hotel_data = json.dumps(gathered_context["hotels"], ensure_ascii=False, indent=2)

    planner_local_events = [
        item
        for item in planning_local_events
        if isinstance(item, dict) and item.get("conflict_status") != "conflicting"
    ]
    if not planner_local_events:
        planner_local_events = list(planning_local_events)
    local_events_data = json.dumps(planner_local_events, ensure_ascii=False, indent=2)
    transit_evidence_data = json.dumps(gathered_context.get("transit_evidence") or [], ensure_ascii=False, indent=2)
    candidate_filter_notes_data = json.dumps(state.get("candidate_filter_notes") or [], ensure_ascii=False, indent=2)
    confirmed_plan = working_context.get("confirmed_plan")
    approved_plan_draft_data = (
        json.dumps(confirmed_plan, ensure_ascii=False, indent=2)
        if confirmed_plan
        else "none"
    )
    accepted_plan_feedbacks_data = json.dumps(
        list(working_context.get("accepted_feedbacks") or []),
        ensure_ascii=False,
        indent=2,
    )
    hotel_requirement_text = (
        "No overnight stay: do not recommend hotels; every day.hotel must be null and budget.total_hotels must be 0."
        if _is_no_hotel_accommodation(accommodation)
        else "Overnight stay required: recommend one concrete hotel per day and match the accommodation preference."
    )

    llm = create_llm()

    system_prompt = """You are a trip planning expert. Generate a detailed TripPlan JSON using the supplied WorkingContext and evidence.

Return only valid JSON with this structure:
{
  "city": "city name",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "day summary",
      "transportation": "transportation mode",
      "accommodation": "accommodation type",
      "hotel": null,
      "attractions": [],
      "meals": [
        {"type": "breakfast", "name": "breakfast", "description": "local breakfast", "estimated_cost": 30},
        {"type": "lunch", "name": "lunch", "description": "lunch recommendation", "estimated_cost": 50},
        {"type": "dinner", "name": "dinner", "description": "dinner recommendation", "estimated_cost": 80}
      ]
    }
  ],
  "weather_info": [],
  "overall_suggestions": "practical suggestions",
  "budget": {
    "total_attractions": 0,
    "total_hotels": 0,
    "total_meals": 0,
    "total_transportation": 0,
    "total": 0
  }
}

Requirements:
1. Arrange 2-3 attractions per day when evidence allows.
2. Include breakfast, lunch, and dinner every day.
3. Accommodation must follow the user's accommodation preference.
4. Consider distance and transfer burden between attractions.
5. Use real tool evidence before memories or route experience.
6. Return complete JSON only.
"""

    user_query = f"""Generate a {travel_days}-day trip plan for {city}. Treat WorkingContext as the source of truth.

Trip request:
- city: {city}
- dates: {start_date} to {end_date}
- days: {travel_days}
- transportation: {transportation}
- accommodation: {accommodation}
- preferences: {', '.join(preferences) if preferences else 'none'}

**WorkingContext snapshot:**
{planner_working_context_data}

Accommodation rule:
{hotel_requirement_text}

Attraction evidence:
{attractions_data}

Weather evidence:
{weather_data}

Hotel evidence:
{hotel_data}

Context summary:
{context_summary or 'none'}

Local event evidence:
{local_events_data}

Transit evidence:
{transit_evidence_data}

Candidate filter notes:
{candidate_filter_notes_data}

Confirmed plan preview:
{approved_plan_draft_data}

Accepted plan feedback:
{accepted_plan_feedbacks_data}
"""

    user_query += (
        "\nLocal event usage rule: treat local events as optional surprise candidates only. "
        "Prefer items where conflict_status is not conflicting, and do not let local events replace the core attraction plan."
    )
    user_query += (
        "\nPlan Preview usage rule: use the confirmed draft as user direction, but real tool evidence wins when there is a conflict."
    )
    user_query += (
        "\nRoute Experience usage rule: route memory is low-priority. Use it for sequencing, fatigue, rainy-day alternatives, "
        "and same-area grouping, but never override real-time EvidenceFacts."
    )

    if inferred_preferences:
        user_query += (
            "\n\nMemory Curator Agent behavior memory, for reference only; explicit current input wins:\n"
            f"{inferred_preferences}"
        )
    if free_text_input:
        user_query += f"\nAdditional user requirements: {free_text_input}"
    
    # 鐠嬪啰鏁LM
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query)
    ]
    
    response = llm.invoke(messages)
    final_plan_raw = response.content
    
    print(f"[GRAPH] Trip planning completed: {len(final_plan_raw)} chars")
    
    result = {
        "final_plan_raw": final_plan_raw,
        "current_step": "trip_planned"
    }
    result["working_context"] = _build_working_context(
        {**planning_state, **result},
        decision_event={
            "kind": "trip_planned",
            "raw_chars": len(final_plan_raw),
        },
    )
    return result


def error_handler_node(state: TripPlannerState) -> Dict[str, Any]:
    """Parse the raw LLM plan output into structured JSON."""
    print("[GRAPH] 閸欐垹鏁撻柨娆掝嚖閿涘奔濞囬悽銊ヮ槵閻劍鏌熷?..")
    
    error = state.get("error", "Unknown error")
    print(f"[GRAPH] error: {error}")
    
    # 閻㈢喐鍨氱粻鈧崡鏇犳畱婢跺洨鏁ょ拋鈥冲灊
    request = state["request"]
    fallback_plan = {
        "city": request.city,
        "start_date": request.start_date,
        "end_date": request.end_date,
        "days": [],
        "weather_info": [],
        "overall_suggestions": "A simplified fallback plan was generated because the workflow hit an error. Please verify details before use.",
    }
    
    return {
        "final_plan": fallback_plan,
        "current_step": "error_handled"
    }


def parse_plan_node(state: TripPlannerState) -> Dict[str, Any]:
    """Parse the raw LLM plan response into a normalized TripPlan payload."""
    print("[GRAPH] parsing trip plan...")

    final_plan_raw = state.get("final_plan_raw", "")
    parse_retry_count = state.get("parse_retry_count", 0)

    if not final_plan_raw:
        print("[GRAPH] no raw plan data found")
        return {
            "error": "No raw plan data found",
            "parse_retry_count": parse_retry_count + 1,
            "current_step": "parse_failed"
        }

    try:
        if "```json" in final_plan_raw:
            json_start = final_plan_raw.find("```json") + 7
            json_end = final_plan_raw.find("```", json_start)
            json_str = final_plan_raw[json_start:json_end].strip()
        elif "```" in final_plan_raw:
            json_start = final_plan_raw.find("```") + 3
            json_end = final_plan_raw.find("```", json_start)
            json_str = final_plan_raw[json_start:json_end].strip()
        elif "{" in final_plan_raw and "}" in final_plan_raw:
            json_start = final_plan_raw.find("{")
            json_end = final_plan_raw.rfind("}") + 1
            json_str = final_plan_raw[json_start:json_end]
        else:
            raise ValueError("Response does not contain a JSON object")

        gathered_context = state.get("gathered_context") or {}
        source_weather = gathered_context.get("weather")
        source_attractions = gathered_context.get("attractions")
        final_plan = normalize_trip_plan_payload(
            json.loads(json_str),
            state["request"],
            source_weather,
            source_attractions,
        )

        print(f"[GRAPH] parse succeeded: {final_plan.get('city', 'Unknown')} {len(final_plan.get('days', []))} days")

        return {
            "final_plan": final_plan,
            "parse_retry_count": 0,
            "current_step": "plan_parsed"
        }

    except Exception as e:
        print(f"[GRAPH] parse failed: {str(e)}")
        return {
            "error": f"Parse error: {str(e)}",
            "parse_retry_count": parse_retry_count + 1,
            "current_step": "parse_failed"
        }


def schedule_plan_node(state: TripPlannerState) -> Dict[str, Any]:
    print("[SCHEDULE] generating executable timeline...")

    final_plan = state.get("final_plan")
    request = state["request"]
    if not isinstance(final_plan, dict):
        return {
            "schedule_applied": False,
            "schedule_notes": ["schedule skipped because final_plan is not structured"],
            "days_to_reschedule": None,
            "current_step": "schedule_skipped"
        }

    gathered_context = state.get("gathered_context") or {}
    source_weather = gathered_context.get("weather")
    source_attractions = gathered_context.get("attractions")
    final_plan = normalize_trip_plan_payload(final_plan, request, source_weather, source_attractions)
    schedule_retry_count = state.get("schedule_retry_count", 0)
    requested_indexes = state.get("days_to_reschedule")

    cfg = ScheduleConfig(
        daily_start_time=request.daily_start_time or "09:00",
        daily_end_time=request.daily_end_time or "21:00",
        min_rest_time=request.min_rest_time or 15,
        default_travel_minutes=20,
        route_type=_infer_route_type(request.transportation),
        city=request.city,
    )

    days = final_plan.get("days", [])
    if not isinstance(days, list):
        return {
            "schedule_applied": False,
            "schedule_notes": ["schedule skipped because days is not a list"],
            "days_to_reschedule": None,
            "current_step": "schedule_skipped"
        }

    if isinstance(requested_indexes, list) and requested_indexes:
        target_indexes = sorted(
            {
                idx
                for idx in requested_indexes
                if isinstance(idx, int) and 0 <= idx < len(days)
            }
        )
    else:
        target_indexes = list(range(len(days)))

    warnings: list[str] = []
    schedule_failed = False
    scheduled_days: list[Any] = list(days)

    if not target_indexes:
        return {
            "final_plan": final_plan,
            "schedule_applied": True,
            "schedule_retry_count": schedule_retry_count,
            "schedule_notes": [],
            "days_to_reschedule": None,
            "current_step": "plan_scheduled"
        }

    worker_count = max(1, min(4, len(target_indexes)))
    future_map: dict[Any, int] = {}
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for idx in target_indexes:
            day = days[idx]
            if not isinstance(day, dict):
                warnings.append(f"Day {idx + 1} scheduling skipped: day is not a dict")
                continue
            future = executor.submit(schedule_day_plan, day, cfg)
            future_map[future] = idx

        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                scheduled_day, day_warnings = future.result()
                scheduled_days[idx] = scheduled_day
                warnings.extend([f"Day {idx + 1}: {warning}" for warning in day_warnings])
            except Exception as exc:
                schedule_failed = True
                warnings.append(f"Day {idx + 1} scheduling failed: {exc}")
                scheduled_days[idx] = days[idx]

    final_plan["days"] = scheduled_days
    if warnings:
        existing_warnings = final_plan.get("warnings")
        if not isinstance(existing_warnings, list):
            existing_warnings = []
        existing_warnings.extend([f"Schedule: {item}" for item in warnings])
        final_plan["warnings"] = _dedupe_text_list(existing_warnings)

    if warnings:
        print(f"[SCHEDULE] completed with {len(warnings)} warnings")
    else:
        print("[SCHEDULE] completed without warnings")
    gathered_context = state.get("gathered_context") or {}
    source_weather = gathered_context.get("weather")
    source_attractions = gathered_context.get("attractions")
    final_plan = normalize_trip_plan_payload(final_plan, request, source_weather, source_attractions)
    result = {
        "final_plan": final_plan,
        "schedule_applied": not schedule_failed,
        "schedule_retry_count": schedule_retry_count,
        "schedule_notes": warnings,
        "days_to_reschedule": None,
        "current_step": "plan_scheduled"
    }
    return _attach_decision_ledger(
        state,
        result,
        [
            _new_decision_ledger_entry(
                decision_type="schedule_adjustment_decision",
                node="schedule_plan",
                action="reschedule_days" if requested_indexes else "schedule_days",
                subject="itinerary_timeline",
                reason=(
                    "Reschedule patched days after plan repair."
                    if requested_indexes
                    else "Generate executable daily timeline within the current constraints."
                ),
                outcome="applied" if not schedule_failed else "partially_failed",
                affected_items=[f"day:{idx + 1}" for idx in target_indexes],
                inputs={
                    "target_indexes": target_indexes,
                    "schedule_notes": warnings,
                    "daily_start_time": cfg.daily_start_time,
                    "daily_end_time": cfg.daily_end_time,
                    "min_rest_time": cfg.min_rest_time,
                    "route_type": cfg.route_type,
                },
            )
        ],
        decision_event={
            "kind": "schedule_adjustment",
            "target_indexes": target_indexes,
            "schedule_applied": not schedule_failed,
        },
    )




def verify_plan_node(state: TripPlannerState) -> Dict[str, Any]:
    print("[GRAPH] verifying trip plan...")

    final_plan = state.get("final_plan")
    request = state["request"]
    violations = []

    if not final_plan:
        violations.append({
            "type": "missing_plan",
            "severity": "critical",
            "fixable": False,
            "message": "Final plan is missing",
        })
        return {
            "violations": violations,
            "verify_count": state.get("verify_count", 0) + 1,
            "current_step": "verify_failed",
        }

    required_fields = ["city", "start_date", "end_date", "days"]
    for field in required_fields:
        if field not in final_plan:
            violations.append({
                "type": "missing_field",
                "field": field,
                "severity": "critical",
                "fixable": field == "days",
                "message": f"Missing required field: {field}",
            })

    days = final_plan.get("days", [])
    max_attractions = max(1, int(getattr(request, "max_attractions_per_day", 4) or 4))
    if len(days) != request.travel_days:
        violations.append({
            "type": "days_mismatch",
            "severity": "critical",
            "fixable": True,
            "message": f"Plan has {len(days)} days but request requires {request.travel_days} days",
            "expected": request.travel_days,
            "actual": len(days),
        })

    for i, day in enumerate(days):
        day_violations = []
        day_required = ["date", "day_index", "attractions", "meals"]
        for field in day_required:
            if field not in day:
                day_violations.append(f"Missing field: {field}")

        attractions = day.get("attractions", [])
        if len(attractions) > max_attractions:
            violations.append({
                "type": "attraction_limit_exceeded",
                "day_index": i,
                "severity": "high",
                "fixable": True,
                "message": (
                    f"Day {i + 1} has {len(attractions)} attractions but the request allows "
                    f"at most {max_attractions}"
                ),
                "expected": max_attractions,
                "actual": len(attractions),
            })
        minimum_attractions = min(2, max_attractions)
        if len(attractions) < minimum_attractions:
            day_violations.append(
                f"Too few attractions: expected at least {minimum_attractions}, got {len(attractions)}"
            )

        meals = day.get("meals", [])
        if len(meals) < 3:
            day_violations.append(f"Incomplete meals: expected 3, got {len(meals)}")
        else:
            meal_types = {meal.get("type") for meal in meals}
            required_meal_types = {"breakfast", "lunch", "dinner"}
            missing_meals = required_meal_types - meal_types
            if missing_meals:
                day_violations.append(f"Missing meal types: {', '.join(missing_meals)}")

        for j, attraction in enumerate(attractions):
            if "name" not in attraction:
                day_violations.append(f"Attraction {j + 1} missing name")
            if "description" not in attraction:
                day_violations.append(f"Attraction {j + 1} missing description")
            if "location" not in attraction:
                day_violations.append(f"Attraction {j + 1} missing location")
            elif "longitude" not in attraction["location"] or "latitude" not in attraction["location"]:
                day_violations.append(f"Attraction {j + 1} has incomplete coordinates")

        if day_violations:
            violations.append({
                "type": "day_incomplete",
                "day_index": i,
                "severity": "high",
                "fixable": True,
                "message": f"Day {i + 1} itinerary is incomplete",
                "details": day_violations,
            })

    if "budget" not in final_plan:
        violations.append({
            "type": "missing_budget",
            "severity": "medium",
            "fixable": True,
            "message": "Missing budget information",
        })

    if violations:
        print(f"[GRAPH] Found {len(violations)} verification issues")
        for v in violations:
            print(f"   - [{v['severity']}] {v['message']}")
        return {
            "violations": violations,
            "current_step": "verify_failed",
        }

    print("[GRAPH] Verification passed")
    return {
        "violations": None,
        "current_step": "verify_passed",
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            payload = text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            payload = text[start:end].strip()
        elif "{" in text and "}" in text:
            start = text.find("{")
            end = text.rfind("}") + 1
            payload = text[start:end]
        else:
            return None
        data = json.loads(payload)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _build_fallback_day(request: Any, day_index: int) -> dict[str, Any]:
    base_date = datetime.strptime(request.start_date, "%Y-%m-%d") + timedelta(days=day_index)
    date_str = base_date.strftime("%Y-%m-%d")
    city = request.city
    accommodation = request.accommodation
    return {
        "date": date_str,
        "day_index": day_index,
        "description": f"Day {day_index + 1} light fallback itinerary",
        "transportation": request.transportation,
        "accommodation": accommodation,
        "hotel": None if _is_no_hotel_accommodation(accommodation) else {
            "name": f"{city} {accommodation}",
            "address": f"{city} city center",
            "location": {"longitude": 0.0, "latitude": 0.0},
            "price_range": "",
            "rating": "",
            "distance": "",
            "type": accommodation,
            "estimated_cost": 0,
        },
        "attractions": [
            {
                "name": f"{city} attraction A",
                "address": f"{city} city center",
                "location": {"longitude": 0.0, "latitude": 0.0},
                "visit_duration": 90,
                "description": "Fallback attraction A",
                "category": "attraction",
                "ticket_price": 0,
            },
            {
                "name": f"{city} attraction B",
                "address": f"{city} city center",
                "location": {"longitude": 0.0, "latitude": 0.0},
                "visit_duration": 90,
                "description": "Fallback attraction B",
                "category": "attraction",
                "ticket_price": 0,
            },
        ],
        "meals": [
            {"type": "breakfast", "name": "breakfast", "description": "Fallback breakfast", "estimated_cost": 0},
            {"type": "lunch", "name": "lunch", "description": "Fallback lunch", "estimated_cost": 0},
            {"type": "dinner", "name": "dinner", "description": "Fallback dinner", "estimated_cost": 0},
        ],
    }














def _transport_daily_party_estimate(request: Any, party_size: int) -> int:
    mode = str(getattr(request, "transportation", "") or "").lower() if request is not None else ""
    if any(term in mode for term in ("\u81ea\u9a7e", "driv", "car")):
        return 180
    if any(term in mode for term in ("\u6b65\u884c", "walk")):
        return 0
    if any(term in mode for term in ("\u6df7\u5408", "mixed", "taxi", "\u6253\u8f66")):
        return 60 * party_size
    return 30 * party_size


def _fallback_hotel_party_cost(request: Any, party_size: int) -> int:
    accommodation = str(getattr(request, "accommodation", "") or "").lower() if request is not None else ""
    if _is_no_hotel_accommodation(accommodation):
        return 0
    rooms = max(1, (party_size + 1) // 2)
    if any(term in accommodation for term in ("\u8c6a\u534e", "\u9ad8\u7aef", "luxury", "premium")):
        return 900 * rooms
    if any(term in accommodation for term in ("\u8212\u9002", "comfort")):
        return 480 * rooms
    return 280 * rooms


def _rebuild_budget(plan: dict[str, Any], request: Any | None = None) -> None:
    days = plan.get("days")
    if not isinstance(days, list):
        return

    party_size = max(1, int(getattr(request, "party_size", plan.get("party_size", 1)) or 1))
    plan["party_size"] = party_size
    total_attractions = 0
    total_hotels = 0
    total_meals = 0
    total_transportation = 0

    hotel_nights = max(0, len(days) - 1)
    actual_transport_total = 0
    day_costs: list[int] = []
    for day_index, day in enumerate(days):
        if not isinstance(day, dict):
            continue
        day_attractions = 0
        day_meals = 0
        day_hotel = 0
        for attraction in day.get("attractions", []) or []:
            cost = int(attraction.get("ticket_price", 0) or 0) * party_size
            total_attractions += cost
            day_attractions += cost
        for meal in day.get("meals", []) or []:
            cost = int(meal.get("estimated_cost", 0) or 0)
            meal_party_size = int(meal.get("party_size", 0) or 0)
            if meal_party_size != party_size:
                cost *= party_size
                meal["party_size"] = party_size
            total_meals += cost
            day_meals += cost
        hotel = day.get("hotel") or {}
        if isinstance(hotel, dict) and hotel and day_index < hotel_nights:
            cost = int(hotel.get("estimated_cost", 0) or 0)
            if cost <= 0:
                cost = _fallback_hotel_party_cost(request, party_size)
                hotel["estimated_cost"] = cost
                hotel["pricing_basis"] = "fallback estimate from accommodation level and party size"
            total_hotels += cost
            day_hotel += cost
        for item in day.get("timeline", []) or []:
            if isinstance(item, dict) and item.get("activity_type") == "transport":
                actual_transport_total += int(item.get("cost", 0) or 0)
        day_costs.append(day_attractions + day_meals + day_hotel)

    if actual_transport_total > 0:
        total_transportation = actual_transport_total
        daily_transport = 0
    else:
        daily_transport = _transport_daily_party_estimate(request, party_size)
        total_transportation = daily_transport * len(days)

    for index, day in enumerate(days):
        if isinstance(day, dict):
            day["total_cost"] = (day_costs[index] if index < len(day_costs) else 0) + daily_transport

    total = total_attractions + total_hotels + total_meals + total_transportation
    plan["budget"] = {
        "total_attractions": total_attractions,
        "total_hotels": total_hotels,
        "total_meals": total_meals,
        "total_transportation": total_transportation,
        "total": total,
    }
    max_budget = int(getattr(request, "max_budget", 0) or 0) if request is not None else 0
    plan["budget_usage"] = {
        "total_budget": max_budget or total,
        "used_budget": total,
        "remaining_budget": max(0, max_budget - total) if max_budget else 0,
        "breakdown": {
            "attractions": total_attractions,
            "hotels": total_hotels,
            "meals": total_meals,
            "transportation": total_transportation,
        },
        "over_budget": bool(max_budget and total > max_budget),
        "over_budget_amount": max(0, total - max_budget) if max_budget else 0,
    }
    warnings = list(plan.get("warnings") or [])
    warnings.append(
        f"Budget is an estimated party total for {party_size} traveler(s); restaurant and hotel prices require confirmation."
    )
    plan["warnings"] = _dedupe_text_list(warnings)


def _safe_int_value(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_location(value: Any) -> dict[str, float]:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    elif not isinstance(value, dict) and hasattr(value, "longitude") and hasattr(value, "latitude"):
        value = {"longitude": getattr(value, "longitude"), "latitude": getattr(value, "latitude")}
    if isinstance(value, dict):
        return {
            "longitude": _safe_float_or_none(value.get("longitude") or value.get("lng")) or 0.0,
            "latitude": _safe_float_or_none(value.get("latitude") or value.get("lat")) or 0.0,
        }
    return {"longitude": 0.0, "latitude": 0.0}


def _is_usable_location(value: Any) -> bool:
    location = _normalize_location(value)
    longitude = location["longitude"]
    latitude = location["latitude"]
    return -180 <= longitude <= 180 and -90 <= latitude <= 90 and not (longitude == 0.0 and latitude == 0.0)


def _normalize_lookup_key(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip().lower())


def _build_attraction_lookup(source_attractions: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in source_attractions or []:
        if not isinstance(item, dict):
            continue
        for key in (item.get("poi_id"), item.get("id"), item.get("name")):
            normalized = _normalize_lookup_key(key)
            if normalized:
                lookup.setdefault(normalized, item)
    return lookup


def _find_source_attraction(
    attraction: dict[str, Any],
    lookup: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    for key in (attraction.get("poi_id"), attraction.get("id"), attraction.get("name")):
        normalized = _normalize_lookup_key(key)
        if normalized and normalized in lookup:
            return lookup[normalized]

    name_key = _normalize_lookup_key(attraction.get("name"))
    if not name_key:
        return None
    for source_key, source in lookup.items():
        if name_key in source_key or source_key in name_key:
            return source
    return None


def _normalize_plan_days(
    plan: dict[str, Any],
    request: Any,
    source_attractions: list[dict[str, Any]] | None = None,
) -> None:
    days = plan.get("days")
    if not isinstance(days, list):
        days = []
        plan["days"] = days

    if len(days) > request.travel_days:
        plan["days"] = days[:request.travel_days]
        days = plan["days"]

    while len(days) < request.travel_days:
        days.append(_build_fallback_day(request, len(days)))

    source_attraction_lookup = _build_attraction_lookup(source_attractions)
    max_attractions = max(1, int(getattr(request, "max_attractions_per_day", 4) or 4))

    for idx, day in enumerate(days):
        if not isinstance(day, dict):
            days[idx] = _build_fallback_day(request, idx)
            continue
        day["day_index"] = idx
        if "date" not in day:
            base_date = datetime.strptime(request.start_date, "%Y-%m-%d") + timedelta(days=idx)
            day["date"] = base_date.strftime("%Y-%m-%d")
        day.setdefault("description", f"Day {idx + 1} itinerary")
        day["transportation"] = str(day.get("transportation") or request.transportation)
        day["accommodation"] = str(day.get("accommodation") or request.accommodation)

        if _is_no_hotel_accommodation(request.accommodation):
            day["hotel"] = None
        elif isinstance(day.get("hotel"), dict):
            hotel = day["hotel"]
            hotel["name"] = str(hotel.get("name") or f"{request.city}{request.accommodation}")
            hotel["address"] = str(hotel.get("address") or request.city)
            hotel["location"] = _normalize_location(hotel.get("location")) if hotel.get("location") else None
            hotel["price_range"] = str(hotel.get("price_range") or "")
            hotel["rating"] = str(hotel.get("rating") or "")
            hotel["distance"] = str(hotel.get("distance") or "")
            hotel["type"] = str(hotel.get("type") or request.accommodation)
            hotel["estimated_cost"] = _safe_int_value(hotel.get("estimated_cost"), 0)
            hotel["room_count"] = max(1, _safe_int_value(hotel.get("room_count"), 1))
            hotel["pricing_basis"] = str(hotel.get("pricing_basis") or "")

        normalized_attractions: list[dict[str, Any]] = []
        for attraction_index, attraction in enumerate(day.get("attractions") or []):
            if not isinstance(attraction, dict):
                continue
            name = str(attraction.get("name") or f"{request.city} attraction {attraction_index + 1}")
            attraction["name"] = name
            attraction["address"] = str(attraction.get("address") or request.city)
            attraction["location"] = _normalize_location(attraction.get("location"))
            source_attraction = _find_source_attraction(attraction, source_attraction_lookup)
            if source_attraction is not None and not _is_usable_location(attraction["location"]):
                source_location = _normalize_location(source_attraction.get("location"))
                if _is_usable_location(source_location):
                    attraction["location"] = source_location
                    if attraction["address"] == request.city and source_attraction.get("address"):
                        attraction["address"] = str(source_attraction["address"])
            attraction["visit_duration"] = _safe_int_value(attraction.get("visit_duration"), 90)
            attraction["description"] = str(attraction.get("description") or name)
            attraction["category"] = str(attraction.get("category") or "attraction")
            attraction["rating"] = _safe_float_or_none(attraction.get("rating"))
            attraction["photos"] = attraction.get("photos") if isinstance(attraction.get("photos"), list) else []
            attraction["poi_id"] = str(attraction.get("poi_id") or attraction.get("id") or "")
            attraction["ticket_price"] = _safe_int_value(attraction.get("ticket_price"), 0)
            normalized_attractions.append(attraction)
        day["attractions"] = normalized_attractions[:max_attractions]
        kept_attraction_names = {
            _normalize_lookup_key(item.get("name"))
            for item in day["attractions"]
            if item.get("name")
        }

        normalized_meals: list[dict[str, Any]] = []
        for meal_index, meal in enumerate(day.get("meals") or []):
            if not isinstance(meal, dict):
                continue
            meal["type"] = str(meal.get("type") or ["breakfast", "lunch", "dinner"][min(meal_index, 2)])
            meal["name"] = str(meal.get("name") or meal["type"])
            meal["description"] = str(meal.get("description") or meal["name"])
            meal["estimated_cost"] = _safe_int_value(meal.get("estimated_cost"), 0)
            meal["per_person_cost"] = (
                _safe_int_value(meal.get("per_person_cost"), 0)
                if meal.get("per_person_cost") is not None
                else None
            )
            meal["party_size"] = max(1, _safe_int_value(meal.get("party_size"), 1))
            meal["source_fact_ids"] = list(meal.get("source_fact_ids") or [])
            meal["evidence_status"] = str(meal.get("evidence_status") or "estimate_only")
            meal["address"] = str(meal.get("address") or "") or None
            meal["location"] = _normalize_location(meal.get("location")) if meal.get("location") else None
            normalized_meals.append(meal)
        day["meals"] = normalized_meals

        if isinstance(day.get("timeline"), list):
            normalized_timeline: list[dict[str, Any]] = []
            for item in day["timeline"]:
                if not isinstance(item, dict):
                    continue
                item["start_time"] = str(item.get("start_time") or "09:00")
                item["end_time"] = str(item.get("end_time") or item["start_time"])
                item["activity_type"] = str(item.get("activity_type") or "activity")
                item["activity_name"] = str(item.get("activity_name") or item["activity_type"])
                item["duration"] = _safe_int_value(item.get("duration"), 0)
                item["location"] = _normalize_location(item.get("location")) if item.get("location") else None
                item["cost"] = _safe_int_value(item.get("cost"), 0)
                if (
                    item["activity_type"] == "attraction"
                    and _normalize_lookup_key(item["activity_name"]) not in kept_attraction_names
                ):
                    continue
                normalized_timeline.append(item)
            day["timeline"] = normalized_timeline


def normalize_trip_plan_payload(
    plan: dict[str, Any],
    request: Any,
    source_weather: list[dict[str, Any]] | None = None,
    source_attractions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(plan, dict):
        return plan

    plan["city"] = str(plan.get("city") or request.city)
    plan["start_date"] = str(plan.get("start_date") or request.start_date)
    plan["end_date"] = str(plan.get("end_date") or request.end_date)
    plan["overall_suggestions"] = str(plan.get("overall_suggestions") or "Adjust the itinerary based on actual weather and venue opening hours.")
    raw_weather = source_weather if source_weather else plan.get("weather_info")
    weather_items: list[dict[str, Any]] = []
    if isinstance(raw_weather, list):
        for idx, item in enumerate(raw_weather):
            if not isinstance(item, dict):
                continue
            base_date = datetime.strptime(request.start_date, "%Y-%m-%d") + timedelta(days=idx)
            weather_items.append(
                {
                    "date": str(item.get("date") or base_date.strftime("%Y-%m-%d")),
                    "day_weather": str(item.get("day_weather") or item.get("weather") or ""),
                    "night_weather": str(item.get("night_weather") or ""),
                    "day_temp": item.get("day_temp", item.get("temperature", 0)),
                    "night_temp": item.get("night_temp", 0),
                    "wind_direction": str(item.get("wind_direction") or ""),
                    "wind_power": str(item.get("wind_power") or ""),
                }
            )
    plan["weather_info"] = weather_items
    if not isinstance(plan.get("warnings"), list) and plan.get("warnings") is not None:
        plan["warnings"] = [str(plan["warnings"])]
    if not isinstance(plan.get("time_conflicts"), list):
        plan["time_conflicts"] = None
    else:
        plan["time_conflicts"] = [
            {
                "conflict_type": str(item.get("conflict_type") or "unknown"),
                "severity": str(item.get("severity") or "low"),
                "description": str(item.get("description") or "No conflict description provided"),
                "affected_items": item.get("affected_items") if isinstance(item.get("affected_items"), list) else [],
                "day_index": item.get("day_index") if isinstance(item.get("day_index"), int) else None,
            }
            for item in plan["time_conflicts"]
            if isinstance(item, dict)
        ]
    if not isinstance(plan.get("budget_usage"), dict):
        plan["budget_usage"] = None
    _normalize_plan_days(plan, request, source_attractions)
    _rebuild_budget(plan, request)
    return plan


def _collect_failed_day_indexes(violations: list[dict[str, Any]], day_count: int) -> list[int]:
    indexes: set[int] = set()
    for violation in violations:
        idx = violation.get("day_index")
        if isinstance(idx, int) and 0 <= idx < day_count:
            indexes.add(idx)
    return sorted(indexes)


def fix_plan_node(state: TripPlannerState) -> Dict[str, Any]:
    print("[GRAPH] running local plan repair...")

    violations = state.get("violations", []) or []
    final_plan = state.get("final_plan", {})
    request = state["request"]
    llm = create_llm()

    if not isinstance(final_plan, dict):
        return {
            "final_plan": final_plan,
            "verify_count": state.get("verify_count", 0) + 1,
            "days_to_reschedule": None,
            "current_step": "plan_fixed_skipped",
        }

    # 娴犲懎顦╅悶鍡楀讲娣囶喖顦查惃?critical/high 闂傤噣顣介敍宀勪缉閸忓秵妫ら幇蹇庣疅閸ョ偟骞嗛妴?
    fixable_issues = [
        v for v in violations
        if v.get("severity") in ["critical", "high"] and v.get("fixable", True)
    ]
    if not fixable_issues:
        print("[GRAPH] No fixable critical/high issues; skipping local repair")
        return {
            "final_plan": final_plan,
            "final_plan_raw": json.dumps(final_plan, ensure_ascii=False),
            "verify_count": state.get("verify_count", 0) + 1,
            "days_to_reschedule": None,
            "current_step": "plan_fixed_skipped",
        }

    working_plan = json.loads(json.dumps(final_plan, ensure_ascii=False))
    _normalize_plan_days(working_plan, request)
    day_count = len(working_plan.get("days", []) or [])
    failed_day_indexes = _collect_failed_day_indexes(fixable_issues, day_count)
    if not failed_day_indexes:
        failed_day_indexes = list(range(day_count))

    issues_text = []
    for i, issue in enumerate(fixable_issues):
        line = f"{i + 1}. {issue.get('message', 'Unknown issue')}"
        if "expected" in issue:
            line += f" (expected: {issue.get('expected')}, actual: {issue.get('actual')})"
        if issue.get("details"):
            details = "\n".join(f"   - {detail}" for detail in issue.get("details", []))
            line += f"\n   Details:\n{details}"
        issues_text.append(line)

    day_payload = [
        working_plan["days"][idx]
        for idx in failed_day_indexes
        if 0 <= idx < day_count
    ]
    issues_block = "\n".join(issues_text)
    hard_constraints_block = _build_hard_constraints_block(state)
    route_experience_context_data = json.dumps(
        {
            "route_experience_cards": _compact_working_context_for_planner(
                _build_working_context({**state, "current_step": "fix_context_prepared"})
            ).get("route_experience_cards", []),
            "route_experience_claims": [
                {
                    "subject": fact.get("subject"),
                    "claim": fact.get("claim"),
                    "confidence": fact.get("confidence"),
                    "scope": fact.get("scope"),
                }
                for fact in _copy_evidence_facts(state)
                if fact.get("fact_type") == "route_experience"
            ][-9:],
            "priority_rule": "realtime_tool_evidence_over_route_experience",
        },
        ensure_ascii=False,
        indent=2,
    )

    system_prompt = "\n".join(
        [
            hard_constraints_block,
            "",
            "Route Experience Evidence (low priority; never override real-time tool evidence):",
            route_experience_context_data,
            "",
            "You are a local itinerary repair actor. Patch only the failed days. Do not rewrite the whole plan.",
            "",
            "Rules:",
            "1. Output only days that need replacement under the patched_days field.",
            "2. Every patched_day must include day_index, and day_index must be in range.",
            "3. Keep passed days unchanged.",
            "4. Fix the following issues:",
            issues_block,
            "",
            "Return JSON with a patched_days array.",
        ]
    )
    user_query = (
        f"Failed day indexes: {failed_day_indexes}\n"
        "Patch only these failed days. Keep all other days unchanged.\n"
        f"Original failed day payload:\n{json.dumps(day_payload, ensure_ascii=False, indent=2)}"
    )

    patched_indexes: list[int] = []
    try:
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_query),
            ]
        )
        payload = _extract_json_object(str(response.content))
        patched_days = payload.get("patched_days", []) if isinstance(payload, dict) else []

        if isinstance(patched_days, list):
            for item in patched_days:
                if not isinstance(item, dict):
                    continue
                idx = item.get("day_index")
                if not isinstance(idx, int) or idx < 0 or idx >= day_count:
                    continue
                item["day_index"] = idx
                working_plan["days"][idx] = item
                patched_indexes.append(idx)
    except Exception as exc:
        print(f"[GRAPH] Local repair LLM failed, using fallback day patches: {exc}")

    # 閼汇儲膩閸ㄥ婀幋鎰鏉╂柨娲栭張澶嬫櫏鐞涖儰绔甸敍灞煎▏閻劌鍘规惔鏇烇綖閸忓懎銇戠拹銉ャ亯閿涘瞼鈥樻穱婵呯瑝閸愬秵鏆ｆ禒钘夋礀閻滎垬鈧?
    if not patched_indexes:
        for idx in failed_day_indexes:
            if 0 <= idx < day_count:
                working_plan["days"][idx] = _build_fallback_day(request, idx)
                patched_indexes.append(idx)

    _normalize_plan_days(working_plan, request)
    _rebuild_budget(working_plan, request)

    warnings = working_plan.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    warnings.append(f"Local repair replaced {len(set(patched_indexes))} failed days")
    working_plan["warnings"] = _dedupe_text_list(warnings)

    print(f"[GRAPH] Local repair completed; patched {len(set(patched_indexes))} days")

    result = {
        "final_plan": working_plan,
        "final_plan_raw": json.dumps(working_plan, ensure_ascii=False),
        "days_to_reschedule": sorted(set(patched_indexes)),
        "verify_count": state.get("verify_count", 0) + 1,
        "current_step": "plan_fixed_partial",
    }
    return _attach_decision_ledger(
        state,
        result,
        [
            _new_decision_ledger_entry(
                decision_type="schedule_adjustment_decision",
                node="fix_plan",
                action="request_reschedule",
                subject="failed_days",
                reason="Verification found fixable critical/high issues, so only failed days were patched and queued for rescheduling.",
                outcome="patched_days",
                affected_items=[f"day:{idx + 1}" for idx in sorted(set(patched_indexes))],
                inputs={
                    "failed_day_indexes": failed_day_indexes,
                    "patched_indexes": sorted(set(patched_indexes)),
                    "fixable_issues": fixable_issues,
                },
            )
        ],
        decision_event={
            "kind": "repair_requested_reschedule",
            "patched_indexes": sorted(set(patched_indexes)),
        },
    )


# ==================== 閺夆€叉鐠侯垳鏁遍崙鑺ユ殶 ====================

def _infer_route_type(transportation: str | None) -> str:
    text = str(transportation or "").lower()
    if any(keyword in text for keyword in ["taxi", "car", "driving", "drive"]):
        return "driving"
    if any(keyword in text for keyword in ["bus", "subway", "metro", "transit", "public"]):
        return "transit"
    return "walking"


def _dedupe_text_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result












def info_gathering_router(state: TripPlannerState) -> str:
    if state.get("force_exit_reason"):
        return "forced_exit_with_best_effort"
    if state.get("loop_count", 0) >= state.get("max_loops", 5):
        return "forced_exit_with_best_effort"

    output = state.get("agent_output") or {}
    action = output.get("action")
    tool_name = output.get("tool_name")

    if action == "call_tool":
        if tool_name in INFO_GATHERING_TOOL_NAMES:
            return str(tool_name)
        return "router_warning"

    if action == "submit_context":
        if all_required_sop_completed(state) and output.get("ready_for_planning") is True:
            return "travel_orchestrator"
        return "router_warning"

    if action == "continue":
        if _missing_required_steps(state):
            return "router_warning"
        return "info_gathering_agent"

    return "router_warning"




def should_retry_parse(state: TripPlannerState) -> Literal["schedule_plan", "parse_plan", "error_handler"]:
    if state.get("current_step") == "plan_parsed":
        return "schedule_plan"

    parse_retry_count = state.get("parse_retry_count", 0)
    MAX_PARSE_RETRIES = 3

    if parse_retry_count >= MAX_PARSE_RETRIES:
        print(f"[GRAPH] Parse retries reached limit ({MAX_PARSE_RETRIES}); entering error handler")
        return "error_handler"

    print(f"[GRAPH] Retrying parse ({parse_retry_count}/{MAX_PARSE_RETRIES})")
    return "parse_plan"


def should_fix_or_end(state: TripPlannerState) -> Literal["fix_plan", "END"]:
    violations = state.get("violations")
    verify_count = state.get("verify_count", 0)
    MAX_VERIFY_ATTEMPTS = 2

    print(f"[DEBUG] violations={violations is not None}, verify_count={verify_count}")

    if not violations:
        print("[GRAPH] Verification passed; ending")
        return "END"

    print(f"[DEBUG] violation count: {len(violations)}")

    unfixable = [v for v in violations if not v.get("fixable", True)]
    if unfixable:
        print(f"[GRAPH] Found {len(unfixable)} unfixable issues; ending")
        for v in unfixable:
            print(f"   - {v['message']}")
        return "END"

    if verify_count >= MAX_VERIFY_ATTEMPTS:
        print(f"[GRAPH] Repair attempts reached {verify_count}; accepting current result")
        return "END"

    fixable_important = [
        v for v in violations
        if v.get("severity") in ["critical", "high"] and v.get("fixable", True)
    ]

    print(f"[DEBUG] important fixable issue count: {len(fixable_important)}")
    for v in fixable_important:
        print(f"   - severity={v.get('severity')}, fixable={v.get('fixable')}, msg={v.get('message')}")

    if len(fixable_important) > 3:
        print(f"[GRAPH] Too many fixable issues ({len(fixable_important)}); accepting current result")
        return "END"

    if len(fixable_important) > 0:
        print(f"[GRAPH] Found {len(fixable_important)} important fixable issues; attempting repair")
        for v in fixable_important:
            print(f"   - {v['message']}")
        return "fix_plan"

    print(f"[GRAPH] Only medium/low issues ({len(violations)}); accepting current result")
    return "END"

# Specialist Actor implementations live in role packages. Keep lazy
# backward-compatible access for tests and older call sites importing from
# app.graph.nodes without creating role/core import cycles.
_ACTOR_EXPORTS = {
    "memory_curator_node": ("app.agents.memory_curator.actor", "memory_curator_node"),
    "travel_orchestrator_node": ("app.agents.travel_orchestrator.actor", "travel_orchestrator_node"),
    "travel_orchestrator_router": ("app.agents.travel_orchestrator.actor", "travel_orchestrator_router"),
    "_sanitize_info_scout_plan": ("app.agents.info_scout.actor", "_sanitize_info_scout_plan"),
    "info_scout_agent_node": ("app.agents.info_scout.actor", "info_scout_agent_node"),
    "info_scout_dispatch_router": ("app.agents.info_scout.actor", "info_scout_dispatch_router"),
    "info_scout_tool_worker_node": ("app.agents.info_scout.actor", "info_scout_tool_worker_node"),
    "info_scout_collect_node": ("app.agents.info_scout.actor", "info_scout_collect_node"),
    "info_scout_collect_router": ("app.agents.info_scout.actor", "info_scout_collect_router"),
    "_fallback_itinerary_skeleton": ("app.agents.route_strategist.actor", "_fallback_itinerary_skeleton"),
    "_skeleton_to_trip_plan_draft": ("app.agents.route_strategist.actor", "_skeleton_to_trip_plan_draft"),
    "route_strategist_agent_node": ("app.agents.route_strategist.actor", "route_strategist_agent_node"),
    "hybrid_scheduler_agent_node": ("app.agents.hybrid_scheduler.actor", "hybrid_scheduler_agent_node"),
    "_repair_plan_within_quality_boundary": ("app.agents.quality_critic.actor", "_repair_plan_within_quality_boundary"),
    "quality_critic_agent_node": ("app.agents.quality_critic.actor", "quality_critic_agent_node"),
    "quality_critic_router": ("app.agents.quality_critic.actor", "quality_critic_router"),
}


def __getattr__(name: str):
    if name not in _ACTOR_EXPORTS:
        raise AttributeError(name)
    from importlib import import_module

    module_name, attr_name = _ACTOR_EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value

