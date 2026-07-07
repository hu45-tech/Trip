from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..config import build_langchain_run_config, get_settings

TravelActor = Literal[
    "info_scout",
    "route_strategist",
    "hybrid_scheduler",
    "quality_critic",
    "finish",
]


class TravelOrchestratorDecision(BaseModel):
    """Structured routing decision for the next travel-planning actor."""

    model_config = ConfigDict(extra="ignore")

    next_agent: TravelActor
    confidence: float = Field(default=0.75, ge=0, le=1)
    reason: str = ""
    handoff_summary: str = ""
    required_context_gaps: list[str] = Field(default_factory=list)
    blocked_by: list[str] = Field(default_factory=list)


class TravelOrchestratorResult(BaseModel):
    """Graph-ready Travel Orchestrator output."""

    model_config = ConfigDict(extra="ignore")

    evaluation_mode: Literal["llm", "fallback"] = "fallback"
    decision: TravelOrchestratorDecision
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    def to_state(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def orchestrate_next_agent(*, working_context: dict[str, Any]) -> TravelOrchestratorResult:
    """Choose the next actor from Working Context without doing travel planning."""

    context = _compact_orchestrator_context(working_context)
    settings = get_settings()
    use_llm = bool(getattr(settings, "travel_orchestrator_use_llm", True))
    llm_error: str | None = None
    llm_decision: TravelOrchestratorDecision | None = None

    if use_llm and getattr(settings, "llm_api_key", ""):
        try:
            llm_decision = _call_travel_orchestrator_llm(context)
        except Exception as exc:
            llm_error = str(exc)

    fallback = _fallback_decision(context)
    if llm_decision is None:
        return _build_result(
            context=context,
            decision=fallback,
            evaluation_mode="fallback",
            error=llm_error,
            guarded=False,
        )

    guarded = False
    decision = llm_decision
    if not _is_decision_allowed(context, llm_decision):
        decision = TravelOrchestratorDecision(
            next_agent=fallback.next_agent,
            confidence=min(llm_decision.confidence, fallback.confidence),
            reason=(
                f"LLM proposed {llm_decision.next_agent}, but Working Context guardrails require "
                f"{fallback.next_agent}: {fallback.reason}"
            ),
            handoff_summary=fallback.handoff_summary,
            required_context_gaps=fallback.required_context_gaps,
            blocked_by=fallback.blocked_by,
        )
        guarded = True

    return _build_result(
        context=context,
        decision=decision,
        evaluation_mode="llm",
        error=None,
        guarded=guarded,
    )


def _call_travel_orchestrator_llm(context: dict[str, Any]) -> TravelOrchestratorDecision:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    model = getattr(settings, "travel_orchestrator_model", None) or settings.llm_model
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "travel_orchestrator_decision",
            "strict": True,
            "schema": TravelOrchestratorDecision.model_json_schema(),
        },
    }
    run_config = build_langchain_run_config("Travel Orchestrator LLM", model=model)
    llm = ChatOpenAI(
        model=model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
        model_kwargs={"response_format": response_format},
        tags=run_config["tags"],
        metadata=run_config["metadata"],
    ).with_config(run_config)
    system_prompt = (
        "You are the Travel Orchestrator in a multi-agent trip-planning graph. "
        "Your only job is to choose the next actor from Working Context and explain the handoff. "
        "Do not generate an itinerary, do not call tools, do not invent facts, and do not write memory. "
        "Choose one next_agent from: info_scout, route_strategist, "
        "hybrid_scheduler, quality_critic, finish."
    )
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(context, ensure_ascii=False, indent=2)),
        ]
    )
    payload = _extract_json_payload(response.content)
    return TravelOrchestratorDecision.model_validate(payload)


def _extract_json_payload(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        content = "".join(parts)
    if not isinstance(content, str):
        raise TypeError(f"Unsupported LLM response content type: {type(content)!r}")
    text = content.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    parsed = json.loads(text.strip())
    if not isinstance(parsed, dict):
        raise TypeError("Travel Orchestrator output must be a JSON object.")
    return parsed


def _compact_orchestrator_context(working_context: dict[str, Any]) -> dict[str, Any]:
    working_context = working_context if isinstance(working_context, dict) else {}
    collection = dict(working_context.get("collection_status") or {})
    decision_state = dict(working_context.get("decision_state") or {})
    gathered = working_context.get("gathered_context") if isinstance(working_context.get("gathered_context"), dict) else {}
    return {
        "trip": dict(working_context.get("trip") or {}),
        "constraints": dict(working_context.get("constraints") or {}),
        "memory_context": _summarize_memory_context(working_context.get("memory_context")),
        "travel_intent": _summarize_travel_intent(working_context.get("travel_intent")),
        "info_scout": _summarize_info_scout_context(working_context.get("info_scout")),
        "route_strategy": _summarize_route_strategy(working_context.get("route_strategy")),
        "scheduler": _summarize_scheduler_context(working_context.get("scheduler")),
        "quality_report": _summarize_quality_report(working_context.get("quality_report")),
        "collection_status": {
            "ready_for_planning": bool(collection.get("ready_for_planning")),
            "missing_steps": list(collection.get("missing_steps") or []),
            "required": dict(collection.get("required") or {}),
            "completed": dict(collection.get("completed") or {}),
        },
        "context_counts": {
            "attractions": len(gathered.get("attractions") or []),
            "weather": len(gathered.get("weather") or []) if isinstance(gathered.get("weather"), list) else int(bool(gathered.get("weather"))),
            "hotels": len(gathered.get("hotels") or []),
            "local_events": len(gathered.get("local_events") or []),
            "transit_evidence": len(gathered.get("transit_evidence") or []),
            "evidence_facts": len(working_context.get("evidence_facts") or []),
            "route_decision_points": len(working_context.get("route_decision_points") or []),
            "route_experience_cards": len(working_context.get("route_experience_cards") or []),
        },
        "decision_state": {
            "current_step": decision_state.get("current_step"),
            "loop_count": decision_state.get("loop_count"),
            "max_loops": decision_state.get("max_loops"),
            "router_warning": decision_state.get("router_warning"),
            "forced_exit": bool(decision_state.get("forced_exit")),
            "force_exit_reason": decision_state.get("force_exit_reason"),
        },
        "warnings": list(working_context.get("warnings") or [])[-6:],
        "recent_decisions": [
            item
            for item in list(working_context.get("decision_log") or [])[-6:]
            if isinstance(item, dict)
        ],
    }


def _summarize_memory_context(memory_context: Any) -> dict[str, Any]:
    if not isinstance(memory_context, dict):
        return {}
    diagnostics = memory_context.get("diagnostics") if isinstance(memory_context.get("diagnostics"), dict) else {}
    return {
        "evaluation_mode": memory_context.get("evaluation_mode"),
        "prompt_summary": str(memory_context.get("prompt_summary") or "")[:600],
        "selected_count": diagnostics.get("selected_count"),
        "suppressed_count": diagnostics.get("suppressed_count"),
        "conflict_count": diagnostics.get("conflict_count"),
    }


def _summarize_travel_intent(travel_intent: Any) -> dict[str, Any]:
    if not isinstance(travel_intent, dict):
        return {}
    return {
        "party_type": travel_intent.get("party_type"),
        "budget_posture": travel_intent.get("budget_posture"),
        "pace": travel_intent.get("pace"),
        "hotel_quality_floor": travel_intent.get("hotel_quality_floor"),
        "rhythm_preference": travel_intent.get("rhythm_preference"),
        "dining_preference": travel_intent.get("dining_preference"),
        "hard_constraints": list(travel_intent.get("hard_constraints") or [])[:8],
        "soft_preferences": list(travel_intent.get("soft_preferences") or [])[:8],
        "reason": str(travel_intent.get("reason") or "")[:400],
    }


def _summarize_info_scout_context(info_scout: Any) -> dict[str, Any]:
    if not isinstance(info_scout, dict):
        return {}
    evidence = [item for item in list(info_scout.get("evidence_facts") or []) if isinstance(item, dict)]
    evidence_count = info_scout.get("evidence_count")
    if evidence_count is None:
        evidence_count = len(evidence)
    return {
        "evidence_count": int(evidence_count or 0),
        "fact_types": sorted({str(item.get("fact_type")) for item in evidence if item.get("fact_type")}),
        "plan_stage_count": len((info_scout.get("plan") or {}).get("stages") or []) if isinstance(info_scout.get("plan"), dict) else 0,
    }


def _summarize_route_strategy(route_strategy: Any) -> dict[str, Any]:
    if not isinstance(route_strategy, dict):
        return {}
    skeleton = route_strategy.get("itinerary_skeleton") if isinstance(route_strategy.get("itinerary_skeleton"), dict) else {}
    has_skeleton = bool(skeleton) or bool(route_strategy.get("has_skeleton"))
    return {
        "has_skeleton": has_skeleton,
        "day_count": len(skeleton.get("days") or []) or int(route_strategy.get("day_count") or 0),
        "decision_count": len(skeleton.get("global_decisions") or []) or int(route_strategy.get("decision_count") or 0),
        "evaluation_mode": route_strategy.get("evaluation_mode"),
    }


def _summarize_scheduler_context(scheduler: Any) -> dict[str, Any]:
    if not isinstance(scheduler, dict):
        return {}
    return {
        "schedule_applied": bool(scheduler.get("schedule_applied")),
        "schedule_notes_count": len(scheduler.get("schedule_notes") or []),
    }


def _summarize_quality_report(report: Any) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {}
    return {
        "passed": report.get("passed"),
        "overall_score": report.get("overall_score"),
        "needs_reschedule": report.get("needs_reschedule"),
        "attempt_count": report.get("attempt_count"),
    }


def _fallback_decision(context: dict[str, Any]) -> TravelOrchestratorDecision:
    collection = dict(context.get("collection_status") or {})
    missing_steps = [str(item) for item in list(collection.get("missing_steps") or []) if str(item).strip()]
    info_scout = dict(context.get("info_scout") or {})
    route_strategy = dict(context.get("route_strategy") or {})
    scheduler = dict(context.get("scheduler") or {})
    quality_report = dict(context.get("quality_report") or {})

    if quality_report.get("passed") is True:
        return TravelOrchestratorDecision(
            next_agent="finish",
            confidence=0.92,
            reason="Quality Critic passed the scheduled TripPlan.",
            handoff_summary="Return the final TripPlan.",
        )
    if quality_report.get("needs_reschedule") is True:
        return TravelOrchestratorDecision(
            next_agent="hybrid_scheduler",
            confidence=0.84,
            reason="Quality Critic repaired plan content and requested deterministic rescheduling.",
            handoff_summary="Reschedule repaired days and preserve semantic route decisions.",
        )
    if scheduler.get("schedule_applied") is True:
        return TravelOrchestratorDecision(
            next_agent="quality_critic",
            confidence=0.86,
            reason="Hybrid Scheduler produced a scheduled plan; Quality Critic should score and repair if needed.",
            handoff_summary="Evaluate structure, schedule quality, and requirement fit.",
        )
    if route_strategy.get("has_skeleton"):
        return TravelOrchestratorDecision(
            next_agent="hybrid_scheduler",
            confidence=0.84,
            reason="Route Strategist produced an ItinerarySkeleton; Hybrid Scheduler should create the timeline.",
            handoff_summary="Convert skeleton to a TripPlan draft and apply deterministic scheduling.",
        )
    if collection.get("ready_for_planning") is True and not missing_steps and info_scout.get("evidence_count", 0) > 0:
        return TravelOrchestratorDecision(
            next_agent="route_strategist",
            confidence=0.78,
            reason="Required evidence is complete; Route Strategist should make semantic keep/degrade/drop decisions.",
            handoff_summary="Produce an ItinerarySkeleton without timeline fields.",
        )

    return TravelOrchestratorDecision(
        next_agent="info_scout",
        confidence=0.76,
        reason="Working Context is not complete enough for planning.",
        handoff_summary="Collect missing required facts before route strategy and plan generation.",
        required_context_gaps=missing_steps,
        blocked_by=missing_steps,
    )


def _is_decision_allowed(context: dict[str, Any], decision: TravelOrchestratorDecision) -> bool:
    fallback = _fallback_decision(context)
    return decision.next_agent == fallback.next_agent


def _build_result(
    *,
    context: dict[str, Any],
    decision: TravelOrchestratorDecision,
    evaluation_mode: Literal["llm", "fallback"],
    error: str | None,
    guarded: bool,
) -> TravelOrchestratorResult:
    diagnostics = {
        "actor": "Travel Orchestrator",
        "status": "completed",
        "evaluation_mode": evaluation_mode,
        "guarded": guarded,
        "reason": decision.reason,
        "next_agent": decision.next_agent,
        "confidence": decision.confidence,
        "context_gaps": list(decision.required_context_gaps),
        "current_step": (context.get("decision_state") or {}).get("current_step"),
    }
    if error:
        diagnostics["llm_error"] = error
    return TravelOrchestratorResult(
        evaluation_mode=evaluation_mode,
        decision=decision,
        diagnostics=diagnostics,
    )
