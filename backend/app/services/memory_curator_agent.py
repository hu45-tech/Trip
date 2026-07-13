from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..config import build_langchain_run_config, get_settings
from ..models.schemas import TripRequest

MemoryConflictType = Literal[
    "pace_conflict",
    "interest_conflict",
    "budget_conflict",
    "transport_conflict",
    "hotel_conflict",
    "negative_preference_conflict",
    "context_mismatch",
    "other",
]

MemoryDecisionAction = Literal[
    "keep_left",
    "keep_right",
    "keep_both_with_note",
    "suppress_both_for_this_request",
]


class MemoryCandidate(BaseModel):
    """Serializable memory candidate passed into the Memory Curator Agent."""

    model_config = ConfigDict(extra="ignore")

    memory_id: str
    memory_type: str
    content: str
    source: str = ""
    signal: str = ""
    weight: float = Field(default=1.0, ge=0, le=1)
    created_at: str | None = None
    source_trip_plan_id: str | None = None
    scope: dict[str, Any] = Field(default_factory=dict)
    supporting_episode_ids: list[str] = Field(default_factory=list)
    explicit_feedback: bool = False

    @field_validator("memory_id", "memory_type", "content", mode="before")
    @classmethod
    def normalize_required_text(cls, value: Any) -> str:
        return str(value or "").strip()


class MemoryConflict(BaseModel):
    """Semantic conflict detected among candidate memories or against the current request."""

    model_config = ConfigDict(extra="ignore")

    conflict_id: str
    left_memory_id: str
    right_memory_id: str | None = None
    conflict_type: MemoryConflictType = "other"
    reason: str = ""


class MemoryConflictDecision(BaseModel):
    """Decision for one conflict pair."""

    model_config = ConfigDict(extra="ignore")

    conflict_id: str
    action: MemoryDecisionAction
    kept_memory_ids: list[str] = Field(default_factory=list)
    suppressed_memory_ids: list[str] = Field(default_factory=list)
    note: str = ""


class MemoryWeightAdjustment(BaseModel):
    """Curator confidence adjustment for one candidate memory."""

    model_config = ConfigDict(extra="ignore")

    memory_id: str
    adjusted_weight: float = Field(ge=0, le=1)
    reason: str = ""


class MemoryCuratorLLMOutput(BaseModel):
    """Strict LLM output: only conflict detection, decisions, and weight adjustments."""

    model_config = ConfigDict(extra="ignore")

    conflicts: list[MemoryConflict] = Field(default_factory=list)
    decisions: list[MemoryConflictDecision] = Field(default_factory=list)
    weight_adjustments: list[MemoryWeightAdjustment] = Field(default_factory=list)


class MemoryCuratorResult(BaseModel):
    """Graph-ready Memory Curator output."""

    model_config = ConfigDict(extra="ignore")

    evaluation_mode: Literal["llm", "fallback"] = "fallback"
    prompt_summary: str = ""
    candidates: list[MemoryCandidate] = Field(default_factory=list)
    conflicts: list[MemoryConflict] = Field(default_factory=list)
    decisions: list[MemoryConflictDecision] = Field(default_factory=list)
    weight_adjustments: list[MemoryWeightAdjustment] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)
    soft_preferences: list[str] = Field(default_factory=list)
    contextual_experiences: list[dict[str, Any]] = Field(default_factory=list)
    selected_memories: list[dict[str, Any]] = Field(default_factory=list)
    suppressed_memories: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    def to_state(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def curate_memory_context(
    *,
    request: TripRequest,
    memory_candidates: list[dict[str, Any]] | None,
) -> MemoryCuratorResult:
    """Curate raw behavior memories into a prompt-ready context."""

    candidates = _validate_candidates(memory_candidates or [])
    if not candidates:
        return MemoryCuratorResult(
            evaluation_mode="fallback",
            prompt_summary="",
            candidates=[],
            diagnostics={
                "actor": "Memory Curator",
                "status": "skipped",
                "reason": "No behavior memory candidates were retrieved.",
            },
        )

    settings = get_settings()
    use_llm = bool(getattr(settings, "memory_curator_use_llm", True))
    llm_output: MemoryCuratorLLMOutput | None = None
    llm_error: str | None = None

    if use_llm and getattr(settings, "llm_api_key", ""):
        try:
            llm_output = _call_memory_curator_llm(request, candidates)
        except Exception as exc:
            llm_error = str(exc)

    if llm_output is None:
        fallback_output = _rule_based_curator_output(request, candidates)
        return _build_curator_result(
            request=request,
            candidates=candidates,
            llm_output=fallback_output,
            evaluation_mode="fallback",
            error=llm_error,
        )

    return _build_curator_result(
        request=request,
        candidates=candidates,
        llm_output=llm_output,
        evaluation_mode="llm",
        error=None,
    )


def _validate_candidates(raw_candidates: list[dict[str, Any]]) -> list[MemoryCandidate]:
    candidates: list[MemoryCandidate] = []
    seen: set[str] = set()
    allowed_types = {"profile", "preference", "dislike", "habit", "constraint", "summary"}
    for raw in raw_candidates:
        if not isinstance(raw, dict):
            continue
        try:
            candidate = MemoryCandidate.model_validate(raw)
        except ValidationError:
            continue
        if not candidate.memory_id or candidate.memory_id in seen:
            continue
        if candidate.memory_type not in allowed_types:
            continue
        seen.add(candidate.memory_id)
        candidates.append(candidate)
    return candidates


def _call_memory_curator_llm(
    request: TripRequest,
    candidates: list[MemoryCandidate],
) -> MemoryCuratorLLMOutput:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    model = getattr(settings, "memory_curator_model", None) or settings.llm_model
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "memory_curator_output",
            "strict": True,
            "schema": MemoryCuratorLLMOutput.model_json_schema(),
        },
    }
    run_config = build_langchain_run_config("Memory Curator LLM", model=model)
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
        "你是旅行规划系统中的 Memory Curator Agent。"
        "你只能做三件事：冲突检测、优先级裁决、置信度调整。"
        "不要生成行程，不要新增用户偏好，不要调用工具。"
        "只能引用输入 memory_id。输出必须严格匹配 JSON schema。"
    )
    user_payload = {
        "current_request": _request_summary(request),
        "memory_candidates": [candidate.model_dump(mode="json") for candidate in candidates],
        "decision_rules": [
            "当前用户明确输入优先于历史记忆。",
            "低置信、来源弱或语境差异大的记忆应降权，不要直接丢弃。",
            "如果两个记忆只是适用场景不同，不要标记为冲突。",
            "profile 通常比单次 request memory 更稳定，但不能覆盖当前请求。",
        ],
    }
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(user_payload, ensure_ascii=False, indent=2)),
        ]
    )
    payload = _extract_json_payload(response.content)
    return MemoryCuratorLLMOutput.model_validate(payload)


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
        raise TypeError("Memory Curator output must be a JSON object.")
    return parsed


def _rule_based_curator_output(
    request: TripRequest,
    candidates: list[MemoryCandidate],
) -> MemoryCuratorLLMOutput:
    conflicts: list[MemoryConflict] = []
    decisions: list[MemoryConflictDecision] = []
    adjustments: list[MemoryWeightAdjustment] = []
    request_text = _request_text(request)

    for candidate in candidates:
        lowered = candidate.content.lower()
        adjusted = candidate.weight
        reason = ""
        if candidate.source == "request":
            adjusted = min(adjusted, 0.72)
            reason = "Single request-sourced memory is useful but weaker than stable profile or edit evidence."
        if "博物馆" in request_text and any(token in candidate.content for token in ["减少历史文化", "减少文化", "密集文化"]):
            adjusted = min(adjusted, 0.35)
            reason = "Current request asks for museum/culture context, so this culture-avoidance memory is down-weighted."
        if any(token in request_text for token in ["轻松", "少走路"]) and any(
            token in candidate.content for token in ["增加景点数量", "充实的行程", "高密度"]
        ):
            adjusted = min(adjusted, 0.35)
            reason = "Current request favors relaxed pacing, so dense-itinerary memory is down-weighted."
        if any(token in request_text for token in ["多安排", "尽量多"]) and any(
            token in candidate.content for token in ["不要太满", "轻松节奏", "不过度赶路"]
        ):
            adjusted = min(adjusted, 0.55)
            reason = "Current request asks for higher coverage, so relaxed pacing memory should be contextual."
        if adjusted < candidate.weight:
            adjustments.append(
                MemoryWeightAdjustment(
                    memory_id=candidate.memory_id,
                    adjusted_weight=round(max(adjusted, _min_weight()), 3),
                    reason=reason or "Memory relevance is weaker for the current request.",
                )
            )

    relaxed = [item for item in candidates if any(token in item.content for token in ["轻松", "少走路", "不过度赶路"])]
    dense = [item for item in candidates if any(token in item.content for token in ["增加景点", "充实的行程", "高密度"])]
    if relaxed and dense:
        conflict_id = "pace_conflict_1"
        conflicts.append(
            MemoryConflict(
                conflict_id=conflict_id,
                left_memory_id=relaxed[0].memory_id,
                right_memory_id=dense[0].memory_id,
                conflict_type="pace_conflict",
                reason="Relaxed pacing memory conflicts with dense itinerary memory.",
            )
        )
        if any(token in request_text for token in ["轻松", "少走路"]):
            action = "keep_left"
            kept = [relaxed[0].memory_id]
            suppressed = [dense[0].memory_id]
        elif any(token in request_text for token in ["多安排", "尽量多"]):
            action = "keep_right"
            kept = [dense[0].memory_id]
            suppressed = [relaxed[0].memory_id]
        else:
            action = "keep_both_with_note"
            kept = [relaxed[0].memory_id, dense[0].memory_id]
            suppressed = []
        decisions.append(
            MemoryConflictDecision(
                conflict_id=conflict_id,
                action=action,
                kept_memory_ids=kept,
                suppressed_memory_ids=suppressed,
                note="Pace preference should be interpreted in the current request context.",
            )
        )

    return MemoryCuratorLLMOutput(conflicts=conflicts, decisions=decisions, weight_adjustments=adjustments)


def _build_curator_result(
    *,
    request: TripRequest,
    candidates: list[MemoryCandidate],
    llm_output: MemoryCuratorLLMOutput,
    evaluation_mode: Literal["llm", "fallback"],
    error: str | None,
) -> MemoryCuratorResult:
    candidate_by_id = {candidate.memory_id: candidate for candidate in candidates}
    conflicts = [
        conflict
        for conflict in llm_output.conflicts
        if conflict.left_memory_id in candidate_by_id
        and (conflict.right_memory_id is None or conflict.right_memory_id in candidate_by_id)
    ]
    valid_conflict_ids = {conflict.conflict_id for conflict in conflicts}
    decisions = [
        _sanitize_decision(decision, candidate_by_id)
        for decision in llm_output.decisions
        if decision.conflict_id in valid_conflict_ids
    ]
    decisions = [decision for decision in decisions if decision is not None]
    adjustments = [
        MemoryWeightAdjustment(
            memory_id=adjustment.memory_id,
            adjusted_weight=round(min(1.0, max(_min_weight(), adjustment.adjusted_weight)), 3),
            reason=adjustment.reason,
        )
        for adjustment in llm_output.weight_adjustments
        if adjustment.memory_id in candidate_by_id
    ]
    suppressed_ids = {
        memory_id
        for decision in decisions
        for memory_id in decision.suppressed_memory_ids
        if memory_id in candidate_by_id
    }
    adjusted_by_id = {item.memory_id: item.adjusted_weight for item in adjustments}
    selected = []
    suppressed = []
    for candidate in candidates:
        rendered = _render_candidate(candidate, adjusted_by_id.get(candidate.memory_id, candidate.weight))
        if candidate.memory_id in suppressed_ids:
            suppressed.append(rendered)
        else:
            selected.append(rendered)

    selected.sort(key=lambda item: float(item.get("adjusted_weight") or 0), reverse=True)
    hard_constraints, soft_preferences, contextual_experiences = _build_structured_memory_outputs(
        request=request,
        selected_memories=selected,
    )
    prompt_summary = _render_prompt_summary(
        selected,
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences,
        contextual_experiences=contextual_experiences,
    )
    diagnostics = {
        "actor": "Memory Curator",
        "status": "completed" if selected else "skipped",
        "evaluation_mode": evaluation_mode,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "suppressed_count": len(suppressed),
        "conflict_count": len(conflicts),
        "adjustment_count": len(adjustments),
        "hard_constraint_count": len(hard_constraints),
        "soft_preference_count": len(soft_preferences),
        "contextual_experience_count": len(contextual_experiences),
        "reason": _diagnostic_reason(evaluation_mode, conflicts, adjustments, error),
        "current_request": _request_summary(request),
    }
    return MemoryCuratorResult(
        evaluation_mode=evaluation_mode,
        prompt_summary=prompt_summary,
        candidates=candidates,
        conflicts=conflicts,
        decisions=decisions,
        weight_adjustments=adjustments,
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences,
        contextual_experiences=contextual_experiences,
        selected_memories=selected,
        suppressed_memories=suppressed,
        diagnostics=diagnostics,
    )


def _sanitize_decision(
    decision: MemoryConflictDecision,
    candidate_by_id: dict[str, MemoryCandidate],
) -> MemoryConflictDecision | None:
    kept = [item for item in decision.kept_memory_ids if item in candidate_by_id]
    suppressed = [item for item in decision.suppressed_memory_ids if item in candidate_by_id]
    if not kept and not suppressed and decision.action != "suppress_both_for_this_request":
        return None
    return MemoryConflictDecision(
        conflict_id=decision.conflict_id,
        action=decision.action,
        kept_memory_ids=kept,
        suppressed_memory_ids=suppressed,
        note=decision.note,
    )


def _render_candidate(candidate: MemoryCandidate, adjusted_weight: float) -> dict[str, Any]:
    return {
        **candidate.model_dump(mode="json"),
        "adjusted_weight": round(min(1.0, max(_min_weight(), adjusted_weight)), 3),
    }


def _build_structured_memory_outputs(
    *,
    request: TripRequest,
    selected_memories: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Translate selected evidence into planning-ready constraints, preferences, and scoped experience."""
    hard_constraints = _request_hard_constraints(request)
    soft_preferences: list[str] = []
    contextual_experiences: list[dict[str, Any]] = []

    for memory in selected_memories:
        content = str(memory.get("content") or "").strip()
        if not content:
            continue
        if _is_durable_memory_constraint(memory):
            _append_unique(hard_constraints, content)
        else:
            _append_unique(soft_preferences, content)

        scope = memory.get("scope") if isinstance(memory.get("scope"), dict) else {}
        source = str(memory.get("source") or "")
        if scope or source in {"edit", "plan_preview", "feedback"} or memory.get("memory_type") == "route_experience":
            contextual_experiences.append(
                {
                    "memory_id": str(memory.get("memory_id") or ""),
                    "summary": content,
                    "scope": scope,
                    "supporting_episode_ids": list(memory.get("supporting_episode_ids") or []),
                    "adjusted_weight": float(memory.get("adjusted_weight") or 0.0),
                    "priority": "low",
                    "rule": "Current request and real-time tool evidence override this experience.",
                }
            )

    return hard_constraints[:10], soft_preferences[:8], contextual_experiences[:6]


def _request_hard_constraints(request: TripRequest) -> list[str]:
    constraints = [
        f"daily_attractions<={request.max_attractions_per_day}",
        f"daily_time_window={request.daily_start_time}-{request.daily_end_time}",
        f"min_rest_time>={request.min_rest_time}m",
    ]
    if request.max_budget is not None:
        constraints.append(f"total_budget<={request.max_budget} CNY")
    if request.budget_per_day is not None:
        constraints.append(f"daily_budget<={request.budget_per_day} CNY")
    if request.max_walking_time is not None:
        constraints.append(f"single_walking_segment<={request.max_walking_time}m")
    return constraints


def _is_durable_memory_constraint(memory: dict[str, Any]) -> bool:
    if not bool(memory.get("explicit_feedback")):
        return False
    if str(memory.get("memory_type") or "") not in {"constraint", "dislike"}:
        return False
    text = str(memory.get("content") or "").lower()
    durable_tokens = ("不要", "避免", "必须", "严格", "无障碍", "轮椅", "过敏", "avoid", "must", "accessible")
    return any(token in text for token in durable_tokens)


def _append_unique(items: list[str], value: str) -> None:
    normalized = value.strip()
    if normalized and normalized not in items:
        items.append(normalized)


def _render_prompt_summary(
    selected_memories: list[dict[str, Any]],
    *,
    hard_constraints: list[str],
    soft_preferences: list[str],
    contextual_experiences: list[dict[str, Any]],
) -> str:
    if not selected_memories and not hard_constraints:
        return ""
    sections: list[str] = []
    if hard_constraints:
        sections.append("Hard constraints (current request is authoritative):\n" + "\n".join(f"- {item}" for item in hard_constraints))
    if soft_preferences:
        sections.append("Soft preferences:\n" + "\n".join(f"- {item}" for item in soft_preferences))
    if contextual_experiences:
        lines = []
        for item in contextual_experiences:
            scope = item.get("scope") or {}
            scope_text = json.dumps(scope, ensure_ascii=False, sort_keys=True) if scope else "general"
            lines.append(f"- {item.get('summary')} [scope={scope_text}; low-priority experience]")
        sections.append("Contextual experiences (never override current request or real-time tools):\n" + "\n".join(lines))
    return "\n\n".join(sections)

def _request_summary(request: TripRequest) -> dict[str, Any]:
    return {
        "city": request.city,
        "start_date": request.start_date,
        "end_date": request.end_date,
        "travel_days": request.travel_days,
        "party_size": request.party_size,
        "transportation": request.transportation,
        "accommodation": request.accommodation,
        "preferences": list(request.preferences or []),
        "free_text_input": request.free_text_input or "",
        "max_budget": request.max_budget,
        "budget_per_day": request.budget_per_day,
        "daily_start_time": request.daily_start_time,
        "daily_end_time": request.daily_end_time,
        "max_attractions_per_day": request.max_attractions_per_day,
    }


def _request_text(request: TripRequest) -> str:
    payload = _request_summary(request)
    return json.dumps(payload, ensure_ascii=False).lower()


def _diagnostic_reason(
    evaluation_mode: str,
    conflicts: list[MemoryConflict],
    adjustments: list[MemoryWeightAdjustment],
    error: str | None,
) -> str:
    if error:
        return f"LLM curator unavailable, used rule fallback: {error}"
    if conflicts or adjustments:
        return "Curated behavior memories by resolving conflicts and adjusting injection weights."
    if evaluation_mode == "llm":
        return "LLM curator found no semantic conflicts; memories were kept with original weights."
    return "Rule curator found no conflicts; memories were kept with original weights."


def _min_weight() -> float:
    settings = get_settings()
    value = float(getattr(settings, "memory_curator_min_weight", 0.15) or 0.15)
    return min(1.0, max(0.0, value))


def memory_item_to_candidate(memory: Any) -> dict[str, Any]:
    """Convert a MemoryItem-like object into a stable serializable candidate."""

    meta = getattr(memory, "meta", None)
    meta = meta if isinstance(meta, dict) else {}
    created_at = getattr(memory, "created_at", None)
    if isinstance(created_at, datetime):
        created_at_value = created_at.isoformat()
    else:
        created_at_value = str(created_at) if created_at else None
    source_trip_plan_id = getattr(memory, "source_trip_plan_id", None)
    return {
        "memory_id": str(getattr(memory, "id", "") or meta.get("signal") or getattr(memory, "content", "")[:32]),
        "memory_type": str(getattr(memory, "memory_type", "") or ""),
        "content": str(getattr(memory, "content", "") or ""),
        "source": str(meta.get("source") or ""),
        "signal": str(meta.get("signal") or ""),
        "weight": _clamp_weight(getattr(memory, "weight", 1.0) or 1.0),
        "created_at": created_at_value,
        "source_trip_plan_id": str(source_trip_plan_id) if source_trip_plan_id else None,
        "scope": dict(meta.get("scope") or {}) if isinstance(meta.get("scope"), dict) else {},
        "supporting_episode_ids": [
            str(value) for value in (getattr(memory, "supporting_episode_ids", None) or []) if str(value).strip()
        ],
        "explicit_feedback": bool(meta.get("explicit_feedback")),
    }


def _clamp_weight(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = 1.0
    return round(min(1.0, max(0.0, numeric)), 3)
