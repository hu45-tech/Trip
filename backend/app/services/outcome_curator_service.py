"""Deterministic curation of saved itinerary outcomes into learnable behavior evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..models.schemas import TripPlan, TripRequest
from .memory_service import MemoryDraft, extract_memories_from_edit, extract_memories_from_feedback


@dataclass(frozen=True)
class OutcomeSignal:
    signal: str
    attribution: str
    confidence: float
    learnable: bool
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "attribution": self.attribution,
            "confidence": self.confidence,
            "learnable": self.learnable,
            "evidence": self.evidence,
        }


@dataclass
class OutcomeCuratorResult:
    memory_drafts: list[MemoryDraft]
    signals: list[OutcomeSignal]
    projection: dict[str, Any]

    def to_outcome_projection(self) -> dict[str, Any]:
        return self.projection


def curate_edit_outcome(
    *,
    request: TripRequest,
    previous_plan: TripPlan,
    user_edit_intent: TripPlan,
    applied_plan: TripPlan,
    note: str | None,
) -> OutcomeCuratorResult:
    """Extract learnable evidence only from the user's edit, never scheduler-only adjustments."""
    user_edit_summary = _plan_delta(previous_plan, user_edit_intent)
    system_adjustment_summary = _plan_delta(user_edit_intent, applied_plan)
    draft_candidates = extract_memories_from_edit(previous_plan, user_edit_intent, note=None)
    drafts = [_as_outcome_draft(draft, user_edit_summary) for draft in draft_candidates]

    explicit_drafts = extract_memories_from_feedback(note or "")
    for draft in explicit_drafts:
        metadata = dict(draft.metadata or {})
        metadata.update(
            {
                "source": "outcome",
                "attribution": "explicit_feedback",
                "outcome_signal": True,
                "user_edit_summary": user_edit_summary,
            }
        )
        drafts.append(
            MemoryDraft(
                memory_type=draft.memory_type,
                content=draft.content,
                metadata=metadata,
                weight=draft.weight,
            )
        )

    drafts = _deduplicate_drafts(drafts)
    signals = [
        OutcomeSignal(
            signal=str(draft.metadata.get("signal") or draft.memory_type),
            attribution=str(draft.metadata.get("attribution") or "user_edit"),
            confidence=float(draft.weight),
            learnable=True,
            evidence=dict(draft.metadata.get("user_edit_summary") or user_edit_summary),
        )
        for draft in drafts
    ]
    if system_adjustment_summary["changed"]:
        signals.append(
            OutcomeSignal(
                signal="system_adjustment",
                attribution="system_adjustment",
                confidence=0.0,
                learnable=False,
                evidence=system_adjustment_summary,
            )
        )

    projection = {
        "curator": "deterministic_outcome_curator_v1",
        "scope": _request_scope(request),
        "user_edit_intent": user_edit_summary,
        "applied_plan": _plan_snapshot(applied_plan),
        "system_adjustments": system_adjustment_summary,
        "signals": [signal.to_dict() for signal in signals],
        "unparsed_explicit_feedback": bool((note or "").strip()) and not explicit_drafts,
    }
    return OutcomeCuratorResult(memory_drafts=drafts, signals=signals, projection=projection)


def _as_outcome_draft(draft: MemoryDraft, user_edit_summary: dict[str, Any]) -> MemoryDraft:
    metadata = dict(draft.metadata or {})
    metadata.update(
        {
            "source": "outcome",
            "attribution": "user_edit",
            "outcome_signal": True,
            "user_edit_summary": user_edit_summary,
        }
    )
    return MemoryDraft(
        memory_type=draft.memory_type,
        content=draft.content,
        metadata=metadata,
        weight=draft.weight,
    )


def _plan_delta(before: TripPlan, after: TripPlan) -> dict[str, Any]:
    before_snapshot = _plan_snapshot(before)
    after_snapshot = _plan_snapshot(after)
    before_names = before_snapshot["attraction_names"]
    after_names = after_snapshot["attraction_names"]
    added = [name for name in after_names if name not in before_names][:12]
    removed = [name for name in before_names if name not in after_names][:12]
    return {
        "changed": before_snapshot != after_snapshot,
        "attractions": {
            "before": before_snapshot["attraction_count"],
            "after": after_snapshot["attraction_count"],
            "delta": after_snapshot["attraction_count"] - before_snapshot["attraction_count"],
            "added": added,
            "removed": removed,
            "reordered": not added and not removed and before_names != after_names,
        },
        "duration_minutes": {
            "before": before_snapshot["duration_minutes"],
            "after": after_snapshot["duration_minutes"],
            "delta": after_snapshot["duration_minutes"] - before_snapshot["duration_minutes"],
        },
        "accommodation": {
            "before": before_snapshot["accommodation"],
            "after": after_snapshot["accommodation"],
            "changed": before_snapshot["accommodation"] != after_snapshot["accommodation"],
        },
        "timeline_changed": before_snapshot["timeline_signature"] != after_snapshot["timeline_signature"],
    }


def _plan_snapshot(plan: TripPlan) -> dict[str, Any]:
    attraction_names = [
        str(attraction.name).strip()
        for day in plan.days
        for attraction in day.attractions
        if str(attraction.name).strip()
    ]
    duration_minutes = sum(int(day.total_duration or 0) for day in plan.days)
    accommodation = _primary_accommodation(plan)
    timeline_signature = [
        f"{getattr(day, 'day', index)}:{getattr(item, 'start_time', '')}-{getattr(item, 'end_time', '')}:{getattr(item, 'activity_name', '')}"
        for index, day in enumerate(plan.days, start=1)
        for item in (getattr(day, "timeline", None) or [])
    ][:80]
    return {
        "attraction_count": len(attraction_names),
        "attraction_names": attraction_names,
        "duration_minutes": duration_minutes,
        "day_count": len(plan.days),
        "accommodation": accommodation,
        "timeline_signature": timeline_signature,
    }


def _primary_accommodation(plan: TripPlan) -> str | None:
    for day in plan.days:
        hotel = getattr(day, "hotel", None)
        hotel_type = getattr(hotel, "type", None) if hotel else None
        if hotel_type:
            return str(hotel_type)
        accommodation = getattr(day, "accommodation", None)
        if accommodation:
            return str(accommodation)
    return None


def _request_scope(request: TripRequest) -> dict[str, Any]:
    return {
        "city": request.city,
        "party_size": request.party_size,
        "transportation": request.transportation,
        "accommodation": request.accommodation,
        "travel_days": request.travel_days,
        "max_budget": request.max_budget,
        "budget_per_day": request.budget_per_day,
    }


def _deduplicate_drafts(drafts: list[MemoryDraft]) -> list[MemoryDraft]:
    unique: list[MemoryDraft] = []
    seen: set[tuple[str, str]] = set()
    for draft in drafts:
        signal = str(draft.metadata.get("signal") or "").strip()
        key = (draft.memory_type, signal or draft.content.strip())
        if key in seen:
            continue
        seen.add(key)
        unique.append(draft)
    return unique