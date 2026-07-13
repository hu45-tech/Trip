from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.models import MemoryEpisode, MemoryItem
from ..models.schemas import Attraction, PlanDraft, TripPlan, TripRequest
from ..repositories.memory_repository import (
    MEMORY_ACTIVE,
    MEMORY_CANDIDATE,
    MEMORY_EXPIRED,
    MEMORY_SUPPRESSED,
    create_memory_event,
    create_memory_item,
    expire_stale_memory_candidates,
    get_memory_item,
    get_or_create_memory_episode,
    get_latest_route_experience_by_card_id,
    list_memory_items_by_signal,
    list_memory_items_by_trip_plan,
    list_recent_memories,
    mark_memories_used,
    search_memories_by_embedding,
    suppress_memory_item,
    update_memory_episode_outcome,
    update_memory_item,
    upsert_memory_embedding,
)
from .memory_curator_agent import memory_item_to_candidate

MEMORY_RETRIEVAL_TYPES = ["preference", "dislike", "habit", "constraint", "summary"]
PROFILE_MEMORY_TYPE = "profile"
PROFILE_SIGNAL = "global_user_profile_v1"
PROFILE_SCHEMA_VERSION = 1
DEFAULT_EMBEDDING_DIMENSIONS = 1024
CANDIDATE_MEMORY_TTL_DAYS = 90
ROUTE_EXPERIENCE_CANDIDATE_TTL_DAYS = 14

@dataclass
class MemoryDraft:
    memory_type: str
    content: str
    metadata: dict[str, Any]
    weight: float = 1.0


def build_memory_episode_scenario(request: TripRequest) -> dict[str, Any]:
    """Store only the planning context needed to interpret a future behavior signal."""
    return {
        "city": request.city,
        "travel_days": request.travel_days,
        "party_size": request.party_size,
        "transportation": request.transportation,
        "accommodation": request.accommodation,
        "preferences": list(request.preferences),
        "max_budget": request.max_budget,
        "budget_per_day": request.budget_per_day,
        "max_attractions_per_day": request.max_attractions_per_day,
        "daily_start_time": request.daily_start_time,
        "daily_end_time": request.daily_end_time,
    }


def record_generation_memory_events(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    request: TripRequest,
    plan_version: int = 1,
) -> MemoryEpisode:
    """Create the traceable episode and first-party events for a saved plan."""
    episode = get_or_create_memory_episode(
        db,
        trip_plan_id=trip_plan_id,
        scenario=build_memory_episode_scenario(request),
    )
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="request_submitted",
        source="request",
        payload={"request": request.model_dump()},
        dedupe_key=f"{trip_plan_id}:request_submitted",
    )
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="plan_saved",
        source="generated",
        payload={"plan_version": plan_version},
        dedupe_key=f"{trip_plan_id}:plan_saved:{plan_version}",
    )
    for index, feedback in enumerate(_request_feedback_items(request)):
        record_feedback_memory_event(
            db,
            trip_plan_id=trip_plan_id,
            feedback=feedback,
            source="plan_preview",
            dedupe_suffix=f"generation:{index}",
        )
    return episode


def record_edit_memory_events(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    request: TripRequest,
    plan_version: int,
    note: str | None,
) -> MemoryEpisode:
    """Record a user edit and the resulting saved plan version in the same episode."""
    episode = get_or_create_memory_episode(
        db,
        trip_plan_id=trip_plan_id,
        scenario=build_memory_episode_scenario(request),
    )
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="plan_edited",
        source="edit",
        payload={"note": note or "", "plan_version": plan_version},
    )
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="plan_saved",
        source="user_edit",
        payload={"plan_version": plan_version},
        dedupe_key=f"{trip_plan_id}:plan_saved:{plan_version}",
    )
    return episode


def record_episode_edit_outcome(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    previous_plan: TripPlan,
    updated_plan: TripPlan,
    plan_version: int,
    note: str | None,
    outcome_projection: dict[str, Any] | None = None,
) -> MemoryEpisode:
    """Write the latest editable plan result and its curated interpretation to one episode."""
    episode = get_or_create_memory_episode(db, trip_plan_id=trip_plan_id)
    outcome = _build_episode_edit_outcome(
        previous_plan=previous_plan,
        updated_plan=updated_plan,
        plan_version=plan_version,
        note=note,
    )
    if outcome_projection:
        outcome["curation"] = outcome_projection
    update_memory_episode_outcome(db, episode=episode, outcome=outcome)
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="episode_outcome_recorded",
        source="edit_outcome",
        payload={
            "plan_version": plan_version,
            "change_kind": outcome["change_kind"],
            "attraction_delta": outcome["attractions"]["delta"],
            "duration_delta_minutes": outcome["duration_minutes"]["delta"],
            "signal_count": len((outcome_projection or {}).get("signals") or []),
        },
        dedupe_key=f"{trip_plan_id}:episode_outcome:{plan_version}",
    )
    return episode

def _build_episode_edit_outcome(
    *,
    previous_plan: TripPlan,
    updated_plan: TripPlan,
    plan_version: int,
    note: str | None,
) -> dict[str, Any]:
    previous_attractions = _plan_attraction_names(previous_plan)
    updated_attractions = _plan_attraction_names(updated_plan)
    previous_duration = _plan_duration_minutes(previous_plan)
    updated_duration = _plan_duration_minutes(updated_plan)
    added = [name for name in updated_attractions if name not in previous_attractions][:12]
    removed = [name for name in previous_attractions if name not in updated_attractions][:12]
    sequence_changed = previous_attractions != updated_attractions and not added and not removed
    if added or removed:
        change_kind = "structural_edit"
    elif sequence_changed:
        change_kind = "reordered"
    elif previous_duration != updated_duration:
        change_kind = "timing_adjusted"
    else:
        change_kind = "note_or_metadata_edit"

    return {
        "status": "latest_edit",
        "plan_version": plan_version,
        "change_kind": change_kind,
        "attractions": {
            "before": len(previous_attractions),
            "after": len(updated_attractions),
            "delta": len(updated_attractions) - len(previous_attractions),
            "added": added,
            "removed": removed,
            "sequence_changed": sequence_changed,
        },
        "duration_minutes": {
            "before": previous_duration,
            "after": updated_duration,
            "delta": updated_duration - previous_duration,
        },
        "day_count": {
            "before": len(previous_plan.days),
            "after": len(updated_plan.days),
        },
        "note": (note or "").strip()[:500],
        "recorded_at": datetime.now(UTC).isoformat(),
    }


def _plan_attraction_names(plan: TripPlan) -> list[str]:
    return [
        str(attraction.name).strip()
        for day in plan.days
        for attraction in day.attractions
        if str(attraction.name).strip()
    ]


def _plan_duration_minutes(plan: TripPlan) -> int:
    return sum(int(day.total_duration or 0) for day in plan.days)


def record_feedback_memory_event(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    feedback: str,
    rating: int | None = None,
    source: str = "feedback",
    dedupe_suffix: str | None = None,
) -> MemoryEpisode:
    """Persist an explicit feedback event without treating it as a stable preference yet."""
    normalized = feedback.strip()
    if not normalized:
        raise ValueError("反馈内容不能为空")
    episode = get_or_create_memory_episode(db, trip_plan_id=trip_plan_id)
    digest = hashlib.sha256(f"{normalized}|{rating or ''}".encode("utf-8")).hexdigest()[:16]
    suffix = dedupe_suffix or digest
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="feedback_submitted",
        source=source,
        polarity="positive" if rating and rating >= 4 else "negative" if rating and rating <= 2 else "neutral",
        payload={"feedback": normalized, "rating": rating},
        dedupe_key=f"{trip_plan_id}:feedback:{suffix}",
    )
    return episode


def record_trip_completion_outcome(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    completed: bool,
    rating: int | None,
    feedback: str | None,
    route_memories: list[MemoryDraft] | None = None,
) -> tuple[MemoryEpisode, list[MemoryItem]]:
    """Record a real trip outcome and gate route-experience activation on it."""
    episode = get_or_create_memory_episode(db, trip_plan_id=trip_plan_id)
    normalized_feedback = str(feedback or "").strip()
    positive_completion = completed and rating is not None and rating >= 4
    negative_completion = not completed or (rating is not None and rating <= 2)

    existing_route_memories = list_memory_items_by_trip_plan(
        db,
        trip_plan_id=trip_plan_id,
        memory_types=["route_experience"],
        lifecycle_statuses=[MEMORY_CANDIDATE, MEMORY_ACTIVE],
    )
    if negative_completion:
        for memory_item in existing_route_memories:
            suppress_memory_item(db, memory_item=memory_item)

    stored_route_memories: list[MemoryItem] = []
    if completed and not negative_completion and route_memories:
        stored_route_memories = persist_memories(
            db,
            memories=route_memories,
            source_trip_plan_id=trip_plan_id,
            episode_id=episode.id,
        )

    completion_outcome = {
        "status": "completed" if completed else "not_completed",
        "rating": rating,
        "feedback": normalized_feedback[:1000],
        "route_experience_status": (
            "validated" if positive_completion else "suppressed" if negative_completion else "candidate"
        ),
        "route_memory_ids": [str(item.id) for item in stored_route_memories],
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    merged_outcome = dict(episode.outcome or {})
    merged_outcome["trip_completion"] = completion_outcome
    update_memory_episode_outcome(db, episode=episode, outcome=merged_outcome)
    episode.status = "completed" if completed else "not_completed"
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        event_type="trip_completion_recorded",
        source="post_trip",
        polarity="positive" if positive_completion else "negative" if negative_completion else "neutral",
        payload=completion_outcome,
        dedupe_key=f"{trip_plan_id}:trip_completion:{completed}:{rating or ''}",
    )
    return episode, stored_route_memories


def extract_memories_from_feedback(feedback: str, *, rating: int | None = None) -> list[MemoryDraft]:
    """Turn explicit feedback into promotable preference evidence when a known signal exists."""
    text = feedback.strip()
    if not text:
        return []

    memories: list[MemoryDraft] = []
    for signal, content, memory_type in _extract_plan_feedback_signals(text):
        memories.append(
            MemoryDraft(
                memory_type=memory_type,
                content=content,
                metadata={
                    "source": "feedback",
                    "field": "feedback",
                    "signal": signal,
                    "explicit_feedback": True,
                    "rating": rating,
                },
                weight=1.0,
            )
        )
    return _select_strong_memories(memories, limit=3)


def suppress_memory_and_rebuild_profile(
    db: Session,
    *,
    memory_item_id: uuid.UUID,
) -> MemoryItem | None:
    """Soft-delete a user memory and rebuild the derived profile from surviving active evidence."""
    memory_item = get_memory_item(db, memory_item_id)
    if memory_item is None:
        return None
    if memory_item.memory_type == PROFILE_MEMORY_TYPE:
        raise ValueError("用户画像是派生数据，请删除其支持证据而不是直接删除画像")

    metadata = dict(memory_item.meta or {})
    metadata["previous_lifecycle_status"] = memory_item.lifecycle_status
    metadata["suppression_reason"] = "user_deleted"
    metadata["suppressed_from"] = "memory_center"
    memory_item.meta = metadata
    suppress_memory_item(db, memory_item=memory_item)
    if memory_item.source_trip_plan_id is not None:
        episode = get_or_create_memory_episode(db, trip_plan_id=memory_item.source_trip_plan_id)
        create_memory_event(
            db,
            episode_id=episode.id,
            trip_plan_id=memory_item.source_trip_plan_id,
            memory_item_id=memory_item.id,
            event_type="memory_deleted",
            source="memory_management",
            payload={
                "memory_type": memory_item.memory_type,
                "previous_lifecycle_status": metadata["previous_lifecycle_status"],
            },
            polarity="negative",
            dedupe_key=f"memory:{memory_item.id}:deleted",
        )
    rebuild_user_profile_from_active_memories(db)
    return memory_item


def _request_feedback_items(request: TripRequest) -> list[str]:
    items = [request.user_plan_feedback or "", *(request.accepted_plan_feedbacks or [])]
    return _unique_texts(items)


def build_inferred_preferences(db: Session, *, request: TripRequest, limit: int = 5) -> tuple[str, list[MemoryItem]]:
    """Build prompt-ready memory context from the dynamic profile plus relevant evidence."""

    profile_memory = get_user_profile_memory(db)
    retrieved_memories = retrieve_relevant_memories(db, request=request, limit=limit)
    return summarize_memory_context(profile_memory, retrieved_memories), retrieved_memories


def collect_memory_candidates(db: Session, *, request: TripRequest, limit: int = 5) -> tuple[list[dict[str, Any]], list[MemoryItem]]:
    """Return raw behavior memory candidates for the graph-level Memory Curator Agent."""

    profile_memory = get_user_profile_memory(db)
    retrieved_memories = retrieve_relevant_memories(db, request=request, limit=limit)
    candidates = []
    if profile_memory is not None:
        candidates.append(memory_item_to_candidate(profile_memory))
    candidates.extend(memory_item_to_candidate(memory) for memory in retrieved_memories)
    return candidates, retrieved_memories


def get_user_profile_memory(db: Session) -> MemoryItem | None:
    """Return the current dynamic user profile stored in memory_items."""

    profiles = list_recent_memories(db, limit=1, memory_types=[PROFILE_MEMORY_TYPE])
    profile = profiles[0] if profiles else None
    if profile is not None:
        mark_memories_used(db, [profile])
    return profile

def build_request_query_text(request: TripRequest) -> str:
    return "\n".join(
        [
            f"城市: {request.city}",
            f"日期: {request.start_date} - {request.end_date}",
            f"出行天数: {request.travel_days}",
            f"出行人数: {request.party_size}",
            f"交通方式: {request.transportation}",
            f"住宿偏好: {request.accommodation}",
            f"偏好标签: {', '.join(request.preferences) if request.preferences else '未填写'}",
            f"额外要求: {request.free_text_input or '无'}",
            f"总预算: {request.max_budget or '未填写'}",
            f"每日预算: {request.budget_per_day or '未填写'}",
            f"每日开始时间: {request.daily_start_time or '未填写'}",
            f"每日结束时间: {request.daily_end_time or '未填写'}",
            f"每日最多景点数: {request.max_attractions_per_day or '未填写'}",
        ]
    )


def extract_memories_from_request(request: TripRequest) -> list[MemoryDraft]:
    memories: list[MemoryDraft] = []

    if request.preferences:
        preferences_text = "、".join(request.preferences)
        memories.append(
            MemoryDraft(
                memory_type="preference",
                content=f"用户偏好 {preferences_text} 类型的旅行体验。",
                metadata={"source": "request", "preferences": request.preferences},
                weight=0.9,
            )
        )

    if request.free_text_input:
        cleaned_text = request.free_text_input.strip()
        memories.append(
            MemoryDraft(
                memory_type="constraint",
                content=f"用户额外要求：{cleaned_text}",
                metadata={"source": "request", "field": "free_text_input"},
                weight=1.0,
            )
        )

    if request.max_attractions_per_day:
        memories.append(
            MemoryDraft(
                memory_type="habit",
                content=f"用户通常希望每天最多安排 {request.max_attractions_per_day} 个景点。",
                metadata={"source": "request", "field": "max_attractions_per_day"},
                weight=0.85,
            )
        )

    if request.max_budget or request.budget_per_day:
        budget_desc = []
        if request.max_budget:
            budget_desc.append(f"总预算约 {request.max_budget} 元")
        if request.budget_per_day:
            budget_desc.append(f"每日预算约 {request.budget_per_day} 元")
        memories.append(
            MemoryDraft(
                memory_type="constraint",
                content=f"用户预算偏好：{'，'.join(budget_desc)}。",
                metadata={"source": "request", "field": "budget"},
                weight=0.95,
            )
        )

    if request.transportation:
        memories.append(
            MemoryDraft(
                memory_type="habit",
                content=f"用户通常倾向使用 {request.transportation} 作为主要交通方式。",
                metadata={"source": "request", "field": "transportation"},
                weight=0.75,
            )
        )

    if request.accommodation:
        memories.append(
            MemoryDraft(
                memory_type="habit",
                content=f"用户住宿偏好接近 {request.accommodation}。",
                metadata={"source": "request", "field": "accommodation"},
                weight=0.75,
            )
        )

    return _deduplicate_memories(memories)


def extract_memories_from_plan_preview(
    request: TripRequest,
    *,
    approved_plan_draft: PlanDraft | None,
    accepted_plan_feedbacks: list[str] | None,
) -> list[MemoryDraft]:
    """Extract preference candidates only after the user accepts a Plan Preview draft."""

    feedbacks = _unique_texts([
        *_request_feedback_items(request),
        *(accepted_plan_feedbacks or []),
    ])
    if not feedbacks and not approved_plan_draft:
        return []

    joined_feedback = "；".join(feedbacks)
    memories: list[MemoryDraft] = []
    stable_signals = _extract_plan_feedback_signals(joined_feedback)

    for signal, content, memory_type in stable_signals:
        memories.append(
            MemoryDraft(
                memory_type=memory_type,
                content=content,
                metadata={
                    "source": "plan_preview",
                    "signal": signal,
                    "feedbacks": feedbacks,
                    "city": request.city,
                    "explicit_feedback": True,
                },
                weight=0.88,
            )
        )

    if approved_plan_draft and feedbacks and not memories:
        memories.append(
            MemoryDraft(
                memory_type="summary",
                content=f"用户确认规划草案前提出的修改意见：{joined_feedback}",
                metadata={
                    "source": "plan_preview",
                    "field": "accepted_plan_feedbacks",
                    "city": request.city,
                    "explicit_feedback": True,
                },
                weight=0.65,
            )
        )

    return _select_strong_memories(memories, limit=3)


def extract_memories_from_edit(
    previous_plan: TripPlan,
    updated_plan: TripPlan,
    *,
    note: str | None = None,
) -> list[MemoryDraft]:
    memories: list[MemoryDraft] = []

    previous_count = sum(len(day.attractions) for day in previous_plan.days)
    updated_count = sum(len(day.attractions) for day in updated_plan.days)
    previous_duration = sum(day.total_duration or 0 for day in previous_plan.days)
    updated_duration = sum(day.total_duration or 0 for day in updated_plan.days)

    if updated_count < previous_count or (previous_duration and updated_duration and updated_duration < previous_duration * 0.85):
        memories.append(
            MemoryDraft(
                memory_type="habit",
                content="用户会主动减少景点或压缩时长，偏好更轻松、不过度赶路的节奏。",
                metadata={
                    "source": "edit",
                    "signal": "pace_relaxed",
                    "previous_attractions": previous_count,
                    "updated_attractions": updated_count,
                    "previous_duration": previous_duration,
                    "updated_duration": updated_duration,
                },
                weight=0.95,
            )
        )
    elif updated_count > previous_count:
        memories.append(
            MemoryDraft(
                memory_type="preference",
                content="用户愿意增加景点数量，能够接受更充实的行程安排。",
                metadata={"source": "edit", "signal": "pace_dense", "previous_attractions": previous_count, "updated_attractions": updated_count},
                weight=0.75,
            )
        )

    attraction_preference_memory = _build_attraction_preference_memory(previous_plan, updated_plan)
    if attraction_preference_memory:
        memories.append(attraction_preference_memory)

    accommodation_memory = _build_accommodation_preference_memory(previous_plan, updated_plan)
    if accommodation_memory:
        memories.append(accommodation_memory)

    if previous_plan.overall_suggestions != updated_plan.overall_suggestions and not memories:
        memories.append(
            MemoryDraft(
                memory_type="summary",
                content=f"用户编辑后的整体行程倾向：{updated_plan.overall_suggestions}",
                metadata={"source": "edit", "field": "overall_suggestions"},
                weight=0.7,
            )
        )

    if note and not memories:
        memories.append(
            MemoryDraft(
                memory_type="summary",
                content=f"用户编辑备注：{note}",
                metadata={"source": "edit", "field": "note"},
                weight=0.6,
            )
        )

    return _select_strong_memories(memories, limit=3)


def persist_memories(
    db: Session,
    *,
    memories: list[MemoryDraft],
    source_trip_plan_id: uuid.UUID | None = None,
    episode_id: uuid.UUID | None = None,
) -> list[MemoryItem]:
    """Store immutable evidence memories; promotion is deliberately handled separately."""
    stored_memories: list[MemoryItem] = []
    episode_scope = _load_episode_scope(db, episode_id=episode_id)
    for memory in memories:
        prepared = _prepare_memory_draft_for_persistence(
            memory,
            episode_id=episode_id,
            episode_scope=episode_scope,
        )
        route_outcome_status = str(prepared.metadata.get("outcome_status") or "")
        route_validated = prepared.memory_type == "route_experience" and route_outcome_status == "completed_positive"
        lifecycle_status = MEMORY_ACTIVE if route_validated else MEMORY_CANDIDATE
        ttl_days = (
            ROUTE_EXPERIENCE_CANDIDATE_TTL_DAYS
            if prepared.memory_type == "route_experience"
            else CANDIDATE_MEMORY_TTL_DAYS
        )
        expires_at = None if lifecycle_status == MEMORY_ACTIVE else datetime.now(UTC) + timedelta(days=ttl_days)
        supporting_episode_ids = _episode_ids_from_metadata(prepared.metadata)
        item = _store_memory(
            db,
            memory=prepared,
            source_trip_plan_id=source_trip_plan_id,
            lifecycle_status=lifecycle_status,
            supporting_episode_ids=supporting_episode_ids,
            expires_at=expires_at,
        )
        embedding = embed_text(prepared.content)
        upsert_memory_embedding(db, memory_item_id=item.id, embedding=embedding)
        if episode_id is not None and source_trip_plan_id is not None:
            create_memory_event(
                db,
                episode_id=episode_id,
                trip_plan_id=source_trip_plan_id,
                memory_item_id=item.id,
                event_type="memory_evidence_recorded",
                source=str(prepared.metadata.get("source") or "memory"),
                payload={
                    "memory_type": prepared.memory_type,
                    "signal": str(prepared.metadata.get("signal") or ""),
                    "lifecycle_status": lifecycle_status,
                },
                dedupe_key=f"memory:{item.id}:evidence",
            )
        stored_memories.append(item)
    return stored_memories


def _prepare_memory_draft_for_persistence(
    memory: MemoryDraft,
    *,
    episode_id: uuid.UUID | None,
    episode_scope: dict[str, Any],
) -> MemoryDraft:
    metadata = dict(memory.metadata or {})
    metadata["signal"] = _memory_signal(memory.memory_type, memory.content, metadata)
    if episode_id is not None:
        metadata["episode_id"] = str(episode_id)
    existing_scope = metadata.get("scope") if isinstance(metadata.get("scope"), dict) else {}
    if episode_scope or existing_scope:
        metadata["scope"] = {**episode_scope, **existing_scope}
    return MemoryDraft(
        memory_type=memory.memory_type,
        content=memory.content,
        metadata=metadata,
        weight=memory.weight,
    )


def _load_episode_scope(db: Session, *, episode_id: uuid.UUID | None) -> dict[str, Any]:
    if episode_id is None:
        return {}
    getter = getattr(db, "get", None)
    if not callable(getter):
        return {}
    episode = getter(MemoryEpisode, episode_id)
    scenario = getattr(episode, "scenario", None)
    if not isinstance(scenario, dict):
        return {}
    keys = (
        "city",
        "travel_days",
        "party_size",
        "transportation",
        "accommodation",
        "max_budget",
        "budget_per_day",
        "max_attractions_per_day",
    )
    return {key: scenario[key] for key in keys if scenario.get(key) is not None}


def _memory_signal(memory_type: str, content: str, metadata: dict[str, Any]) -> str:
    explicit_signal = str(metadata.get("signal") or "").strip()
    if explicit_signal:
        return explicit_signal
    field = str(metadata.get("field") or "content").strip().lower()
    normalized = re.sub(r"\s+", " ", content).strip().lower()
    digest = hashlib.sha256(f"{memory_type}|{field}|{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"{memory_type}:{field}:{digest}"


def _episode_ids_from_metadata(metadata: dict[str, Any]) -> list[str]:
    episode_id = str(metadata.get("episode_id") or "").strip()
    return [episode_id] if episode_id else []


def _unique_episode_ids(items: list[MemoryItem]) -> list[str]:
    episode_ids: list[str] = []
    for item in items:
        raw_ids = getattr(item, "supporting_episode_ids", None)
        if isinstance(raw_ids, list):
            episode_ids.extend(str(value) for value in raw_ids if str(value).strip())
        metadata = item.meta if isinstance(item.meta, dict) else {}
        episode_ids.extend(_episode_ids_from_metadata(metadata))
    return _unique_texts(episode_ids)


def _promote_memory_items(db: Session, stored_memories: list[MemoryItem]) -> list[MemoryItem]:
    """Promote only explicit feedback or evidence observed across independent episodes."""
    expire_stale_memory_candidates(db)
    promoted_ids: set[uuid.UUID] = set()
    now = datetime.now(UTC)

    for memory_item in stored_memories:
        if memory_item.memory_type in {PROFILE_MEMORY_TYPE, "route_experience"}:
            continue
        if memory_item.lifecycle_status != MEMORY_CANDIDATE:
            continue
        metadata = memory_item.meta if isinstance(memory_item.meta, dict) else {}
        signal = str(metadata.get("signal") or "").strip()
        if not signal:
            continue
        peers = list_memory_items_by_signal(
            db,
            signal=signal,
            memory_type=memory_item.memory_type,
            lifecycle_statuses=[MEMORY_CANDIDATE, MEMORY_ACTIVE],
        )
        supporting_episode_ids = _unique_episode_ids(peers)
        explicit_feedback = bool(metadata.get("explicit_feedback"))
        if not explicit_feedback and len(supporting_episode_ids) < 2:
            continue

        for peer in peers:
            if peer.lifecycle_status in {MEMORY_SUPPRESSED, MEMORY_EXPIRED}:
                continue
            peer.lifecycle_status = MEMORY_ACTIVE
            peer.promoted_at = peer.promoted_at or now
            peer.expires_at = None
            peer.evidence_count = max(1, len(supporting_episode_ids))
            peer.supporting_episode_ids = supporting_episode_ids
            if explicit_feedback:
                peer.last_confirmed_at = now
            peer_meta = dict(peer.meta or {})
            peer_meta["lifecycle_reason"] = "explicit_feedback" if explicit_feedback else "repeated_episode"
            peer.meta = peer_meta
            promoted_ids.add(peer.id)
        db.flush()

    return [memory_item for memory_item in stored_memories if memory_item.id in promoted_ids]


def update_user_profile_from_memories(
    db: Session,
    *,
    memories: list[MemoryDraft],
    source_trip_plan_id: uuid.UUID | None = None,
    stored_memories: list[MemoryItem] | None = None,
) -> MemoryItem | None:
    """Update the profile only from promoted evidence, unless called in legacy compatibility mode."""
    candidate_memories = [memory for memory in memories if memory.memory_type != PROFILE_MEMORY_TYPE]
    if stored_memories is not None:
        promoted_memories = _promote_memory_items(db, stored_memories)
        promoted_ids = {memory_item.id for memory_item in promoted_memories}
        candidate_memories = [
            memory
            for memory, stored_memory in zip(memories, stored_memories)
            if stored_memory.id in promoted_ids and memory.memory_type != PROFILE_MEMORY_TYPE
        ]
    if not candidate_memories:
        return None

    existing_profile = get_user_profile_memory(db)
    profile = _load_profile_payload(existing_profile)
    profile = _merge_profile_with_memory_drafts(profile, candidate_memories)
    supporting_episode_ids = _unique_texts(
        [
            *[str(value) for value in (getattr(existing_profile, "supporting_episode_ids", []) or [])],
            *[episode_id for memory in candidate_memories for episode_id in _episode_ids_from_metadata(memory.metadata)],
        ]
    )
    profile["supporting_episode_ids"] = supporting_episode_ids
    return _write_user_profile_memory(
        db,
        profile=profile,
        source_trip_plan_id=source_trip_plan_id,
        existing_profile=existing_profile,
        supporting_episode_ids=supporting_episode_ids,
    )


def rebuild_user_profile_from_active_memories(db: Session) -> MemoryItem | None:
    """Recompute the derived profile after a memory is suppressed or deleted."""
    active_memories = list_recent_memories(
        db,
        limit=200,
        memory_types=MEMORY_RETRIEVAL_TYPES,
        lifecycle_statuses=[MEMORY_ACTIVE],
    )
    existing_profile = get_user_profile_memory(db)
    if not active_memories and existing_profile is None:
        return None

    profile = _default_profile_payload()
    drafts = [
        MemoryDraft(
            memory_type=memory_item.memory_type,
            content=memory_item.content,
            metadata=dict(memory_item.meta or {}),
            weight=float(memory_item.weight or 1.0),
        )
        for memory_item in reversed(active_memories)
    ]
    profile = _merge_profile_with_memory_drafts(profile, drafts)
    supporting_episode_ids = _unique_episode_ids(active_memories)
    profile["supporting_episode_ids"] = supporting_episode_ids
    source_trip_plan_id = active_memories[0].source_trip_plan_id if active_memories else None
    return _write_user_profile_memory(
        db,
        profile=profile,
        source_trip_plan_id=source_trip_plan_id,
        existing_profile=existing_profile,
        supporting_episode_ids=supporting_episode_ids,
    )


def _write_user_profile_memory(
    db: Session,
    *,
    profile: dict[str, Any],
    source_trip_plan_id: uuid.UUID | None,
    existing_profile: MemoryItem | None,
    supporting_episode_ids: list[str],
) -> MemoryItem:
    content = _render_profile_summary(profile)
    metadata = {
        "source": "profile",
        "signal": PROFILE_SIGNAL,
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile": profile,
        "supporting_episode_ids": supporting_episode_ids,
    }
    if existing_profile is None:
        profile_item = create_memory_item(
            db,
            memory_type=PROFILE_MEMORY_TYPE,
            content=content,
            source_trip_plan_id=source_trip_plan_id,
            metadata=metadata,
            weight=1.0,
            lifecycle_status=MEMORY_ACTIVE,
            supporting_episode_ids=supporting_episode_ids,
            evidence_count=max(1, len(supporting_episode_ids)),
            last_confirmed_at=datetime.now(UTC) if supporting_episode_ids else None,
        )
    else:
        profile_item = update_memory_item(
            db,
            memory_item=existing_profile,
            content=content,
            metadata=metadata,
            source_trip_plan_id=source_trip_plan_id,
            weight=1.0,
            lifecycle_status=MEMORY_ACTIVE,
            supporting_episode_ids=supporting_episode_ids,
            evidence_count=max(1, len(supporting_episode_ids)),
            last_confirmed_at=datetime.now(UTC) if supporting_episode_ids else None,
        )
    upsert_memory_embedding(db, memory_item_id=profile_item.id, embedding=embed_text(content))
    return profile_item

def retrieve_relevant_memories(db: Session, *, request: TripRequest, limit: int = 5) -> list[MemoryItem]:
    """Retrieve only active, non-expired behavioral evidence for the Memory Curator."""
    expire_stale_memory_candidates(db)
    recent_candidates = list_recent_memories(
        db,
        limit=limit + 1,
        memory_types=MEMORY_RETRIEVAL_TYPES,
        lifecycle_statuses=[MEMORY_ACTIVE],
    )
    if len(recent_candidates) <= limit:
        mark_memories_used(db, recent_candidates)
        return recent_candidates

    query_embedding = embed_text(build_request_query_text(request))
    memories = search_memories_by_embedding(
        db,
        query_embedding=query_embedding,
        limit=limit,
        memory_types=MEMORY_RETRIEVAL_TYPES,
        lifecycle_statuses=[MEMORY_ACTIVE],
    )
    if not memories:
        memories = list_recent_memories(
            db,
            limit=limit,
            memory_types=MEMORY_RETRIEVAL_TYPES,
            lifecycle_statuses=[MEMORY_ACTIVE],
        )
    mark_memories_used(db, memories)
    return memories

def summarize_memory_context(profile_memory: MemoryItem | None, memories: list[MemoryItem]) -> str:
    sections: list[str] = []
    if profile_memory is not None and profile_memory.content.strip():
        sections.append(f"用户画像：\n{profile_memory.content.strip()}")

    evidence_summary = summarize_preferences(memories)
    if evidence_summary:
        sections.append(f"近期相关证据：\n{evidence_summary}")

    return "\n\n".join(sections)


def summarize_preferences(memories: list[MemoryItem]) -> str:
    if not memories:
        return ""

    lines: list[str] = []
    seen: set[str] = set()
    for memory in memories:
        normalized = memory.content.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        lines.append(f"- {normalized}")
        if len(lines) >= 4:
            break
    return "\n".join(lines)


def embed_text(text: str) -> list[float]:
    settings = get_settings()
    provider = str(getattr(settings, "embedding_provider", "ollama") or "ollama").strip().lower()
    dimensions = _embedding_dimensions(settings)

    try:
        if provider == "ollama":
            vector = _embed_text_with_ollama(text, settings)
            return _coerce_embedding_vector(vector, dimensions)

        if provider in {"openai", "llm"} and settings.llm_api_key:
            from langchain_openai import OpenAIEmbeddings

            embeddings = OpenAIEmbeddings(
                model=settings.llm_embedding_model,
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
            )
            return _coerce_embedding_vector(embeddings.embed_query(text), dimensions)

        if provider not in {"hash", "fallback"}:
            print(f"[MEMORY] Unsupported embedding provider '{provider}', using hash fallback.")
    except Exception as exc:
        print(f"[MEMORY] Embedding provider '{provider}' failed, using hash fallback: {exc}")

    return _hash_embedding(text, dimensions)


def _embed_text_with_ollama(text: str, settings: Any) -> list[float]:
    base_url = str(getattr(settings, "embedding_base_url", "") or "http://localhost:11434").rstrip("/")
    model = str(getattr(settings, "llm_embedding_model", "") or "bge-m3")
    timeout = float(getattr(settings, "embedding_timeout", 30.0) or 30.0)

    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            f"{base_url}/api/embeddings",
            json={"model": model, "prompt": text},
        )
        if response.status_code == 404:
            response = client.post(
                f"{base_url}/api/embed",
                json={"model": model, "input": text},
            )
        response.raise_for_status()
        payload = response.json()

    vector = payload.get("embedding")
    if vector is None:
        embeddings = payload.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            vector = embeddings[0]
    return vector


def _coerce_embedding_vector(vector: Any, dimensions: int) -> list[float]:
    if not isinstance(vector, list):
        raise ValueError("Embedding response did not contain a vector list")

    coerced = [float(value) for value in vector]
    if len(coerced) != dimensions:
        raise ValueError(f"Embedding vector dimension {len(coerced)} does not match expected {dimensions}")
    return coerced


def _embedding_dimensions(settings: Any) -> int:
    dimensions = int(getattr(settings, "embedding_dimensions", DEFAULT_EMBEDDING_DIMENSIONS) or DEFAULT_EMBEDDING_DIMENSIONS)
    return dimensions if dimensions > 0 else DEFAULT_EMBEDDING_DIMENSIONS


def _unique_texts(items: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for item in items:
        normalized = str(item).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(normalized)
    return unique


def _deduplicate_memories(memories: list[MemoryDraft]) -> list[MemoryDraft]:
    unique: list[MemoryDraft] = []
    seen: set[tuple[str, str]] = set()
    for memory in memories:
        key = (memory.memory_type, memory.content.strip())
        if key in seen or not memory.content.strip():
            continue
        seen.add(key)
        unique.append(memory)
    return unique


def _select_strong_memories(memories: list[MemoryDraft], *, limit: int) -> list[MemoryDraft]:
    deduplicated = _deduplicate_memories(memories)
    deduplicated.sort(key=lambda item: item.weight, reverse=True)
    return deduplicated[:limit]


def _default_profile_payload() -> dict[str, Any]:
    return {
        "pace": {"value": None, "confidence": 0.0, "evidence": []},
        "transportation": {"value": None, "confidence": 0.0, "evidence": []},
        "accommodation": {"value": None, "confidence": 0.0, "evidence": []},
        "interests": [],
        "dislikes": [],
        "constraints": [],
        "supporting_episode_ids": [],
        "updated_at": None,
    }

def _load_profile_payload(profile_memory: MemoryItem | None) -> dict[str, Any]:
    if profile_memory is None or not isinstance(profile_memory.meta, dict):
        return _default_profile_payload()

    payload = profile_memory.meta.get("profile")
    if not isinstance(payload, dict):
        return _default_profile_payload()

    profile = _default_profile_payload()
    for key, value in payload.items():
        if key in profile:
            profile[key] = value
    return profile


def _merge_profile_with_memory_drafts(profile: dict[str, Any], memories: list[MemoryDraft]) -> dict[str, Any]:
    next_profile = _load_profile_payload_like(profile)
    for memory in memories:
        content = memory.content
        metadata = memory.metadata or {}
        signal = str(metadata.get("signal") or "")
        _extend_unique(next_profile["supporting_episode_ids"], _episode_ids_from_metadata(metadata))

        if memory.memory_type == "preference":
            _extend_unique(next_profile["interests"], _extract_interest_terms(memory))
        if memory.memory_type == "dislike":
            _extend_unique(next_profile["dislikes"], _extract_dislike_terms(content))
        if memory.memory_type == "constraint":
            _extend_unique(next_profile["constraints"], _extract_constraint_terms(content))

        if signal in {"pace_relaxed", "prefer_relaxed_pace", "prefer_less_walking"}:
            _set_profile_axis(next_profile, "pace", "relaxed", 0.12, content)
            if signal == "prefer_less_walking":
                _extend_unique(next_profile["dislikes"], ["长时间步行", "频繁转场"])
        elif signal == "pace_dense":
            _set_profile_axis(next_profile, "pace", "dense", 0.08, content)
        elif signal == "prefer_transit_accessible_hotel":
            _set_profile_axis(next_profile, "accommodation", "near_subway_or_transit_accessible", 0.12, content)
            _extend_unique(next_profile["constraints"], ["住宿或活动区域交通方便"])
        elif signal == "prefer_family_friendly":
            _extend_unique(next_profile["interests"], ["亲子"])
        elif signal == "prefer_budget_control":
            _extend_unique(next_profile["constraints"], ["预算控制", "性价比"])
        elif signal == "prefer_nature":
            _extend_unique(next_profile["interests"], ["自然风光"])
        elif signal == "prefer_culture":
            _extend_unique(next_profile["interests"], ["历史文化"])
        elif signal == "avoid_dense_culture":
            _extend_unique(next_profile["dislikes"], ["密集文化参观"])

        if metadata.get("field") == "transportation":
            _set_profile_axis(next_profile, "transportation", _normalize_profile_value(content), 0.06, content)
        if metadata.get("field") == "accommodation":
            _set_profile_axis(next_profile, "accommodation", _normalize_profile_value(content), 0.06, content)
        if isinstance(metadata.get("preferences"), list):
            _extend_unique(next_profile["interests"], [str(item) for item in metadata["preferences"] if str(item).strip()])

    next_profile["updated_at"] = datetime.now(UTC).isoformat()
    return next_profile


def _load_profile_payload_like(payload: dict[str, Any]) -> dict[str, Any]:
    profile = _default_profile_payload()
    for key in ("pace", "transportation", "accommodation"):
        value = payload.get(key)
        if isinstance(value, dict):
            profile[key] = {
                "value": value.get("value"),
                "confidence": float(value.get("confidence") or 0.0),
                "evidence": list(value.get("evidence") or []),
            }
    for key in ("interests", "dislikes", "constraints", "supporting_episode_ids"):
        value = payload.get(key)
        profile[key] = list(value or []) if isinstance(value, list) else []
    profile["updated_at"] = payload.get("updated_at")
    return profile

def _set_profile_axis(profile: dict[str, Any], axis: str, value: str, confidence_delta: float, evidence: str) -> None:
    current = profile.get(axis)
    if not isinstance(current, dict):
        current = {"value": None, "confidence": 0.0, "evidence": []}
        profile[axis] = current

    if current.get("value") and current.get("value") != value:
        confidence_delta *= 0.6
    current["value"] = value
    current["confidence"] = min(1.0, float(current.get("confidence") or 0.0) + confidence_delta)
    evidence_items = list(current.get("evidence") or [])
    brief = evidence.strip()
    if brief and brief not in evidence_items:
        evidence_items.append(brief[:80])
    current["evidence"] = evidence_items[-5:]


def _extract_interest_terms(memory: MemoryDraft) -> list[str]:
    preferences = memory.metadata.get("preferences")
    terms: list[str] = []
    if isinstance(preferences, list):
        terms.extend(str(item) for item in preferences if str(item).strip())

    content = memory.content
    for keyword in ["自然风光", "历史文化", "美食", "购物", "艺术", "休闲", "亲子"]:
        if keyword in content:
            terms.append(keyword)
    return terms


def _extract_dislike_terms(content: str) -> list[str]:
    terms = []
    if any(keyword in content for keyword in ["密集", "过于密集", "太赶"]):
        terms.append("过密行程")
    if any(keyword in content for keyword in ["步行", "走路"]):
        terms.append("长时间步行")
    return terms


def _extract_constraint_terms(content: str) -> list[str]:
    terms = []
    if "预算" in content:
        terms.append("预算控制")
    if any(keyword in content for keyword in ["少走路", "步行", "转场"]):
        terms.append("减少步行与转场")
    if any(keyword in content for keyword in ["靠近地铁", "交通方便"]):
        terms.append("交通方便")
    return terms


def _normalize_profile_value(text: str) -> str:
    cleaned = text.strip().replace("用户通常倾向使用", "").replace("作为主要交通方式。", "")
    cleaned = cleaned.replace("用户住宿偏好接近", "").replace("。", "")
    return cleaned.strip()[:48] or text.strip()[:48]


def _extend_unique(target: list[Any], items: list[str]) -> None:
    for item in items:
        normalized = item.strip()
        if normalized and normalized not in target:
            target.append(normalized)
    del target[8:]


def _render_profile_summary(profile: dict[str, Any]) -> str:
    lines: list[str] = []
    pace = (profile.get("pace") or {}).get("value")
    transportation = (profile.get("transportation") or {}).get("value")
    accommodation = (profile.get("accommodation") or {}).get("value")
    interests = [str(item) for item in profile.get("interests", []) if str(item).strip()]
    dislikes = [str(item) for item in profile.get("dislikes", []) if str(item).strip()]
    constraints = [str(item) for item in profile.get("constraints", []) if str(item).strip()]

    if pace:
        pace_text = "偏轻松、避免过满行程" if pace == "relaxed" else "能接受较充实的行程"
        lines.append(f"- 节奏：{pace_text}")
    if transportation:
        lines.append(f"- 交通：倾向 {transportation}")
    if accommodation:
        accommodation_text = "交通方便、靠近地铁或公共交通" if accommodation == "near_subway_or_transit_accessible" else accommodation
        lines.append(f"- 住宿：偏好 {accommodation_text}")
    if interests:
        lines.append(f"- 兴趣：{'、'.join(interests[:6])}")
    if dislikes:
        lines.append(f"- 不喜欢：{'、'.join(dislikes[:5])}")
    if constraints:
        lines.append(f"- 约束：{'、'.join(constraints[:5])}")

    return "\n".join(lines) if lines else "- 暂无稳定用户画像。"


def _extract_plan_feedback_signals(text: str) -> list[tuple[str, str, str]]:
    if not text.strip():
        return []

    signals: list[tuple[str, str, str]] = []
    if any(keyword in text for keyword in ["少走路", "别走太多", "不要走太多", "步行少"]):
        signals.append(("prefer_less_walking", "用户在确认规划前强调少走路，偏好减少步行与转场。", "habit"))
    if any(keyword in text for keyword in ["不要太满", "别太满", "别太赶", "不要太赶", "慢节奏", "轻松"]):
        signals.append(("prefer_relaxed_pace", "用户在确认规划前强调轻松节奏，不喜欢过满或过赶的行程。", "habit"))
    if any(keyword in text for keyword in ["靠近地铁", "地铁附近", "近地铁", "交通方便"]):
        signals.append(("prefer_transit_accessible_hotel", "用户偏好交通方便、靠近地铁的住宿或活动区域。", "preference"))
    if any(keyword in text for keyword in ["亲子", "带娃", "小孩", "儿童"]):
        signals.append(("prefer_family_friendly", "用户偏好亲子友好、适合儿童的旅行安排。", "preference"))
    if any(keyword in text for keyword in ["预算", "便宜", "省钱", "性价比"]):
        signals.append(("prefer_budget_control", "用户在确认规划前强调预算控制与性价比。", "constraint"))

    return signals


def _store_memory(
    db: Session,
    *,
    memory: MemoryDraft,
    source_trip_plan_id: uuid.UUID | None,
    lifecycle_status: str,
    supporting_episode_ids: list[str],
    expires_at: datetime | None,
) -> MemoryItem:
    if memory.memory_type == "route_experience":
        card_id = str(memory.metadata.get("card_id") or "")
        schema_version = int(memory.metadata.get("schema_version") or 1)
        if card_id:
            existing_memory = get_latest_route_experience_by_card_id(
                db,
                card_id=card_id,
                schema_version=schema_version,
            )
            if existing_memory is not None:
                if lifecycle_status == MEMORY_CANDIDATE and existing_memory.lifecycle_status in {
                    MEMORY_ACTIVE,
                    MEMORY_SUPPRESSED,
                }:
                    return existing_memory
                merged_episode_ids = _unique_texts(
                    [
                        *[str(value) for value in (existing_memory.supporting_episode_ids or [])],
                        *supporting_episode_ids,
                    ]
                )
                return update_memory_item(
                    db,
                    memory_item=existing_memory,
                    content=memory.content,
                    metadata=memory.metadata,
                    source_trip_plan_id=source_trip_plan_id,
                    weight=memory.weight,
                    lifecycle_status=lifecycle_status,
                    supporting_episode_ids=merged_episode_ids,
                    evidence_count=max(1, len(merged_episode_ids)),
                )

    return create_memory_item(
        db,
        memory_type=memory.memory_type,
        content=memory.content,
        source_trip_plan_id=source_trip_plan_id,
        metadata=memory.metadata,
        weight=memory.weight,
        lifecycle_status=lifecycle_status,
        supporting_episode_ids=supporting_episode_ids,
        expires_at=expires_at,
    )

def _build_attraction_preference_memory(previous_plan: TripPlan, updated_plan: TripPlan) -> MemoryDraft | None:
    previous_tags = _count_attraction_tags(previous_plan)
    updated_tags = _count_attraction_tags(updated_plan)

    nature_delta = updated_tags["nature"] - previous_tags["nature"]
    culture_delta = updated_tags["culture"] - previous_tags["culture"]

    if nature_delta >= 1 and culture_delta <= 0:
        return MemoryDraft(
            memory_type="preference",
            content="用户编辑后更偏好自然风光类景点，而不是密集的人文参观点。",
            metadata={"source": "edit", "signal": "prefer_nature", "previous_tags": previous_tags, "updated_tags": updated_tags},
            weight=0.9,
        )

    if culture_delta >= 1 and nature_delta <= 0:
        return MemoryDraft(
            memory_type="preference",
            content="用户编辑后更偏好历史文化类景点，愿意为人文体验留出时间。",
            metadata={"source": "edit", "signal": "prefer_culture", "previous_tags": previous_tags, "updated_tags": updated_tags},
            weight=0.9,
        )

    if previous_tags["culture"] > updated_tags["culture"] and updated_tags["nature"] >= previous_tags["nature"]:
        return MemoryDraft(
            memory_type="dislike",
            content="用户会主动减少历史文化类景点，说明不喜欢过于密集的文化参观安排。",
            metadata={"source": "edit", "signal": "avoid_dense_culture", "previous_tags": previous_tags, "updated_tags": updated_tags},
            weight=0.88,
        )

    return None


def _build_accommodation_preference_memory(previous_plan: TripPlan, updated_plan: TripPlan) -> MemoryDraft | None:
    previous_preference = _extract_primary_accommodation(previous_plan)
    updated_preference = _extract_primary_accommodation(updated_plan)

    if not previous_preference or not updated_preference or previous_preference == updated_preference:
        return None

    return MemoryDraft(
        memory_type="habit",
        content=f"用户最终更偏好 {updated_preference} 类型的住宿，而不是 {previous_preference}。",
        metadata={
            "source": "edit",
            "signal": "accommodation_shift",
            "previous_accommodation": previous_preference,
            "updated_accommodation": updated_preference,
        },
        weight=0.82,
    )


def _count_attraction_tags(plan: TripPlan) -> dict[str, int]:
    counts = {"nature": 0, "culture": 0}
    for day in plan.days:
        for attraction in day.attractions:
            tag = _classify_attraction(attraction)
            if tag:
                counts[tag] += 1
    return counts


def _classify_attraction(attraction: Attraction) -> str | None:
    text = " ".join(filter(None, [attraction.name, attraction.description, attraction.category or ""]))

    nature_keywords = ["自然", "公园", "风景", "山", "湖", "海", "森林", "湿地", "花园", "植物园", "动物园"]
    culture_keywords = ["历史", "文化", "博物馆", "故宫", "古镇", "遗址", "寺", "展览", "艺术馆", "名人故居", "古建筑"]

    if any(keyword in text for keyword in nature_keywords):
        return "nature"
    if any(keyword in text for keyword in culture_keywords):
        return "culture"
    return None


def _extract_primary_accommodation(plan: TripPlan) -> str | None:
    for day in plan.days:
        hotel_type = day.hotel.type if day.hotel and day.hotel.type else None
        if hotel_type:
            return hotel_type
        if day.accommodation:
            return day.accommodation
    return None


def _hash_embedding(text: str, dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS) -> list[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"\w+|[\u4e00-\u9fff]", text.lower())
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        magnitude = 1.0 + (digest[5] / 255.0)
        vector[bucket] += sign * magnitude

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
