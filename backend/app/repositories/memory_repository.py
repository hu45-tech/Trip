from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from ..db.models import MemoryEmbedding, MemoryEpisode, MemoryEvent, MemoryItem

MEMORY_CANDIDATE = "candidate"
MEMORY_ACTIVE = "active"
MEMORY_SUPPRESSED = "suppressed"
MEMORY_EXPIRED = "expired"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def create_memory_item(
    db: Session,
    *,
    memory_type: str,
    content: str,
    source_trip_plan_id: uuid.UUID | None = None,
    metadata: dict[str, Any] | None = None,
    weight: float = 1.0,
    lifecycle_status: str = MEMORY_CANDIDATE,
    supporting_episode_ids: list[str] | None = None,
    evidence_count: int = 1,
    expires_at: datetime | None = None,
    last_confirmed_at: datetime | None = None,
) -> MemoryItem:
    memory_item = MemoryItem(
        memory_type=memory_type,
        content=content,
        source_trip_plan_id=source_trip_plan_id,
        meta=metadata or {},
        weight=Decimal(str(weight)),
        lifecycle_status=lifecycle_status,
        supporting_episode_ids=list(supporting_episode_ids or []),
        evidence_count=max(1, evidence_count),
        expires_at=expires_at,
        last_confirmed_at=last_confirmed_at,
        promoted_at=_utc_now() if lifecycle_status == MEMORY_ACTIVE else None,
    )
    db.add(memory_item)
    db.flush()
    return memory_item


def get_or_create_memory_episode(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    scenario: dict[str, Any] | None = None,
) -> MemoryEpisode:
    episode = db.scalar(select(MemoryEpisode).where(MemoryEpisode.trip_plan_id == trip_plan_id))
    if episode is not None:
        if scenario and not episode.scenario:
            episode.scenario = scenario
            db.flush()
        return episode

    episode = MemoryEpisode(trip_plan_id=trip_plan_id, scenario=scenario or {})
    db.add(episode)
    db.flush()
    return episode


def update_memory_episode_outcome(
    db: Session,
    *,
    episode: MemoryEpisode,
    outcome: dict[str, Any],
) -> MemoryEpisode:
    """Persist the latest user-edited plan outcome without duplicating full plan payloads."""
    now = _utc_now()
    episode.outcome = outcome
    episode.status = "outcome_recorded"
    episode.closed_at = now
    episode.outcome_updated_at = now
    db.flush()
    return episode


def create_memory_event(
    db: Session,
    *,
    episode_id: uuid.UUID,
    trip_plan_id: uuid.UUID,
    event_type: str,
    source: str,
    payload: dict[str, Any] | None = None,
    polarity: str = "neutral",
    memory_item_id: uuid.UUID | None = None,
    dedupe_key: str | None = None,
) -> MemoryEvent:
    if dedupe_key:
        existing = db.scalar(select(MemoryEvent).where(MemoryEvent.dedupe_key == dedupe_key))
        if existing is not None:
            return existing

    memory_event = MemoryEvent(
        episode_id=episode_id,
        trip_plan_id=trip_plan_id,
        memory_item_id=memory_item_id,
        event_type=event_type,
        source=source,
        polarity=polarity,
        payload=payload or {},
        dedupe_key=dedupe_key,
    )
    db.add(memory_event)
    db.flush()
    return memory_event


def get_memory_item(db: Session, memory_item_id: uuid.UUID) -> MemoryItem | None:
    return db.get(MemoryItem, memory_item_id)


def list_memory_items_for_management(
    db: Session,
    *,
    limit: int = 100,
    offset: int = 0,
    memory_types: list[str] | None = None,
    lifecycle_statuses: list[str] | None = None,
) -> tuple[list[MemoryItem], int]:
    filters = [MemoryItem.memory_type != "profile"]
    if memory_types:
        filters.append(MemoryItem.memory_type.in_(memory_types))
    if lifecycle_statuses:
        filters.append(MemoryItem.lifecycle_status.in_(lifecycle_statuses))

    total = int(db.scalar(select(func.count(MemoryItem.id)).where(*filters)) or 0)
    stmt = (
        select(MemoryItem)
        .where(*filters)
        .order_by(MemoryItem.created_at.desc())
        .offset(max(0, offset))
        .limit(max(1, limit))
    )
    return list(db.scalars(stmt)), total


def get_memory_episode(db: Session, episode_id: uuid.UUID) -> MemoryEpisode | None:
    return db.get(MemoryEpisode, episode_id)


def get_memory_episode_by_trip_plan(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
) -> MemoryEpisode | None:
    return db.scalar(select(MemoryEpisode).where(MemoryEpisode.trip_plan_id == trip_plan_id))


def list_memory_episodes_with_context(
    db: Session,
    *,
    episode_ids: list[uuid.UUID],
) -> list[MemoryEpisode]:
    if not episode_ids:
        return []
    stmt = (
        select(MemoryEpisode)
        .where(MemoryEpisode.id.in_(episode_ids))
        .options(joinedload(MemoryEpisode.trip_plan), joinedload(MemoryEpisode.events))
        .order_by(MemoryEpisode.started_at.desc())
    )
    return list(db.scalars(stmt).unique())


def get_latest_memory_by_signal(
    db: Session,
    *,
    signal: str,
    memory_type: str | None = None,
) -> MemoryItem | None:
    stmt = (
        select(MemoryItem)
        .where(MemoryItem.meta["source"].as_string() == "edit")
        .where(MemoryItem.meta["signal"].as_string() == signal)
        .order_by(MemoryItem.created_at.desc())
        .limit(1)
    )
    if memory_type:
        stmt = stmt.where(MemoryItem.memory_type == memory_type)
    return db.scalar(stmt)


def list_memory_items_by_signal(
    db: Session,
    *,
    signal: str,
    memory_type: str,
    lifecycle_statuses: list[str] | None = None,
) -> list[MemoryItem]:
    stmt = (
        select(MemoryItem)
        .where(MemoryItem.memory_type == memory_type)
        .where(MemoryItem.meta["signal"].as_string() == signal)
        .order_by(MemoryItem.created_at.asc())
    )
    if lifecycle_statuses:
        stmt = stmt.where(MemoryItem.lifecycle_status.in_(lifecycle_statuses))
    return list(db.scalars(stmt))


def list_memory_items_by_trip_plan(
    db: Session,
    *,
    trip_plan_id: uuid.UUID,
    memory_types: list[str] | None = None,
    lifecycle_statuses: list[str] | None = None,
) -> list[MemoryItem]:
    stmt = (
        select(MemoryItem)
        .where(MemoryItem.source_trip_plan_id == trip_plan_id)
        .order_by(MemoryItem.created_at.asc())
    )
    if memory_types:
        stmt = stmt.where(MemoryItem.memory_type.in_(memory_types))
    if lifecycle_statuses:
        stmt = stmt.where(MemoryItem.lifecycle_status.in_(lifecycle_statuses))
    return list(db.scalars(stmt))


def get_latest_route_experience_by_card_id(
    db: Session,
    *,
    card_id: str,
    schema_version: int = 1,
) -> MemoryItem | None:
    stmt = (
        select(MemoryItem)
        .where(MemoryItem.memory_type == "route_experience")
        .where(MemoryItem.meta["card_id"].as_string() == card_id)
        .where(MemoryItem.meta["schema_version"].as_integer() == schema_version)
        .order_by(MemoryItem.created_at.desc())
        .limit(1)
    )
    return db.scalar(stmt)


def update_memory_item(
    db: Session,
    *,
    memory_item: MemoryItem,
    content: str,
    metadata: dict[str, Any] | None = None,
    source_trip_plan_id: uuid.UUID | None = None,
    weight: float | None = None,
    lifecycle_status: str | None = None,
    supporting_episode_ids: list[str] | None = None,
    evidence_count: int | None = None,
    expires_at: datetime | None = None,
    last_confirmed_at: datetime | None = None,
) -> MemoryItem:
    memory_item.content = content
    if metadata is not None:
        memory_item.meta = metadata
    memory_item.source_trip_plan_id = source_trip_plan_id
    if weight is not None:
        memory_item.weight = Decimal(str(weight))
    if lifecycle_status is not None:
        memory_item.lifecycle_status = lifecycle_status
        now = _utc_now()
        if lifecycle_status == MEMORY_ACTIVE and memory_item.promoted_at is None:
            memory_item.promoted_at = now
        if lifecycle_status == MEMORY_SUPPRESSED:
            memory_item.suppressed_at = now
    if supporting_episode_ids is not None:
        memory_item.supporting_episode_ids = list(supporting_episode_ids)
    if evidence_count is not None:
        memory_item.evidence_count = max(1, evidence_count)
    if expires_at is not None:
        memory_item.expires_at = expires_at
    if last_confirmed_at is not None:
        memory_item.last_confirmed_at = last_confirmed_at
    memory_item.last_used_at = _utc_now()
    db.flush()
    return memory_item


def suppress_memory_item(db: Session, *, memory_item: MemoryItem) -> MemoryItem:
    memory_item.lifecycle_status = MEMORY_SUPPRESSED
    memory_item.suppressed_at = _utc_now()
    db.flush()
    return memory_item


def expire_stale_memory_candidates(db: Session, *, now: datetime | None = None) -> list[MemoryItem]:
    cutoff = now or _utc_now()
    stmt = (
        select(MemoryItem)
        .where(MemoryItem.lifecycle_status == MEMORY_CANDIDATE)
        .where(MemoryItem.expires_at.is_not(None))
        .where(MemoryItem.expires_at <= cutoff)
    )
    expired = list(db.scalars(stmt))
    for memory_item in expired:
        memory_item.lifecycle_status = MEMORY_EXPIRED
    if expired:
        db.flush()
    return expired


def upsert_memory_embedding(
    db: Session,
    *,
    memory_item_id: uuid.UUID,
    embedding: list[float],
) -> MemoryEmbedding:
    memory_embedding = db.get(MemoryEmbedding, memory_item_id)
    if memory_embedding is None:
        memory_embedding = MemoryEmbedding(memory_item_id=memory_item_id, embedding=embedding)
        db.add(memory_embedding)
    else:
        memory_embedding.embedding = embedding
    db.flush()
    return memory_embedding


def search_memories_by_embedding(
    db: Session,
    *,
    query_embedding: list[float],
    limit: int = 5,
    memory_types: list[str] | None = None,
    lifecycle_statuses: list[str] | None = None,
) -> list[MemoryItem]:
    stmt = (
        select(MemoryItem)
        .join(MemoryEmbedding, MemoryEmbedding.memory_item_id == MemoryItem.id)
        .options(joinedload(MemoryItem.embedding))
        .order_by(MemoryEmbedding.embedding.cosine_distance(query_embedding))
        .limit(limit)
    )
    if memory_types:
        stmt = stmt.where(MemoryItem.memory_type.in_(memory_types))
    if lifecycle_statuses:
        stmt = stmt.where(MemoryItem.lifecycle_status.in_(lifecycle_statuses))
    return list(db.scalars(stmt))


def list_recent_memories(
    db: Session,
    *,
    limit: int = 5,
    memory_types: list[str] | None = None,
    lifecycle_statuses: list[str] | None = None,
) -> list[MemoryItem]:
    stmt = (
        select(MemoryItem)
        .options(joinedload(MemoryItem.embedding))
        .order_by(MemoryItem.created_at.desc())
        .limit(limit)
    )
    if memory_types:
        stmt = stmt.where(MemoryItem.memory_type.in_(memory_types))
    if lifecycle_statuses:
        stmt = stmt.where(MemoryItem.lifecycle_status.in_(lifecycle_statuses))
    return list(db.scalars(stmt))


def mark_memories_used(db: Session, memories: list[MemoryItem]) -> None:
    if not memories:
        return
    now = _utc_now()
    for memory in memories:
        memory.last_used_at = now
    db.flush()