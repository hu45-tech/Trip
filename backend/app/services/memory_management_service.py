from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from ..db.models import MemoryEpisode, MemoryItem
from ..repositories.memory_repository import (
    MEMORY_ACTIVE,
    MEMORY_CANDIDATE,
    MEMORY_EXPIRED,
    MEMORY_SUPPRESSED,
    create_memory_event,
    create_memory_item,
    get_memory_episode,
    get_memory_episode_by_trip_plan,
    get_memory_item,
    get_or_create_memory_episode,
    list_memory_episodes_with_context,
    list_memory_items_for_management,
    list_recent_memories,
    suppress_memory_item,
    update_memory_item,
    upsert_memory_embedding,
)
from .memory_service import PROFILE_MEMORY_TYPE, embed_text, rebuild_user_profile_from_active_memories

MEMORY_STATUS_LABELS = {
    MEMORY_CANDIDATE: "待你确认",
    MEMORY_ACTIVE: "已记住",
    MEMORY_SUPPRESSED: "已停用",
    MEMORY_EXPIRED: "已过期",
}

MEMORY_TYPE_CATEGORY = {
    "constraint": ("hard_constraint", "必须遵守"),
    "route_experience": ("contextual_experience", "旅行经验"),
}

SOURCE_LABELS = {
    "request": "来自规划选择",
    "plan_preview": "来自规划确认",
    "edit": "来自行程修改",
    "feedback": "来自明确反馈",
    "plan_acceptance": "来自行程评价",
    "trip_completion": "来自真实旅行结果",
    "user_correction": "由你主动修正",
    "memory_management": "来自记忆管理",
    "route_experience": "来自路线经验",
}

EVENT_LABELS = {
    "request_submitted": "提交了旅行需求",
    "plan_saved": "保存了旅行计划",
    "feedback_submitted": "提交了行程反馈",
    "plan_edited": "修改了旅行计划",
    "memory_evidence_recorded": "形成了一条记忆证据",
    "memory_confirmed": "确认这条记忆正确",
    "memory_corrected": "修正了这条记忆",
    "memory_deleted": "停用了这条记忆",
    "memory_restored": "恢复了这条记忆",
    "trip_completion_recorded": "记录了真实旅行结果",
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _unique_texts(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _memory_episode_ids(memory_item: MemoryItem) -> list[str]:
    metadata = memory_item.meta if isinstance(memory_item.meta, dict) else {}
    values = [
        *[str(value) for value in (memory_item.supporting_episode_ids or [])],
        str(metadata.get("episode_id") or ""),
    ]
    return _unique_texts(values)


def _parse_episode_ids(values: list[str]) -> list[uuid.UUID]:
    parsed: list[uuid.UUID] = []
    for value in values:
        try:
            episode_id = uuid.UUID(str(value))
        except (TypeError, ValueError):
            continue
        if episode_id not in parsed:
            parsed.append(episode_id)
    return parsed


def _category(memory_type: str) -> tuple[str, str]:
    return MEMORY_TYPE_CATEGORY.get(memory_type, ("soft_preference", "我的偏好"))


def _source_label(memory_item: MemoryItem) -> str:
    metadata = memory_item.meta if isinstance(memory_item.meta, dict) else {}
    source = str(metadata.get("source") or "").strip()
    return SOURCE_LABELS.get(source, "来自旅行行为")


def _scope_label(memory_item: MemoryItem) -> str:
    metadata = memory_item.meta if isinstance(memory_item.meta, dict) else {}
    explicit_scope = str(metadata.get("user_scope") or "").strip()
    if explicit_scope:
        return explicit_scope
    scope = metadata.get("scope") if isinstance(metadata.get("scope"), dict) else {}
    city = str(scope.get("city") or "").strip()
    if city:
        return f"{city}等相似行程"
    return "所有旅行"


def _confidence_label(memory_item: MemoryItem) -> str:
    metadata = memory_item.meta if isinstance(memory_item.meta, dict) else {}
    if memory_item.last_confirmed_at is not None or metadata.get("source") == "user_correction":
        return "已由你确认"
    if memory_item.lifecycle_status == MEMORY_ACTIVE and memory_item.evidence_count >= 2:
        return "多次行为支持"
    if memory_item.lifecycle_status == MEMORY_ACTIVE:
        return "已生效"
    if memory_item.lifecycle_status == MEMORY_CANDIDATE:
        return "等待确认"
    return MEMORY_STATUS_LABELS.get(memory_item.lifecycle_status, "状态未知")


def _episode_reason(memory_item: MemoryItem, episode: MemoryEpisode) -> str:
    source = _source_label(memory_item)
    trip_plan = getattr(episode, "trip_plan", None)
    city = str(getattr(trip_plan, "city", "") or "").strip()
    return f"{source} · {city}旅行" if city else source


def _event_payload(event: Any) -> dict[str, Any]:
    return {
        "event_id": str(event.id),
        "event_type": str(event.event_type),
        "label": EVENT_LABELS.get(str(event.event_type), "更新了记忆依据"),
        "source": SOURCE_LABELS.get(str(event.source), "旅行行为"),
        "polarity": str(event.polarity),
        "occurred_at": event.created_at,
    }


def _episodes_for_items(db: Session, items: list[MemoryItem]) -> dict[str, MemoryEpisode]:
    episode_ids = _parse_episode_ids(
        _unique_texts([episode_id for item in items for episode_id in _memory_episode_ids(item)])
    )
    episodes = list_memory_episodes_with_context(db, episode_ids=episode_ids)
    return {str(episode.id): episode for episode in episodes}


def _memory_view_payload(
    memory_item: MemoryItem,
    *,
    episode_map: dict[str, MemoryEpisode],
    include_timeline: bool = False,
) -> dict[str, Any]:
    category, category_label = _category(memory_item.memory_type)
    metadata = memory_item.meta if isinstance(memory_item.meta, dict) else {}
    evidence = []
    timeline = []
    for episode_id in _memory_episode_ids(memory_item):
        episode = episode_map.get(episode_id)
        if episode is None:
            continue
        evidence.append(
            {
                "episode_id": str(episode.id),
                "trip_plan_id": str(episode.trip_plan_id),
                "city": str(getattr(getattr(episode, "trip_plan", None), "city", "") or ""),
                "occurred_at": episode.started_at,
                "reason": _episode_reason(memory_item, episode),
            }
        )
        if include_timeline:
            for event in list(getattr(episode, "events", []) or []):
                if event.memory_item_id not in {None, memory_item.id} and event.event_type.startswith("memory_"):
                    continue
                timeline.append(_event_payload(event))

    timeline.sort(key=lambda item: item["occurred_at"], reverse=True)
    suppression_reason = str(metadata.get("suppression_reason") or "")
    payload = {
        "id": str(memory_item.id),
        "category": category,
        "category_label": category_label,
        "memory_type": memory_item.memory_type,
        "content": memory_item.content,
        "lifecycle_status": memory_item.lifecycle_status,
        "status_label": MEMORY_STATUS_LABELS.get(memory_item.lifecycle_status, memory_item.lifecycle_status),
        "evidence_count": max(memory_item.evidence_count, len(evidence), 1),
        "confidence_label": _confidence_label(memory_item),
        "source_label": _source_label(memory_item),
        "scope_label": _scope_label(memory_item),
        "created_at": memory_item.created_at or _utc_now(),
        "last_confirmed_at": memory_item.last_confirmed_at,
        "expires_at": memory_item.expires_at,
        "can_confirm": memory_item.lifecycle_status in {MEMORY_CANDIDATE, MEMORY_EXPIRED},
        "can_correct": memory_item.lifecycle_status != MEMORY_SUPPRESSED,
        "can_delete": memory_item.lifecycle_status != MEMORY_SUPPRESSED,
        "can_restore": memory_item.lifecycle_status == MEMORY_SUPPRESSED and suppression_reason == "user_deleted",
        "evidence": evidence[:5],
    }
    if include_timeline:
        payload["timeline"] = timeline[:20]
    return payload


def list_user_memory_views(
    db: Session,
    *,
    limit: int = 100,
    offset: int = 0,
    memory_types: list[str] | None = None,
    lifecycle_statuses: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    items, total = list_memory_items_for_management(
        db,
        limit=limit,
        offset=offset,
        memory_types=memory_types,
        lifecycle_statuses=lifecycle_statuses,
    )
    episode_map = _episodes_for_items(db, items)
    return [
        _memory_view_payload(item, episode_map=episode_map)
        for item in items
    ], total


def get_user_memory_detail(db: Session, *, memory_item_id: uuid.UUID) -> dict[str, Any] | None:
    memory_item = get_memory_item(db, memory_item_id)
    if memory_item is None or memory_item.memory_type == PROFILE_MEMORY_TYPE:
        return None
    episode_map = _episodes_for_items(db, [memory_item])
    if not episode_map and memory_item.source_trip_plan_id is not None:
        episode = get_memory_episode_by_trip_plan(db, trip_plan_id=memory_item.source_trip_plan_id)
        if episode is not None:
            episode_map[str(episode.id)] = episode
    return _memory_view_payload(memory_item, episode_map=episode_map, include_timeline=True)


def get_memory_overview(db: Session) -> dict[str, Any]:
    items, _ = list_memory_items_for_management(db, limit=500)
    profiles = list_recent_memories(
        db,
        limit=1,
        memory_types=[PROFILE_MEMORY_TYPE],
        lifecycle_statuses=[MEMORY_ACTIVE],
    )
    profile = profiles[0] if profiles else None
    counts = {
        "total": len(items),
        MEMORY_ACTIVE: 0,
        MEMORY_CANDIDATE: 0,
        MEMORY_SUPPRESSED: 0,
        MEMORY_EXPIRED: 0,
        "route_experience": 0,
    }
    for item in items:
        if item.lifecycle_status in counts:
            counts[item.lifecycle_status] += 1
        if item.memory_type == "route_experience":
            counts["route_experience"] += 1
    return {
        "profile_summary": profile.content if profile is not None else "还没有形成稳定偏好，完成一次规划并反馈后会逐步建立。",
        "profile_updated_at": profile.last_used_at or profile.created_at if profile is not None else None,
        "counts": counts,
    }


def _editable_memory_or_raise(db: Session, memory_item_id: uuid.UUID) -> MemoryItem:
    memory_item = get_memory_item(db, memory_item_id)
    if memory_item is None:
        raise LookupError("记忆不存在")
    if memory_item.memory_type == PROFILE_MEMORY_TYPE:
        raise ValueError("用户画像是派生摘要，请修正其支持记忆")
    return memory_item


def _operation_episode(db: Session, memory_item: MemoryItem) -> tuple[MemoryEpisode, uuid.UUID]:
    if memory_item.source_trip_plan_id is not None:
        episode = get_or_create_memory_episode(db, trip_plan_id=memory_item.source_trip_plan_id)
        return episode, memory_item.source_trip_plan_id
    for episode_id in _parse_episode_ids(_memory_episode_ids(memory_item)):
        episode = get_memory_episode(db, episode_id)
        if episode is not None:
            return episode, episode.trip_plan_id
    raise ValueError("这条旧记忆缺少可追溯来源，暂时不能修改")


def confirm_user_memory(db: Session, *, memory_item_id: uuid.UUID) -> MemoryItem:
    memory_item = _editable_memory_or_raise(db, memory_item_id)
    if memory_item.lifecycle_status == MEMORY_SUPPRESSED:
        raise ValueError("已停用的记忆请先恢复")
    now = _utc_now()
    metadata = dict(memory_item.meta or {})
    metadata["explicit_feedback"] = True
    metadata["lifecycle_reason"] = "user_confirmed"
    metadata["confirmed_from"] = "memory_center"
    update_memory_item(
        db,
        memory_item=memory_item,
        content=memory_item.content,
        metadata=metadata,
        source_trip_plan_id=memory_item.source_trip_plan_id,
        lifecycle_status=MEMORY_ACTIVE,
        last_confirmed_at=now,
    )
    memory_item.expires_at = None
    episode, trip_plan_id = _operation_episode(db, memory_item)
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        memory_item_id=memory_item.id,
        event_type="memory_confirmed",
        source="memory_management",
        payload={"memory_type": memory_item.memory_type},
        polarity="positive",
        dedupe_key=f"memory:{memory_item.id}:confirmed",
    )
    rebuild_user_profile_from_active_memories(db)
    return memory_item


def correct_user_memory(
    db: Session,
    *,
    memory_item_id: uuid.UUID,
    content: str,
    scope: str | None = None,
) -> MemoryItem:
    memory_item = _editable_memory_or_raise(db, memory_item_id)
    normalized_content = re.sub(r"\s+", " ", content).strip()
    if not normalized_content:
        raise ValueError("修正内容不能为空")
    metadata = dict(memory_item.meta or {})
    if memory_item.lifecycle_status == MEMORY_SUPPRESSED and metadata.get("suppression_reason") == "user_corrected":
        raise ValueError("这条记忆已经被修正，请编辑替代后的记忆")
    if normalized_content == re.sub(r"\s+", " ", memory_item.content).strip():
        return confirm_user_memory(db, memory_item_id=memory_item_id)

    episode, trip_plan_id = _operation_episode(db, memory_item)
    previous_status = memory_item.lifecycle_status
    metadata["suppression_reason"] = "user_corrected"
    metadata["previous_lifecycle_status"] = previous_status
    memory_item.meta = metadata
    suppress_memory_item(db, memory_item=memory_item)

    replacement_metadata = {
        **metadata,
        "source": "user_correction",
        "explicit_feedback": True,
        "lifecycle_reason": "user_correction",
        "corrected_from_memory_id": str(memory_item.id),
    }
    replacement_metadata.pop("suppression_reason", None)
    replacement_metadata.pop("previous_lifecycle_status", None)
    replacement_metadata.pop("replacement_memory_id", None)
    if scope and scope.strip():
        replacement_metadata["user_scope"] = scope.strip()
    replacement = create_memory_item(
        db,
        memory_type=memory_item.memory_type,
        content=normalized_content,
        source_trip_plan_id=trip_plan_id,
        metadata=replacement_metadata,
        weight=max(float(memory_item.weight), 1.0),
        lifecycle_status=MEMORY_ACTIVE,
        supporting_episode_ids=_unique_texts([*_memory_episode_ids(memory_item), str(episode.id)]),
        evidence_count=max(memory_item.evidence_count, 1),
        last_confirmed_at=_utc_now(),
    )
    upsert_memory_embedding(db, memory_item_id=replacement.id, embedding=embed_text(replacement.content))
    memory_item.meta = {**metadata, "replacement_memory_id": str(replacement.id)}
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        memory_item_id=replacement.id,
        event_type="memory_corrected",
        source="memory_management",
        payload={
            "previous_memory_id": str(memory_item.id),
            "memory_type": memory_item.memory_type,
            "scope": scope or "",
        },
        polarity="positive",
        dedupe_key=f"memory:{memory_item.id}:corrected:{replacement.id}",
    )
    rebuild_user_profile_from_active_memories(db)
    return replacement


def restore_user_memory(db: Session, *, memory_item_id: uuid.UUID) -> MemoryItem:
    memory_item = _editable_memory_or_raise(db, memory_item_id)
    metadata = dict(memory_item.meta or {})
    if memory_item.lifecycle_status != MEMORY_SUPPRESSED:
        raise ValueError("只有已停用的记忆可以恢复")
    if metadata.get("suppression_reason") != "user_deleted":
        raise ValueError("这条记忆因修正或结果校验被停用，不能直接恢复")

    now = _utc_now()
    metadata.pop("suppression_reason", None)
    metadata.pop("previous_lifecycle_status", None)
    metadata["explicit_feedback"] = True
    metadata["lifecycle_reason"] = "user_restored"
    update_memory_item(
        db,
        memory_item=memory_item,
        content=memory_item.content,
        metadata=metadata,
        source_trip_plan_id=memory_item.source_trip_plan_id,
        lifecycle_status=MEMORY_ACTIVE,
        last_confirmed_at=now,
    )
    memory_item.suppressed_at = None
    memory_item.expires_at = None
    episode, trip_plan_id = _operation_episode(db, memory_item)
    create_memory_event(
        db,
        episode_id=episode.id,
        trip_plan_id=trip_plan_id,
        memory_item_id=memory_item.id,
        event_type="memory_restored",
        source="memory_management",
        payload={"memory_type": memory_item.memory_type},
        polarity="positive",
        dedupe_key=f"memory:{memory_item.id}:restored",
    )
    rebuild_user_profile_from_active_memories(db)
    return memory_item
