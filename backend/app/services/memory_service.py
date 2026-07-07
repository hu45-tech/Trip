from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.models import MemoryItem
from ..models.schemas import Attraction, PlanDraft, TripPlan, TripRequest
from ..repositories.memory_repository import (
    create_memory_item,
    get_latest_memory_by_signal,
    get_latest_route_experience_by_card_id,
    list_recent_memories,
    mark_memories_used,
    search_memories_by_embedding,
    update_memory_item,
    upsert_memory_embedding,
)
from .memory_curator_agent import memory_item_to_candidate

MEMORY_RETRIEVAL_TYPES = ["preference", "dislike", "habit", "constraint", "summary"]
PROFILE_MEMORY_TYPE = "profile"
PROFILE_SIGNAL = "global_user_profile_v1"
PROFILE_SCHEMA_VERSION = 1
DEFAULT_EMBEDDING_DIMENSIONS = 1024


@dataclass
class MemoryDraft:
    memory_type: str
    content: str
    metadata: dict[str, Any]
    weight: float = 1.0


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

    feedbacks = [item.strip() for item in (accepted_plan_feedbacks or []) if item and item.strip()]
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
) -> list[MemoryItem]:
    stored_memories: list[MemoryItem] = []
    for memory in memories:
        item = _store_memory(
            db,
            memory=memory,
            source_trip_plan_id=source_trip_plan_id,
        )
        embedding = embed_text(memory.content)
        upsert_memory_embedding(db, memory_item_id=item.id, embedding=embedding)
        stored_memories.append(item)
    return stored_memories


def update_user_profile_from_memories(
    db: Session,
    *,
    memories: list[MemoryDraft],
    source_trip_plan_id: uuid.UUID | None = None,
) -> MemoryItem | None:
    """Update the single dynamic profile after evidence memories are accepted."""

    candidate_memories = [memory for memory in memories if memory.memory_type != PROFILE_MEMORY_TYPE]
    if not candidate_memories:
        return None

    existing_profile = get_user_profile_memory(db)
    profile = _load_profile_payload(existing_profile)
    profile = _merge_profile_with_memory_drafts(profile, candidate_memories)
    content = _render_profile_summary(profile)
    metadata = {
        "source": "profile",
        "signal": PROFILE_SIGNAL,
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile": profile,
    }

    if existing_profile is None:
        profile_item = create_memory_item(
            db,
            memory_type=PROFILE_MEMORY_TYPE,
            content=content,
            source_trip_plan_id=source_trip_plan_id,
            metadata=metadata,
            weight=1.0,
        )
    else:
        profile_item = update_memory_item(
            db,
            memory_item=existing_profile,
            content=content,
            metadata=metadata,
            source_trip_plan_id=source_trip_plan_id,
            weight=1.0,
        )

    upsert_memory_embedding(db, memory_item_id=profile_item.id, embedding=embed_text(content))
    return profile_item


def retrieve_relevant_memories(db: Session, *, request: TripRequest, limit: int = 5) -> list[MemoryItem]:
    recent_candidates = list_recent_memories(db, limit=limit + 1, memory_types=MEMORY_RETRIEVAL_TYPES)
    if len(recent_candidates) <= limit:
        mark_memories_used(db, recent_candidates)
        return recent_candidates

    query_embedding = embed_text(build_request_query_text(request))
    memories = search_memories_by_embedding(
        db,
        query_embedding=query_embedding,
        limit=limit,
        memory_types=MEMORY_RETRIEVAL_TYPES,
    )
    if not memories:
        memories = list_recent_memories(db, limit=limit, memory_types=MEMORY_RETRIEVAL_TYPES)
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
    for key in ("interests", "dislikes", "constraints"):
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
) -> MemoryItem:
    signal = memory.metadata.get("signal")
    source = memory.metadata.get("source")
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
                return update_memory_item(
                    db,
                    memory_item=existing_memory,
                    content=memory.content,
                    metadata=memory.metadata,
                    source_trip_plan_id=source_trip_plan_id,
                    weight=memory.weight,
                )

    if source == "edit" and signal:
        existing_memory = get_latest_memory_by_signal(
            db,
            signal=signal,
            memory_type=memory.memory_type,
        )
        if existing_memory is not None:
            return update_memory_item(
                db,
                memory_item=existing_memory,
                content=memory.content,
                metadata=memory.metadata,
                source_trip_plan_id=source_trip_plan_id,
                weight=memory.weight,
            )

    return create_memory_item(
        db,
        memory_type=memory.memory_type,
        content=memory.content,
        source_trip_plan_id=source_trip_plan_id,
        metadata=memory.metadata,
        weight=memory.weight,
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
