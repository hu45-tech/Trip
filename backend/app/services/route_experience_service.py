from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from ..db.models import MemoryItem
from ..models.schemas import TripRequest
from ..repositories.memory_repository import (
    MEMORY_ACTIVE,
    list_recent_memories,
    mark_memories_used,
    search_memories_by_embedding,
)
from .memory_service import MemoryDraft, embed_text
from .route_experience_sources import (
    BlogGuideRouteExperienceProvider,
    WikivoyageSeedRouteExperienceProvider,
)


ROUTE_EXPERIENCE_MEMORY_TYPE = "route_experience"
ROUTE_EXPERIENCE_SCHEMA_VERSION = 1
MAX_GENERATED_ROUTE_CONFIDENCE = 0.65
MAX_REPAIRED_ROUTE_CONFIDENCE = 0.55
MAX_NEGATIVE_ROUTE_CONFIDENCE = 0.70
MAX_ROUTE_EVIDENCE_CONFIDENCE = 0.72
MAX_WIKIVOYAGE_ROUTE_CONFIDENCE = 0.78
ROUTE_EXPERIENCE_SUMMARY_CONFIDENCE_CAP = 0.80


def build_preplan_route_decision_points(
    request: TripRequest,
    gathered_context: dict[str, Any] | None,
    *,
    max_points: int = 3,
) -> list[dict[str, Any]]:
    """Build v1 rule-generated route decision points before the planner runs."""

    context = gathered_context or {}
    city = str(getattr(request, "city", "") or "")
    attractions = _list_dicts(context.get("attractions"))
    sequence = _names_from_items(attractions)[:4]
    weather_tags = _weather_tags_from_context(context)
    pace_tags = _pace_tags_from_request(request)
    route_type = _infer_route_type(getattr(request, "transportation", None))
    points: list[dict[str, Any]] = []

    if _has_rain_signal(weather_tags):
        points.append(
            _decision_point(
                scenario="rainy_day_alternative",
                city=city,
                day_index=None,
                route_sequence=sequence,
                weather_tags=weather_tags,
                pace_tags=pace_tags,
                route_type=route_type,
                reason="Weather evidence contains rain or storm signals; retrieve rainy-day route alternatives.",
            )
        )

    if sequence and (_has_relaxed_pace_signal(pace_tags) or len(sequence) >= 3):
        points.append(
            _decision_point(
                scenario="fatigue_check",
                city=city,
                day_index=None,
                route_sequence=sequence,
                weather_tags=weather_tags,
                pace_tags=pace_tags,
                route_type=route_type,
                reason="Candidate route may create fatigue because of pace, walking, or number of stops.",
            )
        )

    if len(sequence) >= 2:
        points.append(
            _decision_point(
                scenario="same_area_day_check",
                city=city,
                day_index=None,
                route_sequence=sequence,
                weather_tags=weather_tags,
                pace_tags=pace_tags,
                route_type=route_type,
                reason="Multiple candidate POIs need same-day area compatibility checks.",
            )
        )

    return _dedupe_decision_points(points)[:max_points]


def build_postschedule_route_decision_points(
    request: TripRequest,
    final_plan: dict[str, Any] | None,
    gathered_context: dict[str, Any] | None = None,
    *,
    max_points: int = 3,
) -> list[dict[str, Any]]:
    """Build v1 rule-generated route decision points after scheduling."""

    if not isinstance(final_plan, dict):
        return []

    context = gathered_context or {}
    weather_by_date = _weather_tags_by_date(context)
    city = str(getattr(request, "city", "") or final_plan.get("city") or "")
    route_type = _infer_route_type(getattr(request, "transportation", None))
    pace_tags = _pace_tags_from_request(request)
    points: list[dict[str, Any]] = []
    days = _list_dicts(final_plan.get("days"))

    for index, day in enumerate(days):
        sequence = _extract_day_route_sequence(day)
        if len(sequence) < 2:
            continue
        date_key = str(day.get("date") or "")
        day_index = day.get("day_index", index)
        points.append(
            _decision_point(
                scenario="route_sequence_check",
                city=city,
                day_index=day_index if isinstance(day_index, int) else index,
                route_sequence=sequence[:6],
                weather_tags=weather_by_date.get(date_key, _weather_tags_from_context(context)),
                pace_tags=pace_tags,
                route_type=route_type,
                reason="Scheduled daily route sequence needs experience-based feasibility checks.",
            )
        )

        if _day_has_fixed_event(day):
            points.append(
                _decision_point(
                    scenario="fixed_event_insertion",
                    city=city,
                    day_index=day_index if isinstance(day_index, int) else index,
                    route_sequence=sequence[:6],
                    weather_tags=weather_by_date.get(date_key, _weather_tags_from_context(context)),
                    pace_tags=pace_tags,
                    route_type=route_type,
                    reason="Scheduled route includes a fixed-time event and needs insertion-risk checks.",
                )
            )

        if len(points) >= max_points:
            break

    return _dedupe_decision_points(points)[:max_points]


def retrieve_route_experience_cards(
    db: Session,
    decision_point: dict[str, Any],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve and summarize Route Experience Cards from memory and v1 external seeds."""

    memory_cards = _retrieve_memory_route_experience_cards(db, decision_point, limit=limit)
    external_cards = retrieve_external_route_experience_cards(decision_point, limit=limit)
    merged_cards = _rank_route_experience_cards(
        [*memory_cards, *external_cards],
        decision_point,
    )
    return summarize_route_experience_cards(merged_cards, decision_point, limit=limit)


def retrieve_external_route_experience_cards(
    decision_point: dict[str, Any],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve v1 external route experience cards.

    Blog guides are intentionally represented as an interface only in v1 and
    return no cards until an ingestion policy is added.
    """

    providers = [
        WikivoyageSeedRouteExperienceProvider(),
        BlogGuideRouteExperienceProvider(),
    ]
    cards: list[dict[str, Any]] = []
    for provider in providers:
        provider_cards = provider.retrieve(decision_point, limit=limit)
        for card in provider_cards:
            card = dict(card)
            card.setdefault("source", provider.source_name)
            cards.append(card)
    return _rank_route_experience_cards(cards, decision_point)[:limit]


def summarize_route_experience_cards(
    cards: list[dict[str, Any]],
    decision_point: dict[str, Any],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Extract compact Evidence Card summaries from raw route experience candidates."""

    ranked_cards = _rank_route_experience_cards(cards, decision_point)
    if not ranked_cards:
        return []

    source_groups: dict[str, list[dict[str, Any]]] = {}
    for card in ranked_cards:
        source = str(card.get("source") or card.get("source_quality") or "memory")
        source_groups.setdefault(source, []).append(card)

    summaries: list[dict[str, Any]] = []
    for source, source_cards in source_groups.items():
        top_cards = source_cards[:2]
        summaries.append(_summarize_route_card_group(source, top_cards, decision_point))
        if len(summaries) >= limit:
            break

    summaries = _rank_route_experience_cards(summaries, decision_point)
    return summaries[:limit]


def _retrieve_memory_route_experience_cards(
    db: Session,
    decision_point: dict[str, Any],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    recent_candidates = list_recent_memories(
        db,
        limit=limit + 1,
        memory_types=[ROUTE_EXPERIENCE_MEMORY_TYPE],
        lifecycle_statuses=[MEMORY_ACTIVE],
    )
    if len(recent_candidates) <= limit:
        mark_memories_used(db, recent_candidates)
        return [_memory_to_route_experience_card(item) for item in recent_candidates]

    query_embedding = embed_text(_render_decision_point_query(decision_point))
    memories = search_memories_by_embedding(
        db,
        query_embedding=query_embedding,
        limit=limit,
        memory_types=[ROUTE_EXPERIENCE_MEMORY_TYPE],
        lifecycle_statuses=[MEMORY_ACTIVE],
    )
    if not memories:
        memories = recent_candidates[:limit]
    mark_memories_used(db, memories)
    return [_memory_to_route_experience_card(item) for item in memories]


def route_cards_to_evidence_facts(
    cards: list[dict[str, Any]],
    decision_point: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize Route Experience Cards into low-priority EvidenceFact objects."""

    collected_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    facts: list[dict[str, Any]] = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        card_id = str(card.get("card_id") or "")
        if not card_id:
            continue
        confidence = min(
            _safe_float(card.get("confidence"), 0.5),
            MAX_ROUTE_EVIDENCE_CONFIDENCE,
        )
        fact_id = _stable_id(
            "route_experience_fact",
            {
                "card_id": card_id,
                "scenario": decision_point.get("scenario"),
                "day_index": decision_point.get("day_index"),
            },
        )
        facts.append(
            {
                "fact_id": f"route_experience:{fact_id}",
                "fact_type": "route_experience",
                "source_tool": "route_experience_retrieval",
                "source_type": "route_experience",
                "source": "memory_items",
                "subject": str(card.get("route_pattern") or card.get("scenario") or "route_experience"),
                "claim": str(card.get("claim") or ""),
                "scope": {
                    "city": decision_point.get("city") or card.get("city"),
                    "scenario": decision_point.get("scenario") or card.get("scenario"),
                    "day_index": decision_point.get("day_index"),
                    "priority": "below_realtime_tool_evidence",
                    "generated_by": decision_point.get("generated_by"),
                },
                "data": dict(card),
                "confidence": confidence,
                "collected_at": collected_at,
                "supports": [
                    "route_experience_jit",
                    str(decision_point.get("scenario") or card.get("scenario") or "route_decision"),
                ],
                "warning": None,
            }
        )
    return facts


def extract_route_experience_memories(
    request: TripRequest,
    plan_payload: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
    *,
    limit: int = 4,
) -> list[MemoryDraft]:
    """Distill low-confidence route experience memories from generated plans."""

    if not isinstance(plan_payload, dict):
        return []

    diagnostics = diagnostics if isinstance(diagnostics, dict) else plan_payload.get("agent_diagnostics")
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    evidence_facts = _list_dicts(diagnostics.get("evidence_facts"))
    decision_ledger = _list_dicts(diagnostics.get("decision_ledger"))
    repaired = any(str(item.get("node")) == "fix_plan" for item in decision_ledger)
    positive_confidence = MAX_REPAIRED_ROUTE_CONFIDENCE if repaired else MAX_GENERATED_ROUTE_CONFIDENCE

    cards: list[dict[str, Any]] = []
    for day in _list_dicts(plan_payload.get("days")):
        sequence = _extract_day_route_sequence(day)
        if len(sequence) < 2:
            continue
        card = _route_card(
            city=str(getattr(request, "city", "") or plan_payload.get("city") or ""),
            scenario="route_sequence_check",
            route_pattern=" -> ".join(sequence[:6]),
            route_type=_infer_route_type(getattr(request, "transportation", None)),
            pace_tags=_pace_tags_from_request(request),
            weather_tags=_weather_tags_for_day(day, evidence_facts),
            claim=f"Generated plan used route order: {' -> '.join(sequence[:6])}.",
            risk_signals=[],
            positive_signals=["system_generated_plan", "scheduled_route_sequence"],
            counterexample=None,
            source_quality="system_generated_repaired" if repaired else "system_generated_verified",
            support_count=1,
            confidence=positive_confidence,
        )
        cards.append(card)

    for entry in decision_ledger:
        if entry.get("decision_type") != "candidate_filter_decision":
            continue
        if entry.get("action") != "drop_candidate":
            continue
        subject = str(entry.get("subject") or "dropped_candidate")
        reason = str(entry.get("reason") or "Candidate was dropped by route feasibility evidence.")
        affected = [str(item) for item in entry.get("affected_items") or [] if str(item).strip()]
        route_pattern = " -> ".join(affected or [subject])
        cards.append(
            _route_card(
                city=str(getattr(request, "city", "") or plan_payload.get("city") or ""),
                scenario="fatigue_check",
                route_pattern=route_pattern,
                route_type=_infer_route_type(getattr(request, "transportation", None)),
                pace_tags=_pace_tags_from_request(request),
                weather_tags=[],
                claim=f"Candidate {subject} was dropped from same-day planning: {reason}",
                risk_signals=[reason],
                positive_signals=[],
                counterexample=subject,
                source_quality="tool_filtered_candidate",
                support_count=max(1, len(entry.get("evidence_fact_ids") or [])),
                confidence=MAX_NEGATIVE_ROUTE_CONFIDENCE,
            )
        )

    memory_drafts: list[MemoryDraft] = []
    seen: set[str] = set()
    for card in cards:
        card_id = str(card.get("card_id") or "")
        if not card_id or card_id in seen:
            continue
        seen.add(card_id)
        memory_drafts.append(
            MemoryDraft(
                memory_type=ROUTE_EXPERIENCE_MEMORY_TYPE,
                content=_render_route_card_content(card),
                metadata={
                    "source": "generated_plan",
                    "schema_version": ROUTE_EXPERIENCE_SCHEMA_VERSION,
                    "card_id": card_id,
                    "city": card.get("city"),
                    "scenario": card.get("scenario"),
                    "route_experience_card": card,
                },
                weight=_safe_float(card.get("confidence"), 0.5),
            )
        )
        if len(memory_drafts) >= limit:
            break

    return memory_drafts


def extract_completed_route_experience_memories(
    request: TripRequest,
    plan_payload: dict[str, Any],
    *,
    rating: int,
    feedback: str | None = None,
    limit: int = 3,
) -> list[MemoryDraft]:
    """Build route evidence from the final saved plan after an actual trip outcome."""
    outcome_status = "completed_positive" if rating >= 4 else "completed_neutral"
    drafts = extract_route_experience_memories(request, plan_payload, limit=limit)
    validated: list[MemoryDraft] = []
    for draft in drafts:
        metadata = dict(draft.metadata)
        card = dict(metadata.get("route_experience_card") or {})
        card["source_quality"] = "user_completed_trip"
        card["source"] = "trip_completion"
        card["support_count"] = max(int(card.get("support_count") or 1), 1)
        card["confidence"] = 0.86 if rating >= 4 else 0.58
        card["positive_signals"] = _dedupe_texts([
            *[str(item) for item in card.get("positive_signals") or [] if str(item).strip()],
            "user_completed_trip",
            f"rating_{rating}",
        ])
        metadata.update(
            {
                "source": "trip_completion",
                "outcome_status": outcome_status,
                "rating": rating,
                "feedback": str(feedback or "").strip()[:500],
                "route_experience_card": card,
            }
        )
        validated.append(
            MemoryDraft(
                memory_type=ROUTE_EXPERIENCE_MEMORY_TYPE,
                content=_render_route_card_content(card),
                metadata=metadata,
                weight=float(card["confidence"]),
            )
        )
    return validated


def _decision_point(
    *,
    scenario: str,
    city: str,
    day_index: int | None,
    route_sequence: list[str],
    weather_tags: list[str],
    pace_tags: list[str],
    route_type: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "city": city,
        "day_index": day_index,
        "route_sequence": list(route_sequence),
        "weather_tags": list(weather_tags),
        "pace_tags": list(pace_tags),
        "route_type": route_type,
        "reason": reason,
        "generated_by": "rules",
    }


def _route_card(
    *,
    city: str,
    scenario: str,
    route_pattern: str,
    route_type: str,
    pace_tags: list[str],
    weather_tags: list[str],
    claim: str,
    risk_signals: list[str],
    positive_signals: list[str],
    counterexample: str | None,
    source_quality: str,
    support_count: int,
    confidence: float,
) -> dict[str, Any]:
    payload = {
        "city": city,
        "scenario": scenario,
        "route_pattern": route_pattern,
        "route_type": route_type,
        "pace_tags": list(pace_tags),
        "weather_tags": list(weather_tags),
        "claim": claim,
        "risk_signals": list(risk_signals),
        "positive_signals": list(positive_signals),
        "counterexample": counterexample,
        "source_quality": source_quality,
        "support_count": int(max(support_count, 1)),
        "confidence": float(confidence),
    }
    payload["card_id"] = f"route_card:{_stable_id('route_card', payload)}"
    return payload


def _memory_to_route_experience_card(memory: MemoryItem) -> dict[str, Any]:
    meta = memory.meta if isinstance(memory.meta, dict) else {}
    raw_card = meta.get("route_experience_card") or meta.get("card")
    card = dict(raw_card) if isinstance(raw_card, dict) else {}
    card.setdefault("card_id", str(meta.get("card_id") or memory.id))
    card.setdefault("city", str(meta.get("city") or ""))
    card.setdefault("scenario", str(meta.get("scenario") or "route_sequence_check"))
    card.setdefault("route_pattern", _route_pattern_from_content(memory.content))
    card.setdefault("route_type", "unknown")
    card.setdefault("pace_tags", [])
    card.setdefault("weather_tags", [])
    card.setdefault("claim", memory.content)
    card.setdefault("risk_signals", [])
    card.setdefault("positive_signals", [])
    card.setdefault("counterexample", None)
    card.setdefault("source_quality", str(meta.get("source") or "memory"))
    card.setdefault("source", str(meta.get("source") or "system_memory"))
    card.setdefault("support_count", 1)
    card.setdefault("confidence", _safe_float(memory.weight, 0.5))
    return card


def _rank_route_experience_cards(cards: list[dict[str, Any]], decision_point: dict[str, Any]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        card_id = str(card.get("card_id") or _stable_id("route_card_candidate", card))
        candidate = dict(card)
        candidate["card_id"] = card_id
        unique[card_id] = candidate
    return sorted(
        unique.values(),
        key=lambda item: _score_route_experience_card(item, decision_point),
        reverse=True,
    )


def _score_route_experience_card(card: dict[str, Any], decision_point: dict[str, Any]) -> float:
    score = _safe_float(card.get("confidence"), 0.5)
    if card.get("scenario") == decision_point.get("scenario"):
        score += 2.5
    elif decision_point.get("scenario") in {"route_sequence_check", "same_area_day_check"} and card.get("scenario") in {
        "route_sequence_check",
        "same_area_day_check",
    }:
        score += 1.2
    if card.get("route_type") and card.get("route_type") == decision_point.get("route_type"):
        score += 0.8
    score += _tag_overlap(card.get("pace_tags"), decision_point.get("pace_tags")) * 0.7
    score += _tag_overlap(card.get("weather_tags"), decision_point.get("weather_tags")) * 0.5
    score += _route_sequence_match(card.get("route_pattern"), decision_point.get("route_sequence")) * 1.0
    source = str(card.get("source") or card.get("source_quality") or "")
    if source == "wikivoyage":
        score += 0.4
    if source == "system_memory":
        score += 0.2
    return score


def _summarize_route_card_group(
    source: str,
    cards: list[dict[str, Any]],
    decision_point: dict[str, Any],
) -> dict[str, Any]:
    top_card = cards[0]
    source_mix = _dedupe_texts([
        str(card.get("source") or source)
        for card in cards
        if str(card.get("source") or source).strip()
    ])
    source_urls = _dedupe_texts([
        str(card.get("source_url") or "")
        for card in cards
        if str(card.get("source_url") or "").strip()
    ])
    risk_signals = _dedupe_texts([
        str(signal)
        for card in cards
        for signal in (card.get("risk_signals") or [])
        if str(signal).strip()
    ])
    positive_signals = _dedupe_texts([
        str(signal)
        for card in cards
        for signal in (card.get("positive_signals") or [])
        if str(signal).strip()
    ])
    claims = _dedupe_texts([
        str(card.get("claim") or "")
        for card in cards
        if str(card.get("claim") or "").strip()
    ])
    support_count = sum(max(int(card.get("support_count") or 1), 1) for card in cards)
    confidence_values = [_safe_float(card.get("confidence"), 0.5) for card in cards]
    average_confidence = sum(confidence_values) / max(len(confidence_values), 1)
    confidence = min(
        average_confidence + (0.03 if len(source_mix) > 1 else 0.0),
        ROUTE_EXPERIENCE_SUMMARY_CONFIDENCE_CAP,
    )
    if source == "wikivoyage":
        confidence = min(confidence, MAX_WIKIVOYAGE_ROUTE_CONFIDENCE)
    if source in {"system_memory", "generated_plan"}:
        confidence = min(confidence, MAX_GENERATED_ROUTE_CONFIDENCE)

    route_sequence = decision_point.get("route_sequence") if isinstance(decision_point.get("route_sequence"), list) else []
    route_pattern = " -> ".join(str(item) for item in route_sequence if str(item).strip())
    if not route_pattern:
        route_pattern = str(top_card.get("route_pattern") or "")

    summary = {
        "card_id": f"route_summary:{_stable_id('route_summary', {'source': source, 'cards': [card.get('card_id') for card in cards], 'decision_point': decision_point})}",
        "city": str(decision_point.get("city") or top_card.get("city") or ""),
        "scenario": str(decision_point.get("scenario") or top_card.get("scenario") or "route_sequence_check"),
        "route_pattern": route_pattern,
        "route_type": str(decision_point.get("route_type") or top_card.get("route_type") or "unknown"),
        "pace_tags": _dedupe_texts([
            *[str(item) for item in (decision_point.get("pace_tags") or [])],
            *[str(item) for card in cards for item in (card.get("pace_tags") or [])],
        ]),
        "weather_tags": _dedupe_texts([
            *[str(item) for item in (decision_point.get("weather_tags") or [])],
            *[str(item) for card in cards for item in (card.get("weather_tags") or [])],
        ]),
        "claim": _truncate_text(" ".join(claims), 420),
        "risk_signals": risk_signals[:8],
        "positive_signals": positive_signals[:8],
        "counterexample": next((card.get("counterexample") for card in cards if card.get("counterexample")), None),
        "source_quality": "route_experience_summary",
        "source": source,
        "source_mix": source_mix,
        "source_urls": source_urls,
        "support_count": support_count,
        "confidence": confidence,
        "raw_card_ids": [str(card.get("card_id")) for card in cards if card.get("card_id")],
    }
    return summary


def _render_decision_point_query(decision_point: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"city: {decision_point.get('city')}",
            f"scenario: {decision_point.get('scenario')}",
            f"route_type: {decision_point.get('route_type')}",
            f"route_sequence: {' -> '.join(decision_point.get('route_sequence') or [])}",
            f"weather_tags: {', '.join(decision_point.get('weather_tags') or [])}",
            f"pace_tags: {', '.join(decision_point.get('pace_tags') or [])}",
            f"reason: {decision_point.get('reason')}",
        ]
    )


def _render_route_card_content(card: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Route experience for {card.get('city')} [{card.get('scenario')}]",
            f"Pattern: {card.get('route_pattern')}",
            f"Route type: {card.get('route_type')}",
            f"Pace tags: {', '.join(card.get('pace_tags') or [])}",
            f"Weather tags: {', '.join(card.get('weather_tags') or [])}",
            f"Claim: {card.get('claim')}",
            f"Risks: {', '.join(card.get('risk_signals') or [])}",
            f"Signals: {', '.join(card.get('positive_signals') or [])}",
        ]
    )


def _stable_id(prefix: str, payload: Any) -> str:
    digest = hashlib.sha1(
        json.dumps({"prefix": prefix, "payload": payload}, ensure_ascii=False, sort_keys=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    return digest


def _route_pattern_from_content(content: str) -> str:
    for line in str(content or "").splitlines():
        if line.lower().startswith("pattern:"):
            return line.split(":", 1)[1].strip()
    return str(content or "").strip()[:80]


def _tag_overlap(left: Any, right: Any) -> float:
    left_set = {str(item).lower() for item in left or [] if str(item).strip()}
    right_set = {str(item).lower() for item in right or [] if str(item).strip()}
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def _route_sequence_match(route_pattern: Any, route_sequence: Any) -> float:
    pattern = str(route_pattern or "").lower()
    if not isinstance(route_sequence, list) or not route_sequence:
        return 0.0
    matches = 0
    for item in route_sequence:
        text = str(item or "").strip().lower()
        if text and text in pattern:
            matches += 1
    return matches / max(len(route_sequence), 1)


def _truncate_text(text: str, limit: int) -> str:
    stripped = str(text or "").strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3].rstrip() + "..."


def _list_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]


def _names_from_items(items: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for item in items:
        name = str(item.get("name") or item.get("activity_name") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _extract_day_route_sequence(day: dict[str, Any]) -> list[str]:
    timeline = _list_dicts(day.get("timeline"))
    timeline_names = [
        str(item.get("activity_name") or "").strip()
        for item in timeline
        if str(item.get("activity_type") or "").lower() not in {"meal", "breakfast", "lunch", "dinner"}
        and str(item.get("activity_name") or "").strip()
    ]
    if len(timeline_names) >= 2:
        return _dedupe_texts(timeline_names)
    return _names_from_items(_list_dicts(day.get("attractions")))


def _day_has_fixed_event(day: dict[str, Any]) -> bool:
    timeline = _list_dicts(day.get("timeline"))
    return any(
        "event" in str(item.get("activity_type") or "").lower()
        or "show" in str(item.get("activity_type") or "").lower()
        for item in timeline
    )


def _weather_tags_from_context(context: dict[str, Any]) -> list[str]:
    weather_items = context.get("weather")
    if isinstance(weather_items, dict):
        weather_items = [weather_items]
    if not isinstance(weather_items, list):
        return []
    tags: list[str] = []
    for item in weather_items:
        if not isinstance(item, dict):
            continue
        tags.extend(_weather_tags_from_text(" ".join(str(value) for value in item.values())))
    return _dedupe_texts(tags)


def _weather_tags_by_date(context: dict[str, Any]) -> dict[str, list[str]]:
    weather_items = context.get("weather")
    if isinstance(weather_items, dict):
        weather_items = [weather_items]
    if not isinstance(weather_items, list):
        return {}
    result: dict[str, list[str]] = {}
    for item in weather_items:
        if not isinstance(item, dict):
            continue
        date_key = str(item.get("date") or "")
        if date_key:
            result[date_key] = _weather_tags_from_text(" ".join(str(value) for value in item.values()))
    return result


def _weather_tags_for_day(day: dict[str, Any], evidence_facts: list[dict[str, Any]]) -> list[str]:
    date_key = str(day.get("date") or "")
    tags: list[str] = []
    for fact in evidence_facts:
        if fact.get("fact_type") != "weather_forecast":
            continue
        scope = fact.get("scope") if isinstance(fact.get("scope"), dict) else {}
        if date_key and scope.get("date") != date_key:
            continue
        tags.extend(_weather_tags_from_text(str(fact.get("claim") or "")))
    return _dedupe_texts(tags)


def _weather_tags_from_text(text: str) -> list[str]:
    lowered = text.lower()
    tags: list[str] = []
    if any(keyword in lowered for keyword in ["rain", "shower", "storm", "雨", "阵雨", "雷阵雨", "暴雨"]):
        tags.append("rain")
    if any(keyword in lowered for keyword in ["storm", "thunder", "雷", "暴雨"]):
        tags.append("storm")
    if any(keyword in lowered for keyword in ["sunny", "晴"]):
        tags.append("sunny")
    if any(keyword in lowered for keyword in ["cloud", "阴", "多云"]):
        tags.append("cloudy")
    return tags


def _pace_tags_from_request(request: TripRequest) -> list[str]:
    tags: list[str] = []
    free_text = str(getattr(request, "free_text_input", "") or "")
    max_walking_time = getattr(request, "max_walking_time", None)
    max_attractions = getattr(request, "max_attractions_per_day", None)
    if any(keyword in free_text for keyword in ["轻松", "慢", "少走路", "老人", "孩子", "亲子"]):
        tags.append("relaxed")
    if max_walking_time is not None and int(max_walking_time or 0) <= 20:
        tags.append("low_walking")
    if max_attractions is not None and int(max_attractions or 0) <= 2:
        tags.append("low_density")
    if not tags:
        tags.append("normal")
    return tags


def _has_rain_signal(weather_tags: list[str]) -> bool:
    return any(tag in {"rain", "storm"} for tag in weather_tags)


def _has_relaxed_pace_signal(pace_tags: list[str]) -> bool:
    return any(tag in {"relaxed", "low_walking", "low_density"} for tag in pace_tags)


def _infer_route_type(transportation: str | None) -> str:
    text = str(transportation or "").lower()
    if any(keyword in text for keyword in ["自驾", "开车", "驾车", "打车", "taxi", "car", "driving"]):
        return "driving"
    if any(keyword in text for keyword in ["公交", "地铁", "公共", "bus", "subway", "transit"]):
        return "transit"
    return "walking"


def _dedupe_decision_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for point in points:
        key = (
            point.get("scenario"),
            point.get("day_index"),
            tuple(point.get("route_sequence") or []),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(point)
    return result


def _dedupe_texts(items: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
