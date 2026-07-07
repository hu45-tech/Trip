from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Dict, Literal

from ...graph.state import TripPlannerState
from ...graph.actor_runtime import _new_actor_run, timed_actor_node
from ...graph.contracts import (
    QualityIssue,
    QualityReport,
    RepairAction,
)
from ...graph.nodes import (
    _attach_actor_run,
    _copy_evidence_facts,
    _copy_quality_report,
    _dedupe_text_list,
    _is_no_hotel_accommodation,
    _normalize_location,
    _normalize_lookup_key,
    _normalize_plan_days,
    _rebuild_budget,
    _safe_float_or_none,
    _safe_int_value,
    verify_plan_node,
)

def _quality_issues_from_violations(violations: list[dict[str, Any]]) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for index, violation in enumerate(violations):
        severity = str(violation.get("severity") or "medium")
        if severity not in {"critical", "high", "medium", "low"}:
            severity = "medium"
        issues.append(
            QualityIssue(
                issue_id=f"verify:{index}:{violation.get('type') or 'issue'}",
                severity=severity,  # type: ignore[arg-type]
                dimension=str(violation.get("type") or "structure"),
                message=str(violation.get("message") or "Plan verification issue."),
                day_index=violation.get("day_index") if isinstance(violation.get("day_index"), int) else None,
                fixable=bool(violation.get("fixable", True)),
            )
        )
    return issues


def _quality_issues_from_judge(judge_result: Any) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for index, issue in enumerate(getattr(judge_result, "issues", []) or []):
        raw_severity = str(getattr(issue, "severity", "medium") or "medium").lower()
        severity = raw_severity if raw_severity in {"critical", "high", "medium", "low"} else "medium"
        issues.append(
            QualityIssue(
                issue_id=f"judge:{index}:{getattr(issue, 'dimension_key', 'judge')}",
                severity=severity,  # type: ignore[arg-type]
                dimension=str(getattr(issue, "dimension_key", "judge")),
                message=str(getattr(issue, "evidence", "") or getattr(issue, "suggestion", "") or "Judge issue."),
                day_index=None,
                fixable=severity in {"critical", "high", "medium"},
            )
        )
    return issues


def _repair_attraction_from_source(source: dict[str, Any], request: Any, *, source_fact_id: str = "") -> dict[str, Any] | None:
    name = str(source.get("name") or source.get("subject") or "").strip()
    if not name:
        return None
    return {
        "name": name,
        "address": str(source.get("address") or request.city),
        "location": _normalize_location(source.get("location")),
        "visit_duration": _safe_int_value(source.get("visit_duration"), 90),
        "description": str(source.get("description") or source.get("claim") or name),
        "category": str(source.get("category") or source.get("type") or "景点"),
        "rating": _safe_float_or_none(source.get("rating")),
        "photos": source.get("photos") if isinstance(source.get("photos"), list) else [],
        "poi_id": str(source.get("poi_id") or source.get("id") or source_fact_id),
        "ticket_price": _safe_int_value(source.get("ticket_price"), 0),
        "source_fact_id": source_fact_id or None,
    }


def _repair_hotel_from_source(source: dict[str, Any], request: Any) -> dict[str, Any] | None:
    name = str(source.get("name") or source.get("subject") or "").strip()
    if not name:
        return None
    return {
        "name": name,
        "address": str(source.get("address") or request.city),
        "location": _normalize_location(source.get("location")) if source.get("location") else None,
        "price_range": str(source.get("price_range") or ""),
        "rating": str(source.get("rating") or ""),
        "distance": str(source.get("distance") or ""),
        "type": str(source.get("type") or request.accommodation),
        "estimated_cost": _safe_int_value(source.get("estimated_cost"), 0),
    }


def _real_repair_attraction_candidates(state: TripPlannerState) -> list[dict[str, Any]]:
    request = state["request"]
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fact in _copy_evidence_facts(state):
        if fact.get("fact_type") != "attraction_candidate":
            continue
        data = fact.get("data") if isinstance(fact.get("data"), dict) else {}
        source = {**data, "subject": fact.get("subject"), "claim": fact.get("claim")}
        attraction = _repair_attraction_from_source(source, request, source_fact_id=str(fact.get("fact_id") or ""))
        key = _normalize_lookup_key((attraction or {}).get("poi_id") or (attraction or {}).get("name"))
        if attraction and key and key not in seen:
            seen.add(key)
            candidates.append(attraction)
    for item in (state.get("gathered_context") or {}).get("attractions") or []:
        if not isinstance(item, dict):
            continue
        attraction = _repair_attraction_from_source(item, request)
        key = _normalize_lookup_key((attraction or {}).get("poi_id") or (attraction or {}).get("name"))
        if attraction and key and key not in seen:
            seen.add(key)
            candidates.append(attraction)
    return candidates


def _real_repair_hotel_candidates(state: TripPlannerState) -> list[dict[str, Any]]:
    request = state["request"]
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fact in _copy_evidence_facts(state):
        if fact.get("fact_type") != "hotel_candidate":
            continue
        data = fact.get("data") if isinstance(fact.get("data"), dict) else {}
        hotel = _repair_hotel_from_source({**data, "subject": fact.get("subject")}, request)
        key = _normalize_lookup_key((hotel or {}).get("name"))
        if hotel and key and key not in seen:
            seen.add(key)
            candidates.append(hotel)
    for item in (state.get("gathered_context") or {}).get("hotels") or []:
        if not isinstance(item, dict):
            continue
        hotel = _repair_hotel_from_source(item, request)
        key = _normalize_lookup_key((hotel or {}).get("name"))
        if hotel and key and key not in seen:
            seen.add(key)
            candidates.append(hotel)
    return candidates


def _real_repair_meal_candidates(state: TripPlannerState) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for fact in _copy_evidence_facts(state):
        if fact.get("fact_type") != "restaurant_candidate":
            continue
        data = fact.get("data") if isinstance(fact.get("data"), dict) else {}
        if not data.get("name"):
            continue
        candidates.append({**data, "source_fact_ids": [str(fact.get("fact_id"))] if fact.get("fact_id") else []})
    return candidates


def _default_repair_meals(party_size: int = 1) -> list[dict[str, Any]]:
    party_size = max(1, int(party_size or 1))
    return [
        {"type": "breakfast", "name": "\u9644\u8fd1\u65e9\u9910\uff08\u5f85\u786e\u8ba4\uff09", "description": "No verified restaurant POI available.", "estimated_cost": 35 * party_size, "per_person_cost": 35, "party_size": party_size, "evidence_status": "estimate_only"},
        {"type": "lunch", "name": "\u9644\u8fd1\u5348\u9910\uff08\u5f85\u786e\u8ba4\uff09", "description": "No verified restaurant POI available.", "estimated_cost": 65 * party_size, "per_person_cost": 65, "party_size": party_size, "evidence_status": "estimate_only"},
        {"type": "dinner", "name": "\u9644\u8fd1\u665a\u9910\uff08\u5f85\u786e\u8ba4\uff09", "description": "No verified restaurant POI available.", "estimated_cost": 80 * party_size, "per_person_cost": 80, "party_size": party_size, "evidence_status": "estimate_only"},
    ]


def _build_repair_day_from_real_context(
    state: TripPlannerState,
    day_index: int,
    existing_day: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    request = state["request"]
    base_date = datetime.strptime(request.start_date, "%Y-%m-%d") + timedelta(days=day_index)
    changed_fields: list[str] = []
    repaired_day = dict(existing_day) if isinstance(existing_day, dict) else {}
    repaired_day["date"] = str(repaired_day.get("date") or base_date.strftime("%Y-%m-%d"))
    repaired_day["day_index"] = day_index
    repaired_day["description"] = str(repaired_day.get("description") or f"Day {day_index + 1} repaired from verified evidence")
    repaired_day["transportation"] = str(repaired_day.get("transportation") or request.transportation)
    repaired_day["accommodation"] = str(repaired_day.get("accommodation") or request.accommodation)

    existing_attractions = [item for item in repaired_day.get("attractions") or [] if isinstance(item, dict) and item.get("name")]
    if existing_attractions:
        max_attractions = max(1, int(getattr(request, "max_attractions_per_day", 4) or 4))
        repaired_day["attractions"] = existing_attractions[:max_attractions]
        if len(existing_attractions) > max_attractions:
            changed_fields.append("days.attractions")
    else:
        candidates = _real_repair_attraction_candidates(state)
        if not candidates:
            return None, []
        start = (day_index * 2) % max(1, len(candidates))
        repaired_day["attractions"] = [dict(item) for item in (candidates[start:start + 2] or candidates[:2])]
        changed_fields.append("days.attractions")

    existing_meals = [item for item in repaired_day.get("meals") or [] if isinstance(item, dict) and item.get("name")]
    if existing_meals:
        repaired_day["meals"] = existing_meals
    else:
        party_size = max(1, int(getattr(request, "party_size", 1) or 1))
        restaurants = _real_repair_meal_candidates(state)
        if restaurants:
            repaired_day["meals"] = []
            for offset, meal_type in enumerate(("breakfast", "lunch", "dinner")):
                restaurant = restaurants[(day_index * 3 + offset) % len(restaurants)]
                per_person = int(restaurant.get("per_person_estimate") or 60)
                repaired_day["meals"].append(
                    {
                        "type": meal_type,
                        "name": restaurant["name"],
                        "address": restaurant.get("address"),
                        "location": restaurant.get("location"),
                        "description": "Selected from verified AMap restaurant evidence; price is estimated.",
                        "estimated_cost": per_person * party_size,
                        "per_person_cost": per_person,
                        "party_size": party_size,
                        "source_fact_ids": list(restaurant.get("source_fact_ids") or []),
                        "evidence_status": "verified",
                    }
                )
        else:
            repaired_day["meals"] = _default_repair_meals(party_size)
        changed_fields.append("days.meals")

    if _is_no_hotel_accommodation(request.accommodation):
        if repaired_day.get("hotel") is not None:
            changed_fields.append("days.hotel")
        repaired_day["hotel"] = None
    elif not isinstance(repaired_day.get("hotel"), dict):
        hotels = _real_repair_hotel_candidates(state)
        if hotels:
            repaired_day["hotel"] = hotels[min(day_index, len(hotels) - 1)]
            changed_fields.append("days.hotel")

    if "timeline" in repaired_day:
        repaired_day.pop("timeline", None)
        changed_fields.append("days.timeline")
    return repaired_day, _dedupe_text_list(changed_fields)


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _guard_quality_repair_diff(
    original: dict[str, Any],
    repaired: dict[str, Any],
    actions: list[RepairAction],
    needs_reschedule: bool,
) -> tuple[dict[str, Any] | None, list[RepairAction], bool]:
    original_days = original.get("days") if isinstance(original.get("days"), list) else []
    repaired_days = repaired.get("days") if isinstance(repaired.get("days"), list) else []
    patched_indexes = {
        action.day_index
        for action in actions
        if action.action == "patch_day" and isinstance(action.day_index, int)
    }
    full_day_normalize = any(action.action == "patch_day" and action.day_index is None for action in actions)

    if not full_day_normalize:
        for index in range(min(len(original_days), len(repaired_days))):
            if index not in patched_indexes and _stable_json(original_days[index]) != _stable_json(repaired_days[index]):
                return None, [
                    *actions,
                    RepairAction(
                        action="no_action",
                        day_index=index,
                        reason="Quality repair diff guard rejected changes outside the failed day.",
                        changed_fields=["days"],
                    ),
                ], False

    guarded_needs_reschedule = needs_reschedule or len(original_days) != len(repaired_days)
    for index in patched_indexes:
        old_day = original_days[index] if 0 <= index < len(original_days) and isinstance(original_days[index], dict) else {}
        new_day = repaired_days[index] if 0 <= index < len(repaired_days) and isinstance(repaired_days[index], dict) else {}
        old_timeline = old_day.get("timeline")
        new_timeline = new_day.get("timeline")
        if "timeline" in new_day and _stable_json(old_timeline) != _stable_json(new_timeline):
            return None, [
                *actions,
                RepairAction(
                    action="no_action",
                    day_index=index,
                    reason="Quality repair diff guard rejected direct timeline edits.",
                    changed_fields=["days.timeline"],
                ),
            ], False
        if "timeline" in old_day and "timeline" not in new_day:
            guarded_needs_reschedule = True
        for field in ("attractions", "meals", "hotel"):
            if _stable_json(old_day.get(field)) != _stable_json(new_day.get(field)):
                guarded_needs_reschedule = True
    return repaired, actions, guarded_needs_reschedule


def _repair_plan_within_quality_boundary(
    state: TripPlannerState,
    issues: list[QualityIssue],
) -> tuple[dict[str, Any] | None, list[RepairAction], bool]:
    final_plan = state.get("final_plan")
    request = state["request"]
    if not isinstance(final_plan, dict):
        return None, [RepairAction(action="no_action", reason="final_plan is not structured.")], False

    fixable = [issue for issue in issues if issue.severity in {"critical", "high"} and issue.fixable]
    if not fixable:
        return None, [RepairAction(action="no_action", reason="No critical/high fixable issue.")], False

    repaired = json.loads(json.dumps(final_plan, ensure_ascii=False))
    actions: list[RepairAction] = []
    needs_reschedule = False
    days = repaired.get("days")
    if not isinstance(days, list):
        days = []
        repaired["days"] = days
    patched_real_day = False
    day_indexes = sorted(
        {
            issue.day_index
            for issue in fixable
            if isinstance(issue.day_index, int) and 0 <= issue.day_index < request.travel_days
        }
    )
    if not day_indexes:
        if not isinstance(days, list) or len(days) != request.travel_days:
            while len(days) < request.travel_days:
                days.append({})
            if len(days) > request.travel_days:
                del days[request.travel_days:]
            day_indexes = list(range(request.travel_days))
            actions.append(
                RepairAction(
                    action="patch_day",
                    day_index=None,
                    reason="Normalized missing or mismatched days within requested travel_days.",
                    changed_fields=["days"],
                )
            )
            needs_reschedule = True

    for day_index in day_indexes[: request.travel_days]:
        if not isinstance(days, list) or day_index >= len(days):
            continue
        patched_day, changed_fields = _build_repair_day_from_real_context(
            state,
            day_index,
            days[day_index] if isinstance(days[day_index], dict) else {},
        )
        if patched_day is None:
            actions.append(
                RepairAction(
                    action="no_action",
                    day_index=day_index,
                    reason="No real attraction evidence available for bounded local repair.",
                    changed_fields=[],
                )
            )
            continue
        days[day_index] = patched_day
        patched_real_day = True
        actions.append(
            RepairAction(
                action="patch_day",
                day_index=day_index,
                reason="Patched only the failed day using real evidence or existing valid day content.",
                changed_fields=changed_fields or ["days"],
            )
        )
        if any(field in changed_fields for field in {"days.attractions", "days.meals", "days.hotel", "days.timeline"}):
            needs_reschedule = True

    if not patched_real_day:
        return None, actions or [RepairAction(action="no_action", reason="No repairable day could be patched from real evidence.")], False

    guarded_repaired, actions, needs_reschedule = _guard_quality_repair_diff(
        final_plan,
        repaired,
        actions,
        needs_reschedule,
    )
    if guarded_repaired is None:
        return None, actions, False
    repaired = guarded_repaired

    while len(days) < request.travel_days:
        days.append({})
    if len(days) > request.travel_days:
        del days[request.travel_days:]
    _normalize_plan_days(repaired, request, (state.get("gathered_context") or {}).get("attractions"))
    _rebuild_budget(repaired, request)
    if not actions:
        actions.append(RepairAction(action="fill_missing_field", reason="Rebuilt budget fields.", changed_fields=["budget"]))
    return repaired, actions, needs_reschedule


@timed_actor_node("Quality Critic")
def quality_critic_agent_node(state: TripPlannerState) -> Dict[str, Any]:
    print("[GRAPH] running Quality Critic Agent...")
    attempt_count = int(state.get("quality_attempts", 0) or 0)
    verify_result = verify_plan_node(state)
    verification_violations = list(verify_result.get("violations") or [])
    issues = _quality_issues_from_violations(verification_violations)
    scores: dict[str, float] = {}
    overall_score = 0.0
    evaluation_mode: Literal["llm", "heuristic", "mixed"] = "heuristic"

    final_plan = state.get("final_plan") if isinstance(state.get("final_plan"), dict) else {}
    try:
        from ...services.judge import JudgeOptions, judge_trip_plan

        judge_result = judge_trip_plan(
            request_payload=state["request"].model_dump(mode="json"),
            plan_payload=final_plan,
            options=JudgeOptions(),
        )
        scores = judge_result.scores.model_dump()
        overall_score = float(judge_result.overall_score)
        evaluation_mode = "mixed" if judge_result.evaluation_mode == "llm" else "heuristic"
        issues.extend(_quality_issues_from_judge(judge_result))
    except Exception as exc:
        print(f"[GRAPH] Quality judge failed, using verification-only score: {exc}")
        scores = {
            "schedule_quality": 6.0 if state.get("schedule_applied") else 3.0,
            "budget_match": 6.0,
            "attraction_diversity": 6.0,
            "completeness": 8.0 if not verification_violations else 4.0,
            "requirement_fit": 6.0,
        }
        overall_score = round(sum(scores.values()) / len(scores), 2)

    repaired_plan = None
    repair_actions: list[RepairAction] = []
    needs_reschedule = False
    if attempt_count == 0:
        repaired_plan, repair_actions, needs_reschedule = _repair_plan_within_quality_boundary(state, issues)
    else:
        repair_actions = [RepairAction(action="no_action", reason="Quality auto-repair already attempted.")]

    unresolved_important = [
        issue
        for issue in issues
        if issue.severity in {"critical", "high"} and not (repaired_plan is not None and issue.fixable)
    ]
    passed = overall_score >= 7.0 and not unresolved_important and not needs_reschedule
    report = QualityReport(
        overall_score=overall_score,
        scores=scores,
        passed=passed,
        issues=issues,
        repair_actions=repair_actions,
        repaired_plan=repaired_plan,
        needs_reschedule=needs_reschedule,
        evaluation_mode=evaluation_mode,
        attempt_count=attempt_count + 1,
    )
    result: dict[str, Any] = {
        "quality_report": report.model_dump(mode="json"),
        "quality_attempts": attempt_count + 1,
        "violations": verification_violations or None,
        "verify_count": int(state.get("verify_count", 0) or 0) + 1,
        "current_step": "quality_critiqued",
    }
    if repaired_plan is not None:
        result["final_plan"] = repaired_plan
        result["final_plan_raw"] = json.dumps(repaired_plan, ensure_ascii=False)
        result["days_to_reschedule"] = sorted(
            {action.day_index for action in repair_actions if isinstance(action.day_index, int)}
        ) or None
    actor_run = _new_actor_run(
        actor_name="Quality Critic",
        goal="Score the scheduled plan and apply one bounded local repair when useful.",
        summary=f"score {overall_score}/10; passed={passed}; needs_reschedule={needs_reschedule}",
        reason="Checked structure, judged trip quality, and stayed within the local repair boundary.",
        status="passed" if passed else "needs_attention",
        decision={
            "action": "score_and_repair",
            "overall_score": overall_score,
            "passed": passed,
            "needs_reschedule": needs_reschedule,
            "issue_count": len(issues),
            "repair_actions": [action.model_dump(mode="json") for action in repair_actions],
        },
        confidence=0.8 if evaluation_mode in {"llm", "mixed"} else 0.62,
        evaluation_mode=evaluation_mode,
        next_actor_hint="hybrid_scheduler" if needs_reschedule and attempt_count + 1 < 2 else None,
        current_step="quality_critiqued",
    )
    _attach_actor_run(
        state,
        result,
        actor_run,
        decision_event={
            "kind": "quality_critiqued",
            "agent_name": "Quality Critic",
            "overall_score": overall_score,
            "passed": passed,
            "needs_reschedule": needs_reschedule,
            "issue_count": len(issues),
        },
    )
    return result


def quality_critic_router(state: TripPlannerState) -> str:
    report = _copy_quality_report(state)
    if report.get("passed") is True:
        return "END"
    if report.get("needs_reschedule") and int(state.get("quality_attempts", 0) or 0) < 2:
        return "hybrid_scheduler_agent"
    return "END"
