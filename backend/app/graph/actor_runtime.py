"""Actor run and decision ledger helpers for the graph runtime."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import hashlib
import json


def _copy_decision_ledger(state: dict[str, Any]) -> list[dict[str, Any]]:
    ledger = state.get("decision_ledger")
    if ledger is None:
        ledger = (state.get("working_context") or {}).get("decision_ledger") or []
    return [dict(item) for item in ledger if isinstance(item, dict)]


def _copy_actor_runs(state: dict[str, Any]) -> list[dict[str, Any]]:
    runs = state.get("actor_runs")
    if runs is None:
        runs = (state.get("working_context") or {}).get("actor_runs") or []
    return [dict(item) for item in runs if isinstance(item, dict)]


def _clamp_optional_confidence(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(min(1.0, max(0.0, float(value))), 3)
    except (TypeError, ValueError):
        return None


def _new_actor_run(
    *,
    actor_name: str,
    goal: str,
    summary: str,
    reason: str,
    status: str = "completed",
    decision: dict[str, Any] | None = None,
    evidence_refs: list[str] | None = None,
    confidence: Any = None,
    evaluation_mode: str | None = None,
    next_actor_hint: str | None = None,
    current_step: str | None = None,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    refs = [str(item) for item in list(evidence_refs or []) if str(item).strip()]
    payload = {
        "actor_name": actor_name,
        "goal": goal,
        "summary": summary,
        "reason": reason,
        "status": status,
        "decision": dict(decision or {}),
        "evidence_refs": refs[:40],
        "confidence": _clamp_optional_confidence(confidence),
        "evaluation_mode": evaluation_mode,
        "next_actor_hint": next_actor_hint,
        "current_step": current_step,
        "created_at": created_at,
    }
    digest = hashlib.sha1(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    return {"actor_run_id": f"actor-run:{digest}", **payload}


def _append_actor_runs(state: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    actor_runs = _copy_actor_runs(state)
    actor_runs.extend(dict(run) for run in runs if isinstance(run, dict))
    return actor_runs[-50:]


def _new_decision_ledger_entry(
    *,
    decision_type: str,
    node: str,
    action: str,
    subject: str,
    reason: str,
    outcome: str,
    affected_items: list[str] | None = None,
    evidence_fact_ids: list[str] | None = None,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    payload = {
        "decision_type": decision_type,
        "node": node,
        "action": action,
        "subject": subject,
        "reason": reason,
        "outcome": outcome,
        "affected_items": list(affected_items or []),
        "evidence_fact_ids": list(evidence_fact_ids or []),
        "inputs": dict(inputs or {}),
        "created_at": created_at,
    }
    digest = hashlib.sha1(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    return {"ledger_id": f"decision:{digest}", **payload}


def _actor_run_to_decision_ledger_entry(actor_run: dict[str, Any]) -> dict[str, Any]:
    actor_name = str(actor_run.get("actor_name") or "Actor")
    decision = actor_run.get("decision") if isinstance(actor_run.get("decision"), dict) else {}
    next_actor = actor_run.get("next_actor_hint")
    action = str(decision.get("action") or decision.get("next_agent") or actor_run.get("status") or "completed")
    affected_items = [str(next_actor)] if next_actor else []
    return _new_decision_ledger_entry(
        decision_type="actor_run_decision",
        node=actor_name,
        action=action,
        subject=actor_name,
        reason=str(actor_run.get("reason") or ""),
        outcome=str(actor_run.get("summary") or ""),
        affected_items=affected_items,
        evidence_fact_ids=[str(item) for item in list(actor_run.get("evidence_refs") or [])],
        inputs={
            "actor_run_id": actor_run.get("actor_run_id"),
            "goal": actor_run.get("goal"),
            "decision": decision,
            "confidence": actor_run.get("confidence"),
            "evaluation_mode": actor_run.get("evaluation_mode"),
            "next_actor_hint": next_actor,
        },
    )


def _append_decision_ledger(
    state: dict[str, Any],
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ledger = _copy_decision_ledger(state)
    ledger.extend(dict(entry) for entry in entries if isinstance(entry, dict))
    return ledger[-100:]
