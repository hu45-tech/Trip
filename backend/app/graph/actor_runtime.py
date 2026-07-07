"""Actor run and decision ledger helpers for the graph runtime."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
from time import perf_counter
from typing import Any, Callable

import hashlib
import json

from ..config import build_langchain_run_config, is_langsmith_tracing_enabled


def _safe_len(value: Any) -> int:
    try:
        return len(value or [])
    except TypeError:
        return 0


def _actor_state_trace_summary(state: dict[str, Any]) -> dict[str, Any]:
    request = state.get("request")
    working_context = state.get("working_context") if isinstance(state.get("working_context"), dict) else {}
    return {
        "current_step": state.get("current_step"),
        "city": getattr(request, "city", None),
        "travel_days": getattr(request, "travel_days", None),
        "quality_attempts": state.get("quality_attempts"),
        "evidence_count": _safe_len(state.get("evidence_facts")),
        "route_experience_cards": _safe_len(state.get("route_experience_cards")),
        "actor_runs": _safe_len(state.get("actor_runs")),
        "working_context_keys": sorted(str(key) for key in working_context.keys())[:20],
    }


def _actor_output_trace_summary(output: Any) -> dict[str, Any]:
    if not isinstance(output, dict):
        return {"output_type": type(output).__name__}
    return {
        "current_step": output.get("current_step"),
        "keys": sorted(str(key) for key in output.keys())[:30],
        "has_working_context": isinstance(output.get("working_context"), dict),
        "has_route_strategy": isinstance(output.get("route_strategy"), dict),
        "has_quality_report": isinstance(output.get("quality_report"), dict),
    }


def _invoke_actor_with_langsmith_trace(
    actor_name: str,
    node_func: Callable[[dict[str, Any]], dict[str, Any]],
    state: dict[str, Any],
) -> dict[str, Any]:
    if not is_langsmith_tracing_enabled():
        return node_func(state)
    try:
        from langsmith import traceable
    except Exception as exc:
        print(f"[LANGSMITH] actor tracing unavailable for {actor_name}: {exc}", flush=True)
        return node_func(state)

    config = build_langchain_run_config(
        f"Actor: {actor_name}",
        extra_metadata={
            "actor_name": actor_name,
            "current_step": state.get("current_step"),
            "quality_attempts": state.get("quality_attempts"),
        },
    )

    def run_actor(trace_state: dict[str, Any]) -> dict[str, Any]:
        return node_func(trace_state)

    traced = traceable(
        name=config["run_name"],
        run_type="chain",
        tags=config["tags"],
        metadata=config["metadata"],
        process_inputs=lambda _inputs: {"state": _actor_state_trace_summary(state)},
        process_outputs=_actor_output_trace_summary,
    )(run_actor)
    return traced(state)


def _start_actor_timer(actor_name: str) -> float:
    """Start an actor timer and print the actor-level start marker."""
    started_at = perf_counter()
    print(f"[ACTOR][TIMING] actor={actor_name} start", flush=True)
    return started_at


def _actor_elapsed_ms(started_at: Any) -> float | None:
    try:
        return (perf_counter() - float(started_at)) * 1000
    except (TypeError, ValueError):
        return None


def _print_actor_timing_done(
    actor_name: str,
    started_at: Any,
    *,
    status: str = "done",
    current_step: str | None = None,
    extra: str = "",
) -> None:
    elapsed_ms = _actor_elapsed_ms(started_at)
    if elapsed_ms is None:
        print(f"[ACTOR][TIMING] actor={actor_name} {status} elapsed_ms=unknown", flush=True)
        return
    step_text = f" current_step={current_step}" if current_step else ""
    extra_text = f" {extra.strip()}" if extra.strip() else ""
    print(
        f"[ACTOR][TIMING] actor={actor_name} {status} elapsed_ms={elapsed_ms:.1f}{step_text}{extra_text}",
        flush=True,
    )


def timed_actor_node(actor_name: str):
    """Wrap a single-node actor and print actor-level elapsed time."""

    def decorator(node_func: Callable[[dict[str, Any]], dict[str, Any]]):
        @wraps(node_func)
        def wrapped(state: dict[str, Any]) -> dict[str, Any]:
            started_at = _start_actor_timer(actor_name)
            try:
                result = _invoke_actor_with_langsmith_trace(actor_name, node_func, state)
                current_step = result.get("current_step") if isinstance(result, dict) else None
                _print_actor_timing_done(actor_name, started_at, current_step=current_step)
                return result
            except Exception as exc:
                elapsed_ms = _actor_elapsed_ms(started_at)
                elapsed_text = f"{elapsed_ms:.1f}" if elapsed_ms is not None else "unknown"
                print(
                    f"[ACTOR][TIMING] actor={actor_name} failed elapsed_ms={elapsed_text} error={exc}",
                    flush=True,
                )
                raise

        return wrapped

    return decorator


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
