"""LangGraph state definitions for the trip planner."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from ..models.schemas import TripRequest


AllowedInfoToolName = Literal[
    "search_attractions_tool",
    "query_weather_tool",
    "search_hotels_tool",
    "search_restaurants_tool",
    "search_local_events_tool",
    "estimate_transit_time_tool",
]

InfoGatheringAction = Literal["call_tool", "continue", "submit_context"]


class SOPRequiredState(TypedDict):
    """Mandatory and optional checks derived from request and context."""

    weather_required: bool
    attractions_required: bool
    hotels_required: bool
    restaurants_required: bool
    transit_required: bool
    local_events_optional: bool


class SOPCompletedState(TypedDict):
    """Completion flags for required information gathering steps."""

    weather_done: bool
    attractions_done: bool
    hotels_done: bool
    restaurants_done: bool
    transit_done: bool


class TransitEvidence(TypedDict, total=False):
    """Transit evidence used to keep or drop same-day candidates."""

    origin_name: str
    destination_name: str
    duration_minutes: int
    decision: Literal["keep", "drop_candidate"]
    reason: str


class GatheredContextState(TypedDict):
    """Structured context collected before plan generation."""

    attractions: list[dict[str, Any]]
    weather: dict[str, Any] | list[dict[str, Any]] | None
    hotels: list[dict[str, Any]]
    restaurants: list[dict[str, Any]]
    local_events: list[dict[str, Any]]
    transit_evidence: list[TransitEvidence]


class EvidenceFactState(TypedDict, total=False):
    """Normalized evidence unit derived from tool results."""

    fact_id: str
    fact_type: Literal[
        "attraction_candidate",
        "weather_forecast",
        "hotel_candidate",
        "restaurant_candidate",
        "local_event_candidate",
        "transit_time",
        "route_experience",
    ]
    source_tool: AllowedInfoToolName | Literal["route_experience_retrieval"]
    source_type: Literal["tool", "route_experience"]
    source: str
    subject: str
    claim: str
    scope: dict[str, Any]
    data: dict[str, Any]
    confidence: float
    collected_at: str
    supports: list[str]
    warning: str | None


class InfoScoutToolWorkerResult(TypedDict, total=False):
    """One tool worker result emitted from a Send fan-out."""

    plan_id: int
    call_id: str
    stage_index: int
    tool_name: AllowedInfoToolName
    tool_result: ToolResult


class DecisionLedgerEntryState(TypedDict, total=False):
    """Structured audit trail entry explaining why the graph made a decision."""

    ledger_id: str
    decision_type: Literal[
        "actor_run_decision",
        "tool_call_decision",
        "candidate_filter_decision",
        "schedule_adjustment_decision",
        "route_experience_retrieval_decision",
    ]
    node: str
    action: str
    subject: str
    reason: str
    outcome: str
    affected_items: list[str]
    evidence_fact_ids: list[str]
    inputs: dict[str, Any]
    created_at: str


class ActorRunState(TypedDict, total=False):
    """Unified public trace unit emitted by each graph actor."""

    actor_run_id: str
    actor_name: str
    goal: str
    summary: str
    reason: str
    status: str
    decision: dict[str, Any]
    evidence_refs: list[str]
    confidence: float | None
    evaluation_mode: str | None
    next_actor_hint: str | None
    current_step: str | None
    created_at: str


class RouteExperienceCardState(TypedDict, total=False):
    """Route-level experience card retrieved from long-term memory."""

    card_id: str
    city: str
    scenario: str
    route_pattern: str
    route_type: str
    pace_tags: list[str]
    weather_tags: list[str]
    claim: str
    risk_signals: list[str]
    positive_signals: list[str]
    counterexample: str | None
    source_quality: str
    support_count: int
    confidence: float


class RouteDecisionPointState(TypedDict, total=False):
    """Rule-generated decision point for route experience JIT retrieval."""

    scenario: str
    city: str
    day_index: int | None
    route_sequence: list[str]
    weather_tags: list[str]
    pace_tags: list[str]
    route_type: str
    reason: str
    generated_by: Literal["rules"]


class WorkingContextState(TypedDict, total=False):
    """Current trip constraints, collected facts, and graph decision state."""

    trip: dict[str, Any]
    constraints: dict[str, Any]
    memory_context: dict[str, Any]
    travel_intent: dict[str, Any]
    travel_orchestration: dict[str, Any]
    info_scout: dict[str, Any]
    route_strategy: dict[str, Any]
    scheduler: dict[str, Any]
    quality_report: dict[str, Any]
    actor_runs: list[ActorRunState]
    confirmed_plan: dict[str, Any] | None
    accepted_feedbacks: list[str]
    collection_status: dict[str, Any]
    gathered_context: GatheredContextState
    evidence_facts: list[EvidenceFactState]
    route_decision_points: list[RouteDecisionPointState]
    route_experience_cards: list[RouteExperienceCardState]
    decision_state: dict[str, Any]
    decision_ledger: list[DecisionLedgerEntryState]
    decision_log: list[dict[str, Any]]
    warnings: list[str]


class ToolCallRecord(TypedDict, total=False):
    """Normalized tool invocation log for the info-gathering loop."""

    tool_name: AllowedInfoToolName
    tool_input: dict[str, Any]
    success: bool
    reason: str
    summary: str
    result_count: int
    warning: str


class ToolResult(TypedDict, total=False):
    """Unified graph-level tool result passed from executor nodes to merge."""

    tool_name: AllowedInfoToolName
    tool_input: dict[str, Any]
    success: bool
    reason: str
    text: str
    items: list[dict[str, Any]]
    warning: str | None
    meta: dict[str, Any]


class ChecklistUpdate(TypedDict):
    """Agent-reported SOP progress after the current decision."""

    weather_done: bool
    attractions_done: bool
    hotels_done: bool
    restaurants_done: bool
    transit_done: bool


class InfoGatheringAgentOutput(TypedDict):
    """Structured output contract for the info-gathering agent node."""

    action: InfoGatheringAction
    tool_name: AllowedInfoToolName | None
    tool_input: dict[str, Any]
    reasoning_summary: str
    ready_for_planning: bool
    checklist_update: ChecklistUpdate


class TripPlannerState(TypedDict, total=False):
    """Full runtime state for the trip-planning LangGraph."""

    # Request/input context
    request: TripRequest
    inferred_preferences: str | None
    memory_summary: str
    memory_candidates: list[dict[str, Any]]
    memory_context: dict[str, Any]
    travel_intent: dict[str, Any]
    travel_orchestration: dict[str, Any]
    info_scout_plan: dict[str, Any]
    info_scout_plan_id: int
    info_scout_stage_index: int
    info_scout_worker_call: dict[str, Any] | None
    info_scout_worker_results: Annotated[list[InfoScoutToolWorkerResult], operator.add]
    info_scout_processed_call_ids: list[str]
    route_strategy: dict[str, Any]
    scheduled_plan: dict[str, Any] | None
    rhythm_assessments: list[dict[str, Any]]
    quality_report: dict[str, Any]
    actor_runs: list[ActorRunState]
    actor_timing: dict[str, Any]
    quality_attempts: int
    base_constraints: dict[str, Any]

    # Legacy collection fields kept for compatibility during migration
    attractions_data: str | None
    weather_data: str | None
    hotel_data: str | None

    # Info-gathering subgraph runtime fields
    sop_required: SOPRequiredState
    sop_completed: SOPCompletedState
    gathered_context: GatheredContextState
    evidence_facts: list[EvidenceFactState]
    route_decision_points: list[RouteDecisionPointState]
    route_experience_cards: list[RouteExperienceCardState]
    decision_ledger: list[DecisionLedgerEntryState]
    decision_log: list[dict[str, Any]]
    warnings: list[str]
    working_context: WorkingContextState
    context_summary: str
    last_tool_result: ToolResult | None
    tool_call_history: list[ToolCallRecord]
    candidate_filter_notes: list[str]
    agent_output: InfoGatheringAgentOutput | None
    ready_for_planning: bool
    loop_count: int
    max_loops: int
    router_warning: str | None
    forced_exit: bool
    force_exit_reason: str | None

    # Downstream planning / verification fields
    final_plan_raw: str | None
    final_plan: dict[str, Any] | None
    violations: list[dict[str, Any]] | None
    verify_count: int
    parse_retry_count: int
    schedule_applied: bool
    schedule_retry_count: int
    schedule_notes: list[str]
    days_to_reschedule: list[int] | None

    # Flow control
    current_step: str
    error: str | None
