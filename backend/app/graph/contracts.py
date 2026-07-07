"""Shared graph contracts for actor inputs and outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


INFO_GATHERING_TOOL_NAMES = {
    "search_attractions_tool",
    "query_weather_tool",
    "search_hotels_tool",
    "search_restaurants_tool",
    "search_local_events_tool",
    "estimate_transit_time_tool",
}

REQUIRED_INFO_TOOL_BY_FLAG = {
    "attractions_required": ("attractions_done", "search_attractions_tool"),
    "weather_required": ("weather_done", "query_weather_tool"),
    "hotels_required": ("hotels_done", "search_hotels_tool"),
    "restaurants_required": ("restaurants_done", "search_restaurants_tool"),
    "transit_required": ("transit_done", "estimate_transit_time_tool"),
}


class InfoGatheringDecision(BaseModel):
    """LLM-produced decision for the info-gathering agent."""

    model_config = ConfigDict(extra="ignore")

    action: Literal["call_tool", "continue", "submit_context"]
    tool_name: str | None = None
    reasoning_summary: str = Field(default="")
    ready_for_planning: bool = False

    @field_validator("tool_name")
    @classmethod
    def normalize_tool_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = str(value).strip()
        if not value or value.lower() == "null":
            return None
        return value


class InfoScoutToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool_name: Literal[
        "search_attractions_tool",
        "query_weather_tool",
        "search_hotels_tool",
        "search_restaurants_tool",
        "search_local_events_tool",
        "estimate_transit_time_tool",
    ]
    tool_input: dict[str, Any] = Field(default_factory=dict)
    purpose: str = ""


class InfoScoutStage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    stage_id: str
    parallel_calls: list[InfoScoutToolCall] = Field(default_factory=list)
    depends_on_evidence: list[str] = Field(default_factory=list)


class InfoScoutPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    stages: list[InfoScoutStage] = Field(default_factory=list)
    reason: str = ""
    ready_after_execution: bool = False


class TravelIntentProfile(BaseModel):
    """Derived request intent shared by actors through Working Context."""

    model_config = ConfigDict(extra="ignore")

    party_type: Literal["solo", "couple", "family", "elderly", "friends", "unknown"] = "unknown"
    party_size: int = Field(default=1, ge=1, le=20)
    budget_posture: Literal["tight", "balanced", "comfortable", "premium", "unknown"] = "unknown"
    pace: Literal["light", "balanced", "full"] = "balanced"
    hotel_quality_floor: Literal[
        "none",
        "hostel_ok",
        "economy",
        "comfort",
        "family_friendly_comfort",
        "premium",
    ] = "economy"
    rhythm_preference: Literal["early_rest", "light_evening", "active_evening"] = "light_evening"
    dining_preference: Literal["budget", "local", "comfort", "family_friendly", "unknown"] = "unknown"
    hard_constraints: list[str] = Field(default_factory=list)
    soft_preferences: list[str] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)
    reason: str = ""


class SkeletonCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_id: str
    source_fact_ids: list[str] = Field(default_factory=list)
    name: str
    item_type: Literal["attraction", "local_event", "hotel", "meal", "backup"]
    decision: Literal["keep", "degrade", "drop", "reserve_as_backup"]
    priority: int = 50
    reason: str = ""
    estimated_duration_minutes: int | None = None
    location: dict[str, float] | None = None
    raw_data: dict[str, Any] = Field(default_factory=dict)


class SkeletonMeal(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["breakfast", "lunch", "dinner"]
    name: str
    source_fact_ids: list[str] = Field(default_factory=list)
    estimated_cost: int = 0
    reason: str = ""
    address: str = ""
    location: dict[str, float] | None = None
    per_person_cost: int | None = None
    party_size: int = Field(default=1, ge=1)
    evidence_status: Literal["verified", "estimate_only"] = "estimate_only"


class RouteSemanticDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decision_id: str
    action: Literal["keep", "degrade", "drop", "reserve_as_backup", "group_same_area"]
    subject_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    evidence_fact_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.75, ge=0, le=1)


class DayRhythmIntent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    day_index: int
    desired_intensity: Literal["light", "balanced", "full"] = "balanced"
    evening_preference: Literal["early_rest", "light_activity", "active_evening"] = "light_activity"
    reason: str = ""


class DayRhythmAssessment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    day_index: int
    latest_end_time: str
    actual_finish_time: str
    fullness_score: float = Field(default=0.0, ge=0, le=1)
    evening_gap_minutes: int = 0
    fatigue_score: float = Field(default=0.0, ge=0, le=1)
    family_suitability: float = Field(default=0.5, ge=0, le=1)
    should_extend: bool = False
    extension_style: Literal[
        "none",
        "light_evening",
        "family_activity",
        "nearby_meal",
        "night_view",
        "shopping_walk",
        "hotel_rest",
    ] = "none"
    reason: str = ""


class SkeletonDay(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: str
    day_index: int
    theme: str
    area_hint: str | None = None
    transportation: str
    accommodation: str
    hotel_candidate: SkeletonCandidate | None = None
    ordered_items: list[SkeletonCandidate] = Field(default_factory=list)
    meals: list[SkeletonMeal] = Field(default_factory=list)
    day_decisions: list[RouteSemanticDecision] = Field(default_factory=list)
    rhythm_intent: DayRhythmIntent | None = None
    scheduler_hints: dict[str, Any] = Field(default_factory=dict)


class ItinerarySkeleton(BaseModel):
    model_config = ConfigDict(extra="ignore")

    city: str
    start_date: str
    end_date: str
    travel_days: int
    days: list[SkeletonDay] = Field(default_factory=list)
    global_decisions: list[RouteSemanticDecision] = Field(default_factory=list)
    overall_strategy: str = ""
    warnings: list[str] = Field(default_factory=list)


class QualityIssue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    issue_id: str
    severity: Literal["critical", "high", "medium", "low"]
    dimension: str
    message: str
    day_index: int | None = None
    fixable: bool = True


class RepairAction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    action: Literal["patch_day", "fill_missing_field", "replace_invalid_item", "no_action"]
    day_index: int | None = None
    reason: str = ""
    changed_fields: list[str] = Field(default_factory=list)


class QualityReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rubric_version: str = "quality_actor_v1"
    overall_score: float = Field(default=0, ge=0, le=10)
    scores: dict[str, float] = Field(default_factory=dict)
    passed: bool = False
    issues: list[QualityIssue] = Field(default_factory=list)
    repair_actions: list[RepairAction] = Field(default_factory=list)
    repaired_plan: dict[str, Any] | None = None
    needs_reschedule: bool = False
    evaluation_mode: Literal["llm", "heuristic", "mixed"] = "heuristic"
    attempt_count: int = 0
