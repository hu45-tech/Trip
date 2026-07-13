// 绫诲瀷瀹氫箟

export interface Location {
  longitude: number
  latitude: number
}

export interface Attraction {
  name: string
  address: string
  location: Location
  visit_duration: number
  description: string
  category?: string
  rating?: number
  image_url?: string
  ticket_price?: number
  opening_hours?: string
  visit_start_time?: string
  visit_end_time?: string
}

export interface Meal {
  type: 'breakfast' | 'lunch' | 'dinner' | 'snack'
  name: string
  address?: string
  location?: Location
  description?: string
  estimated_cost?: number
  per_person_cost?: number
  party_size?: number
  source_fact_ids?: string[]
  evidence_status?: 'verified' | 'estimate_only'
}

export interface Hotel {
  name: string
  address: string
  location?: Location
  price_range: string
  rating: string
  distance: string
  type: string
  estimated_cost?: number
  room_count?: number
  pricing_basis?: string
}

export interface Budget {
  total_attractions: number
  total_hotels: number
  total_meals: number
  total_transportation: number
  total: number
}

export interface DayPlan {
  date: string
  day_index: number
  description: string
  transportation: string
  accommodation: string
  hotel?: Hotel
  attractions: Attraction[]
  meals: Meal[]
  total_cost?: number
  total_duration?: number
  timeline?: TimelineItem[]
}

export interface WeatherInfo {
  date: string
  day_weather: string
  night_weather: string
  day_temp: number | string
  night_temp: number | string
  wind_direction: string
  wind_power: string
}

export interface RouteInfo {
  distance: number
  duration: number
  route_type: string
  description: string
  path?: Location[]
  polyline?: string | null
}

export interface TimelineItem {
  start_time: string
  end_time: string
  activity_type: string
  activity_name: string
  duration: number
  location?: Location
  cost?: number
}

export interface Conflict {
  conflict_type: 'time' | 'budget' | 'capacity' | string
  severity: 'critical' | 'warning' | 'info' | string
  description: string
  affected_items: string[]
  day_index?: number | null
}

export interface BudgetUsage {
  total_budget: number
  used_budget: number
  remaining_budget: number
  breakdown: Record<string, number>
  over_budget: boolean
  over_budget_amount: number
}

export interface TripPlan {
  city: string
  start_date: string
  end_date: string
  party_size?: number
  days: DayPlan[]
  weather_info: WeatherInfo[]
  overall_suggestions: string
  budget?: Budget
  budget_usage?: BudgetUsage
  time_conflicts?: Conflict[]
  warnings?: string[]
}

export interface AgentDiagnostics {
  sop_required?: Record<string, boolean>
  sop_completed?: Record<string, boolean>
  tool_calls?: Array<Record<string, any>>
  tool_failures?: Array<Record<string, any>>
  router_warning?: string | null
  forced_exit?: boolean
  force_exit_reason?: string | null
  candidate_filter_notes?: string[]
  transit_filtered_candidates?: Array<Record<string, any>>
  local_events?: Record<string, any>
  memory_curator?: Record<string, any>
  travel_orchestrator?: Record<string, any>
  info_scout?: Record<string, any>
  route_strategy?: Record<string, any>
  scheduler?: Record<string, any>
  quality_report?: Record<string, any>
  agent_trace?: Array<Record<string, any>>
  context_summary?: string
  ready_for_planning?: boolean
}

export interface TripFormData {
  city: string
  start_date: string
  end_date: string
  travel_days: number
  party_size: number
  transportation: string
  accommodation: string
  preferences: string[]
  free_text_input: string
  // 棰勭畻瀛楁
  max_budget?: number
  budget_per_day?: number
  // 鏃堕棿瀛楁
  daily_start_time?: string
  daily_end_time?: string
  max_attractions_per_day?: number
  approved_plan_draft?: PlanDraft
  user_plan_feedback?: string
  accepted_plan_feedbacks?: string[]
}

export interface TripPlanResponse {
  success: boolean
  message: string
  plan_id?: string
  data?: TripPlan
  agent_diagnostics?: AgentDiagnostics
}

export interface TripPlanUpdateRequest {
  data: TripPlan
  note?: string
}

export interface TripPlanFeedbackRequest {
  feedback: string
  rating?: number
}

export interface TripCompletionRequest {
  completed: boolean
  rating?: number
  feedback?: string
}

export interface MemoryOperationResponse {
  success: boolean
  message: string
  memory_id?: string
  lifecycle_status?: string
}

export interface PlanDraft {
  request_summary: string
  assumptions: string[]
  required_sop: string[]
  optional_tools: string[]
  day_outline: string[]
  risk_notes: string[]
  plan_feedback_summary?: string
}

export interface PlanPreviewRequest {
  trip_request: TripFormData
  previous_plan_draft?: PlanDraft
  user_feedback?: string
}

export interface PlanPreviewResponse {
  success: boolean
  message: string
  data: PlanDraft
}

export type MemoryLifecycleStatus = 'candidate' | 'active' | 'suppressed' | 'expired'
export type MemoryCategory = 'hard_constraint' | 'soft_preference' | 'contextual_experience'

export interface MemoryEvidence {
  episode_id: string
  trip_plan_id: string
  city: string
  occurred_at: string
  reason: string
}

export interface MemoryTimelineEvent {
  event_id: string
  event_type: string
  label: string
  source: string
  polarity: string
  occurred_at: string
}

export interface UserMemory {
  id: string
  category: MemoryCategory
  category_label: string
  memory_type: string
  content: string
  lifecycle_status: MemoryLifecycleStatus
  status_label: string
  evidence_count: number
  confidence_label: string
  source_label: string
  scope_label: string
  created_at: string
  last_confirmed_at?: string
  expires_at?: string
  can_confirm: boolean
  can_correct: boolean
  can_delete: boolean
  can_restore: boolean
  evidence: MemoryEvidence[]
}

export interface MemoryDetail extends UserMemory {
  timeline: MemoryTimelineEvent[]
}

export interface MemoryOverview {
  profile_summary: string
  profile_updated_at?: string
  counts: Record<string, number>
}

export interface MemoryOverviewResponse {
  success: boolean
  data: MemoryOverview
}

export interface MemoryListResponse {
  success: boolean
  total: number
  items: UserMemory[]
}

export interface MemoryDetailResponse {
  success: boolean
  data: MemoryDetail
}

export interface MemoryCorrectionRequest {
  content: string
  scope?: string
}
