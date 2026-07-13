"""旅行规划 API 路由"""

import asyncio
import json
from datetime import date
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...graph.trip_planner import get_trip_planner_agent
from ...config import get_settings
from ...db.session import SessionLocal, get_db
from ...models.schemas import (
    MemoryCorrectionRequest,
    MemoryDetailResponse,
    MemoryListResponse,
    MemoryOperationResponse,
    MemoryOverviewResponse,
    PlanPreviewRequest,
    PlanPreviewResponse,
    TripCompletionRequest,
    TripPlan,
    TripPlanFeedbackRequest,
    TripPlanResponse,
    TripPlanUpdateRequest,
    TripRequest,
)
from ...repositories.trip_repository import (
    create_trip_plan,
    create_trip_plan_version,
    get_trip_plan,
    save_new_trip_plan_version,
)
from ...services.scheduler_service import ScheduleConfig, schedule_day_plan
from ...services.memory_service import (
    collect_memory_candidates,
    extract_memories_from_feedback,
    extract_memories_from_plan_preview,

    extract_memories_from_request,
    persist_memories,
    record_edit_memory_events,
    record_episode_edit_outcome,
    record_feedback_memory_event,
    record_generation_memory_events,
    record_trip_completion_outcome,
    suppress_memory_and_rebuild_profile,
    update_user_profile_from_memories,
)
from ...services.memory_management_service import (
    confirm_user_memory,
    correct_user_memory,
    get_memory_overview,
    get_user_memory_detail,
    list_user_memory_views,
    restore_user_memory,
)
from ...services.outcome_curator_service import curate_edit_outcome
from ...services.plan_preview_service import generate_plan_draft
from ...services.route_experience_service import (
    extract_completed_route_experience_memories,
    extract_route_experience_memories,
)

router = APIRouter(prefix="/trip", tags=["旅行规划"])
settings = get_settings()
MAX_GENERATION_REQUEST_MEMORIES = 3
MAX_GENERATION_PLAN_PREVIEW_MEMORIES = 2
MAX_GENERATION_ROUTE_EXPERIENCE_MEMORIES = 3


def _parse_iso_date(value: str) -> date:
    return date.fromisoformat(value)


def _infer_route_type(transportation: str | None) -> str:
    text = str(transportation or "").lower()
    if any(keyword in text for keyword in ["自驾", "开车", "驾车", "打车", "taxi", "car", "driving"]):
        return "driving"
    if any(keyword in text for keyword in ["公交", "地铁", "公共", "bus", "subway", "transit"]):
        return "transit"
    return "walking"


def _safe_int(value: object, default: int) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _rag_debug_log(message: str) -> None:
    if settings.rag_debug:
        print(f"[RAG_DEBUG] {message}", flush=True)


def _sse(event: str, data: dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _select_memories_for_generation_persist(memories: list[Any], *, limit: int) -> list[Any]:
    return sorted(
        memories,
        key=lambda item: float(getattr(item, "weight", 1.0) or 0.0),
        reverse=True,
    )[:limit]


def _persist_generation_memories_task(
    request_payload: dict[str, object],
    source_trip_plan_id: UUID,
    plan_payload: dict[str, object] | None = None,
    episode_id: UUID | None = None,
) -> None:
    """Persist evidence and promote only eligible memories after the response is sent."""
    db = SessionLocal()
    try:
        request = TripRequest.model_validate(request_payload)
        request_memories = _select_memories_for_generation_persist(
            extract_memories_from_request(request),
            limit=MAX_GENERATION_REQUEST_MEMORIES,
        )
        persisted_request_memories = persist_memories(
            db,
            memories=request_memories,
            source_trip_plan_id=source_trip_plan_id,
            episode_id=episode_id,
        )
        _rag_debug_log(f"persisted_request_memories={len(persisted_request_memories)}")

        plan_preview_memories = _select_memories_for_generation_persist(
            extract_memories_from_plan_preview(
                request,
                approved_plan_draft=request.approved_plan_draft,
                accepted_plan_feedbacks=request.accepted_plan_feedbacks,
            ),
            limit=MAX_GENERATION_PLAN_PREVIEW_MEMORIES,
        )
        persisted_plan_preview_memories = persist_memories(
            db,
            memories=plan_preview_memories,
            source_trip_plan_id=source_trip_plan_id,
            episode_id=episode_id,
        )
        _rag_debug_log(f"persisted_plan_preview_memories={len(persisted_plan_preview_memories)}")

        profile_item = update_user_profile_from_memories(
            db,
            memories=[*request_memories, *plan_preview_memories],
            source_trip_plan_id=source_trip_plan_id,
            stored_memories=[*persisted_request_memories, *persisted_plan_preview_memories],
        )
        _rag_debug_log(f"profile_updated={bool(profile_item)}")

        if isinstance(plan_payload, dict):
            route_experience_memories = _select_memories_for_generation_persist(
                extract_route_experience_memories(
                    request,
                    plan_payload,
                    plan_payload.get("agent_diagnostics") if isinstance(plan_payload.get("agent_diagnostics"), dict) else None,
                ),
                limit=MAX_GENERATION_ROUTE_EXPERIENCE_MEMORIES,
            )
            persisted_route_experience_memories = persist_memories(
                db,
                memories=route_experience_memories,
                source_trip_plan_id=source_trip_plan_id,
                episode_id=episode_id,
            )
            _rag_debug_log(f"persisted_route_experience_memories={len(persisted_route_experience_memories)}")
        db.commit()
    except Exception as exc:
        db.rollback()
        print(f"[MEMORY] 后台持久化生成记忆失败: {exc}", flush=True)
        import traceback

        traceback.print_exc()
    finally:
        db.close()

@router.post(
    "/plan/preview",
    response_model=PlanPreviewResponse,
    summary="生成规划草案",
    description="在完整工具查询和行程生成前，生成或修订可确认的轻量规划草案",
)
async def preview_trip_plan(request: PlanPreviewRequest):
    """Generate a lightweight Plan Preview draft without persisting memory."""
    try:
        draft = await asyncio.to_thread(
            generate_plan_draft,
            request.trip_request,
            previous_plan_draft=request.previous_plan_draft,
            user_feedback=request.user_feedback,
        )
        return PlanPreviewResponse(success=True, message="规划草案生成成功", data=draft)
    except Exception as e:
        print(f"生成规划草案失败: {str(e)}", flush=True)
        raise HTTPException(status_code=500, detail=f"生成规划草案失败: {str(e)}")


@router.post(
    "/plan",
    response_model=TripPlanResponse,
    summary="生成旅行计划",
    description="根据用户输入的旅行需求生成详细的旅行计划",
)
async def plan_trip(
    request: TripRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """生成旅行计划并持久化到数据库。"""
    try:
        print(f"\n{'='*60}", flush=True)
        print("收到旅行规划请求:", flush=True)
        print(f"   城市: {request.city}", flush=True)
        print(f"   日期: {request.start_date} - {request.end_date}", flush=True)
        print(f"   天数: {request.travel_days}", flush=True)
        print(f"{'='*60}\n", flush=True)

        memory_candidates, retrieved_memories = collect_memory_candidates(db, request=request, limit=5)
        
        if settings.rag_debug:
            _rag_debug_log(f"retrieved_memories_count={len(retrieved_memories)}")
            for index, memory in enumerate(retrieved_memories, start=1):
                signal = ""
                if isinstance(memory.meta, dict):
                    signal = str(memory.meta.get("signal", ""))
                content = memory.content.replace("\n", " ").strip()
                if len(content) > 120:
                    content = f"{content[:117]}..."
                _rag_debug_log(
                    f"retrieved[{index}] type={memory.memory_type} signal={signal or '-'} content={content}"
                )
            _rag_debug_log(f"memory_candidates_count={len(memory_candidates)}")

        agent = get_trip_planner_agent()
        trip_plan, agent_diagnostics = await asyncio.to_thread(
            agent.plan_trip_with_diagnostics,
            request,
            None,
            memory_candidates,
        )
        plan_payload = trip_plan.model_dump()
        plan_payload["agent_diagnostics"] = agent_diagnostics
        request_payload = request.model_dump()

        trip_record = create_trip_plan(
            db,
            city=request.city,
            start_date=_parse_iso_date(request.start_date),
            end_date=_parse_iso_date(request.end_date),
            travel_days=request.travel_days,
            request_payload=request_payload,
            current_plan_payload=plan_payload,
        )
        create_trip_plan_version(
            db,
            trip_plan_id=trip_record.id,
            version_no=1,
            source="generated",
            plan_payload=plan_payload,
        )
        episode = record_generation_memory_events(
            db,
            trip_plan_id=trip_record.id,
            request=request,
            plan_version=1,
        )
        background_tasks.add_task(
            _persist_generation_memories_task,
            request_payload,
            trip_record.id,
            plan_payload,
            episode.id,
        )
        db.commit()

        return TripPlanResponse(
            success=True,
            message="旅行计划生成成功",
            plan_id=str(trip_record.id),
            data=trip_plan,
            agent_diagnostics=agent_diagnostics,
        )

    except Exception as e:
        db.rollback()
        print(f"生成旅行计划失败: {str(e)}", flush=True)
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"生成旅行计划失败: {str(e)}")


@router.post(
    "/plan/stream",
    summary="流式生成旅行计划",
    description="以 SSE 方式返回规划进度和最终旅行计划",
)
async def plan_trip_stream(
    request: TripRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """流式生成旅行计划（SSE）。"""

    async def event_generator():
        try:
            yield _sse(
                "progress",
                {"step": "received", "percent": 5, "message": "请求已接收，开始处理"},
            )

            print(f"\n{'='*60}", flush=True)
            print("收到流式旅行规划请求:", flush=True)
            print(f"   城市: {request.city}", flush=True)
            print(f"   日期: {request.start_date} - {request.end_date}", flush=True)
            print(f"   天数: {request.travel_days}", flush=True)
            print(f"{'='*60}\n", flush=True)

            yield _sse(
                "progress",
                {"step": "retrieving_memory", "percent": 15, "message": "正在检索历史偏好"},
            )
            memory_candidates, retrieved_memories = collect_memory_candidates(db, request=request, limit=5)
            if settings.rag_debug:
                _rag_debug_log(f"retrieved_memories_count={len(retrieved_memories)}")
                for index, memory in enumerate(retrieved_memories, start=1):
                    signal = ""
                    if isinstance(memory.meta, dict):
                        signal = str(memory.meta.get("signal", ""))
                    content = memory.content.replace("\n", " ").strip()
                    if len(content) > 120:
                        content = f"{content[:117]}..."
                    _rag_debug_log(
                        f"retrieved[{index}] type={memory.memory_type} signal={signal or '-'} content={content}"
                    )
                _rag_debug_log(f"memory_candidates_count={len(memory_candidates)}")

            yield _sse(
                "progress",
                {"step": "planning", "percent": 45, "message": "正在生成旅行计划"},
            )
            agent = get_trip_planner_agent()
            trip_plan, agent_diagnostics = await asyncio.to_thread(
                agent.plan_trip_with_diagnostics,
                request,
                None,
                memory_candidates,
            )
            plan_payload = trip_plan.model_dump()
            plan_payload["agent_diagnostics"] = agent_diagnostics
            request_payload = request.model_dump()

            yield _sse(
                "progress",
                {"step": "persisting", "percent": 75, "message": "正在保存行程"},
            )
            trip_record = create_trip_plan(
                db,
                city=request.city,
                start_date=_parse_iso_date(request.start_date),
                end_date=_parse_iso_date(request.end_date),
                travel_days=request.travel_days,
                request_payload=request_payload,
                current_plan_payload=plan_payload,
            )
            create_trip_plan_version(
                db,
                trip_plan_id=trip_record.id,
                version_no=1,
                source="generated",
                plan_payload=plan_payload,
            )
            episode = record_generation_memory_events(
                db,
                trip_plan_id=trip_record.id,
                request=request,
                plan_version=1,
            )
            background_tasks.add_task(
                _persist_generation_memories_task,
                request_payload,
                trip_record.id,
                plan_payload,
                episode.id,
            )
            db.commit()

            done_payload = TripPlanResponse(
                success=True,
                message="旅行计划生成成功",
                plan_id=str(trip_record.id),
                data=trip_plan,
                agent_diagnostics=agent_diagnostics,
            ).model_dump(mode="json")
            yield _sse(
                "progress",
                {"step": "done", "percent": 100, "message": "生成完成"},
            )
            yield _sse("done", done_payload)
        except Exception as e:
            db.rollback()
            print(f"流式生成旅行计划失败: {str(e)}", flush=True)
            yield _sse("error", {"message": f"生成旅行计划失败: {str(e)}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
        background=background_tasks,
    )


@router.get(
    "/health",
    summary="健康检查",
    description="检查旅行规划服务是否正常",
)
async def health_check():
    """健康检查。"""
    try:
        agent = get_trip_planner_agent()
        return {
            "status": "healthy",
            "service": "trip-planner",
            "engine": "LangGraph",
            "graph_compiled": agent.app is not None,
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"服务不可用: {str(e)}")


@router.get(
    "/plans/{plan_id}",
    response_model=TripPlanResponse,
    summary="获取旅行计划",
    description="根据 plan_id 获取当前保存的旅行计划",
)
async def get_trip(plan_id: UUID, db: Session = Depends(get_db)):
    """获取已保存的旅行计划。"""
    print(f"[API] 获取行程 plan_id={plan_id}", flush=True)
    trip_record = get_trip_plan(db, plan_id)
    if trip_record is None:
        raise HTTPException(status_code=404, detail="旅行计划不存在")

    try:
        current_payload = trip_record.current_plan_payload if isinstance(trip_record.current_plan_payload, dict) else {}
        trip_plan = TripPlan(**current_payload)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"旅行计划数据损坏: {str(e)}")

    return TripPlanResponse(
        success=True,
        message="旅行计划获取成功",
        plan_id=str(trip_record.id),
        data=trip_plan,
        agent_diagnostics=current_payload.get("agent_diagnostics"),
    )


@router.put(
    "/plans/{plan_id}",
    response_model=TripPlanResponse,
    summary="更新旅行计划",
    description="保存编辑后的旅行计划并生成新版本",
)
async def update_trip(plan_id: UUID, request: TripPlanUpdateRequest, db: Session = Depends(get_db)):
    """更新已保存的旅行计划。"""
    try:
        print(f"[API] 更新行程 plan_id={plan_id}", flush=True)
        trip_record = get_trip_plan(db, plan_id)
        if trip_record is None:
            raise HTTPException(status_code=404, detail="旅行计划不存在")

        previous_plan = TripPlan(**trip_record.current_plan_payload)
        updated_payload = request.data.model_dump()
        request_payload = trip_record.request_payload if isinstance(trip_record.request_payload, dict) else {}
        existing_payload = trip_record.current_plan_payload if isinstance(trip_record.current_plan_payload, dict) else {}
        existing_diagnostics = existing_payload.get("agent_diagnostics")

        transportation_pref = request_payload.get("transportation")
        if not transportation_pref and request.data.days:
            transportation_pref = request.data.days[0].transportation

        schedule_cfg = ScheduleConfig(
            daily_start_time=str(request_payload.get("daily_start_time") or "09:00"),
            daily_end_time=str(request_payload.get("daily_end_time") or "21:00"),
            min_rest_time=_safe_int(request_payload.get("min_rest_time"), 15),
            default_travel_minutes=20,
            route_type=_infer_route_type(str(transportation_pref or "")),
            city=str(request_payload.get("city") or request.data.city),
        )
        schedule_warnings: list[str] = []
        days = updated_payload.get("days", []) if isinstance(updated_payload, dict) else []
        if isinstance(days, list):
            scheduled_days = []
            for idx, day in enumerate(days):
                if not isinstance(day, dict):
                    scheduled_days.append(day)
                    continue
                try:
                    scheduled_day, day_warnings = schedule_day_plan(day, schedule_cfg)
                    scheduled_days.append(scheduled_day)
                    schedule_warnings.extend([f"第{idx + 1}天: {warning}" for warning in day_warnings])
                except Exception as exc:
                    schedule_warnings.append(f"第{idx + 1}天排程失败: {exc}")
                    scheduled_days.append(day)
            updated_payload["days"] = scheduled_days
        if schedule_warnings:
            print(f"[API] 编辑后自动重排完成，告警 {len(schedule_warnings)} 条", flush=True)
        if existing_diagnostics is not None:
            updated_payload["agent_diagnostics"] = existing_diagnostics

        saved_version = save_new_trip_plan_version(
            db,
            trip_plan_id=plan_id,
            new_plan_payload=updated_payload,
            source="user_edit",
            note=request.note,
            status="edited",
        )
        trip_request = TripRequest.model_validate(request_payload)
        episode = record_edit_memory_events(
            db,
            trip_plan_id=plan_id,
            request=trip_request,
            plan_version=saved_version.version_no,
            note=request.note,
        )
        applied_plan = TripPlan(**updated_payload)
        outcome_result = curate_edit_outcome(
            request=trip_request,
            previous_plan=previous_plan,
            user_edit_intent=request.data,
            applied_plan=applied_plan,
            note=request.note,
        )
        record_episode_edit_outcome(
            db,
            trip_plan_id=plan_id,
            previous_plan=previous_plan,
            updated_plan=request.data,
            plan_version=saved_version.version_no,
            note=request.note,
            outcome_projection=outcome_result.to_outcome_projection(),
        )
        outcome_memories = outcome_result.memory_drafts
        if settings.rag_debug:
            _rag_debug_log(f"outcome_memories_count={len(outcome_memories)}")
            for index, memory in enumerate(outcome_memories, start=1):
                signal = str(memory.metadata.get("signal", "-"))
                attribution = str(memory.metadata.get("attribution", "-"))
                _rag_debug_log(
                    f"outcome_memory[{index}] type={memory.memory_type} signal={signal} attribution={attribution} content={memory.content}"
                )
        persisted_outcome_memories = persist_memories(
            db,
            memories=outcome_memories,
            source_trip_plan_id=plan_id,
            episode_id=episode.id,
        )
        _rag_debug_log(f"persisted_outcome_memories={len(persisted_outcome_memories)}")
        profile_item = update_user_profile_from_memories(
            db,
            memories=outcome_memories,
            source_trip_plan_id=plan_id,
            stored_memories=persisted_outcome_memories,
        )
        _rag_debug_log(f"profile_updated={bool(profile_item)}")
        db.commit()

        return TripPlanResponse(
            success=True,
            message="旅行计划保存成功",
            plan_id=str(plan_id),
            data=TripPlan(**updated_payload),
            agent_diagnostics=existing_diagnostics,
        )
    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"保存旅行计划失败: {str(e)}")


@router.post(
    "/plans/{plan_id}/feedback",
    response_model=MemoryOperationResponse,
    summary="记录行程反馈",
    description="记录用户明确反馈，并在满足晋升规则时更新长期偏好。",
)
async def submit_trip_feedback(
    plan_id: UUID,
    request: TripPlanFeedbackRequest,
    db: Session = Depends(get_db),
):
    trip_record = get_trip_plan(db, plan_id)
    if trip_record is None:
        raise HTTPException(status_code=404, detail="旅行计划不存在")

    try:
        episode = record_feedback_memory_event(
            db,
            trip_plan_id=plan_id,
            feedback=request.feedback,
            rating=request.rating,
            source="plan_acceptance",
        )
        feedback_memories = extract_memories_from_feedback(request.feedback, rating=request.rating)
        persisted_feedback_memories = persist_memories(
            db,
            memories=feedback_memories,
            source_trip_plan_id=plan_id,
            episode_id=episode.id,
        )
        profile_item = update_user_profile_from_memories(
            db,
            memories=feedback_memories,
            source_trip_plan_id=plan_id,
            stored_memories=persisted_feedback_memories,
        )
        db.commit()
        return MemoryOperationResponse(
            success=True,
            message="反馈已记录" if profile_item is None else "反馈已记录，相关偏好已更新",
            lifecycle_status="active" if profile_item is not None else "candidate",
        )
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"记录行程反馈失败: {exc}")


@router.post(
    "/plans/{plan_id}/completion",
    response_model=MemoryOperationResponse,
    summary="记录真实旅行结果",
    description="仅在用户确认实际完成后，将最终保存路线晋升为可复用路线经验。",
)
async def submit_trip_completion(
    plan_id: UUID,
    request: TripCompletionRequest,
    db: Session = Depends(get_db),
):
    trip_record = get_trip_plan(db, plan_id)
    if trip_record is None:
        raise HTTPException(status_code=404, detail="旅行计划不存在")
    if request.completed and request.rating is None:
        raise HTTPException(status_code=400, detail="确认已完成旅行时必须提供体验评分")

    try:
        request_payload = trip_record.request_payload if isinstance(trip_record.request_payload, dict) else {}
        plan_payload = trip_record.current_plan_payload if isinstance(trip_record.current_plan_payload, dict) else {}
        trip_request = TripRequest.model_validate(request_payload)
        route_memories = []
        if request.completed and request.rating is not None and request.rating >= 3:
            route_memories = extract_completed_route_experience_memories(
                trip_request,
                plan_payload,
                rating=request.rating,
                feedback=request.feedback,
                limit=MAX_GENERATION_ROUTE_EXPERIENCE_MEMORIES,
            )
        _, stored_route_memories = record_trip_completion_outcome(
            db,
            trip_plan_id=plan_id,
            completed=request.completed,
            rating=request.rating,
            feedback=request.feedback,
            route_memories=route_memories,
        )
        trip_record.status = "completed" if request.completed else "not_completed"
        db.commit()

        positive_completion = request.completed and request.rating is not None and request.rating >= 4
        negative_completion = not request.completed or (request.rating is not None and request.rating <= 2)
        lifecycle_status = "active" if positive_completion else "suppressed" if negative_completion else "candidate"
        if positive_completion:
            message = "旅行结果已记录，最终路线已沉淀为可复用经验"
        elif negative_completion:
            message = "旅行结果已记录，相关路线不会作为正向经验复用"
        else:
            message = "旅行结果已记录，路线经验暂保留为候选"
        return MemoryOperationResponse(
            success=True,
            message=message,
            memory_id=str(stored_route_memories[0].id) if stored_route_memories else None,
            lifecycle_status=lifecycle_status,
        )
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"记录旅行结果失败: {exc}")


@router.get(
    "/memories/overview",
    response_model=MemoryOverviewResponse,
    summary="获取记忆概览",
)
async def memory_overview(db: Session = Depends(get_db)):
    return MemoryOverviewResponse(data=get_memory_overview(db))


@router.get(
    "/memories",
    response_model=MemoryListResponse,
    summary="查看可管理的用户记忆",
)
async def list_memories(
    status: str | None = Query(default=None),
    category: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    status_map = {
        "candidate": ["candidate"],
        "active": ["active"],
        "suppressed": ["suppressed"],
        "expired": ["expired"],
    }
    category_map = {
        "hard_constraint": ["constraint"],
        "soft_preference": ["preference", "dislike", "habit", "summary"],
        "contextual_experience": ["route_experience"],
    }
    if status is not None and status not in status_map:
        raise HTTPException(status_code=400, detail="未知的记忆状态筛选")
    if category is not None and category not in category_map:
        raise HTTPException(status_code=400, detail="未知的记忆分类筛选")
    items, total = list_user_memory_views(
        db,
        limit=limit,
        offset=offset,
        memory_types=category_map.get(category),
        lifecycle_statuses=status_map.get(status),
    )
    return MemoryListResponse(total=total, items=items)


@router.get(
    "/memories/{memory_id}",
    response_model=MemoryDetailResponse,
    summary="查看记忆证据详情",
)
async def get_memory_detail(memory_id: UUID, db: Session = Depends(get_db)):
    detail = get_user_memory_detail(db, memory_item_id=memory_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return MemoryDetailResponse(data=detail)


@router.post(
    "/memories/{memory_id}/confirm",
    response_model=MemoryOperationResponse,
    summary="确认一条记忆",
)
async def confirm_memory(memory_id: UUID, db: Session = Depends(get_db)):
    try:
        memory_item = confirm_user_memory(db, memory_item_id=memory_id)
        db.commit()
        return MemoryOperationResponse(
            success=True,
            message="已确认，后续规划会使用这条记忆",
            memory_id=str(memory_item.id),
            lifecycle_status=memory_item.lifecycle_status,
        )
    except LookupError as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"确认记忆失败: {exc}")


@router.post(
    "/memories/{memory_id}/correct",
    response_model=MemoryOperationResponse,
    summary="修正一条记忆",
)
async def correct_memory(
    memory_id: UUID,
    request: MemoryCorrectionRequest,
    db: Session = Depends(get_db),
):
    try:
        memory_item = correct_user_memory(
            db,
            memory_item_id=memory_id,
            content=request.content,
            scope=request.scope,
        )
        db.commit()
        return MemoryOperationResponse(
            success=True,
            message="修正已保存，旧记忆已停用",
            memory_id=str(memory_item.id),
            lifecycle_status=memory_item.lifecycle_status,
        )
    except LookupError as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"修正记忆失败: {exc}")


@router.post(
    "/memories/{memory_id}/restore",
    response_model=MemoryOperationResponse,
    summary="恢复一条已停用记忆",
)
async def restore_memory(memory_id: UUID, db: Session = Depends(get_db)):
    try:
        memory_item = restore_user_memory(db, memory_item_id=memory_id)
        db.commit()
        return MemoryOperationResponse(
            success=True,
            message="记忆已恢复并重新生效",
            memory_id=str(memory_item.id),
            lifecycle_status=memory_item.lifecycle_status,
        )
    except LookupError as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"恢复记忆失败: {exc}")


@router.delete(
    "/memories/{memory_id}",
    response_model=MemoryOperationResponse,
    summary="删除一条记忆",
    description="软删除记忆并记录删除事件，随后重建派生用户画像。",
)
async def delete_memory(memory_id: UUID, db: Session = Depends(get_db)):
    try:
        memory_item = suppress_memory_and_rebuild_profile(db, memory_item_id=memory_id)
        if memory_item is None:
            raise HTTPException(status_code=404, detail="记忆不存在")
        db.commit()
        return MemoryOperationResponse(
            success=True,
            message="记忆已删除，不会再参与后续规划",
            memory_id=str(memory_item.id),
            lifecycle_status=memory_item.lifecycle_status,
        )
    except HTTPException:
        db.rollback()
        raise
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"删除记忆失败: {exc}")