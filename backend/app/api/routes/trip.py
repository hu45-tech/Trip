"""旅行规划 API 路由"""

import asyncio
import json
from datetime import date
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...agents.trip_planner_agent import get_trip_planner_agent
from ...config import get_settings
from ...db.session import SessionLocal, get_db
from ...models.schemas import (
    PlanPreviewRequest,
    PlanPreviewResponse,
    TripPlan,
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
    build_inferred_preferences,
    extract_memories_from_plan_preview,
    extract_memories_from_edit,
    extract_memories_from_request,
    persist_memories,
    update_user_profile_from_memories,
)
from ...services.plan_preview_service import generate_plan_draft
from ...services.route_experience_service import extract_route_experience_memories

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
) -> None:
    """Persist slow embedding-backed memories after the plan response is sent."""

    db = SessionLocal()
    try:
        request = TripRequest.model_validate(request_payload)
        request_memories = _select_memories_for_generation_persist(
            extract_memories_from_request(request),
            limit=MAX_GENERATION_REQUEST_MEMORIES,
        )
        if settings.rag_debug:
            _rag_debug_log(f"request_memories_count={len(request_memories)}")
            for index, memory in enumerate(request_memories, start=1):
                signal = str(memory.metadata.get("signal", "-"))
                _rag_debug_log(
                    f"request_memory[{index}] type={memory.memory_type} signal={signal} content={memory.content}"
                )

        persisted_request_memories = persist_memories(
            db,
            memories=request_memories,
            source_trip_plan_id=source_trip_plan_id,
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
        )
        _rag_debug_log(f"persisted_plan_preview_memories={len(persisted_plan_preview_memories)}")

        profile_item = update_user_profile_from_memories(
            db,
            memories=[*request_memories, *plan_preview_memories],
            source_trip_plan_id=source_trip_plan_id,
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

        inferred_preferences, retrieved_memories = build_inferred_preferences(db, request=request, limit=5)
        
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
            _rag_debug_log(
                "inferred_preferences="
                + (inferred_preferences.replace("\n", " | ") if inferred_preferences else "<empty>")
            )

        agent = get_trip_planner_agent()
        trip_plan, agent_diagnostics = await asyncio.to_thread(
            agent.plan_trip_with_diagnostics,
            request,
            inferred_preferences,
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
        background_tasks.add_task(
            _persist_generation_memories_task,
            request_payload,
            trip_record.id,
            plan_payload,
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
            inferred_preferences, retrieved_memories = build_inferred_preferences(db, request=request, limit=5)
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
                _rag_debug_log(
                    "inferred_preferences="
                    + (inferred_preferences.replace("\n", " | ") if inferred_preferences else "<empty>")
                )

            yield _sse(
                "progress",
                {"step": "planning", "percent": 45, "message": "正在生成旅行计划"},
            )
            agent = get_trip_planner_agent()
            trip_plan, agent_diagnostics = await asyncio.to_thread(
                agent.plan_trip_with_diagnostics,
                request,
                inferred_preferences,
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
            background_tasks.add_task(
                _persist_generation_memories_task,
                request_payload,
                trip_record.id,
                plan_payload,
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

        save_new_trip_plan_version(
            db,
            trip_plan_id=plan_id,
            new_plan_payload=updated_payload,
            source="user_edit",
            note=request.note,
            status="edited",
        )
        edit_memories = extract_memories_from_edit(previous_plan, request.data, note=request.note)
        if settings.rag_debug:
            _rag_debug_log(f"edit_memories_count={len(edit_memories)}")
            for index, memory in enumerate(edit_memories, start=1):
                signal = str(memory.metadata.get("signal", "-"))
                _rag_debug_log(
                    f"edit_memory[{index}] type={memory.memory_type} signal={signal} content={memory.content}"
                )
        persisted_edit_memories = persist_memories(
            db,
            memories=edit_memories,
            source_trip_plan_id=plan_id,
        )
        _rag_debug_log(f"persisted_edit_memories={len(persisted_edit_memories)}")
        profile_item = update_user_profile_from_memories(
            db,
            memories=edit_memories,
            source_trip_plan_id=plan_id,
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
