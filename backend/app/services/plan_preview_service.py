"""Plan Preview draft generation before the full LangGraph workflow."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from ..config import build_langchain_run_config, get_settings
from ..models.schemas import PlanDraft, TripRequest


def generate_plan_draft(
    request: TripRequest,
    *,
    previous_plan_draft: PlanDraft | None = None,
    user_feedback: str | None = None,
) -> PlanDraft:
    """Generate or revise a lightweight plan draft without calling external tools."""

    if get_settings().llm_api_key:
        try:
            return _generate_plan_draft_with_llm(
                request,
                previous_plan_draft=previous_plan_draft,
                user_feedback=user_feedback,
            )
        except Exception as exc:
            print(f"[PLAN_PREVIEW] LLM draft generation failed, using fallback: {exc}", flush=True)

    return _build_fallback_plan_draft(
        request,
        previous_plan_draft=previous_plan_draft,
        user_feedback=user_feedback,
    )


def _generate_plan_draft_with_llm(
    request: TripRequest,
    *,
    previous_plan_draft: PlanDraft | None,
    user_feedback: str | None,
) -> PlanDraft:
    settings = get_settings()
    run_config = build_langchain_run_config("Plan Preview LLM", model=settings.llm_model)
    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0.4,
        tags=run_config["tags"],
        metadata=run_config["metadata"],
    ).with_config(run_config)
    messages = [
        SystemMessage(
            content=(
                "你是旅行规划的 Plan Preview agent。只生成用户确认前的规划方向草案，"
                "不要调用工具，不要编造真实天气/酒店/景点结果，不要生成完整行程。"
                "必须返回 JSON，字段为 request_summary, assumptions, required_sop, "
                "optional_tools, day_outline, risk_notes, plan_feedback_summary。"
            )
        ),
        HumanMessage(
            content=json.dumps(
                {
                    "trip_request": _request_payload(request),
                    "previous_plan_draft": previous_plan_draft.model_dump() if previous_plan_draft else None,
                    "user_feedback": (user_feedback or "").strip() or None,
                    "rules": [
                        "required_sop 只列确认后完整生成需要执行的必查信息。",
                        "day_outline 只写每日主题，不写具体真实 POI。",
                        "若有用户修改意见，必须体现在 assumptions/day_outline/risk_notes 中。",
                    ],
                },
                ensure_ascii=False,
            )
        ),
    ]
    response = llm.invoke(messages)
    payload = _extract_json_object(str(response.content))
    if not isinstance(payload, dict):
        raise ValueError("Plan Preview LLM did not return a JSON object.")
    try:
        return PlanDraft.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid PlanDraft payload: {exc}") from exc


def _build_fallback_plan_draft(
    request: TripRequest,
    *,
    previous_plan_draft: PlanDraft | None,
    user_feedback: str | None,
) -> PlanDraft:
    feedback = (user_feedback or "").strip()
    assumptions = [
        f"以{request.transportation}作为主要交通方式。",
        f"住宿偏好按“{request.accommodation}”处理。",
    ]
    if request.preferences:
        assumptions.append(f"优先匹配{('、'.join(request.preferences))}等兴趣偏好。")
    if request.free_text_input:
        assumptions.append(f"保留用户额外要求：{request.free_text_input.strip()}")
    if feedback:
        assumptions.append(f"根据修改意见调整：{feedback}")

    required_sop = ["查询天气", "搜索景点"]
    if not _is_no_hotel_request(request):
        required_sop.append("搜索酒店")
    required_sop.append("搜索餐厅")

    optional_tools = ["交通时间过滤"]
    if _should_offer_local_events(request, feedback):
        optional_tools.append("本地活动增强")

    outline = _build_day_outline(request, feedback=feedback, previous_plan_draft=previous_plan_draft)
    risk_notes = _build_risk_notes(request, feedback=feedback)

    return PlanDraft(
        request_summary=(
            f"{request.city}｜{request.start_date} 至 {request.end_date}｜"
            f"{request.travel_days}天｜{request.party_size}人｜{request.accommodation}"
        ),
        assumptions=assumptions,
        required_sop=required_sop,
        optional_tools=optional_tools,
        day_outline=outline,
        risk_notes=risk_notes,
        plan_feedback_summary=feedback or None,
    )


def _request_payload(request: TripRequest) -> dict[str, Any]:
    payload = request.model_dump()
    payload.pop("approved_plan_draft", None)
    payload.pop("user_plan_feedback", None)
    payload.pop("accepted_plan_feedbacks", None)
    return payload


def _build_day_outline(
    request: TripRequest,
    *,
    feedback: str,
    previous_plan_draft: PlanDraft | None,
) -> list[str]:
    if previous_plan_draft and feedback:
        base = list(previous_plan_draft.day_outline)
    else:
        base = []

    if len(base) < request.travel_days:
        base = []
        start = _safe_parse_date(request.start_date)
        for index in range(request.travel_days):
            date_text = (start + timedelta(days=index)).isoformat() if start else f"第{index + 1}天"
            if index == 0:
                theme = "抵达与轻量城市体验"
            elif index == request.travel_days - 1:
                theme = "慢节奏收尾与返程准备"
            else:
                theme = "核心兴趣体验与就近串联"
            base.append(f"Day {index + 1}（{date_text}）：{theme}")

    if feedback:
        return [f"{item}；已纳入修改意见" for item in base[: request.travel_days]]
    return base[: request.travel_days]


def _build_risk_notes(request: TripRequest, *, feedback: str) -> list[str]:
    notes = []
    if request.travel_days <= 1:
        notes.append("当天往返时间较紧，需要控制景点数量。")
    if request.max_attractions_per_day and request.max_attractions_per_day <= 2:
        notes.append("每天景点数较少，最终行程会优先保证节奏舒适。")
    if any(keyword in feedback for keyword in ["少走路", "别太赶", "不要太满", "慢"]):
        notes.append("用户强调慢节奏，确认后建议启用交通时间过滤。")
    if not notes:
        notes.append("最终安排需以真实天气、景点与交通查询结果为准。")
    return notes


def _should_offer_local_events(request: TripRequest, feedback: str) -> bool:
    text = " ".join([*(request.preferences or []), request.free_text_input or "", feedback])
    return any(keyword in text for keyword in ["展", "演出", "音乐", "亲子", "活动", "看展", "演唱会"])


def _is_no_hotel_request(request: TripRequest) -> bool:
    return any(keyword in str(request.accommodation or "") for keyword in ["不住宿", "无需住宿", "无须住宿", "当天往返"])


def _safe_parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _extract_json_object(text: str) -> Any:
    if "```json" in text:
        start = text.find("```json") + len("```json")
        end = text.find("```", start)
        text = text[start:end if end != -1 else len(text)].strip()
    elif "```" in text:
        start = text.find("```") + len("```")
        end = text.find("```", start)
        text = text[start:end if end != -1 else len(text)].strip()
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]
    return json.loads(text)
