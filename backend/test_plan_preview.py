"""Verification for Plan Preview draft and confirmed-feedback memory behavior."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.models.schemas import PlanDraft, TripRequest  # noqa: E402
from app.services.memory_service import extract_memories_from_plan_preview  # noqa: E402
from app.services.plan_preview_service import generate_plan_draft  # noqa: E402


def make_request(**overrides) -> TripRequest:
    payload = {
        "city": "深圳",
        "start_date": "2026-04-30",
        "end_date": "2026-05-02",
        "travel_days": 3,
        "transportation": "公共交通",
        "accommodation": "舒适型酒店",
        "preferences": ["亲子", "购物"],
        "free_text_input": "希望不要太赶",
    }
    payload.update(overrides)
    return TripRequest(**payload)


class PlanPreviewTest(unittest.TestCase):
    @patch("app.services.plan_preview_service.get_settings", return_value=SimpleNamespace(llm_api_key=""))
    def test_preview_fallback_returns_plan_draft_without_tool_calls(self, _settings):
        draft = generate_plan_draft(make_request())

        self.assertIsInstance(draft, PlanDraft)
        self.assertIn("查询天气", draft.required_sop)
        self.assertIn("搜索景点", draft.required_sop)
        self.assertIn("搜索酒店", draft.required_sop)
        self.assertEqual(len(draft.day_outline), 3)

    @patch("app.services.plan_preview_service.get_settings", return_value=SimpleNamespace(llm_api_key=""))
    def test_preview_revision_keeps_user_feedback_in_draft(self, _settings):
        request = make_request()
        first_draft = generate_plan_draft(request)

        revised = generate_plan_draft(
            request,
            previous_plan_draft=first_draft,
            user_feedback="希望少走路，酒店靠近地铁，第二天不要太满",
        )

        self.assertIn("希望少走路", " ".join(revised.assumptions))
        self.assertEqual(revised.plan_feedback_summary, "希望少走路，酒店靠近地铁，第二天不要太满")

    def test_unconfirmed_feedback_does_not_create_memories(self):
        memories = extract_memories_from_plan_preview(
            make_request(),
            approved_plan_draft=None,
            accepted_plan_feedbacks=[],
        )

        self.assertEqual(memories, [])

    def test_confirmed_feedback_creates_preference_candidates(self):
        draft = PlanDraft(
            request_summary="深圳 3 天",
            assumptions=[],
            required_sop=["查询天气", "搜索景点", "搜索酒店"],
            optional_tools=["交通时间过滤"],
            day_outline=["Day 1：轻量抵达"],
            risk_notes=[],
        )
        memories = extract_memories_from_plan_preview(
            make_request(),
            approved_plan_draft=draft,
            accepted_plan_feedbacks=["希望少走路，酒店靠近地铁，第二天不要太满"],
        )

        contents = " ".join(memory.content for memory in memories)
        self.assertIn("少走路", contents)
        self.assertIn("靠近地铁", contents)


if __name__ == "__main__":
    unittest.main()
