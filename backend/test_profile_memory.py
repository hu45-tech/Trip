"""Unit tests for profile-based memory phase 1."""

from __future__ import annotations

import os
import sys
import unittest
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.memory_service import (  # noqa: E402
    MemoryDraft,
    _default_profile_payload,
    _merge_profile_with_memory_drafts,
    _render_profile_summary,
    embed_text,
    retrieve_relevant_memories,
    summarize_memory_context,
)
from app.repositories.memory_repository import _utc_now  # noqa: E402


class FakeOllamaEmbeddingResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeOllamaClient:
    last = None

    def __init__(self, timeout):
        self.timeout = timeout
        self.posts = []

    def __enter__(self):
        FakeOllamaClient.last = self
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url, json):
        self.posts.append({"url": url, "json": json})
        return FakeOllamaEmbeddingResponse({"embedding": [0.25] * 1024})


class ProfileMemoryTests(unittest.TestCase):
    def test_memory_repository_utc_now_is_timezone_aware(self):
        now = _utc_now()

        self.assertIs(now.tzinfo, UTC)

    def test_profile_merges_confirmed_plan_feedback_signals(self):
        profile = _merge_profile_with_memory_drafts(
            _default_profile_payload(),
            [
                MemoryDraft(
                    memory_type="habit",
                    content="用户在确认规划前强调少走路，偏好减少步行与转场。",
                    metadata={"source": "plan_preview", "signal": "prefer_less_walking"},
                    weight=0.88,
                ),
                MemoryDraft(
                    memory_type="preference",
                    content="用户偏好交通方便、靠近地铁的住宿或活动区域。",
                    metadata={"source": "plan_preview", "signal": "prefer_transit_accessible_hotel"},
                    weight=0.88,
                ),
            ],
        )

        self.assertEqual(profile["pace"]["value"], "relaxed")
        self.assertEqual(profile["accommodation"]["value"], "near_subway_or_transit_accessible")
        self.assertIn("长时间步行", profile["dislikes"])
        self.assertIn("住宿或活动区域交通方便", profile["constraints"])

    def test_profile_summary_is_prompt_ready(self):
        profile = _merge_profile_with_memory_drafts(
            _default_profile_payload(),
            [
                MemoryDraft(
                    memory_type="preference",
                    content="用户偏好 自然风光、亲子 类型的旅行体验。",
                    metadata={"source": "request", "preferences": ["自然风光", "亲子"]},
                    weight=0.9,
                )
            ],
        )

        summary = _render_profile_summary(profile)

        self.assertIn("用户画像", summarize_memory_context(SimpleNamespace(content=summary), []))
        self.assertIn("自然风光", summary)
        self.assertIn("亲子", summary)

    def test_memory_context_keeps_profile_before_evidence(self):
        profile_memory = SimpleNamespace(content="- 节奏：偏轻松、避免过满行程")
        evidence_memory = SimpleNamespace(content="用户确认规划草案前提出的修改意见：少走路", memory_type="summary")

        context = summarize_memory_context(profile_memory, [evidence_memory])

        self.assertLess(context.index("用户画像"), context.index("近期相关证据"))
        self.assertIn("偏轻松", context)
        self.assertIn("少走路", context)

    def test_embed_text_uses_ollama_bge_m3(self):
        settings = SimpleNamespace(
            embedding_provider="ollama",
            embedding_base_url="http://localhost:11434",
            embedding_dimensions=1024,
            embedding_timeout=12,
            llm_embedding_model="bge-m3",
            llm_api_key="",
            llm_base_url="",
        )

        with (
            patch("app.services.memory_service.get_settings", return_value=settings),
            patch("app.services.memory_service.httpx.Client", FakeOllamaClient),
        ):
            vector = embed_text("上海亲子自然风光")

        self.assertEqual(1024, len(vector))
        self.assertEqual([0.25, 0.25, 0.25], vector[:3])
        self.assertEqual(12, FakeOllamaClient.last.timeout)
        self.assertEqual("http://localhost:11434/api/embeddings", FakeOllamaClient.last.posts[0]["url"])
        self.assertEqual({"model": "bge-m3", "prompt": "上海亲子自然风光"}, FakeOllamaClient.last.posts[0]["json"])

    def test_retrieve_relevant_memories_skips_embedding_when_recent_memories_fit_limit(self):
        db = object()
        request = SimpleNamespace(
            city="北京",
            start_date="2026-06-10",
            end_date="2026-06-11",
            travel_days=2,
            transportation="公共交通",
            accommodation="经济型酒店",
            preferences=["历史文化"],
            free_text_input="少走路",
            max_budget=None,
            budget_per_day=None,
            daily_start_time="09:00",
            daily_end_time="21:00",
            max_attractions_per_day=4,
        )
        memories = [
            SimpleNamespace(content="用户偏好历史文化", memory_type="preference"),
            SimpleNamespace(content="用户希望少走路", memory_type="habit"),
        ]

        with (
            patch("app.services.memory_service.expire_stale_memory_candidates") as expire_stale,
            patch("app.services.memory_service.list_recent_memories", return_value=memories) as list_recent,
            patch("app.services.memory_service.mark_memories_used") as mark_used,
            patch("app.services.memory_service.embed_text", side_effect=AssertionError("embedding should be skipped")),
            patch("app.services.memory_service.search_memories_by_embedding") as vector_search,
        ):
            result = retrieve_relevant_memories(db, request=request, limit=5)

        self.assertEqual(memories, result)
        list_recent.assert_called_once_with(
            db,
            limit=6,
            memory_types=["preference", "dislike", "habit", "constraint", "summary"],
            lifecycle_statuses=["active"],
        )
        expire_stale.assert_called_once_with(db)
        mark_used.assert_called_once_with(db, memories)
        vector_search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
