from __future__ import annotations

import os
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.api.routes import trip  # noqa: E402
from app.models.schemas import TripRequest  # noqa: E402


class FakeSession:
    def __init__(self) -> None:
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


class TripMemoryBackgroundTests(unittest.TestCase):
    def test_generation_memory_task_uses_own_session_and_commits(self) -> None:
        db = FakeSession()
        source_trip_plan_id = uuid.uuid4()
        request = TripRequest(
            city="北京",
            start_date="2026-06-10",
            end_date="2026-06-11",
            travel_days=2,
            transportation="公共交通",
            accommodation="经济型酒店",
            preferences=["历史文化", "美食"],
            free_text_input="少走路",
        )
        persist_calls = []

        def fake_persist(session, *, memories, source_trip_plan_id, episode_id=None):
            persist_calls.append(
                {
                    "session": session,
                    "memory_count": len(memories),
                    "source_trip_plan_id": source_trip_plan_id,
                }
            )
            return list(memories)

        with (
            patch.object(trip, "SessionLocal", return_value=db),
            patch.object(trip, "persist_memories", side_effect=fake_persist),
            patch.object(trip, "update_user_profile_from_memories", return_value=object()) as update_profile,
        ):
            trip._persist_generation_memories_task(request.model_dump(), source_trip_plan_id)

        self.assertTrue(db.committed)
        self.assertFalse(db.rolled_back)
        self.assertTrue(db.closed)
        self.assertEqual(2, len(persist_calls))
        self.assertTrue(persist_calls[0]["memory_count"] > 0)
        self.assertEqual(source_trip_plan_id, persist_calls[0]["source_trip_plan_id"])
        self.assertIs(persist_calls[0]["session"], db)
        update_profile.assert_called_once()

    def test_generation_memory_task_caps_persisted_memory_counts(self) -> None:
        db = FakeSession()
        source_trip_plan_id = uuid.uuid4()
        request = TripRequest(
            city="Beijing",
            start_date="2026-06-10",
            end_date="2026-06-11",
            travel_days=2,
            transportation="transit",
            accommodation="budget hotel",
            preferences=["history", "food"],
            free_text_input="less walking",
        )
        request_memories = [
            SimpleNamespace(memory_type="preference", content=f"request-{idx}", metadata={}, weight=idx)
            for idx in range(6)
        ]
        preview_memories = [
            SimpleNamespace(memory_type="summary", content=f"preview-{idx}", metadata={}, weight=idx)
            for idx in range(4)
        ]
        persist_calls = []

        def fake_persist(session, *, memories, source_trip_plan_id, episode_id=None):
            persist_calls.append(list(memories))
            return list(memories)

        with (
            patch.object(trip, "SessionLocal", return_value=db),
            patch.object(trip, "extract_memories_from_request", return_value=request_memories),
            patch.object(trip, "extract_memories_from_plan_preview", return_value=preview_memories),
            patch.object(trip, "persist_memories", side_effect=fake_persist),
            patch.object(trip, "update_user_profile_from_memories", return_value=object()),
        ):
            trip._persist_generation_memories_task(request.model_dump(), source_trip_plan_id)

        self.assertEqual(3, len(persist_calls[0]))
        self.assertEqual(["request-5", "request-4", "request-3"], [item.content for item in persist_calls[0]])
        self.assertEqual(2, len(persist_calls[1]))
        self.assertEqual(["preview-3", "preview-2"], [item.content for item in persist_calls[1]])


if __name__ == "__main__":
    unittest.main()
