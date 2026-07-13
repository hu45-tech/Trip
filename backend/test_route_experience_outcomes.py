from __future__ import annotations

import asyncio
import os
import sys
import unittest
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.api.routes import trip  # noqa: E402
from app.models.schemas import TripCompletionRequest, TripPlanFeedbackRequest  # noqa: E402
from app.repositories.memory_repository import (  # noqa: E402
    MEMORY_ACTIVE,
    MEMORY_CANDIDATE,
    MEMORY_SUPPRESSED,
)
from app.services.memory_service import (  # noqa: E402
    MemoryDraft,
    ROUTE_EXPERIENCE_CANDIDATE_TTL_DAYS,
    persist_memories,
    record_trip_completion_outcome,
)
from app.services.route_experience_service import _retrieve_memory_route_experience_cards  # noqa: E402


class FakeSession:
    def __init__(self) -> None:
        self.committed = False
        self.rolled_back = False
        self.flush_count = 0

    def get(self, *_args, **_kwargs):
        return None

    def flush(self) -> None:
        self.flush_count += 1

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class RouteExperienceOutcomeTests(unittest.TestCase):
    def _persist_route(self, metadata: dict) -> dict:
        db = FakeSession()
        captured: dict = {}
        stored = SimpleNamespace(id=uuid.uuid4(), lifecycle_status=None)

        def fake_store(_db, **kwargs):
            captured.update(kwargs)
            stored.lifecycle_status = kwargs["lifecycle_status"]
            return stored

        draft = MemoryDraft(
            memory_type="route_experience",
            content="Route experience for Beijing",
            metadata=metadata,
            weight=0.65,
        )
        with (
            patch("app.services.memory_service._store_memory", side_effect=fake_store),
            patch("app.services.memory_service.embed_text", return_value=[0.0]),
            patch("app.services.memory_service.upsert_memory_embedding"),
        ):
            persist_memories(db, memories=[draft])
        return captured

    def test_generated_route_is_candidate_with_short_ttl_and_not_retrieved(self) -> None:
        captured = self._persist_route({"source": "generated_plan", "card_id": "route-1"})

        self.assertEqual(MEMORY_CANDIDATE, captured["lifecycle_status"])
        self.assertIsNotNone(captured["expires_at"])
        ttl_days = (captured["expires_at"] - datetime.now(UTC)).total_seconds() / 86400
        self.assertGreater(ttl_days, ROUTE_EXPERIENCE_CANDIDATE_TTL_DAYS - 0.1)
        self.assertLessEqual(ttl_days, ROUTE_EXPERIENCE_CANDIDATE_TTL_DAYS)

        with (
            patch("app.services.route_experience_service.list_recent_memories", return_value=[]) as recent,
            patch("app.services.route_experience_service.mark_memories_used"),
        ):
            cards = _retrieve_memory_route_experience_cards(FakeSession(), {"city": "Beijing"}, limit=3)

        self.assertEqual([], cards)
        self.assertEqual([MEMORY_ACTIVE], recent.call_args.kwargs["lifecycle_statuses"])

    def test_plan_feedback_is_recorded_as_acceptance_only(self) -> None:
        db = FakeSession()
        plan_id = uuid.uuid4()
        episode = SimpleNamespace(id=uuid.uuid4())
        record = SimpleNamespace(id=plan_id)

        with (
            patch.object(trip, "get_trip_plan", return_value=record),
            patch.object(trip, "record_feedback_memory_event", return_value=episode) as record_event,
            patch.object(trip, "extract_memories_from_feedback", return_value=[]),
            patch.object(trip, "persist_memories", return_value=[]),
            patch.object(trip, "update_user_profile_from_memories", return_value=None),
        ):
            response = asyncio.run(
                trip.submit_trip_feedback(
                    plan_id,
                    TripPlanFeedbackRequest(feedback="这份计划很合适", rating=5),
                    db,
                )
            )

        self.assertTrue(response.success)
        self.assertEqual("plan_acceptance", record_event.call_args.kwargs["source"])
        self.assertTrue(db.committed)

    def test_completed_high_rating_activates_route_memory(self) -> None:
        db = FakeSession()
        plan_id = uuid.uuid4()
        episode = SimpleNamespace(id=uuid.uuid4(), outcome={})
        captured: dict = {}
        stored = SimpleNamespace(id=uuid.uuid4(), lifecycle_status=None)
        draft = MemoryDraft(
            memory_type="route_experience",
            content="Validated route",
            metadata={"source": "trip_completion", "outcome_status": "completed_positive", "card_id": "route-2"},
            weight=0.86,
        )

        def fake_store(_db, **kwargs):
            captured.update(kwargs)
            stored.lifecycle_status = kwargs["lifecycle_status"]
            return stored

        with (
            patch("app.services.memory_service.get_or_create_memory_episode", return_value=episode),
            patch("app.services.memory_service.list_memory_items_by_trip_plan", return_value=[]),
            patch("app.services.memory_service._load_episode_scope", return_value={}),
            patch("app.services.memory_service._store_memory", side_effect=fake_store),
            patch("app.services.memory_service.embed_text", return_value=[0.0]),
            patch("app.services.memory_service.upsert_memory_embedding"),
            patch("app.services.memory_service.update_memory_episode_outcome", return_value=episode),
            patch("app.services.memory_service.create_memory_event"),
        ):
            _, stored_memories = record_trip_completion_outcome(
                db,
                trip_plan_id=plan_id,
                completed=True,
                rating=5,
                feedback="实际路线很顺",
                route_memories=[draft],
            )

        self.assertEqual(MEMORY_ACTIVE, captured["lifecycle_status"])
        self.assertIsNone(captured["expires_at"])
        self.assertEqual([stored], stored_memories)
        self.assertEqual("completed", episode.status)

    def test_completed_low_rating_suppresses_existing_route(self) -> None:
        db = FakeSession()
        plan_id = uuid.uuid4()
        episode = SimpleNamespace(id=uuid.uuid4(), outcome={})
        existing = SimpleNamespace(id=uuid.uuid4(), lifecycle_status=MEMORY_CANDIDATE)

        def fake_suppress(_db, *, memory_item):
            memory_item.lifecycle_status = MEMORY_SUPPRESSED
            return memory_item

        with (
            patch("app.services.memory_service.get_or_create_memory_episode", return_value=episode),
            patch("app.services.memory_service.list_memory_items_by_trip_plan", return_value=[existing]),
            patch("app.services.memory_service.suppress_memory_item", side_effect=fake_suppress) as suppress,
            patch("app.services.memory_service.update_memory_episode_outcome", return_value=episode),
            patch("app.services.memory_service.create_memory_event"),
            patch("app.services.memory_service.persist_memories") as persist,
        ):
            _, stored_memories = record_trip_completion_outcome(
                db,
                trip_plan_id=plan_id,
                completed=True,
                rating=2,
                feedback="实际转场太累",
                route_memories=[],
            )

        suppress.assert_called_once_with(db, memory_item=existing)
        persist.assert_not_called()
        self.assertEqual(MEMORY_SUPPRESSED, existing.lifecycle_status)
        self.assertEqual([], stored_memories)


if __name__ == "__main__":
    unittest.main()