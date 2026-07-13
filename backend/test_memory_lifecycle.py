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

from app.repositories.memory_repository import (  # noqa: E402
    MEMORY_ACTIVE,
    MEMORY_CANDIDATE,
)
from app.models.schemas import TripRequest  # noqa: E402
from app.services.memory_service import (  # noqa: E402
    _promote_memory_items,
    record_episode_edit_outcome,
    record_generation_memory_events,
)

class FakeSession:
    def __init__(self) -> None:
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1


def make_memory(*, episode_id: str, explicit_feedback: bool = False):
    return SimpleNamespace(
        id=uuid.uuid4(),
        memory_type="habit",
        lifecycle_status=MEMORY_CANDIDATE,
        meta={
            "source": "feedback" if explicit_feedback else "request",
            "signal": "prefer_less_walking",
            "episode_id": episode_id,
            "explicit_feedback": explicit_feedback,
        },
        supporting_episode_ids=[episode_id],
        promoted_at=None,
        expires_at=object(),
        evidence_count=1,
        last_confirmed_at=None,
    )


class MemoryLifecycleTests(unittest.TestCase):
    def test_single_request_evidence_remains_candidate(self) -> None:
        db = FakeSession()
        memory = make_memory(episode_id="episode-1")

        with (
            patch("app.services.memory_service.expire_stale_memory_candidates"),
            patch("app.services.memory_service.list_memory_items_by_signal", return_value=[memory]),
        ):
            promoted = _promote_memory_items(db, [memory])

        self.assertEqual([], promoted)
        self.assertEqual(MEMORY_CANDIDATE, memory.lifecycle_status)
        self.assertEqual(0, db.flush_count)

    def test_repeated_signal_in_two_episodes_promotes_group(self) -> None:
        db = FakeSession()
        first = make_memory(episode_id="episode-1")
        second = make_memory(episode_id="episode-2")

        with (
            patch("app.services.memory_service.expire_stale_memory_candidates"),
            patch("app.services.memory_service.list_memory_items_by_signal", return_value=[first, second]),
        ):
            promoted = _promote_memory_items(db, [second])

        self.assertEqual([second], promoted)
        self.assertEqual(MEMORY_ACTIVE, first.lifecycle_status)
        self.assertEqual(MEMORY_ACTIVE, second.lifecycle_status)
        self.assertEqual(["episode-1", "episode-2"], second.supporting_episode_ids)
        self.assertEqual(2, second.evidence_count)
        self.assertEqual(1, db.flush_count)

    def test_explicit_feedback_promotes_single_episode(self) -> None:
        db = FakeSession()
        memory = make_memory(episode_id="episode-1", explicit_feedback=True)

        with (
            patch("app.services.memory_service.expire_stale_memory_candidates"),
            patch("app.services.memory_service.list_memory_items_by_signal", return_value=[memory]),
        ):
            promoted = _promote_memory_items(db, [memory])

        self.assertEqual([memory], promoted)
        self.assertEqual(MEMORY_ACTIVE, memory.lifecycle_status)
        self.assertIsNotNone(memory.last_confirmed_at)
        self.assertEqual("explicit_feedback", memory.meta["lifecycle_reason"])

    def test_generation_records_request_save_and_feedback_events(self) -> None:
        db = FakeSession()
        trip_plan_id = uuid.uuid4()
        episode = SimpleNamespace(id=uuid.uuid4())
        events = []
        request = TripRequest(
            city="Beijing",
            start_date="2026-07-20",
            end_date="2026-07-21",
            travel_days=2,
            transportation="transit",
            accommodation="budget hotel",
            user_plan_feedback="please reduce walking",
        )

        with (
            patch("app.services.memory_service.get_or_create_memory_episode", return_value=episode),
            patch("app.services.memory_service.create_memory_event", side_effect=lambda *args, **kwargs: events.append(kwargs)),
        ):
            actual_episode = record_generation_memory_events(
                db,
                trip_plan_id=trip_plan_id,
                request=request,
                plan_version=1,
            )

        self.assertIs(episode, actual_episode)
        self.assertEqual(
            ["request_submitted", "plan_saved", "feedback_submitted"],
            [event["event_type"] for event in events],
        )
        self.assertTrue(all(event["trip_plan_id"] == trip_plan_id for event in events))

    def test_edit_outcome_is_compact_and_written_to_episode(self) -> None:
        db = FakeSession()
        trip_plan_id = uuid.uuid4()
        episode = SimpleNamespace(id=uuid.uuid4())
        previous_plan = SimpleNamespace(
            days=[
                SimpleNamespace(
                    attractions=[SimpleNamespace(name="Museum"), SimpleNamespace(name="Market")],
                    total_duration=420,
                )
            ]
        )
        updated_plan = SimpleNamespace(
            days=[
                SimpleNamespace(
                    attractions=[SimpleNamespace(name="Museum"), SimpleNamespace(name="Park")],
                    total_duration=300,
                )
            ]
        )
        captured = {}
        events = []

        with (
            patch("app.services.memory_service.get_or_create_memory_episode", return_value=episode),
            patch(
                "app.services.memory_service.update_memory_episode_outcome",
                side_effect=lambda *args, **kwargs: captured.update(kwargs) or episode,
            ),
            patch("app.services.memory_service.create_memory_event", side_effect=lambda *args, **kwargs: events.append(kwargs)),
        ):
            result = record_episode_edit_outcome(
                db,
                trip_plan_id=trip_plan_id,
                previous_plan=previous_plan,
                updated_plan=updated_plan,
                plan_version=2,
                note="prefer shorter walking",
            )

        self.assertIs(episode, result)
        outcome = captured["outcome"]
        self.assertEqual("structural_edit", outcome["change_kind"])
        self.assertEqual(["Park"], outcome["attractions"]["added"])
        self.assertEqual(["Market"], outcome["attractions"]["removed"])
        self.assertEqual(-120, outcome["duration_minutes"]["delta"])
        self.assertEqual("episode_outcome_recorded", events[0]["event_type"])


if __name__ == "__main__":
    unittest.main()