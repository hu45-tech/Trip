from __future__ import annotations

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

from app.repositories.memory_repository import (  # noqa: E402
    MEMORY_ACTIVE,
    MEMORY_CANDIDATE,
    MEMORY_SUPPRESSED,
)
from app.services.memory_management_service import (  # noqa: E402
    _memory_view_payload,
    confirm_user_memory,
    correct_user_memory,
    restore_user_memory,
)


class FakeSession:
    pass


def make_memory(
    *,
    lifecycle_status: str = MEMORY_CANDIDATE,
    suppression_reason: str | None = None,
):
    plan_id = uuid.uuid4()
    episode_id = uuid.uuid4()
    metadata = {
        "source": "request",
        "signal": "prefer_quiet_hotel",
        "episode_id": str(episode_id),
        "scope": {"city": "Beijing"},
    }
    if suppression_reason is not None:
        metadata["suppression_reason"] = suppression_reason
    return SimpleNamespace(
        id=uuid.uuid4(),
        memory_type="preference",
        content="Prefer quiet hotels",
        source_trip_plan_id=plan_id,
        meta=metadata,
        weight=0.9,
        lifecycle_status=lifecycle_status,
        supporting_episode_ids=[str(episode_id)],
        evidence_count=1,
        promoted_at=None,
        suppressed_at=datetime.now(UTC) if lifecycle_status == MEMORY_SUPPRESSED else None,
        expires_at=object(),
        last_confirmed_at=None,
        created_at=datetime.now(UTC),
        last_used_at=None,
    )


def mutate_memory(*args, **kwargs):
    memory = kwargs["memory_item"]
    memory.content = kwargs["content"]
    memory.meta = kwargs["metadata"]
    memory.source_trip_plan_id = kwargs["source_trip_plan_id"]
    memory.lifecycle_status = kwargs["lifecycle_status"]
    memory.last_confirmed_at = kwargs.get("last_confirmed_at")
    return memory


class MemoryManagementTests(unittest.TestCase):
    def test_confirm_promotes_candidate_and_records_explicit_event(self) -> None:
        memory = make_memory()
        episode = SimpleNamespace(id=uuid.uuid4(), trip_plan_id=memory.source_trip_plan_id)
        events = []

        with (
            patch("app.services.memory_management_service.get_memory_item", return_value=memory),
            patch("app.services.memory_management_service.update_memory_item", side_effect=mutate_memory),
            patch("app.services.memory_management_service.get_or_create_memory_episode", return_value=episode),
            patch(
                "app.services.memory_management_service.create_memory_event",
                side_effect=lambda *args, **kwargs: events.append(kwargs),
            ),
            patch("app.services.memory_management_service.rebuild_user_profile_from_active_memories") as rebuild,
        ):
            result = confirm_user_memory(FakeSession(), memory_item_id=memory.id)

        self.assertIs(result, memory)
        self.assertEqual(MEMORY_ACTIVE, memory.lifecycle_status)
        self.assertTrue(memory.meta["explicit_feedback"])
        self.assertEqual("user_confirmed", memory.meta["lifecycle_reason"])
        self.assertIsNone(memory.expires_at)
        self.assertEqual("memory_confirmed", events[0]["event_type"])
        rebuild.assert_called_once()

    def test_correction_suppresses_old_memory_and_creates_active_replacement(self) -> None:
        memory = make_memory(lifecycle_status=MEMORY_ACTIVE)
        episode = SimpleNamespace(id=uuid.uuid4(), trip_plan_id=memory.source_trip_plan_id)
        replacement = make_memory(lifecycle_status=MEMORY_ACTIVE)
        replacement.id = uuid.uuid4()
        captured = {}

        def create_replacement(*args, **kwargs):
            captured.update(kwargs)
            replacement.content = kwargs["content"]
            replacement.meta = kwargs["metadata"]
            replacement.supporting_episode_ids = kwargs["supporting_episode_ids"]
            return replacement

        with (
            patch("app.services.memory_management_service.get_memory_item", return_value=memory),
            patch("app.services.memory_management_service.get_or_create_memory_episode", return_value=episode),
            patch("app.services.memory_management_service.suppress_memory_item") as suppress,
            patch("app.services.memory_management_service.create_memory_item", side_effect=create_replacement),
            patch("app.services.memory_management_service.embed_text", return_value=[0.25, 0.75]),
            patch("app.services.memory_management_service.upsert_memory_embedding") as upsert_embedding,
            patch("app.services.memory_management_service.create_memory_event") as create_event,
            patch("app.services.memory_management_service.rebuild_user_profile_from_active_memories") as rebuild,
        ):
            result = correct_user_memory(
                FakeSession(),
                memory_item_id=memory.id,
                content="  Prefer quiet boutique hotels  ",
                scope="All trips",
            )

        self.assertIs(result, replacement)
        suppress.assert_called_once_with(unittest.mock.ANY, memory_item=memory)
        self.assertEqual("Prefer quiet boutique hotels", replacement.content)
        self.assertEqual("user_correction", replacement.meta["source"])
        self.assertEqual("All trips", replacement.meta["user_scope"])
        self.assertEqual(str(replacement.id), memory.meta["replacement_memory_id"])
        self.assertIn(str(episode.id), replacement.supporting_episode_ids)
        upsert_embedding.assert_called_once_with(
            unittest.mock.ANY,
            memory_item_id=replacement.id,
            embedding=[0.25, 0.75],
        )
        self.assertEqual("memory_corrected", create_event.call_args.kwargs["event_type"])
        rebuild.assert_called_once()

    def test_restore_only_allows_user_deleted_memory(self) -> None:
        memory = make_memory(
            lifecycle_status=MEMORY_SUPPRESSED,
            suppression_reason="user_deleted",
        )
        episode = SimpleNamespace(id=uuid.uuid4(), trip_plan_id=memory.source_trip_plan_id)

        with (
            patch("app.services.memory_management_service.get_memory_item", return_value=memory),
            patch("app.services.memory_management_service.update_memory_item", side_effect=mutate_memory),
            patch("app.services.memory_management_service.get_or_create_memory_episode", return_value=episode),
            patch("app.services.memory_management_service.create_memory_event") as create_event,
            patch("app.services.memory_management_service.rebuild_user_profile_from_active_memories") as rebuild,
        ):
            result = restore_user_memory(FakeSession(), memory_item_id=memory.id)

        self.assertIs(result, memory)
        self.assertEqual(MEMORY_ACTIVE, memory.lifecycle_status)
        self.assertNotIn("suppression_reason", memory.meta)
        self.assertIsNone(memory.suppressed_at)
        self.assertEqual("memory_restored", create_event.call_args.kwargs["event_type"])
        rebuild.assert_called_once()

    def test_restore_rejects_memory_suppressed_by_correction(self) -> None:
        memory = make_memory(
            lifecycle_status=MEMORY_SUPPRESSED,
            suppression_reason="user_corrected",
        )

        with patch("app.services.memory_management_service.get_memory_item", return_value=memory):
            with self.assertRaises(ValueError):
                restore_user_memory(FakeSession(), memory_item_id=memory.id)

    def test_detail_projection_exposes_evidence_and_change_timeline(self) -> None:
        memory = make_memory(lifecycle_status=MEMORY_ACTIVE)
        episode_id = uuid.UUID(memory.supporting_episode_ids[0])
        event = SimpleNamespace(
            id=uuid.uuid4(),
            event_type="memory_confirmed",
            source="memory_management",
            polarity="positive",
            created_at=datetime.now(UTC),
            memory_item_id=memory.id,
        )
        episode = SimpleNamespace(
            id=episode_id,
            trip_plan_id=memory.source_trip_plan_id,
            trip_plan=SimpleNamespace(city="Beijing"),
            started_at=datetime.now(UTC),
            events=[event],
        )

        payload = _memory_view_payload(
            memory,
            episode_map={str(episode.id): episode},
            include_timeline=True,
        )

        self.assertEqual("soft_preference", payload["category"])
        self.assertEqual("Beijing", payload["evidence"][0]["city"])
        self.assertEqual("memory_confirmed", payload["timeline"][0]["event_type"])
        self.assertTrue(payload["can_delete"])


if __name__ == "__main__":
    unittest.main()
