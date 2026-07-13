from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("DEBUG", "false")

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.models.schemas import TripRequest  # noqa: E402
from app.services.outcome_curator_service import curate_edit_outcome  # noqa: E402


def attraction(name: str, *, category: str = "景点", description: str = ""):
    return SimpleNamespace(name=name, category=category, description=description)


def plan(items, *, duration: int = 300, accommodation: str = "经济型"):
    return SimpleNamespace(
        days=[
            SimpleNamespace(
                attractions=list(items),
                total_duration=duration,
                hotel=None,
                accommodation=accommodation,
            )
        ],
        overall_suggestions="",
    )


def request() -> TripRequest:
    return TripRequest(
        city="北京",
        start_date="2026-07-20",
        end_date="2026-07-21",
        travel_days=2,
        transportation="公共交通",
        accommodation="经济型酒店",
    )


class OutcomeCuratorTests(unittest.TestCase):
    def test_user_edit_becomes_learnable_outcome_evidence(self) -> None:
        previous = plan(
            [
                attraction("故宫博物院", description="历史文化景点"),
                attraction("北海公园", description="自然公园"),
            ],
            duration=420,
        )
        user_edit = plan([attraction("北海公园", description="自然公园")], duration=300)

        result = curate_edit_outcome(
            request=request(),
            previous_plan=previous,
            user_edit_intent=user_edit,
            applied_plan=user_edit,
            note=None,
        )

        self.assertTrue(result.memory_drafts)
        self.assertTrue(all(draft.metadata["source"] == "outcome" for draft in result.memory_drafts))
        self.assertTrue(all(draft.metadata["attribution"] == "user_edit" for draft in result.memory_drafts))
        self.assertIn("故宫博物院", result.projection["user_edit_intent"]["attractions"]["removed"])
        self.assertFalse(result.projection["system_adjustments"]["changed"])

    def test_scheduler_only_adjustment_is_audited_but_not_learned(self) -> None:
        original = plan([attraction("故宫博物院"), attraction("北海公园")], duration=360)
        scheduler_adjusted = plan([attraction("故宫博物院")], duration=280)

        result = curate_edit_outcome(
            request=request(),
            previous_plan=original,
            user_edit_intent=original,
            applied_plan=scheduler_adjusted,
            note=None,
        )

        self.assertEqual([], result.memory_drafts)
        system_signal = next(signal for signal in result.signals if signal.signal == "system_adjustment")
        self.assertFalse(system_signal.learnable)
        self.assertTrue(result.projection["system_adjustments"]["changed"])

    def test_explicit_note_is_marked_as_explicit_feedback(self) -> None:
        original = plan([attraction("故宫博物院")])

        result = curate_edit_outcome(
            request=request(),
            previous_plan=original,
            user_edit_intent=original,
            applied_plan=original,
            note="少走路",
        )

        self.assertTrue(result.memory_drafts)
        self.assertTrue(any(draft.metadata.get("explicit_feedback") for draft in result.memory_drafts))
        self.assertTrue(all(draft.metadata["source"] == "outcome" for draft in result.memory_drafts))


if __name__ == "__main__":
    unittest.main()