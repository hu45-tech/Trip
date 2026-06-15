"""Unit tests for the graph-level Memory Curator Agent."""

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

from app.models.schemas import TripRequest  # noqa: E402
from app.services.memory_curator_agent import (  # noqa: E402
    MemoryConflict,
    MemoryConflictDecision,
    MemoryCuratorLLMOutput,
    MemoryWeightAdjustment,
    curate_memory_context,
)


def _request(**overrides):
    data = {
        "city": "北京",
        "start_date": "2026-06-10",
        "end_date": "2026-06-12",
        "travel_days": 3,
        "transportation": "公共交通",
        "accommodation": "经济型酒店",
        "preferences": ["历史文化"],
        "free_text_input": "",
    }
    data.update(overrides)
    return TripRequest(**data)


def _candidate(memory_id: str, content: str, *, memory_type: str = "habit", source: str = "edit", weight: float = 0.9):
    return {
        "memory_id": memory_id,
        "memory_type": memory_type,
        "content": content,
        "source": source,
        "signal": memory_id,
        "weight": weight,
        "created_at": "2026-01-01T00:00:00",
        "source_trip_plan_id": "trip-1",
    }


class MemoryCuratorAgentTests(unittest.TestCase):
    def test_llm_conflict_output_is_sanitized_and_rendered(self):
        output = MemoryCuratorLLMOutput(
            conflicts=[
                MemoryConflict(
                    conflict_id="c1",
                    left_memory_id="relaxed",
                    right_memory_id="dense",
                    conflict_type="pace_conflict",
                    reason="轻松节奏和高密度行程冲突",
                )
            ],
            decisions=[
                MemoryConflictDecision(
                    conflict_id="c1",
                    action="keep_left",
                    kept_memory_ids=["relaxed"],
                    suppressed_memory_ids=["dense"],
                    note="本次请求强调少走路",
                )
            ],
            weight_adjustments=[
                MemoryWeightAdjustment(memory_id="dense", adjusted_weight=0.2, reason="与当前轻松语境不符")
            ],
        )

        with (
            patch("app.services.memory_curator_agent.get_settings", return_value=SimpleNamespace(memory_curator_use_llm=True, llm_api_key="k", llm_model="m", llm_base_url="u", memory_curator_model="", memory_curator_min_weight=0.15)),
            patch("app.services.memory_curator_agent._call_memory_curator_llm", return_value=output),
        ):
            result = curate_memory_context(
                request=_request(free_text_input="希望轻松一点，少走路"),
                memory_candidates=[
                    _candidate("relaxed", "用户偏好轻松节奏，少走路。"),
                    _candidate("dense", "用户愿意增加景点数量，能够接受更充实的行程安排。"),
                ],
            )

        self.assertEqual(result.evaluation_mode, "llm")
        self.assertEqual(len(result.conflicts), 1)
        self.assertEqual(result.suppressed_memories[0]["memory_id"], "dense")
        self.assertIn("用户偏好轻松节奏", result.prompt_summary)

    def test_current_request_priority_downweights_conflicting_culture_dislike(self):
        with patch("app.services.memory_curator_agent.get_settings", return_value=SimpleNamespace(memory_curator_use_llm=False, llm_api_key="", memory_curator_min_weight=0.15)):
            result = curate_memory_context(
                request=_request(preferences=["历史文化"], free_text_input="多安排博物馆"),
                memory_candidates=[
                    _candidate(
                        "avoid_culture",
                        "用户会主动减少历史文化类景点，说明不喜欢过于密集的文化参观安排。",
                        memory_type="dislike",
                        source="edit",
                        weight=0.88,
                    )
                ],
            )

        self.assertEqual(result.evaluation_mode, "fallback")
        self.assertEqual(result.weight_adjustments[0].memory_id, "avoid_culture")
        self.assertLess(result.selected_memories[0]["adjusted_weight"], 0.88)

    def test_weak_request_memory_is_downweighted_not_deleted(self):
        with patch("app.services.memory_curator_agent.get_settings", return_value=SimpleNamespace(memory_curator_use_llm=False, llm_api_key="", memory_curator_min_weight=0.15)):
            result = curate_memory_context(
                request=_request(),
                memory_candidates=[
                    _candidate("single_request", "用户偏好历史文化。", memory_type="preference", source="request", weight=0.9)
                ],
            )

        self.assertEqual(result.selected_memories[0]["memory_id"], "single_request")
        self.assertLess(result.selected_memories[0]["adjusted_weight"], 0.9)
        self.assertEqual(result.suppressed_memories, [])

    def test_bad_llm_falls_back_to_rule_curator(self):
        with (
            patch("app.services.memory_curator_agent.get_settings", return_value=SimpleNamespace(memory_curator_use_llm=True, llm_api_key="k", llm_model="m", llm_base_url="u", memory_curator_model="", memory_curator_min_weight=0.15)),
            patch("app.services.memory_curator_agent._call_memory_curator_llm", side_effect=ValueError("bad json")),
        ):
            result = curate_memory_context(
                request=_request(),
                memory_candidates=[_candidate("relaxed", "用户偏好轻松节奏，少走路。")],
            )

        self.assertEqual(result.evaluation_mode, "fallback")
        self.assertIn("bad json", result.diagnostics["reason"])
        self.assertIn("用户偏好轻松节奏", result.prompt_summary)


if __name__ == "__main__":
    unittest.main()
