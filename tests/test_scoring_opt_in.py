"""tests/test_scoring_opt_in.py — the multi-call LLM judge runs only when asked for."""
from __future__ import annotations

import pytest

from file_preparation.rag_graph.graph import _route_after_score


@pytest.mark.parametrize("scores", [
    {"alignment_score": 0.2, "confidence_score": 0.1},
    {"alignment_score": 0.64, "confidence_score": 0.72},
    {},
])
def test_borderline_answers_are_not_judged_automatically(scores):
    assert _route_after_score(scores) == "verdict_node"


def test_judge_runs_when_requested():
    assert _route_after_score({"judge": True}) == "judge_node"
