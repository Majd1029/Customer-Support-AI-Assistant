"""tests/test_refusal_verdict.py — "I don't know" is not reported as a failed answer."""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from file_preparation.rag_graph import nodes

REFUSAL = {"no_answer": True, "answer": "I don't have enough information in the provided context to answer this question."}


@pytest.mark.parametrize("alignment", [0.1, 0.7, None])
def test_refusal_gets_its_own_verdict(alignment):
    out = nodes.verdict_node({**REFUSAL, "alignment_score": alignment, "confidence_score": 0.0})
    assert out["eval_verdict"] == "no_answer"


def test_refusal_is_not_judged():
    with patch("file_preparation.evaluation.judge.judge_answer") as judge:
        assert asyncio.run(nodes.judge_node({**REFUSAL, "judge": True})) == {}
    judge.assert_not_called()


def test_refusal_still_escalates():
    with patch.object(nodes, "_notify_async") as notify:
        out = nodes.verdict_node({**REFUSAL, "support_mode": True})
    assert out["escalated"] is True
    notify.assert_called_once()


def test_bad_answer_still_fails():
    out = nodes.verdict_node({"no_answer": False, "alignment_score": 0.1})
    assert out["eval_verdict"] == "off_topic"
