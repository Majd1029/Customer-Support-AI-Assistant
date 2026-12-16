"""tests/test_generation_error.py — a failed LLM call is shown, never a blank answer."""
from __future__ import annotations

import asyncio
from unittest.mock import patch

from file_preparation.rag_graph import nodes
from file_preparation.rag_graph.state import RAGState


class _BrokenBackend:
    model = "gone"

    def stream(self, *args, **kwargs):
        raise RuntimeError("model_not_found")
        yield  # pragma: no cover


def _generate():
    events: list[dict] = []
    with patch("file_preparation.generation.get_generator") as get, \
         patch.object(nodes, "_writer", lambda: events.append):
        get.return_value._pick_backend.return_value = (_BrokenBackend(), "groq")
        out = asyncio.run(nodes.generate_node({"question": "q", "context_text": "ctx", "sources": []}))
    return out, events


def test_failure_produces_a_visible_message():
    out, events = _generate()
    text = "".join(e["content"] for e in events if e["type"] == "token")
    assert "could not generate an answer" in text
    assert out["answer"] == text
    assert out["generation_error"] and out["sources"] == [] and out["citation_count"] == 0


def test_failure_is_marked_fail_without_escalating():
    out, _ = _generate()
    with patch.object(nodes, "_notify_async") as notify:
        verdict = nodes.verdict_node({**out, "support_mode": True})
    assert verdict["eval_verdict"] == "fail" and verdict["escalated"] is False
    notify.assert_not_called()


def test_state_declares_the_error_key():
    assert "generation_error" in RAGState.__annotations__
