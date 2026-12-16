"""tests/test_followup_rewrite.py — follow-ups are never padded with words from old answers."""
from __future__ import annotations

from types import SimpleNamespace

from file_preparation.memory.rewriter import rewrite_query

TURNS = [
    SimpleNamespace(role="user", content="Where is the head office?", token_count=6),
    SimpleNamespace(role="assistant", content="Orion Plaza, Ankara [Source: a.pdf]. Additionally a mobile.", token_count=12),
]


class _Client:
    def __init__(self, reply=None, error=None):
        def create(**_):
            if error:
                raise error
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_follow_up_uses_the_model_rewrite():
    out = rewrite_query("How many people work there?", TURNS, groq_client=_Client("How many people work at the head office?"))
    assert out == ("How many people work at the head office?", "llm")


def test_without_a_model_only_the_previous_question_is_added():
    text, tier = rewrite_query("And their phone?", TURNS)
    assert text == "And their phone? (follow-up to: Where is the head office?)"
    assert tier == "context"


def test_a_failed_model_call_falls_back_the_same_way():
    text, tier = rewrite_query("And their fax?", TURNS, groq_client=_Client(error=RuntimeError("429")))
    assert tier == "context" and "Source" not in text and "Additionally" not in text


def test_a_complete_question_is_left_alone():
    question = "What is the phone number of the Izmir office in Turkey?"
    assert rewrite_query(question, TURNS) == (question, "skip")


def test_a_question_the_model_leaves_unchanged_is_not_padded():
    assert rewrite_query("Where is Konya?", TURNS, groq_client=_Client("Where is Konya?")) == ("Where is Konya?", "llm")
