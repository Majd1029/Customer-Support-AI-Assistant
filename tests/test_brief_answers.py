"""tests/test_brief_answers.py — answers are short, translated and without repeats."""
from __future__ import annotations

import pytest

from file_preparation.generation.answer_generator import (
    CUSTOMER_SUPPORT_PERSONA,
    GenerationConfig,
    _build_prompt,
)


@pytest.mark.parametrize("cite", [True, False])
def test_instructions_ask_for_a_brief_answer_without_repeats(cite):
    system, user = _build_prompt("q", "ctx", GenerationConfig(cite_sources=cite, persona=CUSTOMER_SUPPORT_PERSONA))
    prompt = f"{system}\n{user}".lower()
    assert "brief" in prompt and "only once" in prompt
    assert "thorough" not in prompt and "detailed" not in prompt


def test_turkish_question_is_answered_wholly_in_turkish():
    _, user = _build_prompt("Sun & Sun hangi hizmetleri veriyor? Açıklayın.", "ctx", GenerationConfig())
    assert "whole answer in Turkish" in user


def test_english_question_is_not_forced_into_turkish():
    _, user = _build_prompt("What services are offered?", "ctx", GenerationConfig())
    assert "answer in Turkish" not in user


@pytest.mark.parametrize("question", [
    "Sun & Sun hangi hizmetleri veriyor?",
    "Sun & Sun ofisi nerede?",
    "telefon numarasi nedir",
])
def test_turkish_without_turkish_only_letters_is_recognised(question):
    _, user = _build_prompt(question, "ctx", GenerationConfig())
    assert "whole answer in Turkish" in user


def test_instructions_keep_different_lists_apart():
    system, _ = _build_prompt("q", "ctx", GenerationConfig())
    assert "several lists" in system
