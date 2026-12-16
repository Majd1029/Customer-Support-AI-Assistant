"""tests/test_turkish_refusal.py — Turkish questions get a Turkish "I don't know", still detected."""
from __future__ import annotations

import pytest

from file_preparation.generation.answer_generator import _NO_ANSWER_RE, GenerationConfig, _build_prompt, _build_system_prompt

TURKISH = "Sağlanan bağlamda bu soruyu yanıtlamak için yeterli bilgi yok."
ENGLISH = "I don't have enough information in the provided context to answer this question."


@pytest.mark.parametrize("cite", [True, False])
def test_prompt_gives_both_exact_sentences(cite):
    prompt = _build_system_prompt(cite_sources=cite)
    assert TURKISH in prompt and ENGLISH in prompt


@pytest.mark.parametrize("text", [TURKISH, ENGLISH])
def test_refusal_is_detected(text):
    assert _NO_ANSWER_RE.search(text)


@pytest.mark.parametrize("text", [
    "Sun & Sun'ın genel merkezi Ankara'dadır.",
    "Bursa ofisi için telefon numarası verilmemiştir, adres ise Osmangazi'dedir.",
    "Yeterli bilgi birikimine sahip uzmanlarla çalışılır.",
])
def test_normal_turkish_answers_are_not_refusals(text):
    assert not _NO_ANSWER_RE.search(text)


def test_turkish_question_is_told_which_sentence_to_use():
    _, user = _build_prompt("Sun & Sun'ın kaç çalışanı var?", "ctx", GenerationConfig())
    assert TURKISH in user


def test_english_question_gets_no_turkish_instruction():
    _, user = _build_prompt("How many employees are there?", "ctx", GenerationConfig())
    assert TURKISH not in user
