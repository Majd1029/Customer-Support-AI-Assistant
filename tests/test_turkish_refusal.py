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


def test_turkish_question_is_told_to_answer_in_turkish_without_the_refusal_sentence():
    # Repeating the refusal sentence at the end made the model refuse questions the documents answer
    # (0 of 3 answered, against 3 of 3 without it); the system prompt already names it.
    _, user = _build_prompt("Sun & Sun'ın kaç çalışanı var?", "ctx", GenerationConfig())
    assert "Write the whole answer in Turkish" in user
    assert TURKISH not in user


def test_citation_reminder_does_not_invite_a_citation_only_answer():
    _, user = _build_prompt("Which law applies?", "ctx", GenerationConfig())
    assert "after each claim" in user
    assert "for citations" not in user


def test_english_question_gets_no_turkish_instruction():
    _, user = _build_prompt("How many employees are there?", "ctx", GenerationConfig())
    assert TURKISH not in user


def test_english_question_is_told_to_answer_in_english():
    # Turkish excerpts pulled the model into Turkish: 3 of 15 English answers without this line, 9 of 15 with it.
    _, user = _build_prompt("Which costs are not supported?", "ctx", GenerationConfig())
    assert "Write the whole answer in English" in user
    _, turkish = _build_prompt("Hangi giderler desteklenmiyor?", "ctx", GenerationConfig())
    assert "in English" not in turkish
