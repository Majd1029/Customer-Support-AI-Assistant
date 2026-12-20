"""tests/test_question_language.py - which language a question is in decides which language reminder it gets."""
import pytest

from file_preparation.generation.answer_generator import GenerationConfig, _build_prompt, _question_language


@pytest.mark.parametrize("question", [
    "Görünür Alanlar düzenleyicisini kimler kullanabilir?",   # no ı/ğ/ş: was treated as English
    "Lusha'da ne zaman kredi tüketilir?",
    "telefon numarasi nedir",
    "Sun & Sun hangi hizmetleri veriyor?",
    "ERP'de kaç rol vardır ve nelerdir?",
    "Sözleşme sonrası değişiklik talepleri hangi form ile sunulur?",
])
def test_turkish_questions(question):
    assert _question_language(question) == "tr"


@pytest.mark.parametrize("question", [
    "What does the smart agriculture application checklist ask about drone (İHA) applications?",  # İ: was treated as Turkish
    "What are Sun & Sun's working hours?",
    "Which signatures can be chosen when sending an ERP email campaign?",
    "Can a sales rep delete leads in the ERP?",
    "How many support areas does sundanismanlik.net list?",
])
def test_english_questions(question):
    assert _question_language(question) == "en"


@pytest.mark.parametrize("question", ["BSY-A?", "Sun & Sun", "13", ""])
def test_unclear_questions_get_no_language_reminder(question):
    assert _question_language(question) == ""
    _, user = _build_prompt(question, "ctx", GenerationConfig())
    assert "Write the whole answer in" not in user
