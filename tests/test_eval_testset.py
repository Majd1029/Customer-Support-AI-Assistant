"""tests/test_eval_testset.py — shape checks for the Sun and Sun evaluation set."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = json.loads((Path(__file__).resolve().parent.parent / "eval_testset.json").read_text(encoding="utf-8"))

# Remove this marker once the team has replaced the AIESEC sample questions.
pytestmark = pytest.mark.xfail(reason="awaiting real Sun and Sun questions", strict=False)


def test_has_at_least_30_items():
    assert len(DATA) >= 30


def test_every_item_has_required_fields():
    for item in DATA:
        for key in ("question", "reference", "source"):
            assert str(item.get(key, "")).strip(), f"missing {key}: {item}"


def test_at_least_5_turkish_questions():
    assert sum(any(c in i["question"] for c in "ığüşöçİĞÜŞÖÇ") for i in DATA) >= 5


def test_no_aiesec_sample_data_left():
    blob = json.dumps(DATA, ensure_ascii=False).lower()
    assert "aiesec" not in blob and "tunisia" not in blob
