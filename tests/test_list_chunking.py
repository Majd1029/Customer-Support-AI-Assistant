"""tests/test_list_chunking.py — a list stays whole and under its heading."""
from __future__ import annotations

import pytest

from file_preparation.chunking.chunker import chunk_text_blocks, chunk_text_blocks_hierarchical
from file_processor.cleaner import clean_blocks

SERVICES = [
    "Project, incentive and grant consulting",
    "The new investment incentive system",
    "Foreign trade consulting",
    "Sustainability consulting, including carbon footprint and sustainability",
    "Digital transformation consulting",
    "Human resources consulting",
    "Compliance, including KVKK personal data protection work",
]
BLOCKS = [(0, "Services")] + [(0, f"(cid:127) {s}") for s in SERVICES]
BLOCKS.insert(5, (0, "reporting"))


def test_cleaning_keeps_short_headings_and_line_endings():
    texts = [t for _, t in clean_blocks(BLOCKS)]
    assert texts[0] == "Services"
    assert any(t.endswith("and sustainability reporting") for t in texts)
    assert texts[1].startswith("• ")


def test_cleaning_still_drops_page_numbers_and_punctuation():
    assert clean_blocks([(0, "12"), (0, "— —"), (0, "a")]) == []


@pytest.mark.parametrize("chunk", [chunk_text_blocks, chunk_text_blocks_hierarchical])
def test_whole_list_is_one_chunk_under_its_heading(chunk):
    out = [c[1] for c in chunk(clean_blocks(BLOCKS))]
    assert len(out) == 1
    assert out[0].startswith("[Services]") and all(s in out[0] for s in SERVICES)
