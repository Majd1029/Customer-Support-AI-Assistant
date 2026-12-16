"""tests/test_search_size.py — enough of a document reaches the model to answer list questions."""
from __future__ import annotations

from file_processor.api import AskRequest


def test_ask_searches_ten_chunks_with_their_neighbours():
    req = AskRequest(question="q")
    assert (req.limit, req.context_window) == (10, 1)


def test_ask_leaves_room_for_a_long_list_answer():
    assert AskRequest(question="q").max_tokens == 2048
