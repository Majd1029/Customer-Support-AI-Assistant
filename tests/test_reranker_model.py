"""tests/test_reranker_model.py - the local re-ranker model is chosen by RERANKER_MODEL; Jina stays the default."""
import importlib

from file_preparation.retrieval import reranker


def test_default_model_is_unchanged(monkeypatch):
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    importlib.reload(reranker)
    assert reranker._RERANKER_HF_NAME == "jinaai/jina-reranker-v2-base-multilingual"


def test_model_can_be_chosen_by_setting(monkeypatch):
    monkeypatch.setenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    importlib.reload(reranker)
    assert reranker._RERANKER_HF_NAME == "BAAI/bge-reranker-v2-m3"
    monkeypatch.delenv("RERANKER_MODEL")
    importlib.reload(reranker)
