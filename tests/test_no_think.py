"""tests/test_no_think.py - OLLAMA_NO_THINK switches off a thinking model's reasoning with its /no_think command."""
from file_preparation.generation import answer_generator as ag


class _FakeClient:
    def __init__(self):
        self.messages = None

    def chat(self, **kw):
        self.messages = kw["messages"]
        return {"message": {"content": " answer "}, "prompt_eval_count": 1, "eval_count": 1}


def _backend(monkeypatch, flag):
    monkeypatch.setattr(ag, "_OLLAMA_NO_THINK", flag)
    b = object.__new__(ag.OllamaBackend)
    b._client = _FakeClient()
    b.model = "test-model"
    b._ensure_healthy = lambda: None
    return b


def test_command_is_added_to_the_last_user_message_when_set(monkeypatch):
    b = _backend(monkeypatch, True)
    b.generate("sys", "question", ag.GenerationConfig())
    assert b._client.messages[-1]["content"].endswith("/no_think")
    assert b._client.messages[0]["content"] == "sys"


def test_nothing_changes_by_default(monkeypatch):
    b = _backend(monkeypatch, False)
    b.generate("sys", "question", ag.GenerationConfig())
    assert b._client.messages[-1]["content"] == "question"
