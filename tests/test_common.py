"""get_model() must only send Ollama settings to Ollama models."""

import pytest

from common import get_model


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)


def test_default_model_uses_local_ollama():
    model = get_model()
    assert model.model_id == "ollama_chat/qwen2.5:3b"
    assert model.api_base == "http://localhost:11434"
    assert model.kwargs["num_ctx"] == 8192


def test_ollama_server_can_be_changed(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "http://example.test:1234")
    assert get_model().api_base == "http://example.test:1234"


def test_cloud_model_does_not_get_ollama_settings(monkeypatch):
    monkeypatch.setenv("MODEL_ID", "openai/some-model")
    # Set on purpose: an Ollama address must not leak into a cloud model.
    monkeypatch.setenv("OLLAMA_API_BASE", "http://example.test:1234")
    model = get_model()
    assert model.api_base is None
    assert "num_ctx" not in model.kwargs
    assert model.kwargs["temperature"] == 0
