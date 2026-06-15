"""Tests de la detección automática de LM Studio en LLMClient."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

from llm.client import (
    DEFAULT_LMSTUDIO_HOST,
    DEFAULT_OLLAMA_HOST,
    LMSTUDIO_DUMMY_KEY,
    LLMClient,
    _is_lmstudio,
    _is_ollama,
)


def test_is_lmstudio_detects_prefix():
    assert _is_lmstudio("lm_studio/llama-3.2-3b")
    assert _is_lmstudio("lmstudio/qwen-7b")
    assert not _is_lmstudio("ollama/llama3")
    assert not _is_lmstudio("groq/llama3")


def test_is_ollama_detects_prefix():
    assert _is_ollama("ollama/llama3.2:3b")
    assert not _is_ollama("lm_studio/x")


def test_lmstudio_api_base_default():
    c = LLMClient(model="lm_studio/test")
    assert c.api_base == DEFAULT_LMSTUDIO_HOST


def test_lmstudio_api_base_from_env(monkeypatch):
    monkeypatch.setenv("LMSTUDIO_HOST", "http://192.168.1.10:1234/v1")
    c = LLMClient(model="lm_studio/test")
    assert c.api_base == "http://192.168.1.10:1234/v1"


def test_ollama_api_base_default(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    c = LLMClient(model="ollama/llama3.2:3b")
    assert c.api_base == DEFAULT_OLLAMA_HOST


def test_explicit_api_base_overrides_default():
    c = LLMClient(model="lm_studio/test", api_base="http://otro:9999/v1")
    assert c.api_base == "http://otro:9999/v1"


@patch("llm.client.completion")
def test_lmstudio_call_sends_api_key_and_base(mock_completion, tmp_path, monkeypatch):
    """Una llamada a LM Studio debe llevar api_base y api_key dummy."""
    fake = MagicMock()
    fake.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_completion.return_value = fake

    import diskcache as dc
    import llm.client as cm
    monkeypatch.setattr(cm, "llm_cache", dc.Cache(str(tmp_path / "c")))

    c = LLMClient(model="lm_studio/test", use_cache=False)
    c.ask("hola")

    kwargs = mock_completion.call_args.kwargs
    assert kwargs["api_base"] == DEFAULT_LMSTUDIO_HOST
    assert kwargs["api_key"] == LMSTUDIO_DUMMY_KEY


@patch("llm.client.completion")
def test_ollama_call_sends_api_base_no_key(mock_completion, tmp_path, monkeypatch):
    fake = MagicMock()
    fake.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_completion.return_value = fake

    import diskcache as dc
    import llm.client as cm
    monkeypatch.setattr(cm, "llm_cache", dc.Cache(str(tmp_path / "c")))

    c = LLMClient(model="ollama/llama3.2:3b", use_cache=False)
    c.ask("hola")

    kwargs = mock_completion.call_args.kwargs
    assert kwargs["api_base"] == DEFAULT_OLLAMA_HOST
    assert "api_key" not in kwargs  # Ollama no necesita
