"""Tests del LLMClient con mocking — no llama a ningún proveedor real."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from llm.client import LLMClient, _make_key


def test_key_deterministic():
    k1 = _make_key("ollama/llama3.2:3b", [{"role": "user", "content": "hi"}], temperature=0.7)
    k2 = _make_key("ollama/llama3.2:3b", [{"role": "user", "content": "hi"}], temperature=0.7)
    assert k1 == k2


def test_key_differs_on_message():
    k1 = _make_key("m", [{"role": "user", "content": "a"}])
    k2 = _make_key("m", [{"role": "user", "content": "b"}])
    assert k1 != k2


def test_key_differs_on_temperature():
    msgs = [{"role": "user", "content": "x"}]
    assert _make_key("m", msgs, temperature=0.5) != _make_key("m", msgs, temperature=0.9)


@patch("llm.client.completion")
def test_chat_hits_cache_second_call(mock_completion, tmp_path, monkeypatch):
    """Una segunda llamada idéntica debe devolver de caché sin invocar al proveedor."""
    fake_resp = MagicMock()
    fake_resp.choices = [MagicMock(message=MagicMock(content="hola respuesta"))]
    mock_completion.return_value = fake_resp

    # caché aislada para este test
    import diskcache as dc
    import llm.client as client_mod
    test_cache = dc.Cache(str(tmp_path / "cache"))
    monkeypatch.setattr(client_mod, "llm_cache", test_cache)

    c = LLMClient(model="ollama/test", temperature=0.5, use_cache=True)
    out1 = c.chat([{"role": "user", "content": "test"}])
    out2 = c.chat([{"role": "user", "content": "test"}])

    assert out1 == out2 == "hola respuesta"
    assert mock_completion.call_count == 1
    assert c.stats["cache_hits"] == 1


@patch("llm.client.completion")
def test_ask_shortcut(mock_completion):
    fake = MagicMock()
    fake.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_completion.return_value = fake

    c = LLMClient(model="ollama/test", use_cache=False)
    assert c.ask("hola") == "ok"
