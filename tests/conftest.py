"""Tests never call a real LLM: keys from the shell or .env are hidden from every test."""
import pytest


@pytest.fixture(autouse=True)
def _no_llm_keys(monkeypatch):
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY", "ANTHROPIC_API_KEY",
              "LLM_PROVIDER", "GROQ_MODEL", "GEMINI_MODEL", "XAI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")    # a local Ollama server never joins a test
