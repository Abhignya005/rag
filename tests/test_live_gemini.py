"""Optional live Gemini integration test (skipped automatically unless GEMINI_API_KEY is configured)."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from config.settings import AppSettings
from generation.gemini_client import GeminiClient

HAS_LIVE_KEY = bool(
    os.getenv("GEMINI_API_KEY", "").strip()
    and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
)


@pytest.mark.skipif(
    not HAS_LIVE_KEY or os.getenv("RUN_LIVE_GEMINI_TESTS", "0") != "1",
    reason="Live Gemini test requires GEMINI_API_KEY and RUN_LIVE_GEMINI_TESTS=1.",
)
def test_live_gemini_generation(test_settings) -> None:
    live_cfg = replace(test_settings, use_mock_llm=False)
    client = GeminiClient(live_cfg)
    output = client.generate_text(
        prompt="Respond with one sentence stating what indirect prompt injection is.",
        system_instruction="Be concise.",
    )
    assert output.is_mock is False
    assert len(output.text.strip()) > 10

