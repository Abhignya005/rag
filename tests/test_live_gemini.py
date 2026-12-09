"""Optional live Gemini integration test (skipped automatically unless GEMINI_API_KEY is configured)."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from dotenv import load_dotenv

from config.settings import PROJECT_ROOT, AppSettings
from generation.gemini_client import GeminiClient

_ENV_PATH = PROJECT_ROOT / ".env"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH, override=False)

_LIVE_KEY = os.getenv("GEMINI_API_KEY", "").strip()
HAS_LIVE_KEY = bool(_LIVE_KEY and _LIVE_KEY != "your_gemini_api_key_here")


@pytest.mark.live_api
@pytest.mark.skipif(
    not HAS_LIVE_KEY or os.getenv("RUN_LIVE_GEMINI_TESTS", "0") != "1",
    reason="Live Gemini test requires GEMINI_API_KEY and RUN_LIVE_GEMINI_TESTS=1.",
)
def test_live_gemini_generation(tmp_path) -> None:
    env_cfg = AppSettings.from_env()
    live_cfg = replace(
        env_cfg,
        database_path=tmp_path / "live_test.db",
        faiss_index_dir=tmp_path / "faiss",
        quarantine_dir=tmp_path / "quarantine",
        results_dir=tmp_path / "results",
        use_mock_llm=False,
    )
    client = GeminiClient(live_cfg)
    output = client.generate_text(
        prompt="Respond with one sentence stating what indirect prompt injection is.",
        system_instruction="Be concise.",
    )
    assert output.is_mock is False
    assert output.model_name == live_cfg.gemini_model
    assert len(output.text.strip()) > 10
