"""Configuration for ai-data-analyst.

All settings come from the environment so the same code runs in tests
(stub provider, temp output dir) and in production (real LLM provider).
No secrets are ever read from files or committed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    provider: str = "stub"  # "stub" | "openai-compatible"
    model: str = "stub-analyst"
    api_key: str | None = None
    base_url: str | None = None
    output_dir: str = "output"
    max_rows: int = 1000
    chart_dpi: int = 120
    request_timeout_s: float = 30.0
    max_steps: int = 8

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        return cls(
            provider=source.get("ANALYST_PROVIDER", "stub"),
            model=source.get("ANALYST_MODEL", "stub-analyst"),
            api_key=source.get("ANALYST_API_KEY") or source.get("OPENAI_API_KEY"),
            base_url=source.get("ANALYST_BASE_URL"),
            output_dir=source.get("ANALYST_OUTPUT_DIR", "output"),
            max_rows=int(source.get("ANALYST_MAX_ROWS", "1000")),
            chart_dpi=int(source.get("ANALYST_CHART_DPI", "120")),
            request_timeout_s=float(source.get("ANALYST_TIMEOUT_S", "30")),
            max_steps=int(source.get("ANALYST_MAX_STEPS", "8")),
        )

    def validate(self) -> list[str]:
        """Return a list of configuration problems (empty when valid)."""
        problems: list[str] = []
        if self.provider not in ("stub", "openai-compatible"):
            problems.append(f"unknown provider: {self.provider!r}")
        if self.provider == "openai-compatible" and not self.api_key:
            problems.append(
                "openai-compatible provider requires ANALYST_API_KEY or OPENAI_API_KEY"
            )
        if self.max_rows <= 0:
            problems.append("max_rows must be positive")
        if self.max_steps <= 0:
            problems.append("max_steps must be positive")
        if self.chart_dpi <= 0:
            problems.append("chart_dpi must be positive")
        return problems
