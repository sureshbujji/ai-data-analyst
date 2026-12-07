"""LLM providers for ai-data-analyst.

The agent only needs one capability from a provider: turn a prompt into
text. The rule-based planner does the real work offline; the LLM is an
optional upgrade path for plan generation and narrative writing.

``StubProvider`` is deterministic and powers every test and the golden eval.
``OpenAICompatibleProvider`` speaks the OpenAI chat-completions wire format
over plain ``urllib`` so any compatible endpoint works without extra deps.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class ProviderError(Exception):
    """Raised when an LLM call fails (network, auth, bad response)."""


class LLMProvider(Protocol):
    def complete(self, prompt: str, *, system: str = "") -> str:
        """Return the model's text completion for ``prompt``."""
        ...


@dataclass
class StubProvider:
    """Deterministic offline provider.

    Returns a canned plan JSON when the prompt asks for a plan, and a canned
    narrative otherwise. The planner falls back to rules when the JSON does
    not fit the schema, so the stub never has to be clever.
    """

    plan_json: str = (
        '{"steps": [{"id": "s1", "kind": "describe", "description": '
        '"Summarise the dataset", "params": {"table": "sales"}}], '
        '"assumptions": ["stub provider: rule-based plan used"]}'
    )
    narrative: str = "Stub narrative: figures are taken from the executed steps."

    def complete(self, prompt: str, *, system: str = "") -> str:
        if "PLAN" in prompt.upper():
            return self.plan_json
        return self.narrative


@dataclass
class OpenAICompatibleProvider:
    api_key: str
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    timeout_s: float = 30.0

    def complete(self, prompt: str, *, system: str = "") -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system or "You are a data analyst."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"LLM request failed with HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"LLM request failed: {exc.reason}") from exc
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("LLM response missing choices[0].message.content") from exc


def build_provider(settings) -> LLMProvider:
    """Build the configured provider from :class:`Settings`."""
    if settings.provider == "stub":
        return StubProvider()
    if settings.provider == "openai-compatible":
        if not settings.api_key:
            raise ProviderError(
                "openai-compatible provider requires ANALYST_API_KEY or OPENAI_API_KEY"
            )
        return OpenAICompatibleProvider(
            api_key=settings.api_key,
            model=settings.model,
            base_url=settings.base_url or "https://api.openai.com/v1",
            timeout_s=settings.request_timeout_s,
        )
    raise ProviderError(f"unknown provider: {settings.provider!r}")
