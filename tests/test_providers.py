import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from ai_data_analyst.config import Settings
from ai_data_analyst.providers import (
    OpenAICompatibleProvider,
    ProviderError,
    StubProvider,
    build_provider,
)


def test_stub_returns_plan_json_for_plan_prompts():
    provider = StubProvider()
    raw = provider.complete("PLAN the analysis")
    data = json.loads(raw)
    assert "steps" in data


def test_stub_returns_narrative_otherwise():
    provider = StubProvider()
    assert "Stub narrative" in provider.complete("write a summary")


def test_build_stub_provider():
    assert isinstance(build_provider(Settings(provider="stub")), StubProvider)


def test_build_openai_provider_requires_key():
    with pytest.raises(ProviderError):
        build_provider(Settings(provider="openai-compatible", api_key=None))


def test_build_unknown_provider_raises():
    with pytest.raises(ProviderError):
        build_provider(Settings(provider="nope"))


def _mock_response(payload: dict):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


def test_openai_provider_returns_content():
    provider = OpenAICompatibleProvider(api_key="sk-x", model="m")
    payload = {"choices": [{"message": {"content": "hello"}}]}
    with patch("urllib.request.urlopen", return_value=_mock_response(payload)):
        assert provider.complete("hi") == "hello"


def test_openai_provider_http_error():
    provider = OpenAICompatibleProvider(api_key="sk-x")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.HTTPError("url", 401, "unauthorized", {}, None),
    ):
        with pytest.raises(ProviderError, match="HTTP 401"):
            provider.complete("hi")


def test_openai_provider_url_error():
    provider = OpenAICompatibleProvider(api_key="sk-x")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("no route"),
    ):
        with pytest.raises(ProviderError):
            provider.complete("hi")


def test_openai_provider_malformed_response():
    provider = OpenAICompatibleProvider(api_key="sk-x")
    with patch("urllib.request.urlopen", return_value=_mock_response({"nope": True})):
        with pytest.raises(ProviderError):
            provider.complete("hi")
