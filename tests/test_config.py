from ai_data_analyst.config import Settings


def test_defaults():
    settings = Settings()
    assert settings.provider == "stub"
    assert settings.max_rows == 1000
    assert settings.output_dir == "output"
    assert settings.validate() == []


def test_from_env_overrides():
    settings = Settings.from_env(
        {
            "ANALYST_PROVIDER": "openai-compatible",
            "ANALYST_MODEL": "gpt-4o",
            "ANALYST_API_KEY": "sk-test",
            "ANALYST_OUTPUT_DIR": "/tmp/out",
            "ANALYST_MAX_ROWS": "50",
        }
    )
    assert settings.provider == "openai-compatible"
    assert settings.model == "gpt-4o"
    assert settings.api_key == "sk-test"
    assert settings.output_dir == "/tmp/out"
    assert settings.max_rows == 50
    assert settings.validate() == []


def test_openai_api_key_env_alias():
    settings = Settings.from_env({"OPENAI_API_KEY": "sk-alias"})
    assert settings.api_key == "sk-alias"


def test_unknown_provider_flagged():
    settings = Settings(provider="nope")
    assert any("unknown provider" in p for p in settings.validate())


def test_openai_provider_without_key_flagged():
    settings = Settings(provider="openai-compatible", api_key=None)
    assert any("API_KEY" in p for p in settings.validate())


def test_non_positive_max_rows_flagged():
    assert any("max_rows" in p for p in Settings(max_rows=0).validate())


def test_non_positive_max_steps_flagged():
    assert any("max_steps" in p for p in Settings(max_steps=0).validate())


def test_non_positive_chart_dpi_flagged():
    assert any("chart_dpi" in p for p in Settings(chart_dpi=0).validate())
