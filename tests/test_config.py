from human_chat import config
import pytest


def _isolate_environment(monkeypatch) -> None:
    monkeypatch.setattr(config, "file_environment", lambda path: {})
    for _, env_name, _ in config._ENV_OVERRIDES:
        monkeypatch.delenv(env_name, raising=False)


def test_load_settings_uses_model_defaults(monkeypatch):
    _isolate_environment(monkeypatch)

    loaded = config.load_settings()

    assert loaded.model_dump() == config.Settings().model_dump()


def test_load_settings_applies_typed_environment_overrides(monkeypatch):
    _isolate_environment(monkeypatch)
    monkeypatch.setenv("HUMANCHAT_MEMORY_EXTRACTION_ENABLED", "false")
    monkeypatch.setenv("HUMANCHAT_CHARACTER_PATH", "characters/test.yaml")

    loaded = config.load_settings()

    assert not loaded.memory_extraction_enabled
    assert loaded.character_path == config.PROJECT_ROOT / "characters" / "test.yaml"


def test_stt_provider_defaults_and_upload_limit():
    assert config.Settings().stt_provider == "dashscope"
    assert config.Settings().stt_model == "qwen3-asr-flash"
    assert config.Settings().stt_upload_limit_bytes == 7 * 1024 * 1024
    assert config.Settings(stt_provider="openai").stt_upload_limit_bytes == 25 * 1024 * 1024
    with pytest.raises(ValueError):
        config.Settings(stt_provider="unknown")


def test_plan_limits_have_one_valid_ordering_boundary():
    settings = config.Settings()

    assert settings.plan_initial_max_steps <= settings.plan_hard_execution_limit
    with pytest.raises(ValueError):
        config.Settings(
            plan_initial_max_steps=5,
            plan_hard_execution_limit=4,
        )


def test_removed_plan_limit_settings_are_not_public_configuration():
    settings = config.Settings()

    assert not hasattr(settings, "plan_initial_execution_limit")
    assert not hasattr(settings, "plan_execution_limit_increment")
    assert all(
        field_name not in {
            "plan_initial_execution_limit",
            "plan_execution_limit_increment",
        }
        for field_name, _, _ in config._ENV_OVERRIDES
    )
