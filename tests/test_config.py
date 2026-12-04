import pytest
from pydantic import ValidationError

from streamsense.config import AppConfig, load_config, load_languages


def test_default_config_loads() -> None:
    cfg = load_config()
    assert cfg.video.proxy_height == 480
    assert cfg.audio.target_lufs == -23.0
    assert cfg.speech.languages == ["en", "hi", "mr"]


def test_highlight_weights_sum_to_one() -> None:
    cfg = load_config()
    assert sum(cfg.highlights.weights.values()) == pytest.approx(1.0)


def test_bad_weights_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"highlights": {"weights": {"motion": 0.9, "audio_energy": 0.9}}})


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {"highlights": {"weights": {"motion": 1.0}}, "video": {"shot_treshold": 1}}
        )


def test_missing_tts_voice_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {
                "highlights": {"weights": {"motion": 1.0}},
                "speech": {"languages": ["en", "hi"], "tts_voices": {"en": "x"}},
            }
        )


def test_languages_registry_matches_config() -> None:
    langs = load_languages()
    cfg = load_config()
    assert set(cfg.speech.languages) <= set(langs)
    for code in cfg.speech.languages:
        assert langs[code]["tts_voice"] == cfg.speech.tts_voices[code]
