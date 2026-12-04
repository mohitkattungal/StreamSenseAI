"""Audio AI: extraction, loudness, separation, enhancement, fingerprinting, classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.audio.classify import classify_audio_events
    from streamsense.audio.enhance import (
        compute_si_sdr,
        enhance_audio,
        normalize_lufs_array,
        reduce_noise_array,
    )
    from streamsense.audio.extract import (
        load_audio,
        peak_normalize,
        prepare_audio_tracks,
        resample_audio,
        save_wav,
    )
    from streamsense.audio.fingerprint import (
        FingerprintConfig,
        FingerprintIndex,
        extract_constellation_peaks,
        generate_landmark_hashes,
        pack_hash,
    )
    from streamsense.audio.loudness import (
        measure_loudness,
        normalize_loudness,
        parse_loudnorm_json,
    )
    from streamsense.audio.separate import separate_stems

_EXPORTS: dict[str, str] = {
    "classify_audio_events": "streamsense.audio.classify",
    "compute_si_sdr": "streamsense.audio.enhance",
    "enhance_audio": "streamsense.audio.enhance",
    "normalize_lufs_array": "streamsense.audio.enhance",
    "reduce_noise_array": "streamsense.audio.enhance",
    "load_audio": "streamsense.audio.extract",
    "peak_normalize": "streamsense.audio.extract",
    "prepare_audio_tracks": "streamsense.audio.extract",
    "resample_audio": "streamsense.audio.extract",
    "save_wav": "streamsense.audio.extract",
    "FingerprintConfig": "streamsense.audio.fingerprint",
    "FingerprintIndex": "streamsense.audio.fingerprint",
    "extract_constellation_peaks": "streamsense.audio.fingerprint",
    "generate_landmark_hashes": "streamsense.audio.fingerprint",
    "pack_hash": "streamsense.audio.fingerprint",
    "measure_loudness": "streamsense.audio.loudness",
    "normalize_loudness": "streamsense.audio.loudness",
    "parse_loudnorm_json": "streamsense.audio.loudness",
    "separate_stems": "streamsense.audio.separate",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "FingerprintConfig",
    "FingerprintIndex",
    "classify_audio_events",
    "compute_si_sdr",
    "enhance_audio",
    "extract_constellation_peaks",
    "generate_landmark_hashes",
    "load_audio",
    "measure_loudness",
    "normalize_loudness",
    "normalize_lufs_array",
    "pack_hash",
    "parse_loudnorm_json",
    "peak_normalize",
    "prepare_audio_tracks",
    "reduce_noise_array",
    "resample_audio",
    "save_wav",
    "separate_stems",
]
