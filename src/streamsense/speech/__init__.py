"""Speech technologies: ASR, diarisation, translation, TTS, time-fit alignment, and dubbing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.speech.align import (
        MAX_ATEMPO,
        MIN_ATEMPO,
        apply_atempo,
        clamp_atempo,
        compute_fit_atempo,
        time_fit_segment_audio,
    )
    from streamsense.speech.asr import (
        load_transcript_json,
        normalize_transcript_text,
        save_transcript_json,
        transcribe_audio,
    )
    from streamsense.speech.diarize import (
        compute_der,
        diarize_audio,
        merge_speakers_into_transcript,
    )
    from streamsense.speech.dub import build_dubbed_audio, dub_video, mix_voice_over_background
    from streamsense.speech.translate import segments_to_subtitle_files, translate_segments
    from streamsense.speech.tts import resolve_tts_voice, synthesize_speech

_EXPORTS: dict[str, str] = {
    "MAX_ATEMPO": "streamsense.speech.align",
    "MIN_ATEMPO": "streamsense.speech.align",
    "apply_atempo": "streamsense.speech.align",
    "clamp_atempo": "streamsense.speech.align",
    "compute_fit_atempo": "streamsense.speech.align",
    "time_fit_segment_audio": "streamsense.speech.align",
    "load_transcript_json": "streamsense.speech.asr",
    "normalize_transcript_text": "streamsense.speech.asr",
    "save_transcript_json": "streamsense.speech.asr",
    "transcribe_audio": "streamsense.speech.asr",
    "compute_der": "streamsense.speech.diarize",
    "diarize_audio": "streamsense.speech.diarize",
    "merge_speakers_into_transcript": "streamsense.speech.diarize",
    "build_dubbed_audio": "streamsense.speech.dub",
    "dub_video": "streamsense.speech.dub",
    "mix_voice_over_background": "streamsense.speech.dub",
    "segments_to_subtitle_files": "streamsense.speech.translate",
    "translate_segments": "streamsense.speech.translate",
    "resolve_tts_voice": "streamsense.speech.tts",
    "synthesize_speech": "streamsense.speech.tts",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "MAX_ATEMPO",
    "MIN_ATEMPO",
    "apply_atempo",
    "build_dubbed_audio",
    "clamp_atempo",
    "compute_der",
    "compute_fit_atempo",
    "diarize_audio",
    "dub_video",
    "load_transcript_json",
    "merge_speakers_into_transcript",
    "mix_voice_over_background",
    "normalize_transcript_text",
    "resolve_tts_voice",
    "save_transcript_json",
    "segments_to_subtitle_files",
    "synthesize_speech",
    "time_fit_segment_audio",
    "transcribe_audio",
    "translate_segments",
]
