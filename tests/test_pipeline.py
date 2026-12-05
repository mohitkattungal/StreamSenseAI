"""Tests for Phase P8 pipeline orchestrator, caching, and partial-failure recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from streamsense.config import load_config
from streamsense.pipeline import StageCache, compute_media_signature, run_pipeline
from streamsense.schemas import JobStatus, PipelineOptions, StageStatus


def test_stage_cache_roundtrip(tmp_path: Path) -> None:
    sample = tmp_path / "clip.bin"
    sample.write_bytes(b"streamsense-test-payload" * 50)
    sig = compute_media_signature(sample)
    assert len(sig) == 16

    cache = StageCache(tmp_path / "cache", sig)
    assert cache.load_json("shots") is None
    cache.save_json("shots", {"num_shots": 3})
    loaded = cache.load_json("shots")
    assert loaded == {"num_shots": 3}


@pytest.mark.needs_ffmpeg
def test_run_pipeline_end_to_end_and_partial_failure(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config().model_copy(
        update={
            "paths": load_config().paths.model_copy(update={"cache_dir": tmp_path / ".cache"}),
            "highlights": load_config().highlights.model_copy(update={"target_duration_s": 4.0}),
        }
    )
    opts = PipelineOptions(
        run_vision=False,
        run_speech=False,
        run_search_index=False,
        run_vlm=True,
        run_highlights=True,
        run_transcode=False,
        use_cache=True,
    )

    out_ok = tmp_path / "run_ok"
    manifest = run_pipeline(synthetic_video, out_ok, job_id="j_ok", options=opts, cfg=cfg)
    assert manifest.status == JobStatus.DONE
    assert (out_ok / "manifest.json").exists()
    assert manifest.stages["ingest"].status == StageStatus.DONE
    assert manifest.stages["shots"].status == StageStatus.DONE
    assert manifest.stages["vision"].status == StageStatus.SKIPPED
    assert manifest.summary is not None
    assert manifest.tags is not None
    assert manifest.highlights is not None
    assert Path(manifest.highlights.reel_path).exists()
    assert manifest.highlights.vertical_reel_path is not None
    assert Path(manifest.highlights.vertical_reel_path).exists()

    # Verify non-fatal stage failure yields JobStatus.PARTIAL while downstream highlights finish
    def _boom(_ctx: object) -> dict[str, object]:
        raise RuntimeError("simulated VLM outage")

    monkeypatch.setattr("streamsense.pipeline.orchestrator.run_vlm_stage", _boom)
    out_partial = tmp_path / "run_partial"
    partial_manifest = run_pipeline(
        synthetic_video,
        out_partial,
        job_id="j_partial",
        options=opts,
        cfg=cfg,
    )
    assert partial_manifest.status == JobStatus.PARTIAL
    assert partial_manifest.stages["vlm"].status == StageStatus.FAILED
    assert "simulated VLM outage" in (partial_manifest.stages["vlm"].error or "")
    assert partial_manifest.stages["highlights"].status == StageStatus.DONE

    # Verify cooperative cancellation returns JobStatus.CANCELLED
    cancel_calls = 0

    def _cancel_after_shots() -> bool:
        nonlocal cancel_calls
        cancel_calls += 1
        return cancel_calls >= 2

    out_cancel = tmp_path / "run_cancel"
    cancelled_manifest = run_pipeline(
        synthetic_video,
        out_cancel,
        job_id="j_cancel",
        options=opts,
        cfg=cfg,
        cancel_check=_cancel_after_shots,
    )
    assert cancelled_manifest.status == JobStatus.CANCELLED
    assert cancelled_manifest.stages["highlights"].status == StageStatus.SKIPPED


@pytest.mark.needs_ffmpeg
def test_tool_scoped_fast_execution_skips_heavy_stages(
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    opts = PipelineOptions(
        tool="sub",
        run_shots=False,
        run_vision=False,
        run_audio_ai=False,
        run_speech=False,
        run_dubbing=False,
        run_vlm=False,
        run_search_index=False,
        run_highlights=False,
        use_cache=False,
        quality_preset="fast",
    )
    out_dir = tmp_path / "fast_sub"
    manifest = run_pipeline(synthetic_video, out_dir, job_id="j_fast", options=opts)
    assert manifest.status == JobStatus.DONE
    assert manifest.tool_used == "sub"
    assert manifest.stages["ingest"].status == StageStatus.DONE
    assert manifest.stages["shots"].status == StageStatus.SKIPPED
    assert manifest.stages["vision"].status == StageStatus.SKIPPED
    assert manifest.stages["highlights"].status == StageStatus.SKIPPED
    assert (out_dir / "thumbnail.jpg").exists()
    assert (out_dir / "preview.json").exists()
