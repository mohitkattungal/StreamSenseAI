"""Tests for Phase P8 FastAPI service, SQLite job queue, auth, search, and dedup."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from streamsense.api.main import create_app
from streamsense.config import Secrets, load_config
from streamsense.schemas import (
    HighlightReelResult,
    JobStatus,
    PipelineManifest,
    ShotMetadata,
    StageRecord,
    StageStatus,
    VideoSummaryResult,
)
from streamsense.search.index import FaissStore


class _StubVisualEmbedder:
    def embed_text(self, query: str) -> np.ndarray:
        vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "news" in query.lower():
            vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return vec


class _StubTextEmbedder:
    def embed(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


def _stub_pipeline_runner(
    video_path: Path,
    output_dir: Path,
    *,
    job_id: str,
    video_id: str,
    on_stage_update: Any = None,
    **_: Any,
) -> PipelineManifest:
    output_dir.mkdir(parents=True, exist_ok=True)
    srt_path = output_dir / "en.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:01,500\nGoal celebration!\n", encoding="utf-8")
    reel_path = output_dir / "highlights.mp4"
    reel_path.write_bytes(b"ftypmp42-stub-reel")

    rec = StageRecord(name="ingest", status=StageStatus.DONE, elapsed_s=0.01)
    if on_stage_update:
        on_stage_update("ingest", rec)

    manifest = PipelineManifest(
        job_id=job_id,
        video_id=video_id,
        input_path=str(video_path),
        output_dir=str(output_dir),
        status=JobStatus.DONE,
        stages={"ingest": rec},
        subtitles={"en": str(srt_path)},
        summary=VideoSummaryResult(
            scenes=[],
            chapters=[],
            synopsis_en="Goal scored in the second half.",
            recap_en="Short highlights.",
            recap_hi="छोटी झलकियाँ।",
        ),
        highlights=HighlightReelResult(
            reel_path=str(reel_path),
            total_duration_s=1.5,
            selected_shot_ids=[0],
            scores=[],
        ),
    )
    (output_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def test_api_endpoints_auth_jobs_search_and_dedup(tmp_path: Path) -> None:
    store = FaissStore(use_hnsw=False)
    store.upsert(
        "v1:0",
        {"visual": np.array([1.0, 0.0, 0.0], dtype=np.float32)},
        ShotMetadata(
            video_id="v1", shot_id=0, start_s=0.0, end_s=3.0, genres=["sports"], language="en"
        ),
    )
    store.upsert(
        "v2:0",
        {"visual": np.array([0.9, 0.1, 0.0], dtype=np.float32)},
        ShotMetadata(
            video_id="v2", shot_id=0, start_s=0.0, end_s=3.0, genres=["sports"], language="hi"
        ),
    )

    app = create_app(
        cfg=load_config(),
        secrets=Secrets(streamsense_api_key="unit-test-secret", qdrant_url=""),
        db_path=tmp_path / "jobs.db",
        output_root=tmp_path / "out",
        vector_store=store,
        pipeline_runner=_stub_pipeline_runner,
    )
    state = app.state.streamsense
    state.visual_embedder = _StubVisualEmbedder()
    state.text_embedder = _StubTextEmbedder()

    # Seed an audio track into the fingerprint index for /duplicates/check
    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
    state.fingerprint_index.index_array("v1", sig, sr=sr)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        m = client.get("/metrics")
        assert m.status_code == 200
        assert m.json()["indexed_points"] == 2

        # Missing API key rejected
        unauth = client.post(
            "/videos/ingest",
            files={"file": ("demo.mp4", b"fake-video-bytes", "video/mp4")},
        )
        assert unauth.status_code == 401

        headers = {"X-API-Key": "unit-test-secret"}
        ing = client.post(
            "/videos/ingest",
            headers=headers,
            files={"file": ("demo.mp4", b"fake-video-bytes", "video/mp4")},
        )
        assert ing.status_code == 202
        job_id = ing.json()["job_id"]

        job_resp = client.get(f"/jobs/{job_id}")
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "done"

        jobs_list = client.get("/jobs")
        assert jobs_list.status_code == 200
        assert len(jobs_list.json()) == 1

        man = client.get(f"/videos/{job_id}/manifest")
        assert man.status_code == 200
        assert man.json()["summary"]["synopsis_en"] == "Goal scored in the second half."

        sub = client.get(f"/videos/{job_id}/subtitles/en?fmt=srt")
        assert sub.status_code == 200
        assert "Goal celebration!" in sub.text

        hl = client.get(f"/videos/{job_id}/highlights?variant=landscape")
        assert hl.status_code == 200
        assert hl.content == b"ftypmp42-stub-reel"

        src_vid = client.get(f"/videos/{job_id}/source")
        assert src_vid.status_code == 200
        assert src_vid.content == b"fake-video-bytes"

        cancel_resp = client.post(f"/jobs/{job_id}/cancel", headers=headers)
        assert cancel_resp.status_code == 200

        # Verify CORS header for Next.js frontend origin
        cors_resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

        s_resp = client.post("/search", headers=headers, json={"query": "sports goal", "top_k": 2})
        assert s_resp.status_code == 200
        assert len(s_resp.json()) >= 1
        assert s_resp.json()[0]["video_id"] == "v1"

        rec_resp = client.get("/recommendations/v1")
        assert rec_resp.status_code == 200
        assert rec_resp.json()[0]["video_id"] == "v2"

        buf = io.BytesIO()
        sf.write(buf, sig, sr, format="WAV")
        buf.seek(0)
        dup_resp = client.post(
            "/duplicates/check",
            headers=headers,
            files={"file": ("probe.wav", buf.read(), "audio/wav")},
        )
        assert dup_resp.status_code == 200
        assert len(dup_resp.json()) >= 1
        assert dup_resp.json()[0]["candidate_video_id"] == "v1"


@pytest.mark.needs_ffmpeg
def test_api_cancel_and_rebuild_highlights_custom_trim(
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    store = FaissStore(use_hnsw=False)
    app = create_app(
        cfg=load_config(),
        secrets=Secrets(streamsense_api_key="", qdrant_url=""),
        db_path=tmp_path / "jobs.db",
        output_root=tmp_path / "out",
        vector_store=store,
    )

    with TestClient(app) as client:
        ing = client.post(
            "/videos/ingest",
            files={"file": ("clip.mp4", synthetic_video.read_bytes(), "video/mp4")},
            data={
                "options_json": (
                    '{"run_vision":false,"run_speech":false,"run_dubbing":false,'
                    '"run_vlm":false,"run_search_index":false,"run_highlights":true,"use_cache":false}'
                )
            },
        )
        assert ing.status_code == 202
        jid = ing.json()["job_id"]

        # Rebuild highlights using a custom trim interval
        rb = client.post(
            f"/videos/{jid}/highlights/rebuild",
            json={"custom_start_s": 0.5, "custom_end_s": 2.5, "make_vertical": True},
        )
        assert rb.status_code == 200
        body = rb.json()
        assert Path(body["reel_path"]).exists()
        assert Path(body["vertical_reel_path"]).exists()
        assert 1.5 <= body["total_duration_s"] <= 2.5

        hl_vert = client.get(f"/videos/{jid}/highlights?variant=vertical")
        assert hl_vert.status_code == 200
        assert len(hl_vert.content) > 1000
