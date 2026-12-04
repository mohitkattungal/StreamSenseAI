"""Single-page Streamlit demo UI for StreamSense AI.

Why this design:
    * Keeps the UI thin: every action delegates over HTTP to the FastAPI backend
      (``STREAMSENSE_API_URL``) so the same UI container works locally or inside
      ``docker-compose`` without importing heavy ML models into the UI process.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
import streamlit as st


def _headers(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key} if api_key.strip() else {}


def _api_get(base_url: str, path: str, api_key: str, **params: Any) -> httpx.Response:
    return httpx.get(
        f"{base_url.rstrip('/')}{path}",
        headers=_headers(api_key),
        params=params,
        timeout=30.0,
    )


def _api_post_json(
    base_url: str,
    path: str,
    api_key: str,
    payload: dict[str, Any],
) -> httpx.Response:
    return httpx.post(
        f"{base_url.rstrip('/')}{path}",
        headers=_headers(api_key),
        json=payload,
        timeout=60.0,
    )


def main() -> None:
    st.set_page_config(page_title="StreamSense AI", page_icon="🎬", layout="wide")
    st.title("StreamSense AI — Multilingual Audio-Video Intelligence")
    st.caption(
        "Shot detection, YOLOv8/ByteTrack, EBU R128 + Demucs audio AI, Whisper ASR + Indian "
        "language dubbing, VLM scene tagging, CLIP/FAISS-Qdrant search, and 9:16 highlight reels."
    )

    with st.sidebar:
        st.header("Connection")
        api_url = st.text_input(
            "FastAPI Base URL",
            value=os.environ.get("STREAMSENSE_API_URL", "http://localhost:8000"),
        )
        api_key = st.text_input("X-API-Key (optional)", type="password")
        try:
            health_resp = _api_get(api_url, "/health", api_key)
            if health_resp.status_code == 200:
                h = health_resp.json()
                st.success(
                    f"API Online | device={h['device']} | ffmpeg={h['ffmpeg_available']} | "
                    f"jobs={h['jobs_total']}"
                )
            else:
                st.warning(f"API returned {health_resp.status_code}")
        except Exception as exc:
            st.error(f"API unreachable: {exc}")

    tab_ingest, tab_inspect, tab_search, tab_eval = st.tabs(
        ["1. Upload & Run Pipeline", "2. Job Results & Reels", "3. Search & Dedup", "4. Evaluation"]
    )

    with tab_ingest:
        uploaded = st.file_uploader("Upload MP4 / MKV / MOV", type=["mp4", "mkv", "mov", "avi"])
        c1, c2, c3 = st.columns(3)
        with c1:
            run_vision = st.checkbox("YOLOv8 + ByteTrack", value=True)
            run_speech = st.checkbox("Whisper ASR + Subtitles", value=True)
        with c2:
            run_dubbing = st.checkbox("Multilingual Dubbing (HI)", value=False)
            run_vlm = st.checkbox("VLM Summary & Tags", value=True)
        with c3:
            run_search = st.checkbox("Index CLIP/Audio Embeddings", value=True)
            run_highlights = st.checkbox("Highlights + 9:16 Reframe", value=True)

        if st.button("Start Processing", type="primary", disabled=uploaded is None):
            assert uploaded is not None
            opts = {
                "run_vision": run_vision,
                "run_speech": run_speech,
                "run_dubbing": run_dubbing,
                "run_vlm": run_vlm,
                "run_search_index": run_search,
                "run_highlights": run_highlights,
            }
            resp = httpx.post(
                f"{api_url.rstrip('/')}/videos/ingest",
                headers=_headers(api_key),
                files={"file": (uploaded.name, uploaded.getvalue(), "video/mp4")},
                data={"options_json": json.dumps(opts)},
                timeout=60.0,
            )
            if resp.status_code in {200, 202}:
                job = resp.json()
                st.session_state["active_job_id"] = job["job_id"]
                st.success(f"Enqueued job `{job['job_id']}` (video_id=`{job['video_id']}`)")
            else:
                st.error(f"Ingest failed ({resp.status_code}): {resp.text}")

    with tab_inspect:
        default_jid = str(st.session_state.get("active_job_id", ""))
        job_id = st.text_input("Job ID", value=default_jid)
        if st.button("Refresh Job Status") and job_id:
            st.session_state["active_job_id"] = job_id

        if job_id:
            try:
                jr = _api_get(api_url, f"/jobs/{job_id}", api_key)
                if jr.status_code == 200:
                    jdata = jr.json()
                    st.metric("Job Status", jdata["status"].upper())
                    if jdata.get("stages"):
                        st.dataframe(list(jdata["stages"].values()), use_container_width=True)
                    if jdata["status"] in {"queued", "running"}:
                        time.sleep(1.5)
                        st.rerun()

                    mr = _api_get(api_url, f"/videos/{job_id}/manifest", api_key)
                    if mr.status_code == 200:
                        manifest = mr.json()
                        if manifest.get("summary"):
                            st.subheader("Synopsis & Bilingual Recaps")
                            st.write(manifest["summary"]["synopsis_en"])
                            st.info(f"Hindi Recap: {manifest['summary']['recap_hi']}")
                        if manifest.get("tags"):
                            st.write("**Tags:**", manifest["tags"])

                        if manifest.get("subtitles"):
                            st.subheader("Subtitles (SRT)")
                            cols = st.columns(len(manifest["subtitles"]))
                            for col, lang in zip(cols, manifest["subtitles"], strict=False):
                                sr = _api_get(
                                    api_url, f"/videos/{job_id}/subtitles/{lang}", api_key
                                )
                                if sr.status_code == 200:
                                    col.download_button(
                                        f"Download {lang.upper()} SRT",
                                        data=sr.text,
                                        file_name=f"{job_id}_{lang}.srt",
                                    )

                        if manifest.get("highlights"):
                            st.subheader("Highlight Reels (16:9 & 9:16)")
                            hc1, hc2 = st.columns(2)
                            hr_l = _api_get(
                                api_url,
                                f"/videos/{job_id}/highlights",
                                api_key,
                                variant="landscape",
                            )
                            if hr_l.status_code == 200:
                                hc1.caption("Landscape Reel (0.3 s crossfades)")
                                hc1.video(hr_l.content)
                            hr_v = _api_get(
                                api_url,
                                f"/videos/{job_id}/highlights",
                                api_key,
                                variant="vertical",
                            )
                            if hr_v.status_code == 200:
                                hc2.caption("Vertical 9:16 Auto-Reframed Reel")
                                hc2.video(hr_v.content)
                else:
                    st.warning(f"Job lookup returned {jr.status_code}")
            except Exception as exc:
                st.error(f"Failed to query job: {exc}")

    with tab_search:
        q = st.text_input("Search clips (natural language)", value="goal celebration crowd")
        top_k = st.slider("Top-K", min_value=1, max_value=20, value=5)
        if st.button("Search Clips") and q.strip():
            try:
                sr_resp = _api_post_json(
                    api_url, "/search", api_key, {"query": q.strip(), "top_k": top_k}
                )
                if sr_resp.status_code == 200:
                    st.json(sr_resp.json())
                else:
                    st.error(sr_resp.text)
            except Exception as exc:
                st.error(f"Search failed: {exc}")

        dup_file = st.file_uploader("Duplicate / Re-upload Check (WAV/MP4)", type=["wav", "mp4"])
        if dup_file is not None and st.button("Check Duplicate"):
            dr = httpx.post(
                f"{api_url.rstrip('/')}/duplicates/check",
                headers=_headers(api_key),
                files={"file": (dup_file.name, dup_file.getvalue(), "application/octet-stream")},
                timeout=30.0,
            )
            st.json(dr.json() if dr.status_code == 200 else {"error": dr.text})

    with tab_eval:
        if st.button("Load Evaluation Metrics"):
            try:
                m_resp = _api_get(api_url, "/metrics", api_key)
                st.json(m_resp.json() if m_resp.status_code == 200 else {"error": m_resp.text})
            except Exception as exc:
                st.error(f"Failed to load metrics: {exc}")


if __name__ == "__main__":
    main()
