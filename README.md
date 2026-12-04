# StreamSense AI

**Multilingual Audio-Video Intelligence Pipeline & OTT Employee Studio**

StreamSense AI is a CPU-first (GPU-optional), containerised audio-video AI platform for media and OTT workflows. Upload one video and the system splits shots, detects & tracks broadcast graphics and people, cleans & fingerprints audio, transcribes & translates speech (`en`, `hi`, `mr`), builds OTT-compliant `.srt`/`.vtt` subtitles and Hindi voice dubs, generates VLM scene summaries & taxonomy tags, indexes multimodal embeddings for semantic search & recommendations, cuts crossfaded highlight reels, auto-reframes widescreen `16:9` into `9:16` vertical Reels, and exposes an interactive **Next.js (`hls.js`) Employee Clip Editor**.

---

## Architecture Overview

```mermaid
flowchart LR
    V["Input Video"] --> IO["1. Ingest & Proxy<br/>(ffprobe, FFmpeg, EBU R128)"]
    IO --> SH["2. Shot Detection<br/>(PySceneDetect / Hist)"]
    IO --> CV["3. Computer Vision<br/>(YOLOv8n / ONNX, ByteTrack, Seg)"]
    IO --> AU["4. Audio AI<br/>(htdemucs, noisereduce, Fingerprint, Events)"]
    AU --> SP["5. Speech & Dubbing<br/>(faster-whisper, Diarize, EN/HI/MR, edge-tts)"]
    SH & SP --> VLM["6. VLM Understanding<br/>(Gemini 3.5 Flash -> Groq GPT-OSS-120B)"]
    SH & AU & SP & VLM --> IDX["7. Multimodal Search<br/>(OpenCLIP ViT-B-32, MiniLM, MFCC, Qdrant/FAISS)"]
    SH & CV & AU & SP & VLM --> HL["8. Highlights & 9:16 Reframe<br/>(5-Signal Score, 0.3s Crossfade, EMA Pan)"]
    HL --> API["9. FastAPI + SQLite Job Queue"]
    API --> UI["10. Next.js Studio UI (hls.js + Clip Editor)"]
```

---

## Key Capabilities & Tech Stack

| Layer | Implementation |
|---|---|
| **Next.js OTT Studio (`frontend/`)** | Next.js 14 (`React 18`, `TypeScript`), Tailwind CSS, `hls.js`, `lucide-react` — upload queue, cooperative **Cancel Task**, side-by-side **Original vs AI-Edited (16:9 & 9:16)** playback, live `.vtt` caption switcher, clickable transcript timestamps, and **custom shot-picker / trim clip rebuilder** *(plus legacy Streamlit UI)* |
| **Backend API & Job Queue** | FastAPI, Uvicorn, SQLAlchemy (SQLite `JobStore`), `slowapi` rate limiting, `CORSMiddleware`, `X-API-Key` auth, resumable `StageCache` |
| **Media I/O & Transcoding** | `ffprobe` VFR detection, 480p proxy, two-pass EBU R128 (`-23 LUFS`), OTT-safe SRT/WebVTT (`<=42` chars, `<=2` lines), ABR ladder (`1080p`/`720p`/`480p`) + VOD HLS |
| **Shot Detection & Video Editing** | PySceneDetect (`content`, `adaptive`) & HSV `histogram` detectors; frame-accurate vs fast keyframe cutting; 5-signal highlight scoring with `0.3 s` `xfade`+`acrossfade`; EMA-smoothed 9:16 auto-reframe |
| **Computer Vision** | Pretrained & fine-tuned YOLOv8n (`scoreboard`, `channel_logo`, `lower_third`, `live_badge`), ONNX Runtime export, ByteTrack tracking, YOLOv8-seg foreground blur |
| **Audio AI** | Demucs `htdemucs` source separation, `noisereduce` enhancement, 4-class audio classifier (`speech`, `music`, `silence`, `applause_crowd`), Shazam-style 2D landmark fingerprinting |
| **Multilingual Speech (`en`, `hi`, `mr`)** | `faster-whisper` (`tiny`/`base`/`small` `int8`), speaker diarisation, `deep-translator` + LLM translation, `edge-tts` Indian voices + FFmpeg `atempo` time-fit dubbing |
| **VLM Understanding** | Unified Pydantic-validated adapter: **Gemini `gemini-3.5-flash`** -> **Groq `openai/gpt-oss-120b`** -> local heuristic fallback, `tenacity` retries, prompt-injection sanitization, SHA-256 disk cache |
| **Multimodal Search & Dedup** | OpenCLIP `ViT-B-32`, `all-MiniLM-L6-v2`, MFCC+Mel (`120-d`) / optional CLAP, Qdrant & FAISS behind one `VectorStore` interface, late fusion, MMR recommendations, audio + pHash duplicate check |

---

## Verified Evaluation Highlights

All numbers below are measured by scripts in `eval/` and saved in [`reports/metrics.json`](reports/metrics.json) and [`reports/report.md`](reports/report.md). See [`docs/EVALUATION.md`](docs/EVALUATION.md) for full methodology and limitations.

| Benchmark | Measured Result |
|---|---|
| **Shot Boundary F1** (`12 s` pan + dissolve) | `histogram`: **F1 `1.0000`** (`555.05 ms`), `adaptive`: **F1 `1.0000`** (`3178.91 ms`), `content`: `F1 0.8889` (`4483.34 ms`) |
| **YOLO Fine-Tune** (`60` OTT graphics images) | Pretrained `mAP@0.5 = 0.0000` -> Fine-tuned **`mAP@0.5 = 1.0000`**, `mAP@0.5:0.95 = 0.9347` |
| **ONNX Runtime CPU Speedup** | PyTorch `145.56 ms` (6.87 FPS) -> ONNX **`73.40 ms`** (`13.62 FPS`, **1.98x faster**) |
| **ByteTrack Tracking** (`450` GT boxes, 3 tracks) | **`IDF1 = 0.9696`**, **`MOTA = 0.9400`**, `4` ID switches |
| **Audio Enhancement / Separation (SI-SDR)** | `htdemucs`: **`+13.84 dB` / `+11.45 dB` / `+8.69 dB`**; `noisereduce`: `+5.13 / +4.91 / +3.23 dB` at 0/5/10 dB SNR |
| **Audio Fingerprinting** (`100` tracks, `2.95M` hashes) | **`Recall@1 = 1.0000`** across clean, 10 dB noise, 64 kbps MP3, and ±3% speed shifts |
| **Multilingual ASR (Google FLEURS, `small` CPU)** | `en`: **WER `0.0613`**, `hi`: **WER `0.5768` (`CER 0.2212`)**, `mr`: `WER 1.1264` (`CER 0.6339`); `htdemucs` 5 dB music ablation cut `en` (`base`) WER `0.2115 -> 0.1250` |
| **VLM Tagging & Grounding** (`36`-shot heuristic bench) | **Tag F1 `0.9444`**, **Event Acc `1.0000`**, **JSON Valid `1.0000`**, **Grounding Disagreement `0.0000`** |
| **Multimodal Retrieval** (`24` clips, `20` queries) | `visual_only`, `audio_only`, `text_only`, `multimodal_fused`: **`R@1 = 1.0000`**, **`MRR = 1.0000`** |

---

## Quickstart

### Prerequisites
- Python **3.11+**, **FFmpeg / ffprobe** on `PATH`, and **Node.js 18+** (for the Next.js Studio UI)

### 1. Install Backend & Configure Secrets
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
cp .env.example .env   # Optional: add GEMINI_API_KEY and GROQ_API_KEY
```

### 2. Install Frontend Dependencies
```bash
cd frontend
npm install
npm run build
```

### 3. Run the Employee Studio (2 Terminals)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
uvicorn streamsense.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Next.js Studio UI (`http://localhost:3000`):**
```bash
cd frontend
npm run start
```
*(Or `streamlit run src/streamsense/ui/app.py` for the lightweight Python UI on port `8501`.)*

### 4. Tests, Quality Checks & Docker
```bash
make test      # pytest -m "not heavy and not gpu"
make lint      # ruff check . && ruff format --check .
make typecheck # mypy src
make eval      # run fast eval suite -> reports/metrics.json & reports/report.md
make demo      # run highlights + 9:16 reframe demo -> outputs/p7_demo/
make up        # docker compose up -d --build (qdrant + api + ui)
```

---

## FastAPI Endpoints

- `GET /health` & `GET /metrics` — service readiness, device info, live index/evaluation metrics
- `POST /videos/ingest` — multipart upload (`202 Accepted`), async SQLite-backed job execution
- `GET /jobs`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/cancel` — live progress & task cancellation
- `GET /videos/{job_id}/manifest` — full `PipelineManifest` JSON
- `GET /videos/{job_id}/source`, `/highlights?variant=landscape|vertical|debug`, `/dubbed/{lang}`, `/hls/{path}` — video streaming
- `POST /videos/{job_id}/highlights/rebuild` — rebuild 16:9 & 9:16 reels from chosen shots or a custom trim interval
- `GET /videos/{job_id}/subtitles/{lang}?fmt=srt|vtt` — multilingual subtitles
- `POST /search`, `GET /recommendations/{video_id}`, `POST /duplicates/check` — semantic search, MMR recommendations & duplicate detection

---

## Repository Structure

```
StreamSenseAI/
├── configs/           # default.yaml, languages.yaml, taxonomy.yaml, yolo_finetune.yaml
├── docs/              # ARCHITECTURE.md, DATASETS.md, EVALUATION.md
├── eval/              # Evaluation scripts + run_all.py + ground-truth labels
├── frontend/          # Next.js 14 + Tailwind CSS + hls.js Employee Studio UI
├── notebooks/         # 01_eda_video_audio.ipynb, 02_error_analysis.ipynb
├── reports/           # metrics.json, report.md, figures/
├── scripts/           # download_data.py, make_samples.py, build_index.py, label_vlm_shots.py, demo_p7.py
├── src/streamsense/   # io, video, vision, audio, speech, vlm, search, pipeline, api, ui
├── tests/             # Unit & integration test suite
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

## Licence

MIT — see [`LICENSE`](LICENSE). Dataset licences are documented in [`docs/DATASETS.md`](docs/DATASETS.md).
