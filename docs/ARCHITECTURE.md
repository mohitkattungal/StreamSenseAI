# Architecture

StreamSense AI is a **DAG of cached stages**. Each stage has explicit inputs/outputs on disk,
so a failed stage marks the job `partial` instead of killing it, and re-runs skip finished work.

```mermaid
flowchart LR
  A[ingest + ffprobe] --> B[proxy + audio extract]
  B --> S[shots]
  S --> V1[detect] --> V2[track] --> V3[segment]
  B --> U1[separate] --> U2[enhance] --> U3[classify] --> U4[fingerprint]
  U1 --> P1[asr] --> P2[diarize] --> P3[translate] --> P4[subtitles] --> P5[tts + dub]
  S --> L1[vlm describe] --> L2[scenes] --> L3[tags]
  P1 --> L1
  S --> E[embed] --> I[(vector index)]
  L3 --> E
  V2 --> H[highlights]
  U3 --> H
  P1 --> H
  L1 --> H
  H --> R[reframe 9:16] --> X[export]
  P5 --> X
  U4 --> D[(fingerprint index)]
```

| Layer | Package | Responsibility |
|---|---|---|
| Config/logging | `config.py`, `logging_setup.py` | YAML + env, JSON logs with `job_id` |
| Media I/O | `io/` | ffprobe, FFmpeg ops, SRT/VTT |
| Video | `video/` | shots, clipping, transcode, reframe, highlights |
| Vision | `vision/` | YOLOv8 detect/track/segment, fine-tune |
| Audio | `audio/` | separation, enhancement, fingerprinting, event classes |
| Speech | `speech/` | ASR, diarisation, translation, TTS, dubbing |
| VLM | `vlm/` | provider adapter, scene description, tagging, summaries |
| Search | `search/` | embeddings, vector store, recommendation |
| Serving | `pipeline/`, `api/`, `ui/` | orchestration, FastAPI, Streamlit |

**Design principles:** CPU-first with optional GPU; honest metrics only (`eval/` -> `reports/metrics.json`);
heavy models behind flags with lightweight fallbacks; secrets only via `.env`.

_Status: Phase P1 complete (Media I/O, ffprobe, FFmpeg ops, subtitles, shot detection, clipping, ABR/HLS transcoding, EBU R128 loudness). Next: Phase P2 (Vision)._
