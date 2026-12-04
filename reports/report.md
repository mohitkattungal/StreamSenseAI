# StreamSense AI — Automated Evaluation Report

Generated directly from `reports/metrics.json` without manual edits or estimates.

## 1. Shot Boundary Detection

| Detector | Shots | Precision | Recall | F1 | Mean Error (ms) | Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `content` | 5 | 1.0000 | 0.8000 | 0.8889 | 20.00 | 4483.34 |
| `adaptive` | 6 | 1.0000 | 1.0000 | 1.0000 | 16.00 | 3178.91 |
| `histogram` | 6 | 1.0000 | 1.0000 | 1.0000 | 8.00 | 555.05 |

## 2. Object Detection & Tracking (YOLOv8n + ONNX + ByteTrack)

- Test images: `60` | Classes: `scoreboard, channel_logo, lower_third, live_badge`
- Pretrained YOLOv8n -> **mAP@0.5**: `0.0000`, **mAP@0.5:0.95**: `0.0000`
- Fine-tuned YOLOv8n -> **mAP@0.5**: `1.0000`, **mAP@0.5:0.95**: `0.9347`, **Precision**: `0.9884`, **Recall**: `1.0000`
- ONNX CPU speedup: `145.56 ms` (6.87 FPS) -> `73.40 ms` (13.62 FPS), **1.98x**
- ByteTrack MOT: **IDF1**: `0.9696`, **MOTA**: `0.9400`, ID switches: `4`

## 3. Audio AI (Enhancement, Source Separation & Fingerprinting)

| Method | SNR (dB) | Input SI-SDR | Output SI-SDR | Improvement (dB) |
|---|---:|---:|---:|---:|
| `noisereduce` | 0 | 0.038 | 5.165 | +5.127 |
| `noisereduce` | 5 | 5.021 | 9.926 | +4.905 |
| `noisereduce` | 10 | 10.012 | 13.237 | +3.225 |
| `htdemucs` | 0 | -0.095 | 13.747 | +13.842 |
| `htdemucs` | 5 | 4.947 | 16.393 | +11.446 |
| `htdemucs` | 10 | 9.970 | 18.660 | +8.689 |

- 4-class audio classifier (`24` clips): **Macro F1 = `1.0000`**
- Fingerprinting (`100` tracks, `2,947,701` hashes):

| Condition | Recall@1 | Recall@5 | Mean Query (ms) |
|---|---:|---:|---:|
| `clean_10s_cut` | 1.0000 | 1.0000 | 1072.92 |
| `noise_10db` | 1.0000 | 1.0000 | 4448.40 |
| `mp3_64kbps` | 1.0000 | 1.0000 | 4596.33 |
| `speed_plus_3pct` | 1.0000 | 1.0000 | 8576.79 |
| `speed_minus_3pct` | 1.0000 | 1.0000 | 5557.66 |
| `speed_resample_3pct` | 1.0000 | 1.0000 | 279.36 |

## 4. Multilingual Speech & ASR (Google FLEURS)

| Model | Language | Utterances | Audio (s) | RTF | WER | CER |
|---|---|---:|---:|---:|---:|---:|
| `tiny` | `en` | 10 | 90.98 | 0.25 | 0.1368 | 0.0629 |
| `base` | `en` | 10 | 90.98 | 0.61 | 0.0802 | 0.0380 |
| `small` | `en` | 10 | 90.98 | 2.06 | 0.0613 | 0.0256 |
| `tiny` | `hi` | 10 | 113.64 | 1.63 | 1.1386 | 0.9896 |
| `base` | `hi` | 10 | 113.64 | 2.81 | 1.1124 | 0.9384 |
| `small` | `hi` | 10 | 113.64 | 11.16 | 0.5768 | 0.2212 |
| `tiny` | `mr` | 10 | 118.74 | 1.73 | 1.2582 | 1.0529 |
| `base` | `mr` | 10 | 118.74 | 4.00 | 1.1374 | 0.9698 |
| `small` | `mr` | 10 | 118.74 | 21.98 | 1.1264 | 0.6339 |

- **5 dB Music Ablation (`base`, `en`)**: WER `0.2115` -> `0.1250` (`htdemucs` vocals)

## 5. VLM Scene Tagging & Grounding

- `deterministic_36_shot_ott_benchmark` (`36` shots) | **Tag F1**: `0.9444` | **Event Acc**: `1.0000` | **JSON Valid**: `1.0000` | **Grounding Disagreement**: `0.0000`

## 6. Multimodal Search & Retrieval Ablation

- Clips: `24` | Queries: `20` | Models: `open_clip ViT-B-32 (laion2b_s34b_b79k)`, `sentence-transformers/all-MiniLM-L6-v2`, `mfcc_mel_120d`

| Mode | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| `visual_only` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `audio_only` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `text_only` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `multimodal_fused` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## 7. End-to-End Pipeline Stage Latency

- Device: `cpu` | Duration: `6.0 s` | Total: `210.541 s` | **RTF**: `35.09x`

| Stage | Elapsed (s) |
|---|---:|
| `ingest` | 4.523 |
| `shots` | 0.901 |
| `vision` | 52.354 |
| `audio_ai` | 10.092 |
| `speech` | 5.710 |
| `vlm` | 0.072 |
| `search` | 85.231 |
| `highlights` | 13.522 |
