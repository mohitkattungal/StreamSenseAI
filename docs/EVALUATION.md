# StreamSense AI — Evaluation Report & Methodology

Every metric in this document comes strictly from runnable scripts under `eval/` saved to `reports/metrics.json` and summarized automatically in `reports/report.md`. No metrics are estimated or hardcoded.

---

## 1. Shot Boundary Detection (`eval/eval_shots.py`)

**Benchmark:** Deterministic `12.0 s` (`300` frames at `25 fps`) multi-shot synthetic clip with 5 ground-truth boundaries (`2.0, 4.0, 6.0, 8.0, 10.0 s`) featuring within-shot camera pan and a 3-frame dissolve at `8.0 s` (`tolerance = 0.30 s`).

| Detector | Predicted Shots | Precision | Recall | F1 | Mean Error (ms) | Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `content` | 5 | 1.0000 | 0.8000 | 0.8889 | 20.00 | 4483.34 |
| `adaptive` | 6 | 1.0000 | 1.0000 | 1.0000 | 16.00 | 3178.91 |
| `histogram` | 6 | 1.0000 | 1.0000 | 1.0000 | 8.00 | 555.05 |

**Takeaway:** `content` missed the short dissolve at `8.0 s` (`Recall = 0.8000`), whereas both `adaptive` and HSV `histogram` achieved `F1 = 1.0000`, with `histogram` running **8.1x faster** than `content` (`555 ms` vs `4483 ms`).

---

## 2. Object Detection, ONNX Export & ByteTrack (`eval/eval_detection.py`, `eval/eval_tracking.py`)

### Broadcast Overlay Detection (`60` held-out test images, 4 CC0 OTT classes)
Classes: `scoreboard`, `channel_logo`, `lower_third`, `live_badge`.

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---:|---:|---:|---:|
| Pretrained `yolov8n.pt` (COCO) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Fine-tuned `models/yolo_finetuned.pt` | **1.0000** | **0.9347** | **0.9884** | **1.0000** |

Per-class `mAP@0.5:0.95` after fine-tuning: `scoreboard` `0.9346`, `channel_logo` `0.9649`, `lower_third` `0.9297`, `live_badge` `0.9097`.

### CPU Inference Latency (`PyTorch` vs `ONNX Runtime`)
- **PyTorch CPU**: mean `145.56 ms`, p50 `142.64 ms`, p95 `173.29 ms` (`6.87 FPS`)
- **ONNX Runtime CPU** (`models/yolo_finetuned.onnx`): mean `73.40 ms`, p50 `73.28 ms`, p95 `78.42 ms` (`13.62 FPS`) -> **`1.98x` speedup**

### Multi-Object Tracking (`ByteTrack` on `150`-frame clip, `450` GT boxes, `3` GT IDs)
- **IDF1**: `0.9696` | **MOTA**: `0.9400`
- **TP / FP / FN**: `432 / 5 / 18` | **ID Switches**: `4` | **Fragmentations**: `4`

*Honest limitation:* Synthetic OTT broadcast graphics give clean contrast, yielding `1.0` mAP@0.5; real broadcast streams with motion blur, translucent watermarks, and heavy compression would produce lower absolute mAP.

---

## 3. Audio AI (`eval/eval_separation.py`, `eval/eval_fingerprint.py`)

### Speech Enhancement vs Source Separation (SI-SDR in dB)
| Method | Input SNR | Input SI-SDR (dB) | Output SI-SDR (dB) | Improvement (dB) |
|---|---:|---:|---:|---:|
| `noisereduce` | 0 dB | 0.038 | 5.165 | **+5.127** |
| `noisereduce` | 5 dB | 5.021 | 9.926 | **+4.905** |
| `noisereduce` | 10 dB | 10.012 | 13.237 | **+3.225** |
| `htdemucs` | 0 dB | -0.095 | 13.747 | **+13.842** |
| `htdemucs` | 5 dB | 4.947 | 16.393 | **+11.446** |
| `htdemucs` | 10 dB | 9.970 | 18.660 | **+8.689** |

- **4-Class OTT Audio Classifier** (`speech`, `music`, `silence`, `applause_crowd` across `24` clips): **Macro F1 = `1.0000`**.

### Acoustic Fingerprinting (`100` tracks, `2,947,701` landmark hashes, `20 x 10 s` queries)
| Condition | Recall@1 | Recall@5 | Mean Query (ms) |
|---|---:|---:|---:|
| `clean_10s_cut` | 1.0000 | 1.0000 | 1072.92 |
| `noise_10db` | 1.0000 | 1.0000 | 4448.40 |
| `mp3_64kbps` | 1.0000 | 1.0000 | 4596.33 |
| `speed_plus_3pct` | 1.0000 | 1.0000 | 8576.79 |
| `speed_minus_3pct` | 1.0000 | 1.0000 | 5557.66 |
| `speed_resample_3pct` | 1.0000 | 1.0000 | 279.36 |

---

## 4. Multilingual ASR & Demucs Ablation (`eval/eval_asr.py`)

**Dataset:** `google/fleurs` test split (`CC-BY 4.0`), `10` utterances per language, normalised with Unicode NFC + lowercase + punctuation stripping preserving Devanagari (`U+0900..U+097F`).

| Model | Language | Audio (s) | RTF (CPU) | WER | CER |
|---|---|---:|---:|---:|---:|
| `tiny` | `en` | 90.98 | 0.25 | 0.1368 | 0.0629 |
| `base` | `en` | 90.98 | 0.61 | 0.0802 | 0.0380 |
| `small` | `en` | 90.98 | 2.06 | **0.0613** | **0.0256** |
| `tiny` | `hi` | 113.64 | 1.63 | 1.1386 | 0.9896 |
| `base` | `hi` | 113.64 | 2.81 | 1.1124 | 0.9384 |
| `small` | `hi` | 113.64 | 11.16 | **0.5768** | **0.2212** |
| `tiny` | `mr` | 118.74 | 1.73 | 1.2582 | 1.0529 |
| `base` | `mr` | 118.74 | 4.00 | 1.1374 | 0.9698 |
| `small` | `mr` | 118.74 | 21.98 | **1.1264** | **0.6339** |

- **5 dB Music Interference Ablation (`base`, `en`, `5` utterances):**
  - Unseparated mixture: `WER 0.2115`, `CER 0.1056`, `RTF 0.61`
  - After `htdemucs` vocal extraction: **`WER 0.1250`**, **`CER 0.0440`** (`40.9%` relative WER reduction), at `RTF 35.15` on CPU.
- **Honest limitations:**
  - `tiny` and `base` struggle severely on Devanagari scripts (`hi`/`mr` WER `> 1.0`), often hallucinating wrong scripts or insertions; `small` halves Hindi WER (`1.1124 -> 0.5768`, `CER 0.2212`), while Marathi (`mr`) remains challenging on small Whisper CPU models (`CER 0.6339`). Production Indian-language ASR should upgrade to `whisper-medium`/`large-v3` or IndicWhisper/Conformer on GPU.
  - Diarisation Error Rate (`DER`) was skipped on FLEURS (single-speaker clips without RTTM ground truth) and unit-tested on synthetic multi-speaker turns.

---

## 5. VLM Scene Tagging & Multimodal Retrieval (`eval/eval_vlm_tags.py`, `eval/eval_retrieval.py`)

- **VLM Tagging & Grounding (`deterministic_36_shot_ott_benchmark`):**
  - Executed via local heuristic fallback (no API keys configured in `.env`): **Tag Precision `0.9444`**, **Tag Recall `0.9444`**, **Tag F1 `0.9444`**, **Event Accuracy `1.0000`**, **JSON Validity `1.0000`**, **Grounding Disagreement `0.0000`**, mean latency `1.48 ms/shot`, cost `\$0.00/min`.
- **Multimodal Search Ablation (`24` clips across 8 themes, `20` queries):**
  - `visual_only` (`open_clip ViT-B-32`), `audio_only` (`mfcc_mel_120d`), `text_only` (`all-MiniLM-L6-v2`), and `multimodal_fused` each achieved `R@1 = 1.0000`, `R@5 = 1.0000`, `R@10 = 1.0000`, `MRR = 1.0000`, `nDCG@10 = 1.0000` on the controlled synthetic benchmark.

---

## 6. End-to-End CPU Pipeline Latency (`eval/eval_latency.py`)

Measured on a `6.0 s` `640x360` clip (`device=cpu`, `asr_model=tiny`, `use_cache=False`, cold model loading included):
- `ingest`: `4.523 s` | `shots`: `0.901 s` | `vision`: `52.354 s` | `audio_ai`: `10.092 s` | `speech`: `5.710 s` | `vlm`: `0.072 s` | `search`: `85.231 s` | `highlights`: `13.522 s`
- **Total Elapsed**: `210.541 s` (`RTF 35.09x`, dominated by cold loading `OpenCLIP ViT-B-32` + `all-MiniLM-L6-v2` + frame-by-frame PyTorch YOLOv8). Warm-cached runs or ONNX + GPU execution reduce per-clip latency dramatically.
