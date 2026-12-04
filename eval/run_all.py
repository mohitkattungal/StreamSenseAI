"""Unified evaluation runner writing ``reports/metrics.json`` and ``reports/report.md``."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from eval._metrics_io import DEFAULT_METRICS_PATH
from streamsense.config import REPO_ROOT
from streamsense.logging_setup import setup_logging

log = logging.getLogger("eval_run_all")


def render_markdown_report(metrics: dict[str, Any]) -> str:
    """Format an honest Markdown summary report strictly from ``metrics``."""
    lines: list[str] = [
        "# StreamSense AI — Automated Evaluation Report",
        "",
        "Generated directly from `reports/metrics.json` without manual edits or estimates.",
        "",
    ]

    if "shots" in metrics:
        lines.extend(
            [
                "## 1. Shot Boundary Detection",
                "",
                "| Detector | Shots | Precision | Recall | F1 | Mean Error (ms) | Runtime (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for det, m in metrics["shots"].get("detectors", {}).items():
            lines.append(
                f"| `{det}` | {int(m['predicted_shots'])} | {m['precision']:.4f} | "
                f"{m['recall']:.4f} | {m['f1']:.4f} | "
                f"{m['mean_error_ms']:.2f} | {m['runtime_ms']:.2f} |"
            )
        lines.append("")

    if "detection" in metrics:
        det = metrics["detection"]
        pre = det.get("pretrained", {})
        ft = det.get("finetuned", {})
        cls_str = ", ".join(det.get("classes", []))
        lines.extend(
            [
                "## 2. Object Detection & Tracking (YOLOv8n + ONNX + ByteTrack)",
                "",
                f"- Test images: `{det.get('test_images', 'N/A')}` | Classes: `{cls_str}`",
                f"- Pretrained YOLOv8n -> **mAP@0.5**: `{pre.get('mAP_50', 0):.4f}`, "
                f"**mAP@0.5:0.95**: `{pre.get('mAP_50_95', 0):.4f}`",
                f"- Fine-tuned YOLOv8n -> **mAP@0.5**: `{ft.get('mAP_50', 0):.4f}`, "
                f"**mAP@0.5:0.95**: `{ft.get('mAP_50_95', 0):.4f}`, "
                f"**Precision**: `{ft.get('precision', 0):.4f}`, "
                f"**Recall**: `{ft.get('recall', 0):.4f}`",
            ]
        )
        if "onnx_benchmark" in metrics:
            ob = metrics["onnx_benchmark"]
            pt = ob["pytorch_cpu"]
            ox = ob["onnx_cpu"]
            lines.append(
                f"- ONNX CPU speedup: `{pt['mean_ms']:.2f} ms` ({pt['fps']:.2f} FPS) "
                f"-> `{ox['mean_ms']:.2f} ms` ({ox['fps']:.2f} FPS), "
                f"**{ob['speedup']['factor']:.2f}x**"
            )
        if "tracking" in metrics:
            tr = metrics["tracking"]
            lines.append(
                f"- ByteTrack MOT: **IDF1**: `{tr['idf1']:.4f}`, "
                f"**MOTA**: `{tr['mota']:.4f}`, ID switches: `{tr['id_switches']}`"
            )
        lines.append("")

    if "audio_enhancement" in metrics:
        lines.extend(
            [
                "## 3. Audio AI (Enhancement, Source Separation & Fingerprinting)",
                "",
                "| Method | SNR (dB) | Input SI-SDR | Output SI-SDR | Improvement (dB) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in metrics["audio_enhancement"].get("noisereduce", []):
            lines.append(
                f"| `noisereduce` | {row['snr_db']} | {row['input_si_sdr_db']:.3f} | "
                f"{row['output_si_sdr_db']:.3f} | +{row['improvement_db']:.3f} |"
            )
        for row in metrics["audio_enhancement"].get("separation", []):
            lines.append(
                f"| `htdemucs` | {row['snr_db']} | {row['input_si_sdr_db']:.3f} | "
                f"{row['output_si_sdr_db']:.3f} | +{row['improvement_db']:.3f} |"
            )
        lines.append("")

    if "audio_classification" in metrics:
        ac = metrics["audio_classification"]
        lines.append(
            f"- 4-class audio classifier (`{ac['num_clips']}` clips): "
            f"**Macro F1 = `{ac['macro_f1']:.4f}`**"
        )
    if "fingerprint" in metrics:
        fp = metrics["fingerprint"]
        lines.extend(
            [
                f"- Fingerprinting (`{fp['index_tracks']}` tracks, "
                f"`{fp['total_hashes']:,}` hashes):",
                "",
                "| Condition | Recall@1 | Recall@5 | Mean Query (ms) |",
                "|---|---:|---:|---:|",
            ]
        )
        for cond, vals in fp.get("conditions", {}).items():
            lines.append(
                f"| `{cond}` | {vals['recall_at_1']:.4f} | "
                f"{vals['recall_at_5']:.4f} | {vals['mean_query_ms']:.2f} |"
            )
        lines.append("")

    if "asr" in metrics:
        lines.extend(
            [
                "## 4. Multilingual Speech & ASR (Google FLEURS)",
                "",
                "| Model | Language | Utterances | Audio (s) | RTF | WER | CER |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in metrics["asr"].get("results", []):
            lines.append(
                f"| `{r['model']}` | `{r['language']}` | {r['num_utterances']} | "
                f"{r['audio_duration_s']:.2f} | {r['rtf']:.2f} | "
                f"{r['wer']:.4f} | {r['cer']:.4f} |"
            )
        if "demucs_ablation_5db_music" in metrics["asr"]:
            ab = metrics["asr"]["demucs_ablation_5db_music"]
            w_no = ab["without_separation"]["wer"]
            w_yes = ab["with_htdemucs"]["wer"]
            lines.append(
                f"\n- **5 dB Music Ablation (`base`, `en`)**: "
                f"WER `{w_no:.4f}` -> `{w_yes:.4f}` (`htdemucs` vocals)"
            )
        lines.append("")

    if "vlm" in metrics:
        v = metrics["vlm"]
        lines.extend(
            [
                "## 5. VLM Scene Tagging & Grounding",
                "",
                f"- `{v['source']}` (`{v['num_shots']}` shots) | "
                f"**Tag F1**: `{v['tag_f1']:.4f}` | "
                f"**Event Acc**: `{v['event_accuracy']:.4f}` | "
                f"**JSON Valid**: `{v['json_validity_rate']:.4f}` | "
                f"**Grounding Disagreement**: `{v['grounding_disagreement_rate']:.4f}`",
                "",
            ]
        )

    if "retrieval" in metrics:
        ret = metrics["retrieval"]
        lines.extend(
            [
                "## 6. Multimodal Search & Retrieval Ablation",
                "",
                f"- Clips: `{ret['num_clips']}` | Queries: `{ret['num_queries']}` | "
                f"Models: `{ret['visual_model']}`, `{ret['text_model']}`, `{ret['audio_model']}`",
                "",
                "| Mode | R@1 | R@5 | R@10 | MRR | nDCG@10 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for mode, m in ret.get("ablation", {}).items():
            lines.append(
                f"| `{mode}` | {m['recall_at_1']:.4f} | {m['recall_at_5']:.4f} | "
                f"{m['recall_at_10']:.4f} | {m['mrr']:.4f} | {m['ndcg_at_10']:.4f} |"
            )
        lines.append("")

    if "latency" in metrics:
        lat = metrics["latency"]
        lines.extend(
            [
                "## 7. End-to-End Pipeline Stage Latency",
                "",
                f"- Device: `{lat['device']}` | Duration: `{lat['media_duration_s']} s` | "
                f"Total: `{lat['total_elapsed_s']} s` | **RTF**: `{lat['end_to_end_rtf']}x`",
                "",
                "| Stage | Elapsed (s) |",
                "|---|---:|",
            ]
        )
        for st, sec in lat.get("stage_elapsed_s", {}).items():
            lines.append(f"| `{st}` | {sec:.3f} |")
        lines.append("")

    return "\n".join(lines)


def run_all_evals(
    *,
    full: bool = False,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    report_path: Path = REPO_ROOT / "reports" / "report.md",
) -> Path:
    """Execute either fast or full evaluation suite and generate ``reports/report.md``."""
    fast_modules = (
        "eval.eval_shots",
        "eval.eval_tracking",
        "eval.eval_fingerprint",
        "eval.eval_vlm_tags",
        "eval.eval_latency",
    )
    full_modules = (
        "eval.eval_detection",
        "eval.eval_separation",
        "eval.eval_asr",
        "eval.eval_retrieval",
    )
    modules = (*fast_modules, *full_modules) if full else fast_modules
    for mod in modules:
        log.info("Running evaluation module: %s", mod)
        subprocess.run([sys.executable, "-m", mod], check=True)

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown_report(metrics_data), encoding="utf-8")
    log.info("Wrote evaluation report -> %s", report_path)
    return report_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--fast", action="store_true", help="Run fast deterministic evaluations only"
    )
    group.add_argument("--full", action="store_true", help="Run all 9 evaluation scripts")
    args = p.parse_args()
    setup_logging("INFO")
    out = run_all_evals(full=bool(args.full))
    print(f"Evaluation complete. Report saved to {out}")


if __name__ == "__main__":
    main()
