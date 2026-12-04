"""Unit tests for Phase P9 evaluation helpers (shot matching & report rendering)."""

from __future__ import annotations

from eval.eval_shots import match_cut_boundaries
from eval.run_all import render_markdown_report


def test_match_cut_boundaries_exact_and_missed() -> None:
    res = match_cut_boundaries([2.0, 4.0, 6.0], [2.05, 4.10, 9.50], tolerance_s=0.25)
    assert res["tp"] == 2.0
    assert res["fp"] == 1.0
    assert res["fn"] == 1.0
    assert abs(res["precision"] - 0.6667) < 1e-3
    assert abs(res["recall"] - 0.6667) < 1e-3


def test_render_markdown_report_reads_sections_cleanly() -> None:
    sample = {
        "shots": {
            "detectors": {
                "content": {
                    "predicted_shots": 6.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "mean_error_ms": 20.0,
                    "runtime_ms": 110.0,
                }
            }
        },
        "latency": {
            "device": "cpu",
            "media_duration_s": 6.0,
            "total_elapsed_s": 12.5,
            "end_to_end_rtf": 2.083,
            "stage_elapsed_s": {"ingest": 0.8, "shots": 0.4},
        },
    }
    md = render_markdown_report(sample)
    assert "Shot Boundary Detection" in md
    assert "`content`" in md
    assert "**RTF**" in md
    assert "`2.083x`" in md
    assert "`ingest`" in md
