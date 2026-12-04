"""Tests for PySceneDetect and OpenCV HSV histogram shot detectors."""

from __future__ import annotations

from pathlib import Path

import pytest

from streamsense.video.shots import detect_shots, load_shots_json, save_shots_json
from tests.conftest import CUT_TIME_S

pytestmark = pytest.mark.needs_ffmpeg


@pytest.mark.parametrize("detector", ["content", "adaptive", "histogram"])
def test_shot_detectors_find_synthetic_hard_cut(
    synthetic_video: Path,
    tmp_path: Path,
    detector: str,
) -> None:
    kf_dir = tmp_path / f"kf_{detector}"
    shots = detect_shots(
        synthetic_video,
        detector=detector,  # type: ignore[arg-type]
        threshold=27.0,
        min_shot_len_s=1.0,
        keyframes_dir=kf_dir,
        keyframe_mode="sharpest" if detector == "histogram" else "middle",
    )
    assert len(shots) == 2
    assert shots[0].end_s == pytest.approx(CUT_TIME_S, abs=0.3)
    assert shots[1].start_s == pytest.approx(CUT_TIME_S, abs=0.3)
    for shot in shots:
        assert shot.keyframe_path is not None
        assert Path(shot.keyframe_path).exists()

    json_path = save_shots_json(shots, tmp_path / "shots.json")
    loaded = load_shots_json(json_path)
    assert len(loaded) == 2
    assert loaded[0].shot_id == 0
