"""Interactive CLI helper for hand-labelling shots into ``eval/labels/vlm_tags_template.csv``.

Usage:
    python scripts/label_vlm_shots.py --shots outputs/shots.json --video-id demo_01 \
        --out eval/labels/vlm_tags_labelled.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from streamsense.video.shots import load_shots_json


def build_template_rows(
    shots_json: Path,
    video_id: str,
    *,
    interactive: bool = False,
) -> list[dict[str, str]]:
    """Create template CSV rows from ``shots.json``, optionally prompting for labels."""
    shots = load_shots_json(shots_json)
    rows: list[dict[str, str]] = []
    for shot in shots:
        if interactive:
            print(
                f"\nShot {shot.shot_id} ({shot.start_s:.2f}s - {shot.end_s:.2f}s) "
                f"keyframe={shot.keyframe_path}"
            )
            setting = (
                input("  gt_setting [stadium/studio/indoor/outdoor/unknown]: ").strip() or "unknown"
            )
            event = (
                input(
                    "  gt_event [none/goal/wicket/celebration/interview/chase/dialogue]: "
                ).strip()
                or "none"
            )
            mood = (
                input("  gt_mood [exciting/celebratory/tense/informative/calm/neutral]: ").strip()
                or "neutral"
            )
            genres = (
                input("  gt_genres (pipe-separated, e.g. sports|highlight_reel): ").strip()
                or "highlight_reel"
            )
            advisory = input("  gt_advisory [none/mild_language/violence]: ").strip() or "none"
        else:
            setting, event, mood, genres, advisory = "unknown", "none", "neutral", "", "none"

        rows.append(
            {
                "video_id": video_id,
                "shot_id": str(shot.shot_id),
                "start_s": f"{shot.start_s:.3f}",
                "end_s": f"{shot.end_s:.3f}",
                "keyframe_path": shot.keyframe_path or "",
                "transcript_snippet": "",
                "gt_setting": setting,
                "gt_event": event,
                "gt_mood": mood,
                "gt_genres": genres,
                "gt_advisory": advisory,
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shots", type=Path, required=True, help="Path to shots.json")
    p.add_argument("--video-id", default="sample_01")
    p.add_argument("--out", type=Path, default=Path("eval/labels/vlm_tags_labelled.csv"))
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()

    rows = build_template_rows(args.shots, args.video_id, interactive=args.interactive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_id",
        "shot_id",
        "start_s",
        "end_s",
        "keyframe_path",
        "transcript_snippet",
        "gt_setting",
        "gt_event",
        "gt_mood",
        "gt_genres",
        "gt_advisory",
    ]
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} shot label row(s) -> {args.out}")


if __name__ == "__main__":
    main()
