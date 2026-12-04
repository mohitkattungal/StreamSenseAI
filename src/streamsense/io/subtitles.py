"""SRT and WebVTT subtitle building, parsing, and OTT formatting rules.

Why this design:
    * OTT platforms enforce strict subtitle readability limits (commonly 42 chars/line,
      at most 2 lines, ~17 chars/sec reading speed, 1 s min and 7 s max cue duration).
    * Separating pure text-wrapping / duration-fitting logic from ASR/translation
      makes subtitle generation deterministic, testable without ML models, and reusable
      across English, Hindi, and Marathi tracks.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

from streamsense.schemas import SubtitleCue

log = logging.getLogger(__name__)

MAX_CHARS_PER_LINE = 42
MAX_LINES = 2
MAX_CPS = 17.0
MIN_DURATION_S = 1.0
MAX_DURATION_S = 7.0

_TS_RE = re.compile(
    r"(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{3})"
    r"|(?P<m2>\d{2}):(?P<s2>\d{2})\.(?P<ms2>\d{3})"
)


def format_timestamp(seconds: float, *, vtt: bool = False) -> str:
    """Format seconds as ``HH:MM:SS,mmm`` (SRT) or ``HH:MM:SS.mmm`` (WebVTT)."""
    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def parse_timestamp(token: str) -> float:
    """Parse an SRT or WebVTT timestamp string into seconds."""
    m = _TS_RE.fullmatch(token.strip())
    if not m:
        raise ValueError(f"Invalid subtitle timestamp: {token!r}")
    if m.group("h") is not None:
        h, mins, s, ms = (
            int(m.group("h")),
            int(m.group("m")),
            int(m.group("s")),
            int(m.group("ms")),
        )
    else:
        h, mins, s, ms = 0, int(m.group("m2")), int(m.group("s2")), int(m.group("ms2"))
    return h * 3600 + mins * 60 + s + ms / 1000.0


def wrap_lines(text: str, *, max_chars_per_line: int = MAX_CHARS_PER_LINE) -> list[str]:
    """Wrap ``text`` into lines not exceeding ``max_chars_per_line`` characters."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return [""]

    words = cleaned.split(" ")
    lines: list[str] = []
    current = ""

    for word in words:
        while len(word) > max_chars_per_line:
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:max_chars_per_line])
            word = word[max_chars_per_line:]
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars_per_line:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word

    if current:
        lines.append(current)
    return lines


def _reading_chars(text: str) -> int:
    return len(" ".join(text.split()))


def _split_lines_into_blocks(
    lines: list[str],
    *,
    max_lines: int = MAX_LINES,
) -> list[list[str]]:
    return [lines[i : i + max_lines] for i in range(0, len(lines), max_lines)]


def _split_text_for_reading_speed(
    text: str,
    duration_s: float,
    *,
    max_chars_per_line: int = MAX_CHARS_PER_LINE,
    max_lines: int = MAX_LINES,
    max_cps: float = MAX_CPS,
    max_duration_s: float = MAX_DURATION_S,
) -> list[str]:
    """Split text into cue blocks obeying line count and maximum cue duration."""
    lines = wrap_lines(text, max_chars_per_line=max_chars_per_line)
    blocks = _split_lines_into_blocks(lines, max_lines=max_lines)
    if duration_s <= max_duration_s or len(blocks) > 1:
        # Check if any single block still exceeds max_duration_s and has multiple words.
        max_chars_per_block = max_chars_per_line * max_lines
        _ = max_chars_per_block
        if duration_s <= max_duration_s:
            return ["\n".join(b) for b in blocks]

    # If duration exceeds max_duration_s, ensure at least ceil(duration_s / max_duration_s) splits
    # whenever there are enough words to distribute.
    min_chunks = max(len(blocks), int(-(-duration_s // max_duration_s)))
    words = " ".join(text.split()).split(" ")
    if min_chunks > len(blocks) and len(words) >= min_chunks:
        chunk_size = max(1, (len(words) + min_chunks - 1) // min_chunks)
        out: list[str] = []
        for i in range(0, len(words), chunk_size):
            piece = " ".join(words[i : i + chunk_size])
            for blk in _split_lines_into_blocks(
                wrap_lines(piece, max_chars_per_line=max_chars_per_line),
                max_lines=max_lines,
            ):
                out.append("\n".join(blk))
        return out

    # Also split if single cue violates CPS and span allows splitting?
    # Note: splitting doesn't increase total span duration, so CPS depends on total time;
    # line-count splitting above already handles multi-block cues.
    _ = max_cps
    return ["\n".join(b) for b in blocks]


def enforce_ott_rules(
    cues: Sequence[SubtitleCue],
    *,
    max_chars_per_line: int = MAX_CHARS_PER_LINE,
    max_lines: int = MAX_LINES,
    max_cps: float = MAX_CPS,
    min_duration_s: float = MIN_DURATION_S,
    max_duration_s: float = MAX_DURATION_S,
) -> list[SubtitleCue]:
    """Normalise cues to OTT readability rules (line wrap, max lines, min/max duration, CPS)."""
    if not cues:
        return []

    raw_out: list[SubtitleCue] = []
    for cue in sorted(cues, key=lambda c: (c.start_s, c.end_s)):
        cleaned = " ".join(cue.text.split())
        if not cleaned:
            continue

        span = max(cue.duration_s, min_duration_s)
        text_blocks = _split_text_for_reading_speed(
            cleaned,
            span,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            max_cps=max_cps,
            max_duration_s=max_duration_s,
        )

        weights = [max(1, _reading_chars(b)) for b in text_blocks]
        total_w = sum(weights)
        cursor = cue.start_s

        for idx_b, (block_text, w) in enumerate(zip(text_blocks, weights, strict=True)):
            if idx_b < len(text_blocks) - 1:
                alloc = span * (w / total_w)
            else:
                alloc = (cue.start_s + span) - cursor
            needed_for_cps = _reading_chars(block_text) / max_cps
            dur = max(alloc, min_duration_s, needed_for_cps)
            dur = min(dur, max_duration_s)
            start = cursor
            end = round(start + dur, 3)
            raw_out.append(
                SubtitleCue(index=1, start_s=round(start, 3), end_s=end, text=block_text)
            )
            cursor = end

    # Prevent overlaps with subsequent cues while preserving min_duration_s where possible.
    final_out: list[SubtitleCue] = []
    for i, cue in enumerate(raw_out):
        start = cue.start_s
        end = cue.end_s
        if i + 1 < len(raw_out):
            next_start = raw_out[i + 1].start_s
            if end > next_start:
                end = max(start + 0.05, next_start)
        final_out.append(
            SubtitleCue(
                index=i + 1,
                start_s=round(start, 3),
                end_s=round(end, 3),
                text=cue.text,
            )
        )
    return final_out


def to_srt(cues: Sequence[SubtitleCue]) -> str:
    """Serialize subtitle cues into standard SubRip (``.srt``) format."""
    blocks: list[str] = []
    for i, cue in enumerate(cues, start=1):
        start = format_timestamp(cue.start_s, vtt=False)
        end = format_timestamp(cue.end_s, vtt=False)
        blocks.append(f"{i}\n{start} --> {end}\n{cue.text.strip()}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_vtt(cues: Sequence[SubtitleCue]) -> str:
    """Serialize subtitle cues into WebVTT (``.vtt``) format."""
    blocks: list[str] = ["WEBVTT"]
    for cue in cues:
        start = format_timestamp(cue.start_s, vtt=True)
        end = format_timestamp(cue.end_s, vtt=True)
        blocks.append(f"{start} --> {end}\n{cue.text.strip()}")
    return "\n\n".join(blocks) + "\n"


def parse_srt(content: str) -> list[SubtitleCue]:
    """Parse an SRT string into validated :class:`SubtitleCue` objects."""
    normalized = content.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    cues: list[SubtitleCue] = []
    for block in re.split(r"\n{2,}", normalized):
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip() != ""]
        if len(lines) < 2:
            continue
        ts_idx = 1 if "-->" in lines[1] else 0
        if "-->" not in lines[ts_idx]:
            continue
        start_raw, end_raw = (part.strip().split(" ")[0] for part in lines[ts_idx].split("-->", 1))
        text = "\n".join(lines[ts_idx + 1 :])
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_s=parse_timestamp(start_raw),
                end_s=parse_timestamp(end_raw),
                text=text,
            )
        )
    return cues


def parse_vtt(content: str) -> list[SubtitleCue]:
    """Parse a WebVTT string into validated :class:`SubtitleCue` objects."""
    normalized = content.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    blocks = re.split(r"\n{2,}", normalized)
    cues: list[SubtitleCue] = []
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip() != ""]
        if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        ts_idx = 0 if "-->" in lines[0] else (1 if len(lines) > 1 and "-->" in lines[1] else -1)
        if ts_idx < 0:
            continue
        start_raw, end_raw = (part.strip().split(" ")[0] for part in lines[ts_idx].split("-->", 1))
        text = "\n".join(lines[ts_idx + 1 :])
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_s=parse_timestamp(start_raw),
                end_s=parse_timestamp(end_raw),
                text=text,
            )
        )
    return cues


def write_subtitles(
    cues: Sequence[SubtitleCue],
    out_path: str | Path,
    *,
    apply_ott_rules: bool = True,
) -> Path:
    """Write ``cues`` to ``.srt`` or ``.vtt`` (inferred from file suffix)."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    processed = enforce_ott_rules(cues) if apply_ott_rules else list(cues)
    suffix = dst.suffix.lower()
    if suffix == ".srt":
        payload = to_srt(processed)
    elif suffix == ".vtt":
        payload = to_vtt(processed)
    else:
        raise ValueError(f"Unsupported subtitle extension {dst.suffix!r}; expected .srt or .vtt")
    dst.write_text(payload, encoding="utf-8")
    return dst


def read_subtitles(path: str | Path) -> list[SubtitleCue]:
    """Read an ``.srt`` or ``.vtt`` file into :class:`SubtitleCue` objects."""
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    suffix = src.suffix.lower()
    if suffix == ".srt":
        return parse_srt(text)
    if suffix == ".vtt":
        return parse_vtt(text)
    raise ValueError(f"Unsupported subtitle extension {src.suffix!r}; expected .srt or .vtt")
