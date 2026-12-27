"""Exact 92-frame reconstructed ASCII boat animation (pink #fa008b -> red #ff2a2a)."""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

from rich.text import Text

ASSET_PATH = Path(__file__).resolve().parent / "assets" / "sail_boat.json.z"

# Exact original GIF palette, swapping ONLY pink (#fa008b) -> red (#ff2a2a)
HEX_COLORS = {
    "c": "#0ee1f3",  # cyan (original #0ee1f3)
    "g": "#11e60d",  # green (original #11e60d)
    "r": "#ff2a2a",  # red (replaces original pink #fa008b)
    "w": "#ffffff",  # white (original #ffffff)
}
ANSI_COLORS = {
    "c": "\x1b[38;2;14;225;243m",
    "g": "\x1b[38;2;17;230;13m",
    "r": "\x1b[38;2;255;42;42m",
    "w": "\x1b[38;2;255;255;255m",
}

_CACHE: tuple[list[list[str]], list[list[str]]] | None = None


def load_frames() -> tuple[list[list[str]], list[list[str]]]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    raw = zlib.decompress(ASSET_PATH.read_bytes()).decode("utf-8")
    data = json.loads(raw)
    _CACHE = (data["c"], data["k"])
    return _CACHE


def frame_count() -> int:
    return len(load_frames()[0])


def render_header_rows(frame_idx: int, width: int = 34, height: int = 15) -> list[Text]:
    """Sample the exact 52x52 decoded frame onto (width x height) Rich Text rows."""
    chars_all, cols_all = load_frames()
    idx = frame_idx % len(chars_all)
    fc = chars_all[idx]
    fk = cols_all[idx]
    rows: list[Text] = []
    # Skip 4 blank sky rows at the very top so the boat fills cleanly
    r_start, r_end = 4, 52
    r_span = r_end - r_start
    for ry in range(height):
        sr = r_start + int(ry * r_span / height)
        if sr >= 52:
            sr = 51
        t = Text()
        cur_col: str | None = None
        buf: list[str] = []
        for cx in range(width):
            sc = int(cx * 52 / width)
            if sc >= 52:
                sc = 51
            ch = fc[sr][sc]
            if ch == "▓":
                ch = "@"
            ck = fk[sr][sc] if ch != " " else " "
            if ck != cur_col:
                if buf:
                    style = HEX_COLORS.get(cur_col, "") if cur_col else ""
                    t.append("".join(buf), style=style)
                    buf = []
                cur_col = ck
            buf.append(ch)
        if buf:
            style = HEX_COLORS.get(cur_col, "") if cur_col else ""
            t.append("".join(buf), style=style)
        rows.append(t)
    return rows


def play_full_animation(fps: float = 25.0) -> int:
    """Play all 92 full-resolution 52x52 reconstructed frames in the terminal."""
    chars_all, cols_all = load_frames()
    delay = 1.0 / max(1.0, fps)
    reset = "\x1b[0m"
    sys.stdout.write("\x1b[?25l\x1b[2J")
    try:
        while True:
            for fc, fk in zip(chars_all, cols_all):
                out = ["\x1b[H"]
                for r in range(52):
                    cur_col = None
                    row_c = fc[r]
                    row_k = fk[r]
                    for c in range(52):
                        ch = row_c[c]
                        ck = row_k[c] if ch != " " else " "
                        if ck != cur_col:
                            out.append(ANSI_COLORS[ck] if ck in ANSI_COLORS else reset)
                            cur_col = ck
                        out.append(ch)
                    out.append(reset + "\n")
                sys.stdout.write("".join(out))
                sys.stdout.flush()
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(reset + "\x1b[?25h\n")
        sys.stdout.flush()
    return 0
