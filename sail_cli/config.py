"""Portable configuration paths and persistent session preferences for sail."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
_RAW_OLLAMA_URLS = os.environ.get("OLLAMA_URLS", "").strip()
OLLAMA_URLS = [
    u.strip().rstrip("/")
    for u in (_RAW_OLLAMA_URLS.split(",") if _RAW_OLLAMA_URLS else [OLLAMA_URL])
    if u.strip()
] or [OLLAMA_URL]

CONFIG_DIR = os.path.expanduser(os.environ.get("SAIL_CONFIG_DIR", "~/.config/sail"))
DATA_DIR = os.path.expanduser(os.environ.get("SAIL_DATA_DIR", "~/.local/share/sail"))
INDEX_DIR = os.path.expanduser(
    os.environ.get("SAIL_RAG_DIR")
    or os.environ.get("RAG_INDEX_DIR")
    or os.path.join(CONFIG_DIR, "rag")
)
ASK_RAG_PATH = os.environ.get("SAIL_ASK_RAG_PATH", "")
KATE_COPY_PATH = os.environ.get("SAIL_COPY_PATH", "")

STATE_PATH = os.path.join(CONFIG_DIR, "state.json")
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
HISTORY_PATH = os.path.join(DATA_DIR, "input_history.txt")

DEFAULT_MODEL = os.environ.get("SAIL_MODEL", "")
DEFAULT_RAG = os.environ.get("SAIL_RAG", "none")
DEFAULT_NUM_CTX = int(os.environ.get("SAIL_NUM_CTX", "8192"))
DEFAULT_TOP_K = int(os.environ.get("SAIL_TOP_K", "5"))


@dataclass
class AppState:
    last_model: str = DEFAULT_MODEL
    last_rag: str = DEFAULT_RAG
    tools_enabled: bool = True
    auto_approve: bool = False
    think: bool = False
    num_ctx: int = DEFAULT_NUM_CTX
    top_k: int = DEFAULT_TOP_K
    category: str | None = None


def ensure_dirs() -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    os.makedirs(SESSIONS_DIR, exist_ok=True)


def load_state() -> AppState:
    ensure_dirs()
    if not os.path.exists(STATE_PATH):
        return AppState()
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            return AppState()
        cat = raw.get("category")
        if cat in ("", "all", "none"):
            cat = None
        return AppState(
            last_model=str(raw.get("last_model") or DEFAULT_MODEL),
            last_rag=str(raw.get("last_rag") or DEFAULT_RAG),
            tools_enabled=bool(raw.get("tools_enabled", True)),
            auto_approve=bool(raw.get("auto_approve", False)),
            think=bool(raw.get("think", False)),
            num_ctx=int(raw.get("num_ctx") or DEFAULT_NUM_CTX),
            top_k=int(raw.get("top_k") or DEFAULT_TOP_K),
            category=str(cat) if cat else None,
        )
    except Exception:
        return AppState()


def short_cwd(path: str, max_len: int = 32) -> str:
    home = os.path.expanduser("~")
    if path.startswith(home):
        path = "~" + path[len(home):]
    if len(path) <= max_len:
        return path
    return "…" + path[-(max_len - 1):]


def save_state(state: AppState) -> None:
    ensure_dirs()
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(asdict(state), fh, indent=2, ensure_ascii=False)
    os.replace(tmp, STATE_PATH)
