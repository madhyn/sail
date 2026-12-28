"""Build a SQLite FTS5 RAG index (*.db) from a local directory of docs/PDFs/code."""
from __future__ import annotations

import os
import re
import sqlite3
import subprocess
from pathlib import Path

from .config import INDEX_DIR

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".py", ".sh", ".json", ".toml", ".yaml", ".yml", ".csv"}
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200


def _read_file_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            out = subprocess.check_output(
                ["pdftotext", "-layout", str(path), "-"],
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            return out.decode("utf-8", errors="replace")
        except Exception:
            return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _chunk_text(text: str) -> list[str]:
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not clean:
        return []
    if len(clean) <= CHUNK_SIZE:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + CHUNK_SIZE)
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def index_directory(src_dir: str, db_name: str | None = None) -> int:
    root = Path(src_dir).expanduser().resolve()
    if not root.is_dir():
        print(f"[index-rag] erro: diretorio inexistente: {root}")
        return 1
    os.makedirs(INDEX_DIR, exist_ok=True)
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", (db_name or root.name).strip()).strip("_").lower() or "custom"
    db_path = Path(INDEX_DIR) / f"{stem}.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE VIRTUAL TABLE chunks USING fts5(source, title, content)")

    files_ok = 0
    chunks_ok = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part in ("node_modules", "__pycache__", ".venv") for part in p.parts):
            continue
        if p.suffix.lower() not in TEXT_EXTS and p.suffix.lower() != ".pdf":
            continue
        text = _read_file_text(p)
        parts = _chunk_text(text)
        if not parts:
            continue
        rel = str(p.relative_to(root))
        for i, ch in enumerate(parts, 1):
            conn.execute(
                "INSERT INTO chunks(source, title, content) VALUES (?, ?, ?)",
                (rel, f"{p.name} #{i}", ch),
            )
            chunks_ok += 1
        files_ok += 1

    conn.commit()
    conn.close()
    print(f"[index-rag] pronto: {db_path} ({files_ok} arquivos, {chunks_ok} chunks FTS5)")
    return 0
