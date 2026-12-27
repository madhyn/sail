"""Portable SQLite FTS5 RAG bridge for sail (auto-discovers *.db in SAIL_RAG_DIR)."""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import INDEX_DIR


@dataclass
class RagProfile:
    key: str
    label: str
    description: str
    size_mb: float
    kind: str  # "index" | "none"
    available: bool = True


@dataclass
class RagQueryResult:
    target: str
    chunks: list[Any] = field(default_factory=list)
    meta: Any = None
    context_block: str = ""
    sources_footer: str = ""
    elapsed_ms: float = 0.0
    mode: str = "none"
    vec_status: str = "disabled"
    linux_auto: bool = False


def list_rag_profiles() -> list[RagProfile]:
    """Discover any local SQLite *.db files inside INDEX_DIR; always includes 'none'."""
    profiles: list[RagProfile] = []
    idx_dir = Path(INDEX_DIR)
    if idx_dir.is_dir():
        for db in sorted(idx_dir.glob("*.db")):
            try:
                size_mb = db.stat().st_size / (1024 * 1024)
            except OSError:
                size_mb = 0.0
            profiles.append(
                RagProfile(
                    key=db.stem,
                    label=db.stem,
                    description=f"SQLite index ({db.name})",
                    size_mb=size_mb,
                    kind="index",
                    available=True,
                )
            )
    profiles.append(
        RagProfile(
            key="none",
            label="none",
            description="No RAG (direct chat)",
            size_mb=0.0,
            kind="none",
            available=True,
        )
    )
    return profiles


def list_nomad_categories() -> list[tuple[str, int]]:
    """Kept as a no-op hook for UI compatibility on virgin installs."""
    return []


def _extract_fts_terms(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_À-ÿ]{3,}", text)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:8])


def query_rag(
    target: str,
    question: str,
    top_k: int = 5,
    category: str | None = None,
    use_vec: bool = False,
) -> RagQueryResult:
    """Query a local SQLite FTS5 *.db discovered in INDEX_DIR, or return empty for 'none'."""
    clean = (target or "none").strip().lower()
    if clean in ("", "none", "off"):
        return RagQueryResult(target="none", mode="none")

    db_path = Path(INDEX_DIR) / f"{clean}.db"
    if not db_path.is_file():
        return RagQueryResult(target=clean, mode="missing")

    t0 = time.perf_counter()
    fts_q = _extract_fts_terms(question)
    chunks: list[dict[str, str]] = []
    if fts_q:
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE '%fts5%'"
                ).fetchall()
            ]
            if tables:
                tbl = tables[0]
                cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                rows = conn.execute(
                    f'SELECT * FROM "{tbl}" WHERE "{tbl}" MATCH ? LIMIT ?',
                    (fts_q, max(1, top_k)),
                ).fetchall()
                for row in rows:
                    vals = [f"{c}: {row[c]}" for c in cols if row[c] is not None and str(row[c]).strip()]
                    if vals:
                        chunks.append({"title": str(row[cols[0]])[:80], "text": "\n".join(vals)[:1400]})
            conn.close()
        except Exception:
            chunks = []

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not chunks:
        return RagQueryResult(target=clean, elapsed_ms=elapsed_ms, mode="fts5")

    ctx_lines = [f"### Contexto RAG ({clean})"]
    footer_lines = [f"fontes ({clean}):"]
    for i, ch in enumerate(chunks, 1):
        ctx_lines.append(f"[{i}] {ch['title']}\n{ch['text']}")
        footer_lines.append(f"  [{i}] {ch['title']}")
    return RagQueryResult(
        target=clean,
        chunks=chunks,
        context_block="\n\n".join(ctx_lines),
        sources_footer="\n".join(footer_lines),
        elapsed_ms=elapsed_ms,
        mode="fts5",
    )


def get_system_prompt(target: str = "none", tools_enabled: bool = True, cwd: str = "") -> str:
    return build_system_prompt(target=target, tools_enabled=tools_enabled, cwd=cwd or os.getcwd())


def build_system_prompt(target: str, tools_enabled: bool, cwd: str) -> str:
    base = (
        "Voce e um assistente tecnico local. Responda de forma direta, objetiva "
        "e tecnicamente precisa. Se faltar dado no contexto, diga claramente o que falta."
    )
    sys_file = Path(INDEX_DIR) / "SYSTEM.md"
    if target not in ("", "none", "off") and sys_file.is_file():
        try:
            custom = sys_file.read_text(encoding="utf-8").strip()
            if custom:
                base = custom
        except Exception:
            pass

    if tools_enabled:
        base += (
            f"\n\n### Ferramentas locais ativas (cwd: {cwd})\n"
            "Ferramentas disponiveis: `shell`, `read_file`, `write_file`, `edit_file`, "
            "`list_dir`, `grep_search`, `rag_search`.\n"
            "Use ferramentas apenas quando precisar inspecionar/alterar arquivos reais, "
            "executar comandos ou consultar um indice RAG local."
        )
    return base
