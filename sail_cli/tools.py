"""Level-2 local agent tools (shell, files, search, RAG) with defensive parsing for 8B models."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

from .rag_bridge import query_rag

MUTATING_TOOLS = {"shell", "write_file", "edit_file"}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    @property
    def requires_approval(self) -> bool:
        return self.name in MUTATING_TOOLS

    def preview(self) -> str:
        if self.name == "shell":
            return str(self.arguments.get("command") or "")
        if self.name in ("read_file", "write_file", "edit_file", "list_dir"):
            p = str(self.arguments.get("path") or ".")
            if self.name == "write_file":
                c = str(self.arguments.get("content") or "")
                return f"{p} ({len(c)} chars, {c.count(chr(10)) + 1} lines)"
            return p
        if self.name == "grep_search":
            return f"/{self.arguments.get('pattern', '')}/ in {self.arguments.get('path', '.')}"
        if self.name == "rag_search":
            tgt = self.arguments.get("target") or "active"
            return f"[{tgt}] {self.arguments.get('query', '')}"
        return str(self.arguments)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Execute a bash command in the current working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run"},
                    "timeout": {"type": "integer", "description": "Timeout seconds (default 60)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file (creates parent dirs).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact target text inside an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path"},
                    "target": {"type": "string", "description": "Exact existing text to replace"},
                    "replacement": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List entries in a directory (dirs first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default '.')"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search text/regex pattern recursively using ripgrep or Python fallback.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern"},
                    "path": {"type": "string", "description": "Directory or file (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Query a local SQLite FTS5 RAG index inside SAIL_RAG_DIR (~/.config/sail/rag).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "target": {"type": "string", "description": "RAG index/group (optional)"},
                    "category": {"type": "string", "description": "Optional category filter"},
                },
                "required": ["query"],
            },
        },
    },
]


def _resolve_path(path: str, cwd: str) -> str:
    expanded = os.path.expanduser(str(path or ".").strip())
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    return os.path.normpath(os.path.join(cwd, expanded))


def _to_int(val: Any, default: int) -> int:
    try:
        return int(str(val).strip())
    except Exception:
        return default


def _truncate_head_tail(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head - 60
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{text[-tail:]}"


def _human_size(n: int) -> str:
    if n < 1024:
        return f"{n}B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f}K"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f}M"
    return f"{n / 1024 ** 3:.1f}G"


_GUI_APPS = {
    "discord", "spotify", "firefox", "google-chrome", "chromium", "dolphin",
    "kate", "steam", "obs", "blender", "vlc", "gimp", "inkscape", "kdenlive",
    "rpcs3", "code", "zenity", "kcalc", "gnome-calculator",
}


def _should_detach_gui(cmd: str) -> bool:
    if os.name == "nt":
        return False
    s = cmd.strip()
    if not s or any(op in s for op in ("|", ";", "&&", "||", ">", "<")):
        return False
    toks = s.split()
    prog = os.path.basename(toks[0]).lower()
    if prog == "nohup":
        return True
    if prog in _GUI_APPS and not any(t in ("--version", "-v", "--help", "-h") for t in toks[1:]):
        return True
    return False


def _exec_shell(args: dict[str, Any], cwd: str, cancel_event: threading.Event | None) -> tuple[bool, str]:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return False, "error: empty command"
    timeout = max(1, min(600, _to_int(args.get("timeout"), 60)))

    if _should_detach_gui(cmd):
        try:
            subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
            return True, "[exit 0] app iniciado desacoplado (permanece aberto ao fechar o sail)"
        except Exception as exc:
            return False, f"error starting detached app: {exc}"

    try:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except Exception as exc:
        return False, f"error starting shell: {exc}"

    out_parts: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for chunk in iter(lambda: proc.stdout.read(4096), ""):
            out_parts.append(chunk)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    t0 = time.monotonic()
    cancelled = False
    timed_out = False
    while proc.poll() is None:
        if cancel_event and cancel_event.is_set():
            cancelled = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(0.15)
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            break
        if time.monotonic() - t0 > timeout:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            break
        time.sleep(0.05)

    reader.join(timeout=1.5)
    output = _truncate_head_tail("".join(out_parts), 6000)
    if cancelled:
        return False, f"[cancelled]\n{output}".strip()
    if timed_out:
        return False, f"[timeout after {timeout}s]\n{output}".strip()
    rc = proc.returncode
    header = f"[exit {rc}]"
    body = f"{header}\n{output}" if output.strip() else f"{header} (no output)"
    return rc == 0, body


def _exec_read_file(args: dict[str, Any], cwd: str) -> tuple[bool, str]:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return False, "error: missing path"
    path = _resolve_path(raw_path, cwd)
    if not os.path.exists(path):
        return False, f"error: file not found: {path}"
    if os.path.isdir(path):
        return False, f"error: path is a directory: {path} (use list_dir)"
    start = max(1, _to_int(args.get("start_line"), 1))
    end = max(start, _to_int(args.get("end_line"), start + 199))
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
    except Exception as exc:
        return False, f"error reading {path}: {exc}"
    total = len(all_lines)
    if total == 0:
        return True, f"{path}: empty file (0 lines)"
    slice_lines = all_lines[start - 1 : min(end, total)]
    numbered = [f"{i:5d} | {ln.rstrip()}" for i, ln in enumerate(slice_lines, start=start)]
    header = f"{path} (lines {start}-{min(end, total)} of {total})"
    return True, _truncate_head_tail(header + "\n" + "\n".join(numbered), 6000)


def _exec_write_file(args: dict[str, Any], cwd: str) -> tuple[bool, str]:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return False, "error: missing path"
    content = str(args.get("content") if args.get("content") is not None else "")
    path = _resolve_path(raw_path, cwd)
    parent = os.path.dirname(path)
    try:
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return True, f"wrote {path} ({len(content.encode('utf-8'))} bytes, {lines} lines)"
    except Exception as exc:
        return False, f"error writing {path}: {exc}"


def _exec_edit_file(args: dict[str, Any], cwd: str) -> tuple[bool, str]:
    raw_path = str(args.get("path") or "").strip()
    target = args.get("target")
    replacement = args.get("replacement")
    if not raw_path:
        return False, "error: missing path"
    if not target or not isinstance(target, str):
        return False, "error: missing target text"
    if replacement is None:
        replacement = ""
    replacement = str(replacement)
    path = _resolve_path(raw_path, cwd)
    if not os.path.exists(path):
        return False, f"error: file not found: {path}"
    try:
        with open(path, "r", encoding="utf-8") as fh:
            original = fh.read()
        count = original.count(target)
        if count == 0:
            return False, f"error: target text not found in {path} (0 matches)"
        updated = original.replace(target, replacement)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(updated)
        return True, f"edited {path} ({count} occurrence(s) replaced)"
    except Exception as exc:
        return False, f"error editing {path}: {exc}"


def _exec_list_dir(args: dict[str, Any], cwd: str) -> tuple[bool, str]:
    path = _resolve_path(str(args.get("path") or "."), cwd)
    if not os.path.exists(path):
        return False, f"error: directory not found: {path}"
    if not os.path.isdir(path):
        return False, f"error: not a directory: {path}"
    try:
        entries = list(os.scandir(path))
    except Exception as exc:
        return False, f"error listing {path}: {exc}"
    entries.sort(key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
    lines = [f"{path} ({len(entries)} entries):"]
    for e in entries[:150]:
        try:
            if e.is_dir(follow_symlinks=False):
                lines.append(f"  [d] {e.name}/")
            else:
                sz = _human_size(e.stat(follow_symlinks=False).st_size)
                tag = "[l]" if e.is_symlink() else "[f]"
                lines.append(f"  {tag} {e.name} ({sz})")
        except Exception:
            lines.append(f"  [?] {e.name}")
    if len(entries) > 150:
        lines.append(f"  ... ({len(entries) - 150} more)")
    return True, "\n".join(lines)


def _exec_grep_search(args: dict[str, Any], cwd: str) -> tuple[bool, str]:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return False, "error: missing pattern"
    path = _resolve_path(str(args.get("path") or "."), cwd)
    if not os.path.exists(path):
        return False, f"error: path not found: {path}"
    try:
        res = subprocess.run(
            ["rg", "-n", "--no-heading", "--max-count", "5", "--max-filesize", "2M", pattern, path],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
        )
        if res.returncode == 0:
            lines = res.stdout.splitlines()[:50]
            return True, _truncate_head_tail("\n".join(lines), 5000)
        if res.returncode == 1:
            return True, "no matches"
        # Fall through to Python regex on rg error (e.g. invalid regex flags)
    except FileNotFoundError:
        pass
    except Exception:
        pass

    try:
        rx = re.compile(pattern)
    except re.error as exc:
        return False, f"error: invalid regex: {exc}"

    matches: list[str] = []
    targets: list[str] = []
    if os.path.isfile(path):
        targets.append(path)
    else:
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "node_modules", "__pycache__")]
            for fn in files:
                fp = os.path.join(root, fn)
                try:
                    if os.path.getsize(fp) <= 2_000_000:
                        targets.append(fp)
                except Exception:
                    pass
    for fp in targets:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                file_hits = 0
                for lineno, line in enumerate(fh, 1):
                    if rx.search(line):
                        matches.append(f"{fp}:{lineno}:{line.rstrip()[:200]}")
                        file_hits += 1
                        if file_hits >= 5 or len(matches) >= 50:
                            break
        except Exception:
            continue
        if len(matches) >= 50:
            break
    if not matches:
        return True, "no matches"
    return True, _truncate_head_tail("\n".join(matches), 5000)


def _exec_rag_search(args: dict[str, Any], active_rag: str) -> tuple[bool, str]:
    query = str(args.get("query") or "").strip()
    if not query:
        return False, "error: missing query"
    target = str(args.get("target") or "").strip()
    if not target:
        target = active_rag if active_rag not in ("", "none", "off") else "none"
    cat = str(args.get("category") or "").strip() or None
    try:
        res = query_rag(target, query, top_k=4, category=cat, use_vec=True)
        if not res.chunks:
            return True, f"rag[{target}]: no results for '{query}'"
        return True, _truncate_head_tail(
            f"rag[{target}] ({res.mode}, {res.elapsed_ms:.0f}ms)\n{res.context_block}",
            5500,
        )
    except Exception as exc:
        return False, f"rag error: {exc}"


def execute_tool(
    call: ToolCall,
    cwd: str,
    active_rag: str = "none",
    cancel_event: threading.Event | None = None,
) -> tuple[bool, str]:
    name = call.name
    args = call.arguments or {}
    if name == "shell":
        return _exec_shell(args, cwd, cancel_event)
    if name == "read_file":
        return _exec_read_file(args, cwd)
    if name == "write_file":
        return _exec_write_file(args, cwd)
    if name == "edit_file":
        return _exec_edit_file(args, cwd)
    if name == "list_dir":
        return _exec_list_dir(args, cwd)
    if name == "grep_search":
        return _exec_grep_search(args, cwd)
    if name == "rag_search":
        return _exec_rag_search(args, active_rag)
    return False, f"error: unknown tool '{name}'"
