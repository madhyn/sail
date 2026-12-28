"""Portable Textual TUI for sail."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key
from textual.screen import ModalScreen, Screen
from textual.widgets import Input, ListItem, ListView, Markdown, Static

from .agent import AgentSession, list_sessions, save_to_kate_and_clipboard
from .config import AppState, HISTORY_PATH, save_state, short_cwd
from .media_models import (
    get_media_info,
    is_media_model,
    list_loras,
    run_lora_gen,
    run_sdxl_gen,
    run_whisper_transcribe,
)
from .ollama_client import HUNY_MODEL_NAME, ModelInfo, get_vram_status, list_models, run_hunyuan_3d, warmup_model
from .rag_bridge import RagProfile, list_nomad_categories, list_rag_profiles, query_rag
from .tools import ToolCall

UNDERGROUND_CSS = """
Screen {
    background: #080808;
    color: #e4e4e4;
}

/* ---- Launcher ---- */
#launcher-root {
    background: #080808;
    padding: 1 2;
    height: 1fr;
}

#launcher-banner {
    color: #ff3b30;
    background: #0d0d0d;
    border: solid #2b2b2b;
    padding: 0 2;
    height: auto;
    margin-bottom: 1;
}

#launcher-columns {
    height: 1fr;
}

#launcher-columns.stacked {
    layout: vertical;
}

.picker-pane {
    background: #0d0d0d;
    border: solid #2b2b2b;
    width: 1fr;
    height: 1fr;
    padding: 0 1;
}

#models-pane {
    margin-right: 1;
}

#launcher-columns.stacked #models-pane {
    margin-right: 0;
    margin-bottom: 1;
}

.picker-pane:focus-within {
    border: solid #6a6a6a;
}

.pane-title {
    color: #ff3b30;
    padding: 0 1;
    border-bottom: solid #242424;
    height: 1;
}

ListView {
    background: #0d0d0d;
    height: 1fr;
    scrollbar-background: #0d0d0d;
    scrollbar-color: #2f2f2f;
    scrollbar-color-hover: #555555;
    scrollbar-color-active: #ff3b30;
}

ListItem {
    background: #0d0d0d;
    color: #d4d4d4;
    padding: 0 1;
    height: auto;
}

ListItem.-highlight {
    background: #0d0d0d;
    color: #ff3b30;
    text-style: bold;
    border-left: thick #3d6ee1;
}

ListView:focus > ListItem.-highlight {
    background: #0d0d0d;
    color: #5b8cff;
    text-style: bold;
    border-left: thick #ff3b30;
}

ListView > ListItem.-highlight > Static {
    background: #0d0d0d;
}

ListView:focus > ListItem.-highlight > Static {
    background: #0d0d0d;
}

#launcher-status {
    background: #0d0d0d;
    border: solid #2b2b2b;
    color: #a0a0a0;
    height: auto;
    padding: 0 1;
    margin-top: 1;
}

#launcher-help {
    color: #6e6e6e;
    height: 1;
    padding: 0 1;
    margin-top: 0;
}

#launcher-sign {
    color: #5c2828;
    text-align: right;
    height: 1;
    padding: 0 1;
}

/* ---- Main Shell ---- */
#topbar {
    height: 2;
    background: #101010;
    color: #d0d0d0;
    padding: 0 1;
    border-bottom: solid #2b2b2b;
}

#chat-log {
    height: 1fr;
    background: #080808;
    padding: 0 1;
    scrollbar-background: #080808;
    scrollbar-color: #2b2b2b;
    scrollbar-color-hover: #555555;
    scrollbar-color-active: #ff3b30;
}

#welcome-box {
    color: #707070;
    padding: 0 1;
    margin: 1 0;
    border-left: solid #2e4a22;
}

.msg-user {
    color: #ff3b30;
    background: #0d0d0d;
    border-left: solid #ff3b30;
    padding: 0 1;
    margin-top: 1;
}

.msg-rag {
    color: #7c7c7c;
    background: #0a0a0a;
    border-left: solid #3a3a3a;
    padding: 0 1;
    margin-top: 0;
}

.msg-think {
    color: #666666;
    background: #0a0a0a;
    border-left: solid #333333;
    padding: 0 1;
    margin-top: 0;
}

.msg-tool {
    color: #ffb000;
    background: #100e08;
    border-left: solid #ffb000;
    padding: 0 1;
    margin-top: 1;
}

.msg-tool-out {
    color: #b4b4b4;
    background: #0c0c0c;
    border-left: solid #6b4e00;
    padding: 0 1;
}

.msg-tool-err {
    color: #ff6b6b;
    background: #140a0a;
    border-left: solid #ff4d4d;
    padding: 0 1;
}

.msg-assistant-md {
    color: #e4e4e4;
    background: #080808;
    padding: 0 1;
    margin-top: 1;
}

.msg-footer {
    color: #707070;
    padding: 0 1;
    margin-bottom: 0;
}

.msg-system {
    color: #9c9c9c;
    background: #0c0c0c;
    border-left: solid #383838;
    padding: 0 1;
    margin-top: 1;
}

.msg-error {
    color: #ff4d4d;
    background: #140909;
    border-left: solid #ff4d4d;
    padding: 0 1;
    margin-top: 1;
}

#bottom-dock {
    height: auto;
    background: #0a0a0a;
    padding: 0;
}

#input-row {
    height: 3;
    background: #121212;
    border: solid #3a3a3a;
    padding: 0 1;
}

#input-row:focus-within {
    border: solid #ff3b30;
}

#prompt-prefix {
    width: 2;
    height: 1;
    margin-top: 0;
    color: #ff3b30;
    background: #121212;
}

#prompt-input {
    width: 1fr;
    height: 1;
    background: #121212;
    color: #f0f0f0;
    border: none;
    padding: 0;
}

#prompt-input:focus {
    border: none;
}

#shortcut-bar {
    height: 1;
    background: #0a0a0a;
    color: #6e6e6e;
    padding: 0 1;
}

/* ---- Modals ---- */
ModalScreen {
    align: center middle;
    background: rgba(0, 0, 0, 0.72);
}

#picker-box {
    width: 78;
    max-width: 92%;
    height: 22;
    max-height: 80%;
    background: #0e0e0e;
    border: solid #6a6a6a;
    padding: 1 2;
}

#picker-title {
    color: #ff3b30;
    border-bottom: solid #2b2b2b;
    padding-bottom: 0;
    margin-bottom: 1;
}

#picker-hint {
    color: #6e6e6e;
    margin-top: 1;
    height: 1;
}

#confirm-box {
    width: 78;
    max-width: 94%;
    height: auto;
    max-height: 75%;
    background: #100b08;
    border: solid #ffb000;
    padding: 1 2;
}

#confirm-title {
    color: #ffb000;
    margin-bottom: 1;
}

#confirm-body {
    color: #e4e4e4;
    background: #090909;
    border: solid #2f2f2f;
    padding: 0 1;
    max-height: 14;
    overflow-y: auto;
}

#confirm-actions {
    color: #d0d0d0;
    margin-top: 1;
}
"""


def _load_history() -> list[str]:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8", errors="ignore") as fh:
            return [ln.rstrip("\n") for ln in fh if ln.strip()][-300:]
    except Exception:
        return []


def _append_history(line: str) -> None:
    clean = line.strip()
    if not clean:
        return
    try:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
            fh.write(clean.replace("\n", " ") + "\n")
    except Exception:
        pass


class PromptInput(Input):
    """Input widget with persistent command history on Up/Down."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._history: list[str] = _load_history()
        self._hist_idx: int | None = None
        self._draft: str = ""

    def record(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        if not self._history or self._history[-1] != clean:
            self._history.append(clean)
            if len(self._history) > 300:
                self._history = self._history[-300:]
            _append_history(clean)
        self._hist_idx = None
        self._draft = ""

    def on_key(self, event: Key) -> None:
        if event.key == "up" and self._history:
            if self._hist_idx is None:
                self._draft = self.value
                self._hist_idx = len(self._history) - 1
            elif self._hist_idx > 0:
                self._hist_idx -= 1
            self.value = self._history[self._hist_idx]
            self.cursor_position = len(self.value)
            event.stop()
            event.prevent_default()
        elif event.key == "down" and self._hist_idx is not None:
            if self._hist_idx < len(self._history) - 1:
                self._hist_idx += 1
                self.value = self._history[self._hist_idx]
            else:
                self._hist_idx = None
                self.value = self._draft
            self.cursor_position = len(self.value)
            event.stop()
            event.prevent_default()


class _KeyedItem(ListItem):
    def __init__(self, key: str, label: Text) -> None:
        super().__init__(Static(label, markup=False))
        self.item_key = key


class PickerModal(ModalScreen[str | None]):
    """Flat brutalist modal list selector for models, RAG profiles, or categories."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("q", "cancel", "Cancel"),
    ]

    def __init__(self, title: str, items: list[tuple[str, Text]], current: str | None = None) -> None:
        super().__init__()
        self._title = title
        self._items = items
        self._current = current

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-box"):
            yield Static(f"// {self._title}", id="picker-title", markup=False)
            yield ListView(*[_KeyedItem(k, txt) for k, txt in self._items], id="picker-list")
            yield Static("enter select  |  up/down move  |  esc cancel", id="picker-hint", markup=False)

    def on_mount(self) -> None:
        lv = self.query_one("#picker-list", ListView)
        if self._current is not None:
            for idx, (k, _) in enumerate(self._items):
                if k == self._current:
                    lv.index = idx
                    break
        lv.focus()

    @on(ListView.Selected, "#picker-list")
    def _selected(self, event: ListView.Selected) -> None:
        if isinstance(event.item, _KeyedItem):
            self.dismiss(event.item.item_key)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmToolModal(ModalScreen[str]):
    """Flat approval dialog shown only when auto_approve is False and a mutating tool runs."""

    BINDINGS = [
        Binding("y", "allow_once", "Allow"),
        Binding("enter", "allow_once", "Allow"),
        Binding("a", "allow_auto", "Auto"),
        Binding("n", "deny", "Deny"),
        Binding("escape", "deny", "Deny"),
    ]

    def __init__(self, call: ToolCall) -> None:
        super().__init__()
        self._call = call

    def compose(self) -> ComposeResult:
        detail = self._call.preview()
        if self._call.name == "edit_file":
            tgt = str(self._call.arguments.get("target") or "")[:300]
            rep = str(self._call.arguments.get("replacement") or "")[:300]
            detail = f"{self._call.arguments.get('path')}\n--- target ---\n{tgt}\n--- replacement ---\n{rep}"
        elif self._call.name == "write_file":
            c = str(self._call.arguments.get("content") or "")
            detail = f"{self._call.arguments.get('path')} ({len(c)} chars)\n{c[:400]}"

        with Vertical(id="confirm-box"):
            yield Static(f"// APPROVE TOOL: {self._call.name}", id="confirm-title", markup=False)
            yield Static(detail, id="confirm-body", markup=False)
            yield Static("[Y/Enter] run once   |   [A] enable AUTO (YOLO)   |   [N/Esc] deny", id="confirm-actions", markup=False)

    def action_allow_once(self) -> None:
        self.dismiss("allow")

    def action_allow_auto(self) -> None:
        self.dismiss("auto")

    def action_deny(self) -> None:
        self.dismiss("deny")


class LauncherScreen(Screen[None]):
    """Underground dual-column launcher to pick Ollama model + RAG profile on startup."""

    BINDINGS = [
        Binding("tab", "switch_pane", "Switch"),
        Binding("escape", "focus_models", "Back", show=False),
        Binding("left", "focus_models", "Models"),
        Binding("right", "focus_rag", "RAG"),
        Binding("t", "toggle_tools", "Tools"),
        Binding("a", "toggle_auto", "Auto"),
        Binding("k", "toggle_think", "Think"),
        Binding("r", "refresh", "Refresh"),
        Binding("ctrl+s", "launch", "Launch"),
        Binding("q", "quit_app", "Quit"),
    ]

    def __init__(self, app_ref: "SailApp") -> None:
        super().__init__()
        self.app_ref = app_ref
        self._models: list[ModelInfo] = []
        self._profiles: list[RagProfile] = []
        self._selected_model: str = app_ref.state.last_model
        self._selected_rag: str = app_ref.state.last_rag
        self._ollama_err: str | None = None
        self._anim_frame: int = 0
        self._hw_lines: list[tuple[str, str]] | None = None

    def _build_header(self, mode_tag: str) -> Text:
        if self._hw_lines is None:
            import platform
            import subprocess

            cpu = platform.processor() or "CPU"
            try:
                if os.name == "nt":
                    import winreg
                    with winreg.OpenKey(
                        winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                    ) as key:
                        cpu = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
                else:
                    for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
                        if line.startswith("model name"):
                            cpu = line.split(":", 1)[1].strip()
                            break
            except Exception:
                pass
            cpu_short = cpu.replace("(R)", "").replace("(TM)", "").replace("CPU ", "").strip()[:36]

            ram_str = "?"
            try:
                if os.name == "nt":
                    import ctypes
                    class _MEMSTAT(ctypes.Structure):
                        _fields_ = [
                            ("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                        ]
                    ms = _MEMSTAT()
                    ms.dwLength = ctypes.sizeof(_MEMSTAT)
                    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
                    ram_str = f"{ms.ullTotalPhys / (1024 ** 3):.1f} GB"
                else:
                    for line in open("/proc/meminfo", encoding="utf-8", errors="ignore"):
                        if line.startswith("MemTotal:"):
                            kb = int(line.split()[1])
                            ram_str = f"{kb / (1024 * 1024):.1f} GB"
                            break
            except Exception:
                pass

            gpu_str = "sem NVIDIA"
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).decode("utf-8", errors="ignore").strip().splitlines()
                if out:
                    name, mb = [p.strip() for p in out[0].split(",", 1)]
                    vram_gb = float(mb) / 1024.0
                    gpu_str = f"{name.replace('NVIDIA ', '')} ({vram_gb:.1f} GB VRAM)"
            except Exception:
                pass

            self._hw_lines = [
                ("", "#707070"),
                ("", "#707070"),
                ("// :: HUB DE MODELOS LOCAIS ::", "#ff2a2a"),
                (f"// host: {platform.node()} | cwd: {short_cwd(self.app_ref.cwd, 32)}", "#0ee1f3"),
                ("", "#707070"),
                (f"  CPU : {cpu_short}", "#d4d4d4"),
                (f"  RAM : {ram_str}", "#d4d4d4"),
                (f"  GPU : {gpu_str}", "#d4d4d4"),
                ("  MODE: offline · fts5+vec · vram-guard", "#707070"),
                ("", "#707070"),
                ("  FLOW: tab/arrows · enter · esc", "#555555"),
                ("        t tools · a yolo · k think", "#555555"),
                ("        r refresh · q quit", "#555555"),
                ("", "#707070"),
                ("  RUN : sail  |  sail --yolo", "#0ee1f3"),
            ]

        from .boat_anim import render_header_rows

        boat_rows = render_header_rows(self._anim_frame, width=34, height=15)
        t = Text()
        for i, b_row in enumerate(boat_rows):
            t.append_text(b_row)
            if i < len(self._hw_lines):
                i_txt, i_col = self._hw_lines[i]
                t.append("   ")
                t.append(i_txt, style=i_col)
            if i < len(boat_rows) - 1:
                t.append("\n")
        return t

    def _tick_cat_anim(self) -> None:
        from .boat_anim import frame_count

        self._anim_frame = (self._anim_frame + 2) % frame_count()
        mode_tag = "sail"
        try:
            self.query_one("#launcher-banner", Static).update(self._build_header(mode_tag))
        except Exception:
            pass

    def compose(self) -> ComposeResult:
        mode_tag = "sail"
        with Vertical(id="launcher-root"):
            yield Static(self._build_header(mode_tag), id="launcher-banner")
            with Horizontal(id="launcher-columns"):
                with Vertical(id="models-pane", classes="picker-pane"):
                    yield Static("MODELS (ollama / media)", classes="pane-title", markup=False)
                    yield ListView(id="models-list")
                with Vertical(id="rag-pane", classes="picker-pane"):
                    yield Static("RAG / LORA / INFO", classes="pane-title", markup=False)
                    yield ListView(id="rag-list")
            yield Static("", id="launcher-status", markup=False)
            yield Static(
                "tab/arrows move  |  enter model->rag->start  |  t tools  a auto  k think  r refresh  esc preset  q quit",
                id="launcher-help",
                markup=False,
            )
            yield Static("~madhyn", id="launcher-sign", markup=False)

    def on_mount(self) -> None:
        self._apply_responsive_layout()
        self._populate()
        self.set_interval(0.09, self._tick_cat_anim)
        self.query_one("#models-list", ListView).focus()

    def on_resize(self) -> None:
        self._apply_responsive_layout()

    def _apply_responsive_layout(self) -> None:
        cols = self.query_one("#launcher-columns")
        if self.size.width < 92:
            cols.add_class("stacked")
        else:
            cols.remove_class("stacked")

    def _format_model_item(self, m: ModelInfo) -> Text:
        t = Text()
        prefix = "● " if m.in_vram else "  "
        t.append(prefix, style="#ff3b30" if m.in_vram else "#505050")
        t.append(m.name, style="#e8e8e8")
        meta = []
        if m.size_gb > 0:
            meta.append(f"{m.size_gb:.1f}GB")
        if m.quant:
            meta.append(m.quant)
        if m.supports_tools:
            meta.append("tools")
        if m.in_vram and m.processor:
            meta.append(f"IN VRAM {m.processor}")
        if meta:
            t.append("  " + " | ".join(meta), style="#787878" if not m.in_vram else "#ff3b30")
        return t

    def _format_rag_item(self, p: RagProfile) -> Text:
        t = Text()
        tag = "A" if p.kind == "auto" else ("H" if p.kind == "hybrid" else ("G" if p.kind == "group" else ("I" if p.kind == "index" else "-")))
        t.append(f"[{tag}] ", style="#ff3b30" if p.kind in ("auto", "hybrid") else "#6e6e6e")
        t.append(f"{p.label:<10}", style="#e8e8e8")
        if p.kind == "auto":
            t.append(" smart  ", style="#ff3b30")
        elif p.size_mb > 0:
            t.append(f" {p.size_mb:5.0f}M ", style="#ffb000" if p.kind == "hybrid" else "#787878")
        else:
            t.append("     -  ", style="#505050")
        t.append(p.description, style="#7a7a7a")
        return t

    def _populate(self) -> None:
        self._models, self._ollama_err = list_models()
        self._profiles = list_rag_profiles()

        mlv = self.query_one("#models-list", ListView)
        mlv.clear()
        if self._models:
            sel_idx = 0
            for idx, m in enumerate(self._models):
                mlv.append(_KeyedItem(m.name, self._format_model_item(m)))
                if m.name == self._selected_model:
                    sel_idx = idx
            mlv.index = sel_idx
            self._selected_model = self._models[sel_idx].name
        else:
            mlv.append(_KeyedItem(self._selected_model, Text(self._ollama_err or "nenhum modelo chat encontrado", style="#ff4d4d")))

        self._refresh_right_pane()
        self._update_status()

    def _refresh_right_pane(self) -> None:
        rlv = self.query_one("#rag-list", ListView)
        rlv.clear()
        meta = get_media_info(self._selected_model)
        if meta is None:
            sel_r = 0
            for idx, p in enumerate(self._profiles):
                rlv.append(_KeyedItem(p.key, self._format_rag_item(p)))
                if p.key == self._selected_rag:
                    sel_r = idx
            rlv.index = sel_r
            if self._profiles:
                self._selected_rag = self._profiles[sel_r].key
            return
        if meta["kind"] == "lora":
            loras = list_loras()
            for lp in loras:
                rlv.append(_KeyedItem(str(lp), Text(f" {lp.stem}  (.safetensors)", style="#ff3b30")))
            if loras:
                rlv.index = 0
                self._selected_rag = str(loras[0])
            else:
                rlv.append(_KeyedItem("none", Text(" nenhum LoRA configurado em models.json", style="#888888")))
            return
        for line in meta["info"].splitlines():
            rlv.append(_KeyedItem("none", Text(f" {line}", style="#b8b8b8")))
        self._selected_rag = "none"

    def _update_status(self) -> None:
        t = Text()
        t.append("PRESET: ", style="#707070")
        t.append(self._selected_model, style="#ff3b30")
        t.append("  |  RAG: ", style="#707070")
        t.append(self._selected_rag, style="#e4e4e4")
        t.append("  |  TOOLS: ", style="#707070")
        t.append("ON" if self.app_ref.tools_enabled else "OFF", style="#ff3b30" if self.app_ref.tools_enabled else "#707070")
        t.append("  |  MODE: ", style="#707070")
        if self.app_ref.auto_approve:
            t.append("[AUTO/YOLO]", style="#ff4d4d")
        else:
            t.append("[ASK]", style="#ffb000")
        t.append("  |  THINK: ", style="#707070")
        t.append("ON" if self.app_ref.think else "OFF", style="#ffb000" if self.app_ref.think else "#707070")
        if self._ollama_err:
            t.append(f"\nERR: {self._ollama_err}", style="#ff4d4d")
        self.query_one("#launcher-status", Static).update(t)

    @on(ListView.Highlighted, "#models-list")
    def _model_hl(self, event: ListView.Highlighted) -> None:
        if isinstance(event.item, _KeyedItem) and self._models:
            self._selected_model = event.item.item_key
            self._refresh_right_pane()
            self._update_status()

    @on(ListView.Highlighted, "#rag-list")
    def _rag_hl(self, event: ListView.Highlighted) -> None:
        if isinstance(event.item, _KeyedItem):
            self._selected_rag = event.item.item_key
            self._update_status()

    @on(ListView.Selected, "#models-list")
    def _model_sel(self, event: ListView.Selected) -> None:
        if isinstance(event.item, _KeyedItem) and self._models:
            self._selected_model = event.item.item_key
            meta = get_media_info(self._selected_model)
            if meta is not None and meta["kind"] != "lora":
                self._selected_rag = "none"
                self._commit_and_enter()
                return
            if meta is not None and meta["kind"] == "lora":
                self._refresh_right_pane()
                self.query_one("#rag-list", ListView).focus()
                return
            self.app_ref.trigger_warmup(self._selected_model)
            self._refresh_right_pane()
            self._update_status()
        self.query_one("#rag-list", ListView).focus()

    @on(ListView.Selected, "#rag-list")
    def _rag_sel(self, event: ListView.Selected) -> None:
        if isinstance(event.item, _KeyedItem):
            self._selected_rag = event.item.item_key
        self._commit_and_enter()

    def _commit_and_enter(self) -> None:
        self.app_ref.apply_selection(self._selected_model, self._selected_rag)
        self.dismiss()

    def action_switch_pane(self) -> None:
        mlv = self.query_one("#models-list", ListView)
        rlv = self.query_one("#rag-list", ListView)
        if mlv.has_focus:
            rlv.focus()
        else:
            mlv.focus()

    def action_focus_models(self) -> None:
        self.query_one("#models-list", ListView).focus()

    def action_focus_rag(self) -> None:
        self.query_one("#rag-list", ListView).focus()

    def action_toggle_tools(self) -> None:
        self.app_ref.tools_enabled = not self.app_ref.tools_enabled
        self._update_status()

    def action_toggle_auto(self) -> None:
        self.app_ref.auto_approve = not self.app_ref.auto_approve
        self._update_status()

    def action_toggle_think(self) -> None:
        self.app_ref.think = not self.app_ref.think
        self._update_status()

    def action_refresh(self) -> None:
        self._populate()

    def action_launch(self) -> None:
        self._commit_and_enter()

    def action_launch_saved(self) -> None:
        self._commit_and_enter()

    def action_quit_app(self) -> None:
        self.app_ref.exit()


class SailApp(App[None]):
    """Main underground agent TUI application."""

    CSS = UNDERGROUND_CSS
    TITLE = "sail"

    BINDINGS = [
        Binding("ctrl+o", "open_model_picker", "Model", priority=True),
        Binding("f2", "open_model_picker", "Model", priority=True),
        Binding("ctrl+b", "open_launcher", "Menu", priority=True),
        Binding("ctrl+r", "open_rag_picker", "RAG", priority=True),
        Binding("ctrl+t", "toggle_tools", "Tools", priority=True),
        Binding("ctrl+a", "toggle_auto", "Auto", priority=True),
        Binding("ctrl+y", "copy_last", "Kate", priority=True),
        Binding("ctrl+v", "paste_image", "Paste", priority=True),
        Binding("ctrl+f", "browse_image", "Browse", priority=True),
        Binding("ctrl+l", "clear_chat", "Clear", priority=True),
        Binding("ctrl+x", "stop_turn", "Stop", priority=True),
        Binding("escape", "stop_turn_if_busy", "Stop", show=False),
        Binding("ctrl+c", "handle_ctrl_c", "Quit", priority=True, show=False),
    ]

    def __init__(
        self,
        state: AppState,
        model: str,
        rag_target: str,
        tools_enabled: bool,
        auto_approve: bool,
        think: bool,
        category: str | None = None,
        show_launcher: bool = True,
        cwd: str | None = None,
    ) -> None:
        super().__init__()
        self.state = state
        self.cwd = os.path.abspath(cwd or os.getcwd())
        self.tools_enabled = tools_enabled
        self.auto_approve = auto_approve
        self.think = think
        self.show_launcher = show_launcher
        self.session = AgentSession(
            model=model,
            rag_target=rag_target,
            tools_enabled=tools_enabled,
            auto_approve=auto_approve,
            think=think,
            cwd=self.cwd,
            num_ctx=state.num_ctx,
            top_k=state.top_k,
            category=category,
        )
        self._busy = False
        self._run_state = "IDLE"
        self._cancel_event = threading.Event()
        self._current_md: Markdown | None = None
        self._current_md_buf: str = ""
        self._last_md_flush: float = 0.0
        self._current_think_widget: Static | None = None
        self._current_think_buf: str = ""
        self._last_ctrl_c: float = 0.0
        self._attached_media: list[dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar", markup=False)
        yield VerticalScroll(id="chat-log")
        with Vertical(id="bottom-dock"):
            yield Static("", id="media-bar", markup=False)
            with Horizontal(id="input-row"):
                yield Static("> ", id="prompt-prefix", markup=False)
                yield PromptInput(placeholder="pergunta, instrucao ou /help ...", id="prompt-input")
            yield Static(
                "^B menu  ^O/F2 model  ^R rag/lora  ^T tools  ^A auto  ^V colar  ^F buscar  ^Y copy  ^L clear  ^X stop",
                id="shortcut-bar",
                markup=False,
            )

    def on_mount(self) -> None:
        self._render_topbar()
        self._add_welcome()
        if self.show_launcher:
            self.push_screen(LauncherScreen(self), callback=self._after_launcher)
        else:
            self.trigger_warmup(self.session.model)
            self.query_one("#prompt-input", PromptInput).focus()

    def _after_launcher(self, _: None = None) -> None:
        self.session.tools_enabled = self.tools_enabled
        self.session.auto_approve = self.auto_approve
        self.session.think = self.think
        self._persist_state()
        self._render_topbar()
        if self.session.model == HUNY_MODEL_NAME:
            self._add_sys_msg(
                f"modo geracao 3D: model={self.session.model} (sem RAG)\n"
                "  ^V colar imagem do clipboard  |  ^F abrir seletor de arquivo  |  Enter gerar malha 3D"
            )
        else:
            self._add_sys_msg(
                f"sessao pronta: model={self.session.model} | rag={self.session.rag_target} | "
                f"tools={'ON' if self.tools_enabled else 'OFF'} | "
                f"mode={'AUTO' if self.auto_approve else 'ASK'} | think={'ON' if self.think else 'OFF'}"
            )
        self.trigger_warmup(self.session.model)
        self.query_one("#prompt-input", PromptInput).focus()

    def apply_selection(self, model: str, rag_target: str) -> None:
        self.session.model = model
        self.session.rag_target = rag_target
        if rag_target == "none":
            self.session.category = None
        self.session.tools_enabled = self.tools_enabled
        self.session.auto_approve = self.auto_approve
        self.session.think = self.think
        self._persist_state()
        self._render_topbar()

    def _persist_state(self) -> None:
        self.state.last_model = self.session.model
        self.state.last_rag = self.session.rag_target
        self.state.tools_enabled = self.tools_enabled
        self.state.think = self.think
        self.state.category = self.session.category
        # Do not overwrite default safe mode when --yolo was passed
        save_state(self.state)

    def _render_topbar(self) -> None:
        mode_name = "sail"
        t = Text()
        t.append(f"{mode_name} // ", style="#ff3b30")
        t.append(self.session.model, style="#e8e8e8")
        t.append(" │ RAG:", style="#505050")
        rag_disp = self.session.rag_target
        if self.session.category and rag_disp != "none":
            rag_disp += f":{self.session.category}"
        t.append(rag_disp, style="#ff3b30" if rag_disp != "none" else "#707070")
        t.append(" │ TOOLS:", style="#505050")
        t.append("ON" if self.tools_enabled else "OFF", style="#ffb000" if self.tools_enabled else "#707070")
        t.append(" │ ", style="#505050")
        if self.auto_approve:
            t.append("[AUTO]", style="#ff4d4d")
        else:
            t.append("[ASK]", style="#ffb000")
        t.append(" │ THINK:", style="#505050")
        t.append("ON" if self.think else "OFF", style="#ffb000" if self.think else "#707070")
        t.append(" │ ", style="#505050")
        t.append(short_cwd(self.session.cwd, 24), style="#8a8a8a")
        if self._run_state != "IDLE":
            t.append(f"  [{self._run_state}]", style="#ff3b30" if self._run_state in ("STREAMING", "SEARCHING") else "#ffb000")
        self.query_one("#topbar", Static).update(t)

    def _add_welcome(self) -> None:
        log = self.query_one("#chat-log", VerticalScroll)
        if log.query("#welcome-box"):
            return
        banner = (
            "// sail :: local ollama + hybrid rag agent shell\n"
            "// slash: /help /model /rag /cat /tools /auto /think /search /sources /copy /vram /sessions /load /cd /clear /exit"
        )
        log.mount(Static(banner, id="welcome-box", markup=False))

    def _mount_and_scroll(self, widget: Any) -> None:
        log = self.query_one("#chat-log", VerticalScroll)
        log.mount(widget)
        log.scroll_end(animate=False)

    def _add_sys_msg(self, text: str) -> None:
        self._mount_and_scroll(Static(text, classes="msg-system", markup=False))

    def _add_err_msg(self, text: str) -> None:
        self._mount_and_scroll(Static(text, classes="msg-error", markup=False))

    def _render_media_bar(self) -> None:
        bar = self.query_one("#media-bar", Static)
        if not self._attached_media:
            bar.update("")
            return
        lines = [f"▾ 📎 {len(self._attached_media)} Media(s) attached"]
        for i, item in enumerate(self._attached_media, 1):
            kb = max(1, item["size"] // 1024)
            lines.append(f"    {i}. {item['label']} · {kb} KB · {item['mime']}")
        bar.update("\n".join(lines))

    def action_browse_image(self) -> None:
        import mimetypes
        import subprocess
        from pathlib import Path

        def _pick() -> None:
            try:
                out = subprocess.check_output(
                    [
                        "zenity",
                        "--file-selection",
                        "--title=Selecionar imagem",
                        "--file-filter=Imagens | *.png *.jpg *.jpeg *.webp",
                    ],
                    stderr=subprocess.DEVNULL,
                ).decode("utf-8", errors="ignore").strip()
            except subprocess.CalledProcessError:
                return
            except Exception as exc:
                self.call_from_thread(self._add_err_msg, f"seletor indisponivel: {exc}")
                return
            if not out or not os.path.isfile(out):
                return
            p = Path(out)
            mime = mimetypes.guess_type(str(p))[0] or "image/png"
            size = p.stat().st_size
            self._attached_media.append(
                {"path": str(p), "label": p.name, "size": size, "mime": mime}
            )
            self.call_from_thread(self._render_media_bar)

        threading.Thread(target=_pick, daemon=True).start()

    def action_paste_image(self) -> None:
        import subprocess
        from pathlib import Path

        inp = self.query_one("#prompt-input", PromptInput)
        img_types = ("image/png", "image/jpeg", "image/webp")

        def _insert_text(val: str) -> None:
            if not val:
                return
            cur = inp.value
            sep = " " if (cur and not cur.endswith(" ")) else ""
            inp.value = f"{cur}{sep}{val}"
            inp.cursor_position = len(inp.value)

        def _attach_image(data: bytes, mime: str) -> None:
            ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[mime]
            out = Path("/tmp") / f"sail_clip_{int(time.time() * 1000)}.{ext}"
            out.write_bytes(data)
            self._attached_media.append(
                {"path": str(out), "label": "clipboard", "size": len(data), "mime": mime}
            )
            self._render_media_bar()

        # 1. Wayland (wl-paste)
        try:
            types_out = subprocess.check_output(
                ["wl-paste", "--list-types"], stderr=subprocess.DEVNULL, timeout=2
            ).decode("utf-8", errors="ignore").splitlines()
            mime = next((m for m in img_types if m in types_out), None)
            if mime:
                data = subprocess.check_output(
                    ["wl-paste", "--no-newline", "--type", mime], stderr=subprocess.DEVNULL, timeout=3
                )
                _attach_image(data, mime)
                return
            txt = subprocess.check_output(
                ["wl-paste", "--no-newline"], stderr=subprocess.DEVNULL, timeout=2
            ).decode("utf-8", errors="ignore")
            _insert_text(txt)
            return
        except Exception:
            pass

        # 2. X11 fallback (xclip)
        try:
            targets = subprocess.check_output(
                ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"],
                stderr=subprocess.DEVNULL, timeout=2
            ).decode("utf-8", errors="ignore").splitlines()
            mime = next((m for m in img_types if m in targets), None)
            if mime:
                data = subprocess.check_output(
                    ["xclip", "-selection", "clipboard", "-t", mime, "-o"],
                    stderr=subprocess.DEVNULL, timeout=3
                )
                _attach_image(data, mime)
                return
            txt = subprocess.check_output(
                ["xclip", "-selection", "clipboard", "-o"],
                stderr=subprocess.DEVNULL, timeout=2
            ).decode("utf-8", errors="ignore")
            _insert_text(txt)
        except Exception as exc:
            self._add_err_msg(f"clipboard indisponivel: {exc}")

    @work(thread=True, exclusive=False)
    def trigger_warmup(self, model: str) -> None:
        def set_st(s: str) -> None:
            if not self._busy:
                self._run_state = s
                self._render_topbar()

        self.call_from_thread(set_st, "WARMING")
        ok, msg = warmup_model(model, num_ctx=self.session.num_ctx)
        if not ok:
            self.call_from_thread(self._add_err_msg, f"warmup falhou ({model}): {msg}")
        self.call_from_thread(set_st, "IDLE")

    @on(Input.Submitted, "#prompt-input")
    def _on_submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        inp = self.query_one("#prompt-input", PromptInput)
        inp.value = ""
        if not text and not self._attached_media:
            return
        if text:
            inp.record(text)

        if text.startswith("/"):
            first = text.split(None, 1)[0].lower()
            is_known_slash = first in (
                "/help", "/model", "/rag", "/cat", "/tools", "/auto", "/think",
                "/search", "/sources", "/copy", "/vram", "/sessions", "/load",
                "/cd", "/clear", "/exit", "/quit",
            )
            if is_known_slash or self.session.model != HUNY_MODEL_NAME:
                self._handle_slash(text)
                return

        if self._busy:
            self._add_sys_msg("ocupado gerando resposta — pressione Ctrl+X ou Esc para parar.")
            return

        self._mount_and_scroll(Static(f"> {text}", classes="msg-user", markup=False))
        self._start_turn_worker(text)

    def _handle_slash(self, line: str) -> None:
        parts = line.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit", "/q"):
            self.exit()
            return
        if cmd == "/help":
            self._add_sys_msg(
                "Comandos:\n"
                "  /model [nome]        trocar modelo Ollama (ou ^O / F2)\n"
                "  /rag [perfil]        trocar indice RAG (ou ^R)\n"
                "  /cat [categoria|all] filtrar categoria no RAG (quando suportado)\n"
                "  /tools [on|off]      ligar/desligar tools nivel 2 (ou ^T)\n"
                "  /auto [on|off]       ligar/desligar YOLO sem confirmacao (ou ^A)\n"
                "  /think [on|off]      alternar thinking do Qwen3\n"
                "  /search <consulta>   busca direta no RAG sem chamar LLM\n"
                "  /sources             exibir trechos usados na ultima resposta\n"
                "  /copy                copiar ultima resposta para o Kate (ou ^Y)\n"
                "  /vram                status Ollama /api/ps + nvidia-smi\n"
                "  /sessions            listar sessoes salvas\n"
                "  /load <id>           carregar sessao salva\n"
                "  /cd <dir>            trocar diretorio de trabalho das tools\n"
                "  /clear               limpar historico da sessao (ou ^L)\n"
                "  /exit                sair"
            )
            return
        if cmd == "/model":
            if arg:
                self.session.model = arg
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg(f"modelo alterado para {arg}")
                self.trigger_warmup(arg)
            else:
                self.action_open_model_picker()
            return
        if cmd == "/rag":
            if arg:
                self.session.rag_target = arg.lower()
                if self.session.rag_target == "none":
                    self.session.category = None
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg(f"rag alterado para {self.session.rag_target}")
            else:
                self.action_open_rag_picker()
            return
        if cmd == "/cat":
            if arg.lower() in ("all", "none", "clear"):
                self.session.category = None
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg("filtro de categoria removido.")
            elif arg:
                self.session.category = arg
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg(f"categoria definida: {arg}")
            else:
                self._open_category_picker()
            return
        if cmd == "/tools":
            if arg.lower() in ("on", "1", "true"):
                self.tools_enabled = True
            elif arg.lower() in ("off", "0", "false"):
                self.tools_enabled = False
            else:
                self.tools_enabled = not self.tools_enabled
            self.session.tools_enabled = self.tools_enabled
            self._persist_state()
            self._render_topbar()
            self._add_sys_msg(f"tools: {'ON' if self.tools_enabled else 'OFF'}")
            return
        if cmd == "/auto":
            if arg.lower() in ("on", "1", "true", "yolo"):
                self.auto_approve = True
            elif arg.lower() in ("off", "0", "false", "ask", "safe"):
                self.auto_approve = False
            else:
                self.auto_approve = not self.auto_approve
            self.session.auto_approve = self.auto_approve
            self._render_topbar()
            self._add_sys_msg(f"mode: {'[AUTO/YOLO]' if self.auto_approve else '[ASK]'}")
            return
        if cmd == "/think":
            if arg.lower() in ("on", "1", "true"):
                self.think = True
            elif arg.lower() in ("off", "0", "false"):
                self.think = False
            else:
                self.think = not self.think
            self.session.think = self.think
            self._persist_state()
            self._render_topbar()
            self._add_sys_msg(f"think: {'ON' if self.think else 'OFF'}")
            return
        if cmd == "/search":
            if not arg:
                self._add_err_msg("uso: /search <consulta>")
                return
            self._run_direct_search(arg)
            return
        if cmd == "/sources":
            rr = self.session.last_rag_result
            if not rr or not rr.chunks:
                self._add_sys_msg("nenhum trecho RAG usado na ultima resposta.")
                return
            lines = [f"Ultimas fontes ({rr.target} | {rr.mode} | {rr.elapsed_ms:.0f}ms):"]
            for i, c in enumerate(rr.chunks, 1):
                lines.append(
                    f"\n[{i}] {c.source} | {c.category} | {c.tier} | {c.title}\n"
                    f"{c.content[:500]}"
                )
            self._add_sys_msg("\n".join(lines))
            return
        if cmd == "/copy":
            self.action_copy_last()
            return
        if cmd == "/vram":
            self._add_sys_msg(get_vram_status())
            return
        if cmd == "/sessions":
            rows = list_sessions(limit=15)
            if not rows:
                self._add_sys_msg("nenhuma sessao salva ainda.")
                return
            lines = ["Sessoes recentes:"]
            for r in rows:
                lines.append(f"  {r['id']}  ({r['turns']} msgs)  {r['preview']}")
            self._add_sys_msg("\n".join(lines))
            return
        if cmd == "/load":
            if not arg:
                self._add_err_msg("uso: /load <session_id>")
                return
            ok, msg = self.session.load_session(arg)
            if ok:
                self._add_sys_msg(msg)
            else:
                self._add_err_msg(msg)
            return
        if cmd == "/cd":
            if not arg:
                self._add_sys_msg(f"cwd: {self.session.cwd}")
                return
            target_dir = os.path.abspath(os.path.expanduser(arg))
            if not os.path.isabs(arg):
                target_dir = os.path.abspath(os.path.join(self.session.cwd, arg))
            if os.path.isdir(target_dir):
                self.session.cwd = target_dir
                self.cwd = target_dir
                self._render_topbar()
                self._add_sys_msg(f"cwd alterado: {target_dir}")
            else:
                self._add_err_msg(f"diretorio inexistente: {target_dir}")
            return
        if cmd in ("/menu", "/home", "/launcher"):
            self.action_open_launcher()
            return
        if cmd == "/clear":
            self.action_clear_chat()
            return
        self._add_err_msg(f"comando desconhecido: {cmd} (use /help)")

    @work(thread=True, exclusive=False)
    def _run_direct_search(self, query: str) -> None:
        tgt = self.session.rag_target if self.session.rag_target != "none" else "none"
        try:
            rr = query_rag(tgt, query, top_k=self.session.top_k, category=self.session.category, use_vec=True)
        except Exception as exc:
            self.call_from_thread(self._add_err_msg, f"erro busca: {exc}")
            return
        self.session.last_rag_result = rr
        if not rr.chunks:
            self.call_from_thread(self._add_sys_msg, f"rag:{tgt} — 0 resultados para '{query}'")
            return
        lines = [f"rag:{tgt} | {rr.mode} | vec={rr.vec_status} | {rr.elapsed_ms:.1f}ms | {len(rr.chunks)} chunks"]
        for i, c in enumerate(rr.chunks, 1):
            lines.append(f"[{i}] {c.source} | {c.tier} | {c.category} | {c.title}\n    {c.content[:260].replace(chr(10), ' ')}")
        self.call_from_thread(self._add_sys_msg, "\n".join(lines))

    @work(thread=True, exclusive=True)
    def _start_turn_worker(self, user_text: str) -> None:
        self._busy = True
        self._cancel_event.clear()
        self._current_md = None
        self._current_md_buf = ""
        self._current_think_widget = None
        self._current_think_buf = ""

        def emit(kind: str, payload: Any) -> None:
            self.call_from_thread(self._handle_agent_event, kind, payload)

        def approval_fn(call: ToolCall) -> str:
            done_evt = threading.Event()
            holder = ["deny"]

            def _open_modal() -> None:
                def _on_close(result: str | None) -> None:
                    holder[0] = result or "deny"
                    done_evt.set()

                self.push_screen(ConfirmToolModal(call), callback=_on_close)

            self.call_from_thread(_open_modal)
            while not done_evt.is_set():
                if self._cancel_event.is_set():
                    return "deny"
                done_evt.wait(0.1)
            return holder[0]

        try:
            if self.session.model in (HUNY_MODEL_NAME, "hunyuan3d-2"):
                target_img = (
                    self._attached_media[0]["path"]
                    if self._attached_media
                    else user_text.strip()
                )
                self._attached_media.clear()
                self.call_from_thread(self._render_media_bar)
                result_msg = run_hunyuan_3d(target_img, emit=emit)
                emit("delta", result_msg)
                emit("turn_done", {"ttft": 0.0, "tps": 0.0, "in_tok": 0, "out_tok": 0})
                return
            if self.session.model == "faster-whisper-medium":
                target_audio = (
                    self._attached_media[0]["path"]
                    if self._attached_media
                    else user_text.strip()
                )
                self._attached_media.clear()
                self.call_from_thread(self._render_media_bar)
                result_msg = run_whisper_transcribe(target_audio, emit=emit)
                emit("delta", result_msg)
                emit("turn_done", {"ttft": 0.0, "tps": 0.0, "in_tok": 0, "out_tok": 0})
                return
            if self.session.model == "lora-studio":
                self._attached_media.clear()
                self.call_from_thread(self._render_media_bar)
                result_msg = run_lora_gen(user_text, self.session.rag_target, emit=emit)
                emit("delta", result_msg)
                emit("turn_done", {"ttft": 0.0, "tps": 0.0, "in_tok": 0, "out_tok": 0})
                return
            if self.session.model in ("juggernaut-xl-v9", "sdxl-base-1.0"):
                self._attached_media.clear()
                self.call_from_thread(self._render_media_bar)
                result_msg = run_sdxl_gen(user_text, emit=emit)
                emit("delta", result_msg)
                emit("turn_done", {"ttft": 0.0, "tps": 0.0, "in_tok": 0, "out_tok": 0})
                return
            self._attached_media.clear()
            self.call_from_thread(self._render_media_bar)
            self.session.run_turn(
                user_text,
                emit=emit,
                approval_fn=approval_fn,
                cancel_event=self._cancel_event,
            )
        finally:
            self._busy = False
            self.call_from_thread(self._finalize_stream_state)

    def _handle_agent_event(self, kind: str, payload: Any) -> None:
        if kind == "state":
            self._run_state = str(payload)
            self._render_topbar()
            return
        if kind == "auto_changed":
            self.auto_approve = bool(payload)
            self._render_topbar()
            return
        if kind == "rag_done":
            rr = payload
            titles = "; ".join(f"{c.source}:{c.title[:34]}" for c in rr.chunks[:3])
            extra = " +linux" if rr.linux_auto else ""
            header = f"┌ rag:{rr.target}{extra} | {rr.mode} | {rr.elapsed_ms:.0f}ms | {len(rr.chunks)} chunks"
            if titles:
                header += f"\n└ {titles}"
            self._mount_and_scroll(Static(header, classes="msg-rag", markup=False))
            return
        if kind == "thinking":
            self._current_think_buf += str(payload)
            if self._current_think_widget is None:
                self._current_think_widget = Static("", classes="msg-think", markup=False)
                self._mount_and_scroll(self._current_think_widget)
            self._current_think_widget.update("think: " + self._current_think_buf[-1200:])
            return
        if kind == "delta":
            if self._current_md is None:
                self._current_md_buf = ""
                self._current_md = Markdown("", classes="msg-assistant-md")
                self._mount_and_scroll(self._current_md)
                self._last_md_flush = 0.0
            self._current_md_buf += str(payload)
            now = time.monotonic()
            if now - self._last_md_flush >= 0.045:
                self._last_md_flush = now
                self._current_md.update(self._current_md_buf)
                self.query_one("#chat-log", VerticalScroll).scroll_end(animate=False)
            return
        if kind == "tool_start":
            # Flush pending assistant text before showing tool block
            if self._current_md is not None and self._current_md_buf:
                self._current_md.update(self._current_md_buf)
            self._current_md = None
            self._current_md_buf = ""
            call: ToolCall = payload["call"]
            mode = payload["mode"]
            self._mount_and_scroll(
                Static(f"▸ [{mode}] {call.name}: {call.preview()}", classes="msg-tool", markup=False)
            )
            return
        if kind == "tool_result":
            ok = bool(payload["ok"])
            out = str(payload["output"] or "").strip()
            snippet = out if len(out) <= 900 else out[:900] + "\n... [truncated in UI]"
            cls = "msg-tool-out" if ok else "msg-tool-err"
            self._mount_and_scroll(Static(snippet, classes=cls, markup=False))
            return
        if kind == "notice":
            self._add_sys_msg(str(payload))
            return
        if kind == "error":
            self._add_err_msg(str(payload))
            return
        if kind == "turn_done":
            if self._current_md is not None and self._current_md_buf:
                self._current_md.update(self._current_md_buf)
            parts: list[str] = []
            rag_res = payload.get("rag")
            if rag_res is not None and rag_res.sources_footer:
                parts.append(rag_res.sources_footer)
            ttft = float(payload.get("ttft_s") or 0.0)
            tok_s = float(payload.get("tok_s") or 0.0)
            ev = int(payload.get("eval_count") or 0)
            pe = int(payload.get("prompt_eval_count") or 0)
            if tok_s > 0 or ev > 0:
                parts.append(f"[ttft={ttft:.2f}s | {tok_s:.1f} tok/s | in={pe} out={ev} | {self.session.model}]")
            if parts:
                self._mount_and_scroll(Static("\n".join(parts), classes="msg-footer", markup=False))
            self._current_md = None
            self._current_md_buf = ""
            self._current_think_widget = None
            self._current_think_buf = ""

    def _finalize_stream_state(self) -> None:
        self._run_state = "IDLE"
        self._render_topbar()
        self.query_one("#chat-log", VerticalScroll).scroll_end(animate=False)

    # ---- Actions ----
    def action_open_launcher(self) -> None:
        if len(self.screen_stack) > 1 or self._busy:
            return
        self.push_screen(LauncherScreen(self), callback=self._after_launcher)

    def action_open_lora_picker(self) -> None:
        if len(self.screen_stack) > 1:
            return
        loras = list_loras()
        if not loras:
            self._add_err_msg("nenhum LoRA configurado em ~/.config/sail/models.json")
            return
        items: list[tuple[str, Text]] = [
            (str(lp), Text(f"{lp.stem}  (.safetensors)", style="#ff3b30" if str(lp) == self.session.rag_target else "#e8e8e8"))
            for lp in loras
        ]

        def _done(choice: str | None) -> None:
            if choice:
                self.session.rag_target = choice
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg(f"lora selecionado: {os.path.splitext(os.path.basename(choice))[0]}")

        self.push_screen(PickerModal("SELECT LORA TRAINING", items, self.session.rag_target), callback=_done)

    def action_open_model_picker(self) -> None:
        if len(self.screen_stack) > 1:
            return
        models, err = list_models()
        if err and not models:
            self._add_err_msg(err)
            return
        items: list[tuple[str, Text]] = []
        for m in models:
            t = Text()
            t.append("● " if m.in_vram else "  ", style="#ff3b30" if m.in_vram else "#505050")
            t.append(m.name, style="#e8e8e8")
            extra = f"  {m.size_gb:.1f}GB" if m.size_gb > 0 else " "
            if m.quant:
                extra += f" | {m.quant}"
            if m.in_vram and m.processor:
                extra += f" | {m.processor}"
            t.append(extra, style="#ff3b30" if m.in_vram else "#787878")
            items.append((m.name, t))

        def _done(choice: str | None) -> None:
            if not choice:
                return
            changed = choice != self.session.model
            self.session.model = choice
            if choice == "lora-studio":
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg(f"modelo alterado: {choice}")
                self.action_open_lora_picker()
                return
            if changed:
                def _apply_model(clear_ctx: bool) -> None:
                    self._persist_state()
                    self._render_topbar()
                    if clear_ctx:
                        self.run_worker(self.action_clear_chat())
                    self._add_sys_msg(f"modelo alterado: {choice}")
                    self.trigger_warmup(choice)

                if self.session.messages:
                    opts = [
                        ("yes", Text("Sim — limpar contexto e iniciar conversa nova", style="#ff3b30")),
                        ("no", Text("Nao — manter historico atual", style="#e8e8e8")),
                    ]
                    self.push_screen(
                        PickerModal("Gostaria de limpar o contexto antes de iniciar o novo modelo?", opts, "yes"),
                        callback=lambda ans: _apply_model(ans == "yes"),
                    )
                else:
                    _apply_model(False)

        self.push_screen(PickerModal("SELECT OLLAMA MODEL", items, self.session.model), callback=_done)

    def action_open_rag_picker(self) -> None:
        if len(self.screen_stack) > 1:
            return
        if self.session.model == "lora-studio":
            self.action_open_lora_picker()
            return
        if is_media_model(self.session.model):
            self._add_sys_msg(f"o modelo '{self.session.model}' nao usa RAG (use ^B para voltar ao menu).")
            return
        profiles = list_rag_profiles()
        items: list[tuple[str, Text]] = []
        for p in profiles:
            t = Text()
            tag = "A" if p.kind == "auto" else ("H" if p.kind == "hybrid" else ("G" if p.kind == "group" else "-"))
            t.append(f"[{tag}] ", style="#ff3b30" if p.kind in ("auto", "hybrid") else "#6e6e6e")
            t.append(f"{p.label:<10}", style="#ff3b30" if p.kind in ("auto", "hybrid") else "#e8e8e8")
            if p.kind == "auto":
                sz = " smart  "
            elif p.size_mb > 0:
                sz = f" {p.size_mb:5.0f}M "
            else:
                sz = "     -  "
            t.append(sz, style="#ff3b30" if p.kind == "auto" else ("#ffb000" if p.kind == "hybrid" else "#707070"))
            t.append(p.description, style="#7a7a7a")
            items.append((p.key, t))

        def _done(choice: str | None) -> None:
            if choice and choice != self.session.rag_target:
                self.session.rag_target = choice
                if choice == "none":
                    self.session.category = None
                self._persist_state()
                self._render_topbar()
                self._add_sys_msg(f"rag alterado: {choice}")

        self.push_screen(PickerModal("SELECT RAG PROFILE", items, self.session.rag_target), callback=_done)

    def _open_category_picker(self) -> None:
        cats = list_nomad_categories()
        items: list[tuple[str, Text]] = [("__all__", Text("all — sem filtro de categoria", style="#ff3b30"))]
        for cat, cnt in cats:
            t = Text()
            t.append(f"{cat:<24}", style="#e8e8e8")
            t.append(f"{cnt:6d} chunks", style="#787878")
            items.append((cat, t))

        def _done(choice: str | None) -> None:
            if choice is None:
                return
            self.session.category = None if choice == "__all__" else choice
            self._persist_state()
            self._render_topbar()
            self._add_sys_msg(f"categoria: {self.session.category or 'all'}")

        self.push_screen(
            PickerModal("RAG CATEGORY FILTER", items, self.session.category or "__all__"),
            callback=_done,
        )

    def action_toggle_tools(self) -> None:
        self.tools_enabled = not self.tools_enabled
        self.session.tools_enabled = self.tools_enabled
        self._persist_state()
        self._render_topbar()
        self._add_sys_msg(f"tools: {'ON' if self.tools_enabled else 'OFF'}")

    def action_toggle_auto(self) -> None:
        self.auto_approve = not self.auto_approve
        self.session.auto_approve = self.auto_approve
        self._render_topbar()
        self._add_sys_msg(f"mode: {'[AUTO/YOLO]' if self.auto_approve else '[ASK]'}")

    def action_copy_last(self) -> None:
        if not self.session.last_assistant_text:
            self._add_sys_msg("nada para copiar ainda.")
            return
        msg = save_to_kate_and_clipboard(self.session.last_assistant_text)
        self._add_sys_msg(msg)

    async def action_clear_chat(self) -> None:
        self.session.clear()
        log = self.query_one("#chat-log", VerticalScroll)
        await log.remove_children()
        self._add_welcome()
        self._add_sys_msg("contexto limpo.")

    def action_stop_turn(self) -> None:
        if self._busy:
            self._cancel_event.set()
            self._add_sys_msg("enviando cancelamento...")

    def action_stop_turn_if_busy(self) -> None:
        if len(self.screen_stack) == 1 and self._busy:
            self._cancel_event.set()

    def action_handle_ctrl_c(self) -> None:
        if self._busy:
            self._cancel_event.set()
            return
        now = time.monotonic()
        if now - self._last_ctrl_c < 1.2:
            self.exit()
        else:
            self._last_ctrl_c = now
            self._add_sys_msg("pressione Ctrl+C novamente (ou /exit) para sair.")
