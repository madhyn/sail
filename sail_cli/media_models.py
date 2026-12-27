"""Portable pluggable media model registry for sail."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(os.environ.get("SAIL_CONFIG_DIR", Path.home() / ".config" / "sail"))
MODELS_FILE = CONFIG_DIR / "models.json"
DEFAULT_OUT_DIR = Path.home() / ".local" / "share" / "sail" / "outputs"


def load_custom_models() -> dict[str, dict[str, Any]]:
    if not MODELS_FILE.is_file():
        return {}
    try:
        data = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


MEDIA_MODELS: dict[str, dict[str, Any]] = load_custom_models()


def is_media_model(name: str) -> bool:
    return name in MEDIA_MODELS


def get_media_info(name: str) -> dict[str, Any] | None:
    return MEDIA_MODELS.get(name)


def list_loras() -> list[Path]:
    cfg = MEDIA_MODELS.get("lora-studio") or {}
    loras_dir = cfg.get("loras_dir")
    if not loras_dir:
        return []
    p = Path(loras_dir).expanduser()
    return sorted(p.glob("*.safetensors")) if p.is_dir() else []


def _run_cmd(cmd: list[str], label: str, emit: Any = None) -> str:
    from .ollama_client import unload_local_ollama_models

    unloaded = unload_local_ollama_models()
    if emit and unloaded:
        emit("delta", f"Modelos descarregados da VRAM: {', '.join(unloaded)}\n\n")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except Exception as exc:
        return f"Erro ao executar {label}: {exc}"
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-20:])
        return f"Falha em {label} (exit {proc.returncode}):\n```\n{tail}\n```"
    return proc.stdout.strip() or f"{label} concluido."


def run_lora_gen(prompt: str, lora_path: str, emit: Any = None) -> str:
    cfg = MEDIA_MODELS.get("lora-studio") or {}
    cmd_tpl = cfg.get("cmd")
    if not cmd_tpl:
        return "Configure 'lora-studio' em ~/.config/sail/models.json"
    out_dir = Path(cfg.get("out_dir", DEFAULT_OUT_DIR)).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / f"{Path(lora_path).stem}_{time.strftime('%Y%m%d_%H%M%S')}.png")
    cmd = [c.format(prompt=prompt, lora=lora_path, out=out_path) for c in cmd_tpl]
    return _run_cmd(cmd, "lora-studio", emit=emit)


def run_sdxl_gen(prompt: str, emit: Any = None) -> str:
    cfg = MEDIA_MODELS.get("juggernaut-xl-v9") or MEDIA_MODELS.get("sdxl-base-1.0") or {}
    cmd_tpl = cfg.get("cmd")
    if not cmd_tpl:
        return "Configure o modelo SDXL em ~/.config/sail/models.json"
    out_dir = Path(cfg.get("out_dir", DEFAULT_OUT_DIR)).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / f"sdxl_{time.strftime('%Y%m%d_%H%M%S')}.png")
    cmd = [c.format(prompt=prompt, out=out_path) for c in cmd_tpl]
    return _run_cmd(cmd, "sdxl", emit=emit)


def run_whisper_transcribe(raw_audio_path: str, emit: Any = None) -> str:
    cfg = MEDIA_MODELS.get("faster-whisper-medium") or {}
    cmd_tpl = cfg.get("cmd")
    if not cmd_tpl:
        return "Configure 'faster-whisper-medium' em ~/.config/sail/models.json"
    audio_path = os.path.abspath(os.path.expanduser(raw_audio_path.strip().strip("'\"")))
    out_txt = str(Path(audio_path).with_suffix(".txt"))
    cmd = [c.format(input=audio_path, out=out_txt) for c in cmd_tpl]
    return _run_cmd(cmd, "whisper", emit=emit)
