"""Minimal stdlib HTTP client for local Ollama (models, VRAM status, warmup, streaming chat)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator

from .config import OLLAMA_URL, OLLAMA_URLS

HUNY_MODEL_NAME = "hunyuan3d-2mini"


def _huny_cfg() -> dict[str, Any]:
    from .media_models import MEDIA_MODELS
    return MEDIA_MODELS.get(HUNY_MODEL_NAME) or {}


def huny_available() -> bool:
    cfg = _huny_cfg()
    script = str(cfg.get("script") or "")
    py = str(cfg.get("python") or "")
    return bool(script and py and os.path.isfile(script) and os.path.isfile(py))


def _clean_image_path(raw: str) -> str:
    p = raw.strip()
    if (p.startswith("'") and p.endswith("'")) or (p.startswith('"') and p.endswith('"')):
        p = p[1:-1].strip()
    if p.startswith("file://"):
        p = urllib.parse.unquote(p[7:])
    return os.path.expanduser(p)


def unload_local_ollama_models() -> list[str]:
    """Unload any resident local Ollama models to free VRAM."""
    unloaded: list[str] = []
    running = list_running_models(timeout=2.0, base_url="http://127.0.0.1:11434")
    for name in list(running.keys()):
        try:
            subprocess.run(
                ["ollama", "stop", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            unloaded.append(name)
        except Exception:
            pass
    return unloaded


def run_hunyuan_3d(raw_image_path: str, emit: Any = None) -> str:
    """Run optional configured 3D runner from ~/.config/sail/models.json."""
    cfg = _huny_cfg()
    script = str(cfg.get("script") or "")
    py = str(cfg.get("python") or "")
    out_dir = os.path.expanduser(str(cfg.get("out_dir") or "~/.local/share/sail/outputs"))
    if not (script and py and os.path.isfile(script) and os.path.isfile(py)):
        return "Configure o runner 3D em ~/.config/sail/models.json"
    img_path = _clean_image_path(raw_image_path)
    if not img_path or not os.path.isfile(img_path):
        return f"Arquivo de imagem não encontrado: `{img_path or raw_image_path}`"

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"{stem}_{ts}.glb")

    if emit:
        emit("delta", f"Liberando VRAM do Ollama e iniciando gerador 3D...\n- Entrada: `{img_path}`\n- Saída: `{out_path}`\n\n")

    unloaded = unload_local_ollama_models()
    if emit and unloaded:
        emit("delta", f"Modelos descarregados da VRAM: {', '.join(unloaded)}\n\n")

    env = os.environ.copy()
    if cfg.get("hf_home"):
        env.setdefault("HF_HOME", os.path.expanduser(str(cfg["hf_home"])))
    try:
        proc = subprocess.run(
            [py, script, "--image", img_path, "--out", out_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=os.path.dirname(script),
        )
    except Exception as exc:
        return f"Erro ao executar gerador 3D: {exc}"

    done_line = ""
    for line in (proc.stdout or "").splitlines():
        if line.startswith("DONE_3D:"):
            done_line = line
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-12:])
        return f"Falha no gerador 3D (exit {proc.returncode}):\n```\n{tail}\n```"

    msg = f"Modelo 3D gerado com sucesso em:\n`{out_path}`"
    if done_line:
        msg += f"\n\n`{done_line}`"
    return msg

_MODEL_HOSTS: dict[str, str] = {}


def resolve_model_url(model_name: str | None = None) -> str:
    """Return the Ollama base URL that serves the given model."""
    if model_name and model_name in _MODEL_HOSTS:
        return _MODEL_HOSTS[model_name]
    return OLLAMA_URL


@dataclass
class ModelInfo:
    name: str
    size_gb: float = 0.0
    param_size: str = ""
    quant: str = ""
    family: str = ""
    capabilities: list[str] = field(default_factory=list)
    in_vram: bool = False
    processor: str = ""
    context_len: int = 0

    @property
    def supports_tools(self) -> bool:
        return "tools" in self.capabilities

    @property
    def supports_thinking(self) -> bool:
        return "thinking" in self.capabilities


class ThinkTagFilter:
    """Incremental stripper/splitter for <think>...</think> tags in streaming text."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Return list of (kind, chunk) where kind is 'delta' or 'thinking'."""
        self._buf += text
        out: list[tuple[str, str]] = []
        while self._buf:
            if not self._in_think:
                idx = self._buf.find(self._OPEN)
                if idx != -1:
                    if idx > 0:
                        out.append(("delta", self._buf[:idx]))
                    self._buf = self._buf[idx + len(self._OPEN):]
                    self._in_think = True
                    continue
                keep = self._partial_suffix_len(self._buf, self._OPEN)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    out.append(("delta", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
            else:
                idx = self._buf.find(self._CLOSE)
                if idx != -1:
                    if idx > 0:
                        out.append(("thinking", self._buf[:idx]))
                    self._buf = self._buf[idx + len(self._CLOSE):]
                    self._in_think = False
                    continue
                keep = self._partial_suffix_len(self._buf, self._CLOSE)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    out.append(("thinking", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "thinking" if self._in_think else "delta"
        chunk = self._buf
        self._buf = ""
        return [(kind, chunk)]

    @staticmethod
    def _partial_suffix_len(s: str, tag: str) -> int:
        max_k = min(len(s), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if tag.startswith(s[-k:]):
                return k
        return 0


def _get_json(path: str, timeout: float = 4.0, base_url: str | None = None) -> dict[str, Any]:
    url = (base_url or OLLAMA_URL).rstrip("/")
    req = urllib.request.Request(f"{url}{path}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_running_models(timeout: float = 3.0, base_url: str | None = None) -> dict[str, dict[str, Any]]:
    try:
        data = _get_json("/api/ps", timeout=timeout, base_url=base_url)
        out: dict[str, dict[str, Any]] = {}
        for m in data.get("models", []):
            name = m.get("name") or m.get("model") or ""
            if name:
                out[name] = m
        return out
    except Exception:
        return {}


def list_models(timeout: float = 4.0) -> tuple[list[ModelInfo], str | None]:
    """Return (chat_models, error_message) across all configured OLLAMA_URLS."""
    models: list[ModelInfo] = []
    seen: set[str] = set()
    errors: list[str] = []

    for base_url in OLLAMA_URLS:
        try:
            tags = _get_json("/api/tags", timeout=timeout, base_url=base_url)
        except Exception as exc:
            errors.append(f"{base_url}: {exc}")
            continue

        running = list_running_models(timeout=2.0, base_url=base_url)
        for item in tags.get("models", []):
            name = item.get("name") or item.get("model") or ""
            if not name or name in seen:
                continue
            caps = [str(c).lower() for c in (item.get("capabilities") or [])]
            if "embedding" in caps and "completion" not in caps:
                continue
            if not caps and "embed" in name.lower():
                continue
            seen.add(name)
            _MODEL_HOSTS[name] = base_url
            details = item.get("details") or {}
            size_bytes = int(item.get("size") or 0)
            run_info = running.get(name)
            proc_str = ""
            ctx_len = 0
            if run_info:
                size_total = int(run_info.get("size") or 0)
                size_vram = int(run_info.get("size_vram") or 0)
                ctx_len = int(run_info.get("context_length") or 0)
                if size_total > 0:
                    pct = round(100 * size_vram / size_total)
                    if pct >= 99:
                        proc_str = "100% GPU"
                    elif pct <= 1:
                        proc_str = "100% CPU"
                    else:
                        proc_str = f"{pct}% GPU"
            models.append(
                ModelInfo(
                    name=name,
                    size_gb=round(size_bytes / (1024 ** 3), 1),
                    param_size=str(details.get("parameter_size") or ""),
                    quant=str(details.get("quantization_level") or ""),
                    family=str(details.get("family") or ""),
                    capabilities=caps,
                    in_vram=run_info is not None,
                    processor=proc_str,
                    context_len=ctx_len,
                )
            )

    if not models and errors:
        return [], "Ollama inacessivel (" + "; ".join(errors) + ")"
    # Show VRAM-resident models first, then alphabetical
    models.sort(key=lambda m: (not m.in_vram, m.name))
    if huny_available() and not any(m.name == HUNY_MODEL_NAME for m in models):
        models.append(
            ModelInfo(
                name=HUNY_MODEL_NAME,
                size_gb=0.0,
                param_size="3D",
                quant="Mini-Turbo",
                family="hunyuan3d",
                capabilities=["3d"],
                in_vram=False,
                processor="GPU on-demand",
                context_len=0,
            )
        )
    # Extra local media models (from media_models registry)
    from .media_models import MEDIA_MODELS, list_loras
    for m_name, meta in MEDIA_MODELS.items():
        if m_name == HUNY_MODEL_NAME or any(m.name == m_name for m in models):
            continue
        if meta["kind"] == "lora" and not list_loras():
            continue
        models.append(
            ModelInfo(
                name=m_name,
                size_gb=0.0,
                param_size=meta["kind"].upper(),
                quant=meta["size"],
                family=meta["kind"],
                capabilities=[meta["kind"]],
                in_vram=False,
                processor="GPU on-demand",
                context_len=0,
            )
        )
    return models, None


def get_vram_status() -> str:
    """Return human-readable Ollama /api/ps + nvidia-smi snapshot."""
    lines: list[str] = []
    running = list_running_models(timeout=3.0)
    if running:
        lines.append("Ollama residentes:")
        for name, m in running.items():
            sz_gb = int(m.get("size") or 0) / (1024 ** 3)
            vram_gb = int(m.get("size_vram") or 0) / (1024 ** 3)
            ctx = m.get("context_length") or 0
            pct = round(100 * vram_gb / sz_gb) if sz_gb > 0 else 0
            proc = "100% GPU" if pct >= 99 else ("100% CPU" if pct <= 1 else f"{pct}% GPU")
            lines.append(f"  - {name}: {sz_gb:.2f} GB | {proc} | ctx={ctx}")
    else:
        lines.append("Ollama residentes: nenhum modelo carregado")

    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            lines.append("GPU: " + res.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return "\n".join(lines)


def warmup_model(model: str, num_ctx: int = 8192, timeout: float = 90.0) -> tuple[bool, str]:
    """Trigger loading a model from HDD into VRAM without generating tokens."""
    from .media_models import is_media_model

    if model == HUNY_MODEL_NAME or is_media_model(model):
        return True, f"{model} pronto sob demanda (sem warmup no Ollama)"
    payload = {
        "model": model,
        "messages": [],
        "keep_alive": "10m",
        "options": {"num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        f"{resolve_model_url(model)}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        return True, f"{model} loaded"
    except Exception as exc:
        return False, str(exc)


def _normalize_tool_calls(raw_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for i, call in enumerate(raw_calls):
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {}
        norm.append(
            {
                "id": str(call.get("id") or f"call_{i}"),
                "function": {
                    "name": name,
                    "arguments": args,
                },
            }
        )
    return norm


def stream_chat(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    num_ctx: int = 8192,
    think: bool = False,
    cancel_event: threading.Event | None = None,
    temperature: float | None = None,
    timeout: float = 180.0,
) -> Iterator[tuple[str, Any]]:
    """Stream events from Ollama /api/chat.

    Yields tuples:
      ("thinking", str)
      ("delta", str)
      ("tool_calls", list[dict])
      ("notice", str)
      ("done", dict)  # ttft_s, tok_s, eval_count, prompt_eval_count
    """
    temp = temperature if temperature is not None else (0.2 if tools else 0.25)
    use_think_key = True
    use_tools = bool(tools)

    for attempt in range(3):
        if cancel_event and cancel_event.is_set():
            yield ("done", {"ttft_s": 0.0, "tok_s": 0.0, "cancelled": True})
            return

        req_messages = messages
        if not use_think_key and not think and messages:
            req_messages = [dict(m) for m in messages]
            if req_messages[0].get("role") == "system":
                c0 = str(req_messages[0].get("content") or "")
                if "/no_think" not in c0:
                    req_messages[0]["content"] = c0 + "\n/no_think"

        payload: dict[str, Any] = {
            "model": model,
            "stream": True,
            "keep_alive": "10m",
            "messages": req_messages,
            "options": {
                "num_ctx": num_ctx,
                "temperature": temp,
                "top_p": 0.85,
                "repeat_penalty": 1.08,
                "num_predict": 1600,
            },
        }
        if use_think_key:
            payload["think"] = think
        if use_tools and tools:
            payload["tools"] = tools

        req = urllib.request.Request(
            f"{resolve_model_url(model)}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        t0 = time.perf_counter()
        ttft_s: float | None = None
        collected_tool_calls: list[dict[str, Any]] = []
        tag_filter = ThinkTagFilter()
        last_stats: dict[str, Any] = {}

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw_line in resp:
                    if cancel_event and cancel_event.is_set():
                        yield ("done", {"ttft_s": ttft_s or 0.0, "tok_s": 0.0, "cancelled": True})
                        return
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                    except Exception:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(str(chunk["error"]))

                    msg = chunk.get("message") or {}
                    think_piece = msg.get("thinking")
                    if think_piece:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        if think:
                            yield ("thinking", str(think_piece))

                    content = msg.get("content") or ""
                    if content:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        for kind, piece in tag_filter.feed(str(content)):
                            if kind == "thinking":
                                if think:
                                    yield ("thinking", piece)
                            else:
                                yield ("delta", piece)

                    tcs = msg.get("tool_calls")
                    if tcs:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        collected_tool_calls.extend(tcs)

                    if chunk.get("done"):
                        last_stats = chunk
                        break

            for kind, piece in tag_filter.flush():
                if kind == "thinking":
                    if think:
                        yield ("thinking", piece)
                else:
                    yield ("delta", piece)

            if collected_tool_calls:
                norm_calls = _normalize_tool_calls(collected_tool_calls)
                if norm_calls:
                    yield ("tool_calls", norm_calls)

            eval_count = int(last_stats.get("eval_count") or 0)
            eval_dur_ns = int(last_stats.get("eval_duration") or 0)
            tok_s = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 else 0.0
            yield (
                "done",
                {
                    "ttft_s": ttft_s if ttft_s is not None else (time.perf_counter() - t0),
                    "tok_s": tok_s,
                    "eval_count": eval_count,
                    "prompt_eval_count": int(last_stats.get("prompt_eval_count") or 0),
                    "cancelled": False,
                },
            )
            return

        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore").lower()
            except Exception:
                pass
            if exc.code == 400 and use_think_key and "think" in err_body:
                use_think_key = False
                continue
            if exc.code == 400 and use_tools and ("tool" in err_body or "does not support" in err_body):
                use_tools = False
                yield ("notice", f"Modelo {model} nao suporta tools; seguindo sem ferramentas.")
                continue
            raise RuntimeError(f"Ollama HTTP {exc.code}: {err_body or exc.reason}") from exc
