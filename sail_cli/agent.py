"""AgentSession: context hygiene for 8B models, RAG injection, tool loop, persistence, and Kate copy."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import threading
import uuid
from typing import Any, Callable

from .config import DEFAULT_NUM_CTX, DEFAULT_TOP_K, KATE_COPY_PATH, SESSIONS_DIR, ensure_dirs
from .ollama_client import stream_chat
from .rag_bridge import RagQueryResult, get_system_prompt, query_rag
from .tools import TOOL_SCHEMAS, ToolCall, execute_tool

MAX_TOOL_ROUNDS = 10

EmitFn = Callable[[str, Any], None]
ApprovalFn = Callable[[ToolCall], str]  # returns "allow" | "auto" | "deny"


def save_to_kate_and_clipboard(text: str) -> str:
    """Overwrite Kate's copy bridge file cleanly and optionally mirror to wl-copy."""
    clean = (text or "").strip()
    os.makedirs(os.path.dirname(KATE_COPY_PATH), exist_ok=True)
    with open(KATE_COPY_PATH, "w", encoding="utf-8") as fh:
        fh.write(clean + ("\n" if clean else ""))
    extra = ""
    if shutil.which("wl-copy"):
        try:
            subprocess.run(["wl-copy"], input=clean, text=True, timeout=2, check=False)
            extra = " + clipboard"
        except Exception:
            pass
    return f"copiado para {KATE_COPY_PATH}{extra} ({len(clean)} chars)"


def list_sessions(limit: int = 20) -> list[dict[str, Any]]:
    ensure_dirs()
    entries: list[dict[str, Any]] = []
    for fn in os.listdir(SESSIONS_DIR):
        if not fn.endswith(".jsonl"):
            continue
        p = os.path.join(SESSIONS_DIR, fn)
        try:
            st = os.stat(p)
            first_q = ""
            count = 0
            with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    count += 1
                    if not first_q:
                        rec = json.loads(line)
                        if rec.get("role") == "user":
                            first_q = str(rec.get("content") or "")[:64].replace("\n", " ")
            entries.append(
                {
                    "id": fn[:-6],
                    "mtime": st.st_mtime,
                    "turns": count,
                    "preview": first_q,
                }
            )
        except Exception:
            continue
    entries.sort(key=lambda e: e["mtime"], reverse=True)
    return entries[:limit]


class AgentSession:
    def __init__(
        self,
        model: str,
        rag_target: str = "none",
        tools_enabled: bool = True,
        auto_approve: bool = False,
        think: bool = False,
        cwd: str | None = None,
        num_ctx: int = DEFAULT_NUM_CTX,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        session_id: str | None = None,
    ) -> None:
        ensure_dirs()
        self.model = model
        self.rag_target = rag_target or "none"
        self.tools_enabled = tools_enabled
        self.auto_approve = auto_approve
        self.think = think
        self.cwd = os.path.abspath(cwd or os.getcwd())
        self.num_ctx = num_ctx
        self.top_k = top_k
        self.category = category
        self.session_id = session_id or (
            dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        )
        # Clean history only (no bulky RAG blocks from previous turns)
        self.messages: list[dict[str, str]] = []
        self.last_rag_result: RagQueryResult | None = None
        self.last_assistant_text: str = ""

    @property
    def session_path(self) -> str:
        return os.path.join(SESSIONS_DIR, f"{self.session_id}.jsonl")

    def _append_log(self, rec: dict[str, Any]) -> None:
        try:
            with open(self.session_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def clear(self) -> None:
        self.messages.clear()
        self.last_rag_result = None
        self.last_assistant_text = ""
        self.session_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    def load_session(self, session_id: str) -> tuple[bool, str]:
        p = os.path.join(SESSIONS_DIR, f"{session_id}.jsonl")
        if not os.path.exists(p):
            return False, f"sessao nao encontrada: {session_id}"
        loaded: list[dict[str, str]] = []
        try:
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    role = rec.get("role")
                    content = rec.get("content")
                    if role in ("user", "assistant") and isinstance(content, str):
                        loaded.append({"role": role, "content": content})
        except Exception as exc:
            return False, f"erro ao carregar sessao: {exc}"
        self.session_id = session_id
        self.messages = loaded
        self.last_assistant_text = next(
            (m["content"] for m in reversed(loaded) if m["role"] == "assistant"), ""
        )
        return True, f"sessao {session_id} carregada ({len(loaded)} msgs)"

    def _trimmed_history(self, budget_chars: int) -> list[dict[str, str]]:
        selected: list[dict[str, str]] = []
        used = 0
        for msg in reversed(self.messages):
            ln = len(msg.get("content") or "")
            if used + ln > budget_chars and selected:
                break
            selected.append({"role": msg["role"], "content": msg["content"]})
            used += ln
        selected.reverse()
        return selected

    def run_turn(
        self,
        user_text: str,
        emit: EmitFn,
        approval_fn: ApprovalFn | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Execute one full user turn (RAG retrieval + streaming + Level-2 tool loop)."""
        clean_user = user_text.strip()
        if not clean_user:
            return ""

        sys_prompt = get_system_prompt(self.rag_target, self.tools_enabled, self.cwd)

        # 1. Optional RAG retrieval injected ONLY into the current turn's user message
        rag_res: RagQueryResult | None = None
        if self.rag_target not in ("", "none", "off"):
            emit("state", "SEARCHING")
            try:
                rag_res = query_rag(
                    self.rag_target,
                    clean_user,
                    top_k=self.top_k,
                    category=self.category,
                    use_vec=True,
                )
            except Exception as exc:
                emit("notice", f"RAG error ({self.rag_target}): {exc}")
                rag_res = None
            if rag_res is not None:
                self.last_rag_result = rag_res
                emit("rag_done", rag_res)

        if rag_res is not None and rag_res.context_block:
            current_user_content = (
                f"### Contexto recuperado ({rag_res.target}):\n"
                f"{rag_res.context_block}\n\n"
                f"### Pergunta:\n{clean_user}"
            )
        else:
            current_user_content = clean_user

        # Budget history cleanly so 8B stays comfortable inside num_ctx
        total_budget = int(self.num_ctx * 2.2)
        reserve = len(sys_prompt) + len(current_user_content) + (2400 if self.tools_enabled else 600)
        hist_budget = max(0, total_budget - reserve)

        request_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        request_messages.extend(self._trimmed_history(hist_budget))
        request_messages.append({"role": "user", "content": current_user_content})

        active_tools = TOOL_SCHEMAS if self.tools_enabled else None
        final_parts: list[str] = []
        turn_tools: list[dict[str, Any]] = []
        last_stats: dict[str, Any] = {}
        first_ttft: float | None = None

        for round_idx in range(MAX_TOOL_ROUNDS):
            if cancel_event and cancel_event.is_set():
                emit("notice", "[interrompido]")
                break

            emit("state", "STREAMING")
            round_text_parts: list[str] = []
            round_calls: list[dict[str, Any]] = []

            try:
                for kind, payload in stream_chat(
                    model=self.model,
                    messages=request_messages,
                    tools=active_tools,
                    num_ctx=self.num_ctx,
                    think=self.think,
                    cancel_event=cancel_event,
                ):
                    if kind == "thinking":
                        emit("thinking", payload)
                    elif kind == "delta":
                        round_text_parts.append(payload)
                        emit("delta", payload)
                    elif kind == "notice":
                        emit("notice", payload)
                    elif kind == "tool_calls":
                        round_calls = payload
                    elif kind == "done":
                        last_stats = payload
                        if first_ttft is None and payload.get("ttft_s"):
                            first_ttft = float(payload["ttft_s"])
            except Exception as exc:
                emit("error", f"Erro Ollama: {exc}")
                emit("state", "IDLE")
                return ""

            if last_stats.get("cancelled"):
                emit("notice", "[geracao cancelada]")
                break

            round_text = "".join(round_text_parts)
            if not round_calls:
                if round_text:
                    final_parts.append(round_text)
                break

            # Append assistant tool call request to ephemeral request context
            if round_text.strip():
                emit("delta", "\n")
                final_parts.append(round_text)
            request_messages.append(
                {
                    "role": "assistant",
                    "content": round_text,
                    "tool_calls": round_calls,
                }
            )

            for raw_call in round_calls:
                if cancel_event and cancel_event.is_set():
                    break
                fn = raw_call.get("function") or {}
                call = ToolCall(
                    id=str(raw_call.get("id") or "call"),
                    name=str(fn.get("name") or ""),
                    arguments=dict(fn.get("arguments") or {}),
                )

                approved = True
                mode_tag = "READ" if not call.requires_approval else "AUTO"
                if call.requires_approval and not self.auto_approve:
                    if approval_fn is None:
                        approved = False
                        mode_tag = "DENY"
                    else:
                        emit("state", f"APPROVAL:{call.name}")
                        decision = approval_fn(call)
                        if decision == "auto":
                            self.auto_approve = True
                            emit("auto_changed", True)
                            mode_tag = "AUTO"
                        elif decision == "allow":
                            mode_tag = "ONCE"
                        else:
                            approved = False
                            mode_tag = "DENY"

                emit("tool_start", {"call": call, "mode": mode_tag})
                if not approved:
                    ok, result = False, "denied by user"
                else:
                    emit("state", f"TOOL:{call.name}")
                    ok, result = execute_tool(
                        call,
                        cwd=self.cwd,
                        active_rag=self.rag_target,
                        cancel_event=cancel_event,
                    )
                emit("tool_result", {"call": call, "ok": ok, "output": result, "mode": mode_tag})
                turn_tools.append(
                    {
                        "name": call.name,
                        "mode": mode_tag,
                        "ok": ok,
                        "preview": call.preview()[:200],
                        "output": result[:240],
                    }
                )

                request_messages.append(
                    {
                        "role": "tool",
                        "tool_name": call.name,
                        "content": result,
                    }
                )

            if round_idx == MAX_TOOL_ROUNDS - 1:
                emit("notice", f"[limite de {MAX_TOOL_ROUNDS} rodadas de ferramentas atingido]")

        final_text = "\n".join(p for p in final_parts if p).strip()
        if final_text or not last_stats.get("cancelled"):
            self.messages.append({"role": "user", "content": clean_user})
            self.messages.append({"role": "assistant", "content": final_text})
            self.last_assistant_text = final_text
            now_iso = dt.datetime.now().isoformat(timespec="seconds")
            self._append_log({"ts": now_iso, "role": "user", "content": clean_user, "model": self.model, "rag": self.rag_target})
            assistant_rec: dict[str, Any] = {"ts": now_iso, "role": "assistant", "content": final_text, "model": self.model, "rag": self.rag_target}
            if turn_tools:
                assistant_rec["tools"] = turn_tools
            self._append_log(assistant_rec)

        emit(
            "turn_done",
            {
                "text": final_text,
                "rag": rag_res,
                "ttft_s": first_ttft if first_ttft is not None else float(last_stats.get("ttft_s") or 0.0),
                "tok_s": float(last_stats.get("tok_s") or 0.0),
                "eval_count": int(last_stats.get("eval_count") or 0),
                "prompt_eval_count": int(last_stats.get("prompt_eval_count") or 0),
                "cancelled": bool(last_stats.get("cancelled")),
            },
        )
        emit("state", "IDLE")
        return final_text
