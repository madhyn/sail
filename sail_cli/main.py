"""CLI entrypoint for sail."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from .agent import AgentSession
from .config import load_state, save_state
from .ollama_client import list_models
from .ui import SailApp


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sail",
        description="Portable local Ollama + hybrid RAG agent shell.",
    )
    p.add_argument("-m", "--model", default=None, help="Ollama model name (skips launcher when combined with -r)")
    p.add_argument("-r", "--rag", default=None, help="RAG profile name (any *.db inside SAIL_RAG_DIR or ~/.config/sail/rag), or none")
    p.add_argument("--cat", "--category", dest="category", default=None, help="Optional category filter")
    p.add_argument("--auto", "--yolo", "--dangerously-skip-permissions", dest="auto", action="store_true", help="Auto-approve shell/write_file/edit_file without prompts")
    p.add_argument("--safe", action="store_true", help="Force confirmation prompts before mutating tools (overrides --auto)")
    p.add_argument("--no-tools", action="store_true", help="Disable Level-2 local agent tools")
    p.add_argument("--think", action="store_true", help="Enable Qwen3 thinking mode")
    p.add_argument("--no-think", action="store_true", help="Disable Qwen3 thinking mode")
    p.add_argument("--quick", "--no-menu", dest="quick", action="store_true", help="Skip launcher menu and use saved preset")
    p.add_argument("--num-ctx", type=int, default=None, help="Override Ollama context length (default 8192)")
    p.add_argument("--top-k", type=int, default=None, help="Override RAG top-K chunks (default 5)")
    p.add_argument("-p", "--prompt", default=None, help="One-shot headless mode (prints to stdout and exits)")
    p.add_argument("--boat", action="store_true", help="Play full-resolution 52x52 reconstructed ASCII ship animation (92 frames)")
    p.add_argument("--index-rag", default=None, metavar="DIR", help="Index local folder (.txt/.md/.py/.pdf) into a SQLite FTS5 RAG db")
    return p


def _pick_initial_model(preferred: str) -> str:
    models, err = list_models(timeout=3.0)
    if err or not models:
        return preferred
    names = {m.name for m in models}
    if preferred in names:
        return preferred
    return models[0].name


def run_oneshot(args: argparse.Namespace, model: str, rag: str, tools_enabled: bool, auto_approve: bool, think: bool, num_ctx: int, top_k: int, category: str | None) -> int:
    session = AgentSession(
        model=model,
        rag_target=rag,
        tools_enabled=tools_enabled,
        auto_approve=auto_approve,
        think=think,
        cwd=os.getcwd(),
        num_ctx=num_ctx,
        top_k=top_k,
        category=category,
    )
    had_error = False

    def emit(kind: str, payload: Any) -> None:
        nonlocal had_error
        if kind == "rag_done":
            rr = payload
            sys.stderr.write(f"[rag:{rr.target} | {rr.mode} | {rr.elapsed_ms:.0f}ms | {len(rr.chunks)} chunks]\n")
            sys.stderr.flush()
        elif kind == "delta":
            sys.stdout.write(str(payload))
            sys.stdout.flush()
        elif kind == "tool_start":
            call = payload["call"]
            mode = payload["mode"]
            sys.stderr.write(f"[tool:{mode}] {call.name} {call.preview()}\n")
            sys.stderr.flush()
        elif kind == "tool_result":
            ok = payload["ok"]
            out = str(payload["output"] or "").strip()
            tag = "ok" if ok else "err"
            sys.stderr.write(f"[tool:{tag}] {out[:300].replace(chr(10), ' ')}\n")
            sys.stderr.flush()
        elif kind == "notice":
            sys.stderr.write(f"[sail] {payload}\n")
            sys.stderr.flush()
        elif kind == "error":
            had_error = True
            sys.stderr.write(f"[error] {payload}\n")
            sys.stderr.flush()
        elif kind == "turn_done":
            sys.stdout.write("\n")
            rag_res = payload.get("rag")
            if rag_res is not None and rag_res.sources_footer:
                sys.stderr.write(rag_res.sources_footer + "\n")
            ttft = float(payload.get("ttft_s") or 0.0)
            tok_s = float(payload.get("tok_s") or 0.0)
            if tok_s > 0:
                sys.stderr.write(f"[ttft={ttft:.2f}s | {tok_s:.1f} tok/s | model={session.model}]\n")
            sys.stderr.flush()

    def approval_fn(call: Any) -> str:
        if auto_approve:
            return "auto"
        try:
            sys.stderr.write(f"Approve {call.name}: {call.preview()}? [y/a/N] ")
            sys.stderr.flush()
            ans = sys.stdin.readline().strip().lower()
            if ans == "a":
                return "auto"
            if ans == "y":
                return "allow"
        except Exception:
            pass
        return "deny"

    session.run_turn(args.prompt, emit=emit, approval_fn=approval_fn)
    return 1 if had_error else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.boat:
        from .boat_anim import play_full_animation
        return play_full_animation()
    if args.index_rag:
        from .rag_indexer import index_directory
        return index_directory(args.index_rag)
    state = load_state()

    if args.num_ctx:
        state.num_ctx = max(2048, args.num_ctx)
    if args.top_k:
        state.top_k = max(1, min(12, args.top_k))

    model = args.model or _pick_initial_model(state.last_model)
    rag = (args.rag.lower() if args.rag is not None else state.last_rag) or "none"
    category = args.category if args.category is not None else state.category
    tools_enabled = False if args.no_tools else state.tools_enabled
    auto_approve = False if args.safe else (True if args.auto else state.auto_approve)
    if args.think:
        think = True
    elif args.no_think:
        think = False
    else:
        think = state.think

    if args.prompt is not None:
        return run_oneshot(args, model, rag, tools_enabled, auto_approve, think, state.num_ctx, state.top_k, category)

    show_launcher = not (args.quick or (args.model is not None and args.rag is not None))
    app = SailApp(
        state=state,
        model=model,
        rag_target=rag,
        tools_enabled=tools_enabled,
        auto_approve=auto_approve,
        think=think,
        category=category,
        show_launcher=show_launcher,
        cwd=os.getcwd(),
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
