#!/usr/bin/env python3
"""Live oMLX :8000 Certification Suite for forge-flash-next-reap440-oQh3."""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "forge-flash-next-reap440-oQh3"
SERVER_LOG = Path.home() / ".omlx" / "logs" / "server.log"
OUT_RECEIPT = Path("/Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_LIVE_CERTIFICATION_RECEIPT.json")


def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, max_tokens: int = 256) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read().decode("utf-8"))
    resp["_client_elapsed_s"] = round(time.time() - t0, 3)
    return resp


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search code for a pattern.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "dir": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write contents to a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
]


def main() -> int:
    results: dict[str, Any] = {"model": MODEL}

    # (b) tool_smoke (4/4)
    tool_smoke_prompts = [
        ("read_file", "Use read_file to inspect Cargo.toml."),
        ("grep_search", "Use grep_search to find 'Router::new' in src/."),
        ("run_command", "Use run_command to run 'cargo test --workspace'."),
        ("write_file", "Use write_file to create src/health.rs with content 'pub fn ok() -> bool { true }'."),
    ]
    smoke_pass = 0
    smoke_details = []
    for expected_fn, prompt in tool_smoke_prompts:
        r = chat([{"role": "user", "content": prompt}], tools=TOOLS, max_tokens=160)
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        names = [tc["function"]["name"] for tc in tcs]
        ok = expected_fn in names
        if ok:
            smoke_pass += 1
        smoke_details.append({"expected": expected_fn, "got": names, "pass": ok})
    results["tool_smoke"] = {"passed": smoke_pass, "total": 4, "details": smoke_details}
    print(f"[cert] tool_smoke: {smoke_pass}/4")

    # (c) tool3 (3/3) parallel tool calls
    tool3_prompts = [
        ("parallel_2", "In parallel, call read_file on 'Cargo.toml' and grep_search for 'axum' in 'src/'."),
        ("parallel_2b", "In parallel, call read_file on 'package.json' and run_command 'vp check'."),
        ("parallel_3", "In parallel, call read_file on 'src/main.rs', read_file on 'src/lib.rs', and grep_search for 'tokio' in 'src/'."),
    ]
    tool3_pass = 0
    tool3_details = []
    for tag, prompt in tool3_prompts:
        r = chat([{"role": "user", "content": prompt}], tools=TOOLS, max_tokens=220)
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        names = [tc["function"]["name"] for tc in tcs]
        ok = len(tcs) >= (3 if tag == "parallel_3" else 2)
        if ok:
            tool3_pass += 1
        tool3_details.append({"tag": tag, "tool_calls_count": len(tcs), "names": names, "pass": ok})
    results["tool3"] = {"passed": tool3_pass, "total": 3, "details": tool3_details}
    print(f"[cert] tool3: {tool3_pass}/3")

    # (d) Live steady-state decode throughput (tok/s) & MTP acceptance %
    log_pos_before = SERVER_LOG.stat().st_size
    bench_resp = chat(
        [
            {
                "role": "user",
                "content": (
                    "Write a complete, idiomatic Rust Edition 2024 Axum 0.8 HTTP server with "
                    "a `/health` JSON endpoint, structured `AppError` implementing `IntoResponse`, "
                    "and graceful shutdown via `tokio::signal::ctrl_c`. Code only, concise."
                ),
            }
        ],
        max_tokens=320,
    )
    usage = bench_resp.get("usage", {})
    rust_out = bench_resp["choices"][0]["message"].get("content", "")
    # Parse MTP telemetry from server.log since log_pos_before
    with SERVER_LOG.open("r", encoding="utf-8", errors="replace") as lf:
        lf.seek(log_pos_before)
        new_log = lf.read()
    mtp_lines = [ln.strip() for ln in new_log.splitlines() if "MTP[" in ln and "accept=" in ln]
    mtp_accept_pct = None
    mtp_tok_per_cycle = None
    if mtp_lines:
        m_acc = re.search(r"accept=\d+/\d+\s+\(([\d.]+)%\)", mtp_lines[-1])
        m_tpc = re.search(r"tok/cycle=([\d.]+)", mtp_lines[-1])
        if m_acc:
            mtp_accept_pct = float(m_acc.group(1))
        if m_tpc:
            mtp_tok_per_cycle = float(m_tpc.group(1))

    results["throughput_and_mtp"] = {
        "completion_tokens": usage.get("completion_tokens"),
        "generation_tok_s": usage.get("generation_tokens_per_second"),
        "ttft_s": usage.get("time_to_first_token"),
        "mtp_accept_pct": mtp_accept_pct,
        "mtp_tok_per_cycle": mtp_tok_per_cycle,
        "mtp_log_line": mtp_lines[-1] if mtp_lines else None,
    }
    print(f"[cert] throughput: {usage.get('generation_tokens_per_second')} tok/s | MTP accept={mtp_accept_pct}% | tok/cycle={mtp_tok_per_cycle}")

    # (e) Svelte 5 + Rust Ed 2024 real smoke check
    svelte_resp = chat(
        [
            {
                "role": "user",
                "content": (
                    "Write a concise Svelte 5 component (TypeScript) for an interactive counter using "
                    "$state, $derived, and onclick (no export let, no $:, no on:click, no Tailwind)."
                ),
            }
        ],
        max_tokens=240,
    )
    svelte_out = svelte_resp["choices"][0]["message"].get("content", "")
    svelte_ok = (
        "$state" in svelte_out
        and "$derived" in svelte_out
        and "onclick" in svelte_out
        and "export let" not in svelte_out
        and "on:click" not in svelte_out
    )
    rust_ok = ("axum" in rust_out.lower() or "Router" in rust_out) and "IntoResponse" in rust_out
    results["domain_smoke"] = {
        "rust_ed2024_axum_pass": rust_ok,
        "svelte5_runes_pass": svelte_ok,
        "rust_preview": rust_out[:400],
        "svelte_preview": svelte_out[:400],
    }
    print(f"[cert] domain_smoke: rust={rust_ok}, svelte5={svelte_ok}")

    # (f) forge doctor / model discovery check
    forge_out = {}
    for cmd in (["forge", "doctor"], ["which", "forge"]):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            forge_out[" ".join(cmd)] = {"rc": p.returncode, "stdout": p.stdout[:600], "stderr": p.stderr[:300]}
        except Exception as e:
            forge_out[" ".join(cmd)] = {"error": str(e)}
    results["forge_cli"] = forge_out

    OUT_RECEIPT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[cert] Saved receipt to {OUT_RECEIPT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
