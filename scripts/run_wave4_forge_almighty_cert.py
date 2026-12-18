#!/usr/bin/env python3
"""Wave 4 Live Certification Suite for `forge-almighty` on oMLX :8000.

Runs:
  1. Systems cert (tool_smoke 4/4, tool3 3/3, tok/s, MTP accept %, RAM from omlx server.log,
     domain smoke, forge doctor) -> reports/WAVE4_FORGE_ALMIGHTY_SYSTEMS_CERT.json
  2. Truth Probes 5 -> reports/wave4_forge_almighty_eval/truth_probes_5_report.json
  3. Head-to-head eval_44, sab_70, arena_briefs_20 (skips missing motion_filmstrip_bench_20.jsonl)
     -> reports/wave4_forge_almighty_eval/ + reports/WAVE4_FORGE_ALMIGHTY_HEAD_TO_HEAD.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

SCRIPTS_DIR = Path("/Users/billyribeiro/forge-flash-next-reap/scripts")
sys.path.insert(0, str(SCRIPTS_DIR))

import run_truth_probes_5 as tp5  # noqa: E402
import run_wave0_head_to_head as h2h  # noqa: E402

SERVER_LOG = Path.home() / ".omlx" / "logs" / "server.log"
REPORTS_DIR = Path("/Users/billyribeiro/forge-flash-next-reap/reports")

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


def chat(base_url: str, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, max_tokens: int = 256) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as r:
        resp = json.loads(r.read().decode("utf-8"))
    resp["_client_elapsed_s"] = round(time.time() - t0, 3)
    return resp


def run_systems_cert(base_url: str, model: str, out_path: Path) -> dict[str, Any]:
    results: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model}
    log_pos_start = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0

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
        r = chat(base_url, model, [{"role": "user", "content": prompt}], tools=TOOLS, max_tokens=160)
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        names = [tc["function"]["name"] for tc in tcs]
        ok = expected_fn in names
        if ok:
            smoke_pass += 1
        smoke_details.append({"expected": expected_fn, "got": names, "pass": ok})
    results["tool_smoke"] = {"passed": smoke_pass, "total": 4, "details": smoke_details}
    print(f"[cert] tool_smoke: {smoke_pass}/4", flush=True)

    # (c) tool3 (3/3) parallel tool calls
    tool3_prompts = [
        ("parallel_2", "In parallel, call read_file on 'Cargo.toml' and grep_search for 'axum' in 'src/'."),
        ("parallel_2b", "In parallel, call read_file on 'package.json' and run_command 'vp check'."),
        ("parallel_3", "In parallel, call read_file on 'src/main.rs', read_file on 'src/lib.rs', and grep_search for 'tokio' in 'src/'."),
    ]
    tool3_pass = 0
    tool3_details = []
    for tag, prompt in tool3_prompts:
        r = chat(base_url, model, [{"role": "user", "content": prompt}], tools=TOOLS, max_tokens=220)
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        names = [tc["function"]["name"] for tc in tcs]
        ok = len(tcs) >= (3 if tag == "parallel_3" else 2)
        if ok:
            tool3_pass += 1
        tool3_details.append({"tag": tag, "tool_calls_count": len(tcs), "names": names, "pass": ok})
    results["tool3"] = {"passed": tool3_pass, "total": 3, "details": tool3_details}
    print(f"[cert] tool3: {tool3_pass}/3", flush=True)

    # (d) Live steady-state decode throughput (tok/s) & MTP acceptance %
    log_pos_before = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0
    bench_resp = chat(
        base_url,
        model,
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

    mtp_accept_pct = None
    mtp_tok_per_cycle = None
    mtp_line = None
    mem_lines: list[str] = []
    if SERVER_LOG.exists():
        with SERVER_LOG.open("r", encoding="utf-8", errors="replace") as lf:
            lf.seek(log_pos_start)
            all_new_log = lf.read()
        for ln in all_new_log.splitlines():
            if "engine_pool" in ln and ("actual:" in ln or "GB" in ln or model in ln):
                mem_lines.append(ln.strip())
        with SERVER_LOG.open("r", encoding="utf-8", errors="replace") as lf:
            lf.seek(log_pos_before)
            new_log = lf.read()
        mtp_lines = [ln.strip() for ln in new_log.splitlines() if "MTP[" in ln and "accept=" in ln]
        if mtp_lines:
            mtp_line = mtp_lines[-1]
            m_acc = re.search(r"accept=\d+/\d+\s+\(([\d.]+)%\)", mtp_line)
            m_tpc = re.search(r"tok/cycle=([\d.]+)", mtp_line)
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
        "mtp_log_line": mtp_line,
        "engine_pool_log_lines": mem_lines[-6:],
    }
    print(f"[cert] throughput: {usage.get('generation_tokens_per_second')} tok/s | MTP accept={mtp_accept_pct}% | tok/cycle={mtp_tok_per_cycle}", flush=True)

    # (e) Svelte 5 + Rust Ed 2024 domain smoke
    svelte_resp = chat(
        base_url,
        model,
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
    print(f"[cert] domain_smoke: rust={rust_ok}, svelte5={svelte_ok}", flush=True)

    # (f) forge doctor
    forge_out = {}
    for cmd in (["forge", "doctor"], ["which", "forge"]):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            forge_out[" ".join(cmd)] = {"rc": p.returncode, "stdout": p.stdout[:600], "stderr": p.stderr[:300]}
        except Exception as e:
            forge_out[" ".join(cmd)] = {"error": str(e)}
    results["forge_cli"] = forge_out

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[cert] Saved systems cert to {out_path}", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="forge-almighty")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    out_dir = REPORTS_DIR / "wave4_forge_almighty_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    sys_cert_path = REPORTS_DIR / "WAVE4_FORGE_ALMIGHTY_SYSTEMS_CERT.json"
    h2h_path = REPORTS_DIR / "WAVE4_FORGE_ALMIGHTY_HEAD_TO_HEAD.json"

    t0 = time.time()
    print(f"=== WAVE 4 CERTIFICATION START: model={args.model} ===", flush=True)

    # 1. Systems cert
    run_systems_cert(args.base_url, args.model, sys_cert_path)

    # 2. Truth Probes 5
    tp_rep = tp5.run_probes(args.base_url, args.model)
    tp_out = out_dir / "truth_probes_5_report.json"
    tp_out.write_text(json.dumps(tp_rep, indent=2) + "\n", encoding="utf-8")
    print(f"[TRUTH PROBES 5] passed={tp_rep['passed']}/{tp_rep['total']}", flush=True)

    # 3. eval_44, sab_70, arena_20
    eval44_preds = out_dir / "eval44_predictions.jsonl"
    sab70_preds = out_dir / "sab70_predictions.jsonl"
    arena20_preds = out_dir / "arena20_predictions.jsonl"

    eval44_rep = out_dir / "eval44_live_report.json"
    sab70_rep = out_dir / "sab70_live_report.json"
    arena20_rep = out_dir / "arena20_hygiene_report.json"

    h2h.generate_suite("eval44", h2h.load_jsonl(h2h.EVAL44_BENCH), eval44_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=True)
    h2h.generate_suite("sab70", h2h.load_jsonl(h2h.SAB70_BENCH), sab70_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=True)
    arena_rows = h2h.generate_suite("arena20", h2h.load_jsonl(h2h.ARENA20_BENCH), arena20_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=True)

    arena_hygiene = h2h.grade_arena_hygiene(arena_rows)
    arena20_rep.write_text(json.dumps(arena_hygiene, indent=2) + "\n", encoding="utf-8")
    print(f"[ARENA20 HYGIENE] clean={arena_hygiene['clean_count']}/{arena_hygiene['total']} ({arena_hygiene['clean_rate_pct']}%) violations={arena_hygiene['cases_with_violation_by_rule']}", flush=True)

    h2h.run_grader([str(h2h.PY_BIN), str(h2h.GRADER_EVAL44), "--name", args.model, "--input", str(eval44_preds), "--out", str(eval44_rep)], "eval44")
    h2h.run_grader([str(h2h.PY_BIN), str(h2h.GRADER_SAB70), "--predictions", str(sab70_preds), "--out", str(sab70_rep), "--workers", "3"], "sab70")

    cand_eval44 = h2h.summarize_eval44(json.loads(eval44_rep.read_text(encoding="utf-8")))
    cand_sab70 = h2h.summarize_sab70(json.loads(sab70_rep.read_text(encoding="utf-8")))
    base_e44_p = h2h.V11_BASELINE_DIR / "eval44_live_report.json"
    base_s70_p = h2h.V11_BASELINE_DIR / "sab70_live_report.json"
    base_eval44 = h2h.summarize_eval44(json.loads(base_e44_p.read_text(encoding="utf-8"))) if base_e44_p.exists() else {}
    base_sab70 = h2h.summarize_sab70(json.loads(base_s70_p.read_text(encoding="utf-8"))) if base_s70_p.exists() else {}

    final = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "candidate_model": args.model,
        "baseline_model": "forge-27b-v1_1-6bit-mtp-vision (v1_1_final_divpo16)",
        "elapsed_s": round(time.time() - t0, 2),
        "artifacts": {
            "systems_cert": str(sys_cert_path),
            "truth_probes_5": str(tp_out),
            "eval44_report": str(eval44_rep),
            "sab70_report": str(sab70_rep),
            "arena20_hygiene_report": str(arena20_rep),
        },
        "truth_probes_5": {"passed": tp_rep["passed"], "total": tp_rep["total"], "all_passed": tp_rep["all_passed"]},
        "eval_44": {
            "candidate": cand_eval44,
            "v1_1_baseline": base_eval44,
            "delta": h2h.compute_deltas(cand_eval44, base_eval44),
        },
        "sab_70": {
            "candidate": cand_sab70,
            "v1_1_baseline": base_sab70,
            "delta": h2h.compute_deltas(cand_sab70, base_sab70),
        },
        "motion_20": {
            "status": "MISSING_BENCH",
            "missing_path": str(h2h.MOTION20_BENCH),
        },
        "arena_briefs_20_hygiene": {
            "total": arena_hygiene["total"],
            "clean_count": arena_hygiene["clean_count"],
            "clean_rate_pct": arena_hygiene["clean_rate_pct"],
            "cases_with_violation_by_rule": arena_hygiene["cases_with_violation_by_rule"],
        },
    }
    h2h_path.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"[WAVE4 COMPLETE] Saved {h2h_path} in {final['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
