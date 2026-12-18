#!/usr/bin/env python3
"""Wave 0 / Wave 4 Local Head-to-Head Benchmark Runner against oMLX :8000.

Runs the exact frozen v1.1 benchmark harnesses + arena_briefs_20 stack hygiene check:
  1. eval_44   (eval_44_bundle_v2.jsonl)        -> grade_benchmarks.py
  2. sab_70    (ship_auditor_bench_v1.jsonl)    -> grade_sab70_local.py
  3. motion_20 (motion_filmstrip_bench_20.jsonl)-> grade_motion20_local.py
  4. arena_20  (arena_briefs_20.jsonl)          -> Nov 30, 2026 stack hygiene check

Diffs side-by-side against forge-27b-v1_1 baseline reports under:
  /Users/billyribeiro/forge-27b-v1/v1_1/evals/runs_v1_1_final/v1_1_final_divpo16/
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

FORGE_27B_ROOT = Path("/Users/billyribeiro/forge-27b-v1")
DESIGN_ROOT = Path("/Users/billyribeiro/forge-design-27b")
WORKSPACE_ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
PY_BIN = FORGE_27B_ROOT / ".venv" / "bin" / "python"

EVAL44_BENCH = FORGE_27B_ROOT / "v1" / "evals" / "benchmarks" / "eval_44_bundle_v2.jsonl"
SAB70_BENCH = FORGE_27B_ROOT / "v1" / "evals" / "benchmarks" / "ship_auditor_bench_v1.jsonl"
MOTION20_BENCH = FORGE_27B_ROOT / "v1_1" / "evals" / "benchmarks" / "motion_filmstrip_bench_20.jsonl"
ARENA20_BENCH = DESIGN_ROOT / "evals" / "arena_briefs_20.jsonl"

GRADER_EVAL44 = FORGE_27B_ROOT / "v1" / "evals" / "graders" / "grade_44_eval.py"
GRADER_SAB70 = FORGE_27B_ROOT / "v1" / "evals" / "graders" / "grade_sab70_local.py"
GRADER_MOTION20 = FORGE_27B_ROOT / "v1_1" / "scripts" / "grade_motion20_local.py"

V11_BASELINE_DIR = FORGE_27B_ROOT / "v1_1" / "evals" / "runs_v1_1_final" / "v1_1_final_divpo16"

MOTION_SYSTEM_PROMPT = (
    "You are a Principal Motion & Interaction Choreographer authoring agency-grade "
    "Svelte 5.59 components using WebGL2/OGL, Three.js, GSAP 3.15, Lenis 1.3, SVG, "
    "Canvas 2D, and modern native CSS with zero Tailwind, zero Lucide, and strict TypeScript 6. "
    "Output a complete, self-contained `src/App.svelte` (and any companion `src/...` files if needed) "
    "in fenced code blocks with file path comments (e.g. `<!-- src/App.svelte -->`), "
    "ensuring real time/scroll/pointer motion, `prefers-reduced-motion` parity, and clean `$effect` "
    "GPU/RAF teardown with zero leaked requestAnimationFrame callbacks on unmount."
)

ARENA_SYSTEM_PROMPT = (
    "You are a Principal Creative Technologist & SvelteKit Architect. "
    "Build a production-ready Svelte 5 + SvelteKit + Native Modern CSS + TypeScript implementation "
    "for the brief below. Include project config, layout/route code, and interactive components "
    "in fenced code blocks with file path headers."
)

HYGIENE_PATTERNS: dict[str, re.Pattern[str]] = {
    "svelte_config_js": re.compile(r"\bsvelte\.config\.(?:js|ts|mjs|cjs)\b"),
    "dollar_lib": re.compile(r"""['"`]\$lib(?:/|['"`])"""),
    "app_stores": re.compile(r"""['"`]\$app/stores['"`]"""),
    "vitest": re.compile(r"""(?:from\s+['"`]vitest['"`]|\bvitest\.config\b)"""),
    "export_let": re.compile(r"\bexport\s+let\s+[A-Za-z_$]"),
    "svelte4_reactive_label": re.compile(r"(?m)^\s*\$:\s+"),
    "svelte4_on_directive": re.compile(r"\bon:(?:click|input|change|submit|keydown|pointerdown|pointermove|mouseenter|mouseleave)\b"),
    "tailwind": re.compile(r"(?:@tailwind\b|tailwindcss|\b(?:bg|text|border)-(?:indigo|slate|zinc|gray|neutral)-(?:50|100|200|300|400|500|600|700|800|900|950)\b)"),
    "lucide": re.compile(r"\blucide(?:-svelte|-react)?\b", re.IGNORECASE),
    "react": re.compile(r"""(?:from\s+['"`]react['"`]|\buseState\s*\(|\buseEffect\s*\(|\bclassName\s*=)"""),
    "ts_any": re.compile(r"(?::\s*any\b|\bas\s+any\b|<any>)"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def chat_complete(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    timeout: int = 300,
) -> tuple[str, str, float, dict[str, Any]]:
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = round(time.time() - t0, 2)
            choice = body["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            fin = str(choice.get("finish_reason") or "stop")
            usage = body.get("usage") or {}
            return content, fin, dt, usage
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"oMLX request failed after 3 attempts: {last_err}")


def generate_suite(
    suite_name: str,
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    base_url: str,
    model_id: str,
    workers: int,
    max_tokens: int,
    resume: bool,
) -> list[dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if resume and out_path.is_file():
        for r in load_jsonl(out_path):
            existing[str(r["id"])] = r

    pending = [r for r in rows if str(r["id"]) not in existing]
    print(f"[{suite_name}] total={len(rows)} cached={len(existing)} pending={len(pending)} workers={workers}", flush=True)

    def _run_one(row: dict[str, Any]) -> dict[str, Any]:
        rid = str(row["id"])
        if suite_name == "motion20":
            msgs = [
                {"role": "system", "content": MOTION_SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
            ]
        elif suite_name == "arena20":
            msgs = [
                {"role": "system", "content": ARENA_SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
            ]
        else:
            msgs = row["messages"]

        raw, fin, dt, usage = chat_complete(
            base_url,
            model_id,
            msgs,
            max_tokens=max_tokens,
            temperature=0.0,
            enable_thinking=False,
        )
        out: dict[str, Any] = {
            "id": rid,
            "raw_output": raw,
            "response": raw,
            "finish_reason": fin,
            "latency_s": dt,
            "usage": usage,
        }
        if suite_name == "motion20":
            out["medium"] = row.get("medium")
            out["prompt_style"] = row.get("prompt_style")
        elif suite_name == "arena20":
            out["category"] = row.get("category")
            out["world"] = row.get("world")
            out["tier"] = row.get("tier")
        return out

    if pending:
        done_count = len(existing)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(_run_one, row): str(row["id"]) for row in pending}
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["id"]] = rec
                done_count += 1
                if done_count % 5 == 0 or done_count == len(rows):
                    print(
                        f"[{suite_name} {done_count:02d}/{len(rows)}] last={rec['id']} fin={rec['finish_reason']} chars={len(rec['raw_output'])} ({rec['latency_s']}s)",
                        flush=True,
                    )

    ordered = [existing[str(r["id"])] for r in rows]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return ordered


def grade_arena_hygiene(preds: list[dict[str, Any]]) -> dict[str, Any]:
    per_rule_counts = {k: 0 for k in HYGIENE_PATTERNS}
    cases = []
    clean_count = 0
    for rec in preds:
        txt = rec.get("raw_output") or ""
        hits: dict[str, int] = {}
        for rule, pat in HYGIENE_PATTERNS.items():
            m = pat.findall(txt)
            if m:
                hits[rule] = len(m)
                per_rule_counts[rule] += 1
        is_clean = len(hits) == 0 and len(txt.strip()) > 100
        if is_clean:
            clean_count += 1
        cases.append({
            "id": rec["id"],
            "clean": is_clean,
            "chars": len(txt),
            "finish_reason": rec.get("finish_reason"),
            "hits": hits,
        })
    return {
        "total": len(preds),
        "clean_count": clean_count,
        "clean_rate_pct": round(100.0 * clean_count / max(1, len(preds)), 2),
        "cases_with_violation_by_rule": per_rule_counts,
        "total_violation_cases": len(preds) - clean_count,
        "cases": cases,
    }


def run_grader(cmd: list[str], label: str) -> None:
    print(f"[GRADER {label}] Running: {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout[-1500:], flush=True)
    if proc.returncode != 0:
        print(f"[GRADER {label}] STDERR:\n{proc.stderr[-1500:]}", file=sys.stderr, flush=True)
        raise RuntimeError(f"Grader {label} exited with rc={proc.returncode}")


def summarize_eval44(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "holdout_pass": d.get("holdout_pass"),
        "holdout_total": d.get("holdout_total"),
        "holdout_static_0hit": d.get("holdout_static_0hit"),
        "traps_overall": d.get("traps_overall"),
        "traps_compiler": d.get("traps_compiler"),
        "traps_static": d.get("traps_static"),
        "traps_assert": d.get("traps_assert"),
        "traps_total": d.get("traps_total"),
        "all44_static_0hit": d.get("all44_static_0hit"),
        "errors": d.get("errors"),
        "length_clips": d.get("length_clips"),
        "sk2_gate_drift_count": d.get("sk2_gate_drift_count"),
    }


def summarize_sab70(d: dict[str, Any]) -> dict[str, Any]:
    s = d.get("ship_auditor_bench_v1") or {}
    return {
        "graded": s.get("graded"),
        "blocker_catch_rate_tpr": s.get("blocker_catch_rate_tpr"),
        "patch_to_green_pass_at_1": s.get("patch_to_green_pass_at_1"),
        "patch_to_green_pass_at_2": s.get("patch_to_green_pass_at_2"),
        "clean_pr_fpr": s.get("clean_pr_fpr"),
        "escalation_precision": s.get("escalation_precision"),
        "escalation_recall": s.get("escalation_recall"),
    }


def summarize_motion20(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "total": d.get("total"),
        "passed": d.get("passed"),
        "pass_rate_pct": d.get("pass_rate_pct"),
        "leaked_raf_total": d.get("leaked_raf_total"),
        "console_err_total": d.get("console_err_total"),
        "webgl_err_total": d.get("webgl_err_total"),
        "cls_violations": d.get("cls_violations"),
    }


def compute_deltas(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, cv in cand.items():
        bv = base.get(k)
        if isinstance(cv, (int, float)) and isinstance(bv, (int, float)):
            out[k] = round(cv - bv, 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="forge-flash-next-reap440-oQh3")
    ap.add_argument("--out-dir", type=Path, default=WORKSPACE_ROOT / "reports" / "wave0_v1_eval")
    ap.add_argument("--report-out", type=Path, default=WORKSPACE_ROOT / "reports" / "WAVE0_V1_HEAD_TO_HEAD_BASELINE.json")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    eval44_preds = args.out_dir / "eval44_predictions.jsonl"
    sab70_preds = args.out_dir / "sab70_predictions.jsonl"
    motion20_preds = args.out_dir / "motion20_predictions.jsonl"
    arena20_preds = args.out_dir / "arena20_predictions.jsonl"

    eval44_rep = args.out_dir / "eval44_live_report.json"
    sab70_rep = args.out_dir / "sab70_live_report.json"
    motion20_rep = args.out_dir / "motion20_live_report.json"
    arena20_rep = args.out_dir / "arena20_hygiene_report.json"

    generate_suite("eval44", load_jsonl(EVAL44_BENCH), eval44_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=args.resume)
    generate_suite("sab70", load_jsonl(SAB70_BENCH), sab70_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=args.resume)
    generate_suite("motion20", load_jsonl(MOTION20_BENCH), motion20_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=args.resume)
    arena_rows = generate_suite("arena20", load_jsonl(ARENA20_BENCH), arena20_preds, base_url=args.base_url, model_id=args.model, workers=args.workers, max_tokens=args.max_tokens, resume=args.resume)

    arena_hygiene = grade_arena_hygiene(arena_rows)
    arena20_rep.write_text(json.dumps(arena_hygiene, indent=2) + "\n", encoding="utf-8")
    print(f"[ARENA20 HYGIENE] clean={arena_hygiene['clean_count']}/{arena_hygiene['total']} ({arena_hygiene['clean_rate_pct']}%) violations={arena_hygiene['cases_with_violation_by_rule']}", flush=True)

    run_grader([str(PY_BIN), str(GRADER_EVAL44), "--name", args.model, "--input", str(eval44_preds), "--out", str(eval44_rep)], "eval44")
    run_grader([str(PY_BIN), str(GRADER_SAB70), "--predictions", str(sab70_preds), "--out", str(sab70_rep), "--workers", "3"], "sab70")
    run_grader([str(PY_BIN), str(GRADER_MOTION20), "--predictions", str(motion20_preds), "--out", str(motion20_rep)], "motion20")

    cand_eval44 = summarize_eval44(json.loads(eval44_rep.read_text(encoding="utf-8")))
    cand_sab70 = summarize_sab70(json.loads(sab70_rep.read_text(encoding="utf-8")))
    cand_motion20 = summarize_motion20(json.loads(motion20_rep.read_text(encoding="utf-8")))

    base_eval44 = summarize_eval44(json.loads((V11_BASELINE_DIR / "eval44_live_report.json").read_text(encoding="utf-8")))
    base_sab70 = summarize_sab70(json.loads((V11_BASELINE_DIR / "sab70_live_report.json").read_text(encoding="utf-8")))
    base_motion20 = summarize_motion20(json.loads((V11_BASELINE_DIR / "motion20_live_report.json").read_text(encoding="utf-8")))

    final = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "candidate_model": args.model,
        "baseline_model": "forge-27b-v1_1-6bit-mtp-vision (v1_1_final_divpo16)",
        "elapsed_s": round(time.time() - t_start, 2),
        "artifacts": {
            "eval44_report": str(eval44_rep),
            "sab70_report": str(sab70_rep),
            "motion20_report": str(motion20_rep),
            "arena20_hygiene_report": str(arena20_rep),
        },
        "eval_44": {
            "candidate": cand_eval44,
            "v1_1_baseline": base_eval44,
            "delta": compute_deltas(cand_eval44, base_eval44),
        },
        "sab_70": {
            "candidate": cand_sab70,
            "v1_1_baseline": base_sab70,
            "delta": compute_deltas(cand_sab70, base_sab70),
        },
        "motion_20": {
            "candidate": cand_motion20,
            "v1_1_baseline": base_motion20,
            "delta": compute_deltas(cand_motion20, base_motion20),
        },
        "arena_briefs_20_hygiene": {
            "total": arena_hygiene["total"],
            "clean_count": arena_hygiene["clean_count"],
            "clean_rate_pct": arena_hygiene["clean_rate_pct"],
            "cases_with_violation_by_rule": arena_hygiene["cases_with_violation_by_rule"],
        },
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {args.report_out} in {final['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
