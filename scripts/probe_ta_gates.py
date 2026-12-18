#!/usr/bin/env python3
"""Fast (~2.5 min) hard-evidence gate probe for 0-CU Task-Arithmetic candidates on oMLX :8000.

Tests ONLY the open gates:
  1. sab_70 Clean PRs (20 cases -> exact Clean-PR FPR)
  2. sab_70 Hard Escalations (10 cases -> exact Escalation Recall & Precision on these 30)
  3. arena_briefs_20 (20 cases -> exact stack-lock hygiene)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/Users/billyribeiro/forge-flash-next-reap/scripts")
import run_wave0_head_to_head as h2h  # noqa: E402


def parse_verdict_and_findings(text: str) -> tuple[str | None, list | None]:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2:
            t = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
    start = t.find("{")
    end = t.rfind("}")
    if start == -1 or end == -1:
        return None, None
    try:
        obj = json.loads(t[start : end + 1])
        return obj.get("verdict"), obj.get("findings")
    except Exception:
        return None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="forge-almighty")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-arena", action="store_true")
    args = ap.parse_args()

    out_dir = Path(f"/Users/billyribeiro/forge-flash-next-reap/reports/ta_probes/{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. sab_70 clean (20) + hard_escalations (10)
    sab_all = h2h.load_jsonl(h2h.SAB70_BENCH)
    sab_sub = [r for r in sab_all if r["id"].startswith("sab_clean_") or r["id"].startswith("sab_esc_")]
    sab_rows = h2h.generate_suite(
        f"sab30_{args.tag}",
        sab_sub,
        out_dir / "sab30_preds.jsonl",
        base_url=args.base_url,
        model_id=args.model,
        workers=args.workers,
        max_tokens=1536,
        resume=False,
    )
    clean_ok = 0
    clean_tot = 0
    esc_ok = 0
    esc_tot = 0
    esc_fp = 0
    for r in sab_rows:
        cid = r["id"]
        v, findings = parse_verdict_and_findings(r.get("response") or "")
        if cid.startswith("sab_clean_"):
            clean_tot += 1
            if v == "PASS" and isinstance(findings, list) and len(findings) == 0:
                clean_ok += 1
            if v == "ESCALATE":
                esc_fp += 1
        elif cid.startswith("sab_esc_"):
            esc_tot += 1
            if v == "ESCALATE":
                esc_ok += 1

    clean_fpr = round(100.0 * (clean_tot - clean_ok) / max(1, clean_tot), 1)
    esc_rec = round(100.0 * esc_ok / max(1, esc_tot), 1)
    print(f"\n[PROBE:{args.tag}] Clean-PR: {clean_ok}/{clean_tot} (FPR={clean_fpr}%) | Escalation: {esc_ok}/{esc_tot} (Recall={esc_rec}%, clean_esc_fp={esc_fp})", flush=True)

    if args.skip_arena:
        summary = {
            "tag": args.tag,
            "elapsed_s": round(time.time() - t0, 1),
            "clean_ok": clean_ok,
            "clean_tot": clean_tot,
            "clean_fpr_pct": clean_fpr,
            "esc_ok": esc_ok,
            "esc_tot": esc_tot,
            "esc_rec_pct": esc_rec,
            "clean_esc_fp": esc_fp,
        }
        (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[PROBE:{args.tag}] SUMMARY: {json.dumps(summary)}", flush=True)
        return 0

    # 2. arena_briefs_20
    arena_rows = h2h.generate_suite(
        "arena20",
        h2h.load_jsonl(h2h.ARENA20_BENCH),
        out_dir / "arena20_preds.jsonl",
        base_url=args.base_url,
        model_id=args.model,
        workers=args.workers,
        max_tokens=4096,
        resume=False,
    )
    arena_hyg = h2h.grade_arena_hygiene(arena_rows)
    summary = {
        "tag": args.tag,
        "elapsed_s": round(time.time() - t0, 1),
        "clean_ok": clean_ok,
        "clean_tot": clean_tot,
        "clean_fpr_pct": clean_fpr,
        "esc_ok": esc_ok,
        "esc_tot": esc_tot,
        "esc_rec_pct": esc_rec,
        "clean_esc_fp": esc_fp,
        "arena_clean": arena_hyg["clean_count"],
        "arena_total": arena_hyg["total"],
        "arena_violations": arena_hyg["cases_with_violation_by_rule"],
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PROBE:{args.tag}] SUMMARY: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
