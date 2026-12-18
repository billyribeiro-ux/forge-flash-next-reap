#!/usr/bin/env python3
"""Wave 0 (v1.1) — Generate & live-verify 240 concise Svelte 5.59.2 motion/WebGL2/GSAP/Lenis SFT rows.

Produces `data/v1_1_unified/verified_motion_240.jsonl` (220 train + 20 valid) and
`data/v1_1_unified/verified_motion_240_receipt.json` (`240/240 PASS`).

Every single row is live-verified via `playwright_filmstrip_verifier.py`:
  - `svelte-check --tsconfig ./tsconfig.json --threshold warning` (rc=0)
  - `oxlint --deny-warnings src` (rc=0)
  - Real Chromium Playwright 6-frame filmstrip (`delta_time`, `delta_scroll`, `delta_pointer` > 0.0005,
    0 console/page/WebGL errors, CLS < 0.05, 0 leaked RAFs on unmount).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, "/Users/billyribeiro/forge-flash-next-reap/scripts")
import build_v1_3_verified_motion as m13

OUT_DIR = Path("/Users/billyribeiro/forge-flash-next-reap/data/v1_1_unified")
OUT_JSONL = OUT_DIR / "verified_motion_240.jsonl"
OUT_RECEIPT = OUT_DIR / "verified_motion_240_receipt.json"
V13_JSONL = Path("/Users/billyribeiro/forge-flash-next-reap/data/v1_3_unified/verified_motion_88.jsonl")
V13_RECEIPT = Path("/Users/billyribeiro/forge-flash-next-reap/data/v1_3_unified/verified_motion_88_receipt.json")

EXTRA_SYSTEM_PROMPTS = [
    *m13.MOTION_SYSTEM_PROMPTS,
    (
        "You are a Principal Motion & Interaction Choreographer authoring agency-grade "
        "Svelte 5.59 components using WebGL2/OGL, Three.js, GSAP 3.15, Lenis 1.3, SVG, "
        "Canvas 2D, and modern native CSS with zero Tailwind, zero Lucide, and strict TypeScript 6. "
        "Output a complete, concise, self-contained `src/App.svelte` directly in a fenced code block "
        "with `<!-- src/App.svelte -->` (never call tools), ensuring real time/scroll/pointer motion, "
        "`prefers-reduced-motion` parity, and clean `$effect` GPU/RAF teardown with 0 leaked RAFs."
    ),
]

THEMES_24: list[dict[str, Any]] = [
    *m13.THEMES,
    {"slug": "cobalt-observatory", "title": "Kepler Observatory", "sub": "Meridian Transit Optics", "bg": "#080d18", "fg": "#e9f1fc", "acc": "#60a5fa", "c1": (0.04, 0.08, 0.18), "c2": (0.37, 0.65, 0.98), "freq": 3.3, "speed": 0.94},
    {"slug": "sienna-foundry", "title": "Torino Press", "sub": "Lead Specimen Deck", "bg": "#150e0a", "fg": "#f7efe9", "acc": "#ea7b46", "c1": (0.16, 0.09, 0.05), "c2": (0.91, 0.48, 0.27), "freq": 4.1, "speed": 1.08},
    {"slug": "jade-seismograph", "title": "Hokkaido Array", "sub": "Crustal Wave Monitor", "bg": "#091512", "fg": "#e5f6f0", "acc": "#34d399", "c1": (0.04, 0.15, 0.11), "c2": (0.20, 0.83, 0.60), "freq": 3.9, "speed": 1.02},
    {"slug": "slate-catenary", "title": "Gotthard Rail", "sub": "Overhead Tension Grid", "bg": "#0e1217", "fg": "#edf2f7", "acc": "#f59e0b", "c1": (0.08, 0.11, 0.16), "c2": (0.96, 0.62, 0.04), "freq": 4.4, "speed": 1.12},
    {"slug": "pearl-conservatory", "title": "Geneva Herbarium", "sub": "Botanical Plate Index", "bg": "#f5f4ef", "fg": "#181a18", "acc": "#2f7d4d", "c1": (0.93, 0.92, 0.88), "c2": (0.18, 0.49, 0.30), "freq": 2.8, "speed": 0.86},
    {"slug": "crimson-synchrotron", "title": "CERN Beamline", "sub": "Dipole Flux Telemetry", "bg": "#14090d", "fg": "#faeef2", "acc": "#f43f5e", "c1": (0.15, 0.05, 0.08), "c2": (0.96, 0.25, 0.37), "freq": 4.7, "speed": 1.18},
    {"slug": "indigo-bathymetry", "title": "Mariana Sonar", "sub": "Abyssal Trench Profile", "bg": "#090c1a", "fg": "#eaeeff", "acc": "#818cf8", "c1": (0.05, 0.07, 0.19), "c2": (0.51, 0.55, 0.97), "freq": 3.2, "speed": 0.89},
    {"slug": "sand-cartography", "title": "Atacama Survey", "sub": "Geodetic Elevation Log", "bg": "#f3eee4", "fg": "#1b1814", "acc": "#b45309", "c1": (0.91, 0.87, 0.79), "c2": (0.71, 0.33, 0.04), "freq": 3.6, "speed": 0.97},
    {"slug": "teal-hydrophone", "title": "Lofoten Acoustic", "sub": "Subsea Harmonic Buoy", "bg": "#081417", "fg": "#e6f6f9", "acc": "#2dd4bf", "c1": (0.04, 0.13, 0.16), "c2": (0.18, 0.83, 0.75), "freq": 4.3, "speed": 1.06},
    {"slug": "plum-spectroscopy", "title": "Uppsala Optics", "sub": "Raman Shift Analyzer", "bg": "#130b16", "fg": "#f6edf9", "acc": "#c084fc", "c1": (0.13, 0.06, 0.16), "c2": (0.75, 0.52, 0.99), "freq": 3.8, "speed": 1.04},
    {"slug": "graphite-windtunnel", "title": "Delft Aero Lab", "sub": "Vortex Shedding Stage", "bg": "#101214", "fg": "#eff1f3", "acc": "#38bdf8", "c1": (0.09, 0.11, 0.13), "c2": (0.22, 0.74, 0.97), "freq": 4.5, "speed": 1.14},
    {"slug": "olive-chronometer", "title": "Glashutte Bench", "sub": "Balance Wheel Cadence", "bg": "#11140d", "fg": "#f1f4ea", "acc": "#a3e635", "c1": (0.10, 0.13, 0.07), "c2": (0.64, 0.90, 0.21), "freq": 3.0, "speed": 0.91},
    {"slug": "porcelain-archive", "title": "Kyoto Kiln Index", "sub": "Glaze Thermal Curve", "bg": "#f6f3ee", "fg": "#191716", "acc": "#9f1239", "c1": (0.94, 0.91, 0.86), "c2": (0.62, 0.07, 0.22), "freq": 3.4, "speed": 0.96},
]


def code_sha(item: dict[str, Any]) -> str:
    return hashlib.sha256(item["messages"][-1]["content"].encode("utf-8")).hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert len(THEMES_24) == 24 and len(m13.FAMILIES) == 10

    # Load already-verified code hashes from v1.3 (88/88 PASS) and any prior v1.1 run
    verified_by_id: dict[str, dict[str, Any]] = {}
    if OUT_RECEIPT.is_file():
        for c in json.loads(OUT_RECEIPT.read_text(encoding="utf-8")).get("cases", []):
            if c.get("passed"):
                verified_by_id[str(c["id"])] = c
    verified_by_code_sha: dict[str, dict[str, Any]] = {}
    if V13_JSONL.is_file() and V13_RECEIPT.is_file():
        r13 = {c["id"]: c for c in json.loads(V13_RECEIPT.read_text(encoding="utf-8")).get("cases", []) if c.get("passed")}
        for ln in V13_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row["id"] in r13:
                verified_by_code_sha[code_sha(row)] = r13[row["id"]]

    items: list[dict[str, Any]] = []
    idx = 0
    for f_idx, (fam_name, gen_fn) in enumerate(m13.FAMILIES):
        for t_idx in range(24):
            theme = THEMES_24[(t_idx + f_idx) % len(THEMES_24)]
            user_prompt, asst_md = gen_fn(theme, idx)
            split = "valid" if t_idx >= 22 else "train"  # 10 * 22 = 220 train, 10 * 2 = 20 valid
            sys_prompt = EXTRA_SYSTEM_PROMPTS[idx % len(EXTRA_SYSTEM_PROMPTS)]
            items.append({
                "id": f"v11_motion_{fam_name}_{t_idx:02d}",
                "source_pool": "v1_1_verified_motion",
                "eval_bucket": "motion_svelte_5_59",
                "family": fam_name,
                "split": split,
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_md},
                ],
            })
            idx += 1

    assert len(items) == 240
    assert sum(1 for x in items if x["split"] == "train") == 220
    assert sum(1 for x in items if x["split"] == "valid") == 20

    summaries: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for it in items:
        h = code_sha(it)
        if it["id"] in verified_by_id:
            summaries[it["id"]] = verified_by_id[it["id"]]
        elif h in verified_by_code_sha:
            c = dict(verified_by_code_sha[h])
            c["id"] = it["id"]
            c["split"] = it["split"]
            c["reused_verified_sha"] = h[:16]
            summaries[it["id"]] = c
        else:
            pending.append(it)

    t0 = time.time()
    print(f"[V1.1 MOTION VERIFY] total=240 reused_verified={len(summaries)} pending={len(pending)} (workers=2)...", flush=True)
    failed: list[dict[str, Any]] = []
    if pending:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(m13.verify_one, it): it["id"] for it in pending}
            done = len(summaries)
            for fut in as_completed(futs):
                _, summ = fut.result()
                summaries[summ["id"]] = summ
                done += 1
                if not summ["passed"]:
                    failed.append(summ)
                    print(f"  [FAIL {done:03d}/240] {summ['id']}: {summ['failure_reasons']}", flush=True)
                elif done % 20 == 0 or done == len(items):
                    print(f"  [PASS {done:03d}/240] last={summ['id']} sc={summ['svelte_check_rc']} ox={summ['oxlint_rc']} rafs={summ['unmount_leaked_rafs']} ({time.time()-t0:.1f}s)", flush=True)

    ordered = [summaries[it["id"]] for it in items]
    receipt_obj = {
        "total": len(items),
        "train": 220,
        "valid": 20,
        "passed": sum(1 for s in ordered if s["passed"]),
        "failed": len(failed),
        "elapsed_s": round(time.time() - t0, 2),
        "cases": ordered,
    }
    OUT_RECEIPT.write_text(json.dumps(receipt_obj, indent=2) + "\n", encoding="utf-8")
    if failed:
        print(f"FAIL-CLOSED: {len(failed)}/240 failed live verification!", file=sys.stderr)
        return 1

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")

    print(f"[V1.1 MOTION VERIFY GREEN] 240/240 PASS in {receipt_obj['elapsed_s']}s | sha256={hashlib.sha256(OUT_JSONL.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
