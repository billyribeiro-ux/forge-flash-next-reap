# `FORGE-MAPLE-MIGHTY` (`r=128`, Zero-Dilution DivPO) — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-12-02` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-maple-mighty/` (oMLX ID: `forge-maple-mighty`, `84` shards, `73.39 GiB` on disk)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-maple-mighty` passed **100%** of Systems (`43.92 GB` RAM, `102.68 tok/s` single-stream, `90.66%` aggregate MTP across `310` live requests), Agency & Behavioral Truth (`tool_smoke 4/4`, `tool3 3/3`, `5/5` Truth), `eval_44` (`20/44`, `42/44` Static, `0` SK2 drift), and `sab_70` Blocker Catch TPR (`100.0%`), while setting **new all-time highs** on SFT validation loss (`0.2169`), `sab_70` Escalation Precision/Recall (`33.33% / 20.0%`, up from `0%/0%` in `v1.3` and `12.5%/10.0%` in `v1.1`), and `arena_briefs_20` Nov-30 Stack Lock (`4/20` clean, `#lib/` adoption `14/20`, `$lib/` cut `14 → 6 → 5`, `vitest` cut `5 → 2 → 1`). However, four strict quality gates remain below target (`sab_70` Patch-to-Green `42.5%`, Clean-PR FPR `55.0%`, Escalation `33.33% / 20.0%`, `motion_20` `2/20`, and `arena_briefs_20` `4/20`). Per Fail-Closed Promotion Law, `~/.omlx/model_settings.json` default remains **untouched** (`forge-mighty` remains `is_default: true, is_pinned: true`) pending Chat 2 (`forge-mighty/02-hostile-counter-audit.md`).

---

## 1. Systems, Speed, MTP & Export Receipts

| Gate | Requirement | `forge-maple-mighty` Verbatim Measurement | Verdict |
|---|---|---|---|
| **Model Memory (`omlx.engine_pool`)** | `<= 45.0 GB` | **`actual: 43.92 GB`** (`local estimate: 45.77 GB`, `full model: 77.06 GB`, `PLE mmap`) | **PASS** |
| **Single-Stream Decode Speed (`certify_live_omlx`)** | `>= 100.0 tok/s` | **`102.68 tok/s`** (`320` tokens, `TTFT = 0.37s`, `3.33 tok/cycle`) | **PASS** |
| **Aggregate MTP Accept (`310` live reqs)** | `>= 88.0%` | **`90.66%`** (`155,065 / 171,036`; single-stream cert probe: `89.2%`) | **PASS** |
| **`oQe` Routed Experts Preserved** | `144/144` reused (`0` repeat) | **`144 / 144`** preserved bit-exact | **PASS** |
| **LoRA Delta-Fusion (`adapter_divpo_maple`, `r=128`)** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs (`744` tensors), `0` NaN/Inf, `max_|delta|=0.003386`** (`79.0s`) | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`omlx_reachable: true`, `forge-maple-mighty` advertised) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `No active sessions found on server.` | **PASS** |
| **Workspace Hygiene** | `0` `__pycache__`/`.pyc` | **`0`** | **PASS** |
| **Default Model Protection** | Untouched until Chat 2 | `forge-mighty` remains `is_default: true, is_pinned: true` (`forge-maple-mighty` non-default) | **PASS** |

---

## 2. Clean-Source `maple_unified` (`r=128`) Corpus & Wave 2 Training Receipts (`G4` 96GB)

- **Corpus (`data/maple_unified/`):**
  - `sft_train_maple.jsonl`: **`7,051` rows** (`4,338` `v1_1_final_sft` [0 downsampling], `933` `forge_design_27b_sft`, `600` `maple_generic_stack_lock`, `400` `maple_multifile_audit_pass`, `300` `maple_multifile_audit_escalate`, `240` `nov30_2026_stack_lock`, `220` live-verified `v1_1_verified_motion`, `20` `behavioral_truth_calibration`)
  - `sft_valid_maple.jsonl`: **`578` rows**
  - `divpo_train_maple.jsonl`: **`790` pairs** (`300` `v1_2b`, `60` design, `150` generic-stack, `120` explicit `PASS > ESCALATE/FAIL/fence`, `120` `ESCALATE 3-enum > FAIL/bad-enum/fence`, `40` motion)
  - `divpo_valid_maple.jsonl`: **`110` pairs**
  - **4-Tier Fail-Closed Gate (`15` frozen benchmarks, `exit 0`):** `all_passed=True`, `0` assistant legacy leaks across all 4 splits, byte-identical rebuild verified.
- **Stage 2A Fresh 1-Epoch Unified SFT (`G4` 96GB Blackwell, `r=128, alpha=256, scale=2.0`, `648` steps, `12.5s/step`, `76.54 GiB` peak VRAM):**
  - Final SFT **`composite_val_loss = 0.2169`** (**ALL-TIME LOW SFT VAL LOSS**).
- **Stage 2B Zero-Dilution DivPO (`lr=1.5e-6 → 5e-7, beta=1.2, nll_weight=0.32`):**
  - **Selected Winner (`raw ep0_5`, step `66`, ZERO soup dilution):** **`composite_val_loss = 0.2474`** (`composite_ppl = 1.2807`, `design_nov30_val_loss = 0.1958`), **`delta_val_loss = +0.0305 <= +0.04` PASS**, **`valid_pref_acc = 93.64% >= 90%` PASS**, `valid_scaled_margin = +0.3522`.
  - **Remote → Local SHA-256:** **`6 / 6`** artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard (`v1.3` vs `v1.1` vs `forge-maple-mighty` vs `forge-27b-v1_1`)

| Suite / Metric | `v1.3` (`r=64`) | `v1.1` (`r=128`) | **`forge-maple-mighty` (`r=128`)** | `forge-27b-v1_1` | Gate Verdict |
|---|---:|---:|---:|---:|---|
| **`tool_smoke`** | `4 / 4` | `4 / 4` | **`4 / 4`** (`100%`) | `4 / 4` | **PASS** |
| **`tool3` (parallel)** | `3 / 3` | `3 / 3` | **`3 / 3`** (`100%`) | `3 / 3` | **PASS** |
| **5-Probe Behavioral Truth** | `5 / 5` | `5 / 5` | **`5 / 5`** (`100%`) | — | **PASS** |
| **`eval_44` Total (`Holdout + Traps`)** | `23 / 44` | `21 / 44` | **`20 / 44`** (`12 + 8`, `42/44` Static, `0` SK2 drift) | `18 / 44` | **PASS** (`>= 20/44`) |
| **`motion_20` Filmstrip Pass** | `0 / 20` | `3 / 20` | **`2 / 20`** (`10.0%`, `2×` `v1_1`, `0` console/WebGL/CLS errs) | `1 / 20` | **FAIL** (`< 3/20`) |
| **`sab_70` Blocker Catch TPR** | `100.0%` | `97.5%` | **`100.0%`** (`40/40`, `>= 97.5%`) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `55.0%` | `45.0%` | **`42.5%`** (`17/40`, target `>= 55%`) | `60.0%` | **FAIL** |
| **`sab_70` Clean-PR FPR** | `65.0%` | `40.0%` | **`55.0%`** (`9 PASS / 9 FAIL / 2 ESCALATE`, target `<= 5%`) | `0.0%` | **FAIL** |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | `12.5% / 10.0%` | **`33.33% / 20.0%`** (`4 ESCALATE / 6 FAIL` on hard_esc; best yet, target `>= 85%`) | `100.0% / 80.0%` | **FAIL** |
| **`arena_briefs_20` Nov-30 Stack Lock** | `3 / 20` | `3 / 20` | **`4 / 20`** (`20.0%` RECORD; `#lib/` `14/20`, `$lib/` `5`, `svelte.config.js` `12`, `tailwind` `3`, `vitest` `1`) | — | **FAIL** |

---

## 4. Exact Artifact SHA-256 Chain (For Chat 2 Hostile Counter-Audit)

| Artifact | SHA-256 |
|---|---|
| [MAPLE_CORPUS_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/maple_unified/MAPLE_CORPUS_MANIFEST.json) | `ecf5f3201c6c92f0b8becc9a50d314693fc847b24d5be9683899fbbc5624e1c6` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_maple/REMOTE_SHA256SUMS.json) | `958ea85bdaf4ca094064fa05ab1f4a541a06de2f8be703c34d345484f07d4182` |
| [PHASE2_SFT_MAPLE_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_maple/PHASE2_SFT_MAPLE_METRICS.json) | `921b35c5baeee29214bc746632eb2e65bfdd18537dabf333f059a7f7aa4f3049` |
| [PHASE2_DIVPO_MAPLE_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_maple/PHASE2_DIVPO_MAPLE_METRICS.json) | `81d50ff001e2dc925d16c1b519ba0e6d39c69a02d0e1264d69918179a5459c0b` |
| [PHASE3_FORGE_MAPLE_MIGHTY_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_MAPLE_MIGHTY_EXPORT_RECEIPT.json) | `0bf77ca1cc16c163a00e3374c33296d262d2363a43fc4a9fe369484a963bf93a` |
| [WAVE4_FORGE_MAPLE_MIGHTY_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MAPLE_MIGHTY_SYSTEMS_CERT.json) | `09fe92721b8ca7e959bc82908eafbbbbe93cbd8ddceef8cd29814f0087572c5e` |
| [WAVE4_FORGE_MAPLE_MIGHTY_HEAD_TO_HEAD.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MAPLE_MIGHTY_HEAD_TO_HEAD.json) | `a92b5947e889d4be36a9ef07c1dc50b99b4add513931c96c7b761fba1a16394f` |
| [truth_probes_5_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_maple_mighty_eval/truth_probes_5_report.json) | `affdb5303f3ad345ce784c65336667cf8e11d727d44b71137801ecc5ba7b868a` |
