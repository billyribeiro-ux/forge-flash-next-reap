# `FORGE-MAPLE-MIGHTY v2` (`r=128`, Causal-Proof Clean-Source SFT + Full-Epoch DivPO) — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-12-02` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-maple-mighty/` (oMLX ID: `forge-maple-mighty`, `84` shards, `73.39 GiB`, pristine BF16 base-weight fusion)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-maple-mighty v2` is by far the **strongest REAP-440 checkpoint ever built**, setting new all-time records on SFT/DivPO loss (`0.1668`), DivPO preference accuracy (`97.86%`, `100.0%` on all 5 targeted pools), oMLX RAM (`43.61 GB`), `eval_44` (`23/44` tied record), `sab_70` Patch-to-Green (`57.5%`, `+15.0%` jump, PASS), `sab_70` Clean-PR FPR (`10.0%`, `-45.0%` drop, `18/20` PASS), `sab_70` Escalation Precision (`100.0%`) & Recall (`50.0%`, `2.5×` jump), and `0` `tailwind` / `0` `vitest` / `0` `$app/stores` on `arena_briefs_20`. However, strict fail-closed gates remain open on `sab_70` Clean-PR FPR (`10.0%` vs `<= 5%`), `sab_70` Escalation Recall (`50.0%` vs `>= 85%`), `arena_briefs_20` (`4/20`: `9` `svelte.config.js`, `10` `$lib/`), single-stream speed (`98.11 tok/s` vs `>= 100 tok/s`), and `motion_20` (benchmark file missing on disk). `~/.omlx/model_settings.json` default remains **untouched**.

---

## 1. Systems, Speed, MTP & Export Receipts

| Gate | Requirement | `forge-maple-mighty v2` Verbatim Measurement | Verdict |
|---|---|---|---|
| **Model Memory (`omlx.engine_pool`)** | `<= 45.0 GB` | **`actual: 43.61 GB`** (`local estimate: 45.77 GB`, `full model: 77.06 GB`) | **PASS** |
| **Single-Stream Decode Speed** | `>= 100.0 tok/s` | `98.11 tok/s` (`certify_live_omlx`; `89.65 tok/s` warm re-probe) | **NEAR-MISS** |
| **MTP Accept Rate** | `>= 88.0%` | **`89.4%`** (`2.96 tok/cycle`) | **PASS** |
| **Pristine BF16 Base-Weight Fusion** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs, `0` NaN/Inf, `max_|delta|=0.004354`** (`131.8s`, `0` 8-bit drift) | **PASS** |
| **`oQe` Routed Experts Preserved** | `144/144` reused | **`144 / 144`** preserved bit-exact | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`tools_ready`: all `true`) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `No active sessions found on server.` (`Usage rate: 0.00/hr`, `3556.12` CU left) | **PASS** |
| **Workspace Hygiene** | `0` `__pycache__`/`.pyc` | **`0`** | **PASS** |
| **Default Model Protection** | Untouched until Chat 2 | `~/.omlx/model_settings.json` default untouched | **PASS** |

---

## 2. Training Receipts (`G4` 96GB Blackwell, `maple_v2_unified`)

- **Corpus (`data/maple_v2_unified/`):** `7,311` SFT train / `588` valid, `1,180` DivPO train / `140` valid.
  - **4-Tier Fail-Closed Gate (`15` frozen benchmarks):** `all_passed=True`, `0` `svelte.config.js`, `0` `$lib/`, `0` `tailwind` assistant leaks, `0` no-op DivPO pairs.
- **Stage 2A + 2B (`r=128, alpha=256, scale=2.0`, `divpo_lr=1.0e-6 -> 3e-7`, `nll_weight=0.35`):**
  - **Selected Winner (`raw ep1_0`, step `197`, ZERO soup dilution):**
    - **`composite_val_loss = 0.1668`** (`composite_ppl = 1.1815` — **ALL-TIME RECORD**)
    - **`delta_val_loss = +0.0111 <= +0.04` PASS**
    - **`valid_pref_acc = 97.86%`** (`valid_scaled_margin = +0.3761` — **ALL-TIME RECORD**)
    - **`100.0%` (`1.0`) valid pref accuracy** on all 5 targeted pools (`maple2_divpo_prefix_stack`, `maple2_divpo_pr_pass`, `maple2_divpo_pr_escalate`, `maple2_divpo_exact_patch`, `maple2_divpo_motion_compiler`).
  - **Remote → Local SHA-256:** **`6 / 6`** artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard

| Suite / Metric | `v1.3` (`r=64`) | `maple v1` (`r=128`) | **`maple v2` (`r=128`)** | `forge-27b-v1_1` | Gate Verdict |
|---|---:|---:|---:|---:|---|
| **`tool_smoke` / `tool3` / Truth** | `4/4` · `3/3` · `5/5` | `4/4` · `3/3` · `5/5` | **`4/4` · `3/3` · `5/5`** | `4/4` · `3/3` · — | **PASS** |
| **`eval_44` (`Holdout + Traps`)** | `23 / 44` | `20 / 44` | **`23 / 44`** (`10 + 13`, **TIED RECORD**) | `18 / 44` | **PASS** (`>= 20/44`) |
| **`sab_70` Blocker Catch TPR** | `100.0%` | `100.0%` | **`100.0%`** (`40/40`) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `55.0%` | `42.5%` | **`57.5%`** (**`+15.0%`, REAP RECORD**) | `60.0%` | **PASS** (`>= 55%`) |
| **`sab_70` Clean-PR FPR** | `65.0%` | `55.0%` | **`10.0%`** (**`-45.0%`, `18/20` PASS**) | `0.0%` | **FAIL** (`<= 5%`, 1 PR shy) |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | `33.3% / 20.0%` | **`100.0% / 50.0%`** (**REAP RECORD**) | `100.0% / 80.0%` | **FAIL** (`>= 85%` rec) |
| **`arena_briefs_20` Stack Lock** | `3 / 20` | `4 / 20` | **`4 / 20`** (`0` tailwind, `0` vitest, `0` `$app/stores`, `9` `svelte.config.js`, `10` `$lib/`) | — | **FAIL** |
| **`motion_20` Filmstrip Pass** | `0 / 20` | `2 / 20` | *Not graded (`motion_filmstrip_bench_20.jsonl` missing on disk)* | `1 / 20` | **MISSING BENCH** |

---

## 4. Exact Artifact SHA-256 Chain

| Artifact | SHA-256 |
|---|---|
| [MAPLE_V2_CORPUS_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/maple_v2_unified/MAPLE_V2_CORPUS_MANIFEST.json) | `5e0ef78556c7d24d93d769ff829e63e83c0a84cc932291396b8cff656034d6c6` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_maple_v2/REMOTE_SHA256SUMS.json) | `c95bdcb2c0f7158c1c074856dabb56ea028c33c0f10861d28e30493be55ecee2` |
| [PHASE2_SFT_MAPLE_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_maple_v2/PHASE2_SFT_MAPLE_METRICS.json) | `001e1791604a157c2c3a81572758e696eb0c1172647d69f4f6201d3cdddc1d38` |
| [PHASE2_DIVPO_MAPLE_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_maple_v2/PHASE2_DIVPO_MAPLE_METRICS.json) | `44c428ce5c90d81eff1a0fd1c05693ad7a6baf24e296325b0cc76c81b2341540` |
| [PHASE3_FORGE_MAPLE_MIGHTY_V2_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_MAPLE_MIGHTY_V2_EXPORT_RECEIPT.json) | `31ddf6281547b2d1b042aa33460b4ad4dbe4f82c043a67da358d0b5d11481d00` |
| [WAVE4_FORGE_MAPLE_MIGHTY_V2_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MAPLE_MIGHTY_V2_SYSTEMS_CERT.json) | `8011cbd6744fdbbd9c96dbc9301590efc8478ce5170b1d61555406c7c7ff44d9` |
| [eval44_live_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_maple_mighty_v2_eval/eval44_live_report.json) | `ef20d38672fc7c593156cb0281d781d6c472eef8207f93f3b65d4d3016938901` |
| [sab70_live_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_maple_mighty_v2_eval/sab70_live_report.json) | `964872d55afde82a2c33637c6a45c16a72a19448f647c64e1cf06fc6853791d4` |
| [arena20_hygiene_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_maple_mighty_v2_eval/arena20_hygiene_report.json) | `67a7f04c40fe08857c725a12bf52409fbc5542f9bc7e61025b8d9e3b352bde30` |
| [truth_probes_5_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_maple_mighty_v2_eval/truth_probes_5_report.json) | `bc3ae4806434b62c926d2f6fb547b2d3084fa3f1966a21e7842150426b81e791` |
