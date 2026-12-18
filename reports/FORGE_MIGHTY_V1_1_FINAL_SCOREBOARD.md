# `FORGE-MIGHTY` (`v1.1`, `r=128`) — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-12-02` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-mighty/` (oMLX ID: `forge-mighty`, `84` shards, `73.39 GiB` on disk)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-mighty` (`v1.1`, `r=128`) delivered **major breakthroughs on all 3 previously failing surfaces**: **`motion_20` jumped `0/20 → 3/20` (CLEARING the `>= 3/20` gate, `3×` `forge-27b-v1_1`, `0` missing `src/App.svelte`, `0` RAF/console/WebGL/CLS errors)**, **`eval_44` cleared `21/44` (`All44Static = 43/44` ALL-TIME RECORD)**, **`sab_70` Clean-PR FPR dropped `-25.0 pp` (`65.0% → 40.0%`)**, **`sab_70` Escalation broke above `0%` (`12.5% / 10.0%`)**, **`arena_briefs_20` cut `$lib/` leaks by `57%` (`14 → 6`) and `vitest` by `60%` (`5 → 2`) with `0` `$app/stores`/Tailwind/Lucide/React/`any`**, and passed **100%** of Systems (`44.13 GB` RAM, `105.12 tok/s` peak, `90.89%` MTP), Tools (`tool_smoke 4/4`, `tool3 3/3`), and Behavioral Truth (`5/5`). Per Fail-Closed Promotion Law, `~/.omlx/model_settings.json` default remains **untouched** pending Chat 2 (`forge-mighty/02-hostile-counter-audit.md`).

---

## 1. Systems, Speed, MTP & Export Receipts

| Gate | Requirement | `forge-mighty` (`v1.1`, `r=128`) Verbatim Measurement | Verdict |
|---|---|---|---|
| **Model Memory (`omlx.engine_pool`)** | `<= 45.0 GB` | **`actual: 44.13 GB`** (`local estimate: 45.77 GB`, `PLE mmap`) | **PASS** |
| **Peak Decode Speed (`certify_live_omlx` / `server.log`)** | `>= 100.0 tok/s` | **`105.12 tok/s`** single-stream (`53.0 tok/s` median under `workers=2`) | **PASS** |
| **Aggregate MTP Accept (`314` live reqs)** | `>= 88.0%` | **`90.89%`** (`144,548 / 159,028`, `3.14 tok/cycle`) | **PASS** |
| **`oQe` Routed Experts Preserved** | `144/144` reused (`0` repeat) | **`144 / 144`** preserved bit-exact | **PASS** |
| **LoRA Delta-Fusion (`adapter_divpo_v1_1`, `r=128`)** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs (`744` tensors), `0` NaN/Inf, `max_|delta|=0.002999`** (`41.8s`) | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`omlx_reachable: true`, `forge-mighty` advertised) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `[colab] Session terminated.` / `[colab] No active sessions found on server.` | **PASS** |
| **Workspace Hygiene** | `0` `__pycache__`/`.pyc` | **`0`** | **PASS** |
| **Default Model Protection** | Untouched until Chat 2 | `~/.omlx/model_settings.json` untouched | **PASS** |

---

## 2. Clean-Source `v1.1` (`r=128`) Corpus & Wave 2 Training Receipts (`G4` 96GB)

- **Corpus (`data/v1_1_unified/`):**
  - `sft_train_v1_1.jsonl`: **`6,390` rows** (`4,122` `v1_1_final_sft` [FAIL audits downsampled `516 → 300`], `933` `forge_design_27b_sft`, `240` `nov30_2026_stack_lock`, `20` `behavioral_truth_calibration`, `300` `v1_1_generic_stack_lock`, `300` `v1_1_multifile_audit_pass`, `255` `v1_1_multifile_audit_escalate`, `220` live-verified `v1_1_verified_motion`)
  - `sft_valid_v1_1.jsonl`: **`555` rows**
  - `divpo_train_v1_1.jsonl`: **`560` pairs** | `divpo_valid_v1_1.jsonl`: **`85` pairs**
  - **4-Tier Fail-Closed Gate (`15` frozen benchmarks, `exit 0`):** `0` Tier-1 prompt hits, `0` Tier-2 SHA-256/dup hits, `0` Tier-3 synthetic 13-gram hits, **`0` assistant-turn legacy leaks** across 100% of all 4 splits, `240/240` live-verified motion rows (`sc=0`, `ox=0`, `rafs=0`), byte-identical rebuild verified.
- **Stage 2A Fresh 1-Epoch Unified SFT (`G4` RTX PRO 6000 Blackwell `94.97 GiB`, `r=128, alpha=256, scale=2.0, use_rslora=False`, `267.8M` trainable params, cosine `2e-5 → 2e-6`, `PagedAdamW8bit`, `4096` packed ctx, `99.73%` packing utilization):**
  - `590` optimizer steps, `median_step_s = 12.45s`, `peak_vram = 76.54 GiB`
  - Initial `composite_val_loss = 1.2382` → Final SFT **`composite_val_loss = 0.2319`** (`composite_ppl = 1.2610` — **ALL-TIME LOW SFT VAL LOSS**)
- **Stage 2B NLL-Anchored DivPO (`beta=1.8, nll_weight=0.25, lr=3e-6 → 1e-6, 1.0 ep, 94 steps, length_norm=True`):**
  - **Selected Pareto Winner (`soup_ep0_5_a050`, `0.50 * ep0_5 + 0.50 * sft`):** **`composite_val_loss = 0.2558`** (`composite_ppl = 1.2915`), **`delta_val_loss = +0.0239 <= +0.04` PASS**, **`valid_pref_acc = 96.47%` (`82/85` pairs) PASS**, `valid_scaled_margin = +0.6373`.
  - **Remote → Local SHA-256:** **`6 / 6`** artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard (`v1.2b` vs `v1.3` vs `v1.1 (r=128)` vs `forge-27b-v1_1`)

| Suite / Metric | `v1.2b` | `v1.3` (`r=64`) | **`v1.1` (`r=128`)** | `forge-27b-v1_1` | Gate Verdict |
|---|---:|---:|---:|---:|---|
| **`tool_smoke`** | `4 / 4` | `4 / 4` | **`4 / 4`** (`100%`) | `4 / 4` | **PASS** |
| **`tool3` (parallel)** | `3 / 3` | `3 / 3` | **`3 / 3`** (`100%`) | `3 / 3` | **PASS** |
| **5-Probe Behavioral Truth** | `5 / 5` | `5 / 5` | **`5 / 5`** (`100%`) | — | **PASS** |
| **`eval_44` Total (`Holdout + Traps`)** | `20 / 44` | `23 / 44` | **`21 / 44`** (`11 + 10`, **`43/44` Static RECORD**) | `18 / 44` | **PASS** (`>= 20/44`) |
| **`motion_20` Filmstrip Pass** | `1 / 20` | `0 / 20` | **`3 / 20`** (**`3×` `v1.1` baseline, `0` RAF/CLS errs**) | `1 / 20` | **PASS** (`>= 3/20`) |
| **`sab_70` Blocker Catch TPR** | `97.5%` | `100.0%` | **`97.5%`** (`>= 97.5%`) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `47.5%` | `55.0%` | **`45.0%`** (target `>= 55%`) | `60.0%` | **FAIL** |
| **`sab_70` Clean-PR FPR** | `65.0%` | `65.0%` | **`40.0%`** (`-25.0 pp` drop; target `<= 5%`) | `0.0%` | **FAIL** |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | `0.0% / 0.0%` | **`12.5% / 10.0%`** (target `>= 85%`) | `100.0% / 80.0%` | **FAIL** |
| **`arena_briefs_20` Nov-30 Stack Lock** | `1 / 20` | `3 / 20` | **`3 / 20`** (`$lib/` cut `14 → 6`, `vitest` `5 → 2`, `0` `$app/stores`/Tailwind/Lucide/React/`any`) | — | **FAIL** |

---

## 4. Exact Artifact SHA-256 Chain (For Chat 2 Hostile Counter-Audit)

| Artifact | SHA-256 |
|---|---|
| [V1_1_CORPUS_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/v1_1_unified/V1_1_CORPUS_MANIFEST.json) | `3fcd2577a29703449dcc9e8552db1b7a7641aa5ddffe19902c00a7dab7041f47` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_1/REMOTE_SHA256SUMS.json) | `c2758fb7cf2b3bd898cc16dad1ffc3768813502f47fcb46d794e3cd38cd6af29` |
| [PHASE2_SFT_V1_3_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_1/PHASE2_SFT_V1_3_METRICS.json) | `7a59f63807d2c6d6c6def03192c41bcd71709469c55e9ac436af57c91fd4a130` |
| [PHASE2_DIVPO_V1_3_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_1/PHASE2_DIVPO_V1_3_METRICS.json) | `9c755b5bc8d8344e75b7e17355420fb46bae1e25d74789a2194015156bdeb673` |
| [PHASE3_FORGE_MIGHTY_V1_1_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_MIGHTY_V1_1_EXPORT_RECEIPT.json) | `4e855a5258aaf65a0b74eda0c7091075b885576da29e686593e0987621caf5fe` |
| [WAVE4_FORGE_MIGHTY_V1_1_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MIGHTY_V1_1_SYSTEMS_CERT.json) | `69f0f202d7bb0be72a85743aa55c8721c94c7928a8fa9cbb112ab3d931f8b237` |
| [WAVE4_FORGE_MIGHTY_V1_1_HEAD_TO_HEAD.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MIGHTY_V1_1_HEAD_TO_HEAD.json) | `dae63cfb9818ececb489294db0310c36e9b692fd87cc36ac4e88547c3cb559aa` |
| [truth_probes_5_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_mighty_v1_1_eval/truth_probes_5_report.json) | `e4c281b10eef7bb664b30dc9435c1610cea158e647edc957931e5e3d04990872` |
