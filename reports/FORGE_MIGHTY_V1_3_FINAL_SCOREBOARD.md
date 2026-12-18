# `FORGE-MIGHTY` (`v1.3`) — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-12-01` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-mighty/` (oMLX ID: `forge-mighty`, `84` shards, `73.39 GiB` on disk)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-mighty` (`v1.3`) **shattered the all-time `eval_44` record (`23 / 44`: Holdout `10/22`, Traps `13/22`, `+3` vs `v1.2b`'s `20/44`, `+5` vs `forge-27b-v1_1`'s `18/44`)**, hit **`100.0%` `sab_70` Blocker Catch TPR** and **`55.0%` `sab_70` Patch-to-Green Pass@1** (clearing the `>= 55%` gate; `+7.5 pp` vs `v1.2b`), achieved **`105.9 tok/s` peak decode**, **`43.85 GB` live RAM**, **`91.31%` aggregate MTP**, **`4/4` `tool_smoke`**, **`3/3` `tool3`**, **`5/5` Behavioral Truth**, and eliminated `$app/stores` (`3 → 0`) and nearly eliminated `svelte.config.js` (`5 → 1`) on `arena_briefs_20`. However, per Fail-Closed Promotion Law, `sab_70` Clean-PR FPR (`65.0%` vs `<= 5%`), `sab_70` Escalation (`0% / 0%` vs `>= 85%`), `motion_20` (`0/20` vs `>= 3/20`), and `arena_briefs_20` (`3/20` vs `20/20`, `14` `$lib/` + `5` `vitest`) did not clear strict green. `~/.omlx/model_settings.json` default remains **untouched** pending Chat 2 (`forge-mighty/02-hostile-counter-audit.md`).

---

## 1. Systems, Speed, MTP & Export Receipts

| Gate | Requirement | `forge-mighty` (`v1.3`) Verbatim Measurement | Verdict |
|---|---|---|---|
| **Model Memory (`omlx.engine_pool`)** | `<= 45.0 GB` | **`actual: 43.85 GB`** (`local estimate: 45.77 GB`, `PLE mmap`) | **PASS** |
| **Peak Decode Speed (`server.log`)** | `>= 100.0 tok/s` | **`105.90 tok/s`** single-stream (`300 tok in 2.83s`, `96.4%` MTP, `3.70 tok/cycle`; `48.0 tok/s` median under `workers=2`) | **PASS** |
| **Aggregate MTP Accept (`320` live reqs)** | `>= 88.0%` | **`91.31%`** (`151,935 / 166,397`, `3.24 tok/cycle`) | **PASS** |
| **`oQe` Routed Experts Preserved** | `144/144` reused (`0` repeat) | **`144 / 144`** preserved bit-exact from `forge-flash-next-reap440-v1_2-oQh3` | **PASS** |
| **LoRA Delta-Fusion (`adapter_divpo_v1_3`)** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs (`744` tensors), `0` NaN/Inf, `max_|delta|=0.002724`** (`47.7s`) | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`omlx_reachable: true`, `forge-mighty` advertised) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `[colab] Session terminated.` / `[colab] No active sessions found on server.` | **PASS** |
| **Workspace Hygiene** | `0` `__pycache__`/`.pyc` | **`0`** | **PASS** |
| **Default Model Protection** | Untouched until Chat 2 | `~/.omlx/model_settings.json` untouched | **PASS** |

---

## 2. Clean-Source `v1.3` Corpus & Wave 2 Training Receipts (`G4` 96GB)

- **Corpus (`data/v1_3_unified/`):**
  - `sft_train_v1_3.jsonl`: **`5,991` rows** (`4,338` `v1_1_final_sft` + `933` `forge_design_27b_sft` + `240` `nov30_2026_stack_lock` + `20` `behavioral_truth_calibration` + `200` `v1_3_audit_pass_calibration` + `180` `v1_3_audit_escalate_calibration` + `80` live-verified `v1_3_verified_motion`)
  - `sft_valid_v1_3.jsonl`: **`494` rows** (`332 + 92 + 20 + 4 + 20 + 18 + 8`)
  - `divpo_train_v1_3.jsonl`: **`360` pairs** (`300` `v1_2b_divpo` + `60` upgraded `forge_design_27b_divpo`)
  - `divpo_valid_v1_3.jsonl`: **`55` pairs** (`45` `v1_2b_divpo` + `10` upgraded `forge_design_27b_divpo`)
  - **4-Tier Fail-Closed Gate (`15` frozen benchmarks, `exit 0`):** `0` Tier-1 prompt hits, `0` Tier-2 SHA-256 / dup hits, `0` Tier-3 synthetic 13-gram hits, **`0` assistant-turn legacy leaks** across 100% of all 4 splits (`$lib/`, `svelte.config.*`, `$app/stores`, `$app/environment`, `$env/*`, `vitest`, Tailwind, Lucide, React, `export let`, `$:`, Svelte-4 `on:*`), `0` free-text `escalation_reason`, `0` non-empty `patches` on `PASS`/`ESCALATE`, `88/88` live-verified motion rows (`sc=0`, `ox=0`, `rafs=0`), byte-identical rebuild verified (`diff -u` empty).
- **Stage 2A Fresh 1-Epoch Unified SFT (`G4` RTX PRO 6000 Blackwell `94.97 GiB`, `r=64, alpha=128, scale=2.0, use_rslora=False`, cosine `2e-5 → 2e-6`, `PagedAdamW8bit`, `4096` packed ctx, `99.75%` packing utilization):**
  - `558` optimizer steps, `median_step_s = 12.45s` (`<= 15s/step`), `peak_vram = 76.01 GiB`
  - Initial `composite_val_loss = 1.5861` → Final SFT `composite_val_loss = 0.2989` (strongest SFT val loss to date; beat `v1.2`'s `0.3273`)
- **Stage 2B NLL-Anchored DivPO (`beta=1.5, nll_weight=0.30, lr=3e-6 → 1e-6, 1.0 ep, 60 steps, length_norm=True`):**
  - **Selected Pareto Winner (`ep0_5`, step `30`):** `composite_val_loss = 0.3301` (`composite_ppl = 1.3910`), **`delta_val_loss = +0.0312 <= +0.04` PASS**, **`valid_pref_acc = 92.73% >= 90%` PASS**, **`valid_scaled_margin = +0.6520`**.
  - Raw `ep1_0` (step `60`): `delta_val_loss = +0.0446` (`> +0.04`), rejected by fail-closed Pareto gate.
  - **Remote → Local SHA-256:** **`6 / 6`** artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard (`v1.2` vs `v1.2b` vs `v1.3` vs `forge-27b-v1_1`)

| Suite / Metric | `v1.2` (`oQh3`) | `v1.2b` (`forge-mighty`) | **`v1.3` (`forge-mighty`)** | `forge-27b-v1_1` | Gate Verdict |
|---|---:|---:|---:|---:|---|
| **`tool_smoke`** | `4 / 4` | `4 / 4` | **`4 / 4`** (`100%`) | `4 / 4` | **PASS** |
| **`tool3` (parallel)** | `3 / 3` | `3 / 3` | **`3 / 3`** (`100%`) | `3 / 3` | **PASS** |
| **5-Probe Behavioral Truth** | `5 / 5` | `5 / 5` | **`5 / 5`** (`100%`) | — | **PASS** |
| **`eval_44` Holdout Pass** | `11 / 22` | `12 / 22` | **`10 / 22`** | `11 / 22` | — |
| **`eval_44` Traps Overall** | `8 / 22` | `8 / 22` | **`13 / 22`** (**`+5` ALL-TIME RECORD**) | `7 / 22` | **PASS** |
| **`eval_44` Total Pass** | `19 / 44` | `20 / 44` | **`23 / 44`** (**`+3` vs `v1.2b`, `+5` vs `v1.1`**) | `18 / 44` | **PASS** (`>= 20/44`) |
| **`sab_70` Blocker Catch TPR** | `100.0%` | `97.5%` | **`100.0%`** (`>= 97.5%`) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `52.5%` | `47.5%` | **`55.0%`** (`>= 55.0%`, `+7.5 pp` vs `v1.2b`) | `60.0%` | **PASS** |
| **`sab_70` Clean-PR FPR** | `65.0%` | `65.0%` | **`65.0%`** (target `<= 5%`) | `0.0%` | **FAIL** |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | `0.0% / 0.0%` | **`0.0% / 0.0%`** (target `>= 85%`) | `100.0% / 80.0%` | **FAIL** |
| **`motion_20` Filmstrip Pass** | `0 / 20` | `1 / 20` | **`0 / 20`** (`0` RAF/console/WebGL/CLS errs; missing-App cut `9 → 4`) | `1 / 20` | **FAIL** (`< 3/20`) |
| **`arena_briefs_20` Nov-30 Stack Lock** | `3 / 20` | `1 / 20` | **`3 / 20`** (`0` `$app/stores`, `1` `svelte.config.js`, `14` `$lib/`, `5` `vitest`, `0` Lucide/React/`any`) | — | **FAIL** (`< 20/20`) |

---

## 4. Exact Artifact SHA-256 Chain (For Chat 2 Hostile Counter-Audit)

| Artifact | SHA-256 |
|---|---|
| [V1_3_CORPUS_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/v1_3_unified/V1_3_CORPUS_MANIFEST.json) | `798a15a1b57935b3b0024bfa1351ed328075159e613b07d41a95bc6e72911a6d` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_3/REMOTE_SHA256SUMS.json) | `481264077bc95a6ebd347621f55fa130ac6142e8fcdab2792f7359ee9a8c1779` |
| [PHASE2_SFT_V1_3_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_3/PHASE2_SFT_V1_3_METRICS.json) | `56ad338ff1b21a6511c158f8c6f74e66b73a9b9f6de433bcdea476bb7455f486` |
| [PHASE2_DIVPO_V1_3_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_3/PHASE2_DIVPO_V1_3_METRICS.json) | `1ae143145a4be3e47f61c29d935d0e19b52bca21a8809b6350de807b1858df76` |
| [PHASE3_FORGE_MIGHTY_V1_3_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_MIGHTY_V1_3_EXPORT_RECEIPT.json) | `5554bde177981eb90938baf561d8b5d58f68d24c57a5d99681416a5856c3708d` |
| [WAVE4_FORGE_MIGHTY_V1_3_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MIGHTY_V1_3_SYSTEMS_CERT.json) | `9ffa922d1b0cfd5cb2968bb121194df6a5beb55eca68f4af8c4b56e2eba4d364` |
| [WAVE4_FORGE_MIGHTY_V1_3_HEAD_TO_HEAD.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MIGHTY_V1_3_HEAD_TO_HEAD.json) | `be6d1baf6bf828b9847cda9a112b8c67d334187e4b9758842687f16819d3d008` |
| [truth_probes_5_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_mighty_v1_3_eval/truth_probes_5_report.json) | `90adb2ce586c0d0a7fd6a02f129ee5e0a65d9fd3de4475d8aad5b8a2ef5554e1` |
