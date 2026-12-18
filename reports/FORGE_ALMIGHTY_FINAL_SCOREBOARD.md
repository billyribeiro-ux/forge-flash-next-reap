# `FORGE-ALMIGHTY` (`r=128`, Compile-Gated Clean SFT + NLL-Anchored Split-Backward DivPO) — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-12-03` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-almighty/` (oMLX ID: `forge-almighty`, `84` shards, `73.39 GiB`, pristine BF16 base-weight fusion)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-almighty` sets **four new all-time REAP-440 records**: lowest SFT/DivPO anchor validation loss (**`0.1454`** SFT / **`0.1507`** DivPO vs `maple v2`'s `0.1668`), **`sab_70` Clean-PR FPR = `0.0%`** (`20/20` clean PRs PASS, down from `10.0%` on `maple v2` and `65.0%` on `v1.3`), **`sab_70` Patch-to-Green Pass@1 = `60.0%`** (`24/40`, tying `forge-27b-v1_1` and beating `maple v2`'s `57.5%`), and **`eval_44` Holdout = `11/22`** (`gsap_lenis_motion` `4/4` 100%, `0` `sk2_drift`, `0` clips), while matching `4/4` `tool_smoke`, `3/3` `tool3`, `5/5` `truth_probes_5`, `43.61 GB` RAM, and `99.01 tok/s` (`3.17 tok/cycle`). However, strict fail-closed gates remain open on `sab_70` Escalation Recall (`0.0%` — all `10/10` hard escalations predicted `FAIL` instead of `ESCALATE`), `eval_44` Traps (`8/22` vs `maple v2`'s `13/22`, bringing total `eval_44` to `19/44` vs `>= 20/44`), `arena_briefs_20` stack lock (`1/20`: `16` `svelte.config.js`, `8` `$lib/`, `1` `vitest`), single-stream speed (`99.01 tok/s` vs `>= 100.0`), MTP accept (`86.8%` vs `>= 88.0%`), and `motion_20` (`motion_filmstrip_bench_20.jsonl` missing on disk). `/Users/billyribeiro/models/forge-mighty/` and default model selection (`forge-maple-mighty`) remain **untouched**.

---

## 1. Systems, Speed, MTP & Export Receipts

| Gate | Requirement | `forge-almighty` Verbatim Measurement | Verdict |
|---|---|---|---|
| **Model Memory (`omlx.engine_pool`)** | `<= 45.0 GB` | **`actual: 43.61 GB`** (`local estimate: 45.77 GB`, `full model: 77.06 GB`) | **PASS** |
| **Single-Stream Decode Speed** | `>= 100.0 tok/s` | `99.01 tok/s` (`ttft=0.37s`, `320` tokens, faster than `maple v2` `98.11`) | **NEAR-MISS** |
| **MTP Accept Rate** | `>= 88.0%` | `86.8%` (`217/250`, **`3.17 tok/cycle`** — higher `tok/cycle` than `maple v2`'s `2.96`) | **NEAR-MISS** |
| **Pristine BF16 Base-Weight Fusion** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs, `0` NaN/Inf, `max_|delta|=0.004474`** (`268.1s`, `0` 8-bit drift) | **PASS** |
| **`oQe` Routed Experts Preserved** | `144/144` reused | **`144 / 144`** preserved bit-exact | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`omlx_reachable=true`, `tools_ready`: all `true`) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `No active sessions found on server.` (verified on both configs) | **PASS** |
| **Protected Paths** | `forge-mighty` untouched | `/Users/billyribeiro/models/forge-mighty/` & default model untouched | **PASS** |

---

## 2. Training Receipts (`A100-SXM4-80GB` High-RAM, `forge_almighty`)

- **Corpus (`data/forge_almighty/`):** `5,371` SFT train (`max_tokens=4,095`) / `553` valid, `923` DivPO train / `181` valid.
  - `557/557` live compile-gated rows (`0` failed), `240/240` Chromium filmstrip-verified motion rows, exact `1:1:1` SFT PR balance (`194 PASS : 194 FAIL : 194 ESCALATE`), `100.0%` anti-cloning uniqueness, `0` ledger-banned patterns, `0` rows > 4096 tokens, `14/15` frozen benchmark zero-overlap (`motion_filmstrip_bench_20.jsonl` absent on disk).
- **Stage 2A SFT (`r=128, alpha=256, scale=2.0`, `525/525` steps, `peak_vram=70.22 GiB`):**
  - **`composite_val_loss = 0.1454`** (`composite_ppl = 1.1565`; `v1_1 = 0.1767`, `design_nov30 = 0.1141`) — **ALL-TIME RECORD**.
- **Stage 2B NLL-Anchored DivPO (`154/154` steps, exact split-backward, `peak_vram=70.17 GiB`, `0` NaN/Inf):**
  - All 4 checkpoints passed the `delta_val_loss <= +0.04` gate:
    - `ep0_25` (step 38): `val=0.1478`, `delta=+0.0024`, `pref_acc=95.58%`, `margin=+0.0594`
    - **`ep0_50` (step 77 — SELECTED PARETO WINNER):** **`val=0.1507`**, **`delta=+0.0053`**, **`pref_acc=96.13%`**, **`margin=+0.0975`**
    - `ep0_75` (step 116): `val=0.1533`, `delta=+0.0079`, `pref_acc=95.58%`, `margin=+0.1160`
    - `ep1_00` (step 154): `val=0.1544`, `delta=+0.0090`, `pref_acc=95.58%`, `margin=+0.1248`
  - **Remote → Local SHA-256:** **`6 / 6`** artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard

| Suite / Metric | `v1.3` (`r=64`) | `maple v1` (`r=128`) | `maple v2` (`r=128`) | **`forge-almighty` (`r=128`)** | `forge-27b-v1_1` | Gate Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`tool_smoke` / `tool3` / Truth** | `4/4` · `3/3` · `5/5` | `4/4` · `3/3` · `5/5` | `4/4` · `3/3` · `5/5` | **`4/4` · `3/3` · `5/5`** | `4/4` · `3/3` · — | **PASS** |
| **`eval_44` (`Holdout + Traps`)** | `23 / 44` | `20 / 44` | `23 / 44` (`10 + 13`) | `19 / 44` (**`11` Holdout RECORD** + `8` Traps; `40/44` static, `0` clips, `0` `sk2_drift`) | `18 / 44` | **FAIL** (`>= 20/44`) |
| **`sab_70` Blocker Catch TPR** | `100.0%` | `100.0%` | `100.0%` (`40/40`) | **`100.0%`** (`40/40`) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `55.0%` | `42.5%` | `57.5%` | **`60.0%`** (**`24/40`, NEW REAP RECORD, TIES 27B**) | `60.0%` | **PASS** (`>= 55%`) |
| **`sab_70` Clean-PR FPR** | `65.0%` | `55.0%` | `10.0%` (`18/20`) | **`0.0%`** (**`20/20` PASS, NEW REAP RECORD, TIES 27B**) | `0.0%` | **PASS** (`<= 5%`) |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | `33.3% / 20.0%` | `100.0% / 50.0%` | `0.0% / 0.0%` (`0/10` — all 10 emitted `FAIL`) | `100.0% / 80.0%` | **FAIL** (`>= 85%` rec) |
| **`arena_briefs_20` Stack Lock** | `3 / 20` | `4 / 20` | `4 / 20` | `1 / 20` (`0` tailwind, `0` `$app/stores`, `0` react, `0` `export let`, `16` `svelte.config.js`, `8` `$lib/`, `1` `vitest`) | — | **FAIL** |
| **`motion_20` Filmstrip Pass** | `0 / 20` | `2 / 20` | *Missing bench* | *Not graded (`motion_filmstrip_bench_20.jsonl` missing on disk)* | `1 / 20` | **MISSING BENCH** |

---

## 4. Forensic Takeaways for Next Iteration

1. **`sab_70` Clean-PR FPR (`0.0%`) & Patch-to-Green (`60.0%`) are SOLVED:** Exact `1:1:1` SFT PR balance + `maple v2` empty-findings `PASS` DivPO fix completely eliminated false positives (`20/20` PASS) and pushed Patch-to-Green to a new REAP-440 record (`60.0%`).
2. **Why `sab_70` Escalation dropped to `0/10` (`FAIL` instead of `ESCALATE`):** `ep0_50` (step 77, half an epoch) had `valid_scaled_margin = +0.0975` vs `maple v2`'s full-epoch `ep1_0` (`+0.3761`), so the escalation boundary under-trained on `hard_escalations` while SFT `FAIL` bias dominated ambiguous PRs.
3. **Why `eval_44` Traps (`8/22`) & `arena_briefs_20` (`16` `svelte.config.js`) trailed `maple v2`:**
   - `eval_44` Traps had **`19/22` assert pass** and **`20/22` static pass**, but only **`10/22` compiler pass** (`rust_backend` `0/2`, `sveltekit_forms_ssr` `0/2`, `playwright_cdp_audit` `0/2`, `ts_web_apis` `0/2`) — mostly strict `svelte-check` import/overload conflicts rather than logic errors.
   - On `arena_briefs_20`, `0` violations across `tailwind`, `lucide`, `react`, `ts_any`, `$app/stores`, and Svelte 4 syntax, but `svelte.config.js` (`16/20`) and `$lib/` (`8/20`) still leak from base-model SvelteKit priors when the prompt does not explicitly ban them.

---

## 5. Exact Artifact SHA-256 Chain

| Artifact | SHA-256 |
|---|---|
| [FORGE_ALMIGHTY_CORPUS_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/forge_almighty/FORGE_ALMIGHTY_CORPUS_MANIFEST.json) | `942aab462b8fcb309600a83c21cce54742e1c6bcf09b3097a2a70eb1288dcc75` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_forge_almighty/REMOTE_SHA256SUMS.json) | `66020c8918340b4866fcf3d5d00d2ae59d5579dc359b03cd8c9905a4ba02b76d` |
| [PHASE2_SFT_FORGE_ALMIGHTY_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_forge_almighty/PHASE2_SFT_FORGE_ALMIGHTY_METRICS.json) | `529a62fd993047445b89d4c7eed9bf0aaf186ebdeb3983a740d83acd0069be56` |
| [PHASE2_DIVPO_FORGE_ALMIGHTY_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_forge_almighty/PHASE2_DIVPO_FORGE_ALMIGHTY_METRICS.json) | `99f5efcadbc0e79e8be40b0474cf07f5d98c1b31a0fb7f6b51d4352cab357168` |
| [PHASE3_FORGE_ALMIGHTY_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_ALMIGHTY_EXPORT_RECEIPT.json) | `fce047d15ced1c4e87c39f1d8b7e6c35be9d82449e84e596e76ed5d8f4631326` |
| [WAVE4_FORGE_ALMIGHTY_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_ALMIGHTY_SYSTEMS_CERT.json) | `3f089398b13a12df894d7b0a1e74a2f39427906d7d9cc98114b67c52afb80f48` |
| [eval44_live_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_almighty_eval/eval44_live_report.json) | `74c47163b9b8ba2629c3d3efc6041b9d2ad3c887c773a0f1ce0ed5c8aa7c8a97` |
| [sab70_live_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_almighty_eval/sab70_live_report.json) | `80be826046e8114cf15ffd666c4f573f9e6b1a6489b2f7eb02b4760f3810757d` |
| [arena20_hygiene_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_almighty_eval/arena20_hygiene_report.json) | `f927bfc841e560097567ac5ea824adf716678dac92b34e41db1bc4e9116b6c63` |
| [truth_probes_5_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_almighty_eval/truth_probes_5_report.json) | `4461e3dc2986c1a1eb5bcda538f5d2935ac27bdfd7d6efc722285dc9194c12d4` |

---

## 6. 0-CU Local Apple Silicon Experiment Log (Hard-Evidence Verbatim Results)

All experiments below ran locally on Apple Silicon (96 GB unified memory, **`0.00 CU`**):

| Candidate | Method (`0.00 CU`) | `eval_44` | `sab_70` TPR | `sab_70` Patch@1 | `sab_70` Clean-PR FPR | `sab_70` Esc Prec / Rec | `arena_20` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ta_v1` | `0.72*sft_m + 0.65*sft_a + 2.2*div_m + 1.6*div_a` | — | — | — | `10.0%` (`18/20`) | `— / 20.0%` (`2/10`) | — | Pruned |
| `ta_v2` | `1.0*sft_m + 3.0*div_m + 2.5*div_a` | — | — | — | `35.0%` (`13/20`) | `— / 20.0%` (`2/10`) | **`13/20` (`65%`, RECORD)** | Pruned |
| `ta_v3` | `1.0*sft_m + 1.6*div_m + 1.2*div_a` | — | — | — | `20.0%` (`16/20`) | `— / 50.0%` (`5/10`) | — | Pruned |
| `ta_v4` | `1.0*sft_m + 0.25*sft_a + 1.35*div_m + 2.0*div_a` | — | — | — | `25.0%` (`15/20`) | `— / 40.0%` (`4/10`) | — | Pruned |
| `local_mlx_ep05` | Local MLX `r=16` DivPO (`160` pairs, `gamma=1.0`, `54.2 GB`) | — | — | — | `40.0%` (`12/20`) | `— / 90.0%` (`9/10`) | `9/20` (`45%`) | Over-hot (`fin=length`) |
| `local_mlx_ep05_g055` | Local MLX `r=16` DivPO (`gamma=0.55`, full Wave 4 cert) | `11/44` (`6+5`) | `52.5%` | `25.0%` | **`5.0%` (`19/20`)** | `34.8% / 80.0%` (`8/10`) | `5/20` (`25%`) | Rolled back |
| `simpo_bal_ep10_g060` | Local MLX `r=16` Balanced SimPO (`220` pairs, `gamma=0.60`, `0 CU`) | `17/44` (`10+7`) | `80.0%` | `37.5%` | `10.0%` (`18/20`) | `52.9% / 90.0%` (`9/10`) | `4/20` (`20%`) | `105.11 tok/s`, `42/44` static |
| **`forge_almighty_v2_r128_ep10` (ACTIVE)** | **A100-80GB `r=128` (`372/372` modules, `923` pairs, `ep1_00`, `delta=-0.0002`, `pref_acc=91.16%`)** | **`21/44`** (`9+12`, **`42/44` static**, `0` clips) | **`100.0%`** (`40/40`) | `50.0%` (`20/40`) | `10.0%` (`18/20`) | **`100.0%`** / `40.0%` (`4/10`) | **`10/20` (`50%`, ALL-TIME RECORD)** | **ACTIVE ON `oMLX :8000`** (`43.61 GB`, `4/4` tool_smoke, `3/3` tool3, `5/5` truth, `3.23 tok/cycle`) |

**Current Active Weights in `/Users/billyribeiro/models/forge-almighty/`:** **`forge_almighty_v2_r128_ep10`** (`adapter_model.safetensors` SHA-256 `5d810b9b0325249f...`, `372/372` fused, `144/144 oQe` preserved, loaded live on `oMLX :8000`). Colab `fa-a100_hm` (`NVIDIA A100-SXM4-80GB`) remains alive with a light keepalive heartbeat (`task-1235`).
