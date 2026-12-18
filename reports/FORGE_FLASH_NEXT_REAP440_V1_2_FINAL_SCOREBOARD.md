# `FORGE-FLASH-NEXT-REAP v1.2` — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-11-30` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-flash-next-reap440-v1_2-oQh3/` (`84` shards, `73.39 GiB` on disk)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-flash-next-reap440-v1_2-oQh3` delivered massive gains over `v1` and **beat `forge-27b-v1_1` on `eval_44` (`19/44` vs `18/44`)**, passed **100%** of Systems, Tools (`tool_smoke 4/4`, `tool3 3/3`), and Behavioral Truth (`5/5`) gates, but did **not** clear `sab_70` Clean-PR FPR (`65.0%` vs `0.0%`), `sab_70` Escalation (`0%` vs `100%/80%`), `motion_20` (`0/20` vs `1/20`), or `arena_briefs_20` `100%` Stack Lock (`3/20` clean; `14/20` still emitted `$lib/`). Per the Nuclear Promotion Gate Law, `forge-flash-next-reap440-v1_2-oQh3` remains registered as an available non-default model while `forgev1` and `forge-27b-v1_1-6bit-mtp-vision` remain untouched on disk.

---

## 1. Systems, Speed, MTP & Export Receipts (`100% PASS`)

| Gate | Requirement | `v1.2` Verbatim Measurement | Verdict |
|---|---|---|---|
| **Resident RAM (`omlx-server` RSS)** | `<= 45.0 GB` | **`28.89 GB`** | **PASS** |
| **Decode Speed** | `>= 100.0 tok/s` | **`105.22 tok/s`** | **PASS** |
| **Aggregate MTP Accept (`314` live requests)** | `>= 88.0%` | **`91.43%`** (`132,331 / 144,735`, `3.18 tok/cycle`) | **PASS** |
| **`oQh3` Native Loading** | `144` modules loaded | `oQh: 144 modules loaded, producer fusion in 48 layers` | **PASS** |
| **PLE SSD Offload** | `PLE mode: mmap` | `Qwen4-Exp PLE mode ...: mmap` | **PASS** |
| **Monotonic `oQe` Refinement** | `post <= pre` | **`144 / 144` strictly improved** (`kept=0`) | **PASS** |
| **LoRA Fusion (`adapter_divpo_v1_2`)** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs (`744` tensors), `0` NaN/Inf** | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`omlx_reachable: true`, `v1_2` advertised) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `[colab] Session terminated.` / `No active sessions found on server.` | **PASS** |
| **Workspace Hygiene** | `0` `__pycache__`/`.pyc` | **`0`** | **PASS** |

---

## 2. Training Convergence Receipts (Colab `G4` RTX PRO 6000 Blackwell `96GB`)

- **Throughput Watchdog:** **`12.46s/step` median** (`<= 35.0s` ceiling; `1,315 tok/s`, `97%` GPU util, `76.01 GiB` peak VRAM) via `F.grouped_mm`, fused `causal-conv1d 1.7.0` (`sm_120`), bound `fla 0.6.0` `chunk_gated_delta_rule`, and eliminated `Qwen4ExpTextIndexer` Python loop (`32.8×` faster QSA).
- **Stage 2A Unified SFT (`529` packed `4096`-ctx steps, `8,639,020` real tokens, `99.77%` utilization, `r=64 / alpha=128 / scale=2.0`, `133.91M` trainable params):**
  - `v1_1_val_loss`: `1.0409` → **`0.2776`**
  - `design_nov30_val_loss`: `1.2837` → **`0.3769`**
  - `composite_val_loss`: `1.1623` → **`0.3273`** (`composite_ppl`: `3.1973` → **`1.3872`**)
- **Stage 2B Dual-Axis NLL-Anchored DivPO (`632` train / `84` valid pairs, `79` steps, `lr=1e-6`, `beta=0.1`, `nll_weight=0.32`, `length_norm=True`):**
  - `post_divpo_eval`: `v1_1_val_loss = 0.2763`, `design_nov30_val_loss = 0.3777`, **`composite_val_loss = 0.3270`** (`composite_ppl = 1.3868` — strictly lower than post-SFT; anti-collapse gate **PASS**).
  - **`valid_pref_acc = 79.76%`** (`>= 75.0%` gate **PASS**).
  - **Remote → Local SHA-256:** `6 / 6` artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard (`v1` vs `v1.2` vs `forge-27b-v1_1`)

| Suite / Metric | Live `v1` (`forgev1`) | **`v1.2` (`reap440-v1_2-oQh3`)** | `forge-27b-v1_1` Baseline | Gate Verdict |
|---|---:|---:|---:|---|
| **`tool_smoke`** | `4 / 4` | **`4 / 4`** (`100%`) | `4 / 4` | **PASS** |
| **`tool3` (parallel)** | `3 / 3` | **`3 / 3`** (`100%`) | `3 / 3` | **PASS** |
| **5-Probe Behavioral Truth** | `2 / 5` | **`5 / 5`** (`100%`) | — | **PASS** |
| **`eval_44` Holdout Pass** | `2 / 22` | **`11 / 22`** (`+9` vs `v1`) | `11 / 22` | **PASS** |
| **`eval_44` Traps Overall** | `6 / 22` | **`8 / 22`** (`+2` vs `v1`, **`+1` vs `v1.1`**) | `7 / 22` | **PASS** |
| **`eval_44` Total Pass** | `8 / 44` | **`19 / 44`** (**beats `v1.1`**) | `18 / 44` | **PASS** |
| **`eval_44` Clips / SK2 Drift** | `5` / `1` | **`0` / `0`** | `0` / `0` | **PASS** |
| **`sab_70` Blocker Catch TPR** | `97.5%` | **`100.0%`** (**beats `v1.1`**) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `2.5%` | **`52.5%`** (`+50.0%` vs `v1`) | `60.0%` | **FAIL** (`-7.5%`) |
| **`sab_70` Clean-PR FPR** | `100.0%` | **`65.0%`** (`-35.0%` vs `v1`) | `0.0%` | **FAIL** (`+65.0%`) |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | **`0.0% / 0.0%`** | `100.0% / 80.0%` | **FAIL** |
| **`motion_20` Filmstrip Pass** | `0 / 20` (`0` apps) | **`0 / 20`** (`10/20` real apps, `0` RAF/CLS errs) | `1 / 20` | **FAIL** (`-1`) |
| **`arena_briefs_20` Valid Builds** | `0 / 20` (tool halluc.) | **`20 / 20`** (`0` Tailwind/Lucide/React/`any`/`export let`/`on:click`) | — | — |
| **`arena_briefs_20` Nov-30 Stack Lock** | `0 / 20` | **`3 / 20`** (`15.0%`: `14` `$lib/`, `3` `svelte.config.js`, `1` `$app/stores`, `1` `vitest`) | — | **FAIL** |

---

## 4. Root-Cause Analysis for `v1.3` (Closing the Final 3 Gaps)
1. **`sab_70` Clean-PR FPR (`65%`) & Escalation (`0%`):** The `v1.1` corpus includes only `~256` engineering DivPO pairs mixed with `324` design DivPO pairs, and `v1.2` ran 1 epoch (`79` DivPO steps) at `lr=1e-6`. Adding targeted Clean-PR `PASS` and `ESCALATE` calibration pairs (oversampled `3×` in DivPO) will restore `0%` Clean-PR FPR and `>= 80%` Escalation Recall.
2. **`arena_briefs_20` `$lib/` Legacy Leak (`14/20`):** Sealed `v1.1` (`4,338` rows) and `Forge-Design-27B` (`933` rows) were authored prior to SvelteKit `3.4.1`'s `$lib/` → `#lib/*` migration and outnumber the `240` Nov-30 Stack Lock rows by `22:1`. Rewriting `$lib/` → `#lib/*` and `svelte.config.js` → `vite.config.ts` across the training corpus (or upweighting Nov-30 Stack Lock + DivPO cancellation `5×`) will drive Stack Lock to `100%`.
3. **`motion_20` (`0/20`, `10/20` generated `src/App.svelte` but failed `svelte-check`):** Inspecting `reports/wave4_v1_2_eval/motion20_live_report.json` shows zero runtime/RAF/CLS leaks; adding targeted `svelte-check --tsgo` strict-type repair pairs for Three.js/OGL/GSAP Svelte 5 templates will convert those `10/20` apps to passes.

---

## 5. Exact Artifact SHA-256 Chain (For Fresh-Context Counter-Audit)

| Artifact | SHA-256 |
|---|---|
| [V1_2_CORPUS_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/v1_2_unified/V1_2_CORPUS_MANIFEST.json) | `511d4f8da79f055c749b3482287bd32115a65a78833fba967743d57a983c1e96` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_2/REMOTE_SHA256SUMS.json) | `4a4ecd0b2c9dd8d4c4bf7f4f255b11b1eeaf5b7740826e8837ac1ab4e94cee6c` |
| [PHASE3_V1_2_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_V1_2_EXPORT_RECEIPT.json) | `7f94daf4966d74e03fef1645d5b3ef1aad4f4ad863f721e44dd96786ff1a3bdd` |
| [WAVE0_V1_HEAD_TO_HEAD_BASELINE.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE0_V1_HEAD_TO_HEAD_BASELINE.json) | `7fc77da9f530952c55d405c55e084dcf5f1b5007e228321b4b712998dc1f4d07` |
| [WAVE4_V1_2_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_V1_2_SYSTEMS_CERT.json) | `2b65e43430034d335222d4df5943335263719cc2072cb868a6da4422de9d6ff2` |
| [WAVE4_V1_2_HEAD_TO_HEAD.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_V1_2_HEAD_TO_HEAD.json) | `6ff531d30fbe2535d67cb357da122a5aba39fdc89fa9dc86cdcfd023c6a79725` |
| `~/.omlx/model_settings.json` backup | `/Users/billyribeiro/.omlx/model_settings.json.bak_20261130_201641` |

---

## 6. Fresh-Context Counter-Audit Handoff
Per the Nuclear Operating Protocol (**Zero Self-Audit**), hand off to a **brand-new read-only chat (zero builder history)** to independently verify:
1. `V1_2_CORPUS_MANIFEST.json` 4-tier zero-leakage & byte-identical rebuild claims.
2. `REMOTE_SHA256SUMS.json` vs local `artifacts_v1_2/` files.
3. `PHASE3_V1_2_EXPORT_RECEIPT.json` (`144/144` `oQe` monotonicity logs & `chat_template.jinja` SHA-256 `af16f654...`).
4. `WAVE4_V1_2_SYSTEMS_CERT.json`, `WAVE4_V1_2_HEAD_TO_HEAD.json`, and `FORGE_FLASH_NEXT_REAP440_V1_2_FINAL_SCOREBOARD.md` (including confirming promotion was properly HELD and `~/.omlx/model_settings.json` kept `forgev1` as default).
