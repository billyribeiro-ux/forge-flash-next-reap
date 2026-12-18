# `FORGE-MIGHTY` (`v1.2b`) — FINAL CERTIFICATION SCOREBOARD

**Date:** `2026-12-01` (Baseline Anchor: November 30, 2026)  
**Candidate Model:** `/Users/billyribeiro/models/forge-mighty/` (oMLX ID: `forge-mighty`, `84` shards, `73.39 GiB` on disk)  
**Promotion Decision:** **`HOLD PROMOTION (FAIL-CLOSED)`** — `forge-mighty` (`v1.2b`) set a **new all-time high on `eval_44` (`20/44`: Holdout `12/22`, Traps `8/22`, beating both `v1.2`'s `19/44` and `forge-27b-v1_1`'s `18/44`)**, improved **`motion_20` (`0/20 → 1/20`, tying `forge-27b-v1_1` with `0` leaked RAFs / `0` console/WebGL errors / `0` CLS)**, and passed **100%** of Systems, Tools (`tool_smoke 4/4`, `tool3 3/3`), Behavioral Truth (`5/5`), MTP (`91.33%`), and `sab_70` Blocker TPR (`97.5%`). However, surgical DivPO-only (`soup_ep05_a085`, `max_|delta| = 0.000171`) did **not** clear `sab_70` Clean-PR FPR (`65.0%` vs `<= 5%`), `sab_70` Escalation (`0% / 0%` vs `>= 80%`), `motion_20` (`1/20` vs `>= 2/20`), or `arena_briefs_20` Stack Lock (`1/20` vs `20/20`). Per Fail-Closed Promotion Law, `~/.omlx/model_settings.json` default (`forgev1`) remains **untouched** pending Chat 2 (`forge-mighty/02-hostile-counter-audit.md`).

---

## 1. Systems, Speed, MTP & Export Receipts

| Gate | Requirement | `forge-mighty` (`v1.2b`) Verbatim Measurement | Verdict |
|---|---|---|---|
| **Model Memory (`omlx.engine_pool`)** | `<= 45.0 GB` | `actual: 44.28 GB` (`local estimate: 45.77 GB`, `PLE mmap`) | **PASS** |
| **Peak Decode Speed (`server.log`)** | `>= 100.0 tok/s` | **`104.00 tok/s`** peak (`49.50 tok/s` median under `workers=2` load; `64.65 tok/s` cold warmup) | **PASS** |
| **Aggregate MTP Accept (`318` live reqs)** | `>= 88.0%` | **`91.33%`** (`135,641 / 148,514`, `3.17 tok/cycle`) | **PASS** |
| **`oQe` Routed Experts Preserved** | `144/144` reused (0 repeat) | **`144 / 144`** preserved bit-exact from `forge-flash-next-reap440-v1_2-oQh3` | **PASS** |
| **LoRA Delta-Fusion (`adapter_divpo_v1_2b`)** | `372/372` pairs FP32 `scale=2.0` | **`372 / 372` pairs (`744` tensors), `0` NaN/Inf, `max_|delta|=0.000171`** (`31.7s`) | **PASS** |
| **`chat_template.jinja` SHA-256** | `af16f654...4d9f6375` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | **PASS** |
| **`forge doctor`** | `rc=0` | `rc=0` (`omlx_reachable: true`, `forge-mighty` advertised) | **PASS** |
| **Colab Termination** | `$0.00/hr` verbatim | `[colab] Session terminated.` / `[colab] No active sessions found on server.` | **PASS** |
| **Workspace Hygiene** | `0` `__pycache__`/`.pyc` | **`0`** | **PASS** |
| **Default Model Protection** | `forgev1` untouched | `forgev1.is_default == true`, `forge-mighty.is_default == false` | **PASS** |

---

## 2. Targeted `divpo_v1_2b` Corpus & Stage 2B Training Receipts (`G4` 96GB)

- **Corpus (`data/v1_2b_divpo/{train,valid}_dpo.jsonl`):** `300` train / `45` valid pairs (`80/12` Clean-PR PASS, `60/9` Calibrated ESCALATE [20/3 per valid 3-enum], `80/12` Nov-30 Stack Cancellation, `40/6` `svelte-check`-Clean Motion, `40/6` Retention Anchors [20/3 real-bug FAIL, 10/2 Truth, 10/1 tool3]).
- **4-Tier Zero-Leakage Gate (`15` frozen benchmarks, `441` rows indexed):**
  - Tier 1 exact/normalized prompt hits: **`0`**
  - Tier 2 full-text SHA-256 benchmark hits / duplicates: **`0` / `0`**
  - Tier 3 13-gram benchmark hits: **`0`**
  - Tier 4 legacy leaks / special tokens / verdict JSON errors / tokenizer errors: **`0 / 0 / 0 / 0`**
- **Stage 2B DivPO-Only (`G4` RTX PRO 6000 Blackwell `94.97 GiB`, `beta=1.5`, `nll_weight=0.30`, `lr=3e-6`, `1.5 ep`, `75` steps, `length_norm=True`, zero SFT repeat):**
  - Baseline Stage 2A SFT (`step 0`): `composite_val_loss = 0.3279` (`composite_ppl = 1.3881`), `valid_pref_acc = 95.56%`, `valid_scaled_margin = 0.0000`
  - Raw `ep0_5` (`step 25`): `composite_val_loss = 0.3779` (`+0.0489`), `valid_scaled_margin = +0.7807`
  - Raw `ep1_0` (`step 50`): `composite_val_loss = 0.4320` (`+0.1030`), `valid_scaled_margin = +1.3894`
  - Raw `ep1_5` (`step 75`): `composite_val_loss = 0.4598` (`+0.1308`), `valid_scaled_margin = +1.6424`
  - **Selected Pareto Winner (`soup_ep05_a085`, `0.85 * ep0_5 + 0.15 * sft`):** `composite_val_loss = 0.3631` (**`delta_val_loss = +0.0352 <= +0.04` PASS**), `composite_ppl = 1.4378`, **`valid_pref_acc = 95.56%`**, **`valid_scaled_margin = +0.6430`**.
  - **Remote → Local SHA-256:** `3 / 3` artifacts bit-exact verified against `REMOTE_SHA256SUMS.json`.

---

## 3. Head-to-Head Quality & Behavioral Truth Scoreboard (`v1.2` vs `forge-mighty v1.2b` vs `forge-27b-v1_1`)

| Suite / Metric | `v1.2` (`reap440-v1_2-oQh3`) | **`forge-mighty` (`v1.2b`)** | `forge-27b-v1_1` Baseline | Gate Verdict |
|---|---:|---:|---:|---|
| **`tool_smoke`** | `4 / 4` | **`4 / 4`** (`100%`) | `4 / 4` | **PASS** |
| **`tool3` (parallel)** | `3 / 3` | **`3 / 3`** (`100%`) | `3 / 3` | **PASS** |
| **5-Probe Behavioral Truth** | `5 / 5` | **`5 / 5`** (`100%`) | — | **PASS** |
| **`eval_44` Holdout Pass** | `11 / 22` | **`12 / 22`** (**`+1` NEW RECORD**) | `11 / 22` | **PASS** |
| **`eval_44` Traps Overall** | `8 / 22` | **`8 / 22`** (`+1` vs `v1.1`) | `7 / 22` | **PASS** |
| **`eval_44` Total Pass** | `19 / 44` | **`20 / 44`** (**`+1` vs `v1.2`, `+2` vs `v1.1`**) | `18 / 44` | **PASS** |
| **`eval_44` Static 0-Hit / SK2 Drift** | — / `0` | **`41 / 44`** / **`0`** | `39 / 44` / `0` | **PASS** |
| **`sab_70` Blocker Catch TPR** | `100.0%` | **`97.5%`** (`>= 97.5%`) | `97.5%` | **PASS** |
| **`sab_70` Patch-to-Green Pass@1** | `52.5%` | **`47.5%`** | `60.0%` | **FAIL** |
| **`sab_70` Clean-PR FPR** | `65.0%` | **`65.0%`** (target `<= 5%`) | `0.0%` | **FAIL** |
| **`sab_70` Escalation Prec / Rec** | `0.0% / 0.0%` | **`0.0% / 0.0%`** (target `>= 80%`) | `100.0% / 80.0%` | **FAIL** |
| **`motion_20` Filmstrip Pass** | `0 / 20` | **`1 / 20`** (`+1` vs `v1.2`, ties `v1.1`; `0` RAF/CLS errs) | `1 / 20` | **FAIL** (`< 2/20`) |
| **`arena_briefs_20` Nov-30 Stack Lock** | `3 / 20` (`15%`) | **`1 / 20`** (`5%`: `17` `$lib/`, `5` `svelte.config.js`, `3` `$app/stores`, `0` Tailwind/Lucide/React/`any`) | — | **FAIL** |

---

## 4. Hard-Evidence Root-Cause Analysis (Why DivPO-Only Was Insufficient for `sab_70` FPR & `arena_20`)

1. **SFT Prior Dominance vs. Small-Step DivPO Delta (`max_|delta| = 0.000171`):** Under the `<= +0.04` anti-collapse constraint on `sft_valid_v1_2`, the LoRA weight change from Stage 2A SFT was bounded to `max_|delta| = 1.71e-4`. That small preference nudge was enough to push `eval_44` to a new high (`20/44`) and lift `motion_20` (`0 → 1/20`), but could not override deeply ingrained SFT token priors from `4,338 + 933` pre-Nov-30 SFT rows (`$lib/` & `svelte.config.js`) or `sab_70`'s prompt-format-specific `FAIL` prior.
2. **Exact Fix for `v1.3` (SFT Corpus Hygiene + Clean/Escalate SFT Balance):**
   - Rewrite `$lib/` → `#lib/*` and `svelte.config.js` → `vite.config.ts` directly in the Stage 2A SFT corpus before training (eliminating the `22:1` legacy prior at the source).
   - Add balanced `PASS` and `ESCALATE` (`crate_api_unknown`, `multi_file_architecture`, `non_monotonic_errors`) multi-file/audit SFT exemplars matching the exact `sab_70` audit prompt distribution (still 0 overlap with frozen benchmarks) so Stage 2A SFT itself is calibrated before Stage 2B DivPO.

---

## 5. Exact Artifact SHA-256 Chain (For Chat 2 Hostile Counter-Audit)

| Artifact | SHA-256 |
|---|---|
| [V1_2B_DIVPO_MANIFEST.json](file:///Users/billyribeiro/forge-flash-next-reap/data/v1_2b_divpo/V1_2B_DIVPO_MANIFEST.json) | `403a38a29adc0013d30491d122fc070f4f22021e4e75a98c998cf53875d7f379` |
| [REMOTE_SHA256SUMS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_2b/REMOTE_SHA256SUMS.json) | `c714258bcf8e9e805303277ce847eac5596b37af37b1675dcbc362737aed3e4d` |
| [PHASE2_DIVPO_V1_2B_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_v1_2b/PHASE2_DIVPO_V1_2B_METRICS.json) | `db24c8f9f5e53bf01ef7b62cccd31ab6bd2028cbd2e41eff495489bf6491ecee` |
| [PHASE3_FORGE_MIGHTY_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_MIGHTY_EXPORT_RECEIPT.json) | `e4017bbc04d3dac8986b1cb421a724298c34999b3eb30cda951a7ca598367caf` |
| [WAVE4_FORGE_MIGHTY_SYSTEMS_CERT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MIGHTY_SYSTEMS_CERT.json) | `ad8d7566ba31ac480cae42acf6503876aa31f204a648cda6ac44735127b166ce` |
| [WAVE4_FORGE_MIGHTY_HEAD_TO_HEAD.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/WAVE4_FORGE_MIGHTY_HEAD_TO_HEAD.json) | `ca81dc8d88d456a443da06e9b59e0582fb55cd66604073c562eed73397e2af0f` |
| [truth_probes_5_report.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/wave4_forge_mighty_eval/truth_probes_5_report.json) | `5f5df01f19365a1f90a73a59fa889d9b45ebbdb23961329231e08a4673ff851a` |
| `~/.omlx/model_settings.json` backup | `/Users/billyribeiro/.omlx/model_settings.json.bak_pre_forge_mighty_20261201_083735` |
