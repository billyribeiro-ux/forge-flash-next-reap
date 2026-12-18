# ROLE: GOOGLE PRINCIPAL ML SYSTEMS, MoE COMPRESSION & QUANTIZATION ARCHITECT (L9+)
# MISSION: `FORGE-FLASH-NEXT-REAP v1.2` — MAX-PUSH EXECUTION PLAN (`9.1/10 → 9.9+/10`)
# PROTOCOL: GOOGLE ENGINEERING PROTOCOL (HARD EVIDENCE, FAIL-CLOSED GATES, ZERO GUESSING, ZERO CU WASTE)
# BASELINE ANCHOR: NOVEMBER 30, 2026
# ISOLATED WORKSPACE ROOT (SOLE WRITE TARGET): `/Users/billyribeiro/forge-flash-next-reap/`

---

## 0. VERIFIED BASELINE STATE & IMMUTABLE INVARIANTS (DO NOT RE-DISCOVER)
All Phase 0–3 ground truth is already certified and persisted on disk:
- **Live Deployed `v1` Model:** `/Users/billyribeiro/models/forge-flash-next-reap440-oQh3/` (`84` shards, `73.39 GiB` on disk, **`43.48 GB` resident RAM**, **`108.28 tok/s`**, **`89.9%` MTP accept (`3.33 tok/cycle`)**, `tool_smoke 4/4`, `tool3 3/3`, `forge doctor rc=0`).
- **Pinned Upstream Base:** `Qwen/Qwen3.8-Flash-Next@812d96e10a0dd82b69d749e68693698cf6c36daa` (`chat_template.jinja` SHA-256: `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375`).
- **Reusable Phase 1 REAP-440 Pruning Manifest (DO NOT RE-RUN PHASE 1):**
  - `/Users/billyribeiro/forge-flash-next-reap/artifacts_phase1_phase2/reap440_out/reap_440_manifest.json` (`48 × 440` exact `kept_expert_indices`, SHA-256 `4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0`).
  - `/Users/billyribeiro/forge-flash-next-reap/artifacts_phase1_phase2/reap440_out/config.json` (`num_experts: 440`, `mtp_num_experts: 512`, `mtp_num_experts_per_tok: 10`).
- **Strict Read-Only Sources (NEVER MODIFY):**
  - `/Users/billyribeiro/forge-27b-v1/` (sealed `v1.1` SFT `4,670` rows, DivPO `292` pairs, `14` frozen benchmarks, `forge-27b-v1_1` baseline reports under `v1_1/evals/runs_v1_1_final/v1_1_final_divpo16/`)
  - `/Users/billyribeiro/forge-design-27b/` (`1,025` Design SFT rows, `360` Design DivPO pairs, `arena_briefs_20.jsonl`, `SVELTE5_SVELTEKIT3_NOV30_2026_SPEC.md`)
  - `/Applications/oMLX.app/` (`oMLX 0.8.4` native `qwen4_exp` + `oQh3` + `qwen4_ple_ssd_offload` + `MTP`)
  - `/Users/billyribeiro/models/forge-27b-v1_1-6bit-mtp-vision/` (untouched rollback anchor)
- **Hygiene Law:** `PYTHONDONTWRITEBYTECODE=1`, `0` `__pycache__`/`.pyc` in `/Users/billyribeiro/forge-flash-next-reap/`, `0` `/tmp` leftovers, backup `~/.omlx/model_settings.json` before any edit.

---

## WAVE 0 — `0 CU` LOCAL HEAD-TO-HEAD BENCHMARK BASELINE & UNIFIED `v1.2` CORPUS BUILD
**Goal:** Establish hard-evidence per-pillar deltas vs `forge-27b-v1_1-6bit-mtp-vision` and build the zero-leakage unified `v1.2` training pack BEFORE touching Colab.

### 0.1 Head-to-Head Local Eval (`0 CU`, `oMLX :8000`)
- Run the exact frozen `v1.1` benchmark harnesses against live `forge-flash-next-reap440-oQh3` on `http://127.0.0.1:8000/v1`:
  1. `eval_44` (`eval_44_bundle_v2.jsonl`)
  2. `sab_70` (`ship_auditor_bench_v1.jsonl`)
  3. `motion_20` (`motion_filmstrip_bench_20.jsonl`)
  4. `arena_briefs_20` (`arena_briefs_20.jsonl` — check Nov 30, 2026 stack hygiene: zero `svelte.config.js`, `$lib/`, `$app/stores`, `vitest`, `export let`, `$:`, `on:click`, Tailwind, React)
- Diff every metric side-by-side against `/Users/billyribeiro/forge-27b-v1/v1_1/evals/runs_v1_1_final/v1_1_final_divpo16/{eval44,sab70,motion20}_live_report.json` and save `/Users/billyribeiro/forge-flash-next-reap/reports/WAVE0_V1_HEAD_TO_HEAD_BASELINE.json`.

### 0.2 Build Unified `v1.2` Full-Stack + Design + Nov-30-2026 Training Pack (`0 CU`)
Write `/Users/billyribeiro/forge-flash-next-reap/scripts/build_v1_2_unified_corpus.py` to assemble under `data/v1_2_unified/`:
1. **`sft_train_v1_2.jsonl` (`~5,500+` rows) & `sft_valid_v1_2.jsonl` (`~420` rows):**
   - `100%` of sealed `v1.1` SFT (`4,338` train / `332` valid)
   - `100%` of sealed `Forge-Design-27B` SFT (`933` train / `92` valid)
   - **`200+` high-density Nov 30, 2026 Stack Lock exemplars** derived from `/Users/billyribeiro/forge-design-27b/SVELTE5_SVELTEKIT3_NOV30_2026_SPEC.md` (Svelte `5.59.2` `{@attach}`, native `await`, `<svelte:boundary>`, `hydratable`, `fork()`; SvelteKit `3.4.1` `vite.config.ts` `sveltekit({...})` with zero `svelte.config.js`, `#lib/*`, `$app/state`, `$app/service-worker`, `refreshAll`, `.remote.ts`, `Response.json`, `@sveltejs/kit/{hooks,env,params}`, `csrf.trustedOrigins`; TS `7.0.2` `--tsgo` + `erasableSyntaxOnly`; Vite+ `1.8.0` `vp` + `vite-plus/test`; `oxlint --deny-warnings`; CDP `newCDPSession` exact return shapes).
2. **`divpo_train_v1_2.jsonl` (`~580` pairs) & `divpo_valid_v1_2.jsonl` (`~72` pairs):**
   - `100%` of sealed `v1.1` DivPO (`256` train / `36` valid)
   - `100%` of sealed `Forge-Design-27B` Taste & Anti-Slop DivPO (`324` train / `36` valid)
   - Explicit contrastive pairs eliminating legacy Svelte 4 / SvelteKit 2 (`svelte.config.js`, `$lib/`, `$app/stores`, `vitest`) and generic indigo-card Tailwind/React slop.
3. **Mandatory 3-Tier Zero-Leakage Gate:** Verify **`0` hits** against **all `15` frozen benchmarks** (exact normalized prompt, full-text SHA-256, and 13-gram shingle overlap). Emit `data/v1_2_unified/V1_2_CORPUS_MANIFEST.json` with exact SHA-256 sums.

---

## WAVE 1 — `0 CU` LOCAL MAX-THROUGHPUT TRAINER ENGINEERING & FAIL-CLOSED VERIFICATION
**Goal:** Eliminate the `150s/step` bottleneck from v1 and push Blackwell `96GB` / `H200 141GB` throughput to its hardware ceiling (`~10–15s/step`, `10×` faster) BEFORE renting a single GPU second.

Write `/Users/billyribeiro/forge-flash-next-reap/trainer/colab_v1_2_max_qlora.py` + unit tests `/Users/billyribeiro/forge-flash-next-reap/tests/test_v1_2_harness.py`:
1. **10× Hardware Kernel Optimization:**
   - **GDN Linear Attention (`36` layers):** Install prebuilt `causal-conv1d` wheel (matching `torch 2.14+cu130`) + `flash-linear-attention` (`fla`) fused `chunk_gated_delta_rule` — **fail-closed if `causal_conv1d_fn` falls back to reference PyTorch** unless explicitly overridden.
   - **MoE Routed Experts (`440/layer`):** Replace the Python `for e in range(440):` loop inside `NF4FrozenExperts.forward` with native PyTorch 2.14 **`torch.nn.functional.grouped_mm`** (or Triton grouped GEMM) operating on the `argsort`-permuted token buffer with exact `offs` group boundaries — zero Python per-expert kernel launch overhead!
   - **Sequence Packing (`max_len = 4096`):** Pack multiple short SFT trajectories into `4096`-token bins with block-diagonal/per-sequence `position_ids` & `attention_mask` (zero cross-document leakage, `> 92%` token utilization).
   - **Higher Expressive LoRA Capacity:** Upgrade LoRA rank from `r=32` → **`r=64, lora_alpha=128, scale=2.0, use_rslora=False`** on Attention (`36` GDN + `12` QSA) + `48` Persistent Shared Experts (`~134M` trainable params).
2. **Immutable Fail-Closed Guardrails (MUST PASS `12/12` negative probes `rc=1` on CPU):**
   - `router_frozen == True` (`0` `mlp.gate` trainable params)
   - `ple_frozen == True` (`0` `ple` / `ngram_embedding` trainable params)
   - `mtp_frozen == True` (`0` `mtp` trainable params)
   - `routed_experts_frozen == True` (`0` `mlp.experts` trainable params)
   - `use_rslora == False` (`alpha / r == 2.0`)
   - `optim == "paged_adamw_8bit"`
   - `chunked_lm_head == True` (`512`-token chunks)
   - DivPO: `nll_weight in [0.30, 0.35]`, `length_norm == True`, `lr <= 2e-6`, frozen reference logprobs precomputed once.
   - Zero-NaN/Inf gradient & weight monitor (aborts fail-closed on first non-finite step).
   - **No-Silent-Timeout Guarantee:** Every optimizer step logs live telemetry (`step`, `loss`, `lr`, `tok/s`, `peak_vram`, `elapsed`) + saves atomic resumable checkpoints every `25` steps.

### HARD STOP — USER GREEN-LIGHT GATE (`0 CU` SPENT SO FAR)
Report Wave 0 head-to-head benchmark table + Wave 1 unit-test/negative-probe receipts (`12/12` `rc=1`) and **WAIT for explicit user approval** before provisioning Colab.

---

## WAVE 2 — COLAB `G4` (`NVIDIA RTX PRO 6000 96GB`) / `H200 141GB` FULL-CORPUS TRAINING
*(Strict GPU Law: `G4` RTX PRO 6000 96GB or `H200 141GB` ONLY — reject any `A100-80GB` fallback automatically via `scripts/acquire_g4_loop.sh`.)*

1. **Fast REAP-440 NF4 Materialization (~15 min, NO Phase 1 Repeat):**
   - Stream HF `Qwen/Qwen3.8-Flash-Next@812d96e1...` layer-by-layer using the saved `reap_440_manifest.json` (`48 × 440` indices), slice `512 → 440`, quantize routed experts directly to 4-bit NF4 double-quant, evict raw shards immediately (`> 150 GiB` free SSD at all times).
2. **Stage 2A — Full 1-Epoch Unified SFT (`~5,500+` packed `4096`-ctx rows):**
   - `r=64, alpha=128, scale=2.0`, cosine LR (`2e-5 → 2e-6`, 5% warmup), `PagedAdamW8bit`, `grad_clip=1.0`.
   - Eval `val_loss` on both `v1.1` valid and `Design/Nov-30-2026` valid every `50` steps; select best checkpoint by composite validation PPL.
3. **Stage 2B — Full 1-Epoch Dual-Axis NLL-Anchored DivPO (`~580` pairs):**
   - `lr=1e-6`, `beta=0.1`, `nll_weight=0.32`, `length_norm=True`, frozen reference logprobs.
   - Verify post-DivPO `val_loss <= post-SFT val_loss + 0.03` (hard anti-collapse / MTP-preservation gate!).
4. **Atomic Download, Bit-Exact SHA-256 & Immediate Termination:**
   - Compute `REMOTE_SHA256SUMS.json`, tarball `adapter_sft_v1_2/`, `adapter_divpo_v1_2/`, metrics, and live eval probes, download to `/Users/billyribeiro/forge-flash-next-reap/artifacts_v1_2/`, verify **`100%` local SHA-256 match**, and **IMMEDIATELY execute `colab stop` + `colab sessions` (`No active sessions found on server`, `$0.00/hr` verbatim receipt)**.

---

## WAVE 3 — `0 CU` LOCAL DELTA-ONLY LoRA RE-FUSION + `oQe` HESSIAN `oQh3` REFINEMENT
1. **Delta-Only `8-bit` LoRA Re-Fusion (`~10 min`, `0 CU`):**
   - Write `/Users/billyribeiro/forge-flash-next-reap/scripts/delta_fuse_v1_2_into_oqh3.py`:
     - Reads existing `/Users/billyribeiro/models/forge-flash-next-reap440-oQh3/` (preserving `ple-ngram-*.safetensors`, `mtp-head-512e.safetensors`, `vision-tower.safetensors`, and `oQh3` routed experts untouched!).
     - Re-fuses `adapter_divpo_v1_2` (`r=64, scale=2.0`, FP32) onto the clean BF16 base Attention (`36` GDN + `12` QSA) + `48` Shared Experts (streaming only the dense slices), re-quantizes those `372` matrices to `8-bit` affine, and writes atomically to `/Users/billyribeiro/models/forge-flash-next-reap440-v1_2-oQh3/` (leaving `v1` untouched for A/B comparison!).
2. **`oQe` Hessian Coordinate-Descent Refinement on `144` `oQh3` Modules (`0 CU` local Metal):**
   - Collect real calibration input Grams (`H = X^T X + λI`) on our zero-leakage calibration pack for `48` layers using `oMLX 0.8.4`'s native `omlx.oqh.quantize.quantize(w, gram, bits=3, signs, block)` (`_refine_affine_codes` + `_refit_scales`) to eliminate the last `~1–2%` quantization KL on all `144` `oQh3` routed-expert tensors.
   - Verify `chat_template.jinja` SHA-256 `af16f654...` exact and emit `PHASE3_V1_2_EXPORT_RECEIPT.json`.

---

## WAVE 4 — `0 CU` LOCAL FINAL CERTIFICATION & PROMOTION GATE (`9.9+/10`)
Backup `~/.omlx/model_settings.json`, register `forge-flash-next-reap440-v1_2-oQh3` (`qwen4_ple_ssd_offload: true`, `mtp_enabled: true`, `activation_fp16_enabled: true`), and run the full promotion gate on `oMLX :8000`:
- **Speed & Memory Gates:** `resident_ram <= 45.0 GB`, `decode_tok_s >= 100 tok/s`, `mtp_accept_pct >= 88.0%`, `oQh: 144 modules loaded`, `PLE mode: mmap`.
- **Functional & Benchmark Gates (MUST BEAT OR MATCH `forge-27b-v1_1-6bit-mtp-vision`):**
  - `tool_smoke`: **`4/4`**
  - `tool3` (parallel): **`3/3`**
  - `eval_44`: **>= `forge-27b-v1_1` score**
  - `sab_70`: **>= `forge-27b-v1_1` score**
  - `motion_20`: **>= `forge-27b-v1_1` score**
  - `Nov 30, 2026 Stack Lock Probe`: **100% pass** (`vite.config.ts` `sveltekit({...})`, `#lib/*`, `$app/state`, `{@attach}`, `.remote.ts`, `vite-plus/test`, `0` legacy syntax leaks).
  - `forge doctor`: **`rc=0`**
- **Promotion:** Only if EVERY gate passes, promote `forge-flash-next-reap440-v1_2-oQh3` as default / `tier2_model` (keeping `forge-27b-v1_1-6bit-mtp-vision` untouched on disk for instant rollback) and emit `/Users/billyribeiro/forge-flash-next-reap/reports/FORGE_FLASH_NEXT_REAP440_V1_2_FINAL_SCOREBOARD.md`.
