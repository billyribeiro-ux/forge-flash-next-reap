# `FORGE-FLASH-NEXT-REAP v1` — Phase 0 Hard-Evidence Preflight & Architecture Report

**Date:** `2026-11-30`  
**Compute Spent:** `0 CU` (Strictly Local CPU Inspection & Build)  
**Workspace Root:** `/Users/billyribeiro/forge-flash-next-reap/`  
**Status:** **READY FOR USER GREEN-LIGHT GATE (HARD STOP — NO COLAB LAUNCHED)**

---

## 1. Check 1 — Verified `Qwen3.8-Flash-Next` (`qwen4_exp`) HuggingFace Repo & Shard Audit

Queried live from HuggingFace Hub API (`https://huggingface.co/api/models/Qwen/Qwen3.8-Flash-Next?blobs=true`) and pinned:

| Field | Verified Ground Truth |
|---|---|
| **Official Repo ID** | `Qwen/Qwen3.8-Flash-Next` |
| **Pinned Commit Revision (`sha`)** | `812d96e10a0dd82b69d749e68693698cf6c36daa` |
| **Last Modified** | `2026-11-07T04:42:40.000Z` |
| **Architecture / `model_type`** | `Qwen4ExpForConditionalGeneration` / `qwen4_exp` (`qwen4_exp_text`) |
| **Total Disk Size** | `360,023,343,554` bytes (**`335.298 GiB`** / `360.023 GB`) |
| **Safetensors Shards** | `131` shards (`335.276 GiB`), min `0.969 GiB`, avg `2.559 GiB`, max `3.269 GiB` |
| **Total Tensors** | `1,658` tensors |
| **`chat_template.jinja` SHA-256** | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` (`9,004` bytes) |
| **Decoder Topology** | `48` layers: `36` `linear_attention` (GDN) + `12` `full_attention` (QSA, `full_attention_interval=4`), `hc_count=4`, `hc_lowrank=320` |
| **MoE Topology** | `512` routed experts (`moe_intermediate_size=640`, `top_k=10`) + `1` persistent shared expert (`shared_expert_intermediate_size=640`) |
| **PLE Engram Table** | `ple_layer_ids: [2]` (1-indexed → `layers.1`), `split_ngram_parts: 128`, `ngram_size: 3`, `heads_per_ngram: 8`, `ple_embed_dim: 2560` (`~51.7B` params / `~96.3 GiB` BF16 across `33` shards `model-00005..00037`) |
| **Native MTP Head** | `mtp_num_hidden_layers: 1` (`full_attention` QSA + `512` routed experts + `1` shared expert + `fc_embedding`/`fc_hidden`, `~2.59B` params) |
| **Vision Tower** | 27-layer ViT (`hidden_size: 1152`, `out_hidden_size: 2560`, `~0.42B` params in `model-00001`) |
| **Vocab / Embeddings** | `vocab_size: 248320`, `tie_word_embeddings: false` (`embed_tokens` in `model-00130`, `lm_head` in `model-00131`) |

### Verified Tensor Naming Conventions (`model.safetensors.index.json`)
- **Router Gates (`48x`):** `model.language_model.layers.{i}.mlp.gate.weight`
- **Routed Experts (`48x`, stacked 3D):**
  - `model.language_model.layers.{i}.mlp.experts.gate_up_proj` (`[512, 1280, 2560]`)
  - `model.language_model.layers.{i}.mlp.experts.down_proj` (`[512, 2560, 640]`)
- **Persistent Shared Expert (`48x`):** `model.language_model.layers.{i}.mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight` + `shared_expert_gate.weight`
- **GDN Linear Attention (`36x`):** `model.language_model.layers.{i}.linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,conv1d,norm}.weight`, `A_log`, `dt_bias`
- **QSA Sparse Attention (`12x`):** `model.language_model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight` + `indexer.{index_qk_proj,k_layernorm,q_layernorm}.weight`
- **PLE N-gram Table (`137` tensors on 0-indexed `layers.1`):** `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` + `conv1d`, `key_proj`, `value_proj`, `norm_*`, `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`
- **MTP Head (`31` tensors):** `mtp.{fc_embedding,fc_hidden,pre_fc_norm_embedding,pre_fc_norm_hidden}.weight`, `mtp.layers.0.self_attn.*`, `mtp.layers.0.mlp.{gate.weight,experts.gate_up_proj,experts.down_proj,shared_expert.*}`, `mtp.layers.0.{attn,mlp}_hyper_connection.*`

---

## 2. Check 2 — Live Audit of `/Applications/oMLX.app/` (`oMLX 0.8.4`)

Verified directly against `/Applications/oMLX.app/Contents/Info.plist:37` (`0.8.4`) and live Python sources:

### 2.1 Native `qwen4_exp` + `qwen4_ple_ssd_offload: true` Support — **CONFIRMED YES**
- **Setting definition:** `/Applications/oMLX.app/Contents/Resources/omlx/model_settings.py:494` (`qwen4_ple_ssd_offload: bool = False`).
- **Load-time wiring:** `/Applications/oMLX.app/Contents/Resources/omlx/utils/model_loading.py:1019-1028` calls `configure_qwen4_exp_runtime(model_name, mode="mmap" if qwen4_ple_ssd_offload else "resident", mtp_enabled=mtp_active)`.
- **Mmap + Prefetch Implementation:** `/Applications/oMLX.app/Contents/Resources/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:160-190, 3394, 3401, 3497, 3586, 4400` mmaps the 128-way `ngram_embedding.shard_{0..127}.weight` directly from the same-directory `.safetensors` files referenced by `model.safetensors.index.json` using `mmap.MADV_RANDOM` + concurrent `MADV_WILLNEED` page prefetch. **No separate sidecar binary format is required** — standard safetensors shards in the model folder suffice.
- **Auto-offload guard:** `language.py:170` automatically activates `mmap` if `checkpoint_bytes > physical_memory * 0.70`, and `residency.py:92` calculates resident RAM as `max(0, checkpoint_bytes - ple_bytes) * 1.05`.

### 2.2 Quantization Support: Bonsai Ternary `t5` vs **`oQ2.5`/`oQ2.7`/`oQ3`/`oQ4e`** & **`oQh` (Hadamard-Rotated Low-Bit)**
> **CRITICAL HARD-EVIDENCE CORRECTION (Zero Guessing!):**
> 1. **Bonsai `t5` (base-3 ternary `~1.585 bpw`) DOES NOT SUPPORT MoE `SwitchLinear`:** `/Applications/oMLX.app/Contents/Resources/omlx/patches/bonsai_t5_load.py:74` enforces `if curr.ndim != 2 or new.ndim != 2: return False` — 2D dense `QuantizedLinear` ONLY. It cannot quantize 3D `[num_experts, N, K]` routed experts.
> 2. **`oMLX 0.8.4` NATIVELY SUPPORTS `oQ2.5`, `oQ2.7`, `oQ3`, `oQ3.5`, `oQ4e` AND `oQh` (Walsh-Hadamard rotated 2/3/4-bit) ON `qwen4_exp` ROUTED EXPERTS:**
>    - `/Applications/oMLX.app/Contents/Resources/omlx/oq.py:7, 75, 336, 736-745`: `OQ_LEVELS = {2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8}`; `oQ2.5`/`oQ2.7` quantize routed experts at mixed 2-bit/3-bit while keeping routers FP16 (`oq.py:804-805`) and shared experts at 8-bit (`oq.py:822-823`).
>    - `/Applications/oMLX.app/Contents/Resources/omlx/oqh/format.py:42`: `SUPPORTED_BITS = (2, 3, 4, 5, 6, 8)` with row-scale Walsh-Hadamard rotation below 4 bits (`AFFINE_LEVEL = 4`, `AFFINE_GROUP_SIZE = 128`).
>    - `/Applications/oMLX.app/Contents/Resources/omlx/oqh/targets.py:117, 132`: `QWEN4_EXP = Scheme(_ROUTED_ROLES, tensor_parallel=False, group_scales=True)` — explicitly targets `qwen4_exp` routed experts while keeping GDN/QSA/hyper-connections/shared-expert in high-precision affine (`8-bit`).

### 2.3 Native `MTP` Speculative Decoding on Pruned `qwen4_exp` (`num_experts != 512`) — **CONFIRMED YES (ZERO CODE PATCHES!)**
- `qwen4_exp` manages its own native Lightning MTP inside `vendor/mlx_vlm/models/qwen4_exp/language.py` (`/Applications/oMLX.app/Contents/Resources/omlx/patches/mlx_vlm_mtp/__init__.py:108`: `"qwen4_exp": ()`).
- **EXACT CONFIG INVARIANT DISCOVERED (`config.py:65` & `language.py:4930-4938`):**
  ```python
  num_experts=(
      args.mtp_num_experts
      if args.mtp_num_experts is not None
      else args.num_experts
  )
  ```
  Because `mtp.layers.0` retains its own frozen `512`-expert MoE while the 48 trunk layers are pruned to `K` experts (`440` / `416` / `384`), setting **`"num_experts": K`** AND **`"mtp_num_experts": 512`** inside `text_config` in `config.json` enables native `MTP` speculative decoding in `oMLX 0.8.4` with **zero code patches**.

### 2.4 Exact `96 GiB` M3 Ultra Resident RAM Math (with `qwen4_ple_ssd_offload: true`)
*(Assumes `51.7B` PLE mmap'd on SSD; dense trunk `4.92B` @ `8-bit`, routers @ `FP16`, frozen `512E` MTP @ `4-bit`, plus `1.05x` oMLX residency overhead; leaves budget for `~12 GiB` KV cache + `~15 GiB` macOS/Zed = `~27 GiB` non-model RAM → safe model ceiling `<= 65 GiB`.)*

| Trunk Experts | Trunk + MTP Params | `oQ4e` (`~4.5 bpw`) | `oQ3` (`~3.5 bpw`) | **`oQh3` (`~3.05 bpw`)** | **`oQh2.5` (`~2.55 bpw`)** | `96 GiB` M3 Ultra Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`384`** | `98.15B` | `53.80 GiB` | `43.25 GiB` | `38.51 GiB` | `33.23 GiB` | Fits `oQ4e` (~81 GiB total) OR `oQh3` (~66 GiB total) |
| **`416`** | `105.70B` | `57.76 GiB` | `46.34 GiB` | `41.20 GiB` | `35.48 GiB` | Fits `oQ4e` (tight) OR **`oQh3` (~68 GiB total)** |
| **`440` *(Recommended)*** | `111.37B` | `60.74 GiB` | `48.65 GiB` | **`43.21 GiB`** | **`37.17 GiB`** | **Sweet Spot: `oQh3` (~70 GiB total, ~26 GiB headroom) & `oQh2.5` (~64 GiB total)** |
| **`480`** | `120.81B` | `65.69 GiB` | `52.50 GiB` | `46.57 GiB` | `39.98 GiB` | `oQ4e` swaps; `oQh3` fits (~74 GiB total) |
| **`512` (Full)** | `128.36B` | `69.65 GiB` | `55.59 GiB` | `49.26 GiB` | `42.23 GiB` | `oQ4e` swaps; `oQh2.5`/`oQh3` fit |

**Recommended Target:** **`440` experts** exported as **`oQh3`** (`~43.2 GiB` resident, `~70 GiB` total with KV+OS, zero swap, `3-bit` Hadamard-rotated experts preserving high code precision) with **`oQh2.5`** (`~37.2 GiB`) as the ultra-fast co-resident option (can even co-reside with `Forge-27B` / `Forge-9B`!).

---

## 3. Check 3 — Colab Hardware, Disk & VRAM Reality Check

### Stage 1 — Layer-by-Layer Streaming Contrastive REAP (`512 → 440`)
- **Disk Bottleneck Caught:** Raw HF checkpoint is `335.30 GiB` — exceeds standard Colab `/content` SSD (`~200–235 GB`).
- **Streaming Mitigation (`scripts/stream_contrastive_reap.py`):**
  1. Stream the `33` PLE shards (`model-00005..00037`, `~96 GiB`) once to precompute Layer-1 PLE outputs for the `1,400` calibration sequences (`~1.5 GB` cached on disk), then **evict all 33 PLE shards**.
  2. Stream decoder layers `0..47` **1 layer at a time** (`~2–3` shards = `~5–8 GiB` per layer), compute Contrastive REAP + HOPE scores on GPU (`~5.5 GiB` VRAM peak!), slice `512 → 440`, write pruned layer shard (or push shard to private HF/Drive), and **immediately delete raw shards**.
  3. **Peak Colab Disk:** `< 20 GiB` raw shard cache; **Peak VRAM:** `~6–8 GiB` (runs cleanly on `A100-80GB`, `RTX PRO 6000 96GB`, or `H200 141GB`).

### Stage 2 — Post-REAP Recovery & `v1.1` Transfer 4-bit NF4 QLoRA (`4,670` SFT + `292` DivPO)
- **Off-GPU Frozen Components:** `51.7B` PLE (CPU `mmap` / precomputed cache), `2.59B` frozen `MTP`, `0.42B` Vision tower (`0 GiB` GPU VRAM).
- **On-GPU Active Trunk (`REAP-440`):** `108.4B` params in **4-bit NF4 double-quant** (`~0.55 B/param`) = **`59.6 GiB`**.
- **Trainable LoRA (`r=32, alpha=64, scale=2.0`, Attention `36` GDN + `12` QSA + `48` Shared Experts):** `~0.42B` trainable params → `~2.4 GiB` (BF16 weights + grads + `paged_adamw_8bit` states).
- **Activations (gradient checkpointing + chunked `lm_head`):** `~8–12 GiB`.
- **Total Peak VRAM:** **`~72–76 GiB`** for `REAP-440` (`~68–72 GiB` for `REAP-416`, `~63–67 GiB` for `REAP-384`).
- **Colab GPU Fit:** Fits on **`A100-80GB`** (tight), **`RTX PRO 6000 96GB`** (recommended, `~20 GiB` headroom), and **`H200 141GB`** (`~65 GiB` headroom).

---

## 4. Check 4 — Zero-Leakage Contrastive REAP Calibration Pack

Built via [build_reap_calibration.py](file:///Users/billyribeiro/forge-flash-next-reap/scripts/build_reap_calibration.py) using the exact `Qwen/Qwen3.8-Flash-Next` tokenizer (`vocab_size=248,077`, pinned rev `812d96e1...`):

- **[target_calibration.jsonl](file:///Users/billyribeiro/forge-flash-next-reap/data/reap_calibration/target_calibration.jsonl):** `1,200` sequences (`1,857,395` tokens; median `1,054`, mean `1,547.8`, max `4,096`; SHA-256 `fff533f05d006ce6725bd37f0823e3a7243c0e3ec74a74a0e0fd6af361d4b3c0`)
  - `540` (`45.0%`) stratified `Forge 27B v1.1` SFT
  - `420` (`35.0%`) = `400` stratified `Forge-Design-27B` SFT + `20` Nov 30, 2026 Svelte `5.59.2` / SvelteKit `3.4.1` / TS `7.0.2` / Vite+ `1.8.0` exemplars
  - `240` (`20.0%`) general reasoning / logic / systems / restraint anchor
- **[legacy_contrast_probes.jsonl](file:///Users/billyribeiro/forge-flash-next-reap/data/reap_calibration/legacy_contrast_probes.jsonl):** `200` sequences (`317,778` tokens; median `1,500`, mean `1,588.9`, max `4,096`; SHA-256 `604e9bad73a204964410562de63daba20c98bf4ba870e34eed5944a489e6fade`)
  - `160` authentic `Forge-Design-27B` DivPO rejected rows + `40` targeted banned-syntax probes (Tailwind, React/JSX, Svelte 4 `export let`/`$:`/`on:click`/`<slot>`, `svelte.config.js`, `$lib/`, `$app/stores`, `vitest`, generic indigo SaaS cards)
- **3-Tier Zero-Leakage Audit:** Checked against **all `15` frozen benchmarks** (`441` rows, `693` normalized prompts, `50,295` 13-grams; `175` near-duplicate v1.1 rows excluded prior to sampling) → **`0` leakage hits**.

---

## 5. Check 5 — Verified Streaming REAP & QLoRA Dry-Run Harnesses (`0 CU`)

All harnesses verified on CPU via [test_phase0_harness.py](file:///Users/billyribeiro/forge-flash-next-reap/tests/test_phase0_harness.py) (**`7/7` tests PASS in `0.619s`**):

| Component | Path | Dry-Run Result | Fail-Closed Negative Probes |
|---|---|---|---|
| **Streaming Contrastive REAP** | [stream_contrastive_reap.py](file:///Users/billyribeiro/forge-flash-next-reap/scripts/stream_contrastive_reap.py) | `PASS` (`16→12` trunk, `mtp_num_experts=16`, `0` NaN/Inf) | `--inject-nan` → `rc=1` |
| **QLoRA SFT Trainer** | [train_flash_next_reap_sft.py](file:///Users/billyribeiro/forge-flash-next-reap/trainer/train_flash_next_reap_sft.py) | `PASS` (`4,670` sealed `v1.1` rows, all freeze guards active) | 5/5 probes (`unfrozen router/ple/mtp`, `rslora`, `bad optim`) → `rc=1` |
| **QLoRA DivPO Trainer** | [train_flash_next_reap_divpo.py](file:///Users/billyribeiro/forge-flash-next-reap/trainer/train_flash_next_reap_divpo.py) | `PASS` (`292` sealed `v1.1` pairs, `nll_weight=0.30`, `length_norm=True`) | 5/5 probes (`unfrozen router/ple/mtp`, `rslora`, `zero nll`) → `rc=1` |

---

## 6. HARD STOP — User Green-Light Gate (`0 CU` Spent)

Phase 0 is **100% complete** with `0 CU` spent, zero modifications to read-only workspaces, and zero `__pycache__`/`.pyc` or `/tmp` leftovers. Awaiting your explicit green-light to proceed to Phase 1 Colab execution:
1. Confirm expert target (**`440` recommended** with **`oQh3`** `~43.2 GiB` / **`oQh2.5`** `~37.2 GiB`, vs `416` or `384` if you want `oQ4e` at `~53.8 GiB`).
2. Confirm Colab GPU tier (**`RTX PRO 6000 96GB`** or **`H200 141GB`** recommended for Stage 2 `REAP-440` QLoRA; `A100-80GB` works for Stage 1 streaming REAP and tight Stage 2).
