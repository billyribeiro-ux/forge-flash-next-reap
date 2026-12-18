# `FORGE-FLASH-NEXT-REAP v1` — Final Production Scoreboard & Live `oMLX` Certification

**Date:** `2026-11-30`  
**Deployed Model:** `/Users/billyribeiro/models/forge-flash-next-reap440-oQh3`  
**Base Checkpoint:** `Qwen/Qwen3.8-Flash-Next@812d96e10a0dd82b69d749e68693698cf6c36daa`  
**Status:** **CERTIFIED LIVE ON `oMLX 0.8.4` (`:8000`) — `108.28 tok/s` | `89.9%` MTP Accept | `43.48 GB` Resident**

---

## 1. End-to-End Pipeline Summary (`Phase 0 → Phase 3`)

| Stage | Target / Compute | Key Result | Receipt |
|---|---|---|---|
| **Phase 0 — Preflight & Calibration** | Local CPU (`0 CU`) | `7/7` tests PASS, `11/11` fail-closed probes `rc=1`, `0` leakage hits across `15` frozen benchmarks (`1,200` target + `200` legacy contrast probes) | [PHASE0_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE0_RECEIPT.json) |
| **Phase 1 — Streaming Contrastive REAP** | Colab `RTX PRO 6000 Blackwell 96GB` | `48/48` layers pruned `512 → 440` (`256/256` core experts protected/layer), bit-exact `51.7B` PLE streaming (`320,001,536` rows in `~3 GiB` RAM), zero-shot `ΔPPL`: `9.8602 → 10.3490` (`+4.96%` pre-recovery) | [PHASE1_REAP_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_phase1_phase2/reap440_out/PHASE1_REAP_RECEIPT.json) |
| **Phase 2A — 4-bit NF4 QLoRA SFT** | Colab `RTX PRO 6000 Blackwell 96GB` | `66.96M` trainable LoRA params (`r=32, scale=2.0`, Attention GDN/QSA + Shared Expert; router/PLE/MTP/routed-experts frozen), `peak_vram=72.87 GiB`, `val_loss`: **`2.6321 → 0.9913`** (`val_ppl`: **`13.903 → 2.695`**) | [PHASE2_SFT_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_phase1_phase2/reap440_out/PHASE2_SFT_METRICS.json) |
| **Phase 2B — NLL-Anchored DivPO** | Colab `RTX PRO 6000 Blackwell 96GB` | `nll_weight=0.30`, `length_norm=True`, `lr=1e-6`, post-DivPO `val_loss`: **`0.9913 → 0.9565`** (`val_ppl`: **`2.695 → 2.602`**); `10/10` local SHA-256 match; Colab terminated (`$0.00/hr`) | [PHASE2_DIVPO_METRICS.json](file:///Users/billyribeiro/forge-flash-next-reap/artifacts_phase1_phase2/reap440_out/PHASE2_DIVPO_METRICS.json) |
| **Phase 3 — Local Streaming `oQh3` Export** | Local M3 Ultra (`0 CU`) | `372/372` DivPO LoRA pairs (`744` tensors) fused in FP32 (`scale=2.0`), `144` `oQh3` modules (`48L × 3`), `8-bit` Attention/Shared/HC/Embed/LM, `FP16/BF16` routers, unpruned `512E` `MTP`, `4-bit` SSD-offloaded `PLE` (`73.39 GiB` on disk across `84` shards, `261.66 GiB` free SSD) | [PHASE3_EXPORT_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_EXPORT_RECEIPT.json) |

---

## 2. Live `oMLX 0.8.4` (`:8000`) Certification Scoreboard

Verified live via [certify_live_omlx.py](file:///Users/billyribeiro/forge-flash-next-reap/scripts/certify_live_omlx.py) ([PHASE3_LIVE_CERTIFICATION_RECEIPT.json](file:///Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_LIVE_CERTIFICATION_RECEIPT.json)):

| Gate | Target | Live Measured Result | Status |
|---|---|---|---|
| **Resident RAM (`qwen4_ple_ssd_offload: true`)** | `~43.2 GiB` | **`43.48 GB`** (`52.88 GB` total co-resident with `forge-9b-v1_1b-6bit`) | **PASS** |
| **`oQh3` Native Kernel Load** | `144` modules / `48` layers | **`oQh: 144 modules loaded, producer fusion in 48 layers`** | **PASS** |
| **`qwen4_ple_ssd_offload` Active** | `mmap` | **`Qwen4-Exp PLE mode: mmap`** + `PLE gather-ahead active` | **PASS** |
| **Native `512E` Lightning `MTP` Active** | `mtp_num_experts: 512` (zero patches) | **`MTP path activated`** (`d1=85/93, d2=78/84, d3=59/70`, **`89.9%` accept**, **`3.33 tok/cycle`**) | **PASS** |
| **Steady-State Decode Throughput** | `>= 80 tok/s` | **`108.28 tok/s`** (`TTFT = 0.35s`, `320` completion tokens) | **PASS** |
| **`tool_smoke`** | `4/4` | **`4/4`** (`read_file`, `grep_search`, `run_command`, `write_file`) | **PASS** |
| **`tool3` (Parallel Fan-Out)** | `3/3` | **`3/3`** (2-way & 3-way parallel `tool_calls`) | **PASS** |
| **Domain Smoke (`Rust Ed 2024` + `Svelte 5`)** | `2/2` | **`2/2`** (idiomatic Axum `IntoResponse` + Svelte 5 `$state`/`$derived`/`onclick`, `0` legacy syntax) | **PASS** |
| **`forge doctor` Discovery** | `rc=0`, model listed | **`rc=0`**, `omlx_reachable: true`, `forge-flash-next-reap440-oQh3` in `available_models` | **PASS** |

### Verbatim `oMLX` `server.log` Proof
```text
2026-11-30 12:30:48,892 - omlx.patches.mlx_vlm_qwen4_exp_compat - INFO - [-] - Qwen4-Exp PLE mode for /Users/billyribeiro/models/forge-flash-next-reap440-oQh3: mmap
2026-11-30 12:30:48,892 - omlx.patches.mlx_vlm_qwen4_exp_compat - INFO - [-] - Qwen4-Exp Lightning MTP enabled for /Users/billyribeiro/models/forge-flash-next-reap440-oQh3 (checkpoint layout: mtp.)
2026-11-30 12:30:49,129 - omlx.oqh.loading - INFO - [-] - oQh: 144 modules loaded, producer fusion in 48 layers
2026-11-30 12:31:02,091 - omlx.utils.model_loading - INFO - [-] - activation dtype: bfloat16 -> float16 (2469 tensors)
2026-11-30 12:31:03,480 - omlx.engine_pool - INFO - [-] - Loaded model: forge-flash-next-reap440-oQh3 (actual: 43.48GB, local estimate: 45.77GB, full model: 77.06GB, total: 52.88GB)
2026-11-30 12:31:06,200 - omlx.patches.mlx_lm_mtp.batch_generator - INFO - [-] - MTP path activated for uid=0 (model has mtp_forward, batch=1, primed=24)
2026-11-30 12:32:06,763 - omlx.patches.mlx_lm_mtp.batch_generator - INFO - [-] - MTP[8] finish=length tokens=320 cycles=96 tok/cycle=3.33 accept=222/247 (89.9%) depth[d1=85/93,d2=78/84,d3=59/70] d0=3 emits[init=2,draft=222,bonus=71,verify=25] timing[backbone=2669.2ms mtp=142.0ms sample=2.9ms cache=42.4ms]
```

---

## 3. Exported Model SHA-256 & Rollback Safety
- **Exported Directory:** `/Users/billyribeiro/models/forge-flash-next-reap440-oQh3/` (`84` `.safetensors` shards, `73.39 GiB` total)
  - `config.json`: `bdbda9f27ddfce16c6ac8526a73bbda84b35b9171f042c6172033b15b01d3a6f` (`146,100` B)
  - `model.safetensors.index.json`: `5ac50269777078f1b1594ca8b7dc66edc357eb934276312ae5c391d91a4206a7` (`381,746` B)
  - `chat_template.jinja`: `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` (`9,004` B — **exact match to upstream HF**)
  - `tokenizer.json`: `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` (`12,809,320` B)
- **Settings Backup & Instant Rollback:** `~/.omlx/model_settings.json.bak_pre_flash_next_reap440_20261130` (`forge-27b-v1_1-6bit-mtp-vision` unpinned for RAM headroom under `80.0 GB` ceiling, untouched on disk).
- **Workspace Cleanliness:** `0` `__pycache__`/`.pyc` files in `/Users/billyribeiro/forge-flash-next-reap/`.
