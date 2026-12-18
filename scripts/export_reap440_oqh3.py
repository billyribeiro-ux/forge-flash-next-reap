#!/usr/bin/env python3
"""Disk-Safe Streaming REAP-440 + DivPO LoRA (scale=2.0 FP32) -> oMLX 0.8.4 oQh3 Exporter.

Outputs directly to /Users/billyribeiro/models/forge-flash-next-reap440-oQh3/:
  - Trunk Routed MoE Experts (48 layers x 440 experts): oQh3 (~3.05 bpw Walsh-Hadamard rotated)
  - Trunk Attention (36 GDN + 12 QSA), Shared Experts (48), Hyper-Connections, Embed, LM Head: 8-bit affine
    (with all 372 DivPO LoRA pairs / 744 tensors fused in FP32 at scale=2.0 before quantization)
  - Router gates, norms, conv1d, A_log, dt_bias, vision_tower: BF16/FP16 unquantized
  - 51.7B PLE N-gram table (128 shards on layers.1): 4-bit affine (group_size=32, ~31.5 GiB on disk,
    natively read via DiskBackedShardedEmbedding with qwen4_ple_ssd_offload: true)
  - Native 512-expert MTP head (31 tensors, mtp_num_experts: 512): preserved unpruned (4-bit experts, 8-bit attn/shared/fc)
  - Exact chat_template.jinja SHA-256 verified (af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375)
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key
from omlx import oq
from omlx.oqh import format as oqh_fmt
from omlx.oqh import quantize as oqh_q
from omlx.oqh import targets as oqh_targets

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
EXPECTED_CHAT_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
ARTIFACTS_DIR = ROOT / "artifacts_phase1_phase2" / "reap440_out"
MANIFEST_PATH = ARTIFACTS_DIR / "reap_440_manifest.json"
ADAPTER_PATH = ARTIFACTS_DIR / "adapter_divpo" / "adapter_model.safetensors"
CACHE_DIR = ROOT / "hf_export_cache"
OUT_DIR = Path("/Users/billyribeiro/models/forge-flash-next-reap440-oQh3")

LORA_SCALE = 2.0  # alpha=64 / r=32, use_rslora=False
_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")
_RTN_GRID_FAST = np.linspace(0.80, 1.20, 11)


def log(msg: str) -> None:
    print(f"[export_oqh3] {msg}", flush=True)


def disk_free_gib() -> float:
    return shutil.disk_usage(OUT_DIR.parent).free / (1024 ** 3)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_shard(filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            revision=REVISION,
            local_dir=str(CACHE_DIR),
        )
    )


def evict_cache(filenames: set[str]) -> None:
    for fn in filenames:
        p = CACHE_DIR / fn
        if p.exists():
            p.unlink()
    for cdir in (
        CACHE_DIR / ".cache",
        Path.home() / ".cache" / "huggingface" / "xet",
        Path.home() / ".cache" / "huggingface" / "hub",
    ):
        if cdir.exists():
            shutil.rmtree(cdir, ignore_errors=True)


def fast_oqh3_quantize(weight: mx.array, signs_key: str, block: int) -> tuple[mx.array, mx.array, mx.array]:
    """Bit-exact oMLX 0.8.4 oQh3 quantization (Walsh-Hadamard + MSE-optimal 3-bit row scales)."""
    in_dim = int(weight.shape[-1])
    lead = weight.shape[:-1]
    signs_f32 = mx.array(oqh_fmt.make_signs(signs_key, in_dim), dtype=mx.float32)

    # Chunk along expert axis (axis 0) for lean peak unified memory
    n_exp = int(weight.shape[0])
    chunk_sz = 64
    packed_parts = []
    rscale_parts = []
    step_base = oqh_q.level_step(3)
    center = 3.5  # (2**3 - 1) / 2
    one = mx.ones((1, 1, 1), dtype=mx.float32)
    zero = mx.zeros_like(one)
    gs = 64 if in_dim % 64 == 0 else 32

    for s in range(0, n_exp, chunk_sz):
        e = min(s + chunk_sz, n_exp)
        wr = oqh_q.rotate(weight[s:e], signs_f32, block)  # [c, rows, in_dim] fp32
        rms = mx.sqrt(mx.mean(wr * wr, axis=-1, keepdims=True) + 1e-12)
        best_err = mx.full(wr.shape[:-1], float("inf"), dtype=mx.float32)
        best_scale = mx.zeros(wr.shape[:-1], dtype=mx.float32)
        for f in _RTN_GRID_FAST:
            sc = rms * (step_base * float(f))
            q = mx.clip(mx.round(wr / sc + center), 0.0, 7.0)
            err = mx.sum((sc * (q - center) - wr) ** 2, axis=-1)
            better = err < best_err
            best_err = mx.where(better, err, best_err)
            best_scale = mx.where(better, sc[..., 0], best_scale)
        q_final = mx.clip(mx.round(wr / best_scale[..., None] + center), 0.0, 7.0)
        packed_c = oq._pack_affine_codes(q_final.reshape(-1, in_dim), one, zero, gs, 3).reshape(
            e - s, weight.shape[1], -1
        )
        rscale_c = best_scale.astype(mx.bfloat16)
        mx.eval(packed_c, rscale_c)
        packed_parts.append(packed_c)
        rscale_parts.append(rscale_c)
        del wr, rms, best_err, best_scale, q_final
        mx.clear_cache()

    packed = mx.concatenate(packed_parts, axis=0).reshape(*lead, -1)
    rscale = mx.concatenate(rscale_parts, axis=0).reshape(*lead)
    signs_out = signs_f32.reshape(-1, block).astype(mx.bfloat16)
    mx.eval(packed, rscale, signs_out)
    return packed, rscale, signs_out


def affine_quantize(weight: mx.array, bits: int, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array, int]:
    in_dim = int(weight.shape[-1])
    gs = group_size if (in_dim % group_size == 0) else 32
    assert in_dim % gs == 0, f"Cannot quantize in_dim={in_dim} with gs={gs}"
    w_q, scales, biases = mx.quantize(weight.astype(mx.bfloat16), group_size=gs, bits=bits, mode="affine")
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases, gs


def should_quantize_8bit(sanitized_key: str, tensor: mx.array) -> bool:
    if not sanitized_key.endswith(".weight") or tensor.ndim != 2:
        return False
    # Never quantize routers, norms, conv1d, vision tower, or PLE small conv/norm
    if any(
        tok in sanitized_key
        for tok in (
            ".mlp.gate.weight",
            "norm.weight",
            "layernorm.weight",
            "conv1d.weight",
            "vision_tower.",
            "ple.norm_",
            "ple.conv1d",
        )
    ):
        return False
    return int(tensor.shape[-1]) % 32 == 0 and int(tensor.shape[-1]) >= 64


def fuse_lora_if_present(
    sanitized_key: str,
    weight: mx.array,
    lora_pairs: dict[str, tuple[mx.array, mx.array]],
    fused_keys: set[str],
) -> mx.array:
    # sanitized_key: language_model.model.layers.{i}.linear_attn.in_proj_qkv.weight
    # adapter key prefix: layers.{i}.linear_attn.in_proj_qkv
    prefix = "language_model.model."
    if sanitized_key.startswith(prefix) and sanitized_key.endswith(".weight"):
        stem = sanitized_key[len(prefix) : -len(".weight")]
        if stem in lora_pairs:
            a_w, b_w = lora_pairs[stem]
            delta = (b_w.astype(mx.float32) @ a_w.astype(mx.float32)) * LORA_SCALE
            fused = (weight.astype(mx.float32) + delta).astype(mx.bfloat16)
            mx.eval(fused)
            fused_keys.add(stem)
            return fused
    return weight


def sanitize_and_fix_conv(key: str, val: mx.array) -> tuple[str, mx.array]:
    sk = sanitize_key(key)
    sk = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", sk)
    if "conv1d.weight" in sk and val.ndim == 3 and val.shape[-1] != 1:
        val = mx.moveaxis(val, 2, 1)
    return sk, val


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    free_gib = disk_free_gib()
    log(f"Starting Phase 3 Streaming Export -> {OUT_DIR} | Local SSD free: {free_gib:.1f} GiB")
    assert free_gib >= 95.0, f"Insufficient free SSD ({free_gib:.1f} GiB < 95 GiB)"

    # 1. Load REAP-440 manifest & DivPO LoRA adapter (744 tensors = 372 pairs)
    manifest = json.loads(MANIFEST_PATH.read_text())
    kept_map: dict[int, mx.array] = {
        int(k): mx.array(v, dtype=mx.int32) for k, v in manifest["kept_expert_indices"].items()
    }
    assert len(kept_map) == 48 and all(len(v) == 440 for v in kept_map.values())

    raw_lora = mx.load(str(ADAPTER_PATH))
    lora_pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k in raw_lora:
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            lora_pairs[stem] = (raw_lora[k], raw_lora[f"{stem}.lora_B"])
    assert len(lora_pairs) == 372, f"Expected 372 LoRA pairs, got {len(lora_pairs)}"
    fused_keys: set[str] = set()
    log(f"Loaded REAP-440 indices (48x440) and DivPO LoRA ({len(lora_pairs)} pairs, scale={LORA_SCALE})")

    # 2. Fetch HF index & metadata/tokenizer files
    idx_path = fetch_shard("model.safetensors.index.json")
    hf_weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    meta_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ]
    for mf in meta_files:
        p = fetch_shard(mf)
        shutil.copy2(p, OUT_DIR / mf)
    ct_sha = sha256_file(OUT_DIR / "chat_template.jinja")
    assert ct_sha == EXPECTED_CHAT_TEMPLATE_SHA256, f"chat_template.jinja SHA mismatch: {ct_sha}"
    log(f"Verified chat_template.jinja SHA-256 exact: {ct_sha[:16]}...")

    # Group HF shards by component
    layer_shards: dict[int, set[str]] = {i: set() for i in range(48)}
    ple_ngram_files: dict[str, list[tuple[int, str]]] = {}
    ple_small_shards: set[str] = set()
    mtp_shards: set[str] = set()
    vision_shards: set[str] = set()
    common_shards: set[str] = set()

    for k, sh in hf_weight_map.items():
        if ".ple.ple_embedding.ngram_embedding.shard_" in k:
            s_num = int(k.split("shard_")[1].split(".")[0])
            ple_ngram_files.setdefault(sh, []).append((s_num, k))
        elif ".ple." in k:
            ple_small_shards.add(sh)
        elif k.startswith("mtp."):
            mtp_shards.add(sh)
        elif k.startswith("model.visual."):
            vision_shards.add(sh)
        elif k.startswith("model.language_model.layers."):
            parts = k.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                layer_shards[int(parts[3])].add(sh)
        else:
            common_shards.add(sh)

    # Track output weight_map, quantization overrides, and omlx_oqh entries
    out_weight_map: dict[str, str] = {}
    quant_overrides: dict[str, dict[str, Any]] = {}
    oqh_entries: dict[str, dict[str, Any]] = {}

    def save_out_shard(shard_name: str, tensors: dict[str, mx.array]) -> None:
        mx.save_safetensors(str(OUT_DIR / shard_name), tensors)
        for tk in tensors:
            out_weight_map[tk] = shard_name
        mx.clear_cache()
        gc.collect()

    # 3. Export 48 Trunk Decoder Layers (REAP-440 slice + DivPO LoRA FP32 fusion + oQh3 / 8-bit)
    for l_idx in range(48):
        lt0 = time.time()
        shards_l = sorted(layer_shards[l_idx])
        prefix = f"model.language_model.layers.{l_idx}."
        raw_l: dict[str, mx.array] = {}
        for sh in shards_l:
            p = fetch_shard(sh)
            sd = mx.load(str(p))
            for k, v in sd.items():
                if k.startswith(prefix) and ".ple." not in k:
                    raw_l[k] = v
            del sd

        out_l: dict[str, mx.array] = {}
        kept_idx = kept_map[l_idx]

        # 3A. Routed Experts: slice 512 -> 440, split gate_up -> gate & up, quantize to oQh3
        gu_raw = raw_l.pop(f"{prefix}mlp.experts.gate_up_proj")
        down_raw = raw_l.pop(f"{prefix}mlp.experts.down_proj")
        gu_440 = gu_raw[kept_idx]
        down_440 = down_raw[kept_idx]
        gate_440, up_440 = mx.split(gu_440, 2, axis=-2)
        del gu_raw, down_raw, gu_440

        for proj_name, proj_w in (("gate_proj", gate_440), ("up_proj", up_440), ("down_proj", down_440)):
            mod_path = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj_name}"
            s_key, blk = oqh_targets.QWEN4_EXP.rotation(mod_path, int(proj_w.shape[-1]))
            packed, rscale, signs = fast_oqh3_quantize(proj_w, s_key, blk)
            out_l[f"{mod_path}.weight"] = packed
            out_l[f"{mod_path}.rscale"] = rscale
            out_l[f"{mod_path}.oqh_signs"] = signs
            oqh_entries[mod_path] = oqh_fmt.config_entry(3, blk, None)
        del gate_440, up_440, down_440

        # 3B. Router gate: slice 512 -> 440, keep FP16/BF16 unquantized
        router_w = raw_l.pop(f"{prefix}mlp.gate.weight")[kept_idx].astype(mx.bfloat16)
        out_l[f"language_model.model.layers.{l_idx}.mlp.gate.weight"] = router_w

        # 3C. Remaining dense layer weights: fuse DivPO LoRA (FP32 scale=2.0), 8-bit affine quantize
        for k, v in raw_l.items():
            sk, v = sanitize_and_fix_conv(k, v)
            v = fuse_lora_if_present(sk, v, lora_pairs, fused_keys)
            if should_quantize_8bit(sk, v):
                wq, sc, bi, gs = affine_quantize(v, bits=8, group_size=64)
                mod = sk[: -len(".weight")]
                out_l[f"{mod}.weight"] = wq
                out_l[f"{mod}.scales"] = sc
                out_l[f"{mod}.biases"] = bi
                quant_overrides[mod] = {"bits": 8, "group_size": gs, "mode": "affine"}
            else:
                out_l[sk] = v

        shard_name = f"trunk-layer-{l_idx:02d}.safetensors"
        save_out_shard(shard_name, out_l)
        del raw_l, out_l
        evict_cache(set(shards_l))
        log(f"Trunk layer {l_idx:02d}/47 exported -> {shard_name} ({time.time()-lt0:.1f}s) | fused_lora={len(fused_keys)}/372 | disk_free={disk_free_gib():.1f} GiB")

    assert len(fused_keys) == 372, f"Expected all 372 DivPO LoRA pairs fused, got {len(fused_keys)}"
    log("ALL 372/372 DivPO LoRA pairs (744 tensors) fused in FP32 at scale=2.0!")

    # 4. Export Common Dense Weights (embed_tokens, lm_head, hyper_connection_mixer, PLE small weights) + Vision
    log("Exporting common dense weights (8-bit), PLE small weights, and vision tower (BF16)...")
    common_out: dict[str, mx.array] = {}
    vision_out: dict[str, mx.array] = {}
    fetch_set = sorted(common_shards | ple_small_shards | vision_shards)
    for sh in fetch_set:
        p = fetch_shard(sh)
        sd = mx.load(str(p))
        for k, v in sd.items():
            if k.startswith("model.visual."):
                sk, v = sanitize_and_fix_conv(k, v)
                vision_out[sk] = v
            elif (k in hf_weight_map) and (
                (not k.startswith("model.language_model.layers.") and not k.startswith("mtp."))
                or (".ple." in k and ".ngram_embedding.shard_" not in k)
            ):
                sk, v = sanitize_and_fix_conv(k, v)
                if should_quantize_8bit(sk, v):
                    wq, sc, bi, gs = affine_quantize(v, bits=8, group_size=64)
                    mod = sk[: -len(".weight")]
                    common_out[f"{mod}.weight"] = wq
                    common_out[f"{mod}.scales"] = sc
                    common_out[f"{mod}.biases"] = bi
                    quant_overrides[mod] = {"bits": 8, "group_size": gs, "mode": "affine"}
                else:
                    common_out[sk] = v
        del sd
    # Add required shared PLE weight_scale = 1.0
    common_out["language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = mx.ones((1,), dtype=mx.bfloat16)
    save_out_shard("common-and-ple-meta.safetensors", common_out)
    save_out_shard("vision-tower.safetensors", vision_out)
    del common_out, vision_out
    evict_cache(set(fetch_set))

    # 5. Export Native 512-Expert MTP Head (31 tensors, unpruned!)
    log(f"Exporting frozen 512-expert MTP head across {len(mtp_shards)} shards...")
    mtp_raw: dict[str, mx.array] = {}
    for sh in sorted(mtp_shards):
        p = fetch_shard(sh)
        sd = mx.load(str(p))
        for k, v in sd.items():
            if k.startswith("mtp."):
                mtp_raw[k] = v
        del sd
        evict_cache({sh})

    mtp_out: dict[str, mx.array] = {}
    # Split MTP 512-expert gate_up_proj -> switch_mlp.{gate_proj, up_proj} & down_proj -> 4-bit affine
    mtp_gu = mtp_raw.pop("mtp.layers.0.mlp.experts.gate_up_proj")
    mtp_down = mtp_raw.pop("mtp.layers.0.mlp.experts.down_proj")
    mtp_gate, mtp_up = mx.split(mtp_gu, 2, axis=-2)
    del mtp_gu
    for pn, pw in (("gate_proj", mtp_gate), ("up_proj", mtp_up), ("down_proj", mtp_down)):
        mod = f"mtp.layers.0.mlp.switch_mlp.{pn}"
        wq, sc, bi, gs = affine_quantize(pw, bits=4, group_size=64)
        mtp_out[f"{mod}.weight"] = wq
        mtp_out[f"{mod}.scales"] = sc
        mtp_out[f"{mod}.biases"] = bi
        quant_overrides[mod] = {"bits": 4, "group_size": gs, "mode": "affine"}
    del mtp_gate, mtp_up, mtp_down

    for k, v in mtp_raw.items():
        sk, v = sanitize_and_fix_conv(k, v)
        if should_quantize_8bit(sk, v):
            wq, sc, bi, gs = affine_quantize(v, bits=8, group_size=64)
            mod = sk[: -len(".weight")]
            mtp_out[f"{mod}.weight"] = wq
            mtp_out[f"{mod}.scales"] = sc
            mtp_out[f"{mod}.biases"] = bi
            quant_overrides[mod] = {"bits": 8, "group_size": gs, "mode": "affine"}
        else:
            mtp_out[sk] = v
    save_out_shard("mtp-head-512e.safetensors", mtp_out)
    del mtp_raw, mtp_out
    log(f"MTP 512-expert head exported cleanly | disk_free={disk_free_gib():.1f} GiB")

    # 6. Stream 33 PLE N-gram Shards (128 logical shards -> 4-bit affine group_size=32 for SSD mmap)
    ordered_ple_files = sorted(ple_ngram_files.items(), key=lambda kv: min(x[0] for x in kv[1]))
    log(f"Streaming {len(ordered_ple_files)} PLE files (128 shards) -> 4-bit affine (gs=32) for SSD mmap...")
    for f_i, (sh, s_list) in enumerate(ordered_ple_files):
        pt0 = time.time()
        p = fetch_shard(sh)
        sd = mx.load(str(p))
        ple_out: dict[str, mx.array] = {}
        for s_num, k in sorted(s_list, key=lambda x: x[0]):
            w_sh = sd[k]  # [rows, 160] bf16
            wq, sc, bi, gs = affine_quantize(w_sh, bits=4, group_size=32)
            mod = f"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{s_num}"
            ple_out[f"{mod}.weight"] = wq
            ple_out[f"{mod}.scales"] = sc
            ple_out[f"{mod}.biases"] = bi
            quant_overrides[mod] = {"bits": 4, "group_size": gs, "mode": "affine"}
        del sd
        save_out_shard(f"ple-ngram-{f_i:02d}.safetensors", ple_out)
        del ple_out
        evict_cache({sh})
        if (f_i + 1) % 6 == 0 or (f_i + 1) == len(ordered_ple_files):
            log(f"PLE file {f_i+1:02d}/{len(ordered_ple_files)} exported ({time.time()-pt0:.1f}s) | disk_free={disk_free_gib():.1f} GiB")

    # 7. Write config.json & model.safetensors.index.json
    cfg = json.loads((ARTIFACTS_DIR / "config.json").read_text())
    cfg["text_config"]["num_experts"] = 440
    cfg["text_config"]["mtp_num_experts"] = 512
    cfg["text_config"]["mtp_num_experts_per_tok"] = 10
    cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine", **quant_overrides}
    cfg["omlx_oqh"] = {"version": 1, "tensors": oqh_entries}
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in OUT_DIR.glob("*.safetensors"))
    (OUT_DIR / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Clean temp cache dir
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR, ignore_errors=True)

    receipt = {
        "model_dir": str(OUT_DIR),
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024 ** 3), 2),
        "oqh3_modules": len(oqh_entries),
        "quant_overrides": len(quant_overrides),
        "lora_pairs_fused": len(fused_keys),
        "chat_template_sha256": ct_sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gib": round(disk_free_gib(), 2),
    }
    (ROOT / "reports" / "PHASE3_EXPORT_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    log(f"PHASE 3 EXPORT COMPLETE! {json.dumps(receipt, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
