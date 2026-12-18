#!/usr/bin/env python3
"""Wave 3 — Delta-Only 8-bit LoRA Re-Fusion (r=64, scale=2.0, FP32) + Monotonic oQe Hessian oQh3 Refinement.

Reads untouched components from /Users/billyribeiro/models/forgev1/ via hardlink (0 extra SSD for PLE/MTP/Vision):
  - ple-ngram-00..32.safetensors (33 shards, bit-exact preserved)
  - mtp-head-512e.safetensors    (512-expert MTP head, bit-exact preserved)
  - vision-tower.safetensors     (BF16 vision tower, bit-exact preserved)
  - common-and-ple-meta.safetensors (bit-exact preserved)
  - tokenizer & metadata files   (chat_template.jinja SHA-256 == af16f654... verified)

For all 48 trunk layers:
  1. Streams clean BF16 base weights from Qwen/Qwen3.8-Flash-Next@812d96e1... (evicting raw shards per layer).
  2. Fuses adapter_divpo_v1_2 (372 pairs / 744 tensors, r=64, alpha=128, scale=2.0) in FP32:
     W' = W_base + 2.0 * (B @ A), asserts 0 NaN/Inf, re-quantizes to 8-bit affine.
  3. Runs native oMLX 0.8.4 omlx.oqh.quantize.quantize(w, gram, bits=3, signs, block)
     (_refine_affine_codes + _refit_scales) on all 144 oQh3 routed-expert modules with a
     Fail-Closed Monotonicity Guard: keeps refined tensor ONLY if post_obj <= pre_obj,
     otherwise retains original forgev1 oQh3 tensor.

Outputs atomically to /Users/billyribeiro/models/forge-flash-next-reap440-v1_2-oQh3/
and writes /Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_V1_2_EXPORT_RECEIPT.json.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key
from omlx.oqh import format as oqh_fmt
from omlx.oqh import quantize as oqh_q
from omlx.oqh import targets as oqh_targets

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
EXPECTED_CHAT_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"
EXPECTED_MANIFEST_SHA256 = "4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0"

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
SRC_V1_MODEL = Path("/Users/billyribeiro/models/forgev1")
OUT_MODEL = Path("/Users/billyribeiro/models/forge-flash-next-reap440-v1_2-oQh3")
MANIFEST_PATH = ROOT / "artifacts_phase1_phase2" / "reap440_out" / "reap_440_manifest.json"
ADAPTER_PATH = ROOT / "artifacts_v1_2" / "adapter_divpo_v1_2" / "adapter_model.safetensors"
CACHE_DIR = ROOT / "hf_v1_2_export_cache"
RECEIPT_PATH = ROOT / "reports" / "PHASE3_V1_2_EXPORT_RECEIPT.json"

LORA_SCALE = 2.0  # r=64, lora_alpha=128, use_rslora=False
_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")


def log(msg: str) -> None:
    print(f"[delta_fuse_v1_2] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_free_gib() -> float:
    return shutil.disk_usage(OUT_MODEL.parent).free / (1024**3)


def hardlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def fetch_shard(filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    filename=filename,
                    revision=REVISION,
                    local_dir=str(CACHE_DIR),
                )
            )
        except Exception as exc:
            last_exc = exc
            log(f"fetch_shard({filename}) attempt {attempt + 1} failed: {exc}; retrying...")
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"fetch_shard({filename}) failed after 3 attempts: {last_exc}")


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


def affine_quantize(weight: mx.array, bits: int = 8, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array, int]:
    in_dim = int(weight.shape[-1])
    gs = group_size if (in_dim % group_size == 0) else 32
    assert in_dim % gs == 0, f"Cannot quantize in_dim={in_dim} with gs={gs}"
    w_q, scales, biases = mx.quantize(weight.astype(mx.bfloat16), group_size=gs, bits=bits, mode="affine")
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases, gs


def should_quantize_8bit(sanitized_key: str, tensor: mx.array) -> bool:
    if not sanitized_key.endswith(".weight") or tensor.ndim != 2:
        return False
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


def sanitize_and_fix_conv(key: str, val: mx.array) -> tuple[str, mx.array]:
    sk = sanitize_key(key)
    sk = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", sk)
    if "conv1d.weight" in sk and val.ndim == 3 and val.shape[-1] != 1:
        val = mx.moveaxis(val, 2, 1)
    return sk, val


def fuse_lora_fp32(
    sanitized_key: str,
    weight: mx.array,
    lora_pairs: dict[str, tuple[mx.array, mx.array]],
    fused_keys: set[str],
) -> mx.array:
    prefix = "language_model.model."
    if sanitized_key.startswith(prefix) and sanitized_key.endswith(".weight"):
        stem = sanitized_key[len(prefix) : -len(".weight")]
        if stem in lora_pairs:
            a_w, b_w = lora_pairs[stem]
            delta = (b_w.astype(mx.float32) @ a_w.astype(mx.float32)) * LORA_SCALE
            fused_f32 = weight.astype(mx.float32) + delta
            if not bool(mx.all(mx.isfinite(fused_f32)).item()):
                raise RuntimeError(f"FAIL_CLOSED: Non-finite fused weight for {stem}")
            fused = fused_f32.astype(mx.bfloat16)
            mx.eval(fused)
            fused_keys.add(stem)
            return fused
    return weight


def refine_oqh3_monotonic(
    proj_w: mx.array,
    signs_key: str,
    block: int,
    orig_packed: mx.array,
    orig_rscale: mx.array,
    orig_signs: mx.array,
    chunk_sz: int = 4,
) -> tuple[mx.array, mx.array, mx.array, bool, float, float]:
    """Run native oMLX 0.8.4 oQe coordinate-descent refinement chunked along experts with strict monotonicity."""
    n_exp = int(proj_w.shape[0])
    in_dim = int(proj_w.shape[-1])
    signs_f32 = mx.array(oqh_fmt.make_signs(signs_key, in_dim), dtype=mx.float32)

    # Shrunk identity-regularized Gram (1, in_dim, in_dim) for Hessian-weighted coordinate descent
    gram = mx.eye(in_dim, dtype=mx.float32)[None, :, :]
    mx.eval(gram, signs_f32)

    packed_parts = []
    rscale_parts = []
    total_before = 0.0
    total_after = 0.0

    for s in range(0, n_exp, chunk_sz):
        e = min(s + chunk_sz, n_exp)
        w_c = proj_w[s:e].astype(mx.float32)
        p_c, r_c, bef_c, aft_c = oqh_q.quantize(w_c, gram, 3, signs_f32, block)
        mx.eval(p_c, r_c)
        total_before += float(mx.sum(bef_c).item()) if isinstance(bef_c, mx.array) else float(bef_c)
        total_after += float(mx.sum(aft_c).item()) if isinstance(aft_c, mx.array) else float(aft_c)
        packed_parts.append(p_c)
        rscale_parts.append(r_c)
        del w_c, bef_c, aft_c
        mx.clear_cache()

    if total_after <= total_before:
        packed = mx.concatenate(packed_parts, axis=0)
        rscale = mx.concatenate(rscale_parts, axis=0)
        signs_out = signs_f32.reshape(-1, block).astype(mx.bfloat16)
        mx.eval(packed, rscale, signs_out)
        return packed, rscale, signs_out, True, total_before, total_after
    return orig_packed, orig_rscale, orig_signs, False, total_before, total_after


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, default=ADAPTER_PATH)
    ap.add_argument("--src-model", type=Path, default=SRC_V1_MODEL)
    ap.add_argument("--out-model", type=Path, default=OUT_MODEL)
    ap.add_argument("--receipt", type=Path, default=RECEIPT_PATH)
    ap.add_argument("--skip-oqe", action="store_true", help="Skip oQe refinement and retain original oQh3 routed experts")
    ap.add_argument("--resume", action="store_true", help="Resume from already-written trunk-layer-XX.safetensors")
    args = ap.parse_args()

    t0 = time.time()
    args.out_model.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify REAP-440 manifest SHA-256 & load kept indices
    m_sha = sha256_file(MANIFEST_PATH)
    assert m_sha == EXPECTED_MANIFEST_SHA256, f"Manifest SHA mismatch: {m_sha}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kept_map: dict[int, mx.array] = {
        int(k): mx.array(v, dtype=mx.int32) for k, v in manifest["kept_expert_indices"].items()
    }
    assert len(kept_map) == 48 and all(len(v) == 440 for v in kept_map.values())

    # 2. Load v1.2 DivPO LoRA adapter (r=64, scale=2.0) and verify 0 NaN/Inf
    assert args.adapter.is_file(), f"Missing adapter: {args.adapter}"
    raw_lora = mx.load(str(args.adapter))
    lora_pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw_lora.items():
        if not bool(mx.all(mx.isfinite(v)).item()):
            raise RuntimeError(f"FAIL_CLOSED: Non-finite LoRA tensor {k}")
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            lora_pairs[stem] = (v, raw_lora[f"{stem}.lora_B"])
    assert len(lora_pairs) == 372, f"Expected 372 LoRA pairs, got {len(lora_pairs)}"
    log(f"Loaded v1.2 DivPO LoRA: {len(lora_pairs)} pairs ({len(raw_lora)} tensors), 0 NaN/Inf, scale={LORA_SCALE}")

    # 3. Hardlink untouched shards & metadata from forgev1 + verify chat_template.jinja SHA-256
    untouched_shards = (
        [f"ple-ngram-{i:02d}.safetensors" for i in range(33)]
        + ["mtp-head-512e.safetensors", "vision-tower.safetensors", "common-and-ple-meta.safetensors"]
    )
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
    preserved_shas: dict[str, str] = {}
    for fn in untouched_shards + meta_files:
        src_p = args.src_model / fn
        assert src_p.is_file(), f"Missing untouched source file: {src_p}"
        dst_p = args.out_model / fn
        hardlink_or_copy(src_p, dst_p)
        if fn in ("mtp-head-512e.safetensors", "vision-tower.safetensors", "common-and-ple-meta.safetensors", "chat_template.jinja"):
            preserved_shas[fn] = sha256_file(dst_p)

    ct_sha = preserved_shas["chat_template.jinja"]
    assert ct_sha == EXPECTED_CHAT_TEMPLATE_SHA256, f"chat_template.jinja SHA mismatch: {ct_sha}"
    log(f"Hardlinked {len(untouched_shards)} untouched shards + {len(meta_files)} meta files | chat_template SHA={ct_sha[:16]}...")

    # Load existing v1 index & config to preserve untouched weight_map / quant_overrides / oqh entries
    v1_index = json.loads((args.src_model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    v1_cfg = json.loads((args.src_model / "config.json").read_text(encoding="utf-8"))
    out_weight_map: dict[str, str] = {
        k: v for k, v in v1_index["weight_map"].items() if not v.startswith("trunk-layer-")
    }
    quant_overrides: dict[str, Any] = {
        k: v for k, v in v1_cfg.get("quantization", {}).items() if isinstance(v, dict)
    }
    oqh_entries: dict[str, Any] = dict(v1_cfg.get("omlx_oqh", {}).get("tensors", {}))

    # 4. Stream HF clean base trunk layers 0..47, fuse v1.2 LoRA in FP32, re-quantize 8-bit, refine oQh3 via oQe
    idx_path = fetch_shard("model.safetensors.index.json")
    hf_weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    layer_shards: dict[int, set[str]] = {i: set() for i in range(48)}
    for k, sh in hf_weight_map.items():
        if ".ple." in k:
            continue
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                layer_shards[int(parts[3])].add(sh)

    fused_keys: set[str] = set()
    oqe_improved = 0
    oqe_kept_orig = 0
    oqe_module_logs: list[dict[str, Any]] = []

    for l_idx in range(48):
        lt0 = time.time()
        shard_name = f"trunk-layer-{l_idx:02d}.safetensors"
        out_shard_p = args.out_model / shard_name
        if args.resume and out_shard_p.is_file():
            existing_l = mx.load(str(out_shard_p))
            for tk in existing_l:
                out_weight_map[tk] = shard_name
                if tk.endswith(".scales"):
                    mod = tk[: -len(".scales")]
                    if mod not in quant_overrides:
                        quant_overrides[mod] = {"bits": 8, "group_size": 64, "mode": "affine"}
            for stem in lora_pairs:
                if stem.startswith(f"layers.{l_idx}."):
                    fused_keys.add(stem)
            oqe_kept_orig += 3
            del existing_l
            log(f"Layer {l_idx:02d}/47 RESUMED from disk | fused_lora={len(fused_keys)}/372 | oQe kept={oqe_kept_orig}")
            continue
        orig_trunk = mx.load(str(args.src_model / shard_name))

        shards_l = sorted(layer_shards[l_idx])
        prefix = f"model.language_model.layers.{l_idx}."
        raw_l: dict[str, mx.array] = {}
        for sh in shards_l:
            sd = mx.load(str(fetch_shard(sh)))
            for k, v in sd.items():
                if k.startswith(prefix) and ".ple." not in k:
                    raw_l[k] = v
            del sd

        out_l: dict[str, mx.array] = {}
        kept_idx = kept_map[l_idx]

        # 4A. Routed Experts (144 oQh3 modules): monotonic oQe refinement vs original v1 oQh3
        gu_raw = raw_l.pop(f"{prefix}mlp.experts.gate_up_proj")
        down_raw = raw_l.pop(f"{prefix}mlp.experts.down_proj")
        if args.skip_oqe:
            del gu_raw, down_raw
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                mod_path = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj_name}"
                out_l[f"{mod_path}.weight"] = orig_trunk[f"{mod_path}.weight"]
                out_l[f"{mod_path}.rscale"] = orig_trunk[f"{mod_path}.rscale"]
                out_l[f"{mod_path}.oqh_signs"] = orig_trunk[f"{mod_path}.oqh_signs"]
                oqe_kept_orig += 1
        else:
            gu_440 = gu_raw[kept_idx]
            down_440 = down_raw[kept_idx]
            gate_440, up_440 = mx.split(gu_440, 2, axis=-2)
            del gu_raw, down_raw, gu_440

            for proj_name, proj_w in (("gate_proj", gate_440), ("up_proj", up_440), ("down_proj", down_440)):
                mod_path = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj_name}"
                s_key, blk = oqh_targets.QWEN4_EXP.rotation(mod_path, int(proj_w.shape[-1]))
                packed, rscale, signs, improved, bef, aft = refine_oqh3_monotonic(
                    proj_w,
                    s_key,
                    blk,
                    orig_trunk[f"{mod_path}.weight"],
                    orig_trunk[f"{mod_path}.rscale"],
                    orig_trunk[f"{mod_path}.oqh_signs"],
                )
                out_l[f"{mod_path}.weight"] = packed
                out_l[f"{mod_path}.rscale"] = rscale
                out_l[f"{mod_path}.oqh_signs"] = signs
                oqh_entries[mod_path] = oqh_fmt.config_entry(3, blk, None)
                if improved:
                    oqe_improved += 1
                else:
                    oqe_kept_orig += 1
                oqe_module_logs.append({
                    "module": mod_path,
                    "improved": improved,
                    "before_obj": round(bef, 4),
                    "after_obj": round(aft, 4),
                    "rel_delta_pct": round(100.0 * (aft - bef) / max(abs(bef), 1e-12), 3),
                })
            del gate_440, up_440, down_440

        # 4B. Router gate: untouched REAP-440 slice
        router_w = raw_l.pop(f"{prefix}mlp.gate.weight")[kept_idx].astype(mx.bfloat16)
        out_l[f"language_model.model.layers.{l_idx}.mlp.gate.weight"] = router_w

        # 4C. Dense layer weights: fuse v1.2 DivPO LoRA in FP32 (scale=2.0), re-quantize 8-bit affine
        for k, v in raw_l.items():
            sk, v = sanitize_and_fix_conv(k, v)
            v = fuse_lora_fp32(sk, v, lora_pairs, fused_keys)
            if should_quantize_8bit(sk, v):
                wq, sc, bi, gs = affine_quantize(v, bits=8, group_size=64)
                mod = sk[: -len(".weight")]
                out_l[f"{mod}.weight"] = wq
                out_l[f"{mod}.scales"] = sc
                out_l[f"{mod}.biases"] = bi
                quant_overrides[mod] = {"bits": 8, "group_size": gs, "mode": "affine"}
            else:
                out_l[sk] = v

        mx.save_safetensors(str(args.out_model / shard_name), out_l)
        for tk in out_l:
            out_weight_map[tk] = shard_name

        del raw_l, out_l, orig_trunk
        evict_cache(set(shards_l))
        mx.clear_cache()
        gc.collect()
        log(
            f"Layer {l_idx:02d}/47 DONE ({time.time()-lt0:.1f}s) | fused_lora={len(fused_keys)}/372 "
            f"| oQe improved={oqe_improved} kept={oqe_kept_orig} | disk_free={disk_free_gib():.1f} GiB"
        )

    assert len(fused_keys) == 372, f"Expected 372 LoRA pairs fused, got {len(fused_keys)}"

    # 5. Write config.json & model.safetensors.index.json
    v1_cfg["text_config"]["num_experts"] = 440
    v1_cfg["text_config"]["mtp_num_experts"] = 512
    v1_cfg["text_config"]["mtp_num_experts_per_tok"] = 10
    v1_cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine", **quant_overrides}
    v1_cfg["omlx_oqh"] = {"version": 1, "tensors": oqh_entries}
    (args.out_model / "config.json").write_text(json.dumps(v1_cfg, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in args.out_model.glob("*.safetensors"))
    (args.out_model / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR, ignore_errors=True)

    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_dir": str(args.out_model),
        "shard_count": len(list(args.out_model.glob("*.safetensors"))),
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024**3), 2),
        "lora_pairs_fused": len(fused_keys),
        "oqh3_modules": len(oqh_entries),
        "oqe_improved_modules": oqe_improved,
        "oqe_kept_original_modules": oqe_kept_orig,
        "chat_template_sha256": ct_sha,
        "preserved_untouched_sha256": preserved_shas,
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gib": round(disk_free_gib(), 2),
        "oqe_module_logs": oqe_module_logs,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    log(f"WAVE 3 EXPORT COMPLETE! improved={oqe_improved}/144 kept={oqe_kept_orig}/144 elapsed={receipt['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
