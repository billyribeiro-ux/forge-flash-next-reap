#!/usr/bin/env python3
"""Ultra-fast (~45s, 0 GB download) Local Delta-Fuse for FORGE-MAPLE-MIGHTY (`r=128`, zero-dilution DivPO).

Reuses ALL untouched components from /Users/billyribeiro/models/forge-flash-next-reap440-v1_2-oQh3/:
  - 33 PLE shards, mtp-head-512e, vision-tower, common-and-ple-meta, tokenizer & chat_template.jinja (hardlinked)
  - 144/144 already-refined oQe routed-expert oQh3 modules (bit-exact preserved)
  - All non-LoRA trunk tensors (norms, conv1d, router gates: bit-exact preserved)

For all 372 LoRA target matrices across 48 trunk layers:
  W_base_est = dequantize_8bit(W_v12_q, scales, biases) - 2.0 * (B_v12 @ A_v12)  [FP32]
  W_mighty   = W_base_est + 2.0 * (B_v11 @ A_v11)                              [FP32]
  Assert 0 NaN/Inf, re-quantize to 8-bit affine (preserving exact group_size).

Outputs atomically to /Users/billyribeiro/models/forge-mighty/ and writes
/Users/billyribeiro/forge-flash-next-reap/reports/PHASE3_FORGE_MAPLE_MIGHTY_V2_EXPORT_RECEIPT.json.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import mlx.core as mx

EXPECTED_CHAT_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"
LORA_SCALE = 2.0

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
SRC_MODEL = Path("/Users/billyribeiro/models/forge-mighty")
OUT_MODEL = Path("/Users/billyribeiro/models/forge-maple-mighty")
OLD_ADAPTER = ROOT / "artifacts_v1_1" / "adapter_divpo_v1_1" / "adapter_model.safetensors"
NEW_ADAPTER = ROOT / "artifacts_maple_v2" / "adapter_divpo_maple" / "adapter_model.safetensors"
RECEIPT_PATH = ROOT / "reports" / "PHASE3_FORGE_MAPLE_MIGHTY_V2_EXPORT_RECEIPT.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hardlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_lora_pairs(path: Path) -> dict[str, tuple[mx.array, mx.array]]:
    raw = mx.load(str(path))
    pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw.items():
        if not bool(mx.all(mx.isfinite(v)).item()):
            raise RuntimeError(f"FAIL_CLOSED: Non-finite LoRA tensor {k} in {path}")
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            pairs[stem] = (v, raw[f"{stem}.lora_B"])
    assert len(pairs) == 372, f"Expected 372 LoRA pairs in {path}, got {len(pairs)}"
    return pairs


def main() -> int:
    t0 = time.time()
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    # Clean any stale hf_v1_2_export_cache from earlier interrupted download
    stale_cache = ROOT / "hf_v1_2_export_cache"
    if stale_cache.exists():
        shutil.rmtree(stale_cache, ignore_errors=True)

    old_lora = load_lora_pairs(OLD_ADAPTER)
    new_lora = load_lora_pairs(NEW_ADAPTER)
    assert set(old_lora.keys()) == set(new_lora.keys()), "LoRA stem sets mismatch"
    print(f"[forge_mighty_fuse] Loaded old (v1.1, r=128) & new (maple, r=128) LoRA adapters: 372 pairs each, 0 NaN/Inf", flush=True)

    # Hardlink untouched shards & metadata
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
        "config.json",
    ]
    preserved_shas: dict[str, str] = {}
    for fn in untouched_shards + meta_files:
        src_p = SRC_MODEL / fn
        assert src_p.is_file(), f"Missing source file: {src_p}"
        dst_p = OUT_MODEL / fn
        if src_p.resolve() != dst_p.resolve():
            hardlink_or_copy(src_p, dst_p)
        if fn in ("mtp-head-512e.safetensors", "vision-tower.safetensors", "common-and-ple-meta.safetensors", "chat_template.jinja"):
            preserved_shas[fn] = sha256_file(dst_p)

    ct_sha = preserved_shas["chat_template.jinja"]
    assert ct_sha == EXPECTED_CHAT_TEMPLATE_SHA256, f"chat_template SHA mismatch: {ct_sha}"

    src_cfg = json.loads((SRC_MODEL / "config.json").read_text(encoding="utf-8"))
    quant_cfg = src_cfg.get("quantization", {})
    src_index = json.loads((SRC_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    out_weight_map: dict[str, str] = dict(src_index["weight_map"])

    fused_keys: set[str] = set()
    oqh_preserved = 0
    max_delta_abs = 0.0

    for l_idx in range(48):
        lt0 = time.time()
        shard_name = f"trunk-layer-{l_idx:02d}.safetensors"
        trunk = mx.load(str(SRC_MODEL / shard_name))
        out_l: dict[str, mx.array] = {}

        # Count preserved oQe-refined oQh3 modules
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mp = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj}.weight"
            assert mp in trunk, f"Missing oQh3 tensor {mp}"
            oqh_preserved += 1

        # Identify LoRA target modules in this layer
        layer_stems = [s for s in new_lora if s.startswith(f"layers.{l_idx}.")]
        mod_prefixes = {f"language_model.model.{s}": s for s in layer_stems}

        # Copy all non-target tensors bit-exact
        skip_keys: set[str] = set()
        for mod in mod_prefixes:
            skip_keys.update((f"{mod}.weight", f"{mod}.scales", f"{mod}.biases"))
        for k, v in trunk.items():
            if k not in skip_keys:
                out_l[k] = v

        # Delta-fuse each LoRA target in FP32 and re-quantize to 8-bit affine
        for mod, stem in mod_prefixes.items():
            q_info = quant_cfg.get(mod, {"bits": 8, "group_size": 64, "mode": "affine"})
            bits = int(q_info.get("bits", 8))
            gs = int(q_info.get("group_size", 64))
            mode = str(q_info.get("mode", "affine"))

            w_old_f32 = mx.dequantize(
                trunk[f"{mod}.weight"],
                trunk[f"{mod}.scales"],
                trunk[f"{mod}.biases"],
                group_size=gs,
                bits=bits,
                mode=mode,
            ).astype(mx.float32)

            a_old, b_old = old_lora[stem]
            a_new, b_new = new_lora[stem]
            delta_old = (b_old.astype(mx.float32) @ a_old.astype(mx.float32)) * LORA_SCALE
            delta_new = (b_new.astype(mx.float32) @ a_new.astype(mx.float32)) * LORA_SCALE
            net_delta = delta_new - delta_old
            w_new_f32 = w_old_f32 + net_delta

            if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
                raise RuntimeError(f"FAIL_CLOSED: Non-finite fused weight for {stem}")
            d_max = float(mx.max(mx.abs(net_delta)).item())
            if d_max > max_delta_abs:
                max_delta_abs = d_max

            wq, sc, bi = mx.quantize(w_new_f32.astype(mx.bfloat16), group_size=gs, bits=bits, mode=mode)
            mx.eval(wq, sc, bi)
            out_l[f"{mod}.weight"] = wq
            out_l[f"{mod}.scales"] = sc
            out_l[f"{mod}.biases"] = bi
            fused_keys.add(stem)

        tmp_shard = OUT_MODEL / f"{shard_name}.tmp.safetensors"
        mx.save_safetensors(str(tmp_shard), out_l)
        os.replace(tmp_shard, OUT_MODEL / shard_name)
        del trunk, out_l
        mx.clear_cache()
        gc.collect()
        if (l_idx + 1) % 8 == 0 or l_idx == 47:
            print(
                f"[forge_mighty_fuse] Layer {l_idx:02d}/47 DONE ({time.time()-lt0:.2f}s) "
                f"| fused={len(fused_keys)}/372 | oQh3_preserved={oqh_preserved}/144 | max_|delta|={max_delta_abs:.5f}",
                flush=True,
            )

    assert len(fused_keys) == 372, f"Expected 372 fused keys, got {len(fused_keys)}"
    assert oqh_preserved == 144, f"Expected 144 oQh3 preserved, got {oqh_preserved}"

    total_bytes = sum(p.stat().st_size for p in OUT_MODEL.glob("*.safetensors"))
    (OUT_MODEL / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_dir": str(OUT_MODEL),
        "source_oqh3_dir": str(SRC_MODEL),
        "old_adapter_sha256": sha256_file(OLD_ADAPTER),
        "new_adapter_sha256": sha256_file(NEW_ADAPTER),
        "shard_count": len(list(OUT_MODEL.glob("*.safetensors"))),
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024**3), 2),
        "lora_pairs_delta_fused": len(fused_keys),
        "oqh3_oqe_modules_preserved": oqh_preserved,
        "max_net_delta_abs": round(max_delta_abs, 6),
        "chat_template_sha256": ct_sha,
        "preserved_untouched_sha256": preserved_shas,
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gib": round(shutil.disk_usage(OUT_MODEL.parent).free / (1024**3), 2),
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[forge_mighty_fuse] COMPLETE in {receipt['elapsed_sec']}s! receipt={RECEIPT_PATH}", flush=True)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
