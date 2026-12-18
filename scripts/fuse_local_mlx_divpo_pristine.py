#!/usr/bin/env python3
"""45-second Pristine-BF16 Fusion of `maple_v2 (r=128) + local_mlx_divpo (r=16)` into `/Users/billyribeiro/models/forge-almighty/`.

Reads cached pristine BF16 base weights from `/tmp/qwen38_pristine_base_372/` (0 network, 0 CU,
0 8-bit round-trip drift) and fuses:
    W_new_f32 = W_base_bf16_f32 + delta_maple_v2_f32 + gamma * delta_local_mlx_divpo_f32
Preserves 144/144 oQe routed experts, MTP, PLE, vision tower, and chat_template.jinja bit-exact.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import mlx.core as mx  # type: ignore[import-not-found]

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
SRC_MODEL = Path("/Users/billyribeiro/models/forge-almighty")
OUT_MODEL = Path("/Users/billyribeiro/models/forge-almighty")
BASE_CACHE = Path("/tmp/qwen38_pristine_base_372")
MAPLE_ADAPTER = ROOT / "artifacts_maple_v2" / "adapter_divpo_maple" / "adapter_model.safetensors"
RECEIPT_PATH = ROOT / "reports" / "PHASE3_FORGE_ALMIGHTY_EXPORT_RECEIPT.json"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lora_pairs(path: Path) -> dict[str, tuple[mx.array, mx.array]]:
    raw = mx.load(str(path))
    pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw.items():
        if not bool(mx.all(mx.isfinite(v)).item()):
            raise RuntimeError(f"FAIL_CLOSED: Non-finite LoRA tensor {k} in {path}")
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            pairs[stem] = (v, raw[f"{stem}.lora_B"])
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-adapter", default=str(MAPLE_ADAPTER))
    ap.add_argument("--local-adapter", default="")
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--tag", default="local_mlx_divpo")
    args = ap.parse_args()

    t0 = time.time()
    base_adp_path = Path(args.base_adapter)
    local_path = Path(args.local_adapter) if args.local_adapter else None
    assert sha256_file(SRC_MODEL / "chat_template.jinja") == EXPECTED_TEMPLATE_SHA256
    assert BASE_CACHE.exists(), f"Missing BF16 base cache: {BASE_CACHE}"

    maple_lora = load_lora_pairs(base_adp_path)
    local_lora = load_lora_pairs(local_path) if (local_path and args.gamma != 0.0) else {}
    assert len(maple_lora) == 372
    print(f"[fuse_local:{args.tag}] Loaded base_r128 ({len(maple_lora)} pairs) + local ({len(local_lora)} pairs, gamma={args.gamma})", flush=True)

    src_index = json.loads((SRC_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_cfg = json.loads((SRC_MODEL / "config.json").read_text(encoding="utf-8"))
    quant_cfg = src_cfg.get("quantization", {})
    wmap = src_index["weight_map"]

    layer_to_shard: dict[int, str] = {}
    for l_idx in range(48):
        layer_to_shard[l_idx] = wmap[f"language_model.model.layers.{l_idx}.mlp.shared_expert.gate_proj.weight"]

    shard_to_layers: dict[str, list[int]] = {}
    for l_idx, sh in layer_to_shard.items():
        shard_to_layers.setdefault(sh, []).append(l_idx)

    fused_keys: set[str] = set()
    local_fused = 0
    oqh_preserved = 0
    max_delta_abs = 0.0

    for sh_idx, (shard_name, layers) in enumerate(sorted(shard_to_layers.items())):
        lt0 = time.time()
        trunk = mx.load(str(SRC_MODEL / shard_name))
        base_cached = mx.load(str(BASE_CACHE / shard_name))
        out_l: dict[str, mx.array] = {}

        for l_idx in layers:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj}.weight" in trunk:
                    oqh_preserved += 1

        mod_prefixes: dict[str, str] = {}
        for l_idx in layers:
            for s in maple_lora:
                if s.startswith(f"layers.{l_idx}."):
                    mod_prefixes[f"language_model.model.{s}"] = s

        skip_keys: set[str] = set()
        for mod in mod_prefixes:
            skip_keys.update((f"{mod}.weight", f"{mod}.scales", f"{mod}.biases"))
        for k, v in trunk.items():
            if k not in skip_keys:
                out_l[k] = v

        for mod, stem in mod_prefixes.items():
            w_base_f32 = base_cached[stem].astype(mx.float32)
            am, bm = maple_lora[stem]
            delta = (bm.astype(mx.float32) @ am.astype(mx.float32)) * 2.0
            if stem in local_lora:
                al, bl = local_lora[stem]
                delta = delta + args.gamma * ((bl.astype(mx.float32) @ al.astype(mx.float32)) * 2.0)
                local_fused += 1
            w_new_f32 = w_base_f32 + delta
            if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
                raise RuntimeError(f"FAIL_CLOSED: Non-finite fused weight for {stem}")
            d_max = float(mx.max(mx.abs(delta)).item())
            if d_max > max_delta_abs:
                max_delta_abs = d_max

            q_info = quant_cfg.get(mod, {"bits": 8, "group_size": 64, "mode": "affine"})
            wq, sc, bi = mx.quantize(
                w_new_f32.astype(mx.bfloat16),
                group_size=int(q_info.get("group_size", 64)),
                bits=int(q_info.get("bits", 8)),
                mode=str(q_info.get("mode", "affine")),
            )
            mx.eval(wq, sc, bi)
            out_l[f"{mod}.weight"] = wq
            out_l[f"{mod}.scales"] = sc
            out_l[f"{mod}.biases"] = bi
            fused_keys.add(stem)

        tmp_shard = OUT_MODEL / f"{shard_name}.tmp.safetensors"
        mx.save_safetensors(str(tmp_shard), out_l)
        os.replace(tmp_shard, OUT_MODEL / shard_name)
        del trunk, out_l, base_cached
        mx.clear_cache()
        gc.collect()
        if (sh_idx + 1) % 12 == 0 or (sh_idx + 1) == len(shard_to_layers):
            print(f"[fuse_local:{args.tag}] Shard {sh_idx+1:02d}/48 ({time.time()-lt0:.1f}s) | fused={len(fused_keys)}/372 | local={local_fused}/{len(local_lora)} | oQe={oqh_preserved}/144 | max_|delta|={max_delta_abs:.5f}", flush=True)

    assert len(fused_keys) == 372
    assert local_fused == len(local_lora)
    assert oqh_preserved == 144

    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tag": args.tag,
        "model_dir": str(OUT_MODEL),
        "fusion_mode": "0cu_pristine_bf16_maple_v2_plus_local_mlx_divpo",
        "gamma": args.gamma,
        "maple_adapter_sha256": sha256_file(base_adp_path),
        "local_adapter_path": str(local_path) if local_path else None,
        "local_adapter_sha256": sha256_file(local_path) if (local_path and local_path.exists()) else None,
        "lora_pairs_fused": len(fused_keys),
        "local_lora_pairs_fused": local_fused,
        "oqh3_oqe_modules_preserved": oqh_preserved,
        "max_delta_abs": round(max_delta_abs, 6),
        "chat_template_sha256": sha256_file(OUT_MODEL / "chat_template.jinja"),
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gib": round(shutil.disk_usage(OUT_MODEL.parent).free / (1024**3), 2),
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[fuse_local:{args.tag}] COMPLETE in {receipt['elapsed_sec']}s -> {RECEIPT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
