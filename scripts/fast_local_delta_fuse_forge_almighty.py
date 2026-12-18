#!/usr/bin/env python3
"""Wave 3 — Fast Pristine-Base Local LoRA Fusion for `FORGE-ALMIGHTY` (`r=128`, `ep1_0`).

Fetches ONLY the 372 pristine base BF16 LoRA-targeted tensors via HTTP Range requests from
`Qwen/Qwen3.8-Flash-Next@812d96e10a0dd82b69d749e68693698cf6c36daa` (zero full-shard downloads,
zero double-fusion, zero quantization round-trip error!), fuses:
    W_new_f32 = W_base_bf16_f32 + (B_forge_almighty @ A_forge_almighty) * 2.0
re-quantizes those 372 tensors to exact `config.json` 8-bit affine MLX format, and preserves
100% of untouched shards + all 144/144 `oQe` routed experts bit-exact from
`/Users/billyribeiro/models/forge-mighty/`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import urllib.request
from typing import Any

import mlx.core as mx  # type: ignore[import-not-found]
import numpy as np

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}"

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
SRC_MODEL = Path("/Users/billyribeiro/models/forge-mighty")
OUT_MODEL = Path("/Users/billyribeiro/models/forge-almighty")
NEW_ADAPTER = ROOT / "artifacts_forge_almighty" / "adapter_divpo_forge_almighty" / "adapter_model.safetensors"
RECEIPT_PATH = ROOT / "reports" / "PHASE3_FORGE_ALMIGHTY_EXPORT_RECEIPT.json"

LORA_SCALE = 2.0  # r=128, alpha=256, use_rslora=False
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, start: int | None = None, end: int | None = None, retries: int = 5) -> bytes:
    headers = {"User-Agent": "forge-almighty-fuse/1.0"}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"[retry {attempt+1}/{retries}] {url} range=({start},{end}): {exc}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_safetensors_header(shard_file: str) -> tuple[int, dict[str, Any]]:
    url = f"{BASE_URL}/{shard_file}"
    raw8 = http_get_bytes(url, 0, 7)
    header_len = struct.unpack("<Q", raw8)[0]
    header_bytes = http_get_bytes(url, 8, 8 + header_len - 1)
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + header_len, header


def fetch_bf16_tensor(shard_file: str, data_offset: int, meta: dict[str, Any]) -> mx.array:
    url = f"{BASE_URL}/{shard_file}"
    b0, b1 = meta["data_offsets"]
    raw = http_get_bytes(url, data_offset + b0, data_offset + b1 - 1)
    shape = tuple(meta["shape"])
    dtype = meta["dtype"]
    if dtype == "BF16":
        arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        # Convert BF16 bits to FP32 cleanly via bit-shift
        arr_u32 = arr_u16.astype(np.uint32) << 16
        arr_f32 = arr_u32.view(np.float32)
        return mx.array(arr_f32)
    elif dtype == "F16":
        arr_f16 = np.frombuffer(raw, dtype=np.float16).reshape(shape)
        return mx.array(arr_f16.astype(np.float32))
    elif dtype == "F32":
        arr_f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        return mx.array(arr_f32)
    else:
        raise RuntimeError(f"Unsupported base tensor dtype: {dtype}")


def load_lora_pairs(path: Path) -> dict[str, tuple[mx.array, mx.array]]:
    raw = mx.load(str(path))
    pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw.items():
        if not bool(mx.all(mx.isfinite(v)).item()):
            raise RuntimeError(f"FAIL_CLOSED: Non-finite LoRA tensor {k}")
        if k.endswith(".lora_A"):
            stem = k[:-len(".lora_A")]
            pairs[stem] = (v, raw[f"{stem}.lora_B"])
    if len(pairs) != 372:
        raise RuntimeError(f"Expected 372 LoRA pairs in {path}, got {len(pairs)}")
    return pairs


def main() -> int:
    t0 = time.time()
    OUT_MODEL.mkdir(parents=True, exist_ok=True)

    # 1. Verify template & load forge_almighty LoRA adapter
    tpl_sha = sha256_file(SRC_MODEL / "chat_template.jinja")
    assert tpl_sha == EXPECTED_TEMPLATE_SHA256, f"chat_template.jinja SHA mismatch: {tpl_sha}"
    new_lora = load_lora_pairs(NEW_ADAPTER)
    print(f"[forge_almighty_fuse] Loaded forge_almighty LoRA adapter (r=128): {len(new_lora)} pairs, 0 NaN/Inf", flush=True)

    # 2. Fetch HF model.safetensors.index.json
    hf_index = json.loads(http_get_bytes(f"{BASE_URL}/model.safetensors.index.json").decode("utf-8"))
    hf_wmap: dict[str, str] = hf_index["weight_map"]
    print(f"[forge_almighty_fuse] Loaded HF weight_map ({len(hf_wmap)} tensors)", flush=True)

    # Determine HF key prefix for LoRA stems
    sample_stem = next(iter(new_lora))
    hf_prefix = ""
    for cand in ("model.language_model.", "language_model.model.", "model."):
        if f"{cand}{sample_stem}.weight" in hf_wmap:
            hf_prefix = cand
            break
    if not hf_prefix:
        raise RuntimeError(f"Cannot locate {sample_stem}.weight in HF weight_map!")
    print(f"[forge_almighty_fuse] Matched HF tensor prefix: '{hf_prefix}'", flush=True)

    # 3. Copy untouched files & shards from SRC_MODEL
    src_index = json.loads((SRC_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_cfg = json.loads((SRC_MODEL / "config.json").read_text(encoding="utf-8"))
    quant_cfg = src_cfg.get("quantization", {})

    # Find which shards contain each layer's LoRA weights in SRC_MODEL
    wmap = src_index["weight_map"]
    layer_to_shard: dict[int, str] = {}
    for l_idx in range(48):
        probe_key = f"language_model.model.layers.{l_idx}.mlp.shared_expert.gate_proj.weight"
        layer_to_shard[l_idx] = wmap[probe_key]
    touched_shards = set(layer_to_shard.values())

    for p in sorted(SRC_MODEL.iterdir()):
        if p.name.endswith(".tmp.safetensors"):
            continue
        if p.name in touched_shards:
            continue
        dst_p = OUT_MODEL / p.name
        if dst_p.exists():
            dst_p.unlink()
        try:
            os.link(p, dst_p)
        except OSError:
            shutil.copy2(p, dst_p)
    print(f"[forge_almighty_fuse] Copied all untouched files & shards ({len(touched_shards)} layer shards to fuse)", flush=True)

    # Cache HF safetensors headers by shard filename
    hf_headers: dict[str, tuple[int, dict[str, Any]]] = {}

    fused_keys: set[str] = set()
    oqh_preserved = 0
    max_delta_abs = 0.0
    total_fetched_mb = 0.0

    # Group layers by shard (usually 1 shard per layer)
    shard_to_layers: dict[str, list[int]] = {}
    for l_idx, sh in layer_to_shard.items():
        shard_to_layers.setdefault(sh, []).append(l_idx)

    for sh_idx, (shard_name, layers) in enumerate(sorted(shard_to_layers.items())):
        lt0 = time.time()
        trunk = mx.load(str(SRC_MODEL / shard_name))
        out_l: dict[str, mx.array] = {}

        # Verify preserved oQe routed experts
        for l_idx in layers:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mp = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj}.weight"
                if mp in trunk:
                    oqh_preserved += 1

        mod_prefixes: dict[str, str] = {}
        for l_idx in layers:
            for s in new_lora:
                if s.startswith(f"layers.{l_idx}."):
                    mod_prefixes[f"language_model.model.{s}"] = s

        skip_keys: set[str] = set()
        for mod in mod_prefixes:
            skip_keys.update((f"{mod}.weight", f"{mod}.scales", f"{mod}.biases"))
        for k, v in trunk.items():
            if k not in skip_keys:
                out_l[k] = v

        # Fetch pristine BF16 base weights & fuse forge_almighty LoRA in FP32
        for mod, stem in mod_prefixes.items():
            hf_key = f"{hf_prefix}{stem}.weight"
            hf_shard = hf_wmap[hf_key]
            if hf_shard not in hf_headers:
                hf_headers[hf_shard] = fetch_safetensors_header(hf_shard)
            data_off, hdr = hf_headers[hf_shard]
            meta = hdr[hf_key]
            b0, b1 = meta["data_offsets"]
            total_fetched_mb += (b1 - b0) / (1024 * 1024)

            w_base_f32 = fetch_bf16_tensor(hf_shard, data_off, meta)
            a_new, b_new = new_lora[stem]
            delta_new = (b_new.astype(mx.float32) @ a_new.astype(mx.float32)) * LORA_SCALE
            assert w_base_f32.shape == delta_new.shape, f"Shape mismatch {stem}: {w_base_f32.shape} vs {delta_new.shape}"
            w_new_f32 = w_base_f32 + delta_new

            if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
                raise RuntimeError(f"FAIL_CLOSED: Non-finite fused weight for {stem}")
            d_max = float(mx.max(mx.abs(delta_new)).item())
            if d_max > max_delta_abs:
                max_delta_abs = d_max

            q_info = quant_cfg.get(mod, {"bits": 8, "group_size": 64, "mode": "affine"})
            bits = int(q_info.get("bits", 8))
            gs = int(q_info.get("group_size", 64))
            mode = str(q_info.get("mode", "affine"))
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
        if (sh_idx + 1) % 6 == 0 or (sh_idx + 1) == len(shard_to_layers):
            print(
                f"[forge_almighty_fuse] Shard {sh_idx+1:02d}/{len(shard_to_layers)} DONE ({time.time()-lt0:.1f}s) "
                f"| fused={len(fused_keys)}/372 | oQe={oqh_preserved}/144 | fetched={total_fetched_mb:.0f} MB | max_|delta|={max_delta_abs:.5f}",
                flush=True,
            )

    assert len(fused_keys) == 372, f"Expected 372 fused keys, got {len(fused_keys)}"
    assert oqh_preserved == 144, f"Expected 144 oQe preserved, got {oqh_preserved}"

    total_bytes = sum(p.stat().st_size for p in OUT_MODEL.glob("*.safetensors"))
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_dir": str(OUT_MODEL),
        "fusion_mode": "pristine_bf16_base_range_fetch_plus_forge_almighty_lora",
        "source_oqe_dir": str(SRC_MODEL),
        "base_repo": f"{REPO_ID}@{REVISION}",
        "new_adapter_sha256": sha256_file(NEW_ADAPTER),
        "shard_count": len(list(OUT_MODEL.glob("*.safetensors"))),
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024**3), 2),
        "lora_pairs_fused": len(fused_keys),
        "oqh3_oqe_modules_preserved": oqh_preserved,
        "max_delta_abs": round(max_delta_abs, 6),
        "fetched_base_bf16_mb": round(total_fetched_mb, 1),
        "chat_template_sha256": sha256_file(OUT_MODEL / "chat_template.jinja"),
        "preserved_untouched_sha256": {
            fn: sha256_file(OUT_MODEL / fn)
            for fn in ("mtp-head-512e.safetensors", "vision-tower.safetensors", "common-and-ple-meta.safetensors", "chat_template.jinja")
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gib": round(shutil.disk_usage(OUT_MODEL.parent).free / (1024**3), 2),
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[forge_almighty_fuse] COMPLETE in {receipt['elapsed_sec']}s -> {RECEIPT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
