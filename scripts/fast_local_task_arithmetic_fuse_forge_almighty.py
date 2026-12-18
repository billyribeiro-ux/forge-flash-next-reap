#!/usr/bin/env python3
"""0-CU Full-Rank Task-Arithmetic Fusion for `FORGE-ALMIGHTY`.

Combines our 4 locally verified r=128 LoRA adapters (almighty SFT/DivPO + maple_v2 SFT/DivPO)
in exact full-rank FP32 on pristine BF16 base weights (caching the 372 BF16 base tensors in
`/tmp/qwen38_pristine_base_372` so subsequent sweeps run in ~25s with 0 network & 0 CU):

    delta_sft_m = (B_map_sft @ A_map_sft) * 2.0
    delta_sft_a = (B_alm_sft @ A_alm_sft) * 2.0
    delta_div_m = (B_map_div @ A_map_div) * 2.0 - delta_sft_m
    delta_div_a = (B_alm_div @ A_alm_div) * 2.0 - delta_sft_a

    W_fused = W_base_bf16
              + w_sft_m * delta_sft_m + w_sft_a * delta_sft_a
              + alpha_m * delta_div_m + alpha_a * delta_div_a

Preserves 144/144 oQe routed experts, MTP, PLE, vision tower, and chat_template.jinja bit-exact
from `/Users/billyribeiro/models/forge-mighty/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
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
BASE_CACHE = Path("/tmp/qwen38_pristine_base_372")

ADAPTERS = {
    "alm_sft": ROOT / "artifacts_forge_almighty" / "adapter_sft_forge_almighty" / "adapter_model.safetensors",
    "alm_div": ROOT / "artifacts_forge_almighty" / "adapter_divpo_forge_almighty" / "adapter_model.safetensors",
    "map_sft": ROOT / "artifacts_maple_v2" / "adapter_sft_maple" / "adapter_model.safetensors",
    "map_div": ROOT / "artifacts_maple_v2" / "adapter_divpo_maple" / "adapter_model.safetensors",
}
RECEIPT_PATH = ROOT / "reports" / "PHASE3_FORGE_ALMIGHTY_EXPORT_RECEIPT.json"

LORA_SCALE = 2.0
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, start: int | None = None, end: int | None = None, retries: int = 5) -> bytes:
    headers = {"User-Agent": "forge-almighty-ta-fuse/1.0"}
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
            print(f"[retry {attempt+1}/{retries}] {url}: {exc}", flush=True)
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
        arr_u32 = arr_u16.astype(np.uint32) << 16
        return mx.array(arr_u32.view(np.float32))
    if dtype == "F16":
        return mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32))
    if dtype == "F32":
        return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
    raise RuntimeError(f"Unsupported dtype: {dtype}")


def load_lora_pairs(path: Path) -> dict[str, tuple[mx.array, mx.array]]:
    raw = mx.load(str(path))
    pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw.items():
        if not bool(mx.all(mx.isfinite(v)).item()):
            raise RuntimeError(f"FAIL_CLOSED: Non-finite LoRA tensor {k} in {path}")
        if k.endswith(".lora_A"):
            stem = k[:-len(".lora_A")]
            pairs[stem] = (v, raw[f"{stem}.lora_B"])
    if len(pairs) != 372:
        raise RuntimeError(f"Expected 372 LoRA pairs in {path}, got {len(pairs)}")
    return pairs


def delta_f32(pairs: dict[str, tuple[mx.array, mx.array]], stem: str) -> mx.array:
    a, b = pairs[stem]
    return (b.astype(mx.float32) @ a.astype(mx.float32)) * LORA_SCALE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-sft-m", type=float, default=0.72)
    ap.add_argument("--w-sft-a", type=float, default=0.65)
    ap.add_argument("--alpha-m", type=float, default=2.2)
    ap.add_argument("--alpha-a", type=float, default=1.6)
    ap.add_argument("--tag", default="ta_v1")
    args = ap.parse_args()

    t0 = time.time()
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    BASE_CACHE.mkdir(parents=True, exist_ok=True)

    tpl_sha = sha256_file(SRC_MODEL / "chat_template.jinja")
    assert tpl_sha == EXPECTED_TEMPLATE_SHA256, f"chat_template.jinja SHA mismatch: {tpl_sha}"

    loras = {name: load_lora_pairs(p) for name, p in ADAPTERS.items()}
    print(
        f"[ta_fuse:{args.tag}] Loaded 4x372 LoRA pairs | "
        f"w_sft_m={args.w_sft_m} w_sft_a={args.w_sft_a} alpha_m={args.alpha_m} alpha_a={args.alpha_a}",
        flush=True,
    )

    src_index = json.loads((SRC_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_cfg = json.loads((SRC_MODEL / "config.json").read_text(encoding="utf-8"))
    quant_cfg = src_cfg.get("quantization", {})

    wmap = src_index["weight_map"]
    layer_to_shard: dict[int, str] = {}
    for l_idx in range(48):
        probe_key = f"language_model.model.layers.{l_idx}.mlp.shared_expert.gate_proj.weight"
        layer_to_shard[l_idx] = wmap[probe_key]
    touched_shards = set(layer_to_shard.values())

    # Ensure untouched files exist in OUT_MODEL (hardlink if missing)
    for p in sorted(SRC_MODEL.iterdir()):
        if p.name.endswith(".tmp.safetensors") or p.name in touched_shards:
            continue
        dst_p = OUT_MODEL / p.name
        if not dst_p.exists():
            try:
                os.link(p, dst_p)
            except OSError:
                shutil.copy2(p, dst_p)

    hf_wmap: dict[str, str] | None = None
    hf_prefix = "model.language_model."
    hf_headers: dict[str, tuple[int, dict[str, Any]]] = {}

    shard_to_layers: dict[str, list[int]] = {}
    for l_idx, sh in layer_to_shard.items():
        shard_to_layers.setdefault(sh, []).append(l_idx)

    fused_keys: set[str] = set()
    oqh_preserved = 0
    max_delta_abs = 0.0
    fetched_mb = 0.0
    cache_hits = 0

    for sh_idx, (shard_name, layers) in enumerate(sorted(shard_to_layers.items())):
        lt0 = time.time()
        trunk = mx.load(str(SRC_MODEL / shard_name))
        out_l: dict[str, mx.array] = {}

        for l_idx in layers:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj}.weight" in trunk:
                    oqh_preserved += 1

        mod_prefixes: dict[str, str] = {}
        for l_idx in layers:
            for s in loras["alm_div"]:
                if s.startswith(f"layers.{l_idx}."):
                    mod_prefixes[f"language_model.model.{s}"] = s

        skip_keys: set[str] = set()
        for mod in mod_prefixes:
            skip_keys.update((f"{mod}.weight", f"{mod}.scales", f"{mod}.biases"))
        for k, v in trunk.items():
            if k not in skip_keys:
                out_l[k] = v

        cache_shard = BASE_CACHE / f"{shard_name}"
        base_cached: dict[str, mx.array] = {}
        if cache_shard.exists():
            base_cached = mx.load(str(cache_shard))
            cache_hits += 1
        else:
            if hf_wmap is None:
                hf_index = json.loads(http_get_bytes(f"{BASE_URL}/model.safetensors.index.json").decode("utf-8"))
                hf_wmap = hf_index["weight_map"]
            to_save: dict[str, mx.array] = {}
            for mod, stem in mod_prefixes.items():
                hf_key = f"{hf_prefix}{stem}.weight"
                hf_shard = hf_wmap[hf_key]
                if hf_shard not in hf_headers:
                    hf_headers[hf_shard] = fetch_safetensors_header(hf_shard)
                data_off, hdr = hf_headers[hf_shard]
                meta = hdr[hf_key]
                b0, b1 = meta["data_offsets"]
                fetched_mb += (b1 - b0) / (1024 * 1024)
                w_f32 = fetch_bf16_tensor(hf_shard, data_off, meta)
                to_save[stem] = w_f32.astype(mx.bfloat16)
            mx.eval(*to_save.values())
            tmp_c = BASE_CACHE / f"{shard_name}.tmp.safetensors"
            mx.save_safetensors(str(tmp_c), to_save)
            os.replace(tmp_c, cache_shard)
            base_cached = to_save

        for mod, stem in mod_prefixes.items():
            w_base_f32 = base_cached[stem].astype(mx.float32)
            d_sft_m = delta_f32(loras["map_sft"], stem)
            d_sft_a = delta_f32(loras["alm_sft"], stem)
            d_div_m = delta_f32(loras["map_div"], stem) - d_sft_m
            d_div_a = delta_f32(loras["alm_div"], stem) - d_sft_a

            delta_total = (
                args.w_sft_m * d_sft_m
                + args.w_sft_a * d_sft_a
                + args.alpha_m * d_div_m
                + args.alpha_a * d_div_a
            )
            w_new_f32 = w_base_f32 + delta_total
            if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
                raise RuntimeError(f"FAIL_CLOSED: Non-finite fused weight for {stem}")
            d_max = float(mx.max(mx.abs(delta_total)).item())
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
        if (sh_idx + 1) % 8 == 0 or (sh_idx + 1) == len(shard_to_layers):
            print(
                f"[ta_fuse:{args.tag}] Shard {sh_idx+1:02d}/{len(shard_to_layers)} ({time.time()-lt0:.1f}s) "
                f"| fused={len(fused_keys)}/372 | oQe={oqh_preserved}/144 | cache_hits={cache_hits} | fetched={fetched_mb:.0f} MB | max_|delta|={max_delta_abs:.5f}",
                flush=True,
            )

    assert len(fused_keys) == 372
    assert oqh_preserved == 144

    total_bytes = sum(p.stat().st_size for p in OUT_MODEL.glob("*.safetensors"))
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tag": args.tag,
        "model_dir": str(OUT_MODEL),
        "fusion_mode": "0cu_full_rank_task_arithmetic_pristine_bf16",
        "weights": {
            "w_sft_m": args.w_sft_m,
            "w_sft_a": args.w_sft_a,
            "alpha_m": args.alpha_m,
            "alpha_a": args.alpha_a,
        },
        "source_oqe_dir": str(SRC_MODEL),
        "base_repo": f"{REPO_ID}@{REVISION}",
        "adapter_sha256s": {k: sha256_file(p) for k, p in ADAPTERS.items()},
        "shard_count": len(list(OUT_MODEL.glob("*.safetensors"))),
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024**3), 2),
        "lora_pairs_fused": len(fused_keys),
        "oqh3_oqe_modules_preserved": oqh_preserved,
        "max_delta_abs": round(max_delta_abs, 6),
        "chat_template_sha256": sha256_file(OUT_MODEL / "chat_template.jinja"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[ta_fuse:{args.tag}] COMPLETE in {receipt['elapsed_sec']}s -> {RECEIPT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
