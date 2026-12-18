#!/usr/bin/env python3
"""Phase 3 — Pristine Base-Weight LoRA Fusion for `FORGE-MAPLE-MIGHTY v2` (r=128).

Fetches ONLY the exact byte ranges of the 372 BF16 base attention + shared_expert tensors
from Qwen/Qwen3.8-Flash-Next@812d96e10a0dd82b69d749e68693698cf6c36daa via safetensors HTTP
Range requests (zero routed-expert download, zero 8-bit round-trip drift, zero prior-adapter
residue), fuses `W_base_f32 + (B @ A) * 2.0` in FP32, quantizes to 8-bit affine matching
`config.json`, and preserves ALL 144/144 `oQe` routed-expert modules and untouched shards
bit-exact from `/Users/billyribeiro/models/forge-mighty/`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download, hf_hub_url

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
SRC_MODEL = Path("/Users/billyribeiro/models/forge-mighty")
OUT_MODEL = Path("/Users/billyribeiro/models/forge-maple-mighty")
NEW_ADAPTER = ROOT / "artifacts_maple_v2" / "adapter_divpo_maple" / "adapter_model.safetensors"
RECEIPT_PATH = ROOT / "reports" / "PHASE3_FORGE_MAPLE_MIGHTY_V2_EXPORT_RECEIPT.json"

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
LORA_SCALE = 2.0  # r=128, alpha=256


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_range(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    expected = end_inclusive - start + 1
    if len(data) != expected:
        raise RuntimeError(f"Short Range read from {url}: got {len(data)} != {expected}")
    return data


def load_safetensors_header(url: str) -> tuple[int, dict[str, Any]]:
    hdr_len = struct.unpack("<Q", http_range(url, 0, 7))[0]
    hdr_bytes = http_range(url, 8, 8 + hdr_len - 1)
    return 8 + hdr_len, json.loads(hdr_bytes.decode("utf-8"))


def fetch_bf16_tensor_f32(url: str, data_offset: int, meta: dict[str, Any]) -> mx.array:
    b0, b1 = meta["data_offsets"]
    raw = http_range(url, data_offset + b0, data_offset + b1 - 1)
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        # Convert BF16 -> FP32 via bit shift
        u32 = u16.astype(np.uint32) << 16
        f32 = u32.view(np.float32)
        return mx.array(f32)
    if dtype == "F16":
        return mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32))
    if dtype == "F32":
        return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
    raise RuntimeError(f"Unsupported base dtype: {dtype}")


def load_lora_pairs(path: Path) -> dict[str, tuple[mx.array, mx.array]]:
    raw = mx.load(str(path))
    out: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw.items():
        if not bool(mx.all(mx.isfinite(v)).item()):
            raise RuntimeError(f"Non-finite LoRA tensor {k} in {path}")
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            out[stem] = (v, raw[f"{stem}.lora_B"])
    if len(out) != 372:
        raise RuntimeError(f"Expected 372 LoRA pairs, got {len(out)}")
    return out


def main() -> int:
    t0 = time.time()
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    new_lora = load_lora_pairs(NEW_ADAPTER)
    print(f"[pristine_fuse] Loaded maple_v2 LoRA adapter (r=128, scale=2.0): 372/372 pairs, 0 NaN/Inf", flush=True)

    # Map HF base index for the 372 exact stems
    idx_p = hf_hub_download(REPO_ID, "model.safetensors.index.json", revision=REVISION)
    hf_wmap = json.loads(Path(idx_p).read_text(encoding="utf-8"))["weight_map"]
    shard_to_stems: dict[str, list[tuple[str, str]]] = {}
    for stem in new_lora:
        hf_key = f"model.language_model.{stem}.weight"
        if hf_key not in hf_wmap:
            raise RuntimeError(f"Missing HF base tensor {hf_key}")
        shard_to_stems.setdefault(hf_wmap[hf_key], []).append((stem, hf_key))

    # Fetch all 51 safetensors headers in parallel
    shard_urls = {sh: hf_hub_url(REPO_ID, sh, revision=REVISION) for sh in shard_to_stems}
    shard_headers: dict[str, tuple[int, dict[str, Any]]] = {}
    print(f"[pristine_fuse] Fetching safetensors headers for {len(shard_urls)} HF shards...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {sh: ex.submit(load_safetensors_header, url) for sh, url in shard_urls.items()}
        for sh, fut in futs.items():
            shard_headers[sh] = fut.result()

    # Build direct lookup: stem -> (url, data_offset, meta)
    stem_fetch_info: dict[str, tuple[str, int, dict[str, Any]]] = {}
    for sh, pairs in shard_to_stems.items():
        url = shard_urls[sh]
        data_off, hdr = shard_headers[sh]
        for stem, hf_key in pairs:
            stem_fetch_info[stem] = (url, data_off, hdr[hf_key])

    # Copy all non-layer files bit-exact from SRC_MODEL
    copy_files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "mtp-head-512e.safetensors",
        "vision-tower.safetensors",
        "common-and-ple-meta.safetensors",
    ]
    def _link_or_copy(src_p: Path, dst_p: Path) -> None:
        if dst_p.exists():
            dst_p.unlink()
        try:
            os.link(src_p, dst_p)
        except OSError:
            shutil.copy2(src_p, dst_p)

    for fn in copy_files:
        src_p = SRC_MODEL / fn
        dst_p = OUT_MODEL / fn
        if src_p.exists():
            _link_or_copy(src_p, dst_p)
    # Also hardlink any remaining non-layer safetensors (e.g., PLE shards)
    for p in SRC_MODEL.glob("*.safetensors"):
        if not p.name.startswith("layer-") and not (OUT_MODEL / p.name).exists():
            _link_or_copy(p, OUT_MODEL / p.name)
    # Also link/copy model.safetensors.index.json
    _link_or_copy(SRC_MODEL / "model.safetensors.index.json", OUT_MODEL / "model.safetensors.index.json")

    src_cfg = json.loads((SRC_MODEL / "config.json").read_text(encoding="utf-8"))
    quant_cfg = src_cfg.get("quantization", {})
    src_index = json.loads((SRC_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    # Map layer index -> shard filename in SRC_MODEL
    layer_shards: dict[int, str] = {}
    for l_idx in range(48):
        k = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.gate_proj.weight"
        layer_shards[l_idx] = src_index[k]

    fused_keys: set[str] = set()
    oqh_preserved = 0
    max_delta_abs = 0.0

    for l_idx in range(48):
        lt0 = time.time()
        shard_name = layer_shards[l_idx]
        trunk = mx.load(str(SRC_MODEL / shard_name))
        out_l: dict[str, mx.array] = {}

        for proj in ("gate_proj", "up_proj", "down_proj"):
            mp = f"language_model.model.layers.{l_idx}.mlp.switch_mlp.{proj}.weight"
            assert mp in trunk, f"Missing oQh3 tensor {mp}"
            oqh_preserved += 1

        layer_stems = [s for s in new_lora if s.startswith(f"layers.{l_idx}.")]
        mod_prefixes = {f"language_model.model.{s}": s for s in layer_stems}

        skip_keys: set[str] = set()
        for mod in mod_prefixes:
            skip_keys.update((f"{mod}.weight", f"{mod}.scales", f"{mod}.biases"))
        for k, v in trunk.items():
            if k not in skip_keys:
                out_l[k] = v

        # Fetch this layer's 7-8 pristine BF16 base weights in parallel via HTTP Range
        with ThreadPoolExecutor(max_workers=8) as ex:
            base_futs = {
                stem: ex.submit(fetch_bf16_tensor_f32, *stem_fetch_info[stem])
                for stem in layer_stems
            }
            base_weights = {stem: fut.result() for stem, fut in base_futs.items()}

        for mod, stem in mod_prefixes.items():
            q_info = quant_cfg.get(mod, {"bits": 8, "group_size": 64, "mode": "affine"})
            bits = int(q_info.get("bits", 8))
            gs = int(q_info.get("group_size", 64))
            mode = str(q_info.get("mode", "affine"))

            w_base_f32 = base_weights[stem]
            a_new, b_new = new_lora[stem]
            delta_new = (b_new.astype(mx.float32) @ a_new.astype(mx.float32)) * LORA_SCALE
            w_new_f32 = w_base_f32 + delta_new

            if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
                raise RuntimeError(f"FAIL_CLOSED: Non-finite fused weight for {stem}")
            d_max = float(mx.max(mx.abs(delta_new)).item())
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
        del trunk, out_l, base_weights
        mx.clear_cache()
        gc.collect()
        if (l_idx + 1) % 6 == 0 or l_idx == 47:
            print(
                f"[pristine_fuse] Layer {l_idx:02d}/47 DONE ({time.time()-lt0:.2f}s) "
                f"| fused={len(fused_keys)}/372 | oQh3_preserved={oqh_preserved}/144 | max_|delta|={max_delta_abs:.6f}",
                flush=True,
            )

    assert len(fused_keys) == 372, f"Expected 372 fused, got {len(fused_keys)}"
    assert oqh_preserved == 144, f"Expected 144 oQh3 preserved, got {oqh_preserved}"
    total_bytes = sum(p.stat().st_size for p in OUT_MODEL.glob("*.safetensors"))
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_dir": str(OUT_MODEL),
        "source_oqe_dir": str(SRC_MODEL),
        "pristine_base_repo": f"{REPO_ID}@{REVISION}",
        "new_adapter_sha256": sha256_file(NEW_ADAPTER),
        "shard_count": len(list(OUT_MODEL.glob("*.safetensors"))),
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024**3), 2),
        "lora_pairs_pristine_fused": len(fused_keys),
        "oqh3_oqe_modules_preserved": oqh_preserved,
        "max_delta_abs": round(max_delta_abs, 6),
        "chat_template_sha256": sha256_file(OUT_MODEL / "chat_template.jinja"),
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gib": round(shutil.disk_usage(OUT_MODEL.parent).free / (1024**3), 2),
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
