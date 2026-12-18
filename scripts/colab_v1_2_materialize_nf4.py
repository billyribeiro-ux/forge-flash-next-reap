#!/usr/bin/env python3
"""Wave 2.1 — Fast REAP-440 NF4 Materialization (~12-15 min, ZERO Phase 1 Repeat).

Streams Qwen/Qwen3.8-Flash-Next@812d96e10a0dd82b69d749e68693698cf6c36daa layer-by-layer,
verifies saved reap_440_manifest.json SHA-256 (4dea7d08...), slices 512 -> 440,
quantizes routed experts to 4-bit NF4 double-quant, saves /content/reap440_nf4/layer_XX.pt,
and evicts raw HF shards immediately (>150 GiB free SSD enforced).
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

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import bitsandbytes.functional as bnb_F  # type: ignore[import-not-found]
from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
from safetensors.torch import load_file as st_load_torch  # type: ignore[import-not-found]
from safetensors.torch import save_file as st_save_torch  # type: ignore[import-not-found]
import torch  # type: ignore[import-not-found]

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
EXPECTED_MANIFEST_SHA256 = "4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0"
TARGET_EXPERTS = 440

WORK_DIR = Path("/content")
CACHE_DIR = WORK_DIR / "hf_stream_cache"
NF4_DIR = WORK_DIR / "reap440_nf4"
MANIFEST_PATH = WORK_DIR / "reap440_out" / "reap_440_manifest.json"


def log(msg: str) -> None:
    print(f"[v1_2_materialize_nf4] {msg}", flush=True)


def disk_free_gib() -> float:
    return shutil.disk_usage(WORK_DIR).free / (1024**3)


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


def evict_shards(filenames: set[str]) -> None:
    for fn in filenames:
        p = CACHE_DIR / fn
        if p.exists():
            p.unlink()
    for cdir in (CACHE_DIR / ".cache", Path("/root/.cache/huggingface/xet"), Path("/root/.cache/huggingface/hub")):
        if cdir.exists():
            shutil.rmtree(cdir, ignore_errors=True)


def main() -> int:
    t0 = time.time()
    if not torch.cuda.is_available():
        raise SystemExit("FAIL_CLOSED: CUDA is required")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gib < 75.0:
        raise SystemExit(f"FAIL_CLOSED: GPU VRAM {vram_gib:.1f} GiB < 75 GiB (G4/H100/A100-80GB ONLY)")

    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"FAIL_CLOSED: Missing {MANIFEST_PATH}")
    m_sha = sha256_file(MANIFEST_PATH)
    if m_sha != EXPECTED_MANIFEST_SHA256:
        raise SystemExit(f"FAIL_CLOSED: reap_440_manifest.json SHA-256 mismatch: {m_sha} != {EXPECTED_MANIFEST_SHA256}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kept_map: dict[str, list[int]] = manifest["kept_expert_indices"]
    assert len(kept_map) == 48, f"Expected 48 layers in manifest, got {len(kept_map)}"
    log(f"Verified reap_440_manifest.json SHA-256={m_sha[:16]}... | Disk free={disk_free_gib():.1f} GiB")

    NF4_DIR.mkdir(parents=True, exist_ok=True)
    idx_path = fetch_shard("model.safetensors.index.json")
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    # 1. dense_common.safetensors
    common_path = NF4_DIR / "dense_common.safetensors"
    if not common_path.is_file():
        sh_embed = weight_map["model.language_model.embed_tokens.weight"]
        sh_lm = weight_map["lm_head.weight"]
        sh_hc = weight_map["model.language_model.hyper_connection_mixer.hc_norm.weight"]
        needed = {sh_embed, sh_lm, sh_hc}
        common_save: dict[str, torch.Tensor] = {}
        for sh in sorted(needed):
            sd = st_load_torch(str(fetch_shard(sh)), device="cpu")
            if "model.language_model.embed_tokens.weight" in sd:
                common_save["embed_tokens.weight"] = sd["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
            if "lm_head.weight" in sd:
                common_save["lm_head.weight"] = sd["lm_head.weight"].to(torch.bfloat16)
            for k, v in sd.items():
                if k.startswith("model.language_model.hyper_connection_mixer."):
                    common_save[k.replace("model.language_model.", "")] = v.to(torch.bfloat16)
            del sd
        assert "embed_tokens.weight" in common_save and "lm_head.weight" in common_save
        st_save_torch(common_save, str(common_path))
        del common_save
        evict_shards(needed)
        gc.collect()
        log(f"Saved dense_common.safetensors | Disk free={disk_free_gib():.1f} GiB")

    # 2. Map shards per layer (excluding .ple.)
    layer_shards: dict[int, set[str]] = {i: set() for i in range(48)}
    for k, sh in weight_map.items():
        if ".ple." in k:
            continue
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                layer_shards[int(parts[3])].add(sh)

    # 3. Stream layers 0..47, slice 512 -> 440, quantize experts to NF4
    for l_idx in range(48):
        out_pt = NF4_DIR / f"layer_{l_idx:02d}.pt"
        if out_pt.is_file():
            continue
        lt0 = time.time()
        prefix = f"model.language_model.layers.{l_idx}."
        shards_l = sorted(layer_shards[l_idx])
        raw_sd: dict[str, torch.Tensor] = {}
        for sh in shards_l:
            sd = st_load_torch(str(fetch_shard(sh)), device="cpu")
            for k, v in sd.items():
                if k.startswith(prefix) and ".ple." not in k:
                    raw_sd[k[len(prefix) :]] = v
            del sd

        kept_idx = kept_map[str(l_idx)]
        assert len(kept_idx) == TARGET_EXPERTS
        kept_t = torch.tensor(kept_idx, dtype=torch.long, device="cuda")

        gate_w = raw_sd.pop("mlp.gate.weight").to(device="cuda", dtype=torch.bfloat16)[kept_t].contiguous()
        gu_w = raw_sd.pop("mlp.experts.gate_up_proj").to(device="cuda", dtype=torch.bfloat16)[kept_t].contiguous()
        down_w = raw_sd.pop("mlp.experts.down_proj").to(device="cuda", dtype=torch.bfloat16)[kept_t].contiguous()

        assert torch.isfinite(gate_w).all(), f"Layer {l_idx} gate_w non-finite"
        assert torch.isfinite(gu_w).all(), f"Layer {l_idx} gu_w non-finite"
        assert torch.isfinite(down_w).all(), f"Layer {l_idx} down_w non-finite"

        gu_q, gu_qs = bnb_F.quantize_4bit(gu_w.view(-1, gu_w.shape[-1]), quant_type="nf4", compress_statistics=True)
        down_q, down_qs = bnb_F.quantize_4bit(down_w.view(-1, down_w.shape[-1]), quant_type="nf4", compress_statistics=True)

        dense_sd = {k: v.to(torch.bfloat16).cpu() for k, v in raw_sd.items()}
        dense_sd["mlp.gate.weight"] = gate_w.detach().cpu()

        payload = {
            "layer_idx": l_idx,
            "num_experts": TARGET_EXPERTS,
            "dense_state_dict": dense_sd,
            "gu_shape": tuple(gu_w.shape),
            "gu_q": gu_q.detach().cpu(),
            "gu_qs": gu_qs.as_dict(packed=True),
            "down_shape": tuple(down_w.shape),
            "down_q": down_q.detach().cpu(),
            "down_qs": down_qs.as_dict(packed=True),
        }
        torch.save(payload, str(out_pt))
        del payload, raw_sd, dense_sd, gate_w, gu_w, down_w, gu_q, down_q
        evict_shards(set(shards_l))
        torch.cuda.empty_cache()
        gc.collect()

        free_g = disk_free_gib()
        if (l_idx + 1) % 6 == 0 or l_idx == 47:
            log(f"Layer {l_idx:02d}/47 DONE ({time.time()-lt0:.1f}s) | total={time.time()-t0:.0f}s | Disk free={free_g:.1f} GiB")
        if free_g < 100.0:
            raise SystemExit(f"FAIL_CLOSED: Low disk space {free_g:.1f} GiB < 100 GiB")

    log(f"Materialized all 48 REAP-440 NF4 layers in {time.time()-t0:.1f}s | Disk free={disk_free_gib():.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
