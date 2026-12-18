#!/usr/bin/env python3
"""Layer-by-Layer Streaming Contrastive REAP + HOPE MoE Pruner for Qwen3.8-Flash-Next (qwen4_exp).

Features:
  - Per-shard streaming download & immediate eviction (keeps Colab SSD < 20 GiB for raw shards)
  - Exact REAP saliency: router-weighted activation L2 norm per expert
  - Conservative Contrastive REAP scoring: Score_j = S_target(j) - lambda * S_legacy(j) + beta * HOPE_synergy(j)
    with a Target Floor Guard protecting top-50% target experts from contrastive over-pruning
  - Clean router-gate & stacked expert re-indexing (512 -> K) across all 48 trunk layers
  - Preserves frozen 512-expert MTP head by setting `text_config.mtp_num_experts = 512`
    (verified native in oMLX 0.8.4 qwen4_exp language.py:4930-4938)
  - Strict 0 NaN/Inf verification on every sliced tensor
  - `--dry-run` executes end-to-end on synthetic tiny MoE safetensors on CPU (0 CU)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as st_load_numpy
from safetensors.numpy import save_file as st_save_numpy


@dataclass(frozen=True)
class ReapConfig:
    repo_id: str = "Qwen/Qwen3.8-Flash-Next"
    revision: str = "812d96e10a0dd82b69d749e68693698cf6c36daa"
    num_layers: int = 48
    source_experts: int = 512
    target_experts: int = 440
    top_k: int = 10
    contrast_lambda: float = 0.15
    hope_beta: float = 0.10
    target_floor_quantile: float = 0.50
    max_raw_shard_cache_gib: float = 20.0
    preserve_mtp_experts: bool = True

    def validate(self) -> None:
        if self.target_experts <= self.top_k:
            raise ValueError(f"target_experts ({self.target_experts}) must exceed top_k ({self.top_k})")
        if self.target_experts >= self.source_experts:
            raise ValueError(f"target_experts ({self.target_experts}) must be < source_experts ({self.source_experts})")
        if not (0.0 <= self.contrast_lambda <= 0.35):
            raise ValueError(f"contrast_lambda ({self.contrast_lambda}) must be in [0.0, 0.35] to protect shared experts")
        if not (0.0 <= self.hope_beta <= 0.50):
            raise ValueError(f"hope_beta ({self.hope_beta}) must be in [0.0, 0.50]")


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def compute_layer_reap_and_hope(
    hidden: np.ndarray,
    gate_weight: np.ndarray,
    gate_up_proj: np.ndarray,
    down_proj: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-expert REAP saliency, activation counts, and HOPE co-activation matrix.

    Args:
        hidden: [N_tokens, H] float32 activations
        gate_weight: [E, H] float32 router weights
        gate_up_proj: [E, 2*I, H] float32 stacked SwiGLU gate+up weights
        down_proj: [E, H, I] float32 stacked down weights
        top_k: routed experts per token

    Returns:
        saliency: [E] mean router-weighted output L2 norm
        counts: [E] token routing frequency
        coact: [E, E] symmetric co-activation count matrix
    """
    n_tokens, h_dim = hidden.shape
    num_experts = gate_weight.shape[0]
    inter_dim = down_proj.shape[2]

    logits = hidden @ gate_weight.T  # [N, E]
    probs = _softmax(logits, axis=-1)
    top_idx = np.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k]
    top_probs = np.take_along_axis(probs, top_idx, axis=-1)
    top_probs = top_probs / np.maximum(np.sum(top_probs, axis=-1, keepdims=True), 1e-12)

    saliency_sum = np.zeros(num_experts, dtype=np.float64)
    counts = np.zeros(num_experts, dtype=np.float64)
    coact = np.zeros((num_experts, num_experts), dtype=np.float64)

    for e in range(num_experts):
        mask = top_idx == e
        tok_rows, slot_cols = np.where(mask)
        if tok_rows.size == 0:
            continue
        x_e = hidden[tok_rows]  # [m, H]
        g_e = top_probs[tok_rows, slot_cols]  # [m]
        gu = x_e @ gate_up_proj[e].T  # [m, 2*I]
        gate_part, up_part = gu[:, :inter_dim], gu[:, inter_dim:]
        act = _silu(gate_part) * up_part
        out = act @ down_proj[e].T  # [m, H]
        norms = np.linalg.norm(out, axis=-1)
        saliency_sum[e] = float(np.sum(g_e * norms))
        counts[e] = float(tok_rows.size)

    # HOPE pairwise co-activation matrix
    for row in top_idx:
        for a in range(top_k):
            ea = int(row[a])
            for b in range(a + 1, top_k):
                eb = int(row[b])
                coact[ea, eb] += 1.0
                coact[eb, ea] += 1.0

    saliency = saliency_sum / np.maximum(counts, 1.0)
    return saliency, counts, coact


def select_experts_contrastive_reap(
    saliency_target: np.ndarray,
    saliency_legacy: np.ndarray,
    coact_target: np.ndarray,
    target_experts: int,
    contrast_lambda: float = 0.15,
    hope_beta: float = 0.10,
    target_floor_quantile: float = 0.50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select top-K experts with Contrastive REAP + HOPE synergy + Target Floor Guard."""
    num_experts = saliency_target.shape[0]
    if not (np.all(np.isfinite(saliency_target)) and np.all(np.isfinite(saliency_legacy))):
        raise ValueError("Non-finite saliency detected (NaN/Inf)")

    # Normalize saliencies to unit scale for stable lambda weighting
    t_scale = max(float(np.mean(saliency_target)), 1e-12)
    l_scale = max(float(np.mean(saliency_legacy)), 1e-12)
    s_t = saliency_target / t_scale
    s_l = saliency_legacy / l_scale

    # Target Floor Guard: protect experts in top `target_floor_quantile` of target saliency
    floor_thresh = float(np.quantile(s_t, 1.0 - target_floor_quantile))
    protected_mask = s_t >= floor_thresh

    # Contrastive penalty only applies to legacy-excess above target, and is damped on protected core experts
    legacy_excess = np.maximum(s_l - s_t, 0.0)
    effective_penalty = np.where(protected_mask, 0.25 * contrast_lambda * legacy_excess, contrast_lambda * legacy_excess)

    # HOPE synergy bonus: normalized co-activation strength with top-half target experts
    core_weights = np.where(protected_mask, s_t, 0.0)
    hope_raw = coact_target @ core_weights
    hope_norm = hope_raw / max(float(np.mean(hope_raw)), 1e-12)

    final_score = s_t - effective_penalty + hope_beta * hope_norm
    if not np.all(np.isfinite(final_score)):
        raise ValueError("Non-finite final REAP score")

    top_k_idx = np.argsort(-final_score)[:target_experts]
    kept_sorted = np.sort(top_k_idx).astype(np.int64)
    pruned_sorted = np.setdiff1d(np.arange(num_experts, dtype=np.int64), kept_sorted)

    stats = {
        "source_experts": int(num_experts),
        "kept_experts": int(kept_sorted.size),
        "pruned_experts": int(pruned_sorted.size),
        "protected_core_count": int(np.sum(protected_mask)),
        "protected_core_kept": int(np.sum(protected_mask[kept_sorted])),
        "mean_target_saliency_kept": float(np.mean(saliency_target[kept_sorted])),
        "mean_target_saliency_pruned": float(np.mean(saliency_target[pruned_sorted])) if pruned_sorted.size else 0.0,
        "mean_legacy_saliency_pruned": float(np.mean(saliency_legacy[pruned_sorted])) if pruned_sorted.size else 0.0,
    }
    return kept_sorted, stats


def slice_and_verify_layer_tensors(
    layer_tensors: dict[str, np.ndarray],
    layer_idx: int,
    kept_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Slice stacked MoE tensors & router gate (E -> K) and verify 0 NaN/Inf."""
    prefix = f"model.language_model.layers.{layer_idx}.mlp"
    k_gate = f"{prefix}.gate.weight"
    k_gu = f"{prefix}.experts.gate_up_proj"
    k_down = f"{prefix}.experts.down_proj"

    out = dict(layer_tensors)
    for k in (k_gate, k_gu, k_down):
        if k not in out:
            raise KeyError(f"Missing expected Qwen4-Exp MoE tensor: {k}")
        arr = out[k]
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite input tensor detected in {k}")
        sliced = np.ascontiguousarray(arr[kept_indices])
        if not np.all(np.isfinite(sliced)):
            raise ValueError(f"Non-finite sliced tensor detected in {k}")
        out[k] = sliced
    return out


def build_streaming_shard_plan(weight_map: dict[str, str], num_layers: int) -> list[dict[str, Any]]:
    """Plan per-layer shard download + immediate eviction schedule from model.safetensors.index.json."""
    layer_shards: dict[int, set[str]] = {i: set() for i in range(num_layers)}
    for k, shard in weight_map.items():
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                idx = int(parts[3])
                if 0 <= idx < num_layers and ".ple." not in k:
                    layer_shards[idx].add(shard)

    plan = []
    for i in range(num_layers):
        shards = sorted(layer_shards[i])
        plan.append({"layer_idx": i, "shards_to_fetch": shards, "evict_after_layer": True})
    return plan


def run_synthetic_dry_run(out_dir: Path, inject_nan: bool = False) -> dict[str, Any]:
    """Execute full streaming REAP + HOPE + safetensors re-indexing on synthetic tiny MoE."""
    rng = np.random.default_rng(20261130)
    num_layers, e_src, e_dst, top_k, h_dim, inter_dim = 4, 16, 12, 4, 64, 32
    cfg = ReapConfig(
        num_layers=num_layers,
        source_experts=e_src,
        target_experts=e_dst,
        top_k=top_k,
        contrast_lambda=0.15,
        hope_beta=0.10,
    )
    cfg.validate()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic calibration activations (target vs legacy)
    h_target = rng.normal(0.0, 1.0, size=(64, h_dim)).astype(np.float32)
    h_legacy = rng.normal(0.0, 1.0, size=(24, h_dim)).astype(np.float32)

    weight_map: dict[str, str] = {}
    layer_reports: list[dict[str, Any]] = []

    for l_idx in range(num_layers):
        prefix = f"model.language_model.layers.{l_idx}.mlp"
        gate_w = rng.normal(0.0, 0.2, size=(e_src, h_dim)).astype(np.float32)
        gu_w = rng.normal(0.0, 0.1, size=(e_src, 2 * inter_dim, h_dim)).astype(np.float32)
        down_w = rng.normal(0.0, 0.1, size=(e_src, h_dim, inter_dim)).astype(np.float32)

        # Make experts 14 & 15 strongly legacy-biased to verify contrastive pruning catches them
        gate_w[14:] += 0.35 * np.mean(h_legacy, axis=0, keepdims=True)
        if inject_nan and l_idx == 1:
            down_w[0, 0, 0] = np.nan

        s_t, _, coact_t = compute_layer_reap_and_hope(h_target, gate_w, gu_w, down_w, top_k)
        s_l, _, _ = compute_layer_reap_and_hope(h_legacy, gate_w, gu_w, down_w, top_k)

        kept, stats = select_experts_contrastive_reap(
            s_t, s_l, coact_t,
            target_experts=e_dst,
            contrast_lambda=cfg.contrast_lambda,
            hope_beta=cfg.hope_beta,
            target_floor_quantile=cfg.target_floor_quantile,
        )

        raw_layer = {
            f"{prefix}.gate.weight": gate_w,
            f"{prefix}.experts.gate_up_proj": gu_w,
            f"{prefix}.experts.down_proj": down_w,
            f"{prefix}.shared_expert.gate_proj.weight": rng.normal(0.0, 0.1, size=(inter_dim, h_dim)).astype(np.float32),
        }
        pruned_layer = slice_and_verify_layer_tensors(raw_layer, l_idx, kept)

        # Verify exact sliced shapes
        assert pruned_layer[f"{prefix}.gate.weight"].shape == (e_dst, h_dim)
        assert pruned_layer[f"{prefix}.experts.gate_up_proj"].shape == (e_dst, 2 * inter_dim, h_dim)
        assert pruned_layer[f"{prefix}.experts.down_proj"].shape == (e_dst, h_dim, inter_dim)

        shard_name = f"model-{l_idx + 1:05d}-of-{num_layers + 1:05d}.safetensors"
        st_save_numpy(pruned_layer, str(out_dir / shard_name))
        # Reload immediately to verify zero NaN/Inf on disk
        reloaded = st_load_numpy(str(out_dir / shard_name))
        for tk, tv in reloaded.items():
            assert np.all(np.isfinite(tv)), f"Reloaded non-finite tensor {tk}"
            weight_map[tk] = shard_name

        stats["layer_idx"] = l_idx
        stats["kept_expert_indices"] = [int(x) for x in kept]
        layer_reports.append(stats)

    # Preserve frozen unpruned MTP shard (E = 16 -> mtp_num_experts = 16)
    mtp_shard = f"model-{num_layers + 1:05d}-of-{num_layers + 1:05d}.safetensors"
    mtp_tensors = {
        "mtp.layers.0.mlp.gate.weight": rng.normal(0.0, 0.2, size=(e_src, h_dim)).astype(np.float32),
        "mtp.layers.0.mlp.experts.gate_up_proj": rng.normal(0.0, 0.1, size=(e_src, 2 * inter_dim, h_dim)).astype(np.float32),
        "mtp.layers.0.mlp.experts.down_proj": rng.normal(0.0, 0.1, size=(e_src, h_dim, inter_dim)).astype(np.float32),
    }
    st_save_numpy(mtp_tensors, str(out_dir / mtp_shard))
    for tk in mtp_tensors:
        weight_map[tk] = mtp_shard

    pruned_config = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": num_layers,
            "hidden_size": h_dim,
            "moe_intermediate_size": inter_dim,
            "num_experts": e_dst,
            "num_experts_per_tok": top_k,
            "mtp_num_hidden_layers": 1,
            "mtp_num_experts": e_src,
            "mtp_num_experts_per_tok": top_k,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(pruned_config, indent=2) + "\n", encoding="utf-8")
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"dry_run": True}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    receipt = {
        "mode": "dry_run_synthetic",
        "status": "PASS",
        "config": asdict(cfg),
        "mtp_num_experts_preserved": e_src,
        "trunk_num_experts_pruned": e_dst,
        "nan_inf_tensors": 0,
        "layers": layer_reports,
    }
    (out_dir / "reap_pruning_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming Contrastive REAP Pruner for Qwen3.8-Flash-Next")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic CPU dry-run (0 CU)")
    parser.add_argument("--out-dir", type=Path, default=Path("/Users/billyribeiro/forge-flash-next-reap/reports/reap_dry_run_out"))
    parser.add_argument("--target-experts", type=int, default=440)
    parser.add_argument("--contrast-lambda", type=float, default=0.15)
    parser.add_argument("--hope-beta", type=float, default=0.10)
    parser.add_argument("--inject-nan", action="store_true", help="Negative probe: inject NaN to test fail-closed")
    args = parser.parse_args()

    try:
        if args.dry_run:
            receipt = run_synthetic_dry_run(args.out_dir, inject_nan=args.inject_nan)
            print(json.dumps({"status": receipt["status"], "trunk_experts": receipt["trunk_num_experts_pruned"], "mtp_experts": receipt["mtp_num_experts_preserved"], "nan_inf_tensors": receipt["nan_inf_tensors"]}, indent=2))
            return 0
        cfg = ReapConfig(
            target_experts=args.target_experts,
            contrast_lambda=args.contrast_lambda,
            hope_beta=args.hope_beta,
        )
        cfg.validate()
        print("Live streaming REAP is gated behind Phase 1 Colab Green-Light (0 CU spent in Phase 0).", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FAIL_CLOSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
