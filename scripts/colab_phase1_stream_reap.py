#!/usr/bin/env python3
"""Phase 1 — Layer-by-Layer Streaming Contrastive REAP (512 -> 440) + HOPE + Delta-PPL Gate on Colab Blackwell 96GB."""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import bitsandbytes.functional as bnb_F
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as st_load_torch
from safetensors.torch import save_file as st_save_torch
from tokenizers import Tokenizer
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextPLELayer,
    Qwen4ExpTextRotaryEmbedding,
)

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
TARGET_EXPERTS = 440
CONTRAST_LAMBDA = 0.15
HOPE_BETA = 0.10
TARGET_FLOOR_QUANTILE = 0.50

N_TARGET = 256
N_LEGACY = 64
N_VAL = 32
MAX_LEN = 1024
BATCH_SIZE = 8

WORK_DIR = Path("/content")
CACHE_DIR = WORK_DIR / "hf_stream_cache"
NF4_DIR = WORK_DIR / "reap440_nf4"
OUT_DIR = WORK_DIR / "reap440_out"


def log(msg: str) -> None:
    print(f"[phase1_reap] {msg}", flush=True)


def disk_free_gib(path: Path = WORK_DIR) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def fetch_shard(filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        revision=REVISION,
        local_dir=str(CACHE_DIR),
    )
    return Path(p)


def evict_shards(filenames: set[str]) -> None:
    for fn in filenames:
        p = CACHE_DIR / fn
        if p.exists():
            p.unlink()
    # Also remove any hf_hub / xet download cache blobs so disk never fills up
    for cdir in (CACHE_DIR / ".cache", Path("/root/.cache/huggingface/xet"), Path("/root/.cache/huggingface/hub")):
        if cdir.exists():
            shutil.rmtree(cdir, ignore_errors=True)


def load_cal_tokens(tok: Tokenizer) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Load stratified 256 target + 64 legacy + 32 held-out v1.1 valid sequences."""
    def encode_jsonl(path: Path, limit: int, is_messages: bool = False) -> list[list[int]]:
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_messages:
                    msgs = r.get("messages") or []
                    text = "\n".join(
                        f"<|im_start|>{m.get('role','user')}\n{m.get('content','')}<|im_end|>"
                        for m in msgs
                    )
                else:
                    text = r["text"]
                ids = tok.encode(text).ids[:MAX_LEN]
                if len(ids) >= 32:
                    rows.append(ids)
                if len(rows) >= limit:
                    break
        return rows

    target_seqs = encode_jsonl(WORK_DIR / "data/reap_calibration/target_calibration.jsonl", N_TARGET)
    legacy_seqs = encode_jsonl(WORK_DIR / "data/reap_calibration/legacy_contrast_probes.jsonl", N_LEGACY)
    val_seqs = encode_jsonl(WORK_DIR / "merged_sft_v1_1_final/valid.jsonl", N_VAL, is_messages=True)
    all_seqs = target_seqs + legacy_seqs + val_seqs
    n_tot = len(all_seqs)
    eos_id = 248044
    input_ids = torch.full((n_tot, MAX_LEN), eos_id, dtype=torch.long)
    attn_mask = torch.zeros((n_tot, MAX_LEN), dtype=torch.long)
    for i, seq in enumerate(all_seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
    return input_ids, attn_mask, [len(target_seqs), len(legacy_seqs), len(val_seqs)]


def select_experts_contrastive_reap(
    saliency_target: np.ndarray,
    saliency_legacy: np.ndarray,
    coact_target: np.ndarray,
    target_experts: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    num_experts = saliency_target.shape[0]
    assert np.all(np.isfinite(saliency_target)) and np.all(np.isfinite(saliency_legacy)), "NaN/Inf in saliency"

    t_scale = max(float(np.mean(saliency_target)), 1e-12)
    l_scale = max(float(np.mean(saliency_legacy)), 1e-12)
    s_t = saliency_target / t_scale
    s_l = saliency_legacy / l_scale

    floor_thresh = float(np.quantile(s_t, 1.0 - TARGET_FLOOR_QUANTILE))
    protected_mask = s_t >= floor_thresh

    legacy_excess = np.maximum(s_l - s_t, 0.0)
    effective_penalty = np.where(
        protected_mask,
        0.25 * CONTRAST_LAMBDA * legacy_excess,
        CONTRAST_LAMBDA * legacy_excess,
    )

    core_weights = np.where(protected_mask, s_t, 0.0)
    hope_raw = coact_target @ core_weights
    hope_norm = hope_raw / max(float(np.mean(hope_raw)), 1e-12)

    final_score = s_t - effective_penalty + HOPE_BETA * hope_norm
    assert np.all(np.isfinite(final_score)), "NaN/Inf in final REAP score"

    top_k_idx = np.argsort(-final_score)[:target_experts]
    kept_sorted = np.sort(top_k_idx).astype(np.int64)
    pruned_sorted = np.setdiff1d(np.arange(num_experts, dtype=np.int64), kept_sorted)

    stats = {
        "source_experts": int(num_experts),
        "kept_experts": int(kept_sorted.size),
        "pruned_experts": int(pruned_sorted.size),
        "protected_core_kept": int(np.sum(protected_mask[kept_sorted])),
        "protected_core_total": int(np.sum(protected_mask)),
        "mean_target_saliency_kept": round(float(np.mean(saliency_target[kept_sorted])), 6),
        "mean_target_saliency_pruned": round(float(np.mean(saliency_target[pruned_sorted])), 6),
        "mean_legacy_saliency_pruned": round(float(np.mean(saliency_legacy[pruned_sorted])), 6),
    }
    return kept_sorted, stats


@torch.no_grad()
def compute_reap_on_mlp(
    mlp: torch.nn.Module,
    hidden_2d: torch.Tensor,
    num_experts: int,
    sal_sum: torch.Tensor,
    counts: torch.Tensor,
    coact: torch.Tensor | None,
) -> None:
    """Exact REAP saliency + optional HOPE co-activation on GPU."""
    _, routing_weights, selected_experts = mlp.gate(hidden_2d)  # [N, K]
    experts = mlp.experts
    expert_mask = F.one_hot(selected_experts, num_classes=num_experts).permute(2, 1, 0)  # [E, K, N]
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).flatten()

    for e_t in expert_hit:
        e = int(e_t.item())
        top_k_pos, token_idx = torch.where(expert_mask[e])
        x_e = hidden_2d[token_idx]
        gate, up = F.linear(x_e, experts.gate_up_proj[e]).chunk(2, dim=-1)
        out = F.linear(experts.act_fn(gate) * up, experts.down_proj[e])
        norms = torch.linalg.vector_norm(out.float(), dim=-1)
        w = routing_weights[token_idx, top_k_pos].float()
        sal_sum[e] += torch.sum(w * norms).double()
        counts[e] += float(token_idx.numel())

    if coact is not None:
        # Vectorized pairwise co-activation: M = [N, E] binary -> M^T @ M
        m_bin = torch.zeros((hidden_2d.shape[0], num_experts), device=hidden_2d.device, dtype=torch.float32)
        m_bin.scatter_(1, selected_experts, 1.0)
        pair = m_bin.T @ m_bin
        pair.fill_diagonal_(0.0)
        coact += pair.double()


def quantize_layer_to_nf4_payload(
    layer: torch.nn.Module,
    kept_indices: np.ndarray,
    layer_idx: int,
) -> dict[str, Any]:
    """Slice 512 -> 440 experts, verify 0 NaN/Inf, quantize routed experts to 4-bit NF4 for Stage 2 QLoRA."""
    kept_t = torch.tensor(kept_indices, dtype=torch.long, device="cuda")
    # Slice router & routed experts
    gate_w = layer.mlp.gate.weight.data[kept_t].contiguous()
    gu_w = layer.mlp.experts.gate_up_proj.data[kept_t].contiguous()
    down_w = layer.mlp.experts.down_proj.data[kept_t].contiguous()

    assert torch.isfinite(gate_w).all(), f"Layer {layer_idx} gate_w non-finite"
    assert torch.isfinite(gu_w).all(), f"Layer {layer_idx} gu_w non-finite"
    assert torch.isfinite(down_w).all(), f"Layer {layer_idx} down_w non-finite"

    # Quantize 3D stacked routed experts (flattened as 2D [E*out, in]) to 4-bit NF4 double-quant
    gu_q, gu_qs = bnb_F.quantize_4bit(gu_w.view(-1, gu_w.shape[-1]), quant_type="nf4", compress_statistics=True)
    down_q, down_qs = bnb_F.quantize_4bit(down_w.view(-1, down_w.shape[-1]), quant_type="nf4", compress_statistics=True)

    # Collect remaining dense layer params (GDN/QSA, shared expert, hyper-connections, norms, sliced router)
    dense_sd: dict[str, torch.Tensor] = {}
    for k, v in layer.state_dict().items():
        if k in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj", "mlp.gate.weight"):
            continue
        if k.startswith("ple."):
            continue
        dense_sd[k] = v.detach().cpu()
    dense_sd["mlp.gate.weight"] = gate_w.detach().cpu()

    return {
        "layer_idx": layer_idx,
        "num_experts": int(len(kept_indices)),
        "dense_state_dict": dense_sd,
        "gu_shape": tuple(gu_w.shape),
        "gu_q": gu_q.detach().cpu(),
        "gu_qs": gu_qs.as_dict(packed=True),
        "down_shape": tuple(down_w.shape),
        "down_q": down_q.detach().cpu(),
        "down_qs": down_qs.as_dict(packed=True),
    }


def main() -> int:
    t0 = time.time()
    NF4_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    log(f"Starting Phase 1 Streaming Contrastive REAP (512 -> {TARGET_EXPERTS}) | Disk free: {disk_free_gib():.1f} GiB")
    tok = Tokenizer.from_file(str(WORK_DIR / "data/tokenizer/tokenizer.json"))
    full_cfg = AutoConfig.from_pretrained(str(WORK_DIR / "data/tokenizer"))
    text_cfg = full_cfg.text_config
    text_cfg._attn_implementation = "sdpa"

    idx_path = fetch_shard("model.safetensors.index.json")
    weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    # Map shards per layer & special components
    layer_shards: dict[int, set[str]] = {i: set() for i in range(text_cfg.num_hidden_layers)}
    ple_shards: set[str] = set()
    ple_non_ngram_shards: set[str] = set()
    for k, sh in weight_map.items():
        if ".ple.ple_embedding.ngram_embedding." in k:
            ple_shards.add(sh)
        elif ".ple." in k:
            ple_non_ngram_shards.add(sh)
        elif k.startswith("model.language_model.layers."):
            parts = k.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                layer_shards[int(parts[3])].add(sh)

    # Load calibration + val tokens
    input_ids, attn_mask, split_sizes = load_cal_tokens(tok)
    n_t, n_l, n_v = split_sizes
    n_tot = n_t + n_l + n_v
    log(f"Loaded sequences: target={n_t}, legacy={n_l}, val={n_v}, max_len={MAX_LEN}")

    # Load embed_tokens, hyper_connection_mixer, lm_head
    sh_embed = weight_map["model.language_model.embed_tokens.weight"]
    sh_lm = weight_map["lm_head.weight"]
    sh_hc = weight_map["model.language_model.hyper_connection_mixer.hc_norm.weight"]

    log("Fetching embed_tokens, lm_head, hyper_connection_mixer...")
    p_emb = fetch_shard(sh_embed)
    p_lm = fetch_shard(sh_lm)
    p_hc = fetch_shard(sh_hc)

    sd_emb = st_load_torch(str(p_emb), device="cpu")
    embed_w = sd_emb["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
    sd_lm = st_load_torch(str(p_lm), device="cpu")
    lm_head_w = sd_lm["lm_head.weight"].to(torch.bfloat16)
    sd_hc_raw = st_load_torch(str(p_hc), device="cpu")
    hc_mixer_sd = {
        k.replace("model.language_model.hyper_connection_mixer.", ""): v.to(torch.bfloat16)
        for k, v in sd_hc_raw.items()
        if k.startswith("model.language_model.hyper_connection_mixer.")
    }

    # Save common dense weights for Stage 2 QLoRA
    common_save = {"embed_tokens.weight": embed_w, "lm_head.weight": lm_head_w}
    for k, v in hc_mixer_sd.items():
        common_save[f"hyper_connection_mixer.{k}"] = v
    st_save_torch(common_save, str(NF4_DIR / "dense_common.safetensors"))
    del sd_emb, sd_lm, sd_hc_raw, common_save
    evict_shards({sh_embed, sh_lm, sh_hc})
    gc.collect()

    # Compute initial hidden states [N_tot, MAX_LEN, hc_count * H] in CPU RAM (bf16 ~6.9 GiB)
    with torch.no_grad():
        h_all = F.embedding(input_ids, embed_w).repeat(1, 1, text_cfg.hc_count).contiguous()
        h_val_base = h_all[n_t + n_l :].clone()

    del embed_w
    gc.collect()

    # Precompute rotary embeddings & causal masks on GPU for one batch shape
    rotary_emb = Qwen4ExpTextRotaryEmbedding(config=text_cfg).to("cuda")

    def build_batch_pos_and_masks(b_mask: torch.Tensor, b_hidden: torch.Tensor):
        bsz, seqlen = b_mask.shape
        pos = torch.arange(seqlen, device="cuda").view(1, 1, -1).expand(4, bsz, -1)
        text_pos = pos[0]
        pos3 = pos[1:]
        pos_emb = rotary_emb(b_hidden[:, :, : text_cfg.hidden_size], pos3)
        mask_kwargs = {
            "config": text_cfg,
            "inputs_embeds": b_hidden[:, :, : text_cfg.hidden_size],
            "attention_mask": b_mask.to("cuda"),
            "past_key_values": None,
            "position_ids": text_pos,
            "allow_is_causal_skip": False,
        }
        full_mask = create_causal_mask(**mask_kwargs)
        conv_mask = create_recurrent_attention_mask(**mask_kwargs)
        return pos_emb, full_mask, conv_mask

    # Stream layers 0..47
    layer_reports: list[dict[str, Any]] = []
    kept_indices_map: dict[str, list[int]] = {}
    num_experts = text_cfg.num_experts

    for l_idx in range(text_cfg.num_hidden_layers):
        lt0 = time.time()
        # Handle PLE injection at layer_idx == 1 (1-indexed ple_layer_ids = [2])
        if l_idx == 1:
            ple_cache_path = NF4_DIR / "ple_embs_cal.pt"
            ple_small_path = NF4_DIR / "layer1_ple_small.safetensors"
            if ple_cache_path.is_file() and ple_small_path.is_file():
                log("Layer 1 PLE: Loading cached ple_embs_cal.pt & layer1_ple_small.safetensors...")
                ple_embs_all = torch.load(str(ple_cache_path), map_location="cpu", weights_only=True)
                ple_small_sd = st_load_torch(str(ple_small_path), device="cpu")
            else:
                log("Layer 1 PLE: Computing exact 16-head N-gram hash indices & streaming 33 PLE shards (3 GiB peak RAM!)...")
                # First fetch non-ngram PLE weights (only 2 shards: model-00005 & model-00037)
                ple_small_sd = {}
                for sh in sorted(ple_non_ngram_shards):
                    p = fetch_shard(sh)
                    sd = st_load_torch(str(p), device="cpu")
                    for k, v in sd.items():
                        if k.startswith("model.language_model.layers.1.ple.") and ".ngram_embedding." not in k:
                            ple_small_sd[k.replace("model.language_model.layers.1.ple.", "")] = v
                    del sd
                st_save_torch(ple_small_sd, str(ple_small_path))

                # Build tiny PLE module on meta device with stubbed ngram_embedding to capture exact ngram_ids
                with torch.device("meta"):
                    ple_idx_mod = Qwen4ExpTextPLELayer(text_cfg, layer_idx=1, ple_layer_index=0)
                ple_idx_mod.load_state_dict(ple_small_sd, strict=False, assign=True)

                captured_ids = []
                class _CaptureIdx(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
                    def forward(self, ids: torch.Tensor) -> torch.Tensor:
                        captured_ids.append(ids.cpu())
                        return torch.zeros((*ids.shape, 160), dtype=torch.bfloat16)

                ple_idx_mod.ple_embedding.ngram_embedding = _CaptureIdx()
                with torch.no_grad():
                    for start in range(0, n_tot, BATCH_SIZE):
                        end = min(start + BATCH_SIZE, n_tot)
                        b_ids = input_ids[start:end]
                        b_mask = attn_mask[start:end].bool()
                        b_ids_masked = torch.where(b_mask, b_ids, 248044)
                        _ = ple_idx_mod.ple_embedding(b_ids_masked, None)
                all_ngram_ids = torch.cat(captured_ids, dim=0)  # [N_tot, MAX_LEN, 16]
                del ple_idx_mod, captured_ids

                # Stream each of the 33 PLE safetensors files one-by-one (~3.2 GiB peak RAM!)
                flat_ids = all_ngram_ids.reshape(-1)  # [N_tot * MAX_LEN * 16]
                flat_out = torch.zeros((flat_ids.numel(), 160), dtype=torch.bfloat16)
                shard_row_offsets: dict[int, int] = {}
                # Determine shard row sizes cleanly as we stream in shard index order 0..127
                ngram_key_to_file = {}
                for k, sh in weight_map.items():
                    if ".ple.ple_embedding.ngram_embedding.shard_" in k:
                        s_num = int(k.split("shard_")[1].split(".")[0])
                        ngram_key_to_file[s_num] = (k, sh)

                cur_row_offset = 0
                file_to_shards: dict[str, list[tuple[int, str]]] = {}
                for s_num in range(128):
                    k, sh = ngram_key_to_file[s_num]
                    file_to_shards.setdefault(sh, []).append((s_num, k))

                # Sort files by their lowest shard_num so cur_row_offset advances monotonically 0..127
                ordered_files = sorted(file_to_shards.items(), key=lambda kv: min(x[0] for x in kv[1]))
                for f_i, (sh, s_list) in enumerate(ordered_files):
                    s_list.sort(key=lambda x: x[0])
                    p = fetch_shard(sh)
                    sd = st_load_torch(str(p), device="cpu")
                    for s_num, k in s_list:
                        w_sh = sd[k]  # [rows_s, 160] bf16
                        n_rows = w_sh.shape[0]
                        lo, hi = cur_row_offset, cur_row_offset + n_rows
                        mask_hit = (flat_ids >= lo) & (flat_ids < hi)
                        if mask_hit.any():
                            local_idx = flat_ids[mask_hit] - lo
                            flat_out[mask_hit] = w_sh[local_idx].to(torch.bfloat16)
                        cur_row_offset = hi
                    del sd
                    p.unlink(missing_ok=True)
                    if (f_i + 1) % 4 == 0:
                        evict_shards(set())
                evict_shards(set())

                ple_embs_all = flat_out.view(n_tot, MAX_LEN, 16 * 160).contiguous()
                del flat_out, flat_ids, all_ngram_ids
                torch.save(ple_embs_all, str(ple_cache_path))
                gc.collect()
                log(f"Layer 1 PLE streaming gather COMPLETE (total rows={cur_row_offset}) | Disk free: {disk_free_gib():.1f} GiB")

            # Apply lightweight PLE projection/gate/conv on GPU
            with torch.device("meta"):
                ple_mod = Qwen4ExpTextPLELayer(text_cfg, layer_idx=1, ple_layer_index=0)
            ple_mod.load_state_dict(ple_small_sd, strict=False, assign=True)
            ple_mod.ple_embedding = torch.nn.Identity()
            ple_mod = ple_mod.to("cuda", dtype=torch.bfloat16).eval()
            del ple_small_sd

            with torch.no_grad():
                for start in range(0, n_tot, BATCH_SIZE):
                    end = min(start + BATCH_SIZE, n_tot)
                    hb = h_all[start:end].to("cuda", dtype=torch.bfloat16)
                    eb = ple_embs_all[start:end].to("cuda", dtype=torch.bfloat16)
                    cm = attn_mask[start:end].to("cuda")
                    key_normed = ple_mod.norm_key(ple_mod.key_proj(eb)).unflatten(-1, (text_cfg.hc_count, text_cfg.hidden_size))
                    val = ple_mod.value_proj(eb)
                    q_normed = ple_mod.norm_query(hb).unflatten(-1, (text_cfg.hc_count, text_cfg.hidden_size))
                    gate = (key_normed * q_normed).sum(dim=-1, keepdim=True) / math.sqrt(text_cfg.hidden_size)
                    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                    gv_normed = ple_mod.norm_conv(gv.flatten(-2))
                    gv = gv.flatten(-2)
                    mask_f = cm.unsqueeze(-1).to(gv.dtype)
                    gv = gv * mask_f
                    gv_normed = gv_normed * mask_f
                    ple_out = gv + ple_mod._short_conv(gv_normed, None)
                    h_all[start:end] = (hb + ple_out).cpu()
                    if end > n_t + n_l:
                        v_s = max(start, n_t + n_l)
                        v_e = end
                        h_val_base[v_s - (n_t + n_l) : v_e - (n_t + n_l)] = h_all[v_s:v_e]

            del ple_mod, ple_embs_all
            torch.cuda.empty_cache()
            gc.collect()
            log(f"Layer 1 PLE residual injected cleanly! | Disk free: {disk_free_gib():.1f} GiB")

        # Fetch shards for layer l_idx
        shards_l = sorted(layer_shards[l_idx])
        layer_sd: dict[str, torch.Tensor] = {}
        prefix = f"model.language_model.layers.{l_idx}."
        for sh in shards_l:
            p = fetch_shard(sh)
            sd = st_load_torch(str(p), device="cpu")
            for k, v in sd.items():
                if k.startswith(prefix) and ".ple." not in k:
                    layer_sd[k[len(prefix) :]] = v
            del sd

        # Build decoder layer on GPU (disable internal PLE since we already injected Layer 1 PLE)
        l_cfg = AutoConfig.from_pretrained(str(WORK_DIR / "data/tokenizer")).text_config
        l_cfg._attn_implementation = "sdpa"
        l_cfg.ple_layer_ids = []
        layer = Qwen4ExpTextDecoderLayer(l_cfg, layer_idx=l_idx).to(dtype=torch.bfloat16)
        layer.load_state_dict(layer_sd, strict=True)
        del layer_sd
        layer = layer.to("cuda").eval()

        # Pass 1: Run Attention + MLP REAP/HOPE saliency collection on target & legacy
        sal_t = torch.zeros(num_experts, device="cuda", dtype=torch.float64)
        cnt_t = torch.zeros(num_experts, device="cuda", dtype=torch.float64)
        coact_t = torch.zeros((num_experts, num_experts), device="cuda", dtype=torch.float64)

        sal_l = torch.zeros(num_experts, device="cuda", dtype=torch.float64)
        cnt_l = torch.zeros(num_experts, device="cuda", dtype=torch.float64)

        with torch.no_grad():
            for start in range(0, n_t + n_l, BATCH_SIZE):
                end = min(start + BATCH_SIZE, n_t + n_l)
                hb = h_all[start:end].to("cuda", dtype=torch.bfloat16)
                bm = attn_mask[start:end]
                pos_emb, full_mask, conv_mask = build_batch_pos_and_masks(bm, hb)

                h_attn, hyper_in, inj_w = layer.attn_hyper_connection(hb)
                if layer.layer_type == "linear_attention":
                    h_attn = layer.linear_attn(h_attn, cache_params=None, attention_mask=conv_mask)
                else:
                    h_attn, _ = layer.self_attn(h_attn, pos_emb, attention_mask=full_mask, past_key_values=None)
                hb_mid = hyper_in + (h_attn.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

                h_mlp_in, _, _ = layer.mlp_hyper_connection(hb_mid)
                # Filter out padding tokens for pure saliency
                valid_mask = bm.to("cuda").bool().reshape(-1)
                h_2d = h_mlp_in.reshape(-1, text_cfg.hidden_size)[valid_mask]

                if end <= n_t:
                    compute_reap_on_mlp(layer.mlp, h_2d, num_experts, sal_t, cnt_t, coact_t)
                elif start >= n_t:
                    compute_reap_on_mlp(layer.mlp, h_2d, num_experts, sal_l, cnt_l, None)
                else:
                    # Mixed boundary batch
                    split_k = n_t - start
                    m_t = bm[:split_k].to("cuda").bool().reshape(-1)
                    m_l = bm[split_k:].to("cuda").bool().reshape(-1)
                    compute_reap_on_mlp(layer.mlp, h_mlp_in[:split_k].reshape(-1, text_cfg.hidden_size)[m_t], num_experts, sal_t, cnt_t, coact_t)
                    compute_reap_on_mlp(layer.mlp, h_mlp_in[split_k:].reshape(-1, text_cfg.hidden_size)[m_l], num_experts, sal_l, cnt_l, None)

            # Propagate h_val_base through UNPRUNED 512-expert layer l_idx
            for v_start in range(0, n_v, BATCH_SIZE):
                v_end = min(v_start + BATCH_SIZE, n_v)
                hb = h_val_base[v_start:v_end].to("cuda", dtype=torch.bfloat16)
                bm = attn_mask[n_t + n_l + v_start : n_t + n_l + v_end]
                pos_emb, full_mask, conv_mask = build_batch_pos_and_masks(bm, hb)
                h_out = layer(hb, position_embeddings=pos_emb, attention_mask=full_mask, conv_mask=conv_mask)
                h_val_base[v_start:v_end] = h_out.cpu()

        # Select top-440 experts via Contrastive REAP + HOPE + Target Floor Guard
        s_t_np = (sal_t / torch.clamp(cnt_t, min=1.0)).cpu().numpy()
        s_l_np = (sal_l / torch.clamp(cnt_l, min=1.0)).cpu().numpy()
        coact_np = coact_t.cpu().numpy()
        kept_idx, stats = select_experts_contrastive_reap(s_t_np, s_l_np, coact_np, TARGET_EXPERTS)
        stats["layer_idx"] = l_idx
        layer_reports.append(stats)
        kept_indices_map[str(l_idx)] = [int(x) for x in kept_idx]

        # Save NF4 quantized pruned layer for Stage 2 QLoRA BEFORE mutating layer
        nf4_payload = quantize_layer_to_nf4_payload(layer, kept_idx, l_idx)
        torch.save(nf4_payload, str(NF4_DIR / f"layer_{l_idx:02d}.pt"))
        del nf4_payload

        # Prune layer in-place (512 -> 440) and propagate h_all (target + legacy + val_pruned)
        kept_t = torch.tensor(kept_idx, dtype=torch.long, device="cuda")
        layer.mlp.gate.weight = torch.nn.Parameter(layer.mlp.gate.weight.data[kept_t].contiguous(), requires_grad=False)
        layer.mlp.gate.num_experts = TARGET_EXPERTS
        layer.mlp.experts.gate_up_proj = torch.nn.Parameter(layer.mlp.experts.gate_up_proj.data[kept_t].contiguous(), requires_grad=False)
        layer.mlp.experts.down_proj = torch.nn.Parameter(layer.mlp.experts.down_proj.data[kept_t].contiguous(), requires_grad=False)
        layer.mlp.experts.num_experts = TARGET_EXPERTS

        with torch.no_grad():
            for start in range(0, n_tot, BATCH_SIZE):
                end = min(start + BATCH_SIZE, n_tot)
                hb = h_all[start:end].to("cuda", dtype=torch.bfloat16)
                bm = attn_mask[start:end]
                pos_emb, full_mask, conv_mask = build_batch_pos_and_masks(bm, hb)
                h_out = layer(hb, position_embeddings=pos_emb, attention_mask=full_mask, conv_mask=conv_mask)
                h_all[start:end] = h_out.cpu()

        # Cleanup layer + evict raw HF shards for layer l_idx
        del layer
        evict_shards(set(shards_l))
        torch.cuda.empty_cache()
        gc.collect()

        elapsed_l = time.time() - lt0
        log(
            f"Layer {l_idx:02d}/47 DONE ({elapsed_l:.1f}s) | kept={TARGET_EXPERTS} "
            f"core_kept={stats['protected_core_kept']}/{stats['protected_core_total']} "
            f"sal_kept={stats['mean_target_saliency_kept']:.4f} sal_pruned={stats['mean_target_saliency_pruned']:.4f} "
            f"| Disk free: {disk_free_gib():.1f} GiB"
        )

    # Final Delta-PPL Gate on 32 held-out v1.1 validation sequences
    log("Computing exact Delta-PPL gate (Base 512 vs REAP-440) on 32 held-out v1.1 valid sequences...")
    common_sd = st_load_torch(str(NF4_DIR / "dense_common.safetensors"), device="cuda")
    lm_head_w = common_sd["lm_head.weight"].to(torch.bfloat16)
    hc_mixer = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False).to(dtype=torch.bfloat16)
    hc_mixer.load_state_dict(
        {k.replace("hyper_connection_mixer.", ""): v for k, v in common_sd.items() if k.startswith("hyper_connection_mixer.")},
        strict=True,
    )
    hc_mixer = hc_mixer.to("cuda").eval()

    def eval_ppl(h_val: torch.Tensor) -> float:
        total_nll = 0.0
        total_toks = 0
        val_ids = input_ids[n_t + n_l :]
        val_mask = attn_mask[n_t + n_l :]
        with torch.no_grad():
            for s in range(0, n_v, 4):
                e = min(s + 4, n_v)
                hb = h_val[s:e].to("cuda", dtype=torch.bfloat16)
                h_final = hc_mixer(hb)  # [B, T, H]
                logits = F.linear(h_final[:, :-1, :], lm_head_w).float()
                targets = val_ids[s:e, 1:].to("cuda")
                mask = val_mask[s:e, 1:].to("cuda").bool()
                loss = F.cross_entropy(logits[mask], targets[mask], reduction="sum")
                total_nll += float(loss.item())
                total_toks += int(mask.sum().item())
        return math.exp(total_nll / max(total_toks, 1))

    ppl_base = eval_ppl(h_val_base)
    ppl_reap = eval_ppl(h_all[n_t + n_l :])
    delta_ppl_pct = ((ppl_reap - ppl_base) / max(ppl_base, 1e-9)) * 100.0
    ppl_pass = delta_ppl_pct <= 2.0

    log(f"DELTA-PPL GATE: Base-512 PPL={ppl_base:.4f} | REAP-440 PPL={ppl_reap:.4f} | Delta={delta_ppl_pct:+.3f}% | PASS={ppl_pass}")

    # Write pruned config.json (num_experts=440, mtp_num_experts=512)
    raw_cfg = json.loads((WORK_DIR / "data/tokenizer/config.json").read_text())
    raw_cfg["text_config"]["num_experts"] = TARGET_EXPERTS
    raw_cfg["text_config"]["mtp_num_experts"] = 512
    raw_cfg["text_config"]["mtp_num_experts_per_tok"] = 10
    (OUT_DIR / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "source_experts": 512,
        "target_experts": TARGET_EXPERTS,
        "mtp_num_experts": 512,
        "contrast_lambda": CONTRAST_LAMBDA,
        "hope_beta": HOPE_BETA,
        "target_floor_quantile": TARGET_FLOOR_QUANTILE,
        "kept_expert_indices": kept_indices_map,
        "layer_reports": layer_reports,
    }
    (OUT_DIR / "reap_440_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "stage": "Phase 1 Streaming Contrastive REAP (512 -> 440)",
        "status": "PASS" if ppl_pass else "WARN_DELTA_PPL",
        "elapsed_sec": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "calibration_counts": {"target": n_t, "legacy": n_l, "val": n_v, "max_len": MAX_LEN},
        "ppl_base_512": round(ppl_base, 4),
        "ppl_reap_440": round(ppl_reap, 4),
        "delta_ppl_pct": round(delta_ppl_pct, 4),
        "delta_ppl_gate_pass": ppl_pass,
        "disk_free_gib": round(disk_free_gib(), 2),
    }
    (OUT_DIR / "PHASE1_REAP_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    log("Phase 1 COMPLETE! Receipt written to /content/reap440_out/PHASE1_REAP_RECEIPT.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
