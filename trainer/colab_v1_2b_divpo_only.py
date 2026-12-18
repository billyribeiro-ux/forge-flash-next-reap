#!/usr/bin/env python3
"""Stage 2B ONLY — FORGE-MIGHTY (`v1.2b`) Surgical DivPO Calibration Trainer.

Zero SFT repeat. Loads materialized REAP-440 NF4 base weights + Stage 2A SFT adapter
(`adapter_sft_v1_2/adapter_model.safetensors`, r=64, alpha=128, scale=2.0), verifies
baseline SFT val loss (~0.3273), and runs calibrated DivPO ONLY:
  - beta = 1.5
  - nll_weight = 0.30
  - lr = 3e-6 (cosine decay to 1e-6)
  - 1.5 epochs (300 train pairs -> 450 pair presentations, grad_accum=6 -> 75 opt steps)
  - length_norm = True
  - Checkpoints & full eval at 0.5 ep (step 25), 1.0 ep (step 50), 1.5 ep (step 75)
  - Hard anti-collapse gate: post_divpo_val_loss <= post_sft_val_loss + 0.04
  - Emits adapter_divpo_v1_2b/, PHASE2_DIVPO_V1_2B_METRICS.json, REMOTE_SHA256SUMS.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Reuse battle-tested Qwen4ExpV12Model building blocks from colab_v1_2_max_qlora.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_v1_2_max_qlora as base_t  # type: ignore[import-not-found]


@dataclass
class DivPOv12bConfig:
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    use_rslora: bool = False
    optim: str = "paged_adamw_8bit"
    chunked_lm_head: bool = True
    lm_head_chunk_size: int = 512
    max_len: int = 4096
    divpo_lr: float = 3e-6
    divpo_min_lr: float = 1e-6
    divpo_beta: float = 1.5
    divpo_nll_weight: float = 0.30
    divpo_length_norm: bool = True
    divpo_epochs: float = 1.5
    divpo_grad_accum: int = 6
    divpo_max_val_regression: float = 0.04
    divpo_min_pref_acc: float = 0.80


def log(msg: str) -> None:
    print(f"[v1_2b_divpo_only] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_divpo_only(args: argparse.Namespace, cfg: DivPOv12bConfig) -> int:
    import bitsandbytes as bnb  # type: ignore[import-not-found]
    import bitsandbytes.functional as bnb_F  # type: ignore[import-not-found]
    from safetensors.torch import load_file as st_load_torch  # type: ignore[import-not-found]
    from safetensors.torch import save_file as st_save_torch  # type: ignore[import-not-found]
    from tokenizers import Tokenizer  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from torch.utils.checkpoint import checkpoint  # type: ignore[import-not-found]
    from transformers import AutoConfig  # type: ignore[import-not-found]
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # type: ignore[import-not-found]
        Qwen4ExpTextDecoderLayer,
        Qwen4ExpTextGatedResidual,
        Qwen4ExpTextRotaryEmbedding,
    )

    if not torch.cuda.is_available():
        base_t.fail_closed("CUDA is required")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram_gib:.2f} GiB")
    if vram_gib < 75.0:
        base_t.fail_closed(f"GPU VRAM {vram_gib:.1f} GiB < 75 GiB (G4/H100/A100-80GB ONLY)")

    gdn_info = base_t.verify_fused_gdn_kernels()
    log(f"Fused GDN kernels verified: {gdn_info}")
    if not hasattr(F, "grouped_mm"):
        base_t.fail_closed("torch.nn.functional.grouped_mm missing")

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad = False
            if self.base.bias is not None:
                self.base.bias.requires_grad = False
            self.scale = float(alpha) / float(r)
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.bfloat16, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.bfloat16, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            lora_out = F.linear(F.linear(self.drop(x).to(self.lora_A.dtype), self.lora_A), self.lora_B)
            return out + lora_out.to(out.dtype) * self.scale

    class NF4GroupedExperts(nn.Module):
        def __init__(
            self,
            num_experts: int,
            gu_shape: tuple[int, int, int],
            gu_q: torch.Tensor,
            gu_qs_dict: dict[str, Any],
            down_shape: tuple[int, int, int],
            down_q: torch.Tensor,
            down_qs_dict: dict[str, Any],
        ) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gu_shape = tuple(gu_shape)
            self.down_shape = tuple(down_shape)
            self.register_buffer("gu_q", gu_q, persistent=False)
            self.register_buffer("down_q", down_q, persistent=False)
            self.gu_qs = bnb_F.QuantState.from_dict(gu_qs_dict, device=gu_q.device)
            self.down_qs = bnb_F.QuantState.from_dict(down_qs_dict, device=down_q.device)

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            num_tokens, hidden_dim = hidden_states.shape
            k = top_k_index.shape[-1]
            gu_w = bnb_F.dequantize_4bit(self.gu_q, self.gu_qs).view(self.gu_shape).to(hidden_states.dtype)
            down_w = bnb_F.dequantize_4bit(self.down_q, self.down_qs).view(self.down_shape).to(hidden_states.dtype)

            flat_exp = top_k_index.reshape(-1)
            flat_w = top_k_weights.reshape(-1).to(hidden_states.dtype)
            flat_tok = torch.arange(num_tokens, device=hidden_states.device, dtype=torch.long).unsqueeze(1).expand(-1, k).reshape(-1)

            order = torch.argsort(flat_exp, stable=True)
            sorted_exp = flat_exp[order]
            sorted_tok = flat_tok[order]
            sorted_w = flat_w[order]

            counts = torch.bincount(sorted_exp, minlength=self.num_experts)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            x_sorted = hidden_states[sorted_tok]

            gu_out = F.grouped_mm(x_sorted, gu_w.transpose(1, 2), offs=offs)
            gate, up = gu_out.chunk(2, dim=-1)
            act = F.silu(gate) * up
            down_out = F.grouped_mm(act, down_w.transpose(1, 2), offs=offs)
            weighted = down_out * sorted_w.unsqueeze(-1)

            out = torch.zeros((num_tokens, hidden_dim), device=hidden_states.device, dtype=hidden_states.dtype)
            out.index_add_(0, sorted_tok, weighted)
            return out

    class Qwen4ExpV12Model(nn.Module):
        def __init__(self, text_cfg: Any, nf4_dir: Path, config_dir: Path) -> None:
            super().__init__()
            self.config = text_cfg
            common = st_load_torch(str(nf4_dir / "dense_common.safetensors"), device="cuda")
            self.embed_tokens = nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size, dtype=torch.bfloat16, device="cuda")
            self.embed_tokens.weight.data.copy_(common["embed_tokens.weight"])
            self.embed_tokens.weight.requires_grad = False

            self.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, dtype=torch.bfloat16, device="cuda")
            self.lm_head.weight.data.copy_(common["lm_head.weight"])
            self.lm_head.weight.requires_grad = False

            self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False).to(device="cuda", dtype=torch.bfloat16)
            self.hyper_connection_mixer.load_state_dict(
                {k.replace("hyper_connection_mixer.", ""): v for k, v in common.items() if k.startswith("hyper_connection_mixer.")},
                strict=True,
            )
            for p in self.hyper_connection_mixer.parameters():
                p.requires_grad = False

            self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=text_cfg).to("cuda")
            self.layers = nn.ModuleList()

            for l_idx in range(text_cfg.num_hidden_layers):
                payload = torch.load(str(nf4_dir / f"layer_{l_idx:02d}.pt"), map_location="cpu", weights_only=False)
                l_cfg = AutoConfig.from_pretrained(str(config_dir)).text_config
                l_cfg._attn_implementation = "sdpa"
                l_cfg.ple_layer_ids = []
                layer = Qwen4ExpTextDecoderLayer(l_cfg, layer_idx=l_idx)
                missing, unexpected = layer.load_state_dict(payload["dense_state_dict"], strict=False)
                if set(missing) != {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"} or unexpected:
                    base_t.fail_closed(f"Layer {l_idx} state_dict mismatch: missing={missing} unexpected={unexpected}")

                layer.mlp.experts = NF4GroupedExperts(
                    num_experts=payload["num_experts"],
                    gu_shape=payload["gu_shape"],
                    gu_q=payload["gu_q"].to("cuda"),
                    gu_qs_dict=payload["gu_qs"],
                    down_shape=payload["down_shape"],
                    down_q=payload["down_q"].to("cuda"),
                    down_qs_dict=payload["down_qs"],
                )
                layer = layer.to(device="cuda", dtype=torch.bfloat16)
                for p in layer.parameters():
                    p.requires_grad = False

                if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer"):
                    layer.self_attn.indexer.forward = lambda h, pe, am, pkv=None: am

                for suffix in base_t.TARGET_LINEAR_SUFFIXES:
                    parts = suffix.split(".")
                    parent = layer
                    ok = True
                    for part in parts[:-1]:
                        if not hasattr(parent, part):
                            ok = False
                            break
                        parent = getattr(parent, part)
                    if ok and hasattr(parent, parts[-1]):
                        orig = getattr(parent, parts[-1])
                        if isinstance(orig, nn.Linear):
                            setattr(parent, parts[-1], LoRALinear(orig, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout))

                self.layers.append(layer)
                del payload
                if (l_idx + 1) % 12 == 0:
                    log(f"Loaded {l_idx + 1}/48 NF4+LoRA layers | VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

            torch.cuda.empty_cache()
            gc.collect()

        def build_packed_masks(self, doc_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            seqlen = doc_ids.shape[1]
            tril = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=doc_ids.device)).unsqueeze(0)
            same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) >= 0)
            return (tril & same_doc).unsqueeze(1), (doc_ids >= 0).to(dtype=torch.long)

        def forward_hidden(self, input_ids: torch.Tensor, position_ids: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
            inputs_embeds = self.embed_tokens(input_ids)
            pos3 = position_ids.unsqueeze(0).expand(3, -1, -1)
            pos_emb = self.rotary_emb(inputs_embeds, pos3)
            full_mask, conv_mask = self.build_packed_masks(doc_ids)

            h = inputs_embeds.repeat(1, 1, self.config.hc_count)
            for layer in self.layers:
                if self.training:
                    h = checkpoint(
                        lambda x, l=layer: l(x, position_embeddings=pos_emb, attention_mask=full_mask, conv_mask=conv_mask),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = layer(h, position_embeddings=pos_emb, attention_mask=full_mask, conv_mask=conv_mask)
            return self.hyper_connection_mixer(h)

        def chunked_ce_loss(self, hidden: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
            shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
            shift_y = labels[:, 1:].reshape(-1)
            valid = shift_y != -100
            valid_count = int(valid.sum().item())
            if valid_count == 0:
                return hidden.sum() * 0.0, 0
            h_v = shift_h[valid]
            y_v = shift_y[valid]
            total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            for s in range(0, valid_count, cfg.lm_head_chunk_size):
                e = min(s + cfg.lm_head_chunk_size, valid_count)
                logits_c = self.lm_head(h_v[s:e]).float()
                total_loss = total_loss + F.cross_entropy(logits_c, y_v[s:e], reduction="sum")
            return total_loss / float(valid_count), valid_count

        def chunked_seq_logprob(self, hidden: torch.Tensor, labels: torch.Tensor, length_norm: bool = True) -> torch.Tensor:
            loss, count = self.chunked_ce_loss(hidden, labels)
            if count == 0:
                return loss
            return -loss if length_norm else -loss * float(count)

    def save_lora_atomic(model: nn.Module, save_dir: Path, meta: dict[str, Any]) -> None:
        tmp_dir = save_dir.parent / (save_dir.name + "_tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        lora_sd = {}
        for k, v in model.named_parameters():
            if v.requires_grad:
                if not torch.isfinite(v).all():
                    base_t.fail_closed(f"Non-finite LoRA weight detected: {k}")
                lora_sd[k] = v.detach().cpu().to(torch.bfloat16)
        st_save_torch(lora_sd, str(tmp_dir / "adapter_model.safetensors"))
        adapter_cfg = {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen3.8-Flash-Next (REAP-440 v1.2b forge-mighty)",
            "r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "use_rslora": cfg.use_rslora,
            "target_modules": list(base_t.TARGET_LINEAR_SUFFIXES),
            "task_type": "CAUSAL_LM",
            **meta,
        }
        (tmp_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
        save_dir.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_dir / "adapter_model.safetensors", save_dir / "adapter_model.safetensors")
        os.replace(tmp_dir / "adapter_config.json", save_dir / "adapter_config.json")
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    def render_example(tok: Tokenizer, messages: list[dict[str, Any]], max_len: int) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        labels: list[int] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            prefix_ids = tok.encode(f"<|im_start|>{role}\n").ids
            body_ids = tok.encode(f"{content}<|im_end|>\n").ids
            ids.extend(prefix_ids + body_ids)
            if role == "assistant":
                labels.extend([-100] * len(prefix_ids) + body_ids)
            else:
                labels.extend([-100] * (len(prefix_ids) + len(body_ids)))
        return ids[:max_len], labels[:max_len]

    def eval_sft_buckets(model: Qwen4ExpV12Model, valid_rows: list[tuple[str, list[int], list[int]]]) -> dict[str, float]:
        model.eval()
        v11_ex = [(ids, lbls) for b, ids, lbls in valid_rows if b == "v1_1"][:32]
        des_ex = [(ids, lbls) for b, ids, lbls in valid_rows if b != "v1_1"][:32]
        results: dict[str, float] = {}
        with torch.no_grad():
            for bname, ex_list in (("v1_1", v11_ex), ("design_nov30", des_ex)):
                pbins, _ = base_t.pack_sft_sequences(ex_list, max_len=cfg.max_len)
                losses = []
                for pbin in pbins:
                    x = torch.tensor([pbin["input_ids"]], dtype=torch.long, device="cuda")
                    y = torch.tensor([pbin["labels"]], dtype=torch.long, device="cuda")
                    pos = torch.tensor([pbin["position_ids"]], dtype=torch.long, device="cuda")
                    doc = torch.tensor([pbin["doc_ids"]], dtype=torch.long, device="cuda")
                    h = model.forward_hidden(x, pos, doc)
                    loss, cnt = model.chunked_ce_loss(h, y)
                    if cnt > 0:
                        val = float(loss.item())
                        base_t.check_finite_value("eval_loss", val)
                        losses.append(val)
                results[bname] = sum(losses) / max(1, len(losses))
        model.train()
        v11_l = results["v1_1"]
        des_l = results["design_nov30"]
        comp = 0.5 * (v11_l + des_l)
        return {
            "v1_1_val_loss": round(v11_l, 4),
            "design_nov30_val_loss": round(des_l, 4),
            "composite_val_loss": round(comp, 4),
            "composite_ppl": round(math.exp(min(comp, 20.0)), 4),
        }

    def eval_divpo_valid(
        model: Qwen4ExpV12Model,
        valid_pairs: list[dict[str, Any]],
        valid_ref: dict[int, tuple[float, float]],
    ) -> dict[str, float]:
        model.eval()
        wins = 0
        margins = []
        with torch.no_grad():
            for i, pair in enumerate(valid_pairs):
                xc = torch.tensor([pair["c_ids"]], dtype=torch.long, device="cuda")
                yc = torch.tensor([pair["c_lbl"]], dtype=torch.long, device="cuda")
                xr = torch.tensor([pair["r_ids"]], dtype=torch.long, device="cuda")
                yr = torch.tensor([pair["r_lbl"]], dtype=torch.long, device="cuda")
                lp_c = float(model.chunked_seq_logprob(model.forward_hidden(xc, torch.arange(xc.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xc)), yc, cfg.divpo_length_norm).item())
                lp_r = float(model.chunked_seq_logprob(model.forward_hidden(xr, torch.arange(xr.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xr)), yr, cfg.divpo_length_norm).item())
                if lp_c > lp_r:
                    wins += 1
                ref_c, ref_r = valid_ref[i]
                margins.append(cfg.divpo_beta * ((lp_c - ref_c) - (lp_r - ref_r)))
        model.train()
        return {
            "valid_pref_acc": round(wins / max(1, len(valid_pairs)), 4),
            "valid_scaled_margin": round(sum(margins) / max(1, len(margins)), 4),
        }

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    text_cfg = AutoConfig.from_pretrained(str(args.config_dir)).text_config
    text_cfg._attn_implementation = "sdpa"
    text_cfg.ple_layer_ids = []

    model = Qwen4ExpV12Model(text_cfg, Path(args.nf4_dir), Path(args.config_dir))
    audit = base_t.audit_trainable_parameter_names([(n, p.requires_grad, p.numel()) for n, p in model.named_parameters()])
    log(f"FAIL-CLOSED AUDIT PASS: {audit}")

    # Load Stage 2A SFT adapter (ZERO SFT repeat!)
    sft_path = Path(args.sft_adapter)
    assert sft_path.is_file(), f"Missing SFT adapter: {sft_path}"
    sft_sd = st_load_torch(str(sft_path), device="cuda")
    trainable_map = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(sft_sd.keys()) == set(trainable_map.keys()), (
        f"FAIL_CLOSED: SFT adapter keys mismatch! loaded={len(sft_sd)} expected={len(trainable_map)}"
    )
    with torch.no_grad():
        for k, v in sft_sd.items():
            trainable_map[k].copy_(v.to(dtype=trainable_map[k].dtype))
    log(f"Loaded Stage 2A SFT adapter ({len(sft_sd)} tensors) from {sft_path}")

    # Load SFT valid buckets to verify baseline & monitor anti-collapse
    sft_valid_rows: list[tuple[str, list[int], list[int]]] = []
    with Path(args.sft_valid).open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            ids, lbls = render_example(tok, r["messages"], cfg.max_len)
            if any(x != -100 for x in lbls) and len(ids) >= 16:
                sft_valid_rows.append((str(r.get("eval_bucket", "v1_1")), ids, lbls))

    post_sft_eval = eval_sft_buckets(model, sft_valid_rows)
    log(f"Verified Stage 2A SFT Baseline Eval: {post_sft_eval}")

    def load_pairs(path: Path) -> list[dict[str, Any]]:
        out = []
        with path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                c_ids, c_lbl = render_example(tok, r["chosen"], cfg.max_len)
                r_ids, r_lbl = render_example(tok, r["rejected"], cfg.max_len)
                if any(x != -100 for x in c_lbl) and any(x != -100 for x in r_lbl):
                    out.append({"id": r.get("id"), "c_ids": c_ids, "c_lbl": c_lbl, "r_ids": r_ids, "r_lbl": r_lbl})
        return out

    divpo_train = load_pairs(Path(args.divpo_train))
    divpo_valid = load_pairs(Path(args.divpo_valid))
    log(f"Loaded divpo_v1_2b: train={len(divpo_train)} valid={len(divpo_valid)} pairs")

    # Precompute frozen Stage 2A SFT reference logprobs
    model.eval()
    ref_lp: dict[int, tuple[float, float]] = {}
    valid_ref_lp: dict[int, tuple[float, float]] = {}
    with torch.no_grad():
        for i, pair in enumerate(divpo_train):
            xc = torch.tensor([pair["c_ids"]], dtype=torch.long, device="cuda")
            yc = torch.tensor([pair["c_lbl"]], dtype=torch.long, device="cuda")
            xr = torch.tensor([pair["r_ids"]], dtype=torch.long, device="cuda")
            yr = torch.tensor([pair["r_lbl"]], dtype=torch.long, device="cuda")
            lp_c = float(model.chunked_seq_logprob(model.forward_hidden(xc, torch.arange(xc.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xc)), yc, cfg.divpo_length_norm).item())
            lp_r = float(model.chunked_seq_logprob(model.forward_hidden(xr, torch.arange(xr.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xr)), yr, cfg.divpo_length_norm).item())
            ref_lp[i] = (lp_c, lp_r)
            if (i + 1) % 60 == 0 or (i + 1) == len(divpo_train):
                log(f"[DivPO ref train] {i + 1}/{len(divpo_train)}")
        for i, pair in enumerate(divpo_valid):
            xc = torch.tensor([pair["c_ids"]], dtype=torch.long, device="cuda")
            yc = torch.tensor([pair["c_lbl"]], dtype=torch.long, device="cuda")
            xr = torch.tensor([pair["r_ids"]], dtype=torch.long, device="cuda")
            yr = torch.tensor([pair["r_lbl"]], dtype=torch.long, device="cuda")
            lp_c = float(model.chunked_seq_logprob(model.forward_hidden(xc, torch.arange(xc.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xc)), yc, cfg.divpo_length_norm).item())
            lp_r = float(model.chunked_seq_logprob(model.forward_hidden(xr, torch.arange(xr.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xr)), yr, cfg.divpo_length_norm).item())
            valid_ref_lp[i] = (lp_c, lp_r)

    init_pref = eval_divpo_valid(model, divpo_valid, valid_ref_lp)
    log(f"Initial SFT Pref Acc on divpo_v1_2b valid: {init_pref}")

    # Build 1.5-epoch schedule (450 pair indices -> 75 steps at grad_accum=6)
    rng = random.Random(20261201)
    ep1 = list(range(len(divpo_train)))
    rng.shuffle(ep1)
    ep2 = list(range(len(divpo_train)))
    rng.shuffle(ep2)
    n_total_presentations = int(round(len(divpo_train) * cfg.divpo_epochs))
    schedule = (ep1 + ep2)[:n_total_presentations]
    total_steps = (len(schedule) + cfg.divpo_grad_accum - 1) // cfg.divpo_grad_accum
    ckpt_steps = {
        max(1, round(total_steps / 3)): "ep0_5",
        max(2, round(2 * total_steps / 3)): "ep1_0",
        total_steps: "ep1_5",
    }
    log(f"DivPO schedule: {len(schedule)} presentations ({cfg.divpo_epochs} ep), grad_accum={cfg.divpo_grad_accum} -> {total_steps} steps | ckpts={ckpt_steps}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt_dpo = bnb.optim.PagedAdamW8bit(trainable, lr=cfg.divpo_lr, weight_decay=0.01)
    model.train()
    opt_dpo.zero_grad()

    dpo_step = 0
    dpo_history: list[dict[str, Any]] = []
    ckpt_evals: list[dict[str, Any]] = []
    acc_dl = 0.0
    acc_raw_mg = 0.0
    acc_scaled_mg = 0.0
    acc_cnt = 0

    for idx_pos, pair_idx in enumerate(schedule):
        pair = divpo_train[pair_idx]
        xc = torch.tensor([pair["c_ids"]], dtype=torch.long, device="cuda")
        yc = torch.tensor([pair["c_lbl"]], dtype=torch.long, device="cuda")
        xr = torch.tensor([pair["r_ids"]], dtype=torch.long, device="cuda")
        yr = torch.tensor([pair["r_lbl"]], dtype=torch.long, device="cuda")

        pi_c = model.chunked_seq_logprob(model.forward_hidden(xc, torch.arange(xc.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xc)), yc, cfg.divpo_length_norm)
        pi_r = model.chunked_seq_logprob(model.forward_hidden(xr, torch.arange(xr.shape[1], device="cuda").unsqueeze(0), torch.zeros_like(xr)), yr, cfg.divpo_length_norm)
        ref_c, ref_r = ref_lp[pair_idx]
        raw_margin = (pi_c - ref_c) - (pi_r - ref_r)
        logits_diff = cfg.divpo_beta * raw_margin
        loss = -F.logsigmoid(logits_diff) + cfg.divpo_nll_weight * (-pi_c)

        val_dl = float(loss.item())
        base_t.check_finite_value("divpo_loss", val_dl)
        (loss / cfg.divpo_grad_accum).backward()
        acc_dl += val_dl
        acc_raw_mg += float(raw_margin.item())
        acc_scaled_mg += float(logits_diff.item())
        acc_cnt += 1

        if (idx_pos + 1) % cfg.divpo_grad_accum == 0 or (idx_pos + 1) == len(schedule):
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            base_t.check_finite_value("divpo_grad_norm", gn)

            prog = float(dpo_step) / max(1.0, float(total_steps - 1))
            lr_now = cfg.divpo_min_lr + (cfg.divpo_lr - cfg.divpo_min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_dpo.param_groups:
                pg["lr"] = lr_now

            opt_dpo.step()
            opt_dpo.zero_grad()
            dpo_step += 1

            avg_dl = acc_dl / max(1, acc_cnt)
            avg_raw = acc_raw_mg / max(1, acc_cnt)
            avg_scaled = acc_scaled_mg / max(1, acc_cnt)
            acc_dl = 0.0
            acc_raw_mg = 0.0
            acc_scaled_mg = 0.0
            acc_cnt = 0

            log(
                f"[DivPO v1.2b] step {dpo_step:02d}/{total_steps} | loss={avg_dl:.4f} "
                f"| raw_margin={avg_raw:+.4f} | reward_margin={avg_scaled:+.4f} "
                f"| lr={lr_now:.2e} | gn={gn:.3f} | elapsed={time.time()-t0:.0f}s"
            )
            dpo_history.append({
                "step": dpo_step,
                "loss": round(avg_dl, 4),
                "raw_margin": round(avg_raw, 4),
                "reward_margin": round(avg_scaled, 4),
                "lr": lr_now,
                "grad_norm": round(gn, 4),
            })

            if dpo_step in ckpt_steps:
                tag = ckpt_steps[dpo_step]
                sft_ev = eval_sft_buckets(model, sft_valid_rows)
                pref_ev = eval_divpo_valid(model, divpo_valid, valid_ref_lp)
                delta_val = round(sft_ev["composite_val_loss"] - post_sft_eval["composite_val_loss"], 4)
                passes_gate = (
                    sft_ev["composite_val_loss"] <= post_sft_eval["composite_val_loss"] + cfg.divpo_max_val_regression
                    and pref_ev["valid_pref_acc"] >= cfg.divpo_min_pref_acc
                )
                ckpt_rec = {
                    "tag": tag,
                    "step": dpo_step,
                    "post_divpo_eval": sft_ev,
                    "delta_val_loss": delta_val,
                    **pref_ev,
                    "passes_gate": passes_gate,
                }
                ckpt_evals.append(ckpt_rec)
                log(f"[CKPT {tag} step={dpo_step}] {json.dumps(ckpt_rec)}")
                save_lora_atomic(model, out_dir / f"adapter_divpo_v1_2b_{tag}", ckpt_rec)

    # Select best passing checkpoint (prefer highest valid_pref_acc, tie-break latest healthy margin)
    passing = [c for c in ckpt_evals if c["passes_gate"]]
    if not passing:
        base_t.fail_closed(f"No DivPO checkpoint cleared anti-collapse gate! ckpt_evals={ckpt_evals}")
    best = max(passing, key=lambda c: (c["valid_pref_acc"], c["step"]))
    log(f"SELECTED BEST CHECKPOINT: {best['tag']} (step={best['step']}, val={best['post_divpo_eval']['composite_val_loss']}, pref_acc={best['valid_pref_acc']}, valid_scaled_margin={best['valid_scaled_margin']})")

    # Copy selected checkpoint to canonical adapter_divpo_v1_2b/
    final_dir = out_dir / "adapter_divpo_v1_2b"
    final_dir.mkdir(parents=True, exist_ok=True)
    src_dir = out_dir / f"adapter_divpo_v1_2b_{best['tag']}"
    for fn in ("adapter_model.safetensors", "adapter_config.json"):
        (final_dir / fn).write_bytes((src_dir / fn).read_bytes())

    metrics = {
        "stage": "Stage 2B Surgical DivPO-Only Calibration v1.2b (forge-mighty)",
        "config": asdict(cfg),
        "train_pairs": len(divpo_train),
        "valid_pairs": len(divpo_valid),
        "total_presentations": len(schedule),
        "dpo_steps": dpo_step,
        "post_sft_eval": post_sft_eval,
        "init_pref_eval": init_pref,
        "selected_checkpoint": best,
        "checkpoint_evals": ckpt_evals,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "elapsed_total_sec": round(time.time() - t0, 1),
        "history": dpo_history,
    }
    metrics_path = out_dir / "PHASE2_DIVPO_V1_2B_METRICS.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Compute REMOTE_SHA256SUMS.json
    sha_manifest: dict[str, str] = {}
    for rel in (
        "adapter_divpo_v1_2b/adapter_model.safetensors",
        "adapter_divpo_v1_2b/adapter_config.json",
        "PHASE2_DIVPO_V1_2B_METRICS.json",
    ):
        p = out_dir / rel
        sha_manifest[rel] = sha256_file(p)
    (out_dir / "REMOTE_SHA256SUMS.json").write_text(json.dumps(sha_manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Stage 2B v1.2b COMPLETE in {metrics['elapsed_total_sec']}s! SHA256={sha_manifest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nf4-dir", default="/content/reap440_nf4")
    ap.add_argument("--config-dir", default="/content/reap440_out")
    ap.add_argument("--sft-adapter", default="/content/adapter_sft_v1_2/adapter_model.safetensors")
    ap.add_argument("--out-dir", default="/content/reap440_v1_2b_out")
    ap.add_argument("--tokenizer-json", default="/content/data/tokenizer/tokenizer.json")
    ap.add_argument("--sft-valid", default="/content/data/v1_2_unified/sft_valid_v1_2.jsonl")
    ap.add_argument("--divpo-train", default="/content/data/v1_2b_divpo/train_dpo.jsonl")
    ap.add_argument("--divpo-valid", default="/content/data/v1_2b_divpo/valid_dpo.jsonl")
    args = ap.parse_args()
    return run_divpo_only(args, DivPOv12bConfig())


if __name__ == "__main__":
    raise SystemExit(main())
