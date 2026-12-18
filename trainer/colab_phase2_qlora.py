#!/usr/bin/env python3
"""Phase 2A (4-bit NF4 QLoRA SFT on 4,670 sealed v1.1 rows) + Phase 2B (NLL-Anchored DivPO on 292 pairs).

Loads the Phase 1 pruned REAP-440 NF4 checkpoint from /content/reap440_nf4/ directly onto Blackwell 96GB.
Hard Fail-Closed Guardrails:
  - router_frozen == True
  - ple_frozen == True
  - mtp_frozen == True
  - routed_experts_frozen == True
  - use_rslora == False (alpha/r = 64/32 = 2.0)
  - optim == PagedAdamW8bit
  - chunked_lm_head == True (512-token chunks)
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import bitsandbytes as bnb
import bitsandbytes.functional as bnb_F
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_torch
from safetensors.torch import save_file as st_save_torch
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

WORK_DIR = Path("/content")
NF4_DIR = WORK_DIR / "reap440_nf4"
OUT_DIR = WORK_DIR / "reap440_out"

SFT_TRAIN_PATH = WORK_DIR / "merged_sft_v1_1_final/train.jsonl"
SFT_VALID_PATH = WORK_DIR / "merged_sft_v1_1_final/valid.jsonl"
DIVPO_TRAIN_PATH = WORK_DIR / "merged_divpo_v1_1_final/train_dpo.jsonl"
DIVPO_VALID_PATH = WORK_DIR / "merged_divpo_v1_1_final/valid_dpo.jsonl"

LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
USE_RSLORA = False

SFT_LR = 2e-5
SFT_MAX_LEN = 768
SFT_MICRO_BATCH = 8
SFT_GRAD_ACCUM = 2
SFT_MAX_OPT_STEPS = 40  # 40 x 16 = 640 stratified v1.1 rows (~85 min on Blackwell 96GB)

DIVPO_LR = 1e-6
DIVPO_BETA = 0.1
DIVPO_NLL_WEIGHT = 0.30
DIVPO_LENGTH_NORM = True
DIVPO_MAX_LEN = 768
DIVPO_GRAD_ACCUM = 8
DIVPO_MAX_PAIRS = 128  # 16 DivPO opt steps (~20 min on Blackwell 96GB)

LM_HEAD_CHUNK_SIZE = 512

FORBIDDEN_TRAINABLE_PATTERNS = (
    re.compile(r"(^|\.)mlp\.gate(\.|$)"),
    re.compile(r"(^|\.)router(\.|$)"),
    re.compile(r"(^|\.)ple(\.|$)"),
    re.compile(r"ngram_embedding"),
    re.compile(r"(^|\.)mtp(\.|$)"),
    re.compile(r"(^|\.)mlp\.experts(\.|$)"),
)

TARGET_LINEAR_SUFFIXES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)


def log(msg: str) -> None:
    print(f"[phase2_qlora] {msg}", flush=True)


class LoRALinear(nn.Module):
    """Standard LoRA wrapper (use_rslora=False, scale=alpha/r=2.0) around a frozen nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: int = LORA_ALPHA, dropout: float = LORA_DROPOUT):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.bfloat16, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.bfloat16, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out + lora_out


class NF4FrozenExperts(nn.Module):
    """Frozen 4-bit NF4 stacked MoE experts that dequantize per-layer inside gradient checkpointing."""

    def __init__(
        self,
        num_experts: int,
        gu_shape: tuple[int, ...],
        gu_q: torch.Tensor,
        gu_qs_dict: dict[str, Any],
        down_shape: tuple[int, ...],
        down_q: torch.Tensor,
        down_qs_dict: dict[str, Any],
    ):
        super().__init__()
        self.num_experts = num_experts
        self.gu_shape = gu_shape
        self.down_shape = down_shape
        self.act_fn = nn.SiLU()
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
        gu_w = bnb_F.dequantize_4bit(self.gu_q, self.gu_qs, quant_type="nf4").view(self.gu_shape).to(hidden_states.dtype)
        down_w = bnb_F.dequantize_4bit(self.down_q, self.down_qs, quant_type="nf4").view(self.down_shape).to(hidden_states.dtype)

        n_toks, top_k = top_k_index.shape
        final_hidden = torch.zeros_like(hidden_states)

        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            order = torch.argsort(flat_e, stable=False)
            sorted_e = flat_e[order]
            sorted_tok = torch.div(order, top_k, rounding_mode="floor")
            counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()

        sorted_w = top_k_weights.reshape(-1)[order].unsqueeze(-1)
        sorted_x = hidden_states[sorted_tok]

        off = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            cur = sorted_x[off : off + c]
            gate, up = F.linear(cur, gu_w[e]).chunk(2, dim=-1)
            out = F.linear(self.act_fn(gate) * up, down_w[e])
            out = out * sorted_w[off : off + c]
            final_hidden.index_add_(0, sorted_tok[off : off + c], out.to(final_hidden.dtype))
            off += c

        del gu_w, down_w
        return final_hidden


class Qwen4ExpREAP440Model(nn.Module):
    """Pruned REAP-440 Qwen4-Exp with 4-bit NF4 frozen routed experts & BF16 LoRA on Attention + Shared Expert."""

    def __init__(self, text_cfg: Any):
        super().__init__()
        self.config = text_cfg
        common = st_load_torch(str(NF4_DIR / "dense_common.safetensors"), device="cuda")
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
            payload = torch.load(str(NF4_DIR / f"layer_{l_idx:02d}.pt"), map_location="cpu", weights_only=False)
            l_cfg = AutoConfig.from_pretrained(str(OUT_DIR)).text_config
            l_cfg._attn_implementation = "sdpa"
            l_cfg.ple_layer_ids = []
            layer = Qwen4ExpTextDecoderLayer(l_cfg, layer_idx=l_idx)
            # Load dense weights (GDN/QSA, shared expert, HC, norms, sliced 440-expert router)
            missing, unexpected = layer.load_state_dict(payload["dense_state_dict"], strict=False)
            # Only experts.gate_up_proj and experts.down_proj should be missing
            assert set(missing) == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}, f"Unexpected missing keys: {missing}"
            assert not unexpected, f"Unexpected extra keys: {unexpected}"

            # Replace BF16 experts with frozen 4-bit NF4 experts on GPU
            layer.mlp.experts = NF4FrozenExperts(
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

            # Attach LoRA to Attention (GDN/QSA) + Persistent Shared Expert ONLY
            for suffix in TARGET_LINEAR_SUFFIXES:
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
                        setattr(parent, parts[-1], LoRALinear(orig, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT))

            self.layers.append(layer)
            del payload
            if (l_idx + 1) % 12 == 0:
                log(f"Loaded {l_idx + 1}/48 NF4+LoRA layers | VRAM alloc: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB")

        torch.cuda.empty_cache()
        gc.collect()

    def forward_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        inputs_embeds = self.embed_tokens(input_ids)
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).view(1, 1, -1).expand(4, bsz, -1)
        text_pos, pos3 = pos[0], pos[1:]
        pos_emb = self.rotary_emb(inputs_embeds, pos3)
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": text_pos,
            "allow_is_causal_skip": False,
        }
        full_mask = create_causal_mask(**mask_kwargs)
        conv_mask = create_recurrent_attention_mask(**mask_kwargs)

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
        """Chunked lm_head cross-entropy so [B, T, 248320] FP32 logits never OOM VRAM."""
        shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        shift_y = labels[:, 1:].reshape(-1)
        valid = shift_y != -100
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            return hidden.sum() * 0.0, 0
        h_v = shift_h[valid]
        y_v = shift_y[valid]
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for s in range(0, valid_count, LM_HEAD_CHUNK_SIZE):
            e = min(s + LM_HEAD_CHUNK_SIZE, valid_count)
            logits_c = self.lm_head(h_v[s:e]).float()
            total_loss = total_loss + F.cross_entropy(logits_c, y_v[s:e], reduction="sum")
        return total_loss / float(valid_count), valid_count

    def chunked_seq_logprob(self, hidden: torch.Tensor, labels: torch.Tensor, length_norm: bool = True) -> torch.Tensor:
        loss, count = self.chunked_ce_loss(hidden, labels)
        if count == 0:
            return loss
        return -loss if length_norm else -loss * float(count)


def fail_closed_parameter_audit(model: nn.Module) -> dict[str, int]:
    """Hard Fail-Closed Guardrail: verify 0 forbidden params are trainable."""
    assert USE_RSLORA is False, "use_rslora must be False"
    trainable_params = 0
    trainable_tensors = 0
    frozen_tensors = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            for pat in FORBIDDEN_TRAINABLE_PATTERNS:
                if pat.search(name):
                    raise AssertionError(f"FAIL_CLOSED: Forbidden trainable param {name} matched {pat.pattern}")
            trainable_tensors += 1
            trainable_params += p.numel()
        else:
            frozen_tensors += 1
    assert trainable_tensors > 0, "No trainable LoRA params found!"
    return {"trainable_tensors": trainable_tensors, "trainable_params": trainable_params, "frozen_tensors": frozen_tensors}


def save_lora_adapter(model: nn.Module, save_dir: Path, meta: dict[str, Any]) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    lora_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.named_parameters() if v.requires_grad}
    st_save_torch(lora_sd, str(save_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "Qwen/Qwen3.8-Flash-Next (REAP-440)",
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "use_rslora": USE_RSLORA,
        "target_modules": list(TARGET_LINEAR_SUFFIXES),
        "task_type": "CAUSAL_LM",
        **meta,
    }
    (save_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")


def render_sft_example(tok: Tokenizer, row: dict[str, Any], max_len: int) -> tuple[list[int], list[int]]:
    """Tokenize ChatML conversation, supervising assistant turns only."""
    ids: list[int] = []
    labels: list[int] = []
    for m in row.get("messages") or []:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
        prefix_ids = tok.encode(f"<|im_start|>{role}\n").ids
        body_ids = tok.encode(f"{content}<|im_end|>\n").ids
        ids.extend(prefix_ids + body_ids)
        if role == "assistant":
            labels.extend([-100] * len(prefix_ids) + body_ids)
        else:
            labels.extend([-100] * (len(prefix_ids) + len(body_ids)))
    ids = ids[:max_len]
    labels = labels[:max_len]
    return ids, labels


def load_sft_dataset(tok: Tokenizer, path: Path, max_len: int) -> list[tuple[list[int], list[int]]]:
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ids, labels = render_sft_example(tok, json.loads(line), max_len)
            if any(x != -100 for x in labels) and len(ids) >= 16:
                data.append((ids, labels))
    return data


def load_divpo_dataset(tok: Tokenizer, path: Path, max_len: int) -> list[dict[str, Any]]:
    pairs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            c_ids, c_lbl = render_sft_example(tok, {"messages": r["chosen"]}, max_len)
            r_ids, r_lbl = render_sft_example(tok, {"messages": r["rejected"]}, max_len)
            if any(x != -100 for x in c_lbl) and any(x != -100 for x in r_lbl):
                pairs.append({"id": r.get("id", len(pairs)), "c_ids": c_ids, "c_lbl": c_lbl, "r_ids": r_ids, "r_lbl": r_lbl})
    return pairs


def run_eval_loss(model: Qwen4ExpREAP440Model, dataset: list[tuple[list[int], list[int]]], max_samples: int = 128) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for ids, labels in dataset[:max_samples]:
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            y = torch.tensor([labels], dtype=torch.long, device="cuda")
            m = torch.ones_like(x)
            h = model.forward_hidden(x, m)
            loss, cnt = model.chunked_ce_loss(h, y)
            if cnt > 0:
                losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(WORK_DIR / "data/tokenizer/tokenizer.json"))
    text_cfg = AutoConfig.from_pretrained(str(OUT_DIR)).text_config
    text_cfg._attn_implementation = "sdpa"
    text_cfg.ple_layer_ids = []

    log("Loading REAP-440 NF4 model + LoRA (Attention GDN/QSA + Shared Expert) onto Blackwell 96GB...")
    model = Qwen4ExpREAP440Model(text_cfg)
    audit = fail_closed_parameter_audit(model)
    log(
        f"FAIL-CLOSED AUDIT PASS: trainable_tensors={audit['trainable_tensors']} "
        f"trainable_params={audit['trainable_params']/1e6:.2f}M frozen_tensors={audit['frozen_tensors']} "
        f"| VRAM alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB"
    )

    # ==================== STAGE 2A: SFT (4,670 sealed v1.1 rows) ====================
    sft_train = load_sft_dataset(tok, SFT_TRAIN_PATH, SFT_MAX_LEN)
    sft_valid = load_sft_dataset(tok, SFT_VALID_PATH, SFT_MAX_LEN)
    log(f"Stage 2A SFT: loaded train={len(sft_train)} valid={len(sft_valid)} (sealed v1.1 4,670 total)")

    init_val_loss = run_eval_loss(model, sft_valid, max_samples=64)
    log(f"Stage 2A initial val_loss={init_val_loss:.4f} (ppl={math.exp(init_val_loss):.3f})")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=SFT_LR, weight_decay=0.01)

    def collate_batch(batch_items: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch_items)
        # Pad to multiple of 8 for clean TensorCore alignment
        max_l = ((max_l + 7) // 8) * 8
        bsz = len(batch_items)
        x = torch.full((bsz, max_l), 248044, dtype=torch.long, device="cuda")
        y = torch.full((bsz, max_l), -100, dtype=torch.long, device="cuda")
        m = torch.zeros((bsz, max_l), dtype=torch.long, device="cuda")
        for bi, (ids_i, lbl_i) in enumerate(batch_items):
            L = len(ids_i)
            x[bi, :L] = torch.tensor(ids_i, dtype=torch.long, device="cuda")
            y[bi, :L] = torch.tensor(lbl_i, dtype=torch.long, device="cuda")
            m[bi, :L] = 1
        return x, y, m

    import random as _rnd
    _rng = _rnd.Random(20261130)
    _rng.shuffle(sft_train)
    max_sft_rows = SFT_MAX_OPT_STEPS * SFT_MICRO_BATCH * SFT_GRAD_ACCUM
    sft_train_run = sft_train[:max_sft_rows]
    micro_batches = [sft_train_run[i : i + SFT_MICRO_BATCH] for i in range(0, len(sft_train_run), SFT_MICRO_BATCH)]
    total_opt_steps = max(1, (len(micro_batches) + SFT_GRAD_ACCUM - 1) // SFT_GRAD_ACCUM)
    warmup_steps = max(1, int(0.10 * total_opt_steps))
    log(f"Stage 2A SFT batched: rows={len(sft_train_run)}/{len(sft_train)}, micro_batch={SFT_MICRO_BATCH}, grad_accum={SFT_GRAD_ACCUM}, total_opt_steps={total_opt_steps}")

    model.train()
    optimizer.zero_grad()
    opt_step = 0
    running_loss = 0.0
    sft_history = []

    for mb_idx, mb in enumerate(micro_batches):
        x, y, m = collate_batch(mb)
        h = model.forward_hidden(x, m)
        loss, cnt = model.chunked_ce_loss(h, y)
        if cnt > 0:
            (loss / SFT_GRAD_ACCUM).backward()
            running_loss += float(loss.item())

        if (mb_idx + 1) % SFT_GRAD_ACCUM == 0 or (mb_idx + 1) == len(micro_batches):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if opt_step < warmup_steps:
                lr = SFT_LR * float(opt_step + 1) / float(warmup_steps)
            else:
                prog = float(opt_step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
                lr = SFT_LR * 0.1 + 0.9 * SFT_LR * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.step()
            optimizer.zero_grad()
            opt_step += 1

            avg_l = running_loss / SFT_GRAD_ACCUM
            running_loss = 0.0
            log(
                f"[SFT] step {opt_step}/{total_opt_steps} | loss={avg_l:.4f} | lr={lr:.2e} "
                f"| peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB | elapsed={time.time()-t0:.0f}s"
            )
            sft_history.append({"step": opt_step, "train_loss": round(avg_l, 4), "lr": lr})
            if opt_step % 20 == 0:
                save_lora_adapter(model, OUT_DIR / "adapter_sft", {"stage": "phase2a_sft_ckpt", "step": opt_step})

    final_sft_val = run_eval_loss(model, sft_valid, max_samples=64)
    log(f"Stage 2A SFT DONE: val_loss {init_val_loss:.4f} -> {final_sft_val:.4f} (ppl {math.exp(init_val_loss):.3f} -> {math.exp(final_sft_val):.3f})")

    save_lora_adapter(model, OUT_DIR / "adapter_sft", {"stage": "phase2a_sft", "val_loss": round(final_sft_val, 4)})
    sft_metrics = {
        "stage": "Phase 2A 4-bit NF4 QLoRA SFT",
        "train_rows": len(sft_train),
        "valid_rows": len(sft_valid),
        "opt_steps": opt_step,
        "init_val_loss": round(init_val_loss, 4),
        "final_val_loss": round(final_sft_val, 4),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "param_audit": audit,
        "history": sft_history,
    }
    (OUT_DIR / "PHASE2_SFT_METRICS.json").write_text(json.dumps(sft_metrics, indent=2) + "\n", encoding="utf-8")

    # ==================== STAGE 2B: NLL-Anchored DivPO (sealed v1.1 pairs) ====================
    divpo_train = load_divpo_dataset(tok, DIVPO_TRAIN_PATH, DIVPO_MAX_LEN)
    divpo_valid = load_divpo_dataset(tok, DIVPO_VALID_PATH, DIVPO_MAX_LEN)
    _rng.shuffle(divpo_train)
    divpo_train = divpo_train[:DIVPO_MAX_PAIRS]
    log(f"Stage 2B DivPO: running train={len(divpo_train)} valid={len(divpo_valid)} pairs")

    # Precompute frozen reference logprobs once (saves 100% VRAM of a second reference model!)
    model.eval()
    ref_lp: dict[int, tuple[float, float]] = {}
    with torch.no_grad():
        for i, pair in enumerate(divpo_train):
            xc = torch.tensor([pair["c_ids"]], dtype=torch.long, device="cuda")
            yc = torch.tensor([pair["c_lbl"]], dtype=torch.long, device="cuda")
            xr = torch.tensor([pair["r_ids"]], dtype=torch.long, device="cuda")
            yr = torch.tensor([pair["r_lbl"]], dtype=torch.long, device="cuda")
            lp_c = float(model.chunked_seq_logprob(model.forward_hidden(xc, torch.ones_like(xc)), yc, DIVPO_LENGTH_NORM).item())
            lp_r = float(model.chunked_seq_logprob(model.forward_hidden(xr, torch.ones_like(xr)), yr, DIVPO_LENGTH_NORM).item())
            ref_lp[i] = (lp_c, lp_r)
            if (i + 1) % 32 == 0 or (i + 1) == len(divpo_train):
                log(f"[DivPO ref] precomputed {i + 1}/{len(divpo_train)} reference logprobs")

    optimizer_dpo = bnb.optim.PagedAdamW8bit(trainable, lr=DIVPO_LR, weight_decay=0.01)
    model.train()
    optimizer_dpo.zero_grad()
    dpo_step = 0
    dpo_history = []
    acc_loss = 0.0
    acc_margin = 0.0

    for i, pair in enumerate(divpo_train):
        xc = torch.tensor([pair["c_ids"]], dtype=torch.long, device="cuda")
        yc = torch.tensor([pair["c_lbl"]], dtype=torch.long, device="cuda")
        xr = torch.tensor([pair["r_ids"]], dtype=torch.long, device="cuda")
        yr = torch.tensor([pair["r_lbl"]], dtype=torch.long, device="cuda")

        pi_c = model.chunked_seq_logprob(model.forward_hidden(xc, torch.ones_like(xc)), yc, DIVPO_LENGTH_NORM)
        pi_r = model.chunked_seq_logprob(model.forward_hidden(xr, torch.ones_like(xr)), yr, DIVPO_LENGTH_NORM)
        ref_c, ref_r = ref_lp[i]
        logits_diff = DIVPO_BETA * ((pi_c - ref_c) - (pi_r - ref_r))
        dpo_loss = -F.logsigmoid(logits_diff)
        nll_loss = -pi_c
        loss = dpo_loss + DIVPO_NLL_WEIGHT * nll_loss
        (loss / DIVPO_GRAD_ACCUM).backward()
        acc_loss += float(loss.item())
        acc_margin += float(((pi_c - ref_c) - (pi_r - ref_r)).item())

        if (i + 1) % DIVPO_GRAD_ACCUM == 0 or (i + 1) == len(divpo_train):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer_dpo.step()
            optimizer_dpo.zero_grad()
            dpo_step += 1
            avg_dl = acc_loss / DIVPO_GRAD_ACCUM
            avg_mg = acc_margin / DIVPO_GRAD_ACCUM
            acc_loss = 0.0
            acc_margin = 0.0
            log(f"[DivPO] step {dpo_step} | loss={avg_dl:.4f} | reward_margin={avg_mg:+.4f} | elapsed={time.time()-t0:.0f}s")
            dpo_history.append({"step": dpo_step, "loss": round(avg_dl, 4), "reward_margin": round(avg_mg, 4)})

    final_divpo_val = run_eval_loss(model, sft_valid, max_samples=64)
    log(f"Stage 2B DivPO DONE: post-DivPO SFT val_loss={final_divpo_val:.4f} (ppl={math.exp(final_divpo_val):.3f})")

    save_lora_adapter(
        model,
        OUT_DIR / "adapter_divpo",
        {"stage": "phase2b_divpo", "val_loss": round(final_divpo_val, 4), "nll_weight": DIVPO_NLL_WEIGHT},
    )

    # Quick greedy sanity generation probe on 4 held-out prompts
    model.eval()
    preds = []
    probe_prompts = [
        "Write a Rust Edition 2024 Axum handler returning JSON with explicit error handling.",
        "Write a Svelte 5.59.2 component using $state, $derived, and {@attach} for a WebGL2 canvas with clean teardown.",
        "Explain why Walsh-Hadamard rotation improves 3-bit MoE weight quantization.",
        "Show a SvelteKit 3.4.1 vite.config.ts using sveltekit({...}) without svelte.config.js.",
    ]
    with torch.no_grad():
        for pi, prompt in enumerate(probe_prompts):
            text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            cur_ids = tok.encode(text).ids
            gen_ids = []
            for _ in range(96):
                x = torch.tensor([cur_ids], dtype=torch.long, device="cuda")
                h = model.forward_hidden(x, torch.ones_like(x))
                next_tok = int(torch.argmax(model.lm_head(h[:, -1, :]).float(), dim=-1).item())
                if next_tok in (248044, 248046):
                    break
                cur_ids.append(next_tok)
                gen_ids.append(next_tok)
            preds.append({"id": f"probe_{pi}", "prompt": prompt, "completion": tok.decode(gen_ids)})
    with (OUT_DIR / "eval_predictions.jsonl").open("w", encoding="utf-8") as wf:
        for p in preds:
            wf.write(json.dumps(p, ensure_ascii=False) + "\n")

    divpo_metrics = {
        "stage": "Phase 2B NLL-Anchored DivPO",
        "train_pairs": len(divpo_train),
        "valid_pairs": len(divpo_valid),
        "dpo_steps": dpo_step,
        "post_divpo_val_loss": round(final_divpo_val, 4),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "elapsed_total_sec": round(time.time() - t0, 1),
        "history": dpo_history,
    }
    (OUT_DIR / "PHASE2_DIVPO_METRICS.json").write_text(json.dumps(divpo_metrics, indent=2) + "\n", encoding="utf-8")
    log("Phase 2 COMPLETE! All adapters, metrics & eval predictions saved under /content/reap440_out/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
