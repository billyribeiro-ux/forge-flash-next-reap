#!/usr/bin/env python3
"""Stage 2A — Forge-Flash-Next-REAP v1 Post-REAP Recovery & v1.1 Transfer 4-bit NF4 QLoRA SFT Trainer.

Reuses sealed v1.1 SFT dataset (4,338 train + 332 valid = 4,670 rows).
Hard Fail-Closed Guardrails:
  - router_frozen == True       (all `mlp.gate` / router weights strictly frozen)
  - ple_frozen == True          (51.2B `ple` / `ngram_embedding` table strictly frozen & offloaded)
  - mtp_frozen == True          (`mtp.*` head strictly frozen)
  - routed_experts_frozen == True (sparse routed experts frozen; LoRA adapts Attention GDN/QSA + Shared Expert only)
  - use_rslora == False         (standard alpha/r scaling = 2.0)
  - optim == "paged_adamw_8bit"
  - chunked_lm_head == True
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SEALED_V11_SFT_TRAIN = Path("/Users/billyribeiro/forge-27b-v1/v1_1/data/merged_sft_v1_1_final/train.jsonl")
SEALED_V11_SFT_VALID = Path("/Users/billyribeiro/forge-27b-v1/v1_1/data/merged_sft_v1_1_final/valid.jsonl")
EXPECTED_TRAIN_ROWS = 4338
EXPECTED_VALID_ROWS = 332

# Exact Qwen3.8-Flash-Next (qwen4_exp) trainable LoRA module patterns:
# 36 GDN layers (linear_attn) + 12 QSA layers (self_attn) + 48 Persistent Shared Experts (mlp.shared_expert)
LORA_TARGET_MODULES = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
)

FORBIDDEN_TRAINABLE_PATTERNS = (
    re.compile(r"(^|\.)mlp\.gate(\.|$)"),
    re.compile(r"(^|\.)router(\.|$)"),
    re.compile(r"(^|\.)ple(\.|$)"),
    re.compile(r"ngram_embedding"),
    re.compile(r"(^|\.)mtp(\.|$)"),
    re.compile(r"(^|\.)mlp\.experts(\.|$)"),
)


@dataclass
class SftQLoRAConfig:
    model_id: str = "forge-flash-next-reap-440"
    train_jsonl: str = str(SEALED_V11_SFT_TRAIN)
    valid_jsonl: str = str(SEALED_V11_SFT_VALID)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    use_rslora: bool = False
    optim: str = "paged_adamw_8bit"
    chunked_lm_head: bool = True
    lm_head_chunk_size: int = 1024
    learning_rate: float = 2e-5
    max_seq_len: int = 8192
    grad_accum_steps: int = 16
    router_frozen: bool = True
    ple_frozen: bool = True
    mtp_frozen: bool = True
    routed_experts_frozen: bool = True
    target_modules: tuple[str, ...] = field(default_factory=lambda: LORA_TARGET_MODULES)


def assert_sft_guardrails(cfg: SftQLoRAConfig) -> None:
    if not cfg.router_frozen:
        raise AssertionError("GUARDRAIL VIOLATION: router_frozen must be True")
    if not cfg.ple_frozen:
        raise AssertionError("GUARDRAIL VIOLATION: ple_frozen must be True")
    if not cfg.mtp_frozen:
        raise AssertionError("GUARDRAIL VIOLATION: mtp_frozen must be True")
    if not cfg.routed_experts_frozen:
        raise AssertionError("GUARDRAIL VIOLATION: routed_experts_frozen must be True")
    if cfg.use_rslora is not False:
        raise AssertionError("GUARDRAIL VIOLATION: use_rslora must be False")
    if cfg.optim != "paged_adamw_8bit":
        raise AssertionError(f"GUARDRAIL VIOLATION: optim must be 'paged_adamw_8bit', got {cfg.optim!r}")
    if not cfg.chunked_lm_head:
        raise AssertionError("GUARDRAIL VIOLATION: chunked_lm_head must be True")
    if cfg.lora_alpha / max(cfg.lora_r, 1) != 2.0:
        raise AssertionError(f"GUARDRAIL VIOLATION: lora_alpha/lora_r must be 2.0, got {cfg.lora_alpha}/{cfg.lora_r}")
    if not (cfg.load_in_4bit and cfg.bnb_4bit_quant_type == "nf4"):
        raise AssertionError("GUARDRAIL VIOLATION: 4-bit NF4 QLoRA is required")


def verify_trainable_parameter_audit(param_names_and_flags: list[tuple[str, bool]]) -> dict[str, int]:
    """Fail-closed audit of every parameter name & requires_grad flag."""
    trainable = 0
    frozen = 0
    for name, req_grad in param_names_and_flags:
        if req_grad:
            for pat in FORBIDDEN_TRAINABLE_PATTERNS:
                if pat.search(name):
                    raise AssertionError(f"FORBIDDEN TRAINABLE PARAM DETECTED: {name} (matched {pat.pattern})")
            trainable += 1
        else:
            frozen += 1
    if trainable == 0:
        raise AssertionError("No trainable LoRA parameters found")
    return {"trainable_tensors": trainable, "frozen_tensors": frozen}


def build_synthetic_qwen4_param_audit(cfg: SftQLoRAConfig) -> list[tuple[str, bool]]:
    """Construct realistic Qwen3.8-Flash-Next parameter roster to verify freeze/LoRA mask."""
    params: list[tuple[str, bool]] = [
        ("model.language_model.embed_tokens.weight", False),
        ("lm_head.weight", False),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", not cfg.ple_frozen),
        ("model.language_model.layers.0.mlp.gate.weight", not cfg.router_frozen),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", not cfg.routed_experts_frozen),
        ("model.language_model.layers.0.mlp.experts.down_proj", not cfg.routed_experts_frozen),
        ("mtp.layers.0.mlp.gate.weight", not cfg.mtp_frozen),
        ("mtp.layers.0.self_attn.q_proj.weight", not cfg.mtp_frozen),
        # Trainable LoRA adapters on GDN (layer 0), QSA (layer 3), and Shared Expert
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", True),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", True),
        ("model.language_model.layers.0.linear_attn.out_proj.lora_A.weight", True),
        ("model.language_model.layers.0.linear_attn.out_proj.lora_B.weight", True),
        ("model.language_model.layers.3.self_attn.q_proj.lora_A.weight", True),
        ("model.language_model.layers.3.self_attn.q_proj.lora_B.weight", True),
        ("model.language_model.layers.3.self_attn.o_proj.lora_A.weight", True),
        ("model.language_model.layers.3.self_attn.o_proj.lora_B.weight", True),
        ("model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", True),
        ("model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight", True),
    ]
    return params


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing sealed dataset: {path}")
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run_dry_run(cfg: SftQLoRAConfig) -> dict[str, Any]:
    assert_sft_guardrails(cfg)
    audit_roster = build_synthetic_qwen4_param_audit(cfg)
    audit_counts = verify_trainable_parameter_audit(audit_roster)
    train_rows = count_jsonl_rows(Path(cfg.train_jsonl))
    valid_rows = count_jsonl_rows(Path(cfg.valid_jsonl))
    if train_rows != EXPECTED_TRAIN_ROWS or valid_rows != EXPECTED_VALID_ROWS:
        raise AssertionError(f"Dataset count mismatch: got ({train_rows}, {valid_rows}), expected ({EXPECTED_TRAIN_ROWS}, {EXPECTED_VALID_ROWS})")
    return {
        "trainer": "train_flash_next_reap_sft",
        "status": "PASS",
        "train_rows": train_rows,
        "valid_rows": valid_rows,
        "total_rows": train_rows + valid_rows,
        "param_audit": audit_counts,
        "guardrails": {
            "router_frozen": cfg.router_frozen,
            "ple_frozen": cfg.ple_frozen,
            "mtp_frozen": cfg.mtp_frozen,
            "routed_experts_frozen": cfg.routed_experts_frozen,
            "use_rslora": cfg.use_rslora,
            "optim": cfg.optim,
            "chunked_lm_head": cfg.chunked_lm_head,
            "lora_scale": cfg.lora_alpha / cfg.lora_r,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Forge-Flash-Next-REAP v1 QLoRA SFT Trainer")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inject-unfrozen-router", action="store_true")
    parser.add_argument("--inject-unfrozen-ple", action="store_true")
    parser.add_argument("--inject-unfrozen-mtp", action="store_true")
    parser.add_argument("--inject-rslora", action="store_true")
    parser.add_argument("--inject-bad-optim", action="store_true")
    args = parser.parse_args()

    cfg = SftQLoRAConfig(
        router_frozen=not args.inject_unfrozen_router,
        ple_frozen=not args.inject_unfrozen_ple,
        mtp_frozen=not args.inject_unfrozen_mtp,
        use_rslora=args.inject_rslora,
        optim="adamw_torch" if args.inject_bad_optim else "paged_adamw_8bit",
    )

    try:
        if args.dry_run:
            receipt = run_dry_run(cfg)
            print(json.dumps(receipt, indent=2))
            return 0
        assert_sft_guardrails(cfg)
        print("Live QLoRA SFT training is gated behind Phase 1 Colab Green-Light (0 CU spent in Phase 0).", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FAIL_CLOSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
