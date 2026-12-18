#!/usr/bin/env python3
"""Stage 2B — Forge-Flash-Next-REAP v1 NLL-Anchored DivPO 4-bit NF4 QLoRA Trainer.

Reuses sealed v1.1 DivPO dataset (256 train + 36 valid = 292 pairs).
Hard Fail-Closed Guardrails:
  - router_frozen == True
  - ple_frozen == True
  - mtp_frozen == True
  - routed_experts_frozen == True
  - use_rslora == False
  - optim == "paged_adamw_8bit"
  - chunked_lm_head == True
  - length_norm == True
  - nll_weight in [0.20, 0.40] (default 0.30)
  - learning_rate <= 5e-6
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from train_flash_next_reap_sft import (
    LORA_TARGET_MODULES,
    count_jsonl_rows,
    verify_trainable_parameter_audit,
)

SEALED_V11_DIVPO_TRAIN = Path("/Users/billyribeiro/forge-27b-v1/v1_1/data/merged_divpo_v1_1_final/train_dpo.jsonl")
SEALED_V11_DIVPO_VALID = Path("/Users/billyribeiro/forge-27b-v1/v1_1/data/merged_divpo_v1_1_final/valid_dpo.jsonl")
EXPECTED_DIVPO_TRAIN = 256
EXPECTED_DIVPO_VALID = 36


@dataclass
class DivPOQLoRAConfig:
    model_id: str = "forge-flash-next-reap-440-sft"
    train_jsonl: str = str(SEALED_V11_DIVPO_TRAIN)
    valid_jsonl: str = str(SEALED_V11_DIVPO_VALID)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    lora_r: int = 32
    lora_alpha: int = 64
    use_rslora: bool = False
    optim: str = "paged_adamw_8bit"
    chunked_lm_head: bool = True
    learning_rate: float = 1e-6
    beta: float = 0.1
    nll_weight: float = 0.30
    length_norm: bool = True
    router_frozen: bool = True
    ple_frozen: bool = True
    mtp_frozen: bool = True
    routed_experts_frozen: bool = True
    target_modules: tuple[str, ...] = field(default_factory=lambda: LORA_TARGET_MODULES)


def assert_divpo_guardrails(cfg: DivPOQLoRAConfig) -> None:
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
    if not cfg.length_norm:
        raise AssertionError("GUARDRAIL VIOLATION: length_norm must be True")
    if not (0.20 <= cfg.nll_weight <= 0.40):
        raise AssertionError(f"GUARDRAIL VIOLATION: nll_weight ({cfg.nll_weight}) must be in [0.20, 0.40]")
    if cfg.learning_rate > 5e-6:
        raise AssertionError(f"GUARDRAIL VIOLATION: DivPO lr ({cfg.learning_rate}) exceeds 5e-6 MTP-safety cap")


def run_dry_run(cfg: DivPOQLoRAConfig) -> dict[str, Any]:
    assert_divpo_guardrails(cfg)
    roster = [
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", not cfg.ple_frozen),
        ("model.language_model.layers.0.mlp.gate.weight", not cfg.router_frozen),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", not cfg.routed_experts_frozen),
        ("mtp.layers.0.self_attn.q_proj.weight", not cfg.mtp_frozen),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", True),
        ("model.language_model.layers.3.self_attn.q_proj.lora_A.weight", True),
        ("model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight", True),
    ]
    audit_counts = verify_trainable_parameter_audit(roster)
    train_rows = count_jsonl_rows(Path(cfg.train_jsonl))
    valid_rows = count_jsonl_rows(Path(cfg.valid_jsonl))
    if train_rows != EXPECTED_DIVPO_TRAIN or valid_rows != EXPECTED_DIVPO_VALID:
        raise AssertionError(f"DivPO dataset count mismatch: got ({train_rows}, {valid_rows}), expected ({EXPECTED_DIVPO_TRAIN}, {EXPECTED_DIVPO_VALID})")
    return {
        "trainer": "train_flash_next_reap_divpo",
        "status": "PASS",
        "train_pairs": train_rows,
        "valid_pairs": valid_rows,
        "total_pairs": train_rows + valid_rows,
        "param_audit": audit_counts,
        "guardrails": {
            "router_frozen": cfg.router_frozen,
            "ple_frozen": cfg.ple_frozen,
            "mtp_frozen": cfg.mtp_frozen,
            "routed_experts_frozen": cfg.routed_experts_frozen,
            "use_rslora": cfg.use_rslora,
            "optim": cfg.optim,
            "chunked_lm_head": cfg.chunked_lm_head,
            "nll_weight": cfg.nll_weight,
            "length_norm": cfg.length_norm,
            "learning_rate": cfg.learning_rate,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Forge-Flash-Next-REAP v1 DivPO Trainer")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inject-unfrozen-router", action="store_true")
    parser.add_argument("--inject-unfrozen-ple", action="store_true")
    parser.add_argument("--inject-unfrozen-mtp", action="store_true")
    parser.add_argument("--inject-rslora", action="store_true")
    parser.add_argument("--inject-zero-nll", action="store_true")
    args = parser.parse_args()

    cfg = DivPOQLoRAConfig(
        router_frozen=not args.inject_unfrozen_router,
        ple_frozen=not args.inject_unfrozen_ple,
        mtp_frozen=not args.inject_unfrozen_mtp,
        use_rslora=args.inject_rslora,
        nll_weight=0.0 if args.inject_zero_nll else 0.30,
    )

    try:
        if args.dry_run:
            receipt = run_dry_run(cfg)
            print(json.dumps(receipt, indent=2))
            return 0
        assert_divpo_guardrails(cfg)
        print("Live DivPO training is gated behind Phase 1 Colab Green-Light (0 CU spent in Phase 0).", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FAIL_CLOSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
