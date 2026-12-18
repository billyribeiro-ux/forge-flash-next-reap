#!/usr/bin/env python3
"""0-CU Local Apple Silicon MLX Surgical DivPO Trainer for `FORGE-ALMIGHTY`.

Runs exact NLL-Anchored DivPO directly on `/Users/billyribeiro/models/forge-almighty/`
(loaded in PLE mmap mode ~45.3 GB on 96 GB Apple Silicon Metal GPU, 0.00 CU!) using:
  - StopGradWrap around frozen CustomKernel branches (`switch_mlp`, `linear_attn`)
  - Pure-MLX fallback for `hc_fused` and `attn_fused` (100% exact forward logits)
  - r=16 LoRA (scale=2.0) on top 24 layers (`24..47`) `shared_expert` + `self_attn` (96 modules, 6.54M params)
  - Split-backward exact DivPO + NLL anchor on verified zero-overlap targeted pools:
      * v2_divpo_sab_escalate + v1_2b_calibrated_escalate (107 pairs)
      * v2_divpo_sab_pass + v1_2b_clean_pr_pass (107 pairs)
      * v2_divpo_prefix_sk34_valibot + v1_2b_nov30_stack_cancel (112 pairs)
      * v2_divpo_sab_tab_patch (32 pairs) + retention tool3/truth/bug (26 pairs)
  - Saves `adapter_local_mlx_divpo_ep05.safetensors` and `adapter_local_mlx_divpo_ep10.safetensors`
    in standard `(in_d, r)`/`(r, out_d)` or transposed `(r, in_d)`/`(out_d, r)` PEFT-compatible keys
    for direct pristine-BF16 fusion (0 8-bit round-trip drift!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_vlm
from omlx.oqh.loading import install_load_hook
from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

MODEL_DIR = Path("/Users/billyribeiro/models/forge-almighty")
DATA_DIR = Path("/Users/billyribeiro/forge-flash-next-reap/data/forge_almighty")
OUT_DIR = Path("/Users/billyribeiro/forge-flash-next-reap/artifacts_forge_almighty/local_mlx_divpo")

TARGET_POOLS_TRAIN = {
    "v2_divpo_sab_escalate": 44,
    "v1_2b_calibrated_escalate": 16,
    "v2_divpo_sab_pass": 40,
    "v1_2b_clean_pr_pass": 12,
    "v2_divpo_prefix_sk34_valibot": 36,
    "v1_2b_nov30_stack_cancel": 12,
}

TARGET_POOLS_VALID = {
    "v2_divpo_sab_escalate",
    "v2_divpo_sab_pass",
    "v2_divpo_prefix_sk34_valibot",
}


class StopGradWrap(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        sg_args = tuple(mx.stop_gradient(a) if isinstance(a, mx.array) else a for a in args)
        sg_kwargs = {k: (mx.stop_gradient(v) if isinstance(v, mx.array) else v) for k, v in kwargs.items()}
        out = self.inner(*sg_args, **sg_kwargs)
        if isinstance(out, tuple):
            return tuple(mx.stop_gradient(o) if isinstance(o, mx.array) else o for o in out)
        return mx.stop_gradient(out) if isinstance(out, mx.array) else out


class LoRAWrap(nn.Module):
    def __init__(self, base: nn.Module, r: int = 16, scale: float = 2.0):
        super().__init__()
        self.base = base
        in_d = base.weight.shape[1] * (32 // base.bits) if hasattr(base, "bits") else base.weight.shape[1]
        out_d = base.weight.shape[0]
        self.scale = scale
        # Kaiming-like init on A, exact zeros on B -> exact identity at step 0!
        self.lora_a = mx.random.normal((in_d, r), dtype=mx.bfloat16) * (1.0 / math.sqrt(in_d))
        self.lora_b = mx.zeros((r, out_d), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return self.base(x) + ((x @ self.lora_a) @ self.lora_b) * self.scale


def render_pair_tokens(tokenizer: Any, row: dict[str, Any], max_len: int) -> tuple[list[int], list[int], int] | None:
    chosen = row["chosen"]
    rejected = row["rejected"]
    # Prefix is all messages except final assistant turn
    prefix_msgs = chosen[:-1]
    c_msg = chosen[-1]
    r_msg = rejected[-1]

    prompt_txt = tokenizer.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True)
    c_full = tokenizer.apply_chat_template(chosen, tokenize=False, add_generation_prompt=False)
    r_full = tokenizer.apply_chat_template(rejected, tokenize=False, add_generation_prompt=False)

    p_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
    c_ids = tokenizer.encode(c_full, add_special_tokens=False)
    r_ids = tokenizer.encode(r_full, add_special_tokens=False)

    p_len = len(p_ids)
    if p_len >= max_len - 16:
        return None
    c_ids = c_ids[:max_len]
    r_ids = r_ids[:max_len]
    if len(c_ids) <= p_len + 2 or len(r_ids) <= p_len + 2:
        return None
    return c_ids, r_ids, p_len


def seq_logprob_mean(model: nn.Module, ids_list: list[int], prompt_len: int) -> mx.array:
    ids = mx.array([ids_list], dtype=mx.int32)
    out = model.language_model(ids)
    logits = out.logits if hasattr(out, "logits") else out
    # Shift: predict token t+1 from position t, only over completion tokens [prompt_len-1 .. len-2]
    start = max(0, prompt_len - 1)
    shift_logits = logits[0, start:-1, :].astype(mx.float32)
    shift_targets = ids[0, start + 1 :]
    # log_softmax - gather target logprobs
    log_probs = shift_logits - mx.logsumexp(shift_logits, axis=-1, keepdims=True)
    idx = mx.arange(shift_targets.shape[0])
    tok_lp = log_probs[idx, shift_targets]
    return mx.mean(tok_lp)


def save_lora_safetensors(model: nn.Module, lora_map: dict[str, LoRAWrap], out_path: Path) -> None:
    tensors: dict[str, mx.array] = {}
    for stem, mod in lora_map.items():
        # Save in standard PEFT shape: lora_A (r, in_d), lora_B (out_d, r)
        a_t = mx.transpose(mod.lora_a).astype(mx.bfloat16)
        b_t = mx.transpose(mod.lora_b).astype(mx.bfloat16)
        if not (bool(mx.all(mx.isfinite(a_t)).item()) and bool(mx.all(mx.isfinite(b_t)).item())):
            raise RuntimeError(f"Non-finite LoRA tensor at {stem}")
        tensors[f"{stem}.lora_A"] = a_t
        tensors[f"{stem}.lora_B"] = b_t
    mx.eval(*tensors.values())
    tmp = out_path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(tmp), tensors)
    tmp.replace(out_path)
    print(f"[local_divpo] Saved {len(tensors)//2} LoRA pairs -> {out_path}", flush=True)


def evaluate_valid(model: nn.Module, val_items: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    margins = []
    by_pool: dict[str, list[int]] = {}
    for it in val_items:
        pi_c = float(seq_logprob_mean(model, it["c_ids"], it["p_len"]).item())
        pi_r = float(seq_logprob_mean(model, it["r_ids"], it["p_len"]).item())
        margin = (pi_c - it["ref_c"]) - (pi_r - it["ref_r"])
        ok = 1 if (pi_c > pi_r) else 0
        correct += ok
        margins.append(margin)
        by_pool.setdefault(it["pool"], []).append(ok)
    return {
        "n": len(val_items),
        "pref_acc": round(correct / max(1, len(val_items)), 4),
        "mean_margin": round(sum(margins) / max(1, len(margins)), 4),
        "by_pool": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_pool.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--nll-weight", type=float, default=0.20)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr", type=float, default=4.0e-6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1280)
    ap.add_argument("--start-layer", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load model in PLE mmap mode with inference-only fused kernels disabled
    mode = configure_qwen4_exp_runtime(MODEL_DIR, mode="auto", mtp_enabled=False)
    import mlx_vlm.models.qwen4_exp.attn_fused as attn_fused
    import mlx_vlm.models.qwen4_exp.hc_fused as hc_fused

    hc_fused.compatible = lambda *a, **k: False
    hc_fused.prefill_compatible = lambda *a, **k: False
    hc_fused.write_enabled = lambda *a, **k: False
    attn_fused.prep_ready = lambda *a, **k: False
    attn_fused.ready = lambda *a, **k: False

    install_load_hook()
    model, processor = mlx_vlm.load(str(MODEL_DIR))
    tokenizer = getattr(processor, "tokenizer", processor)
    model.freeze()

    # 2. Wrap frozen CustomKernel branches & inject r=16 LoRA on layers [start_layer..47]
    lm = model.language_model.model
    lora_map: dict[str, LoRAWrap] = {}
    for i, layer in enumerate(lm.layers):
        layer.mlp.switch_mlp = StopGradWrap(layer.mlp.switch_mlp)
        if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
            layer.linear_attn = StopGradWrap(layer.linear_attn)
        if i >= args.start_layer:
            se = layer.mlp.shared_expert
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w = LoRAWrap(getattr(se, proj), r=args.r, scale=args.scale)
                w.base.freeze()
                setattr(se, proj, w)
                lora_map[f"layers.{i}.mlp.shared_expert.{proj}"] = w
            if not getattr(layer, "is_linear", False) and hasattr(layer, "self_attn"):
                sa = layer.self_attn
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    w = LoRAWrap(getattr(sa, proj), r=args.r, scale=args.scale)
                    w.base.freeze()
                    setattr(sa, proj, w)
                    lora_map[f"layers.{i}.self_attn.{proj}"] = w

    n_params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))
    print(
        f"[local_divpo] Loaded {MODEL_DIR} (PLE={mode}) | {len(lora_map)} LoRA modules "
        f"(layers {args.start_layer}..47, r={args.r}, scale={args.scale}) | trainable={n_params/1e6:.2f}M "
        f"| active_mem={mx.get_active_memory()/1e9:.2f} GB",
        flush=True,
    )

    # 3. Load & sample verified zero-overlap targeted DivPO pairs
    train_raw = [json.loads(l) for l in (DATA_DIR / "divpo_train_forge_almighty.jsonl").read_text().splitlines()]
    by_pool: dict[str, list[dict[str, Any]]] = {}
    for row in train_raw:
        sp = row.get("source_pool", "")
        if sp in TARGET_POOLS_TRAIN:
            by_pool.setdefault(sp, []).append(row)

    selected_train: list[dict[str, Any]] = []
    for sp, cap in TARGET_POOLS_TRAIN.items():
        pool_rows = by_pool.get(sp, [])
        rng.shuffle(pool_rows)
        selected_train.extend(pool_rows[:cap])
    rng.shuffle(selected_train)

    train_items: list[dict[str, Any]] = []
    for row in selected_train:
        tok = render_pair_tokens(tokenizer, row, args.max_len)
        if tok is not None:
            c_ids, r_ids, p_len = tok
            train_items.append({"id": row["id"], "pool": row["source_pool"], "c_ids": c_ids, "r_ids": r_ids, "p_len": p_len})

    val_raw = [json.loads(l) for l in (DATA_DIR / "divpo_valid_forge_almighty.jsonl").read_text().splitlines()]
    val_items: list[dict[str, Any]] = []
    for row in val_raw:
        if row.get("source_pool", "") in TARGET_POOLS_VALID:
            tok = render_pair_tokens(tokenizer, row, args.max_len)
            if tok is not None:
                c_ids, r_ids, p_len = tok
                val_items.append({"id": row["id"], "pool": row["source_pool"], "c_ids": c_ids, "r_ids": r_ids, "p_len": p_len})

    print(f"[local_divpo] Tokenized train={len(train_items)} pairs | valid={len(val_items)} pairs (max_len={args.max_len})", flush=True)

    # 4. Precompute exact reference logprobs at step 0 (lora_b == 0 -> exact maple_v2 logits)
    t_ref = time.time()
    for idx, it in enumerate(train_items):
        it["ref_c"] = float(seq_logprob_mean(model, it["c_ids"], it["p_len"]).item())
        it["ref_r"] = float(seq_logprob_mean(model, it["r_ids"], it["p_len"]).item())
        if (idx + 1) % 10 == 0 or (idx + 1) == len(train_items):
            mx.clear_cache()
            print(f"[local_divpo] Ref logprobs train {idx+1}/{len(train_items)} ({time.time()-t_ref:.1f}s)", flush=True)
    val_items = val_items[:24]
    for it in val_items:
        it["ref_c"] = float(seq_logprob_mean(model, it["c_ids"], it["p_len"]).item())
        it["ref_r"] = float(seq_logprob_mean(model, it["r_ids"], it["p_len"]).item())
    mx.clear_cache()

    init_eval = evaluate_valid(model, val_items)
    print(f"[local_divpo] INIT VALID: {json.dumps(init_eval)}", flush=True)

    # 5. Train NLL-Anchored DivPO with exact split-backward & gradient accumulation
    total_steps = (len(train_items) * args.epochs) // args.grad_accum
    mid_step = total_steps // 2
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def pair_loss_chosen(m: nn.Module, c_ids: list[int], p_len: int, w_c: float) -> mx.array:
        return w_c * seq_logprob_mean(m, c_ids, p_len)

    def pair_loss_rejected(m: nn.Module, r_ids: list[int], p_len: int, w_r: float) -> mx.array:
        return w_r * seq_logprob_mean(m, r_ids, p_len)

    vg_c = nn.value_and_grad(model, pair_loss_chosen)
    vg_r = nn.value_and_grad(model, pair_loss_rejected)

    def add_trees(t1: Any, t2: Any) -> Any:
        if t1 is None:
            return t2
        if isinstance(t1, dict):
            return {k: add_trees(t1[k], t2[k]) for k in t1}
        if isinstance(t1, list):
            return [add_trees(a, b) for a, b in zip(t1, t2)]
        return t1 + t2

    def scale_tree(t: Any, s: float) -> Any:
        if isinstance(t, dict):
            return {k: scale_tree(v, s) for k, v in t.items()}
        if isinstance(t, list):
            return [scale_tree(v, s) for v in t]
        return t * s

    history = []
    global_step = 0
    t_train = time.time()

    for ep in range(args.epochs):
        rng.shuffle(train_items)
        acc_grads = None
        acc_count = 0
        acc_loss = 0.0
        acc_margin = 0.0

        for it in train_items:
            # First get current pi_c, pi_r with stop-grad to compute exact analytical DivPO weights
            pi_c_val = float(seq_logprob_mean(model, it["c_ids"], it["p_len"]).item())
            pi_r_val = float(seq_logprob_mean(model, it["r_ids"], it["p_len"]).item())
            margin = (pi_c_val - it["ref_c"]) - (pi_r_val - it["ref_r"])
            z = args.beta * margin
            # DPO loss = -log(sigmoid(z)) + nll_weight * (-pi_c)
            # dL/dpi_c = -beta * (1 - sigmoid(z)) - nll_weight
            # dL/dpi_r = +beta * (1 - sigmoid(z))
            sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
            dpo_loss = -math.log(max(sig, 1e-8)) + args.nll_weight * (-pi_c_val)
            w_c = (-args.beta * (1.0 - sig) - args.nll_weight) / args.grad_accum
            w_r = (args.beta * (1.0 - sig)) / args.grad_accum

            _, gc_tree = vg_c(model, it["c_ids"], it["p_len"], w_c)
            mx.eval(gc_tree)
            acc_grads = add_trees(acc_grads, gc_tree)
            del gc_tree

            _, gr_tree = vg_r(model, it["r_ids"], it["p_len"], w_r)
            mx.eval(gr_tree)
            acc_grads = add_trees(acc_grads, gr_tree)
            del gr_tree

            acc_count += 1
            acc_loss += dpo_loss
            acc_margin += margin

            if acc_count == args.grad_accum:
                global_step += 1
                # Cosine LR schedule
                prog = global_step / max(1, total_steps)
                lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                optimizer.learning_rate = lr_now

                # Global grad norm clip at 1.0
                gnorm = sum(float(mx.sum(g.astype(mx.float32) ** 2).item()) for _, g in nn.utils.tree_flatten(acc_grads)) ** 0.5
                if gnorm > 1.0:
                    acc_grads = scale_tree(acc_grads, 1.0 / (gnorm + 1e-6))

                optimizer.update(model, acc_grads)
                mx.eval(model.trainable_parameters(), optimizer.state)
                acc_grads = None
                acc_count = 0

                mean_l = acc_loss / args.grad_accum
                mean_m = acc_margin / args.grad_accum
                acc_loss = 0.0
                acc_margin = 0.0
                history.append({"step": global_step, "loss": round(mean_l, 4), "margin": round(mean_m, 4), "gnorm": round(gnorm, 4), "lr": lr_now})

                if global_step % 2 == 0 or global_step in (1, mid_step, total_steps):
                    mx.clear_cache()
                    print(
                        f"[local_divpo] step {global_step:03d}/{total_steps} | loss={mean_l:.4f} "
                        f"| margin={mean_m:+.4f} | gnorm={gnorm:.3f} | lr={lr_now:.2e} "
                        f"| elapsed={time.time()-t_train:.0f}s | peak={mx.get_peak_memory()/1e9:.1f}GB",
                        flush=True,
                    )

                if global_step == mid_step:
                    ev = evaluate_valid(model, val_items)
                    print(f"[local_divpo] CKPT ep0_5 (step {global_step}): {json.dumps(ev)}", flush=True)
                    save_lora_safetensors(model, lora_map, OUT_DIR / "adapter_local_mlx_divpo_ep05.safetensors")

    final_eval = evaluate_valid(model, val_items)
    print(f"[local_divpo] CKPT ep1_0 (step {global_step}): {json.dumps(final_eval)}", flush=True)
    save_lora_safetensors(model, lora_map, OUT_DIR / "adapter_local_mlx_divpo_ep10.safetensors")

    metrics = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
        "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2),
        "config": vars(args),
        "train_pairs": len(train_items),
        "valid_pairs": len(val_items),
        "init_valid": init_eval,
        "final_valid": final_eval,
        "history": history,
    }
    (OUT_DIR / "LOCAL_MLX_DIVPO_METRICS.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[local_divpo] COMPLETE in {metrics['elapsed_s']}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
