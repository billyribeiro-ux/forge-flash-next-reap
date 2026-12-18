#!/usr/bin/env python3
"""Wave 0 — Build `FORGE-ALMIGHTY` (`r=128`) Master Clean-Source SFT + DivPO Corpus.

Unifies ALL hard-evidence upgrades at 0 CU with zero template cloning:
  1. Rebalanced Inherited `v1_1_final_sft`:
     - Keeps 100% of non-audit coding/tool rows, mechanically sanitized (0 npm/npx/yarn/bun/corepack,
       0 svelte.config.js/$lib/vitest/tailwind/zod/autofocus across content AND tool_calls).
     - Downsamples excess `FAIL` (628 -> 104) & `ESCALATE` (174 -> 104) JSON PR-audit rows inside
       `v1_1_final_sft` to match `PASS` (104), eliminating the 6:1 hair-trigger FAIL prior!
  2. Wave 10 Certified `forge-design-27b` (`Dec 2 18:43`, `WAVE10_CERTIFICATION_RECEIPT.json` PASSED):
     - Upgrades Nov-30 `forge_design_27b` (`933` SFT / `60` DivPO) -> Wave 10 text-only certified
       `forge-design-27b` (`merged_sft` + `merged_divpo` enterprise/keyboard/attach/OGL/editorial),
       sanitized and deduplicated.
  3. 100% Live Compile-Gated Pools (`557 / 557` PASS, `0` failed):
     - `356/356` from `verified_compile_receipt.json` (`E1` Rust Ed 2024, `E2` SvelteKit 3.4 `src/routes/...`,
       `E3/E4` Strict TS/OGL/CDP/0-autofocus, `D1/R3` Enterprise Dashboard UX, `M1-M3` `{@attach}` motion)
     - `201/201` from `verified_gap_closure_receipt.json` (`vite_plus_tooling`, `ts_node_audit_systems`,
       `valibot@1.5.0`, and 105 post-patch compiled `sab_70` FAIL PRs verified with `cargo clippy`+`cargo test`
       and `svelte-check`+`oxlint`!)
     - Plus `240/240` Chromium filmstrip-verified motion rows (`verified_motion_240_receipt.json`).
  4. 100%-Unique Live Zed (`W1-W4`, `R1`), Hint-Free SK3.4+Valibot (`A1-A3`, `R2`), and Exact 1:1:1 SAB PRs:
     - `90 PASS : 90 FAIL (post-patch compiled!) : 90 ESCALATE` train (`15:15:15` valid) -> combined with
       rebalanced `v1_1_final_sft` (`104:104:104`) = exact **194 PASS : 194 FAIL : 194 ESCALATE** (1:1:1!)
  5. Lean, 100%-Unique DivPO (`~920` pairs, every pool >= 85% unique, `ep0_25/0_50/0_75/1_00`).

Outputs under `/Users/billyribeiro/forge-flash-next-reap/data/forge_almighty/`:
  - `sft_train_forge_almighty.jsonl`
  - `sft_valid_forge_almighty.jsonl`
  - `divpo_train_forge_almighty.jsonl`
  - `divpo_valid_forge_almighty.jsonl`
  - `FORGE_ALMIGHTY_CORPUS_MANIFEST.json`
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, "/Users/billyribeiro/forge-flash-next-reap/scripts")
sys.path.insert(0, "/Users/billyribeiro/forge-flash-next-reap/trainer")
import build_v1_3_clean_corpus as c13  # noqa: E402
import build_v2_mighty_clean_corpus as v2c  # noqa: E402
import colab_forge_almighty_sft_divpo as tr_mod  # noqa: E402

MAX_SEQ_TOKENS = 4096

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
V12_DIR = WORKSPACE / "data" / "v1_2_unified"
V12B_DIR = WORKSPACE / "data" / "v1_2b_divpo"
STAGE_DIR = WORKSPACE / "data" / "v2_mighty_clean"
OUT_DIR = WORKSPACE / "data" / "forge_almighty"
DESIGN_ROOT = Path("/Users/billyribeiro/forge-design-27b")
DESIGN_WAVE10_RECEIPT = DESIGN_ROOT / "WAVE10_CERTIFICATION_RECEIPT.json"

VERIFIED_COMPILE_SFT = STAGE_DIR / "verified_compile_sft.jsonl"
VERIFIED_COMPILE_DIVPO = STAGE_DIR / "verified_compile_divpo.jsonl"
VERIFIED_COMPILE_RECEIPT = STAGE_DIR / "verified_compile_receipt.json"
VERIFIED_GAP_SFT = STAGE_DIR / "verified_gap_sft.jsonl"
VERIFIED_GAP_DIVPO = STAGE_DIR / "verified_gap_divpo.jsonl"
VERIFIED_SAB_FAIL_SFT = STAGE_DIR / "verified_sab_fail_sft.jsonl"
VERIFIED_SAB_FAIL_DIVPO = STAGE_DIR / "verified_sab_fail_divpo.jsonl"
VERIFIED_GAP_RECEIPT = STAGE_DIR / "verified_gap_closure_receipt.json"
VERIFIED_MOTION_JSONL = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240.jsonl"
VERIFIED_MOTION_RECEIPT = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240_receipt.json"
PINNED_MODEL_DIR = WORKSPACE / "data" / "tokenizer"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

c13.SYNTHETIC_POOLS.update({
    "v2_compile_gated_vp_tooling",
    "v2_compile_gated_node_audit",
    "v2_compile_gated_valibot15",
    "v2_divpo_vp_tooling",
    "v2_divpo_node_audit",
    "v2_divpo_valibot15",
    "forge_design_wave10_sft",
    "forge_design_wave10_divpo",
})


def _extract_json_verdict(row: dict[str, Any]) -> str | None:
    asst = row["messages"][-1].get("content") or ""
    if '"verdict"' not in asst:
        return None
    s = asst[asst.find("{") : asst.rfind("}") + 1]
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("verdict"), str):
            return str(obj["verdict"])
    except Exception:
        return None
    return None


def _rebalance_v11_final_sft(rows: list[dict[str, Any]], seed: int = 20261202) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rebalance JSON PR-audit rows in `v1_1_final_sft` to exact 1:1:1 (PASS:FAIL:ESCALATE) while preserving 100% of non-audit rows."""
    rng = random.Random(seed)
    non_v11: list[dict[str, Any]] = []
    non_audit: list[dict[str, Any]] = []
    by_verdict: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        if r.get("source_pool") != "v1_1_final_sft":
            non_v11.append(r)
            continue
        v = _extract_json_verdict(r)
        if v in ("PASS", "FAIL", "ESCALATE"):
            by_verdict[v].append(r)
        else:
            non_audit.append(r)

    target = len(by_verdict["PASS"])
    kept_pass = by_verdict["PASS"]
    fail_pool = list(by_verdict["FAIL"])
    esc_pool = list(by_verdict["ESCALATE"])
    rng.shuffle(fail_pool)
    rng.shuffle(esc_pool)
    kept_fail = fail_pool[:target]
    kept_esc = esc_pool[:target]

    stats = {
        "orig_PASS": len(by_verdict["PASS"]),
        "orig_FAIL": len(by_verdict["FAIL"]),
        "orig_ESCALATE": len(by_verdict["ESCALATE"]),
        "kept_PASS": len(kept_pass),
        "kept_FAIL": len(kept_fail),
        "kept_ESCALATE": len(kept_esc),
        "dropped_excess_FAIL": len(fail_pool) - len(kept_fail),
        "dropped_excess_ESCALATE": len(esc_pool) - len(kept_esc),
        "kept_non_audit": len(non_audit),
    }
    return non_v11 + non_audit + kept_pass + kept_fail + kept_esc, stats


def _is_text_only_messages(msgs: list[dict[str, Any]]) -> bool:
    for m in msgs:
        if isinstance(m.get("content"), list):
            return False
    return True


def _exact_rendered_tokens(tok: Any, messages: list[dict[str, Any]]) -> int:
    ids, _ = tr_mod.render_chat_example_qwen(tok, messages, max_len=1_000_000)
    return len(ids)


def _load_wave10_design_sft(path: Path, tok: Any) -> list[dict[str, Any]]:
    raw = c13.load_jsonl(path)
    out: list[dict[str, Any]] = []
    seen_ans: set[str] = set()
    for r in raw:
        msgs = r.get("messages") or []
        if not msgs or not _is_text_only_messages(msgs):
            continue
        clean_msgs = v2c.sanitize_messages_full(msgs)
        if _exact_rendered_tokens(tok, clean_msgs) > MAX_SEQ_TOKENS:
            continue
        sig = v2c._canonical_assistant_sig(clean_msgs)
        if sig in seen_ans:
            continue
        seen_ans.add(sig)
        out.append({
            "id": f"w10_{r.get('id', len(out))}",
            "source_pool": "forge_design_wave10_sft",
            "messages": clean_msgs,
        })
    return out


def _load_wave10_design_divpo(path: Path, cap: int, seed: int, tok: Any) -> list[dict[str, Any]]:
    raw = c13.load_jsonl(path)
    rng = random.Random(seed)
    cands: list[dict[str, Any]] = []
    for r in raw:
        if r.get("is_multimodal") or r.get("images"):
            continue
        pm = r.get("prompt_messages") or []
        cm = r.get("chosen_messages") or []
        rm = r.get("rejected_messages") or []
        if not (pm and cm and rm):
            continue
        chosen = pm + cm
        rejected = pm + rm
        if not (_is_text_only_messages(chosen) and _is_text_only_messages(rejected)):
            continue
        chosen_clean = v2c.sanitize_messages_full(chosen)
        if _exact_rendered_tokens(tok, chosen_clean) > MAX_SEQ_TOKENS or _exact_rendered_tokens(tok, rejected) > MAX_SEQ_TOKENS:
            continue
        if v2c._canonical_final_turn_sig(chosen_clean) == v2c._canonical_final_turn_sig(rejected):
            continue
        cands.append({
            "id": f"w10d_{r.get('id', len(cands))}",
            "source_pool": "forge_design_wave10_divpo",
            "axis": str(r.get("axis") or "wave10_design"),
            "chosen": chosen_clean,
            "rejected": rejected,
        })
    rng.shuffle(cands)
    return v2c._dedup_divpo_pool(cands, cap=cap)


def main() -> int:
    from tokenizers import Tokenizer

    tpl_path = PINNED_MODEL_DIR / "chat_template.jinja"
    tok_path = PINNED_MODEL_DIR / "tokenizer.json"
    tpl_sha = c13.sha256_file(tpl_path)
    if tpl_sha != EXPECTED_TEMPLATE_SHA256:
        raise SystemExit(f"FAIL-CLOSED: chat_template.jinja SHA-256 mismatch: {tpl_sha}")
    tokenizer = Tokenizer.from_file(str(tok_path))

    # Fail-closed receipt verification
    comp_rec = json.loads(VERIFIED_COMPILE_RECEIPT.read_text(encoding="utf-8"))
    if comp_rec.get("total_failed", 1) != 0 or comp_rec.get("total_passed", 0) < 356:
        raise SystemExit(f"FAIL-CLOSED: verified_compile_receipt not 356/356 PASS: {comp_rec}")

    gap_rec = json.loads(VERIFIED_GAP_RECEIPT.read_text(encoding="utf-8"))
    if gap_rec.get("total_failed", 1) != 0 or gap_rec.get("total_passed", 0) < 201:
        raise SystemExit(f"FAIL-CLOSED: verified_gap_closure_receipt not 201/201 PASS: {gap_rec}")

    m_rec = json.loads(VERIFIED_MOTION_RECEIPT.read_text(encoding="utf-8"))
    if m_rec.get("failed", 1) != 0 or m_rec.get("passed") != 240:
        raise SystemExit(f"FAIL-CLOSED: verified_motion_240_receipt not 240/240 PASS: {m_rec}")

    w10_rec = json.loads(DESIGN_WAVE10_RECEIPT.read_text(encoding="utf-8"))
    if w10_rec.get("status") != "PASSED":
        raise SystemExit(f"FAIL-CLOSED: forge-design-27b Wave 10 receipt not PASSED: {w10_rec}")

    # 1. Load inherited v1.2 SFT (excluding old Nov-30 forge_design_27b_sft — replaced by Wave 10!)
    #    Filter strictly to <= MAX_SEQ_TOKENS BEFORE rebalancing so zero silent truncation occurs!
    sft_tr_base_raw = []
    for r in c13.load_jsonl(V12_DIR / "sft_train_v1_2.jsonl"):
        if r.get("source_pool") == "forge_design_27b_sft":
            continue
        r["messages"] = v2c.sanitize_messages_full(r["messages"])
        if _exact_rendered_tokens(tokenizer, r["messages"]) <= MAX_SEQ_TOKENS:
            sft_tr_base_raw.append(r)
    sft_va_base_raw = []
    for r in c13.load_jsonl(V12_DIR / "sft_valid_v1_2.jsonl"):
        if r.get("source_pool") == "forge_design_27b_sft":
            continue
        r["messages"] = v2c.sanitize_messages_full(r["messages"])
        if _exact_rendered_tokens(tokenizer, r["messages"]) <= MAX_SEQ_TOKENS:
            sft_va_base_raw.append(r)

    sft_tr_base, rebalance_stats = _rebalance_v11_final_sft(sft_tr_base_raw, seed=20261202)
    sft_va_base = sft_va_base_raw

    # 2. Load Wave 10 Certified forge-design-27b text-only SFT & DivPO (strictly <= MAX_SEQ_TOKENS)
    w10_sft_tr = _load_wave10_design_sft(DESIGN_ROOT / "data" / "merged_sft" / "train.jsonl", tokenizer)
    w10_sft_va = _load_wave10_design_sft(DESIGN_ROOT / "data" / "merged_sft" / "valid.jsonl", tokenizer)
    w10_dpo_tr = _load_wave10_design_divpo(DESIGN_ROOT / "data" / "merged_divpo" / "train_dpo.jsonl", cap=96, seed=20261202, tok=tokenizer)
    w10_dpo_va = _load_wave10_design_divpo(DESIGN_ROOT / "data" / "merged_divpo" / "valid_dpo.jsonl", cap=16, seed=20261202, tok=tokenizer)

    # 3. Load all 557 live compile-gated rows (356 base + 201 gap closure + post-patch SAB FAIL)
    comp_sft_all = c13.load_jsonl(VERIFIED_COMPILE_SFT)
    comp_sft_tr = [r for r in comp_sft_all if r.get("split") == "train"]
    comp_sft_va = [r for r in comp_sft_all if r.get("split") == "valid"]

    gap_sft_all = c13.load_jsonl(VERIFIED_GAP_SFT)
    gap_sft_tr = [r for r in gap_sft_all if r.get("split") == "train"]
    gap_sft_va = [r for r in gap_sft_all if r.get("split") == "valid"]

    sab_fail_sft_all = c13.load_jsonl(VERIFIED_SAB_FAIL_SFT)
    sab_fail_sft_tr = [r for r in sab_fail_sft_all if r.get("split") == "train"]
    sab_fail_sft_va = [r for r in sab_fail_sft_all if r.get("split") == "valid"]

    # 4. Load 240 filmstrip-verified motion rows
    motion_all = c13.load_jsonl(VERIFIED_MOTION_JSONL)
    motion_tr = [r for r in motion_all if r.get("split") == "train"]
    motion_va = [r for r in motion_all if r.get("split") == "valid"]
    for r in motion_tr + motion_va:
        r["messages"] = v2c.sanitize_messages_full(r["messages"])

    # 5. Build 100%-unique Zed W1-W4, Hint-Free SK3.4+Valibot, and SAB PASS/ESCALATE (using post-patch compiled FAIL!)
    zed_sft_tr, zed_sft_va, zed_dpo_tr, zed_dpo_va = v2c.build_zed_w1_w4_sft_and_divpo()
    sk_sft_tr, sk_sft_va, sk_dpo_tr, sk_dpo_va = v2c.build_hint_free_sk34_valibot_sft_and_divpo()
    sab_sft_tr_raw, sab_sft_va_raw, sab_dpo_tr_raw, sab_dpo_va_raw = v2c.build_sab_111_sft_and_divpo()
    # Replace uncompiled FAIL with post-patch compiled FAIL!
    sab_pass_esc_tr = [r for r in sab_sft_tr_raw if r["source_pool"] != "v2_sab_pr_fail_tab_patch_111"]
    sab_pass_esc_va = [r for r in sab_sft_va_raw if r["source_pool"] != "v2_sab_pr_fail_tab_patch_111"]
    sab_dpo_pass_esc_tr = [r for r in sab_dpo_tr_raw if r["source_pool"] != "v2_divpo_sab_tab_patch"]
    sab_dpo_pass_esc_va = [r for r in sab_dpo_va_raw if r["source_pool"] != "v2_divpo_sab_tab_patch"]

    sft_train = sft_tr_base + w10_sft_tr + comp_sft_tr + gap_sft_tr + motion_tr + zed_sft_tr + sk_sft_tr + sab_pass_esc_tr + sab_fail_sft_tr
    sft_valid = sft_va_base + w10_sft_va + comp_sft_va + gap_sft_va + motion_va + zed_sft_va + sk_sft_va + sab_pass_esc_va + sab_fail_sft_va

    # 6. Assemble lean, 100%-unique DivPO (~930 train pairs)
    dpo_caps_tr = {
        "v2_divpo_rust_e1": 40,
        "v2_divpo_sk34_forms_e2": 36,
        "v2_divpo_ts_svelte_e3_e4": 40,
        "v2_divpo_enterprise_dashboard_d1": 32,
        "v2_divpo_motion_attach_m2": 36,
    }
    comp_dpo_all = c13.load_jsonl(VERIFIED_COMPILE_DIVPO)
    comp_dpo_tr: list[dict[str, Any]] = []
    comp_dpo_va: list[dict[str, Any]] = []
    by_p_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comp_dpo_all:
        if r.get("split") == "valid":
            comp_dpo_va.append(r)
        else:
            by_p_tr[r["source_pool"]].append(r)
    for p, lst in sorted(by_p_tr.items()):
        comp_dpo_tr.extend(lst[: dpo_caps_tr.get(p, len(lst))])

    gap_dpo_all = c13.load_jsonl(VERIFIED_GAP_DIVPO)
    gap_dpo_tr = [r for r in gap_dpo_all if r.get("split") == "train"]
    gap_dpo_va = [r for r in gap_dpo_all if r.get("split") == "valid"]

    sab_fail_dpo_all = c13.load_jsonl(VERIFIED_SAB_FAIL_DIVPO)
    sab_fail_dpo_tr = [r for r in sab_fail_dpo_all if r.get("split") == "train"]
    sab_fail_dpo_va = [r for r in sab_fail_dpo_all if r.get("split") == "valid"]

    # Inherited v1_2b anchors (deduplicated & lean)
    dpo_v12b_tr_raw = c13.load_jsonl(V12B_DIR / "train_dpo.jsonl")
    dpo_v12b_va_raw = c13.load_jsonl(V12B_DIR / "valid_dpo.jsonl")
    for r in dpo_v12b_tr_raw + dpo_v12b_va_raw:
        r["chosen"] = v2c.sanitize_messages_full(r["chosen"])
    v12b_tr_caps = {
        "v1_2b_calibrated_escalate": 32,
        "v1_2b_clean_pr_pass": 32,
        "v1_2b_motion_svelte_check": 24,
        "v1_2b_nov30_stack_cancel": 32,
        "v1_2b_retention_bug": 6,
        "v1_2b_retention_tool3": 10,
        "v1_2b_retention_truth": 10,
    }
    dpo_v12b_tr: list[dict[str, Any]] = []
    by_v12b_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dpo_v12b_tr_raw:
        by_v12b_tr[str(r.get("source_pool"))].append(r)
    for p, lst in sorted(by_v12b_tr.items()):
        dpo_v12b_tr.extend(v2c._dedup_divpo_pool(lst, cap=v12b_tr_caps.get(p)))

    dpo_v12b_va: list[dict[str, Any]] = []
    by_v12b_va: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dpo_v12b_va_raw:
        by_v12b_va[str(r.get("source_pool"))].append(r)
    for p, lst in sorted(by_v12b_va.items()):
        dpo_v12b_va.extend(v2c._dedup_divpo_pool(lst))

    # Enforce zero within-split & cross-split prompt duplicate in Wave 10 DivPO
    seen_w10_prompts: set[str] = set()
    w10_dpo_tr_dedup: list[dict[str, Any]] = []
    for r in w10_dpo_tr:
        ps = v2c._extract_user_diff_sig(r["chosen"])
        if ps not in seen_w10_prompts:
            seen_w10_prompts.add(ps)
            w10_dpo_tr_dedup.append(r)
    w10_dpo_tr = w10_dpo_tr_dedup

    w10_dpo_va_dedup: list[dict[str, Any]] = []
    for r in w10_dpo_va:
        ps = v2c._extract_user_diff_sig(r["chosen"])
        if ps not in seen_w10_prompts:
            seen_w10_prompts.add(ps)
            w10_dpo_va_dedup.append(r)
    w10_dpo_va = w10_dpo_va_dedup

    divpo_train = dpo_v12b_tr + w10_dpo_tr + comp_dpo_tr + gap_dpo_tr + zed_dpo_tr + sk_dpo_tr + sab_dpo_pass_esc_tr + sab_fail_dpo_tr
    divpo_valid = dpo_v12b_va + w10_dpo_va + comp_dpo_va + gap_dpo_va + zed_dpo_va + sk_dpo_va + sab_dpo_pass_esc_va + sab_fail_dpo_va

    divpo_train = [p for p in divpo_train if v2c._canonical_final_turn_sig(p["chosen"]) != v2c._canonical_final_turn_sig(p["rejected"])]
    divpo_valid = [p for p in divpo_valid if v2c._canonical_final_turn_sig(p["chosen"]) != v2c._canonical_final_turn_sig(p["rejected"])]

    rng = random.Random(2026120299)
    rng.shuffle(sft_train)
    rng.shuffle(sft_valid)
    rng.shuffle(divpo_train)
    rng.shuffle(divpo_valid)

    # 7. Run Zero-Truncation Token Budget Gate (exact rendered tokens <= 4096 on 100% of rows!)
    def _token_budget_audit(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
        max_tok = 0
        over = 0
        for r in rows:
            if kind == "sft":
                n = _exact_rendered_tokens(tokenizer, r["messages"])
            else:
                n = max(_exact_rendered_tokens(tokenizer, r["chosen"]), _exact_rendered_tokens(tokenizer, r["rejected"]))
            if n > max_tok:
                max_tok = n
            if n > MAX_SEQ_TOKENS:
                over += 1
        return {"rows_checked": len(rows), "max_tokens": max_tok, "over_4096_count": over, "passed": over == 0}

    tok_sft_tr = _token_budget_audit(sft_train, "sft")
    tok_sft_va = _token_budget_audit(sft_valid, "sft")
    tok_dpo_tr = _token_budget_audit(divpo_train, "divpo")
    tok_dpo_va = _token_budget_audit(divpo_valid, "divpo")
    tok_budget_all_passed = all(t["passed"] for t in (tok_sft_tr, tok_sft_va, tok_dpo_tr, tok_dpo_va))
    if not tok_budget_all_passed:
        print(json.dumps({"sft_train": tok_sft_tr, "sft_valid": tok_sft_va, "divpo_train": tok_dpo_tr, "divpo_valid": tok_dpo_va}, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: Zero-Truncation Token Budget Gate FAILED (>4096 tokens found)!")

    # 8. Run Ledger Hygiene Audit
    hyg_sft_tr = v2c.run_ledger_hygiene_audit(sft_train, "sft")
    hyg_sft_va = v2c.run_ledger_hygiene_audit(sft_valid, "sft")
    hyg_dpo_tr = v2c.run_ledger_hygiene_audit(divpo_train, "divpo")
    hyg_dpo_va = v2c.run_ledger_hygiene_audit(divpo_valid, "divpo")
    hygiene_all_passed = all(h["passed"] for h in (hyg_sft_tr, hyg_sft_va, hyg_dpo_tr, hyg_dpo_va))
    if not hygiene_all_passed:
        print(json.dumps({"sft_train": hyg_sft_tr, "sft_valid": hyg_sft_va, "divpo_train": hyg_dpo_tr, "divpo_valid": hyg_dpo_va}, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: Ledger Hygiene Audit FAILED!")

    # 8. Run Anti-Cloning Uniqueness Gate
    uniq_sft_tr = v2c.run_anticloning_gate(sft_train, "sft")
    uniq_sft_va = v2c.run_anticloning_gate(sft_valid, "sft")
    uniq_dpo_tr = v2c.run_anticloning_gate(divpo_train, "divpo")
    uniq_dpo_va = v2c.run_anticloning_gate(divpo_valid, "divpo")
    anticloning_all_passed = all(u["passed"] for u in (uniq_sft_tr, uniq_sft_va, uniq_dpo_tr, uniq_dpo_va))
    if not anticloning_all_passed:
        print(json.dumps({"sft_train": uniq_sft_tr, "sft_valid": uniq_sft_va, "divpo_train": uniq_dpo_tr, "divpo_valid": uniq_dpo_va}, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: Anti-Cloning Uniqueness Gate FAILED!")

    # 9. Run 4-Tier Benchmark Zero-Overlap Gate
    present_benchmarks = [p for p in c13.FROZEN_BENCHMARKS if p.exists()]
    missing_benchmarks = [str(p) for p in c13.FROZEN_BENCHMARKS if not p.exists()]
    orig_frozen = list(c13.FROZEN_BENCHMARKS)
    c13.FROZEN_BENCHMARKS[:] = present_benchmarks
    try:
        bench_prompts, bench_hashes, bench_shingles, bench_row_shingles, bench_counts = c13.build_benchmark_index()
    finally:
        c13.FROZEN_BENCHMARKS[:] = orig_frozen

    sft_hashes: set[str] = set()
    gate_sft_tr = c13.run_4tier_gate(
        sft_train, kind="sft", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=sft_hashes,
    )
    gate_sft_va = c13.run_4tier_gate(
        sft_valid, kind="sft", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=sft_hashes,
    )
    dpo_hashes: set[str] = set()
    gate_dpo_tr = c13.run_4tier_gate(
        divpo_train, kind="divpo", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=dpo_hashes,
    )
    gate_dpo_va = c13.run_4tier_gate(
        divpo_valid, kind="divpo", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=dpo_hashes,
    )

    four_tier_all_passed = all(g["passed"] for g in (gate_sft_tr, gate_sft_va, gate_dpo_tr, gate_dpo_va))
    if not four_tier_all_passed:
        print(json.dumps({"sft_train": gate_sft_tr, "sft_valid": gate_sft_va, "divpo_train": gate_dpo_tr, "divpo_valid": gate_dpo_va}, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: 4-Tier Benchmark Zero-Overlap Gate FAILED!")

    # 10. Write JSONLs + copy compile receipts + emit FORGE_ALMIGHTY_CORPUS_MANIFEST.json
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(VERIFIED_COMPILE_RECEIPT, OUT_DIR / "verified_compile_receipt.json")
    shutil.copy2(VERIFIED_GAP_RECEIPT, OUT_DIR / "verified_gap_closure_receipt.json")

    p_sft_tr = OUT_DIR / "sft_train_forge_almighty.jsonl"
    p_sft_va = OUT_DIR / "sft_valid_forge_almighty.jsonl"
    p_dpo_tr = OUT_DIR / "divpo_train_forge_almighty.jsonl"
    p_dpo_va = OUT_DIR / "divpo_valid_forge_almighty.jsonl"
    c13.write_jsonl(p_sft_tr, sft_train)
    c13.write_jsonl(p_sft_va, sft_valid)
    c13.write_jsonl(p_dpo_tr, divpo_train)
    c13.write_jsonl(p_dpo_va, divpo_valid)

    # Compute overall SFT PR verdict balance
    sft_verdict_totals = Counter()
    for r in sft_train:
        v = _extract_json_verdict(r)
        if v in ("PASS", "FAIL", "ESCALATE"):
            sft_verdict_totals[v] += 1

    def _pool_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(r.get("source_pool", "unknown")) for r in rows).items()))

    manifest = {
        "model_name": "forge-almighty",
        "version": "forge_almighty_v1_clean_r128",
        "date": "2026-12-02",
        "lora_config": {
            "r": 128,
            "lora_alpha": 256,
            "scale": 2.0,
            "use_rslora": False,
            "divpo_ckpts": ["ep0_25", "ep0_50", "ep0_75", "ep1_00"],
            "divpo_max_val_regression": 0.04,
        },
        "pinned_chat_template_sha256": tpl_sha,
        "v11_sft_pr_rebalance": rebalance_stats,
        "overall_sft_train_pr_verdict_balance": dict(sft_verdict_totals),
        "compile_gate_summary": {
            "base_compile_passed": comp_rec["total_passed"],
            "base_compile_failed": comp_rec["total_failed"],
            "gap_and_post_patch_sab_passed": gap_rec["total_passed"],
            "gap_and_post_patch_sab_failed": gap_rec["total_failed"],
            "total_live_compiled_passed": comp_rec["total_passed"] + gap_rec["total_passed"],
            "total_live_compiled_failed": comp_rec["total_failed"] + gap_rec["total_failed"],
            "filmstrip_motion_240_passed": m_rec["passed"],
            "forge_design_wave10_status": w10_rec["status"],
        },
        "counts": {
            "sft_train": {"total": len(sft_train), "by_pool": _pool_counts(sft_train)},
            "sft_valid": {"total": len(sft_valid), "by_pool": _pool_counts(sft_valid)},
            "divpo_train": {"total": len(divpo_train), "by_pool": _pool_counts(divpo_train)},
            "divpo_valid": {"total": len(divpo_valid), "by_pool": _pool_counts(divpo_valid)},
        },
        "files": {
            "sft_train_forge_almighty.jsonl": {"path": str(p_sft_tr), "bytes": p_sft_tr.stat().st_size, "sha256": c13.sha256_file(p_sft_tr)},
            "sft_valid_forge_almighty.jsonl": {"path": str(p_sft_va), "bytes": p_sft_va.stat().st_size, "sha256": c13.sha256_file(p_sft_va)},
            "divpo_train_forge_almighty.jsonl": {"path": str(p_dpo_tr), "bytes": p_dpo_tr.stat().st_size, "sha256": c13.sha256_file(p_dpo_tr)},
            "divpo_valid_forge_almighty.jsonl": {"path": str(p_dpo_va), "bytes": p_dpo_va.stat().st_size, "sha256": c13.sha256_file(p_dpo_va)},
        },
        "token_budget_zero_truncation_gate": {
            "max_len": MAX_SEQ_TOKENS,
            "all_passed": tok_budget_all_passed,
            "sft_train": tok_sft_tr,
            "sft_valid": tok_sft_va,
            "divpo_train": tok_dpo_tr,
            "divpo_valid": tok_dpo_va,
        },
        "ledger_hygiene_audit": {
            "all_passed": hygiene_all_passed,
            "sft_train": hyg_sft_tr,
            "sft_valid": hyg_sft_va,
            "divpo_train": hyg_dpo_tr,
            "divpo_valid": hyg_dpo_va,
        },
        "anticloning_uniqueness_gate": {
            "all_passed": anticloning_all_passed,
            "sft_train": uniq_sft_tr,
            "sft_valid": uniq_sft_va,
            "divpo_train": uniq_dpo_tr,
            "divpo_valid": uniq_dpo_va,
        },
        "four_tier_corpus_gate": {
            "frozen_benchmarks_checked_count": len(present_benchmarks),
            "frozen_benchmarks_total_defined": len(orig_frozen),
            "missing_benchmarks_on_disk": missing_benchmarks,
            "frozen_benchmarks": bench_counts,
            "all_passed": four_tier_all_passed,
            "sft_train": gate_sft_tr,
            "sft_valid": gate_sft_va,
            "divpo_train": gate_dpo_tr,
            "divpo_valid": gate_dpo_va,
        },
    }
    manifest_path = OUT_DIR / "FORGE_ALMIGHTY_CORPUS_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[FORGE-ALMIGHTY LEDGER HYGIENE] all_passed={hygiene_all_passed}")
    print(f"[FORGE-ALMIGHTY ANTI-CLONING] all_passed={anticloning_all_passed}")
    print(f"[FORGE-ALMIGHTY 4-TIER GATE] checked={len(present_benchmarks)}/{len(orig_frozen)} all_passed={four_tier_all_passed}")
    print(f"[FORGE-ALMIGHTY SFT PR VERDICTS] {dict(sft_verdict_totals)}")
    print(f"[FORGE-ALMIGHTY COUNTS] sft_train={len(sft_train)} sft_valid={len(sft_valid)} divpo_train={len(divpo_train)} divpo_valid={len(divpo_valid)}")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
