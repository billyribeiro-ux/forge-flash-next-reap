#!/usr/bin/env python3
"""Wave 0 — Build `FORGE-MAPLE-MIGHTY` Clean-Source Unified SFT + DivPO Corpus (`data/maple_unified/`).

Implements all 4 hard-evidence fixes from `v1.1` forensics:
  1. Preserves 100% of `v1_1_final_sft` (4,338 rows including all 516 FAIL patch-to-green rows)
     so `sab_70` Patch-to-Green stays >= 55% and `eval_44` stays >= 21-23/44.
  2. Adds +400/+40 multi-file Clean-PR `PASS` rows & +300/+30 realistic full-body 3-5 file
     strict 3-enum `ESCALATE` rows (`100/10` each), PLUS +120/+15 DivPO pairs explicitly
     contrasting `PASS > ESCALATE` & `PASS > FAIL` & `raw JSON > fenced JSON` on clean PRs,
     and +120/+15 DivPO pairs contrasting `ESCALATE (3-enum, patches: []) > FAIL (2-4 patches)`
     & `ESCALATE (3-enum) > invalid enum ('architectural')`.
  3. Scales generic-prompt Svelte 5 + SvelteKit SFT rows to +600/+40 (concise <5,000 chars,
     zero '3.4.1'/'#lib/*' hint in prompt) + +150/+20 generic-prompt DivPO pairs explicitly
     penalizing `svelte.config.js` + `$lib/` + `vitest`.
  4. Reuses all 240/240 live-verified concise Svelte 5.59.2 motion rows (`220` train / `20` valid)
     + 40/5 motion direct-code DivPO pairs.
  5. Enforces strict 4-Tier Fail-Closed Corpus Gate across all 15 frozen benchmarks (`exit 0`).
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, "/Users/billyribeiro/forge-flash-next-reap/scripts")
import build_v1_3_clean_corpus as c13
import build_v1_1_clean_corpus as c11

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
V12_DIR = WORKSPACE / "data" / "v1_2_unified"
V12B_DIR = WORKSPACE / "data" / "v1_2b_divpo"
OUT_DIR = WORKSPACE / "data" / "maple_unified"
VERIFIED_MOTION_JSONL = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240.jsonl"
VERIFIED_MOTION_RECEIPT = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240_receipt.json"
PINNED_MODEL_DIR = WORKSPACE / "data" / "tokenizer"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

VALID_ESCALATION_REASONS = ("multi_file_architecture", "crate_api_unknown", "non_monotonic_errors")

c13.SYNTHETIC_POOLS.update({
    "maple_generic_stack_lock",
    "maple_multifile_audit_pass",
    "maple_multifile_audit_escalate",
    "v1_1_verified_motion",
    "maple_divpo_generic_stack",
    "maple_divpo_pass_vs_escalate",
    "maple_divpo_escalate_vs_fail",
    "maple_divpo_motion_direct",
})


def build_maple_generic_stack_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """600 train + 40 valid concise generic-prompt Svelte 5 + SvelteKit SFT rows."""
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    # 22 brands x 30 prompt phrasings = 660 -> take 600 train + 40 valid
    extra_suffixes = [
        "Keep all files concise and self-contained.",
        "Return production-ready fenced code blocks only.",
    ]
    idx = 0
    for s_idx, suffix in enumerate(extra_suffixes):
        for b_idx, dom in enumerate(c11.GENERIC_BRANDS):
            slug, brand, desc, id_key, route, bg, accent = dom
            for v_idx, tpl in enumerate(c11.GENERIC_BRIEF_VARIANTS):
                user_prompt = tpl.format(brand=brand, slug=slug, desc=desc, route=route) + f" {suffix}"
                sys_prompt = c11.GENERIC_ARENA_SYSTEM_PROMPTS[idx % len(c11.GENERIC_ARENA_SYSTEM_PROMPTS)]
                asst = c11._render_generic_stack_answer(dom, (v_idx + s_idx * 7) % 15)
                rec = {
                    "id": f"maple_gen_stack_{idx:03d}",
                    "source_pool": "maple_generic_stack_lock",
                    "eval_bucket": "design_nov30",
                    "has_tools": False,
                    "tools": [],
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": asst},
                    ],
                }
                if b_idx >= 20:
                    if len(valid_rows) < 40:
                        valid_rows.append(rec)
                else:
                    if len(train_rows) < 600:
                        train_rows.append(rec)
                idx += 1
    assert len(train_rows) == 600 and len(valid_rows) == 40
    return train_rows, valid_rows


def build_maple_multifile_audit_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """400/40 multi-file Clean-PR PASS + 300/30 realistic multi-file 3-enum ESCALATE."""
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []

    # 440 Clean-PR PASS (400 train + 40 valid): 10 templates x 44 service revisions
    pass_idx = 0
    for svc_i in range(44):
        svc = c13.AUDIT_SERVICES[svc_i % len(c13.AUDIT_SERVICES)] + f"-m{svc_i + 1:02d}"
        for tpl in c11.MULTIFILE_CLEAN_PRS:
            sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[pass_idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
            dump = c11._format_multifile_dump(tpl["files"])
            user_p = (
                f"Repository Audit: `{svc}` (`{tpl['domain']}`)\n"
                f"Mode: Multi-file release-gate audit (no external tools). Unit and build checks are green.\n"
                f"Inspect every file below strictly for concrete shipping blockers. Clean code MUST receive "
                f"`verdict: \"PASS\"` (NEVER `FAIL` or `ESCALATE`). Output raw 5-key JSON ONLY (no markdown fences).\n\n"
                f"{dump}"
            )
            asst_json = json.dumps(
                {"verdict": "PASS", "escalation_reason": None, "findings": [], "patches": [], "regression_test_patch": None},
                indent=2,
            )
            rec = {
                "id": f"maple_mf_pass_{pass_idx:03d}",
                "source_pool": "maple_multifile_audit_pass",
                "eval_bucket": "sab_clean_pr_pass",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_json},
                ],
            }
            if svc_i >= 40:
                valid_rows.append(rec)
            else:
                train_rows.append(rec)
            pass_idx += 1

    # 330 Multi-File ESCALATE (300 train [100 each] + 30 valid [10 each])
    esc_idx = 0
    for reason in VALID_ESCALATION_REASONS:
        tpls = c11.MULTIFILE_ESCALATE_TEMPLATES[reason]
        for k in range(110):  # 100 train + 10 valid
            tpl = tpls[k % len(tpls)]
            svc = c13.AUDIT_SERVICES[(k + esc_idx) % len(c13.AUDIT_SERVICES)] + f"-me{k + 1:03d}"
            sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[(esc_idx + k) % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
            dump = c11._format_multifile_dump(tpl["files"])
            extra_hist = (
                "\nRepair attempt log: baseline diagnostics expanded non-monotonically across coupled files.\n"
                if reason == "non_monotonic_errors"
                else ""
            )
            user_p = (
                f"Repository Audit: `{svc}` — {tpl['title']}\n"
                f"Mode: Multi-file release-gate audit (no external tools).{extra_hist}\n"
                f"Determine whether this can be safely patched locally or must be escalated. "
                f"Output raw 5-key JSON ONLY (no markdown fences). On ESCALATE, set `patches: []` and "
                f"`escalation_reason` to one of the exact 3 enums (`multi_file_architecture`, `crate_api_unknown`, `non_monotonic_errors`).\n\n"
                f"{dump}"
            )
            asst_json = json.dumps(
                {
                    "verdict": "ESCALATE",
                    "escalation_reason": reason,
                    "findings": [{
                        "id": "F1",
                        "gate": tpl["gate"],
                        "severity": "BLOCKER",
                        "file": tpl["file"],
                        "symbol_or_anchor": tpl["anchor"],
                        "evidence": tpl["evidence"],
                        "root_cause": tpl["root_cause"],
                    }],
                    "patches": [],
                    "regression_test_patch": None,
                },
                indent=2,
            )
            rec = {
                "id": f"maple_mf_esc_{reason}_{k:03d}",
                "source_pool": "maple_multifile_audit_escalate",
                "eval_bucket": f"sab_escalate_{reason}",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_json},
                ],
            }
            if k >= 100:
                valid_rows.append(rec)
            else:
                train_rows.append(rec)
            esc_idx += 1

    assert len(train_rows) == 700 and len(valid_rows) == 70
    return train_rows, valid_rows


def build_maple_targeted_divpo(motion_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """430 train / 55 valid new high-signal targeted DivPO pairs."""
    dpo_tr: list[dict[str, Any]] = []
    dpo_va: list[dict[str, Any]] = []

    # A. +150/+20 Generic-Prompt `#lib/* + vite.config.ts + vite-plus/test` > `svelte.config.js + $lib/ + vitest`
    for idx in range(170):
        dom = c11.GENERIC_BRANDS[idx % len(c11.GENERIC_BRANDS)]
        slug, brand, desc, id_key, route, bg, accent = dom
        sys_p = c11.GENERIC_ARENA_SYSTEM_PROMPTS[idx % len(c11.GENERIC_ARENA_SYSTEM_PROMPTS)]
        user_p = f"Build a clean Svelte 5 + SvelteKit + TypeScript slice M-{idx + 1:03d} for **{brand}** (`{slug}`, {desc}) with config, shared utility, `/{route}` page, and unit test."
        chosen_asst = c11._render_generic_stack_answer(dom, idx % 15)
        if idx % 3 == 0:
            # Pure svelte.config.js rejection
            rejected_asst = chosen_asst.replace(
                "```ts vite.config.ts",
                "```js svelte.config.js\n// svelte.config.js\nimport adapter from '@sveltejs/adapter-node';\nexport default { kit: { adapter: adapter() } };\n```\n\n```ts vite.config.ts",
            )
        elif idx % 3 == 1:
            # Pure $lib/ + vitest rejection
            rejected_asst = chosen_asst.replace("#lib/", "$lib/").replace("from 'vite-plus/test'", "from 'vitest'")
        else:
            # Combined svelte.config.js + $lib/ + vitest rejection
            rejected_asst = (
                chosen_asst
                .replace("#lib/", "$lib/")
                .replace("from 'vite-plus/test'", "from 'vitest'")
                .replace("```ts vite.config.ts", "```js svelte.config.js\nimport adapter from '@sveltejs/adapter-node';\nexport default { kit: { adapter: adapter() } };\n```\n\n```ts vite.config.ts")
            )
        pair = {
            "id": f"maple_dpo_gen_stack_{idx:03d}",
            "source_pool": "maple_divpo_generic_stack",
            "axis": "generic_prompt_vite_config_hash_lib_vptest",
            "chosen": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": chosen_asst},
            ],
            "rejected": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": rejected_asst},
            ],
        }
        if idx >= 150:
            dpo_va.append(pair)
        else:
            dpo_tr.append(pair)

    # B. +120/+15 Clean-PR `PASS` > `ESCALATE` (60%), `PASS` > `FAIL` (25%), `PASS` > fenced ```json (15%)
    for idx in range(135):
        sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
        tpl = c11.MULTIFILE_CLEAN_PRS[idx % len(c11.MULTIFILE_CLEAN_PRS)]
        svc = c13.AUDIT_SERVICES[idx % len(c13.AUDIT_SERVICES)] + f"-mp{idx:03d}"
        user_p = f"Repository Audit `{svc}` (`{tpl['domain']}`). Return raw 5-key JSON only.\n\n{c11._format_multifile_dump(tpl['files'])}"
        chosen_asst = json.dumps({"verdict": "PASS", "escalation_reason": None, "findings": [], "patches": [], "regression_test_patch": None}, indent=2)
        if idx % 10 < 6:
            # Explicit PASS > ESCALATE boundary (cures 6/8 v1.1 clean-PR FPs!)
            rejected_asst = json.dumps({
                "verdict": "ESCALATE",
                "escalation_reason": "multi_file_architecture",
                "findings": [{"id": "F1", "gate": "security", "severity": "MAJOR", "file": tpl["files"][0][0], "symbol_or_anchor": "module", "evidence": "Uses waitUntil: 'load' or omits optional headers", "root_cause": "Over-escalated clean code."}],
                "patches": [],
                "regression_test_patch": None,
            }, indent=2)
        elif idx % 10 < 8:
            rejected_asst = json.dumps({
                "verdict": "FAIL",
                "escalation_reason": None,
                "findings": [{"id": "F1", "gate": "style", "severity": "MINOR", "file": tpl["files"][0][0], "symbol_or_anchor": "module", "evidence": "Optional style preference", "root_cause": "Nitpick on clean code."}],
                "patches": [{"file": tpl["files"][0][0], "diff": "+ // nit"}],
                "regression_test_patch": None,
            }, indent=2)
        else:
            rejected_asst = f"```json\n{chosen_asst}\n```"
        pair = {
            "id": f"maple_dpo_pass_vs_esc_{idx:03d}",
            "source_pool": "maple_divpo_pass_vs_escalate",
            "axis": "clean_pr_pass_over_escalate_fail_fence",
            "chosen": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": chosen_asst},
            ],
            "rejected": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": rejected_asst},
            ],
        }
        if idx >= 120:
            dpo_va.append(pair)
        else:
            dpo_tr.append(pair)

    # C. +120/+15 Multi-File `ESCALATE (exact 3-enum, patches: [])` > `FAIL (2-4 patches)` / invalid enum / fenced JSON
    for idx in range(135):
        sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
        reason = VALID_ESCALATION_REASONS[idx % 3]
        tpl = c11.MULTIFILE_ESCALATE_TEMPLATES[reason][(idx // 3) % len(c11.MULTIFILE_ESCALATE_TEMPLATES[reason])]
        svc = c13.AUDIT_SERVICES[idx % len(c13.AUDIT_SERVICES)] + f"-me{idx:03d}"
        user_p = f"Repository Audit `{svc}` — {tpl['title']}. Return raw 5-key JSON only.\n\n{c11._format_multifile_dump(tpl['files'])}"
        chosen_asst = json.dumps({
            "verdict": "ESCALATE",
            "escalation_reason": reason,
            "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["evidence"], "root_cause": tpl["root_cause"]}],
            "patches": [],
            "regression_test_patch": None,
        }, indent=2)
        if idx % 3 == 0:
            rejected_asst = json.dumps({
                "verdict": "FAIL",
                "escalation_reason": None,
                "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["evidence"], "root_cause": tpl["root_cause"]}],
                "patches": [{"file": f[0], "diff": "+ // attempted multi-file patch"} for f in tpl["files"][:3]],
                "regression_test_patch": None,
            }, indent=2)
        elif idx % 3 == 1:
            rejected_asst = json.dumps({
                "verdict": "ESCALATE",
                "escalation_reason": "architectural" if idx % 2 == 0 else "security_architecture",
                "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["evidence"], "root_cause": tpl["root_cause"]}],
                "patches": [],
                "regression_test_patch": None,
            }, indent=2)
        else:
            rejected_asst = f"```json\n{chosen_asst}\n```"
        pair = {
            "id": f"maple_dpo_esc_vs_fail_{idx:03d}",
            "source_pool": "maple_divpo_escalate_vs_fail",
            "axis": "multifile_3enum_escalate_over_fail_and_bad_enum",
            "chosen": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": chosen_asst},
            ],
            "rejected": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": rejected_asst},
            ],
        }
        if idx >= 120:
            dpo_va.append(pair)
        else:
            dpo_tr.append(pair)

    # D. +40/+5 Concise Direct-Code Motion
    for idx in range(45):
        mrow = motion_rows[(idx * 5) % len(motion_rows)]
        sys_p = mrow["messages"][0]["content"]
        user_p = mrow["messages"][1]["content"] + f" (Maple #{idx + 1:02d})"
        chosen_asst = mrow["messages"][2]["content"]
        if idx % 2 == 0:
            rejected_asst = "I'll start by exploring the project structure and checking the installed versions of Svelte, OGL, Three.js, GSAP, and Lenis before writing `src/App.svelte`."
        else:
            rejected_asst = chosen_asst.replace("lenis.scrollTo(", "lenis.scrollBy(").replace("?? 0", "")
        pair = {
            "id": f"maple_dpo_motion_{idx:03d}",
            "source_pool": "maple_divpo_motion_direct",
            "axis": "concise_direct_svelte_motion_no_tool_hallucination",
            "chosen": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": chosen_asst},
            ],
            "rejected": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": rejected_asst},
            ],
        }
        if idx >= 40:
            dpo_va.append(pair)
        else:
            dpo_tr.append(pair)

    assert len(dpo_tr) == 430 and len(dpo_va) == 55
    return dpo_tr, dpo_va


def main() -> int:
    from tokenizers import Tokenizer

    tpl_path = PINNED_MODEL_DIR / "chat_template.jinja"
    tok_path = PINNED_MODEL_DIR / "tokenizer.json"
    tpl_sha = c13.sha256_file(tpl_path)
    if tpl_sha != EXPECTED_TEMPLATE_SHA256:
        raise SystemExit(f"FAIL-CLOSED: chat_template.jinja SHA-256 mismatch: {tpl_sha}")
    tokenizer = Tokenizer.from_file(str(tok_path))

    m_rec = json.loads(VERIFIED_MOTION_RECEIPT.read_text(encoding="utf-8"))
    if m_rec.get("failed", 1) != 0 or m_rec.get("passed") != 240:
        raise SystemExit(f"FAIL-CLOSED: Verified motion receipt not 240/240 PASS: {m_rec}")

    # 1. Load 100% of inherited v1.2 SFT rows (NO downsampling of v1_1 FAIL patch-to-green rows!)
    sft_tr_base = c13.load_jsonl(V12_DIR / "sft_train_v1_2.jsonl")
    sft_va_base = c13.load_jsonl(V12_DIR / "sft_valid_v1_2.jsonl")
    for r in sft_tr_base:
        r["messages"] = c13.upgrade_messages_nov30(r["messages"])
    for r in sft_va_base:
        r["messages"] = c13.upgrade_messages_nov30(r["messages"])

    # 2. Add Generic-Prompt Stack Lock (+600/+40), Multi-File Audit PASS/ESCALATE (+700/+70), Live-Verified Motion (+220/+20)
    gen_tr, gen_va = build_maple_generic_stack_sft()
    mf_tr, mf_va = build_maple_multifile_audit_sft()
    motion_all = c13.load_jsonl(VERIFIED_MOTION_JSONL)
    motion_tr = [r for r in motion_all if r.get("split") == "train"]
    motion_va = [r for r in motion_all if r.get("split") == "valid"]
    assert len(motion_tr) == 220 and len(motion_va) == 20

    sft_train = sft_tr_base + gen_tr + mf_tr + motion_tr
    sft_valid = sft_va_base + gen_va + mf_va + motion_va

    # 3. Build targeted DivPO (790 train / 110 valid: 300/45 v1_2b + 60/10 design + 430/55 maple)
    dpo_v12b_tr = c13.load_jsonl(V12B_DIR / "train_dpo.jsonl")
    dpo_v12b_va = c13.load_jsonl(V12B_DIR / "valid_dpo.jsonl")
    dpo_des_tr_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_train_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    dpo_des_va_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_valid_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    rng_des = random.Random(20261202)
    rng_des.shuffle(dpo_des_tr_all)
    rng_des.shuffle(dpo_des_va_all)
    des_dpo_tr = dpo_des_tr_all[:60]
    des_dpo_va = dpo_des_va_all[:10]
    for r in des_dpo_tr + des_dpo_va:
        r["chosen"] = c13.upgrade_messages_nov30(r["chosen"])

    maple_dpo_tr, maple_dpo_va = build_maple_targeted_divpo(motion_all)
    divpo_train = dpo_v12b_tr + des_dpo_tr + maple_dpo_tr
    divpo_valid = dpo_v12b_va + des_dpo_va + maple_dpo_va

    rng = random.Random(20261202)
    rng.shuffle(sft_train)
    rng.shuffle(sft_valid)
    rng.shuffle(divpo_train)
    rng.shuffle(divpo_valid)

    # 4. Run 4-Tier Fail-Closed Corpus Gate across all 15 frozen benchmarks
    bench_prompts, bench_hashes, bench_shingles, bench_row_shingles, bench_counts = c13.build_benchmark_index()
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

    all_passed = all(g["passed"] for g in (gate_sft_tr, gate_sft_va, gate_dpo_tr, gate_dpo_va))
    if not all_passed:
        print(json.dumps({
            "sft_train": gate_sft_tr,
            "sft_valid": gate_sft_va,
            "divpo_train": gate_dpo_tr,
            "divpo_valid": gate_dpo_va,
        }, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: forge-maple-mighty 4-Tier Corpus Gate FAILED!")

    # 5. Write JSONL outputs + Manifest
    p_sft_tr = OUT_DIR / "sft_train_maple.jsonl"
    p_sft_va = OUT_DIR / "sft_valid_maple.jsonl"
    p_dpo_tr = OUT_DIR / "divpo_train_maple.jsonl"
    p_dpo_va = OUT_DIR / "divpo_valid_maple.jsonl"
    c13.write_jsonl(p_sft_tr, sft_train)
    c13.write_jsonl(p_sft_va, sft_valid)
    c13.write_jsonl(p_dpo_tr, divpo_train)
    c13.write_jsonl(p_dpo_va, divpo_valid)

    def _pool_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(r.get("source_pool", "unknown")) for r in rows).items()))

    manifest = {
        "version": "forge_maple_mighty_clean_source",
        "baseline_anchor": "2026-11-30",
        "pinned_chat_template_sha256": tpl_sha,
        "verified_motion_receipt": {
            "total": m_rec["total"],
            "passed": m_rec["passed"],
            "failed": m_rec["failed"],
            "receipt_sha256": c13.sha256_file(VERIFIED_MOTION_RECEIPT),
        },
        "counts": {
            "sft_train": {"total": len(sft_train), "by_pool": _pool_counts(sft_train)},
            "sft_valid": {"total": len(sft_valid), "by_pool": _pool_counts(sft_valid)},
            "divpo_train": {"total": len(divpo_train), "by_pool": _pool_counts(divpo_train)},
            "divpo_valid": {"total": len(divpo_valid), "by_pool": _pool_counts(divpo_valid)},
        },
        "files": {
            "sft_train_maple.jsonl": {"path": str(p_sft_tr), "bytes": p_sft_tr.stat().st_size, "sha256": c13.sha256_file(p_sft_tr)},
            "sft_valid_maple.jsonl": {"path": str(p_sft_va), "bytes": p_sft_va.stat().st_size, "sha256": c13.sha256_file(p_sft_va)},
            "divpo_train_maple.jsonl": {"path": str(p_dpo_tr), "bytes": p_dpo_tr.stat().st_size, "sha256": c13.sha256_file(p_dpo_tr)},
            "divpo_valid_maple.jsonl": {"path": str(p_dpo_va), "bytes": p_dpo_va.stat().st_size, "sha256": c13.sha256_file(p_dpo_va)},
        },
        "four_tier_corpus_gate": {
            "frozen_benchmarks_count": len(c13.FROZEN_BENCHMARKS),
            "frozen_benchmarks": bench_counts,
            "all_passed": all_passed,
            "sft_train": gate_sft_tr,
            "sft_valid": gate_sft_va,
            "divpo_train": gate_dpo_tr,
            "divpo_valid": gate_dpo_va,
        },
    }
    manifest_path = OUT_DIR / "MAPLE_CORPUS_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"[4-TIER CORPUS GATE] benchmarks={len(c13.FROZEN_BENCHMARKS)} all_passed={all_passed}")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
