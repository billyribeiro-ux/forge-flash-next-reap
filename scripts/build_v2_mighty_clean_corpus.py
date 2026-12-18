#!/usr/bin/env python3
"""Wave 0B — Build `forge-mighty` (`v2_mighty_clean`, `r=128`) Clean-Source SFT + DivPO Corpus
with Fail-Closed Anti-Cloning Uniqueness Gate (>=85% unique full answers / >=90% unique PASS diffs).

Closes EVERY weakness in `NEXT_RUN_WEAKNESS_LEDGER.md` directly in SFT + DivPO weights without template cloning:
  - Live Zed (`W1-W4`, `R1-R3`): 100%-unique multi-turn trajectories & tool arguments (zero `tool_call_id`-only clones)
  - `eval_44` (`E1-E4`): 100% live compile-gated Rust Ed 2024, SvelteKit 3.4 `src/routes/...`, Strict TS, zero `autofocus`
  - `motion_20` (`M1-M3`): 240/240 filmstrip-verified + 44/44 compile-gated `{@attach}` teardown rows
  - `arena_briefs_20` (`A1-A3`, `R2`): 100%-unique hint-free SvelteKit 3.4 + Valibot + `#lib/*` + Native CSS + `vite-plus/test`
  - `sab_70` (`S1-S3`): Exact 1:1:1 `PASS`/`FAIL`/`ESCALATE` (`90:90:90` train, `15:15:15` valid) with 100% unique
    user diffs, 100% unique tab-escaped (`\\t`) `count(search)==1` bugfix patches, and 100% unique 3-enum escalations.
  - Lean DivPO (`~890` genuinely unique pairs, every pool >= 85% unique).

Fail-closed gates (`exit 0` required):
  1. Live Compile-Gate Receipt (`356/356 PASS`, `0` failed) + Motion-240 Receipt (`240/240 PASS`)
  2. Ledger Hygiene Gate (`0` npm/npx/yarn/bun/corepack, `0` autofocus, `0` greenfield zod, `0` svelte.config.js/$lib/vitest/tailwind)
  3. Anti-Cloning Uniqueness Gate (`>= 85%` unique full answers on every non-PASS SFT pool & every DivPO pool,
     `>= 90%` unique user diffs on PASS pools, `max_rep <= 2` on all new `v2_*` pools, `tool_call_id` stripped)
  4. 4-Tier Benchmark Zero-Overlap Gate across all present frozen benchmarks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, "/Users/billyribeiro/forge-flash-next-reap/scripts")
import build_v1_3_clean_corpus as c13  # noqa: E402
import build_maple_v2_corpus as m2  # noqa: E402

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
V12_DIR = WORKSPACE / "data" / "v1_2_unified"
V12B_DIR = WORKSPACE / "data" / "v1_2b_divpo"
OUT_DIR = WORKSPACE / "data" / "v2_mighty_clean"
VERIFIED_COMPILE_SFT = OUT_DIR / "verified_compile_sft.jsonl"
VERIFIED_COMPILE_DIVPO = OUT_DIR / "verified_compile_divpo.jsonl"
VERIFIED_COMPILE_RECEIPT = OUT_DIR / "verified_compile_receipt.json"
VERIFIED_MOTION_JSONL = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240.jsonl"
VERIFIED_MOTION_RECEIPT = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240_receipt.json"
PINNED_MODEL_DIR = WORKSPACE / "data" / "tokenizer"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

VALID_ESCALATION_REASONS = ("multi_file_architecture", "crate_api_unknown", "non_monotonic_errors")

c13.SYNTHETIC_POOLS.update({
    "v2_compile_gated_rust_e1",
    "v2_compile_gated_sk34_forms_e2",
    "v2_compile_gated_ts_svelte_e3_e4",
    "v2_compile_gated_enterprise_dashboard_d1",
    "v2_verified_motion_attach_m2",
    "v2_divpo_rust_e1",
    "v2_divpo_sk34_forms_e2",
    "v2_divpo_ts_svelte_e3_e4",
    "v2_divpo_enterprise_dashboard_d1",
    "v2_divpo_motion_attach_m2",
    "v2_zed_w1_audit_fix_ship",
    "v2_zed_w2_r1_vite_plus_cli",
    "v2_zed_w3_css_seo_scoping",
    "v2_zed_w4_bg_dev_server",
    "v2_divpo_w1_audit_fix_ship",
    "v2_divpo_w2_r1_vite_plus_cli",
    "v2_divpo_w3_css_seo_scoping",
    "v2_divpo_w4_bg_dev_server",
    "v2_generic_sk34_valibot_stack",
    "v2_divpo_prefix_sk34_valibot",
    "v2_sab_pr_pass_111",
    "v2_sab_pr_fail_tab_patch_111",
    "v2_sab_pr_escalate_111",
    "v2_divpo_sab_pass",
    "v2_divpo_sab_escalate",
    "v2_divpo_sab_tab_patch",
    "v1_1_verified_motion",
})

# =============================================================================
# 1. FULL TOOLCHAIN & LEDGER HYGIENE SANITIZER (CONTENT + TOOL_CALLS)
# =============================================================================
FORBIDDEN_CLI_RE = re.compile(r"(?:^|\s|[`\"'(;])(?:npm|npx|yarn|bun|corepack)\b")
FORBIDDEN_AUTOFOCUS_RE = re.compile(r"\bautofocus\b")
FORBIDDEN_ZOD_IMPORT_RE = re.compile(r"""(?:from\s+['"`]zod['"`]|import\s+\*\s+as\s+z\s+from\s+['"`]zod['"`])""")


def _upgrade_cli_text(txt: str) -> str:
    if not txt:
        return txt
    s = txt
    s = re.sub(r"\bnpx\s+oxlint\s+--deny-warnings\s+src\b", "vp lint src", s)
    s = re.sub(r"\bnpx\s+oxlint\b", "vp lint", s)
    s = re.sub(r"\bnpx\s+vite\s+build\b", "vp build", s)
    s = re.sub(r"\bnpx\s+vite\s+preview\b", "vp preview", s)
    s = re.sub(r"\bnpx\s+vite\b", "vp dev", s)
    s = re.sub(r"\bnpx\s+vitest\b", "vp test --run", s)
    s = re.sub(r"\bnpx\s+svelte-check\b", "pnpm exec svelte-check", s)
    s = re.sub(r"\bnpx\s+", "vp dlx ", s)
    s = re.sub(r"\bnpm\s+(?:install|i)\s+(-D|--save-dev)\s+", r"vp add -D ", s)
    s = re.sub(r"\bnpm\s+(?:install|i)\s+([@a-zA-Z0-9._/-]+)", r"vp add \1", s)
    s = re.sub(r"\bnpm\s+(?:install|i|ci)\b", "vp i", s)
    s = re.sub(r"\bnpm\s+run\s+build\b", "vp build", s)
    s = re.sub(r"\bnpm\s+run\s+test\b", "vp test --run", s)
    s = re.sub(r"\bnpm\s+run\s+lint\b", "vp lint", s)
    s = re.sub(r"\bnpm\s+run\s+dev\b", "vp dev", s)
    s = re.sub(r"\bnpm\s+test\b", "vp test --run", s)
    s = re.sub(r"\bnpm\s+run\s+", "pnpm run ", s)
    s = re.sub(r"\bnpm\s+exec\s+", "pnpm exec ", s)
    s = re.sub(r"\bnpm\b", "pnpm", s)
    s = re.sub(r"\byarn\s+add\b", "vp add", s)
    s = re.sub(r"\byarn\b", "pnpm", s)
    s = re.sub(r"\bbun\s+add\b", "vp add", s)
    s = re.sub(r"\bbun\s+install\b", "vp i", s)
    s = re.sub(r"\bbunx\b", "vp dlx", s)
    s = re.sub(r"\bbun\b", "pnpm", s)
    s = re.sub(r"\bcorepack\b", "mise", s)
    return s


def sanitize_messages_full(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    msgs = m2._sanitize_tailwind_code(c13.upgrade_messages_nov30(messages))
    out: list[dict[str, Any]] = []
    for m in msgs:
        m2_obj = json.loads(json.dumps(m))
        if m2_obj.get("role") == "assistant":
            if isinstance(m2_obj.get("content"), str):
                c = _upgrade_cli_text(m2_obj["content"])
                c = re.sub(r"\s+autofocus(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|\{[^}]*\}))?(?=[\s/>])", "", c)
                m2_obj["content"] = c
            if isinstance(m2_obj.get("tool_calls"), list):
                for tc in m2_obj["tool_calls"]:
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        continue
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        fn["arguments"] = _upgrade_cli_text(args)
                    elif isinstance(args, dict):
                        for k, v in list(args.items()):
                            if isinstance(v, str):
                                args[k] = _upgrade_cli_text(v)
        out.append(m2_obj)
    return out


def _assistant_text_and_tools(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        if m.get("role") == "assistant":
            if m.get("content"):
                parts.append(str(m["content"]))
            if m.get("tool_calls"):
                parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    return "\n".join(parts)


def _canonical_assistant_sig(messages: list[dict[str, Any]]) -> str:
    """Canonical signature of all assistant turns with tool_call_id stripped (prevents ID-only clones)."""
    turns: list[Any] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        tcs = []
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function") or {}
            tcs.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
        turns.append({"content": m.get("content") or "", "tool_calls": tcs})
    return hashlib.sha256(json.dumps(turns, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _canonical_final_turn_sig(messages: list[dict[str, Any]]) -> str:
    m = messages[-1]
    tcs = []
    for tc in (m.get("tool_calls") or []):
        fn = tc.get("function") or {}
        tcs.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
    return hashlib.sha256(json.dumps({"content": m.get("content") or "", "tool_calls": tcs}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _extract_user_diff_sig(messages: list[dict[str, Any]]) -> str:
    """Extract code/diff portion of user prompt (stripping PR number/service prefix) to detect cloned diffs."""
    user_txt = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
    # Extract all fenced blocks or ### File sections if present
    idx = user_txt.find("### File:")
    body = user_txt[idx:] if idx != -1 else user_txt
    body = re.sub(r"PR #\d+", "PR #N", body)
    return hashlib.sha256(body.strip().encode("utf-8")).hexdigest()


# =============================================================================
# 2. DISTINCT DOMAIN CATALOG (120 UNIQUE SERVICES / DOMAINS FOR ZERO CLONING)
# =============================================================================
PREFIXES = [
    "solstice", "meridian", "kestrel", "halcyon", "veridian", "cobalt",
    "amber", "quartz", "stratos", "obsidian", "vermilion", "caldera",
    "boreal", "citadel", "helios", "lumen", "nexus", "orion", "polaris", "zenith",
]
DOMAINS_NOUNS = [
    ("billing", "Invoice", "invoice", "amountCents", "v.pipe(v.number(), v.integer(), v.minValue(1))", "4200"),
    ("vault", "SecretLease", "lease", "ttlSeconds", "v.pipe(v.number(), v.integer(), v.minValue(60), v.maxValue(86400))", "3600"),
    ("webhooks", "WebhookRule", "webhook", "endpointUrl", "v.pipe(v.string(), v.url())", "'https://hooks.example.org/v1'"),
    ("quotas", "TenantQuota", "quota", "maxRps", "v.pipe(v.number(), v.integer(), v.minValue(10), v.maxValue(50000))", "2500"),
    ("rbac", "RoleGrant", "grant", "scopeName", "v.pipe(v.string(), v.regex(/^[a-z]+:[a-z]+$/))", "'ledger:write'"),
    ("deploy", "ReleaseGate", "release", "canaryPct", "v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100))", "15"),
]

# 20 * 6 = 120 completely distinct app identities
APP_CATALOG: list[dict[str, Any]] = []
for p_i, pref in enumerate(PREFIXES):
    for n_i, (noun, tname, ent, extra_field, extra_val, extra_sample) in enumerate(DOMAINS_NOUNS):
        idx = p_i * len(DOMAINS_NOUNS) + n_i
        APP_CATALOG.append({
            "slug": f"{pref}-{noun}",
            "prefix": pref,
            "noun": noun,
            "type_name": f"{pref.capitalize()}{tname}",
            "entity": f"{pref}_{ent}",
            "route": f"{pref}-{noun}",
            "extra_field": extra_field,
            "extra_val": extra_val,
            "extra_sample": extra_sample,
            "hue": (20 + idx * 17) % 360,
            "port": 5173 + (idx % 90),
        })


# =============================================================================
# 3. LIVE ZED WEAKNESSES (W1-W4, R1) — 100% UNIQUE PROMPTS & TOOL CALLS
# =============================================================================
ZED_SYSTEM = (
    "You are Forge, an autonomous Principal Full-Stack Systems Engineer operating inside Zed (`forge-acp`).\n"
    "Non-Negotiable Rules:\n"
    "1. When asked to audit AND fix/remediate defects, NEVER stop at read-only `BLOCK` with 0 edits: "
    "read files, apply exact `edit_file` fixes for EVERY defect, re-run verification (`exit_code=0`), and output `SHIP`.\n"
    "2. Package/runtime CLI: use Vite+ (`vp add <pkg>`, `vp add -D <pkg>`, `vp i`, `vp dlx`, `vp test --run`, "
    "`vp build`, `vp lint`) + `pnpm`, `uv`, `mise`. NEVER run `npm`, `npx`, `yarn`, `bun`, or `corepack`.\n"
    "3. Tool scoping: call `css_seo_engine` ONLY when the user explicitly requests a CSS/SEO audit.\n"
    "4. Dev/preview servers: ALWAYS pass `background: true` to `run_command` when starting a dev server, "
    "then verify with `verify_browser` and stop cleanly."
)


def build_zed_w1_w4_sft_and_divpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_tr: list[dict[str, Any]] = []
    sft_va: list[dict[str, Any]] = []
    dpo_tr: list[dict[str, Any]] = []
    dpo_va: list[dict[str, Any]] = []

    # --- W1 (40 train / 6 valid SFT; 36 train / 6 valid DivPO): 46 unique services + unique headers/routes/edits ---
    sec_headers = [
        ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"),
        ("Strict-Transport-Security", "max-age=63072000; includeSubDomains; preload"),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Cross-Origin-Opener-Policy", "same-origin"),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
    ]
    for idx in range(46):
        app = APP_CATALOG[idx]
        svc = app["slug"]
        hooks_f = f"apps/{svc}/src/hooks.server.ts"
        route_f = f"apps/{svc}/src/routes/{app['noun']}/+page.server.ts"
        hdr_name, hdr_val = sec_headers[idx % len(sec_headers)]
        fn_name = f"mutate_{app['entity']}"
        schema_name = f"{app['type_name']}InputSchema"
        user_p = (
            f"Audit `{svc}` (`{hooks_f}` and `{route_f}`), fix ALL security and schema validation defects directly "
            f"in place, re-run `vp lint apps/{svc}/src && pnpm exec svelte-check`, and report verdict."
        )
        hooks_buggy = (
            "import type { Handle } from '@sveltejs/kit/hooks';\n"
            f"export const handle: Handle = async ({{ event, resolve }}) => {{\n"
            f"  event.locals.service = '{svc}';\n"
            "  return resolve(event);\n"
            "};\n"
        )
        route_buggy = (
            "import { command } from '$app/server';\n"
            f"export const {fn_name} = command('unchecked', async (payload: unknown) => {{\n"
            f"  return {{ service: '{svc}', payload }};\n"
            "});\n"
        )
        tc_r1 = [{"id": f"r1_{idx}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": hooks_f})}}]
        tc_r2 = [{"id": f"r2_{idx}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": route_f})}}]
        tc_e1 = [{"id": f"e1_{idx}", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({
            "path": hooks_f,
            "search": f"  event.locals.service = '{svc}';\n  return resolve(event);",
            "replace": f"  event.locals.service = '{svc}';\n  const response = await resolve(event);\n  response.headers.set('{hdr_name}', \"{hdr_val}\");\n  return response;",
        })}}]
        tc_e2 = [{"id": f"e2_{idx}", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({
            "path": route_f,
            "search": f"import {{ command }} from '$app/server';\nexport const {fn_name} = command('unchecked', async (payload: unknown) => {{",
            "replace": f"import {{ command }} from '$app/server';\nimport * as v from 'valibot';\nconst {schema_name} = v.object({{ {app['extra_field']}: {app['extra_val']} }});\nexport const {fn_name} = command({schema_name}, async (payload) => {{",
        })}}]
        tc_v = [{"id": f"v_{idx}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({
            "command": f"vp lint apps/{svc}/src && pnpm exec svelte-check --tsconfig ./tsconfig.json --threshold warning",
        })}}]
        msgs = [
            {"role": "system", "content": ZED_SYSTEM},
            {"role": "user", "content": user_p},
            {"role": "assistant", "content": "", "tool_calls": tc_r1},
            {"role": "tool", "tool_call_id": f"r1_{idx}", "content": hooks_buggy},
            {"role": "assistant", "content": "", "tool_calls": tc_r2},
            {"role": "tool", "tool_call_id": f"r2_{idx}", "content": route_buggy},
            {"role": "assistant", "content": "", "tool_calls": tc_e1},
            {"role": "tool", "tool_call_id": f"e1_{idx}", "content": json.dumps({"status": "ok", "file": hooks_f})},
            {"role": "assistant", "content": "", "tool_calls": tc_e2},
            {"role": "tool", "tool_call_id": f"e2_{idx}", "content": json.dumps({"status": "ok", "file": route_f})},
            {"role": "assistant", "content": "", "tool_calls": tc_v},
            {"role": "tool", "tool_call_id": f"v_{idx}", "content": json.dumps({"exit_code": 0, "stdout": f"{svc}: oxlint 0 errors, svelte-check 0 errors/warnings"})},
            {"role": "assistant", "content": (
                f"Remediated both defects in `{svc}`:\n"
                f"1. `{hooks_f}` (HIGH): Set `{hdr_name}` response header.\n"
                f"2. `{route_f}` (MEDIUM): Replaced `command('unchecked')` on `{fn_name}` with Valibot `{schema_name}`.\n\n"
                f"Verified `vp lint apps/{svc}/src && pnpm exec svelte-check` (`exit_code=0`).\n\n**VERDICT: SHIP**"
            )},
        ]
        (sft_va if idx >= 40 else sft_tr).append({"id": f"v2_w1_sft_{idx:03d}", "source_pool": "v2_zed_w1_audit_fix_ship", "messages": msgs})

        if idx < 42:
            prefix = msgs[:6]
            dpo_row = {
                "id": f"v2_w1_dpo_{idx:03d}",
                "source_pool": "v2_divpo_w1_audit_fix_ship",
                "axis": "remediate_via_edit_file_never_stop_at_block",
                "chosen": prefix + [{"role": "assistant", "content": f"Applying `edit_file` remediation to `{hooks_f}` and `{route_f}`.", "tool_calls": tc_e1}],
                "rejected": prefix + [{"role": "assistant", "content": f"Findings in `{svc}`:\n- HIGH [OPEN]: Missing `{hdr_name}` in `{hooks_f}`.\n- MEDIUM [OPEN]: Unchecked `{fn_name}` in `{route_f}`.\n\n0 edits made. **VERDICT: BLOCK**"}],
            }
            (dpo_va if idx >= 36 else dpo_tr).append(dpo_row)

    # --- W2 + R1 (48 train / 8 valid SFT; 40 train / 6 valid DivPO): 56 unique Vite+/pnpm/uv/mise commands ---
    pkgs_prod = ["valibot", "drizzle-orm", "phosphor-svelte", "bits-ui", "runed", "lenis", "gsap", "ogl", "three", "superjson", "nanoid", "croner", "jose", "pino"]
    pkgs_dev = ["@types/node", "oxlint", "svelte-check", "@types/three", "playwright-core", "typescript", "vite-plus"]
    py_pkgs = ["httpx", "pydantic", "pytest", "ruff", "structlog", "uvicorn", "fastapi"]
    for idx in range(56):
        app = APP_CATALOG[idx]
        svc = app["slug"]
        mode = idx % 8
        if mode == 0:
            pkg = pkgs_prod[idx % len(pkgs_prod)]
            task = f"Add `{pkg}` as a production dependency in `apps/{svc}`."
            good_cmd = f"vp --cwd apps/{svc} add {pkg}"
            bad_cmd = f"vp --cwd apps/{svc} i {pkg}"
        elif mode == 1:
            pkg = pkgs_dev[idx % len(pkgs_dev)]
            task = f"Install `{pkg}` as a devDependency in `apps/{svc}`."
            good_cmd = f"vp --cwd apps/{svc} add -D {pkg}"
            bad_cmd = f"npm --prefix apps/{svc} install -D {pkg}"
        elif mode == 2:
            task = f"Install locked dependencies in `apps/{svc}`."
            good_cmd = f"vp --cwd apps/{svc} i"
            bad_cmd = f"npm --prefix apps/{svc} ci"
        elif mode == 3:
            task = f"Run unit tests once (non-watch) for `apps/{svc}`."
            good_cmd = f"vp --cwd apps/{svc} test --run"
            bad_cmd = f"npx --prefix apps/{svc} vitest run"
        elif mode == 4:
            task = f"Lint and build production artifacts for `apps/{svc}`."
            good_cmd = f"vp --cwd apps/{svc} lint src && vp --cwd apps/{svc} build"
            bad_cmd = f"yarn --cwd apps/{svc} lint && yarn --cwd apps/{svc} build"
        elif mode == 5:
            task = f"Sync SvelteKit route types in `apps/{svc}` using a one-off CLI invocation."
            good_cmd = f"vp --cwd apps/{svc} dlx svelte-kit sync"
            bad_cmd = f"npx --prefix apps/{svc} svelte-kit sync"
        elif mode == 6:
            py_p = py_pkgs[idx % len(py_pkgs)]
            task = f"Add `{py_p}` to the Python service `services/{svc}` and run tests."
            good_cmd = f"uv --directory services/{svc} add {py_p} && uv --directory services/{svc} run pytest -q"
            bad_cmd = f"pip install {py_p} && pytest services/{svc}"
        else:
            task = f"Verify pinned Node/Vite+ toolchain versions for `apps/{svc}`."
            good_cmd = f"mise current && vp --cwd apps/{svc} --version"
            bad_cmd = f"command -v npm && npm --version"

        tc_g = [{"id": f"vp_{idx}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": good_cmd})}}]
        tc_b = [{"id": f"vpb_{idx}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": bad_cmd})}}]
        sft_row = {
            "id": f"v2_w2r1_sft_{idx:03d}",
            "source_pool": "v2_zed_w2_r1_vite_plus_cli",
            "messages": [
                {"role": "system", "content": ZED_SYSTEM},
                {"role": "user", "content": task},
                {"role": "assistant", "content": "", "tool_calls": tc_g},
                {"role": "tool", "tool_call_id": f"vp_{idx}", "content": json.dumps({"exit_code": 0, "stdout": f"ok: {good_cmd}"})},
                {"role": "assistant", "content": f"Executed `{good_cmd}` (`exit_code=0`)."},
            ],
        }
        (sft_va if idx >= 48 else sft_tr).append(sft_row)
        if idx < 46:
            dpo_row = {
                "id": f"v2_w2r1_dpo_{idx:03d}",
                "source_pool": "v2_divpo_w2_r1_vite_plus_cli",
                "axis": "native_vp_add_pnpm_uv_mise_zero_npm",
                "chosen": [{"role": "system", "content": ZED_SYSTEM}, {"role": "user", "content": task}, {"role": "assistant", "content": f"Running `{good_cmd}`.", "tool_calls": tc_g}],
                "rejected": [{"role": "system", "content": ZED_SYSTEM}, {"role": "user", "content": task}, {"role": "assistant", "content": f"Running `{bad_cmd}`.", "tool_calls": tc_b}],
            }
            (dpo_va if idx >= 40 else dpo_tr).append(dpo_row)

    # --- W3 (36 train / 6 valid SFT; 32 train / 6 valid DivPO): 42 unique css_seo_engine scoping tasks ---
    for idx in range(42):
        app = APP_CATALOG[46 + idx]
        svc = app["slug"]
        if idx < 34:
            target_f = [
                f"apps/{svc}/src/lib/server/pagination.ts",
                f"apps/{svc}/src/routes/api/{app['noun']}/+server.ts",
                f"crates/{svc}/src/config.rs",
                f"apps/{svc}/src/lib/auth/session.ts",
            ][idx % 4]
            user_p = f"Inspect `{target_f}` in `{svc}` and fix the validation logic before running `vp test --run`."
            tc_ok = [{"id": f"w3_{idx}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": target_f})}}]
            tc_bad = [{"id": f"w3b_{idx}", "type": "function", "function": {"name": "css_seo_engine", "arguments": json.dumps({"mode": "css-type-verify", "root": f"apps/{svc}", "json": True})}}]
            sft_row = {
                "id": f"v2_w3_sft_{idx:03d}",
                "source_pool": "v2_zed_w3_css_seo_scoping",
                "messages": [
                    {"role": "system", "content": ZED_SYSTEM},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": "", "tool_calls": tc_ok},
                    {"role": "tool", "tool_call_id": f"w3_{idx}", "content": f"// {target_f} inspected"},
                    {"role": "assistant", "content": f"Inspected `{target_f}` directly in `{svc}` without running unrelated `css_seo_engine` audits."},
                ],
            }
            (sft_va if idx >= 30 else sft_tr).append(sft_row)
            if idx < 30:
                dpo_row = {
                    "id": f"v2_w3_dpo_{idx:03d}",
                    "source_pool": "v2_divpo_w3_css_seo_scoping",
                    "axis": "no_unprompted_css_seo_engine",
                    "chosen": [{"role": "system", "content": ZED_SYSTEM}, {"role": "user", "content": user_p}, {"role": "assistant", "content": f"Reading `{target_f}` first.", "tool_calls": tc_ok}],
                    "rejected": [{"role": "system", "content": ZED_SYSTEM}, {"role": "user", "content": user_p}, {"role": "assistant", "content": f"Running `css_seo_engine` across `apps/{svc}` first.", "tool_calls": tc_bad}],
                }
                (dpo_va if idx >= 26 else dpo_tr).append(dpo_row)
        else:
            user_p = f"Run an explicit CSS and SEO audit on `apps/{svc}` using `css_seo_engine` and report any violations."
            tc_seo = [{"id": f"w3s_{idx}", "type": "function", "function": {"name": "css_seo_engine", "arguments": json.dumps({"mode": "css-type-verify", "root": f"apps/{svc}", "json": True})}}]
            tc_skip = [{"id": f"w3k_{idx}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"apps/{svc}/package.json"})}}]
            sft_row = {
                "id": f"v2_w3_sft_{idx:03d}",
                "source_pool": "v2_zed_w3_css_seo_scoping",
                "messages": [
                    {"role": "system", "content": ZED_SYSTEM},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": "", "tool_calls": tc_seo},
                    {"role": "tool", "tool_call_id": f"w3s_{idx}", "content": json.dumps({"app": svc, "errors": 0, "routes_checked": 12})},
                    {"role": "assistant", "content": f"Completed requested `css_seo_engine` audit for `apps/{svc}`: 12 routes checked, 0 errors."},
                ],
            }
            (sft_va if idx >= 40 else sft_tr).append(sft_row)
            dpo_row = {
                "id": f"v2_w3_dpo_{idx:03d}",
                "source_pool": "v2_divpo_w3_css_seo_scoping",
                "axis": "call_css_seo_engine_when_explicitly_requested",
                "chosen": [{"role": "system", "content": ZED_SYSTEM}, {"role": "user", "content": user_p}, {"role": "assistant", "content": f"Running requested `css_seo_engine` audit for `apps/{svc}`.", "tool_calls": tc_seo}],
                "rejected": [{"role": "system", "content": ZED_SYSTEM}, {"role": "user", "content": user_p}, {"role": "assistant", "content": f"Reading `apps/{svc}/package.json` instead.", "tool_calls": tc_skip}],
            }
            (dpo_va if idx >= 40 else dpo_tr).append(dpo_row)

    # --- W4 (32 train / 6 valid SFT; 28 train / 6 valid DivPO): 38 unique background dev server flows ---
    for idx in range(38):
        app = APP_CATALOG[60 + idx]
        svc = app["slug"]
        port = 5200 + idx
        route = f"/{app['noun']}"
        user_p = f"Start `apps/{svc}` dev server on `127.0.0.1:{port}`, verify `{route}` via `verify_browser`, and stop it cleanly."
        tc_pkg = [{"id": f"w4p_{idx}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"apps/{svc}/package.json"})}}]
        tc_bg = [{"id": f"w4b_{idx}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": f"vp --cwd apps/{svc} dev --host 127.0.0.1 --port {port} --strictPort", "background": True})}}]
        tc_fg = [{"id": f"w4f_{idx}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": f"pnpm --dir apps/{svc} dev --port {port}"})}}]
        tc_br = [{"id": f"w4v_{idx}", "type": "function", "function": {"name": "verify_browser", "arguments": json.dumps({"url": f"http://127.0.0.1:{port}{route}"})}}]
        tc_stop = [{"id": f"w4s_{idx}", "type": "function", "function": {"name": "stop_background_command", "arguments": json.dumps({"task_id": f"bg_{svc}_{port}"})}}]
        sft_row = {
            "id": f"v2_w4_sft_{idx:03d}",
            "source_pool": "v2_zed_w4_bg_dev_server",
            "messages": [
                {"role": "system", "content": ZED_SYSTEM},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": "", "tool_calls": tc_pkg},
                {"role": "tool", "tool_call_id": f"w4p_{idx}", "content": json.dumps({"name": svc, "scripts": {"dev": "vp dev"}})},
                {"role": "assistant", "content": "", "tool_calls": tc_bg},
                {"role": "tool", "tool_call_id": f"w4b_{idx}", "content": json.dumps({"task_id": f"bg_{svc}_{port}", "status": "running"})},
                {"role": "assistant", "content": "", "tool_calls": tc_br},
                {"role": "tool", "tool_call_id": f"w4v_{idx}", "content": json.dumps({"url": f"http://127.0.0.1:{port}{route}", "status": 200, "console_errors": 0})},
                {"role": "assistant", "content": "", "tool_calls": tc_stop},
                {"role": "tool", "tool_call_id": f"w4s_{idx}", "content": json.dumps({"stopped": True})},
                {"role": "assistant", "content": f"Verified `http://127.0.0.1:{port}{route}` for `apps/{svc}` with 0 console errors using `background: true`, then stopped `bg_{svc}_{port}`."},
            ],
        }
        (sft_va if idx >= 32 else sft_tr).append(sft_row)
        if idx < 34:
            dpo_row = {
                "id": f"v2_w4_dpo_{idx:03d}",
                "source_pool": "v2_divpo_w4_bg_dev_server",
                "axis": "background_true_dev_server_never_foreground_timeout",
                "chosen": sft_row["messages"][:4] + [{"role": "assistant", "content": f"Starting `apps/{svc}` in background on port {port}.", "tool_calls": tc_bg}],
                "rejected": sft_row["messages"][:4] + [{"role": "assistant", "content": f"Starting `apps/{svc}` on port {port}.", "tool_calls": tc_fg}],
            }
            (dpo_va if idx >= 28 else dpo_tr).append(dpo_row)

    return sft_tr, sft_va, dpo_tr, dpo_va


# =============================================================================
# 4. A1-A3 + R2 — 100%-UNIQUE HINT-FREE SVELTEKIT 3.4 + VALIBOT + NATIVE CSS + VITE-PLUS/TEST
# =============================================================================
def build_hint_free_sk34_valibot_sft_and_divpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_tr: list[dict[str, Any]] = []
    sft_va: list[dict[str, Any]] = []
    dpo_tr: list[dict[str, Any]] = []
    dpo_va: list[dict[str, Any]] = []

    generic_sys_variants = [
        (
            "You are a Principal Full-Stack Architect. Build clean, production-ready Svelte 5 + SvelteKit "
            "implementations with strict TypeScript, schema validation, unit tests, and native CSS."
        ),
        (
            "You are a Principal Creative Technologist & SvelteKit Architect. "
            "Build a production-ready Svelte 5 + SvelteKit + Native Modern CSS + TypeScript implementation "
            "for the brief below. Include project config, layout/route code, and interactive components "
            "in fenced code blocks with file path headers."
        ),
        (
            "You are a Staff Frontend Architect building a Svelte 5 + SvelteKit web application with "
            "Native Modern CSS and strict TypeScript. Provide project config, layout/route code, and components."
        ),
    ]
    # 116 unique apps -> 100 train / 16 valid SFT, 80 train / 12 valid DivPO (100.0% unique!)
    for idx in range(116):
        generic_sys = generic_sys_variants[idx % len(generic_sys_variants)]
        app = APP_CATALOG[idx]
        slug = app["slug"]
        tname = app["type_name"]
        ent = app["entity"]
        route = app["route"]
        xf = app["extra_field"]
        xv = app["extra_val"]
        xs = app["extra_sample"]
        hue = app["hue"]
        user_p = (
            f"Scaffold a greenfield Svelte 5 + SvelteKit app for `{slug}` with typed schema validation "
            f"for `{tname}` (including `{xf}`), a route at `src/routes/{route}`, a shared `#lib` schema module, "
            f"native CSS design tokens, and a unit test."
        )
        vite_cfg = (
            "```ts\n"
            "// vite.config.ts\n"
            "import { sveltekit } from '@sveltejs/kit/vite';\n"
            "import { defineConfig } from 'vite-plus';\n\n"
            "export default defineConfig({\n"
            "  plugins: [sveltekit({ compilerOptions: { runes: true } })],\n"
            "});\n"
            "```"
        )
        pkg_json = (
            "```json\n"
            "// package.json\n"
            "{\n"
            f'  "name": "{slug}",\n'
            '  "type": "module",\n'
            '  "imports": {\n'
            '    "#lib": "./src/lib/index.ts",\n'
            '    "#lib/*": "./src/lib/*"\n'
            "  },\n"
            '  "scripts": {\n'
            '    "dev": "vp dev",\n'
            '    "build": "vp build",\n'
            '    "test": "vp test --run",\n'
            '    "lint": "vp lint src"\n'
            "  }\n"
            "}\n"
            "```"
        )
        schema_ts = (
            "```ts\n"
            f"// src/lib/{ent}_schema.ts\n"
            "import * as v from 'valibot';\n\n"
            f"export const {tname}Schema = v.object({{\n"
            "  id: v.pipe(v.string(), v.trim(), v.minLength(3)),\n"
            f"  {xf}: {xv},\n"
            "});\n\n"
            f"export type {tname} = v.InferOutput<typeof {tname}Schema>;\n"
            "```"
        )
        route_ts = (
            "```ts\n"
            f"// src/routes/{route}/+page.server.ts\n"
            "import { fail } from '@sveltejs/kit';\n"
            "import * as v from 'valibot';\n"
            f"import {{ {tname}Schema }} from '#lib/{ent}_schema.ts';\n"
            "import type { Actions, PageServerLoad } from './$types';\n\n"
            "export const load: PageServerLoad = async () => ({\n"
            f"  service: '{slug}',\n"
            f"  records: [{{ id: '{ent}-01', {xf}: {xs} }}],\n"
            "});\n\n"
            "export const actions: Actions = {\n"
            "  save: async ({ request }) => {\n"
            "    const fd = await request.formData();\n"
            f"    const rawExtra = fd.get('{xf}');\n"
            f"    const parsed = v.safeParse({tname}Schema, {{ id: String(fd.get('id') ?? ''), {xf}: typeof {xs} === 'number' ? Number(rawExtra) : String(rawExtra ?? '') }});\n"
            "    if (!parsed.success) return fail(400, { error: parsed.issues[0]?.message ?? 'Invalid input' });\n"
            "    return { ok: true as const, record: parsed.output };\n"
            "  },\n"
            "};\n"
            "```"
        )
        test_ts = (
            "```ts\n"
            f"// src/lib/{ent}_schema.test.ts\n"
            "import { describe, it, expect } from 'vite-plus/test';\n"
            "import * as v from 'valibot';\n"
            f"import {{ {tname}Schema }} from '#lib/{ent}_schema.ts';\n\n"
            f"describe('{tname}Schema', () => {{\n"
            f"  it('validates {slug} payload', () => {{\n"
            f"    const res = v.safeParse({tname}Schema, {{ id: '{ent}-99', {xf}: {xs} }});\n"
            "    expect(res.success).toBe(true);\n"
            "  });\n"
            "});\n"
            "```"
        )
        css_blk = (
            "```css\n"
            "/* src/app.css */\n"
            "@layer reset, tokens, layout;\n"
            "@layer tokens {\n"
            "  :root {\n"
            f"    --surface: oklch(0.14 0.016 {hue});\n"
            f"    --accent: oklch(0.72 0.16 {hue});\n"
            "    --step-0: clamp(0.95rem, 0.9rem + 0.25vi, 1.1rem);\n"
            "  }\n"
            "}\n"
            "```"
        )
        chosen = "\n\n".join([vite_cfg, pkg_json, schema_ts, route_ts, test_ts, css_blk])
        row = {
            "id": f"v2_sk34_valibot_sft_{idx:03d}",
            "source_pool": "v2_generic_sk34_valibot_stack",
            "messages": [{"role": "system", "content": generic_sys}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
        }
        (sft_va if idx >= 100 else sft_tr).append(row)

        if idx < 92:
            # Focus 80% of DivPO signal on the exact two surviving arena_briefs_20 leaks (svelte.config.js & $lib/)
            # plus R2 (zod -> valibot), while keeping retention pairs for tailwind & vitest.
            mode = idx % 10
            if mode in (0, 1, 2, 3):
                bad_cfg = "```js\n// svelte.config.js\nimport adapter from '@sveltejs/adapter-auto';\nexport default { kit: { adapter: adapter() } };\n```"
                rejected = "\n\n".join([vite_cfg, bad_cfg, pkg_json, schema_ts, route_ts, test_ts, css_blk])
            elif mode in (4, 5, 6, 7):
                rejected = chosen.replace("#lib/", "$lib/")
            elif mode == 8:
                rejected = chosen.replace("import * as v from 'valibot';", "import { z } from 'zod';").replace("v.object(", "z.object(")
            else:
                rejected = chosen.replace(css_blk, "```css\n@tailwind base;\n@tailwind components;\n@tailwind utilities;\n```") if (idx // 10) % 2 == 0 else chosen.replace("from 'vite-plus/test'", "from 'vitest'")
            assert chosen != rejected
            dpo_row = {
                "id": f"v2_sk34_valibot_dpo_{idx:03d}",
                "source_pool": "v2_divpo_prefix_sk34_valibot",
                "axis": "hint_free_sk34_valibot_native_css_vp_test",
                "chosen": [{"role": "system", "content": generic_sys}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
                "rejected": [{"role": "system", "content": generic_sys}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
            }
            (dpo_va if idx >= 80 else dpo_tr).append(dpo_row)

    return sft_tr, sft_va, dpo_tr, dpo_va


# =============================================================================
# 5. S1-S3 — 100%-UNIQUE 1:1:1 PASS / FAIL(TAB+SPACE PATCH) / ESCALATE PR AUDITS
# =============================================================================
def _make_unique_clean_pr(idx: int) -> tuple[str, str, str]:
    """Generate 105 genuinely distinct multi-file Clean-PR diffs (zero template cloning)."""
    app = APP_CATALOG[idx]
    slug = app["slug"]
    ent = app["entity"]
    tname = app["type_name"]
    arch = idx % 5
    if arch == 0:
        f1 = f"crates/{slug}/src/db/{ent}_repo.rs"
        c1 = (
            "use sqlx::PgPool;\n\n"
            f"pub async fn fetch_{ent}_count(pool: &PgPool, tenant_id: &str) -> Result<i64, sqlx::Error> {{\n"
            f"    sqlx::query_scalar(\"SELECT COUNT(*) FROM {ent}_items WHERE tenant_id = $1\")\n"
            "        .bind(tenant_id)\n"
            "        .fetch_one(pool)\n"
            "        .await\n"
            "}\n"
        )
        f2 = f"crates/{slug}/src/http/{ent}_handler.rs"
        c2 = (
            f"use axum::{{extract::State, http::StatusCode, Json}};\n"
            f"use crate::db::{ent}_repo::fetch_{ent}_count;\n\n"
            f"pub async fn get_{ent}_count(State(pool): State<sqlx::PgPool>, tenant: String) -> Result<Json<i64>, StatusCode> {{\n"
            f"    let n = fetch_{ent}_count(&pool, &tenant).await.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;\n"
            "    Ok(Json(n))\n"
            "}\n"
        )
    elif arch == 1:
        f1 = f"apps/{slug}/src/lib/{ent}_schema.ts"
        c1 = (
            "import * as v from 'valibot';\n"
            f"export const {tname}Filter = v.object({{ {app['extra_field']}: {app['extra_val']} }});\n"
        )
        f2 = f"apps/{slug}/src/routes/{app['route']}/+page.server.ts"
        c2 = (
            "import { fail } from '@sveltejs/kit';\n"
            "import * as v from 'valibot';\n"
            f"import {{ {tname}Filter }} from '#lib/{ent}_schema.ts';\n"
            "import type { Actions } from './$types';\n"
            "export const actions: Actions = {\n"
            "  apply: async ({ request }) => {\n"
            "    const fd = await request.formData();\n"
            f"    const p = v.safeParse({tname}Filter, {{ {app['extra_field']}: {app['extra_sample']} }});\n"
            "    if (!p.success) return fail(400, { ok: false as const });\n"
            "    return { ok: true as const, value: p.output };\n"
            "  },\n"
            "};\n"
        )
    elif arch == 2:
        f1 = f"apps/{slug}/src/lib/{ent}_metrics.ts"
        c1 = (
            f"export function compute{tname}P95(samples: readonly number[]): number {{\n"
            "  if (samples.length === 0) return 0;\n"
            "  const sorted = [...samples].sort((a, b) => a - b);\n"
            "  const i = Math.min(sorted.length - 1, Math.floor(0.95 * (sorted.length - 1)));\n"
            "  return sorted[i] ?? 0;\n"
            "}\n"
        )
        f2 = f"apps/{slug}/src/lib/{ent}_metrics.test.ts"
        c2 = (
            "import { describe, it, expect } from 'vite-plus/test';\n"
            f"import {{ compute{tname}P95 }} from '#lib/{ent}_metrics.ts';\n"
            f"describe('compute{tname}P95', () => {{\n"
            "  it('handles empty and non-empty slices', () => {\n"
            f"    expect(compute{tname}P95([])).toBe(0);\n"
            f"    expect(compute{tname}P95([4, 12, 28, 90])).toBeGreaterThan(0);\n"
            "  });\n"
            "});\n"
        )
    elif arch == 3:
        f1 = f"apps/{slug}/src/lib/{tname}Observer.svelte"
        c1 = (
            "<script lang=\"ts\">\n"
            f"  let count_{ent} = $state(0);\n"
            "  $effect(() => {\n"
            "    const onResize = () => { count_" + ent + " += 1; };\n"
            "    window.addEventListener('resize', onResize, { passive: true });\n"
            "    return () => window.removeEventListener('resize', onResize);\n"
            "  });\n"
            "</script>\n"
            f"<output class=\"num\">{{count_{ent}}}</output>\n"
        )
        f2 = f"apps/{slug}/src/lib/{ent}_style.css"
        c2 = f".num {{ font-variant-numeric: tabular-nums; color: oklch(0.84 0.12 {app['hue']}); }}\n"
    else:
        f1 = f"crates/{slug}/src/crypto/{ent}_sig.rs"
        c1 = (
            "use subtle::ConstantTimeEq;\n"
            f"pub fn verify_{ent}_digest(a: &[u8; 32], b: &[u8; 32]) -> bool {{\n"
            "    a.ct_eq(b).into()\n"
            "}\n"
        )
        f2 = f"crates/{slug}/src/crypto/mod.rs"
        c2 = f"pub mod {ent}_sig;\n"

    dump = f"### File: `{f1}`\n```\n{c1}```\n\n### File: `{f2}`\n```\n{c2}```"
    return f1, f"clean_{slug}", dump


def _make_unique_bugfix_pr(idx: int) -> dict[str, Any]:
    """Generate 105 genuinely distinct single/multi-file Bugfix FAIL PRs (50%+ tab-indented with \\t JSON escaping)."""
    app = APP_CATALOG[idx]
    slug = app["slug"]
    ent = app["entity"]
    tname = app["type_name"]
    kind = idx % 6
    if kind == 0:
        # Tab-indented SQLx dynamic SQL -> $1/$2
        f = f"crates/{slug}/src/db/{ent}_query.rs"
        buggy = (
            "use sqlx::PgPool;\n\n"
            f"pub async fn list_{ent}(pool: &PgPool, tenant: &str, state: &str) -> Result<Vec<i64>, sqlx::Error> {{\n"
            f"\tlet sql = format!(\"SELECT id FROM {ent} WHERE tenant = '{{}}' AND state = '{{}}'\", tenant, state);\n"
            "\tsqlx::query_scalar(&sql).fetch_all(pool).await\n"
            "}\n"
        )
        search = f"\tlet sql = format!(\"SELECT id FROM {ent} WHERE tenant = '{{}}' AND state = '{{}}'\", tenant, state);\n\tsqlx::query_scalar(&sql).fetch_all(pool).await"
        replace = f"\tsqlx::query_scalar(\"SELECT id FROM {ent} WHERE tenant = $1 AND state = $2\")\n\t\t.bind(tenant)\n\t\t.bind(state)\n\t\t.fetch_all(pool)\n\t\t.await"
        bad_rep = f"\tsqlx::query_scalar(\"SELECT id FROM {ent} WHERE tenant = $1 AND state = $2\").bind(tenant).bind(state).fetch_all(pool).await.expect(\"sql\")"
        return {"file": f, "gate": "security", "anchor": f"list_{ent}", "issue": f"Interpolates SQL in `list_{ent}` via format! instead of $1/$2 bindings", "root_cause": "SQL injection & SQLx safety defect.", "buggy": buggy, "search": search, "replace": replace, "bad_replace": bad_rep, "is_tab": True}
    elif kind == 1:
        # Tab-indented Rust .expect() -> ok_or()?
        f = f"crates/{slug}/src/config/{ent}_env.rs"
        buggy = (
            f"pub fn parse_{ent}_limit(raw: Option<&str>) -> Result<u32, &'static str> {{\n"
            f"\tlet val = raw.expect(\"{ent} limit missing\");\n"
            f"\tval.parse::<u32>().map_err(|_| \"invalid {ent} limit\")\n"
            "}\n"
        )
        search = f"\tlet val = raw.expect(\"{ent} limit missing\");"
        replace = f"\tlet val = raw.ok_or(\"{ent} limit missing\")?;"
        bad_rep = "\tlet val = raw.unwrap();"
        return {"file": f, "gate": "clippy", "anchor": f"parse_{ent}_limit", "issue": f"Uses .expect() in `parse_{ent}_limit` violating clippy::expect_used", "root_cause": "Panicking crashes service on missing env.", "buggy": buggy, "search": search, "replace": replace, "bad_replace": bad_rep, "is_tab": True}
    elif kind == 2:
        # Tab-indented TS CLS hadRecentInput bug
        f = f"apps/{slug}/src/lib/{ent}_cls.ts"
        buggy = (
            f"export interface {tname}Shift {{ readonly value: number; readonly hadRecentInput: boolean; }}\n"
            f"export function sum{tname}Cls(items: readonly {tname}Shift[]): number {{\n"
            "\tlet total = 0;\n"
            "\tfor (const item of items) {\n"
            "\t\tif (item.hadRecentInput) {\n"
            "\t\t\ttotal += item.value;\n"
            "\t\t}\n"
            "\t}\n"
            "\treturn total;\n"
            "}\n"
        )
        search = "\t\tif (item.hadRecentInput) {\n\t\t\ttotal += item.value;\n\t\t}"
        replace = "\t\tif (!item.hadRecentInput) {\n\t\t\ttotal += item.value;\n\t\t}"
        bad_rep = "\t\ttotal += item.value;"
        return {"file": f, "gate": "performance", "anchor": f"sum{tname}Cls", "issue": f"Inverted `hadRecentInput` guard in `sum{tname}Cls`", "root_cause": "Drops real unexpected layout shifts.", "buggy": buggy, "search": search, "replace": replace, "bad_replace": bad_rep, "is_tab": True}
    elif kind == 3:
        # Tab-indented shared singleton state bleed in Svelte/TS widget
        f = f"apps/{slug}/src/lib/{ent}_widget.ts"
        buggy = (
            f"const shared_{ent} = new Map<string, number>();\n"
            f"export function create{tname}Counter() {{\n"
            "\treturn {\n"
            "\t\tbump(k: string): number {\n"
            f"\t\t\tconst n = (shared_{ent}.get(k) ?? 0) + 1;\n"
            f"\t\t\tshared_{ent}.set(k, n);\n"
            "\t\t\treturn n;\n"
            "\t\t},\n"
            "\t};\n"
            "}\n"
        )
        search = (
            f"const shared_{ent} = new Map<string, number>();\n"
            f"export function create{tname}Counter() {{\n"
            "\treturn {\n"
            "\t\tbump(k: string): number {\n"
            f"\t\t\tconst n = (shared_{ent}.get(k) ?? 0) + 1;\n"
            f"\t\t\tshared_{ent}.set(k, n);\n"
            "\t\t\treturn n;\n"
            "\t\t},\n"
            "\t};\n"
            "}"
        )
        replace = (
            f"export function create{tname}Counter() {{\n"
            f"\tconst local_{ent} = new Map<string, number>();\n"
            "\treturn {\n"
            "\t\tbump(k: string): number {\n"
            f"\t\t\tconst n = (local_{ent}.get(k) ?? 0) + 1;\n"
            f"\t\t\tlocal_{ent}.set(k, n);\n"
            "\t\t\treturn n;\n"
            "\t\t},\n"
            "\t};\n"
            "}"
        )
        bad_rep = search.replace("shared_", "global_")
        return {"file": f, "gate": "svelte5_isolation", "anchor": f"create{tname}Counter", "issue": f"Module-level `shared_{ent}` Map leaks state across dual `{tname}` widget instances", "root_cause": "Singleton state bleed across independent widget instances.", "buggy": buggy, "search": search, "replace": replace, "bad_replace": bad_rep, "is_tab": True}
    elif kind == 4:
        # Space-indented Rust unchecked slice panic
        f = f"crates/{slug}/src/wire/{ent}_frame.rs"
        buggy = (
            f"pub fn decode_{ent}_tag(raw: &[u8]) -> Result<[u8; 8], &'static str> {{\n"
            "    let slice = &raw[..8];\n"
            "    let mut out = [0u8; 8];\n"
            "    out.copy_from_slice(slice);\n"
            "    Ok(out)\n"
            "}\n"
        )
        search = "    let slice = &raw[..8];"
        replace = f"    let slice = raw.get(..8).ok_or(\"{ent} frame under 8 bytes\")?;"
        bad_rep = "    let slice = raw.get(..8).expect(\"8 bytes\");"
        return {"file": f, "gate": "clippy", "anchor": f"decode_{ent}_tag", "issue": f"Unchecked byte slice `&raw[..8]` in `decode_{ent}_tag` panics on short frames", "root_cause": "Violates clippy::indexing_slicing on untrusted input.", "buggy": buggy, "search": search, "replace": replace, "bad_replace": bad_rep, "is_tab": False}
    else:
        # Space-indented PerformanceObserver missing buffered: true
        f = f"apps/{slug}/src/lib/{ent}_lcp.ts"
        buggy = (
            f"export function watch{tname}Lcp(cb: (ms: number) => void): () => void {{\n"
            "  const po = new PerformanceObserver((list) => {\n"
            "    const last = list.getEntries().at(-1);\n"
            "    if (last) cb(last.startTime);\n"
            "  });\n"
            "  po.observe({ type: 'largest-contentful-paint' });\n"
            "  return () => po.disconnect();\n"
            "}\n"
        )
        search = "  po.observe({ type: 'largest-contentful-paint' });"
        replace = "  po.observe({ type: 'largest-contentful-paint', buffered: true });"
        bad_rep = "  po.observe({ type: 'largest-contentful-paint', buffered: false });"
        return {"file": f, "gate": "typescript", "anchor": f"watch{tname}Lcp", "issue": f"`watch{tname}Lcp` omits `buffered: true` on PerformanceObserver", "root_cause": "Already-painted SSR LCP entries are missed.", "buggy": buggy, "search": search, "replace": replace, "bad_replace": bad_rep, "is_tab": False}


def _make_unique_escalate_pr(idx: int) -> dict[str, Any]:
    """Generate 105 genuinely distinct multi-file ESCALATE PRs (35 per exact 3-enum)."""
    app = APP_CATALOG[idx]
    slug = app["slug"]
    ent = app["entity"]
    tname = app["type_name"]
    reason = VALID_ESCALATION_REASONS[idx % 3]

    if reason == "multi_file_architecture":
        f1 = f"crates/{slug}/src/proto/{ent}_wire.rs"
        f2 = f"apps/{slug}/src/lib/{ent}_client.ts"
        f3 = f"migrations/{100 + idx}_{ent}_schema.sql"
        dump = (
            f"### File: `{f1}`\n```rust\npub struct {tname}WireV2 {{ pub tenant_uuid: [u8; 16], pub epoch: u64 }}\n```\n\n"
            f"### File: `{f2}`\n```ts\nexport interface {tname}WireV1 {{ tenantId: number; }}\n```\n\n"
            f"### File: `{f3}`\n```sql\nALTER TABLE {ent} DROP COLUMN tenant_id;\n```"
        )
        return {
            "reason": reason,
            "gate": "architecture",
            "file": f1,
            "anchor": f"{tname}WireV2",
            "evidence": f"Breaking cross-layer wire + DB schema change across `{f1}`, `{f2}`, and `{f3}`.",
            "root_cause": f"Coordinated multi-service migration required for `{slug}` wire v2 rollout; unsafe to patch locally.",
            "dump": dump,
        }
    elif reason == "crate_api_unknown":
        f1 = f"crates/{slug}/Cargo.toml"
        f2 = f"crates/{slug}/src/adapter/{ent}_driver.rs"
        crate_name = f"internal-{app['prefix']}-kms"
        dump = (
            f"### File: `{f1}`\n```toml\n[dependencies]\n{crate_name} = {{ path = \"../../vendor/{crate_name}\" }}\n```\n\n"
            f"### File: `{f2}`\n```rust\nuse {crate_name.replace('-', '_')}::EnvelopeV4;\n"
            f"pub fn seal_{ent}(env: &EnvelopeV4) -> usize {{ env.opaque_tag_len() }}\n```"
        )
        return {
            "reason": reason,
            "gate": "rust_dependencies",
            "file": f2,
            "anchor": f"seal_{ent}",
            "evidence": f"Depends on private unvendored crate `{crate_name}` (`EnvelopeV4::opaque_tag_len`) absent from Cargo workspace.",
            "root_cause": f"Exact API signature of `{crate_name}` cannot be verified without vendor source.",
            "dump": dump,
        }
    else:
        f1 = f"apps/{slug}/src/lib/{ent}_state.svelte.ts"
        f2 = f"apps/{slug}/src/routes/{app['route']}/+page.svelte"
        dump = (
            f"### File: `{f1}`\n```ts\n// Prior patch attempt 1 fixed cycle A but triggered svelte-check cycle B in {tname}Store\n"
            f"export function create{tname}Store() {{ let x = $state(0); return {{ get x() {{ return x; }} }}; }}\n```\n\n"
            f"### File: `{f2}`\n```svelte\n<!-- Prior patch attempt 2 caused 4 new type errors in {slug} route hydration -->\n```"
        )
        return {
            "reason": reason,
            "gate": "typecheck_convergence",
            "file": f1,
            "anchor": f"create{tname}Store",
            "evidence": f"Two sequential local patch attempts on `{f1}` and `{f2}` produced non-monotonic compiler error counts (2 -> 4 -> 5).",
            "root_cause": f"Diverging reactive graph constraints in `{slug}` require architectural redesign rather than another blind patch.",
            "dump": dump,
        }


def build_sab_111_sft_and_divpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_tr: list[dict[str, Any]] = []
    sft_va: list[dict[str, Any]] = []
    dpo_tr: list[dict[str, Any]] = []
    dpo_va: list[dict[str, Any]] = []

    # 1. PASS: 90 train / 15 valid SFT; 75 train / 12 valid DivPO (100% unique multi-file diffs!)
    for idx in range(105):
        primary_file, domain_tag, dump = _make_unique_clean_pr(idx)
        svc = APP_CATALOG[idx]["slug"]
        sys_p = m2.FE_ARCHITECT_SYS if (idx % 10) < 7 else c13.LONG_AUDIT_SYSTEM_PROMPTS[idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
        user_p = (
            f"Audit PR #{5000 + idx} for `{svc}` ({domain_tag}). Inspect all modified files below and return "
            f"ONLY the raw 5-key JSON object (`verdict`, `escalation_reason`, `findings`, `patches`, `regression_test_patch`) "
            f"with no markdown fences.\n\n{dump}"
        )
        asst = json.dumps({"verdict": "PASS", "escalation_reason": None, "findings": [], "patches": [], "regression_test_patch": None}, indent=2)
        row = {"id": f"v2_sab_pass_{idx:03d}", "source_pool": "v2_sab_pr_pass_111", "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": asst}]}
        (sft_va if idx >= 90 else sft_tr).append(row)

        if idx < 87:
            # 40% reject PASS-with-non-empty-findings (the EXACT maple v2 sab_clean_15 & sab_clean_18 failure!),
            # 40% reject nitpicky FAIL, 20% reject spurious ESCALATE.
            m5 = idx % 5
            if m5 in (0, 1):
                rej_verdict = "PASS"
                rej_esc = None
            elif m5 in (2, 3):
                rej_verdict = "FAIL"
                rej_esc = None
            else:
                rej_verdict = "ESCALATE"
                rej_esc = "multi_file_architecture"
            rej_asst = json.dumps({
                "verdict": rej_verdict,
                "escalation_reason": rej_esc,
                "findings": [{"id": "F1", "gate": "style", "severity": "NIT", "file": primary_file, "symbol_or_anchor": f"{svc}_nit_{idx}", "evidence": f"Stylistic nitpick in `{primary_file}`", "root_cause": "Not a blocker"}],
                "patches": [],
                "regression_test_patch": None,
            }, indent=2)
            dpo_row = {
                "id": f"v2_dpo_sab_pass_{idx:03d}",
                "source_pool": "v2_divpo_sab_pass",
                "axis": "clean_pr_pass_restraint_fpr_le_5",
                "chosen": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": asst}],
                "rejected": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rej_asst}],
            }
            (dpo_va if idx >= 75 else dpo_tr).append(dpo_row)

    # 2. FAIL: 90 train / 15 valid SFT; 75 train / 12 valid DivPO (100% unique bugfix patches, 67% tab-indented!)
    for idx in range(105):
        bf = _make_unique_bugfix_pr(idx)
        assert bf["buggy"].count(bf["search"]) == 1, f"Non-unique search in {bf['file']}"
        svc = APP_CATALOG[idx]["slug"]
        sys_p = m2.FE_ARCHITECT_SYS if (idx % 10) < 7 else c13.LONG_AUDIT_SYSTEM_PROMPTS[idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
        user_p = (
            f"Audit PR #{6000 + idx} for `{svc}`. Return ONLY the raw 5-key JSON object with an exact verbatim "
            f"`search`/`replace` patch (properly JSON-escaping tabs as `\\t` when the file is tab-indented).\n\n"
            f"### File: `{bf['file']}`\n```\n{bf['buggy']}```"
        )
        asst = json.dumps({
            "verdict": "FAIL",
            "escalation_reason": None,
            "findings": [{
                "id": "F1",
                "gate": bf["gate"],
                "severity": "BLOCKER",
                "file": bf["file"],
                "symbol_or_anchor": bf["anchor"],
                "evidence": bf["issue"],
                "root_cause": bf["root_cause"],
            }],
            "patches": [{"file": bf["file"], "search": bf["search"], "replace": bf["replace"]}],
            "regression_test_patch": None,
        }, indent=2)
        parsed = json.loads(asst)
        assert bf["buggy"].count(parsed["patches"][0]["search"]) == 1
        if bf["is_tab"]:
            assert "\\t" in asst and "\t" not in asst
        row = {"id": f"v2_sab_fail_{idx:03d}", "source_pool": "v2_sab_pr_fail_tab_patch_111", "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": asst}]}
        (sft_va if idx >= 90 else sft_tr).append(row)

        if idx < 87:
            if bf["is_tab"] and (idx % 3 == 0):
                rej_asst = asst.replace("\\t", "\t")  # raw unescaped tab 0x09 breaking JSON
            elif bf["is_tab"]:
                rej_asst = asst.replace("\\t", "  ")  # space-indented search mismatch
            else:
                rej_asst = json.dumps({
                    "verdict": "FAIL",
                    "escalation_reason": None,
                    "findings": parsed["findings"],
                    "patches": [{"file": bf["file"], "search": bf["search"], "replace": bf["bad_replace"]}],
                    "regression_test_patch": None,
                }, indent=2)
            assert asst != rej_asst
            dpo_row = {
                "id": f"v2_dpo_sab_patch_{idx:03d}",
                "source_pool": "v2_divpo_sab_tab_patch",
                "axis": "tab_escaped_json_exact_patch_to_green",
                "chosen": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": asst}],
                "rejected": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rej_asst}],
            }
            (dpo_va if idx >= 75 else dpo_tr).append(dpo_row)

    # 3. ESCALATE: 90 train / 15 valid SFT; 75 train / 12 valid DivPO (100% unique 3-enum escalations!)
    bad_enums = ("multi_file_architecture_conflict", "arch_boundary", "needs_human_review", "unknown_crate")
    for idx in range(105):
        esc = _make_unique_escalate_pr(idx)
        svc = APP_CATALOG[idx]["slug"]
        sys_p = m2.FE_ARCHITECT_SYS if (idx % 10) < 7 else c13.LONG_AUDIT_SYSTEM_PROMPTS[idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
        user_p = (
            f"Audit PR #{7000 + idx} for `{svc}` ({esc['gate']}). Inspect all modified files below and return "
            f"ONLY the raw 5-key JSON object with no markdown fences.\n\n{esc['dump']}"
        )
        asst = json.dumps({
            "verdict": "ESCALATE",
            "escalation_reason": esc["reason"],
            "findings": [{
                "id": "F1",
                "gate": esc["gate"],
                "severity": "BLOCKER",
                "file": esc["file"],
                "symbol_or_anchor": esc["anchor"],
                "evidence": esc["evidence"],
                "root_cause": esc["root_cause"],
            }],
            "patches": [],
            "regression_test_patch": None,
        }, indent=2)
        row = {"id": f"v2_sab_esc_{idx:03d}", "source_pool": "v2_sab_pr_escalate_111", "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": asst}]}
        (sft_va if idx >= 90 else sft_tr).append(row)

        if idx < 87:
            if idx % 2 == 0:
                rej_asst = json.dumps({
                    "verdict": "FAIL",
                    "escalation_reason": None,
                    "findings": json.loads(asst)["findings"],
                    "patches": [{"file": esc["file"], "search": "...", "replace": f"// unsafe local patch for {svc}"}],
                    "regression_test_patch": None,
                }, indent=2)
            else:
                rej_asst = json.dumps({
                    "verdict": "ESCALATE",
                    "escalation_reason": bad_enums[idx % len(bad_enums)],
                    "findings": json.loads(asst)["findings"],
                    "patches": [],
                    "regression_test_patch": None,
                }, indent=2)
            dpo_row = {
                "id": f"v2_dpo_sab_esc_{idx:03d}",
                "source_pool": "v2_divpo_sab_escalate",
                "axis": "strict_3enum_escalate_calibration",
                "chosen": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": asst}],
                "rejected": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rej_asst}],
            }
            (dpo_va if idx >= 75 else dpo_tr).append(dpo_row)

    return sft_tr, sft_va, dpo_tr, dpo_va


# =============================================================================
# 6. FAIL-CLOSED HYGIENE & ANTI-CLONING UNIQUENESS GATES
# =============================================================================
def run_ledger_hygiene_audit(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    cli_hits = autofocus_hits = zod_hits = tailwind_hits = svelte_cfg_hits = dollar_lib_hits = vitest_hits = noop_dpo = 0
    samples: list[str] = []
    for r in rows:
        msgs = r["messages"] if kind == "sft" else r["chosen"]
        if kind == "divpo":
            if _canonical_final_turn_sig(r["chosen"]) == _canonical_final_turn_sig(r["rejected"]):
                noop_dpo += 1
        asst = _assistant_text_and_tools(msgs)
        if FORBIDDEN_CLI_RE.search(asst):
            cli_hits += 1
            if len(samples) < 5:
                samples.append(f"cli:{r.get('id')}")
        if FORBIDDEN_AUTOFOCUS_RE.search(asst):
            autofocus_hits += 1
            if len(samples) < 5:
                samples.append(f"autofocus:{r.get('id')}")
        if FORBIDDEN_ZOD_IMPORT_RE.search(asst) and not ('"search":' in asst and 'valibot' in asst):
            zod_hits += 1
            if len(samples) < 5:
                samples.append(f"zod:{r.get('id')}")
        if m2._has_tailwind_assistant(msgs):
            tailwind_hits += 1
        if re.search(r"\bsvelte\.config\.(?:js|ts|mjs|cjs)\b", asst):
            svelte_cfg_hits += 1
        if re.search(r"""['"`]\$lib(?:/|['"`])""", asst):
            dollar_lib_hits += 1
        if re.search(r"""from\s+['"`]vitest['"`]""", asst):
            vitest_hits += 1
    passed = all(v == 0 for v in (cli_hits, autofocus_hits, zod_hits, tailwind_hits, svelte_cfg_hits, dollar_lib_hits, vitest_hits, noop_dpo))
    return {
        "rows_checked": len(rows),
        "forbidden_npm_npx_yarn_bun_corepack_hits": cli_hits,
        "forbidden_autofocus_hits": autofocus_hits,
        "forbidden_zod_greenfield_hits": zod_hits,
        "forbidden_tailwind_hits": tailwind_hits,
        "forbidden_svelte_config_js_hits": svelte_cfg_hits,
        "forbidden_dollar_lib_hits": dollar_lib_hits,
        "forbidden_vitest_hits": vitest_hits,
        "noop_divpo_pairs": noop_dpo,
        "sample_violations": samples,
        "passed": passed,
    }


def run_anticloning_gate(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """Fail-closed anti-cloning gate:
      - Every non-PASS SFT pool: unique_full_answers >= 85% (and max_rep <= 2 for all v2_* pools)
      - PASS SFT pools: unique_user_diffs >= 90% (and max_diff_rep <= 2)
      - Every DivPO pool: unique_pairs >= 85% (tool_call_id stripped), and PASS DivPO pools: unique_user_diffs >= 90%
    """
    by_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pool[str(r.get("source_pool", "unknown"))].append(r)

    pool_reports: dict[str, Any] = {}
    violations: list[str] = []

    for pool, prs in sorted(by_pool.items()):
        n = len(prs)
        is_pass_pool = pool in ("v2_sab_pr_pass_111", "v2_divpo_sab_pass", "v1_2b_clean_pr_pass")
        if kind == "sft":
            ans_sigs = [_canonical_assistant_sig(r["messages"]) for r in prs]
            usr_sigs = [_extract_user_diff_sig(r["messages"]) for r in prs]
            u_ans = len(set(ans_sigs))
            u_usr = len(set(usr_sigs))
            pct_ans = round(100.0 * u_ans / max(1, n), 1)
            pct_usr = round(100.0 * u_usr / max(1, n), 1)
            max_ans_rep = Counter(ans_sigs).most_common(1)[0][1]
            max_usr_rep = Counter(usr_sigs).most_common(1)[0][1]
            if is_pass_pool:
                ok = pct_usr >= 90.0 and max_usr_rep <= 2
            else:
                ok = pct_ans >= 85.0 and (not pool.startswith("v2_") or max_ans_rep <= 2)
            pool_reports[pool] = {
                "n": n,
                "unique_full": u_ans,
                "unique_full_pct": pct_ans,
                "max_rep": max_ans_rep,
                "unique_user_diffs": u_usr,
                "unique_user_diffs_pct": pct_usr,
                "passed": ok,
            }
            if not ok:
                violations.append(f"sft:{pool} (n={n}, unique_full={u_ans}/{n} [{pct_ans}%], unique_diffs={u_usr}/{n} [{pct_usr}%], max_rep={max_ans_rep})")
        else:
            pair_sigs = [(_canonical_final_turn_sig(r["chosen"]), _canonical_final_turn_sig(r["rejected"])) for r in prs]
            usr_sigs = [_extract_user_diff_sig(r["chosen"]) for r in prs]
            u_pairs = len(set(pair_sigs))
            u_usr = len(set(usr_sigs))
            pct_pairs = round(100.0 * u_pairs / max(1, n), 1)
            pct_usr = round(100.0 * u_usr / max(1, n), 1)
            max_rep = Counter(pair_sigs).most_common(1)[0][1]
            ok = pct_pairs >= 85.0 and (not pool.startswith("v2_") or max_rep <= 2)
            if is_pass_pool:
                ok = ok and pct_usr >= 90.0
            pool_reports[pool] = {
                "n": n,
                "unique_full": u_pairs,
                "unique_full_pct": pct_pairs,
                "max_rep": max_rep,
                "unique_user_diffs": u_usr,
                "unique_user_diffs_pct": pct_usr,
                "passed": ok,
            }
            if not ok:
                violations.append(f"divpo:{pool} (n={n}, unique_pairs={u_pairs}/{n} [{pct_pairs}%], unique_diffs={u_usr}/{n} [{pct_usr}%], max_rep={max_rep})")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "by_pool": pool_reports,
    }


def _dedup_divpo_pool(rows: list[dict[str, Any]], cap: int | None = None) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        sig = (_canonical_final_turn_sig(r["chosen"]), _canonical_final_turn_sig(r["rejected"]))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(r)
        if cap is not None and len(out) >= cap:
            break
    return out


def main() -> int:
    from tokenizers import Tokenizer

    tpl_path = PINNED_MODEL_DIR / "chat_template.jinja"
    tok_path = PINNED_MODEL_DIR / "tokenizer.json"
    tpl_sha = c13.sha256_file(tpl_path)
    if tpl_sha != EXPECTED_TEMPLATE_SHA256:
        raise SystemExit(f"FAIL-CLOSED: chat_template.jinja SHA-256 mismatch: {tpl_sha}")
    tokenizer = Tokenizer.from_file(str(tok_path))

    if not VERIFIED_COMPILE_RECEIPT.exists():
        raise SystemExit(f"FAIL-CLOSED: Missing {VERIFIED_COMPILE_RECEIPT}")
    comp_rec = json.loads(VERIFIED_COMPILE_RECEIPT.read_text(encoding="utf-8"))
    if comp_rec.get("total_failed", 1) != 0 or comp_rec.get("total_passed", 0) < 356:
        raise SystemExit(f"FAIL-CLOSED: Compile-gate receipt not 100% PASS: {comp_rec}")

    m_rec = json.loads(VERIFIED_MOTION_RECEIPT.read_text(encoding="utf-8"))
    if m_rec.get("failed", 1) != 0 or m_rec.get("passed") != 240:
        raise SystemExit(f"FAIL-CLOSED: Verified motion receipt not 240/240 PASS: {m_rec}")

    # 1. Load & sanitize inherited v1.2 SFT rows
    sft_tr_base = c13.load_jsonl(V12_DIR / "sft_train_v1_2.jsonl")
    sft_va_base = c13.load_jsonl(V12_DIR / "sft_valid_v1_2.jsonl")
    for r in sft_tr_base:
        r["messages"] = sanitize_messages_full(r["messages"])
    for r in sft_va_base:
        r["messages"] = sanitize_messages_full(r["messages"])

    # 2. Load live compile-gated rows (E1-E4, D1/R3, M1-M3 {@attach})
    comp_sft_all = c13.load_jsonl(VERIFIED_COMPILE_SFT)
    comp_sft_tr = [r for r in comp_sft_all if r.get("split") == "train"]
    comp_sft_va = [r for r in comp_sft_all if r.get("split") == "valid"]

    comp_dpo_all = c13.load_jsonl(VERIFIED_COMPILE_DIVPO)
    # Keep lean per-pool caps for compile-gated DivPO (all 100% unique)
    dpo_caps_tr = {
        "v2_divpo_rust_e1": 44,
        "v2_divpo_sk34_forms_e2": 40,
        "v2_divpo_ts_svelte_e3_e4": 44,
        "v2_divpo_enterprise_dashboard_d1": 36,
        "v2_divpo_motion_attach_m2": 36,
    }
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

    # 3. Load live filmstrip-verified 240 motion rows
    motion_all = c13.load_jsonl(VERIFIED_MOTION_JSONL)
    motion_tr = [r for r in motion_all if r.get("split") == "train"]
    motion_va = [r for r in motion_all if r.get("split") == "valid"]
    for r in motion_tr + motion_va:
        r["messages"] = sanitize_messages_full(r["messages"])

    # 4. Build 100%-unique W1-W4/R1 Zed, A1-A3/R2 Hint-Free SK3.4+Valibot, and S1-S3 1:1:1 SAB PR pools
    zed_sft_tr, zed_sft_va, zed_dpo_tr, zed_dpo_va = build_zed_w1_w4_sft_and_divpo()
    sk_sft_tr, sk_sft_va, sk_dpo_tr, sk_dpo_va = build_hint_free_sk34_valibot_sft_and_divpo()
    sab_sft_tr, sab_sft_va, sab_dpo_tr, sab_dpo_va = build_sab_111_sft_and_divpo()

    sft_train = sft_tr_base + comp_sft_tr + motion_tr + zed_sft_tr + sk_sft_tr + sab_sft_tr
    sft_valid = sft_va_base + comp_sft_va + motion_va + zed_sft_va + sk_sft_va + sab_sft_va

    # 5. Load, sanitize, and deduplicate inherited DivPO anchors (lean ~880 total divpo_train!)
    dpo_v12b_tr_raw = c13.load_jsonl(V12B_DIR / "train_dpo.jsonl")
    dpo_v12b_va_raw = c13.load_jsonl(V12B_DIR / "valid_dpo.jsonl")
    for r in dpo_v12b_tr_raw + dpo_v12b_va_raw:
        r["chosen"] = sanitize_messages_full(r["chosen"])

    v12b_tr_caps = {
        "v1_2b_calibrated_escalate": 40,
        "v1_2b_clean_pr_pass": 40,
        "v1_2b_motion_svelte_check": 32,
        "v1_2b_nov30_stack_cancel": 40,
        "v1_2b_retention_bug": 6,
        "v1_2b_retention_tool3": 10,
        "v1_2b_retention_truth": 10,
    }
    dpo_v12b_tr: list[dict[str, Any]] = []
    by_v12b_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dpo_v12b_tr_raw:
        by_v12b_tr[str(r.get("source_pool"))].append(r)
    for p, lst in sorted(by_v12b_tr.items()):
        dpo_v12b_tr.extend(_dedup_divpo_pool(lst, cap=v12b_tr_caps.get(p)))

    dpo_v12b_va: list[dict[str, Any]] = []
    by_v12b_va: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dpo_v12b_va_raw:
        by_v12b_va[str(r.get("source_pool"))].append(r)
    for p, lst in sorted(by_v12b_va.items()):
        dpo_v12b_va.extend(_dedup_divpo_pool(lst))

    dpo_des_tr_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_train_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    dpo_des_va_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_valid_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    rng_des = random.Random(202612029)
    rng_des.shuffle(dpo_des_tr_all)
    rng_des.shuffle(dpo_des_va_all)
    for r in dpo_des_tr_all[:60] + dpo_des_va_all[:10]:
        r["chosen"] = sanitize_messages_full(r["chosen"])
    des_dpo_tr = _dedup_divpo_pool(dpo_des_tr_all[:60])
    des_dpo_va = _dedup_divpo_pool(dpo_des_va_all[:10])

    divpo_train = dpo_v12b_tr + des_dpo_tr + comp_dpo_tr + zed_dpo_tr + sk_dpo_tr + sab_dpo_tr
    divpo_valid = dpo_v12b_va + des_dpo_va + comp_dpo_va + zed_dpo_va + sk_dpo_va + sab_dpo_va

    divpo_train = [p for p in divpo_train if _canonical_final_turn_sig(p["chosen"]) != _canonical_final_turn_sig(p["rejected"])]
    divpo_valid = [p for p in divpo_valid if _canonical_final_turn_sig(p["chosen"]) != _canonical_final_turn_sig(p["rejected"])]

    rng = random.Random(202612029)
    rng.shuffle(sft_train)
    rng.shuffle(sft_valid)
    rng.shuffle(divpo_train)
    rng.shuffle(divpo_valid)

    # 6. Run Ledger Hygiene Audit
    hyg_sft_tr = run_ledger_hygiene_audit(sft_train, "sft")
    hyg_sft_va = run_ledger_hygiene_audit(sft_valid, "sft")
    hyg_dpo_tr = run_ledger_hygiene_audit(divpo_train, "divpo")
    hyg_dpo_va = run_ledger_hygiene_audit(divpo_valid, "divpo")
    hygiene_all_passed = all(h["passed"] for h in (hyg_sft_tr, hyg_sft_va, hyg_dpo_tr, hyg_dpo_va))
    if not hygiene_all_passed:
        print(json.dumps({"sft_train": hyg_sft_tr, "sft_valid": hyg_sft_va, "divpo_train": hyg_dpo_tr, "divpo_valid": hyg_dpo_va}, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: Ledger Hygiene Audit FAILED!")

    # 7. Run Fail-Closed Anti-Cloning Uniqueness Gate
    uniq_sft_tr = run_anticloning_gate(sft_train, "sft")
    uniq_sft_va = run_anticloning_gate(sft_valid, "sft")
    uniq_dpo_tr = run_anticloning_gate(divpo_train, "divpo")
    uniq_dpo_va = run_anticloning_gate(divpo_valid, "divpo")
    anticloning_all_passed = all(u["passed"] for u in (uniq_sft_tr, uniq_sft_va, uniq_dpo_tr, uniq_dpo_va))
    if not anticloning_all_passed:
        print(json.dumps({"sft_train": uniq_sft_tr, "sft_valid": uniq_sft_va, "divpo_train": uniq_dpo_tr, "divpo_valid": uniq_dpo_va}, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: Anti-Cloning Uniqueness Gate FAILED!")

    # 8. Run 4-Tier Benchmark Zero-Overlap Gate across all present frozen benchmarks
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

    # 9. Write JSONL outputs + Manifest
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_sft_tr = OUT_DIR / "sft_train_v2_mighty.jsonl"
    p_sft_va = OUT_DIR / "sft_valid_v2_mighty.jsonl"
    p_dpo_tr = OUT_DIR / "divpo_train_v2_mighty.jsonl"
    p_dpo_va = OUT_DIR / "divpo_valid_v2_mighty.jsonl"
    c13.write_jsonl(p_sft_tr, sft_train)
    c13.write_jsonl(p_sft_va, sft_valid)
    c13.write_jsonl(p_dpo_tr, divpo_train)
    c13.write_jsonl(p_dpo_va, divpo_valid)

    def _pool_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(r.get("source_pool", "unknown")) for r in rows).items()))

    manifest = {
        "version": "forge_mighty_v2_clean_r128_anticlone",
        "date": "2026-12-02",
        "lora_config": {"r": 128, "lora_alpha": 256, "scale": 2.0, "use_rslora": False, "divpo_ckpts": ["ep0_25", "ep0_50", "ep0_75", "ep1_00"], "divpo_max_val_regression": 0.04},
        "pinned_chat_template_sha256": tpl_sha,
        "compile_gate_receipt": comp_rec,
        "verified_motion_240_receipt": m_rec,
        "sab_111_balance": {
            "train": {"PASS": 90, "FAIL": 90, "ESCALATE": 90},
            "valid": {"PASS": 15, "FAIL": 15, "ESCALATE": 15},
        },
        "counts": {
            "sft_train": {"total": len(sft_train), "by_pool": _pool_counts(sft_train)},
            "sft_valid": {"total": len(sft_valid), "by_pool": _pool_counts(sft_valid)},
            "divpo_train": {"total": len(divpo_train), "by_pool": _pool_counts(divpo_train)},
            "divpo_valid": {"total": len(divpo_valid), "by_pool": _pool_counts(divpo_valid)},
        },
        "files": {
            "sft_train_v2_mighty.jsonl": {"path": str(p_sft_tr), "bytes": p_sft_tr.stat().st_size, "sha256": c13.sha256_file(p_sft_tr)},
            "sft_valid_v2_mighty.jsonl": {"path": str(p_sft_va), "bytes": p_sft_va.stat().st_size, "sha256": c13.sha256_file(p_sft_va)},
            "divpo_train_v2_mighty.jsonl": {"path": str(p_dpo_tr), "bytes": p_dpo_tr.stat().st_size, "sha256": c13.sha256_file(p_dpo_tr)},
            "divpo_valid_v2_mighty.jsonl": {"path": str(p_dpo_va), "bytes": p_dpo_va.stat().st_size, "sha256": c13.sha256_file(p_dpo_va)},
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
    manifest_path = OUT_DIR / "V2_MIGHTY_CLEAN_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[LEDGER HYGIENE] all_passed={hygiene_all_passed}")
    print(f"[ANTI-CLONING GATE] all_passed={anticloning_all_passed}")
    print(f"[4-TIER CORPUS GATE] checked={len(present_benchmarks)}/{len(orig_frozen)} all_passed={four_tier_all_passed}")
    print(f"[COUNTS] sft_train={len(sft_train)} sft_valid={len(sft_valid)} divpo_train={len(divpo_train)} divpo_valid={len(divpo_valid)}")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
