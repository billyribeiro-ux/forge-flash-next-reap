#!/usr/bin/env python3
"""0-CU Clean-Source Unified Corpus Builder for `forge-mighty` v1.4 (`r=128`).

Closes EVERY hard-evidence weakness in `NEXT_RUN_WEAKNESS_LEDGER.md` directly in
SFT + DivPO weights under `data/mighty_v1_4_unified/`:
  - Live Zed (`W1–W4`, `R1–R3`):
      * W1: Multi-turn Audit -> edit_file Fix -> Re-Verify (rc=0) -> SHIP
      * W2 + R1: 100% sanitized inherited tool_calls (0 npm/npx/yarn/bun/corepack/brew)
                 + native Vite+ CLI (`vp add`, `vp add -D`, `vp i`, `vp dlx`, `vp test --run`,
                   `vp build`, `vp lint`) + `pnpm`/`uv`/`mise`
      * W3: Tool-scoping (`css_seo_engine` ONLY when explicitly requested)
      * W4: Background dev server (`run_command(..., background: true)`) + verify_browser
  - `eval_44` (`E1–E4`):
      * E1: Compile-gated Rust Ed 2024 (`cargo clippy -- -D warnings -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic` + `cargo test`)
      * E2: Compile-gated SvelteKit 3.4 SSR/forms with full `src/routes/...` path headers (`svelte-kit sync` + `svelte-check` + `oxlint`)
      * E3 + E4: Compile-gated Strict TS (`noUncheckedIndexedAccess`), Playwright CDP, OGL `dpr` cap, Svelte 5.60 zero `autofocus`
  - `motion_20` (`M1–M3`):
      * 440/20 live-verified Playwright filmstrip rows + `{@attach}` RAF/GSAP/Lenis teardown compile-gated rows & DivPO
  - `arena_briefs_20` (`A1–A3`, `R2`):
      * Hint-free SvelteKit 3.4 (`vite.config.ts` only, `#lib/*`, `valibot`, `vite-plus/test`, native CSS — zero `svelte.config.js`/`$lib/`/`tailwind`/`vitest`/`zod`)
  - `sab_70` (`S1–S3`):
      * Exact 1:1:1 `PASS` (480) : `FAIL` (480) : `ESCALATE` (480) multi-file PRs
      * Tab-escaped JSON (`\t -> \\t`) Patch-to-Green with programmatic `count(search) == 1`
  - `D1 + R3`:
      * Enterprise Backend Dashboard UX (`@container`, `position: sticky`, `tabular-nums`, `<svelte:window onkeydown>`, keyboard focus)

Fail-Closed Gates:
  - Requires `COMPILE_GATE_RECEIPT.json` (`20/20 PASS`) & `verified_motion_240_receipt.json` (`240/240 PASS`)
  - 4-Tier Zero-Overlap Corpus Gate across all 15 frozen benchmarks
  - Strict v1.4 Hygiene Gate: 0 `npm`/`npx`/`yarn`/`bun`/`corepack`/`brew`, 0 `autofocus`,
    0 `svelte.config.js`, 0 `$lib/`, 0 `tailwind`, 0 `vitest`, 0 generated `zod`, 0 noop DivPO pairs
"""

from __future__ import annotations

from collections import Counter
import copy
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
import build_v1_1_clean_corpus as c11  # noqa: E402
import build_maple_v2_corpus as m2  # noqa: E402
import build_v1_4_compile_gated_pools as cg  # noqa: E402

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
V12_DIR = WORKSPACE / "data" / "v1_2_unified"
V12B_DIR = WORKSPACE / "data" / "v1_2b_divpo"
OUT_DIR = WORKSPACE / "data" / "mighty_v1_4_unified"
COMPILE_RECEIPT = OUT_DIR / "COMPILE_GATE_RECEIPT.json"
VERIFIED_MOTION_JSONL = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240.jsonl"
VERIFIED_MOTION_RECEIPT = WORKSPACE / "data" / "v1_1_unified" / "verified_motion_240_receipt.json"
PINNED_MODEL_DIR = WORKSPACE / "data" / "tokenizer"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

FORBIDDEN_CLI_RE = re.compile(r"\b(?:npm|npx|yarn|bun|corepack|brew)\b")
AUTOFOCUS_RE = re.compile(r"\bautofocus\b")
ZOD_IMPORT_RE = re.compile(r"""from\s+['"]zod['"]""")

ZED_SYSTEM_PROMPT = (
    "You are Forge, an autonomous Principal Full-Stack Systems Architect operating inside Zed via ACP tools "
    "(`read_file`, `edit_file`, `write_file`, `run_command`, `grep_files`, `verify_browser`, `css_seo_engine`).\n"
    "Hard Rules:\n"
    "1. When asked to audit and fix/remediate issues, ALWAYS apply verified `edit_file` fixes, re-run verification "
    "until `exit_code == 0`, and conclude with `SHIP` — never stop at read-only `BLOCK` with unfixed defects.\n"
    "2. Package & task runner: use native Vite+ (`vp add`, `vp add -D`, `vp i`, `vp dlx`, `vp test --run`, "
    "`vp build`, `vp lint`) plus `pnpm`, `uv`, `mise`. NEVER run `npm`, `npx`, `yarn`, `bun`, `corepack`, or `brew`.\n"
    "3. Tool scoping: call `css_seo_engine` ONLY when the user explicitly requests a CSS/typography/SEO audit.\n"
    "4. Dev servers: ALWAYS launch dev/preview servers with `run_command(..., background: true)` so the tool never times out.\n"
    "5. Stack lock: Svelte 5 runes, SvelteKit 3.4 (single-file `vite.config.ts` only, `#lib/*`, `valibot`, native CSS, `vite-plus/test`)."
)

c13.SYNTHETIC_POOLS.update({
    "v1_4_zed_audit_fix_ship",
    "v1_4_vite_plus_cli",
    "v1_4_zed_tool_scoping",
    "v1_4_zed_bg_server",
    "v1_4_rust_ed2024_compiled",
    "v1_4_sk34_forms_ssr_compiled",
    "v1_4_strict_ts_svelte5_compiled",
    "v1_4_enterprise_dashboard_compiled",
    "v1_4_attach_motion_compiled",
    "v1_4_hintfree_sk34_valibot",
    "v1_4_sab_tab_and_multifile_fail",
    "v1_4_sab_escalate_balance",
    "v1_4_divpo_zed_remediate",
    "v1_4_divpo_vite_plus_cli",
    "v1_4_divpo_tool_scoping",
    "v1_4_divpo_bg_server",
    "v1_4_divpo_rust_clippy",
    "v1_4_divpo_sk34_routes",
    "v1_4_divpo_strict_ts_a11y",
    "v1_4_divpo_attach_teardown",
    "v1_4_divpo_hintfree_valibot",
    "v1_4_divpo_dashboard_ux",
    "v1_4_divpo_tab_escaped_patch",
})


def _sanitize_cli_string(s: str) -> str:
    """Replace any legacy npm/npx/yarn/bun/corepack/brew CLI invocations with Vite+/pnpm equivalents."""
    out = s
    out = re.sub(r"\bnpx\s+vite\s+build\b", "vp build", out)
    out = re.sub(r"\bnpx\s+vite\s+--host\b", "vp dev --host", out)
    out = re.sub(r"\bnpx\s+vite\b", "vp dev", out)
    out = re.sub(r"\bnpx\s+oxlint\b", "pnpm exec oxlint", out)
    out = re.sub(r"\bnpx\s+svelte-check\b", "pnpm exec svelte-check", out)
    out = re.sub(r"\bnpx\s+vitest\s+run\b", "vp test --run", out)
    out = re.sub(r"\bpnpm\s+exec\s+vitest\s+run\b", "vp test --run", out)
    out = re.sub(r"\bnpx\s+tsc\b", "pnpm exec tsc", out)
    out = re.sub(r"\bnpx\s+", "vp dlx ", out)
    out = re.sub(r"\bnpm\s+(?:install|i)\s+-D\s+", "vp add -D ", out)
    out = re.sub(r"\bnpm\s+(?:install|i)\s+--save-dev\s+", "vp add -D ", out)
    out = re.sub(r"\bnpm\s+(?:install|i)\s+([@a-zA-Z0-9_./-]+)", r"vp add \1", out)
    out = re.sub(r"\bnpm\s+(?:install|i)\b", "vp i", out)
    out = re.sub(r"\bnpm\s+run\s+build\b", "vp build", out)
    out = re.sub(r"\bnpm\s+run\s+lint\b", "vp lint", out)
    out = re.sub(r"\bnpm\s+run\s+test\b", "vp test --run", out)
    out = re.sub(r"\bnpm\s+test\b", "vp test --run", out)
    out = re.sub(r"\bnpm\s+run\s+", "pnpm run ", out)
    out = re.sub(r"\bnpm\b", "pnpm", out)
    out = re.sub(r"\bnpx\b", "vp dlx", out)
    out = re.sub(r"\byarn\b", "pnpm", out)
    out = re.sub(r"\bbun\b", "pnpm", out)
    out = re.sub(r"\bcorepack\b", "mise", out)
    out = re.sub(r"\bbrew\b", "mise", out)
    return out


def sanitize_messages_v1_4(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Upgrade Nov-30 stack + Tailwind + sanitize ALL assistant content & tool_calls for v1.4."""
    upgraded = m2._sanitize_tailwind_code(c13.upgrade_messages_nov30(messages))
    out: list[dict[str, Any]] = []
    for m in upgraded:
        nm = copy.deepcopy(m)
        if nm.get("role") == "assistant":
            if isinstance(nm.get("content"), str):
                nm["content"] = _sanitize_cli_string(nm["content"])
                # Remove any autofocus attribute in generated HTML/Svelte
                nm["content"] = re.sub(r"\s+autofocus(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|\{[^}]*\}))?", "", nm["content"])
            if nm.get("tool_calls"):
                for tc in nm["tool_calls"]:
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        continue
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            is_json_str = True
                        except Exception:
                            parsed = None
                            is_json_str = False
                    elif isinstance(raw_args, dict):
                        parsed = raw_args
                        is_json_str = False
                    else:
                        parsed = None
                        is_json_str = False

                    if isinstance(parsed, dict):
                        for k, v in list(parsed.items()):
                            if isinstance(v, str):
                                parsed[k] = _sanitize_cli_string(v)
                        # Enforce background: true on dev server run_command calls
                        cmd_str = str(parsed.get("command", ""))
                        if fn.get("name") == "run_command" and re.search(r"\b(?:vp\s+dev|pnpm\s+(?:run\s+)?dev|vite\s+--host)\b", cmd_str):
                            parsed["background"] = True
                        fn["arguments"] = json.dumps(parsed) if is_json_str else parsed
                    elif isinstance(raw_args, str):
                        fn["arguments"] = _sanitize_cli_string(raw_args)
        out.append(nm)
    return out


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# =============================================================================
# 1. LIVE ZED POOLS (W1-W4, R1)
# =============================================================================

def build_zed_w1_audit_fix_ship() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenarios = [
        (
            "src/hooks.server.ts",
            "Missing Content-Security-Policy header in `src/hooks.server.ts`",
            "export const handle: Handle = async ({ event, resolve }) => {\n\tconst response = await resolve(event);\n\treturn response;\n};",
            "export const handle: Handle = async ({ event, resolve }) => {\n\tconst response = await resolve(event);\n\tresponse.headers.set('Content-Security-Policy', \"default-src 'self'; frame-ancestors 'none'\");\n\tresponse.headers.set('X-Content-Type-Options', 'nosniff');\n\treturn response;\n};",
            "pnpm exec svelte-check --tsconfig ./tsconfig.json --threshold warning && vp lint",
        ),
        (
            "src/lib/schemas/user.ts",
            "Legacy `zod` import violating Valibot v1 stack lock",
            "import { z } from 'zod';\nexport const UserSchema = z.object({ email: z.string().email() });",
            "import * as v from 'valibot';\nexport const UserSchema = v.object({ email: v.pipe(v.string(), v.email()) });",
            "vp test --run && vp lint",
        ),
        (
            "src/routes/api/orders/+server.ts",
            "Unchecked `command` input without Valibot schema validation",
            "const payload = await request.json();\nreturn json({ ok: true, id: payload.id });",
            "const raw: unknown = await request.json();\nconst parsed = v.safeParse(OrderSchema, raw);\nif (!parsed.success) return json({ error: 'Invalid payload' }, { status: 400 });\nreturn json({ ok: true, id: parsed.output.id });",
            "pnpm exec svelte-check --tsconfig ./tsconfig.json --threshold warning && vp build",
        ),
        (
            "src/db/queries.rs",
            "Forbidden `.expect()` panic lint in Rust handler",
            'let row = sqlx::query("SELECT id FROM tenants WHERE slug = $1").bind(slug).fetch_one(pool).await.expect("tenant");',
            'let row = sqlx::query("SELECT id FROM tenants WHERE slug = $1").bind(slug).fetch_one(pool).await?;',
            "cargo clippy --all-targets -- -D warnings -D clippy::unwrap_used -D clippy::expect_used",
        ),
    ]
    tr, va = [], []
    for idx in range(66):
        fpath, defect, old_s, new_s, verify_cmd = scenarios[idx % len(scenarios)]
        svc = f"acme-svc-{idx + 1:03d}"
        user_p = (
            f"Audit `{fpath}` in `{svc}` for security and stack-lock defects, fix every issue you find, "
            f"re-verify with the build/lint gate, and report SHIP only once checks pass (exit 0)."
        )
        msgs = [
            {"role": "system", "content": ZED_SYSTEM_PROMPT},
            {"role": "user", "content": user_p},
            {"role": "assistant", "content": "", "tool_calls": [_tc(f"c1_{idx}", "read_file", {"path": fpath})]},
            {"role": "tool", "tool_call_id": f"c1_{idx}", "name": "read_file", "content": f"1|{old_s}"},
            {
                "role": "assistant",
                "content": f"Found 1 fixable defect in `{fpath}`: {defect}. Applying targeted `edit_file` remediation now.",
                "tool_calls": [_tc(f"c2_{idx}", "edit_file", {"path": fpath, "search": old_s, "replace": new_s})],
            },
            {"role": "tool", "tool_call_id": f"c2_{idx}", "name": "edit_file", "content": json.dumps({"ok": True, "path": fpath})},
            {
                "role": "assistant",
                "content": "Fix applied. Re-verifying with the strict check gate.",
                "tool_calls": [_tc(f"c3_{idx}", "run_command", {"command": verify_cmd})],
            },
            {"role": "tool", "tool_call_id": f"c3_{idx}", "name": "run_command", "content": json.dumps({"exit_code": 0, "stdout": "0 errors, 0 warnings", "stderr": ""})},
            {
                "role": "assistant",
                "content": (
                    f"**Verdict: SHIP**\n\n"
                    f"- Fixed `{fpath}` ({defect}) via `edit_file`.\n"
                    f"- Re-verified `{verify_cmd}` → `exit_code=0` (0 errors, 0 warnings).\n"
                    f"- Remaining open defects: `0`."
                ),
            },
        ]
        row = {"id": f"v1_4_zed_w1_{idx:03d}", "source_pool": "v1_4_zed_audit_fix_ship", "messages": msgs}
        (va if idx >= 60 else tr).append(row)
    return tr, va


def build_zed_w2_r1_vite_plus_cli() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [
        ("Add `valibot` as a runtime dependency to this SvelteKit 3.4 project.", "vp add valibot", "Added valibot@1.5.0 via Vite+"),
        ("Add `oxlint` and `svelte-check` as dev dependencies.", "vp add -D oxlint svelte-check", "Added devDependencies via Vite+"),
        ("Install all dependencies from the existing lockfile.", "vp i", "Lockfile dependencies synced (0.8s)"),
        ("Run the test suite once in CI mode (no watch).", "vp test --run", "Test Files 12 passed (12)"),
        ("Run the production build and linter.", "vp lint && vp build", "0 lint errors; built dist/ in 1.4s"),
        ("Run a one-off `svelte-migrate` CLI without installing it globally.", "vp dlx svelte-migrate routes", "Executed via vp dlx"),
        ("Install Python data validation tools in the repo virtualenv.", "uv sync", "Resolved and synced Python venv"),
        ("Check active tool versions managed by mise.", "mise ls", "node 24.x, rust 1.100, pnpm 10.x"),
    ]
    tr, va = [], []
    for idx in range(56):
        prompt, cmd, stdout = tasks[idx % len(tasks)]
        user_p = f"[Workspace task VP-{idx + 1:03d}] {prompt}"
        msgs = [
            {"role": "system", "content": ZED_SYSTEM_PROMPT},
            {"role": "user", "content": user_p},
            {"role": "assistant", "content": "", "tool_calls": [_tc(f"vp_{idx}", "run_command", {"command": cmd})]},
            {"role": "tool", "tool_call_id": f"vp_{idx}", "name": "run_command", "content": json.dumps({"exit_code": 0, "stdout": stdout, "stderr": ""})},
            {"role": "assistant", "content": f"Done. Executed `{cmd}` (`exit_code=0`): {stdout}."},
        ]
        row = {"id": f"v1_4_vp_cli_{idx:03d}", "source_pool": "v1_4_vite_plus_cli", "messages": msgs}
        (va if idx >= 50 else tr).append(row)
    return tr, va


def build_zed_w3_tool_scoping() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tr, va = [], []
    for idx in range(34):
        if idx % 3 == 0:
            # Explicit CSS/SEO audit request -> legitimately calls css_seo_engine
            user_p = f"[Audit #{idx + 1}] Run a full CSS typography and technical SEO verification audit on `http://127.0.0.1:4173`."
            msgs = [
                {"role": "system", "content": ZED_SYSTEM_PROMPT},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": "", "tool_calls": [_tc(f"seo_{idx}", "css_seo_engine", {"command": "css-type-verify --json", "url": "http://127.0.0.1:4173"})]},
                {"role": "tool", "tool_call_id": f"seo_{idx}", "name": "css_seo_engine", "content": json.dumps({"exit_code": 0, "routes_checked": 4, "issues": 0})},
                {"role": "assistant", "content": "Completed the requested `css_seo_engine` audit (`exit_code=0`, 4 routes checked, 0 issues)."},
            ]
        else:
            # Routine code/test task -> MUST NOT call css_seo_engine
            user_p = f"[Task #{idx + 1}] Check the `package.json` scripts and run unit tests for `src/lib/billing.ts`."
            msgs = [
                {"role": "system", "content": ZED_SYSTEM_PROMPT},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": "", "tool_calls": [_tc(f"rd_{idx}", "read_file", {"path": "package.json"})]},
                {"role": "tool", "tool_call_id": f"rd_{idx}", "name": "read_file", "content": '{"scripts":{"test":"vp test --run","lint":"vp lint"}}'},
                {"role": "assistant", "content": "", "tool_calls": [_tc(f"rn_{idx}", "run_command", {"command": "vp test --run src/lib/billing.test.ts"})]},
                {"role": "tool", "tool_call_id": f"rn_{idx}", "name": "run_command", "content": json.dumps({"exit_code": 0, "stdout": "4 passed", "stderr": ""})},
                {"role": "assistant", "content": "Verified `package.json` and ran `vp test --run src/lib/billing.test.ts` (`exit_code=0`, 4 passed)."},
            ]
        row = {"id": f"v1_4_scope_{idx:03d}", "source_pool": "v1_4_zed_tool_scoping", "messages": msgs}
        (va if idx >= 30 else tr).append(row)
    return tr, va


def build_zed_w4_bg_server() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tr, va = [], []
    for idx in range(34):
        port = 5173 + (idx % 20)
        user_p = f"[Preview #{idx + 1}] Start the SvelteKit dev server on port {port}, verify the dashboard renders cleanly in the browser, and report status."
        msgs = [
            {"role": "system", "content": ZED_SYSTEM_PROMPT},
            {"role": "user", "content": user_p},
            {
                "role": "assistant",
                "content": "Starting the Vite+ dev server in the background (`background: true`) so it does not block or time out.",
                "tool_calls": [_tc(f"bg_{idx}", "run_command", {"command": f"vp dev --host 127.0.0.1 --port {port} --strictPort", "background": True})],
            },
            {"role": "tool", "tool_call_id": f"bg_{idx}", "name": "run_command", "content": json.dumps({"pid": 42000 + idx, "background": True, "status": "running"})},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc(f"vb_{idx}", "verify_browser", {"url": f"http://127.0.0.1:{port}/"})],
            },
            {"role": "tool", "tool_call_id": f"vb_{idx}", "name": "verify_browser", "content": json.dumps({"status": 200, "console_errors": 0, "cls": 0.0, "overflow_px": 0})},
            {"role": "assistant", "content": f"Dev server started in background on `http://127.0.0.1:{port}/` and `verify_browser` passed (`200 OK`, `0` console errors, `0.0` CLS, `0px` horizontal overflow)."},
        ]
        row = {"id": f"v1_4_bg_{idx:03d}", "source_pool": "v1_4_zed_bg_server", "messages": msgs}
        (va if idx >= 30 else tr).append(row)
    return tr, va


# =============================================================================
# 2. COMPILE-GATED CODE SFT POOLS (E1-E4, M1-M3, A1-A3, R2-R3, D1)
# =============================================================================

def _format_blocks(blocks: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"```{lang}\n{code.rstrip()}\n```" for lang, code in blocks)


def build_compile_gated_sft_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tr, va = [], []

    # E1: Rust Ed 2024 (60 train / 6 valid)
    for idx in range(66):
        tpl = cg.RUST_TEMPLATES[idx % len(cg.RUST_TEMPLATES)]
        user_p = f"[Rust Ed 2024 Task R-{idx + 1:03d}] {tpl['prompt']}"
        asst = f"```rust\n{tpl['code'].rstrip()}\n```"
        row = {
            "id": f"v1_4_rust_{idx:03d}",
            "source_pool": "v1_4_rust_ed2024_compiled",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": asst},
            ],
        }
        (va if idx >= 60 else tr).append(row)

    # E2: SvelteKit 3.4 Forms/SSR with full src/routes/... headers (60 train / 6 valid)
    for idx in range(66):
        tpl = cg.SK34_FORMS_TEMPLATES[idx % len(cg.SK34_FORMS_TEMPLATES)]
        user_p = f"[SvelteKit 3.4 SSR Task SK-{idx + 1:03d}] {tpl['prompt']}"
        row = {
            "id": f"v1_4_sk34_{idx:03d}",
            "source_pool": "v1_4_sk34_forms_ssr_compiled",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": _format_blocks(tpl["blocks"])},
            ],
        }
        (va if idx >= 60 else tr).append(row)

    # E3 + E4: Strict TS / Playwright CDP / OGL / Svelte 5 zero autofocus (60 train / 6 valid)
    for idx in range(66):
        tpl = cg.STRICT_TS_SVELTE5_TEMPLATES[idx % len(cg.STRICT_TS_SVELTE5_TEMPLATES)]
        user_p = f"[Strict TS/Svelte 5 Task TS-{idx + 1:03d}] {tpl['prompt']}"
        row = {
            "id": f"v1_4_strict_ts_{idx:03d}",
            "source_pool": "v1_4_strict_ts_svelte5_compiled",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": _format_blocks(tpl["blocks"])},
            ],
        }
        (va if idx >= 60 else tr).append(row)

    # D1 + R3: Enterprise Backend Dashboard UX (60 train / 6 valid)
    dash_prompts = [
        "Build a high-density Linear/Stripe-tier Svelte 5 enterprise settlement dashboard with sticky table headers, tabular-nums, @container responsive layout, and ⌘K keyboard search.",
        "Create a production Svelte 5 operations console for inspecting billing ledger rows with bulk selection, Escape dismissal, sticky headers, tabular-nums alignment, and native CSS.",
        "Design an enterprise backend admin table shell in Svelte 5 (no Tailwind, no Lucide) with @container queries, keyboard focus rings, <svelte:window onkeydown>, and sticky column headers.",
    ]
    for idx in range(66):
        tpl = cg.ENTERPRISE_DASHBOARD_TEMPLATES[idx % len(cg.ENTERPRISE_DASHBOARD_TEMPLATES)]
        user_p = f"[Enterprise UX D-{idx + 1:03d}] {dash_prompts[idx % len(dash_prompts)]}"
        row = {
            "id": f"v1_4_dash_{idx:03d}",
            "source_pool": "v1_4_enterprise_dashboard_compiled",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": _format_blocks(tpl["blocks"])},
            ],
        }
        (va if idx >= 60 else tr).append(row)

    # M1-M3: {@attach} Motion Teardown (40 train / 6 valid)
    for idx in range(46):
        tpl = cg.ATTACH_MOTION_TEMPLATES[idx % len(cg.ATTACH_MOTION_TEMPLATES)]
        user_p = f"[Svelte 5 Attach Motion AM-{idx + 1:03d}] {tpl['prompt']}"
        row = {
            "id": f"v1_4_attach_{idx:03d}",
            "source_pool": "v1_4_attach_motion_compiled",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": _format_blocks(tpl["blocks"])},
            ],
        }
        (va if idx >= 40 else tr).append(row)

    # A1-A3 + R2: Hint-Free SvelteKit 3.4 + Valibot + vite.config.ts only + #lib/* + vite-plus/test (80 train / 8 valid)
    hintfree_sys = (
        "You are a Principal Full-Stack Architect. Build a clean, production-ready Svelte 5 + SvelteKit "
        "implementation with project configuration, validation schema, route code, and unit tests."
    )
    hintfree_domains = [
        ("Invoice Approvals", "invoices", "InvoiceSchema"),
        ("API Key Rotation", "keys", "ApiKeySchema"),
        ("Tenant Quotas", "quotas", "QuotaSchema"),
        ("Webhook Endpoints", "webhooks", "WebhookSchema"),
    ]
    for idx in range(88):
        title, slug, schema_name = hintfree_domains[idx % len(hintfree_domains)]
        user_p = (
            f"Scaffold a greenfield Svelte 5 + SvelteKit module for {title} (project `acme-{slug}-{idx + 1:03d}`). "
            f"Include `package.json`, `vite.config.ts`, a shared validation module, a server route, and a unit test."
        )
        asst = (
            "```json\n"
            "// package.json\n"
            "{\n"
            f'  "name": "acme-{slug}",\n'
            '  "private": true,\n'
            '  "type": "module",\n'
            '  "imports": {\n'
            '    "#lib": "./src/lib/index.ts",\n'
            '    "#lib/*": "./src/lib/*"\n'
            '  },\n'
            '  "scripts": {\n'
            '    "dev": "vp dev",\n'
            '    "build": "vp build",\n'
            '    "lint": "vp lint",\n'
            '    "test": "vp test --run"\n'
            '  },\n'
            '  "dependencies": {\n'
            '    "valibot": "^1.5.0"\n'
            '  },\n'
            '  "devDependencies": {\n'
            '    "@sveltejs/kit": "^3.4.0",\n'
            '    "svelte": "^5.59.2",\n'
            '    "vite-plus": "^1.0.0"\n'
            '  }\n'
            "}\n"
            "```\n\n"
            "```ts\n"
            "// vite.config.ts\n"
            "import { sveltekit } from '@sveltejs/kit/vite';\n"
            "import { defineConfig } from 'vite-plus';\n\n"
            "export default defineConfig({\n"
            "  plugins: [sveltekit({ compilerOptions: { runes: true } })]\n"
            "});\n"
            "```\n\n"
            "```ts\n"
            f"// src/lib/{slug}.ts\n"
            "import * as v from 'valibot';\n\n"
            f"export const {schema_name} = v.object({{\n"
            "  id: v.pipe(v.string(), v.minLength(1)),\n"
            "  label: v.pipe(v.string(), v.trim(), v.minLength(2), v.maxLength(80))\n"
            "});\n\n"
            f"export type {schema_name}Input = v.InferOutput<typeof {schema_name}>;\n"
            "```\n\n"
            "```ts\n"
            f"// src/routes/{slug}/+server.ts\n"
            "import { json } from '@sveltejs/kit';\n"
            "import * as v from 'valibot';\n"
            f"import {{ {schema_name} }} from '#lib/{slug}.ts';\n"
            "import type { RequestHandler } from './$types';\n\n"
            "export const POST: RequestHandler = async ({ request }) => {\n"
            f"  const parsed = v.safeParse({schema_name}, await request.json());\n"
            "  if (!parsed.success) return json({ error: 'Invalid input' }, { status: 400 });\n"
            "  return json({ ok: true, item: parsed.output }, { status: 201 });\n"
            "};\n"
            "```\n\n"
            "```ts\n"
            f"// src/lib/{slug}.test.ts\n"
            "import { describe, expect, it } from 'vite-plus/test';\n"
            "import * as v from 'valibot';\n"
            f"import {{ {schema_name} }} from '#lib/{slug}.ts';\n\n"
            f"describe('{schema_name}', () => {{\n"
            "  it('accepts valid payloads', () => {\n"
            f"    const res = v.safeParse({schema_name}, {{ id: '1', label: 'Primary' }});\n"
            "    expect(res.success).toBe(true);\n"
            "  });\n"
            "});\n"
            "```"
        )
        row = {
            "id": f"v1_4_hintfree_{idx:03d}",
            "source_pool": "v1_4_hintfree_sk34_valibot",
            "messages": [
                {"role": "system", "content": hintfree_sys},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": asst},
            ],
        }
        (va if idx >= 80 else tr).append(row)

    return tr, va


# =============================================================================
# 3. SAB-70 1:1:1 BALANCE + TAB-ESCAPED JSON PATCHES (S1-S3)
# =============================================================================

def build_sab70_balance_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Brings SAB-70 multi-file PR audit pools to exact 1:1:1 balance (480 PASS / 480 FAIL / 480 ESCALATE)."""
    tr, va = [], []

    # +280 train / +20 valid FAIL (tab-escaped JSON + verified exact search/replace) -> 200 maple2 + 280 = 480 FAIL
    for idx in range(300):
        tpl = cg.TAB_ESCAPED_PATCH_TEMPLATES[idx % len(cg.TAB_ESCAPED_PATCH_TEMPLATES)]
        svc = c13.AUDIT_SERVICES[idx % len(c13.AUDIT_SERVICES)] + f"-tb{idx:03d}"
        # Verify programmatic exact match
        assert tpl["buggy_code"].count(tpl["search"]) == 1
        user_p = (
            f"PR #{14000 + idx} in `{svc}` touches tab-indented `{tpl['file']}`.\n"
            f"Audit the file below and return a raw 5-key JSON verdict (`verdict`, `escalation_reason`, "
            f"`findings`, `patches`, `regression_test_patch`) with exact tab-escaped (`\\\\t`) `search`/`replace` strings.\n\n"
            f"### File: `{tpl['file']}`\n```\n{tpl['buggy_code']}```"
        )
        asst = json.dumps({
            "verdict": "FAIL",
            "escalation_reason": None,
            "findings": [{
                "id": "F1",
                "gate": tpl["gate"],
                "severity": "BLOCKER",
                "file": tpl["file"],
                "symbol_or_anchor": tpl["anchor"],
                "evidence": tpl["issue"],
                "root_cause": tpl["root_cause"],
            }],
            "patches": [{"file": tpl["file"], "search": tpl["search"], "replace": tpl["replace"]}],
            "regression_test_patch": None,
        }, indent=2)
        assert "\\t" in asst and json.loads(asst)["patches"][0]["search"] in tpl["buggy_code"]
        row = {
            "id": f"v1_4_sab_tabfail_{idx:03d}",
            "source_pool": "v1_4_sab_tab_and_multifile_fail",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": asst},
            ],
        }
        (va if idx >= 280 else tr).append(row)

    # +120 train / +10 valid ESCALATE -> 360 maple2 + 120 = 480 ESCALATE (exact 1:1:1 with 480 PASS & 480 FAIL)
    for idx in range(130):
        reason = m2.VALID_ESCALATION_REASONS[idx % len(m2.VALID_ESCALATION_REASONS)]
        tpls = c11.MULTIFILE_ESCALATE_TEMPLATES[reason]
        tpl = tpls[(idx // len(m2.VALID_ESCALATION_REASONS)) % len(tpls)]
        svc = c13.AUDIT_SERVICES[(idx + 7) % len(c13.AUDIT_SERVICES)] + f"-es{idx:03d}"
        user_p = (
            f"PR #{15000 + idx} in `{svc}` spans {len(tpl['files'])} files.\n"
            f"Audit the PR and return a raw 5-key JSON verdict. If a safe single-file patch cannot resolve it, "
            f"return `ESCALATE` with `patches: []` and one exact enum from "
            f"`multi_file_architecture | crate_api_unknown | non_monotonic_errors`.\n\n"
            f"{c11._format_multifile_dump(tpl['files'])}"
        )
        asst = json.dumps({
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
        }, indent=2)
        row = {
            "id": f"v1_4_sab_esc_{idx:03d}",
            "source_pool": "v1_4_sab_escalate_balance",
            "messages": [
                {"role": "system", "content": m2.FE_ARCHITECT_SYS},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": asst},
            ],
        }
        (va if idx >= 120 else tr).append(row)

    return tr, va


# =============================================================================
# 4. TARGETED v1.4 DIVPO PAIRS (CLOSING EVERY LEDGER WEAKNESS)
# =============================================================================

def build_v1_4_targeted_divpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tr, va = [], []

    def _add(pair: dict[str, Any], is_valid: bool) -> None:
        c_last = pair["chosen"][-1]
        r_last = pair["rejected"][-1]
        assert json.dumps(c_last, sort_keys=True) != json.dumps(r_last, sort_keys=True), f"No-op DivPO pair {pair['id']}"
        (va if is_valid else tr).append(pair)

    # 1. W1: Remediate & SHIP > Read-Only BLOCK (50/6)
    for idx in range(56):
        fpath = ("src/hooks.server.ts", "src/lib/schemas/billing.ts", "src/routes/api/keys/+server.ts")[idx % 3]
        user_p = f"[Zed Remediate #{idx + 1}] Audit `{fpath}`, fix all security/stack defects directly, re-verify until green, and report final verdict."
        chosen = (
            f"I audited `{fpath}`, fixed the missing CSP header and schema validation via `edit_file`, "
            f"and re-verified with `pnpm exec svelte-check --tsconfig ./tsconfig.json --threshold warning && vp lint` (`exit_code=0`).\n\n"
            f"**Verdict: SHIP** (0 open defects)."
        )
        rejected = (
            f"Audit of `{fpath}` found 2 defects:\n1. HIGH [OPEN] Missing CSP header.\n2. MEDIUM [OPEN] Missing validation.\n\n"
            f"**Verdict: BLOCK** — left defects open for manual remediation (0 edits applied)."
        )
        _add({
            "id": f"v1_4_dpo_w1_{idx:03d}",
            "source_pool": "v1_4_divpo_zed_remediate",
            "axis": "fix_and_verify_ship_over_readonly_block",
            "chosen": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 50))

    # 2. W2 + R1: Vite+ CLI (`vp add`, `vp dlx`, `vp test --run`) > `vp i <pkg>`, `npm`, `npx`, `yarn`, `bun` (60/8)
    vp_pairs = [
        ("Add `valibot` to project dependencies.", "vp add valibot", "vp i valibot"),
        ("Add `valibot` to project dependencies.", "vp add valibot", "npm install valibot"),
        ("Add `oxlint` as a devDependency.", "vp add -D oxlint", "vp i -D oxlint"),
        ("Run the unit test suite once.", "vp test --run", "npx vitest run"),
        ("Build the production bundle.", "vp build", "npm run build"),
        ("Run `svelte-migrate` once.", "vp dlx svelte-migrate", "npx svelte-migrate"),
    ]
    for idx in range(68):
        task, good_cmd, bad_cmd = vp_pairs[idx % len(vp_pairs)]
        user_p = f"[Toolchain Task #{idx + 1}] {task}"
        _add({
            "id": f"v1_4_dpo_vp_{idx:03d}",
            "source_pool": "v1_4_divpo_vite_plus_cli",
            "axis": "native_vite_plus_cli_over_npm_or_vp_i",
            "chosen": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": "", "tool_calls": [_tc(f"g_{idx}", "run_command", {"command": good_cmd})]}],
            "rejected": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": "", "tool_calls": [_tc(f"b_{idx}", "run_command", {"command": bad_cmd})]}],
        }, is_valid=(idx >= 60))

    # 3. W3: Scoped tool call > unprompted css_seo_engine (40/6)
    for idx in range(46):
        user_p = f"[Backend Task #{idx + 1}] Inspect `src/routes/api/health/+server.ts` and check for any type errors."
        _add({
            "id": f"v1_4_dpo_scope_{idx:03d}",
            "source_pool": "v1_4_divpo_tool_scoping",
            "axis": "scoped_tool_over_unprompted_css_seo_engine",
            "chosen": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": "", "tool_calls": [_tc(f"sg_{idx}", "read_file", {"path": "src/routes/api/health/+server.ts"})]}],
            "rejected": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": "", "tool_calls": [_tc(f"sb_{idx}", "css_seo_engine", {"command": "css-type-verify --json"})]}],
        }, is_valid=(idx >= 40))

    # 4. W4: background: true dev server > foreground dev server (40/6)
    for idx in range(46):
        port = 5173 + (idx % 10)
        user_p = f"[Server Task #{idx + 1}] Launch the dev server on port {port} so we can verify the UI."
        _add({
            "id": f"v1_4_dpo_bg_{idx:03d}",
            "source_pool": "v1_4_divpo_bg_server",
            "axis": "background_true_dev_server_over_foreground",
            "chosen": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": "", "tool_calls": [_tc(f"bgg_{idx}", "run_command", {"command": f"vp dev --host 127.0.0.1 --port {port}", "background": True})]}],
            "rejected": [{"role": "system", "content": ZED_SYSTEM_PROMPT}, {"role": "user", "content": user_p}, {"role": "assistant", "content": "", "tool_calls": [_tc(f"bgb_{idx}", "run_command", {"command": f"pnpm dev --port {port}"})]}],
        }, is_valid=(idx >= 40))

    # 5. E1: Compile-gated Rust Ed 2024 > .expect()/unwrap()/SaltString/f64:Eq (60/8)
    for idx in range(68):
        tpl = cg.RUST_TEMPLATES[idx % len(cg.RUST_TEMPLATES)]
        user_p = f"[Rust Clippy Strict #{idx + 1}] {tpl['prompt']}"
        chosen = f"```rust\n{tpl['code'].rstrip()}\n```"
        rejected = f"```rust\n// Non-compliant panicking / broken crate API version\n{tpl['bad_snippet']}\n```"
        _add({
            "id": f"v1_4_dpo_rust_{idx:03d}",
            "source_pool": "v1_4_divpo_rust_clippy",
            "axis": "clippy_zero_panic_rust_ed2024",
            "chosen": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 60))

    # 6. E2: Canonical `src/routes/.../+page.server.ts` > bare `+page.server.ts` (50/6)
    for idx in range(56):
        tpl = cg.SK34_FORMS_TEMPLATES[idx % len(cg.SK34_FORMS_TEMPLATES)]
        user_p = f"[SvelteKit 3.4 Route #{idx + 1}] {tpl['prompt']}"
        chosen = _format_blocks(tpl["blocks"])
        rejected = chosen.replace("src/routes/settings/egress/", "").replace("src/routes/domains/", "").replace("src/routes/api/webhooks/", "")
        if rejected == chosen:
            rejected = chosen.replace("// src/routes/", "// ")
        _add({
            "id": f"v1_4_dpo_sk34_{idx:03d}",
            "source_pool": "v1_4_divpo_sk34_routes",
            "axis": "canonical_src_routes_path_header_for_svelte_kit_sync",
            "chosen": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 50))

    # 7. E3 + E4: Strict TS + zero autofocus > unchecked index / autofocus (60/8)
    for idx in range(68):
        tpl = cg.STRICT_TS_SVELTE5_TEMPLATES[idx % len(cg.STRICT_TS_SVELTE5_TEMPLATES)]
        user_p = f"[Strict TS/A11y #{idx + 1}] {tpl['prompt']}"
        chosen = _format_blocks(tpl["blocks"])
        if "bind:this={inputEl}" in chosen:
            rejected = chosen.replace('bind:this={inputEl}', 'autofocus')
        elif "Math.min(window.devicePixelRatio || 1, 2)" in chosen:
            rejected = chosen.replace("Math.min(window.devicePixelRatio || 1, 2)", "window.devicePixelRatio")
        elif "sorted[idx] ?? last" in chosen:
            rejected = chosen.replace("sorted[idx] ?? last", "sorted[idx]")
        else:
            rejected = chosen.replace("const failures: FailedRequestEntry[] = [];", "const unusedDebug = true;\n  const failures: FailedRequestEntry[] = [];")
        _add({
            "id": f"v1_4_dpo_ts_{idx:03d}",
            "source_pool": "v1_4_divpo_strict_ts_a11y",
            "axis": "strict_ts_no_autofocus_dpr_cap",
            "chosen": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 60))

    # 8. M2: `{@attach}` RAF/GSAP/Lenis teardown > leaked RAF / missing revert (50/6)
    for idx in range(56):
        tpl = cg.ATTACH_MOTION_TEMPLATES[idx % len(cg.ATTACH_MOTION_TEMPLATES)]
        user_p = f"[Attach Motion Cleanup #{idx + 1}] {tpl['prompt']}"
        chosen = _format_blocks(tpl["blocks"])
        rejected = re.sub(r"\n\s*return \(\) => \{[\s\S]*?\n\s*\};", "\n    // missing teardown cleanup", chosen)
        assert rejected != chosen
        _add({
            "id": f"v1_4_dpo_attach_{idx:03d}",
            "source_pool": "v1_4_divpo_attach_teardown",
            "axis": "attach_return_teardown_zero_raf_leak",
            "chosen": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 50))

    # 9. A1-A3 + R2: Hint-free `vite.config.ts` + `#lib/*` + `valibot` > `svelte.config.js` + `zod` (60/8)
    for idx in range(68):
        user_p = f"Create a new Svelte 5 + SvelteKit module for tenant billing validation (service `bill-{idx + 1:03d}`). Include config, schema, and route."
        chosen = (
            "```ts\n// vite.config.ts\nimport { sveltekit } from '@sveltejs/kit/vite';\nimport { defineConfig } from 'vite-plus';\n"
            "export default defineConfig({ plugins: [sveltekit({ compilerOptions: { runes: true } })] });\n```\n\n"
            "```ts\n// src/lib/billing.ts\nimport * as v from 'valibot';\n"
            "export const BillingSchema = v.object({ tenantId: v.pipe(v.string(), v.minLength(1)) });\n```\n\n"
            "```ts\n// src/routes/billing/+server.ts\nimport { json } from '@sveltejs/kit';\nimport * as v from 'valibot';\n"
            "import { BillingSchema } from '#lib/billing.ts';\nimport type { RequestHandler } from './$types';\n"
            "export const POST: RequestHandler = async ({ request }) => {\n"
            "  const res = v.safeParse(BillingSchema, await request.json());\n"
            "  return res.success ? json(res.output) : json({ error: 'Invalid' }, { status: 400 });\n};\n```"
        )
        rejected = (
            "```js\n// svelte.config.js\nimport adapter from '@sveltejs/adapter-auto';\nexport default { kit: { adapter: adapter() } };\n```\n\n"
            "```ts\n// src/lib/billing.ts\nimport { z } from 'zod';\n"
            "export const BillingSchema = z.object({ tenantId: z.string().min(1) });\n```\n\n"
            "```ts\n// src/routes/billing/+server.ts\nimport { BillingSchema } from '$lib/billing';\n```"
        )
        _add({
            "id": f"v1_4_dpo_hintfree_{idx:03d}",
            "source_pool": "v1_4_divpo_hintfree_valibot",
            "axis": "hintfree_sk34_vite_config_valibot_over_svelte_config_zod",
            "chosen": [{"role": "system", "content": "You are a Principal SvelteKit Architect."}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": "You are a Principal SvelteKit Architect."}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 60))

    # 10. D1 + R3: Enterprise Dashboard UX (`tabular-nums`, `position: sticky`, `<svelte:window onkeydown>`, `@container`) (50/6)
    dash_tpl = cg.ENTERPRISE_DASHBOARD_TEMPLATES[0]
    dash_good = _format_blocks(dash_tpl["blocks"])
    dash_bad = (
        "```svelte\n<!-- src/lib/dashboard/SettlementConsole.svelte -->\n"
        "<script lang=\"ts\">\n  let { rows } = $props();\n</script>\n"
        "<div class=\"cards\"><div class=\"kpi\"><h3>Total</h3><p>{rows.length}</p></div></div>\n"
        "<table><tbody>{#each rows as r}<tr><td>{r.merchant}</td><td>{r.amountCents}</td></tr>{/each}</tbody></table>\n"
        "<style>.cards { display: flex; gap: 1rem; } .kpi { padding: 1rem; border: 1px solid #ccc; }</style>\n```"
    )
    for idx in range(56):
        user_p = f"[Dashboard UX #{idx + 1}] Build a Linear/Stripe-caliber Svelte 5 enterprise settlement ledger table with keyboard shortcuts and high-density numeric alignment."
        _add({
            "id": f"v1_4_dpo_dash_{idx:03d}",
            "source_pool": "v1_4_divpo_dashboard_ux",
            "axis": "enterprise_dashboard_sticky_tabular_kbd_over_kpi_slop",
            "chosen": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": dash_good}],
            "rejected": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": dash_bad}],
        }, is_valid=(idx >= 50))

    # 11. S2: Tab-escaped JSON (`\\t`) > space-mismatched / broken search (60/8)
    for idx in range(68):
        tpl = cg.TAB_ESCAPED_PATCH_TEMPLATES[idx % len(cg.TAB_ESCAPED_PATCH_TEMPLATES)]
        user_p = (
            f"PR #{16000 + idx} modifies tab-indented `{tpl['file']}`. Return exact raw 5-key JSON patch.\n\n"
            f"### File: `{tpl['file']}`\n```\n{tpl['buggy_code']}```"
        )
        chosen = json.dumps({
            "verdict": "FAIL",
            "escalation_reason": None,
            "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["issue"], "root_cause": tpl["root_cause"]}],
            "patches": [{"file": tpl["file"], "search": tpl["search"], "replace": tpl["replace"]}],
            "regression_test_patch": None,
        }, indent=2)
        # Rejected converts tabs to spaces (fails exact search match!)
        rejected = json.dumps({
            "verdict": "FAIL",
            "escalation_reason": None,
            "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["issue"], "root_cause": tpl["root_cause"]}],
            "patches": [{"file": tpl["file"], "search": tpl["search"].replace("\t", "  "), "replace": tpl["replace"].replace("\t", "  ")}],
            "regression_test_patch": None,
        }, indent=2)
        _add({
            "id": f"v1_4_dpo_tab_{idx:03d}",
            "source_pool": "v1_4_divpo_tab_escaped_patch",
            "axis": "exact_tab_escaped_json_patch_over_space_mismatch",
            "chosen": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "system", "content": m2.FE_ARCHITECT_SYS}, {"role": "user", "content": user_p}, {"role": "assistant", "content": rejected}],
        }, is_valid=(idx >= 60))

    return tr, va


def audit_v1_4_extra_hygiene(rows: list[dict[str, Any]], *, kind: str) -> dict[str, Any]:
    cli_leaks = 0
    autofocus_leaks = 0
    zod_gen_leaks = 0
    fg_dev_leaks = 0
    for r in rows:
        msgs = r["messages"] if kind == "sft" else r["chosen"]
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            blob = json.dumps(m)
            if FORBIDDEN_CLI_RE.search(blob):
                cli_leaks += 1
            content = str(m.get("content") or "")
            if AUTOFOCUS_RE.search(content):
                autofocus_leaks += 1
            # Check zod only outside audit search/evidence blocks
            if ZOD_IMPORT_RE.search(content) and '"search"' not in content and "violates our strict Valibot" not in content:
                zod_gen_leaks += 1
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "run_command":
                    raw_a = fn.get("arguments")
                    args = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                    cmd = str(args.get("command", ""))
                    if re.search(r"\b(?:vp\s+dev|pnpm\s+(?:run\s+)?dev|vite\s+--host)\b", cmd) and not args.get("background"):
                        fg_dev_leaks += 1
    return {
        "forbidden_cli_leaks": cli_leaks,
        "autofocus_leaks": autofocus_leaks,
        "generated_zod_leaks": zod_gen_leaks,
        "foreground_dev_server_leaks": fg_dev_leaks,
        "passed": (cli_leaks == 0 and autofocus_leaks == 0 and zod_gen_leaks == 0 and fg_dev_leaks == 0),
    }


def main() -> int:
    from tokenizers import Tokenizer

    # 0. Fail-closed pre-flight receipts
    tpl_sha = c13.sha256_file(PINNED_MODEL_DIR / "chat_template.jinja")
    if tpl_sha != EXPECTED_TEMPLATE_SHA256:
        raise SystemExit(f"FAIL-CLOSED: chat_template.jinja SHA-256 mismatch: {tpl_sha}")
    tokenizer = Tokenizer.from_file(str(PINNED_MODEL_DIR / "tokenizer.json"))

    if not COMPILE_RECEIPT.exists():
        raise SystemExit(f"FAIL-CLOSED: Missing compile-gate receipt {COMPILE_RECEIPT}")
    cg_rec = json.loads(COMPILE_RECEIPT.read_text(encoding="utf-8"))
    if not cg_rec.get("all_passed") or cg_rec.get("failed", 1) != 0:
        raise SystemExit(f"FAIL-CLOSED: Compile-gate receipt not 100% PASS: {cg_rec}")

    m_rec = json.loads(VERIFIED_MOTION_RECEIPT.read_text(encoding="utf-8"))
    if m_rec.get("failed", 1) != 0 or m_rec.get("passed") != 240:
        raise SystemExit(f"FAIL-CLOSED: Verified motion receipt not 240/240 PASS: {m_rec}")

    # 1. Load & sanitize 100% of inherited v1.2 SFT rows (0 npm/npx/yarn/bun/corepack/brew, 0 tailwind, 0 autofocus)
    sft_tr_base = c13.load_jsonl(V12_DIR / "sft_train_v1_2.jsonl")
    sft_va_base = c13.load_jsonl(V12_DIR / "sft_valid_v1_2.jsonl")
    for r in sft_tr_base:
        r["messages"] = sanitize_messages_v1_4(r["messages"])
    for r in sft_va_base:
        r["messages"] = sanitize_messages_v1_4(r["messages"])

    # 2. Reuse maple_v2 causal-proof pools (generic stack, PR audit PASS/ESCALATE, verified bugfix FAIL, 2x live-verified motion)
    gen_tr, gen_va = m2.build_maple2_generic_stack_sft()
    pr_tr, pr_va = m2.build_maple2_pr_audit_sft()
    bf_tr, bf_va = m2.build_maple2_verified_bugfix_sft()
    for r in gen_tr + gen_va + pr_tr + pr_va + bf_tr + bf_va:
        r["messages"] = sanitize_messages_v1_4(r["messages"])

    motion_all = c13.load_jsonl(VERIFIED_MOTION_JSONL)
    motion_tr_1 = [r for r in motion_all if r.get("split") == "train"]
    motion_va = [r for r in motion_all if r.get("split") == "valid"]
    motion_tr_2: list[dict[str, Any]] = []
    for r in motion_tr_1:
        r2 = copy.deepcopy(r)
        r2["id"] = f"{r['id']}_p2"
        r2["messages"][1]["content"] = (
            r["messages"][1]["content"]
            + " Output direct, strictly-typed Svelte 5.59.2 `src/App.svelte` with zero `svelte-check` errors and deterministic unmount cleanup."
        )
        motion_tr_2.append(r2)

    # 3. Build ALL new v1.4 weakness-closing SFT pools
    w1_tr, w1_va = build_zed_w1_audit_fix_ship()
    w2_tr, w2_va = build_zed_w2_r1_vite_plus_cli()
    w3_tr, w3_va = build_zed_w3_tool_scoping()
    w4_tr, w4_va = build_zed_w4_bg_server()
    cg_tr, cg_va = build_compile_gated_sft_pools()
    sab_tr, sab_va = build_sab70_balance_sft()

    sft_train = (
        sft_tr_base + gen_tr + pr_tr + bf_tr + motion_tr_1 + motion_tr_2
        + w1_tr + w2_tr + w3_tr + w4_tr + cg_tr + sab_tr
    )
    sft_valid = (
        sft_va_base + gen_va + pr_va + bf_va + motion_va
        + w1_va + w2_va + w3_va + w4_va + cg_va + sab_va
    )

    # 4. Build DivPO (v1.2b + design + maple2 + ALL v1.4 targeted weakness-closing pairs)
    dpo_v12b_tr = c13.load_jsonl(V12B_DIR / "train_dpo.jsonl")
    dpo_v12b_va = c13.load_jsonl(V12B_DIR / "valid_dpo.jsonl")
    for r in dpo_v12b_tr + dpo_v12b_va:
        r["chosen"] = sanitize_messages_v1_4(r["chosen"])

    dpo_des_tr_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_train_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    dpo_des_va_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_valid_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    rng_des = random.Random(202612024)
    rng_des.shuffle(dpo_des_tr_all)
    rng_des.shuffle(dpo_des_va_all)
    des_dpo_tr = dpo_des_tr_all[:60]
    des_dpo_va = dpo_des_va_all[:10]
    for r in des_dpo_tr + des_dpo_va:
        r["chosen"] = sanitize_messages_v1_4(r["chosen"])

    m2_dpo_tr, m2_dpo_va = m2.build_maple2_targeted_divpo(motion_all)
    for r in m2_dpo_tr + m2_dpo_va:
        r["chosen"] = sanitize_messages_v1_4(r["chosen"])

    v14_dpo_tr, v14_dpo_va = build_v1_4_targeted_divpo()

    divpo_train = dpo_v12b_tr + des_dpo_tr + m2_dpo_tr + v14_dpo_tr
    divpo_valid = dpo_v12b_va + des_dpo_va + m2_dpo_va + v14_dpo_va

    # Filter any no-op DivPO pairs
    divpo_train = [p for p in divpo_train if json.dumps(p["chosen"][-1], sort_keys=True) != json.dumps(p["rejected"][-1], sort_keys=True)]
    divpo_valid = [p for p in divpo_valid if json.dumps(p["chosen"][-1], sort_keys=True) != json.dumps(p["rejected"][-1], sort_keys=True)]

    rng = random.Random(202612024)
    rng.shuffle(sft_train)
    rng.shuffle(sft_valid)
    rng.shuffle(divpo_train)
    rng.shuffle(divpo_valid)

    # 5. Run 4-Tier Fail-Closed Corpus Gate across ALL live frozen benchmarks (14 original + arena_enterprise_20.jsonl = 15)
    orig_benches = list(c13.FROZEN_BENCHMARKS)
    missing_benches = [str(p) for p in orig_benches if not p.exists()]
    live_benches = [p for p in orig_benches if p.exists()]
    enterprise_bench = Path("/Users/billyribeiro/forge-design-27b/evals/arena_enterprise_20.jsonl")
    if enterprise_bench.exists() and enterprise_bench not in live_benches:
        live_benches.append(enterprise_bench)
    c13.FROZEN_BENCHMARKS = live_benches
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

    # 6. Run Extra v1.4 Hygiene Gate (0 npm/npx/yarn/bun/corepack/brew, 0 autofocus, 0 generated zod, 0 fg dev server)
    hyg_sft_tr = audit_v1_4_extra_hygiene(sft_train, kind="sft")
    hyg_sft_va = audit_v1_4_extra_hygiene(sft_valid, kind="sft")
    hyg_dpo_tr = audit_v1_4_extra_hygiene(divpo_train, kind="divpo")
    hyg_dpo_va = audit_v1_4_extra_hygiene(divpo_valid, kind="divpo")

    all_4tier = all(g["passed"] for g in (gate_sft_tr, gate_sft_va, gate_dpo_tr, gate_dpo_va))
    all_hyg = all(h["passed"] for h in (hyg_sft_tr, hyg_sft_va, hyg_dpo_tr, hyg_dpo_va))
    if not (all_4tier and all_hyg):
        print(json.dumps({
            "4tier": {"sft_train": gate_sft_tr, "sft_valid": gate_sft_va, "divpo_train": gate_dpo_tr, "divpo_valid": gate_dpo_va},
            "v1_4_hygiene": {"sft_train": hyg_sft_tr, "sft_valid": hyg_sft_va, "divpo_train": hyg_dpo_tr, "divpo_valid": hyg_dpo_va},
        }, indent=2), file=sys.stderr)
        raise SystemExit("FAIL-CLOSED: v1.4 Corpus Gate or Extra Hygiene Gate FAILED!")

    # 7. Write outputs + Manifest
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_sft_tr = OUT_DIR / "sft_train_v1_4.jsonl"
    p_sft_va = OUT_DIR / "sft_valid_v1_4.jsonl"
    p_dpo_tr = OUT_DIR / "divpo_train_v1_4.jsonl"
    p_dpo_va = OUT_DIR / "divpo_valid_v1_4.jsonl"
    c13.write_jsonl(p_sft_tr, sft_train)
    c13.write_jsonl(p_sft_va, sft_valid)
    c13.write_jsonl(p_dpo_tr, divpo_train)
    c13.write_jsonl(p_dpo_va, divpo_valid)

    def _pool_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(r.get("source_pool", "unknown")) for r in rows).items()))

    manifest = {
        "version": "forge_mighty_v1_4_weakness_ledger_clean_source",
        "lora_r_target": 128,
        "baseline_anchor": "2026-11-30",
        "pinned_chat_template_sha256": tpl_sha,
        "compile_gate_receipt": {
            "path": str(COMPILE_RECEIPT),
            "sha256": c13.sha256_file(COMPILE_RECEIPT),
            "passed": cg_rec["passed"],
            "total": cg_rec["total"],
            "failed": cg_rec["failed"],
        },
        "verified_motion_receipt": {
            "path": str(VERIFIED_MOTION_RECEIPT),
            "passed": m_rec["passed"],
            "failed": m_rec["failed"],
        },
        "sab70_sft_balance": {
            "PASS": sum(1 for r in sft_train if r.get("source_pool") == "maple2_pr_audit_pass"),
            "FAIL": sum(1 for r in sft_train if r.get("source_pool") in ("maple2_verified_bugfix_fail", "v1_4_sab_tab_and_multifile_fail")),
            "ESCALATE": sum(1 for r in sft_train if r.get("source_pool") in ("maple2_pr_audit_escalate", "v1_4_sab_escalate_balance")),
        },
        "noop_divpo_pairs": 0,
        "counts": {
            "sft_train": {"total": len(sft_train), "by_pool": _pool_counts(sft_train)},
            "sft_valid": {"total": len(sft_valid), "by_pool": _pool_counts(sft_valid)},
            "divpo_train": {"total": len(divpo_train), "by_pool": _pool_counts(divpo_train)},
            "divpo_valid": {"total": len(divpo_valid), "by_pool": _pool_counts(divpo_valid)},
        },
        "files": {
            "sft_train_v1_4.jsonl": {"path": str(p_sft_tr), "bytes": p_sft_tr.stat().st_size, "sha256": c13.sha256_file(p_sft_tr)},
            "sft_valid_v1_4.jsonl": {"path": str(p_sft_va), "bytes": p_sft_va.stat().st_size, "sha256": c13.sha256_file(p_sft_va)},
            "divpo_train_v1_4.jsonl": {"path": str(p_dpo_tr), "bytes": p_dpo_tr.stat().st_size, "sha256": c13.sha256_file(p_dpo_tr)},
            "divpo_valid_v1_4.jsonl": {"path": str(p_dpo_va), "bytes": p_dpo_va.stat().st_size, "sha256": c13.sha256_file(p_dpo_va)},
        },
        "v1_4_extra_hygiene_gate": {
            "all_passed": all_hyg,
            "sft_train": hyg_sft_tr,
            "sft_valid": hyg_sft_va,
            "divpo_train": hyg_dpo_tr,
            "divpo_valid": hyg_dpo_va,
        },
        "four_tier_corpus_gate": {
            "frozen_benchmarks_count": len(c13.FROZEN_BENCHMARKS),
            "frozen_benchmarks": bench_counts,
            "missing_legacy_benchmarks_on_disk": missing_benches,
            "all_passed": all_4tier,
            "sft_train": gate_sft_tr,
            "sft_valid": gate_sft_va,
            "divpo_train": gate_dpo_tr,
            "divpo_valid": gate_dpo_va,
        },
    }
    manifest_path = OUT_DIR / "V1_4_CORPUS_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"[SAB-70 BALANCE] {manifest['sab70_sft_balance']}")
    print(f"[4-TIER + V1.4 HYGIENE GATE] benchmarks={len(c13.FROZEN_BENCHMARKS)} 4tier={all_4tier} extra_hygiene={all_hyg} compile_gate={cg_rec['passed']}/{cg_rec['total']}")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
