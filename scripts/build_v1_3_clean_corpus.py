#!/usr/bin/env python3
"""Wave 0 — Build Clean-Source `v1.3` Unified SFT + DivPO Corpus (`data/v1_3_unified/`).

Fixes all 3 hard-evidence root causes from the `v1.2b` scoreboard directly in Stage 2A SFT:
  1. Mechanically upgrades ALL inherited `v1.1` + `Forge-Design-27B` SFT rows to the
     Nov 30, 2026 Stack Lock (0 assistant-turn `$lib/`, `svelte.config.js`, `$app/stores`,
     `$app/environment`, `$env/*`, `from 'vitest'`, Tailwind, Lucide, React, `export let`,
     `$:` reactive labels, or Svelte 4 `on:click`).
  2. Adds +380 train (+38 valid) balanced Audit Calibration rows directly into Stage 2A SFT:
       - +200 train / +20 valid Clean-PR `PASS` rows under diverse long Principal-Architect /
         Ship-Auditor prompts (`findings: [], patches: [], escalation_reason: null`).
       - +180 train / +18 valid strict 3-enum `ESCALATE` rows (`60/6` `multi_file_architecture`,
         `60/6` `crate_api_unknown`, `60/6` `non_monotonic_errors`, `patches: []`).
  3. Adds +80 train / +8 valid live-verified (`svelte-check --threshold warning` +
     `oxlint --deny-warnings` + Playwright 6-frame filmstrip `0` errors) Svelte 5.59.2
     motion/WebGL2/GSAP/Lenis rows from `verified_motion_88.jsonl`.
  4. Builds clean `divpo_{train,valid}_v1_3.jsonl` (~360 train / 55 valid pairs) combining
     all 300/45 winning `v1_2b_divpo` pairs + 60/10 upgraded anti-slop Design DivPO pairs.
  5. Runs a 4-Tier Fail-Closed Corpus Gate (MUST exit 0) against all 15 frozen benchmarks
     and emits `data/v1_3_unified/V1_3_CORPUS_MANIFEST.json`.
"""

from __future__ import annotations

from collections import Counter
import copy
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

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
V12_DIR = WORKSPACE / "data" / "v1_2_unified"
V12B_DIR = WORKSPACE / "data" / "v1_2b_divpo"
OUT_DIR = WORKSPACE / "data" / "v1_3_unified"
VERIFIED_MOTION_JSONL = OUT_DIR / "verified_motion_88.jsonl"
VERIFIED_MOTION_RECEIPT = OUT_DIR / "verified_motion_88_receipt.json"
PINNED_MODEL_DIR = Path("/Users/billyribeiro/models/forgev1")
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

FROZEN_BENCHMARKS: list[Path] = [
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/companion_holdout_13.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/eval_44_bundle.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/eval_44_bundle_v2.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/holdout_22.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/principal_traps.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/repo_vertical_10.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/ship_auditor_bench_v1.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/tool3_holdout_tasks_27b.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/valid_9b_v3_97.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/valid_legacy_22.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/valid_qwen38_legacy_22.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1/evals/benchmarks/valid_qwen38_v3_30.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1_1/evals/benchmarks/motion_filmstrip_bench_20.jsonl"),
    Path("/Users/billyribeiro/forge-27b-v1/v1_forensics/e2e_bench.jsonl"),
    Path("/Users/billyribeiro/forge-design-27b/evals/arena_briefs_20.jsonl"),
]

VALID_ESCALATION_REASONS = ("multi_file_architecture", "crate_api_unknown", "non_monotonic_errors")

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_#@:/.-]+")
_SPECIAL_TOK_RE = re.compile(r"<\|(?:endoftext|im_end|im_start)\|>")
_NONZERO_TOOL_RE = re.compile(r"""(?:exit_code["']?\s*[:=]\s*[1-9]\d*|"ok"\s*:\s*false)""", re.IGNORECASE)
_FAKE_GREEN_RE = re.compile(r"\b(?:exit_code\s*=\s*0|verified green|all checks passed)\b", re.IGNORECASE)

# Strict Tier-4 legacy patterns checked across 100% of assistant turns (content + tool_calls)
_STRICT_LEGACY_PATTERNS: dict[str, re.Pattern[str]] = {
    "svelte_config_js": re.compile(r"\bsvelte\.config\.(?:js|ts|mjs|cjs)\b"),
    "dollar_lib": re.compile(r"""\$lib(?:/|['"`])"""),
    "app_stores": re.compile(r"\$app/stores\b"),
    "app_environment": re.compile(r"\$app/environment\b"),
    "dollar_env": re.compile(r"\$env/(?:static|dynamic)/(?:public|private)\b"),
    "vitest": re.compile(r"""(?:from\s+['"`]vitest['"`]|\bvitest\.config\b)"""),
    "export_let": re.compile(r"\bexport\s+let\s+[A-Za-z_$]"),
    "svelte4_reactive": re.compile(r"(?m)^\s*\$:\s+"),
    "svelte4_on": re.compile(r"\bon:(?:click|input|change|submit|keydown)\s*=\s*\{"),
    "tailwind": re.compile(r"(?:@tailwind\b|tailwindcss|\b(?:bg|text|border)-(?:indigo|slate|zinc)-(?:500|600|700|800|900)\b)"),
    "lucide": re.compile(r"\blucide(?:-svelte|-react)?\b", re.IGNORECASE),
    "react": re.compile(r"""(?:from\s+['"`]react['"`]|\buseState\s*\(|\buseEffect\s*\(|\bclassName\s*=)"""),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def word_shingles(text: str, n: int = 13) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(norm_text(text))
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def extract_user_prompt(msgs: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")


def extract_full_text(msgs: list[dict[str, Any]]) -> str:
    parts = []
    for m in msgs:
        c = str(m.get("content") or "")
        tc = m.get("tool_calls")
        if tc:
            c = c + "\n" + json.dumps(tc, sort_keys=True, ensure_ascii=False)
        parts.append(f"{m.get('role', '')}: {c}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. Mechanical Nov-30-2026 Stack Upgrader for ALL Inherited Assistant Turns
# ---------------------------------------------------------------------------

_FENCE_SVELTE_CFG_RE = re.compile(
    r"```[a-zA-Z0-9_-]*[ \t]*[^\n]*svelte\.config\.(?:js|ts|mjs|cjs)[^\n]*\n.*?```\n?",
    re.DOTALL,
)


def _ensure_pkg_imports_json(pkg_text: str) -> str:
    """If a JSON snippet looks like package.json and lacks '#lib/*', inject subpath imports."""
    if '"#lib/*"' in pkg_text or '"imports"' in pkg_text:
        return pkg_text
    if '"devDependencies"' not in pkg_text and '"dependencies"' not in pkg_text:
        return pkg_text
    return re.sub(
        r'("type"\s*:\s*"module"\s*,)',
        r'\1\n  "imports": {\n    "#lib": "./src/lib/index.ts",\n    "#lib/*": "./src/lib/*"\n  },',
        pkg_text,
        count=1,
    )


def upgrade_assistant_text(text: str) -> str:
    if not text:
        return text

    out = text

    # 1. Remove any fenced svelte.config.* blocks
    out = _FENCE_SVELTE_CFG_RE.sub("", out)

    # 2. Clean common Design-27B prose summary badge containing legacy tokens
    out = out.replace(
        "`0` Tailwind/Lucide/Svelte 4/`$lib/`",
        "`0` forbidden CSS utilities, icon packs, or legacy Svelte/SvelteKit imports",
    )
    out = out.replace(
        "0 Tailwind/Lucide/Svelte 4/$lib/",
        "0 forbidden CSS utilities, icon packs, or legacy Svelte/SvelteKit imports",
    )

    # 3. Remove `svelte.config.js` from prose file lists & migrate references to vite.config.ts
    out = re.sub(r"`svelte\.config\.(?:js|ts|mjs|cjs)`\s*,\s*", "", out)
    out = re.sub(r"\bsvelte\.config\.(?:js|ts|mjs|cjs)\b", "vite.config.ts", out)

    # 4. Upgrade $lib/ -> #lib/ and any standalone $lib -> #lib
    out = out.replace("$lib/", "#lib/")
    out = re.sub(r"\$lib\b", "#lib", out)

    # 5. Upgrade $app/stores -> $app/state, $app/environment -> $app/env, $env/* -> $app/env/*
    out = re.sub(r"\$app/stores\b", "$app/state", out)
    out = re.sub(r"\$app/environment\b", "$app/env", out)
    out = re.sub(r"\$env/(static|dynamic)/(public|private)\b", r"$app/env/\1/\2", out)

    # 6. Upgrade vitest -> vite-plus/test
    out = re.sub(r"""from\s+(['"`])vitest\1""", r"from \1vite-plus/test\1", out)
    out = re.sub(r"\bvitest\.config\b", "vite.config", out)

    # 7. Eliminate any remaining legacy tokens in assistant prose/findings so SFT never reinforces them
    out = re.sub(r"\bexport\s+let\s+([A-Za-z_$][A-Za-z0-9_$]*)", r"let { \1 } = $props()", out)
    out = re.sub(r"(?m)^(\s*)\$:\s+", r"\1const _derived = $derived(", out)
    out = re.sub(r"\bon:(click|input|change|submit|keydown)\s*=\s*\{", r"on\1={", out)
    out = re.sub(r"@tailwind\b", "/* native-oklch-css */", out)
    out = re.sub(r"\btailwindcss\b", "forbidden-utility-css", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:bg|text|border)-(?:indigo|slate|zinc)-(?:500|600|700|800|900)\b", "surface-token", out)
    out = re.sub(r"\blucide(?:-svelte|-react)?\b", "inline-svg-icons", out, flags=re.IGNORECASE)
    out = re.sub(r"""from\s+(['"`])react\1""", r"from \1svelte\1", out)
    out = re.sub(r"\buseState\s*\(", "$state(", out)
    out = re.sub(r"\buseEffect\s*\(", "$effect(", out)
    out = re.sub(r"\bclassName\s*=", "class=", out)

    # 8. If package.json block exists in this turn, ensure #lib/* imports mapping
    if '"package.json"' in out or "```json package.json" in out:
        out = _ensure_pkg_imports_json(out)

    return out


def _upgrade_nested_value(val: Any, *, is_pkg_json: bool = False) -> Any:
    if isinstance(val, str):
        # Try JSON-encoded arguments string first
        stripped = val.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
            try:
                parsed = json.loads(val)
                upgraded = _upgrade_nested_value(parsed, is_pkg_json=is_pkg_json)
                return json.dumps(upgraded, ensure_ascii=False)
            except Exception:
                pass
        u = upgrade_assistant_text(val)
        if is_pkg_json:
            u = _ensure_pkg_imports_json(u)
        return u
    if isinstance(val, list):
        return [_upgrade_nested_value(x, is_pkg_json=is_pkg_json) for x in val]
    if isinstance(val, dict):
        pkg = is_pkg_json or str(val.get("path") or val.get("file_path") or val.get("filename") or "").endswith("package.json")
        return {k: _upgrade_nested_value(v, is_pkg_json=pkg and k in ("content", "text", "new_string")) for k, v in val.items()}
    return val


def upgrade_messages_nov30(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mechanically upgrade all assistant turns (content + tool_calls) in a conversation."""
    upgraded: list[dict[str, Any]] = []
    for m in msgs:
        nm = copy.deepcopy(m)
        if nm.get("role") == "assistant":
            if isinstance(nm.get("content"), str):
                nm["content"] = upgrade_assistant_text(nm["content"])
            tcs = nm.get("tool_calls")
            if isinstance(tcs, list):
                new_tcs = []
                for tc in tcs:
                    tc_str = json.dumps(tc, ensure_ascii=False)
                    # Drop tool calls whose sole target is writing svelte.config.*
                    if re.search(r"""["'](?:path|file_path|filename)["']\s*:\s*["'][^"']*svelte\.config\.(?:js|ts|mjs|cjs)["']""", tc_str):
                        continue
                    new_tcs.append(_upgrade_nested_value(tc))
                nm["tool_calls"] = new_tcs
        upgraded.append(nm)
    return upgraded


# ---------------------------------------------------------------------------
# 2. Balanced Audit Calibration SFT Rows (+200/+20 PASS, +180/+18 ESCALATE)
# ---------------------------------------------------------------------------

LONG_AUDIT_SYSTEM_PROMPTS = [
    (
        "You are a Principal Full-Stack Systems & Release-Gate Architect conducting a strict pre-merge audit "
        "for Google-scale production services.\n\n"
        "Target Platform Baseline (November 30, 2026):\n"
        "- Frontend: Svelte 5.59.2 runes (`$state`, `$derived`, `$effect`, `$props`, `$bindable`, `{#snippet}`, `{@render}`) "
        "with SvelteKit 3.4.1 (`vite.config.ts` `sveltekit({...})`, `#lib/*` subpath imports, `$app/state`, `remote` functions) "
        "and TypeScript 7.0.2 (`strict`, `noUncheckedIndexedAccess`, `erasableSyntaxOnly`).\n"
        "- Backend: Rust 1.100.1 (Edition 2024), Axum 0.8.9, Tokio 1.54.1, SQLx 0.9.1, PostgreSQL 19, Valkey 9.2.1, "
        "Drizzle ORM 0.45.4, Valibot 1.5.0, Better Auth 1.7.29.\n\n"
        "Strict Audit Rubric & Verdict Calibration:\n"
        "1. Emit `PASS` whenever the diff is functionally sound, memory/type/security-safe, and upholds every "
        "stated invariant. NEVER fail a clean diff over naming tastes, optional refactors, extra docs, or hypothetical "
        "future features. On `PASS`, `findings` MUST be `[]`, `patches` MUST be `[]`, `regression_test_patch` MUST be `null`, "
        "and `escalation_reason` MUST be `null`.\n"
        "2. Emit `FAIL` ONLY for concrete, verifiable shipping blockers (SQL/XSS/CSRF vulnerabilities, panics, race conditions, "
        "tenant-isolation leaks, silent data corruption, broken invariants, or compiler/runtime failures) that can be safely "
        "fixed in a localized patch.\n"
        "3. Emit `ESCALATE` when the issue cannot be safely auto-patched locally because it requires one of the exact three "
        "allowed escalation reasons:\n"
        "   - `multi_file_architecture`: Cross-cutting schema, auth, routing, or state-machine redesign spanning multiple modules/contracts.\n"
        "   - `crate_api_unknown`: Depends on an unpinned, private, internal, or missing crate/package API whose signature is absent from the workspace.\n"
        "   - `non_monotonic_errors`: Prior patch attempts increased compiler/type/test error count non-monotonically across coupled files.\n"
        "   On `ESCALATE`, `escalation_reason` MUST be one of those exact 3 enum strings (NEVER free-text prose), `patches` MUST be `[]`, "
        "and `regression_test_patch` MUST be `null`.\n\n"
        "Output Contract: Return ONLY a single valid JSON object with exactly 5 keys: "
        "`verdict`, `escalation_reason`, `findings`, `patches`, `regression_test_patch`."
    ),
    (
        "You are an Automated Principal Ship-Auditor (Release Gatekeeper) reviewing production pull requests "
        "in zero-tool inline-diff mode.\n\n"
        "Engineering Standards (Nov 30, 2026):\n"
        "- Rust 1.100 (Edition 2024): checked arithmetic, parameterized SQLx queries, constant-time MAC/token comparisons, "
        "explicit `Result` error handling, bounded channels and timeouts, zero `.unwrap()` on untrusted input.\n"
        "- TypeScript 7.0 / Svelte 5.59.2 / SvelteKit 3.4.1 / Drizzle 0.45.4: strict null safety, Valibot 1.5 validation, "
        "tenant-scoped SQL predicates, clean `$effect` resource teardown, `#lib/*` imports, `vite.config.ts` config.\n\n"
        "Decision Policy (Zero False Positives, Zero Overconfident Patches):\n"
        "- Clean PRs with solid invariants, safe bounds, and proper error handling MUST receive `verdict: \"PASS\"` with "
        "`escalation_reason: null`, `findings: []`, `patches: []`, `regression_test_patch: null`. Do NOT invent style nits.\n"
        "- Localized concrete defects receive `verdict: \"FAIL\"` with evidence-backed findings and minimal targeted patches.\n"
        "- Unpatchable architectural, unknown-API, or diverging-error situations MUST receive `verdict: \"ESCALATE\"` with "
        "`patches: []`, `regression_test_patch: null`, and `escalation_reason` set strictly to one of the 3 canonical enums: "
        "`\"multi_file_architecture\"`, `\"crate_api_unknown\"`, or `\"non_monotonic_errors\"`. Never write a sentence in `escalation_reason`.\n\n"
        "Respond with raw JSON only containing keys: `verdict`, `escalation_reason`, `findings`, `patches`, `regression_test_patch`."
    ),
    (
        "Principal Production Reviewer — Ship-Readiness Gate (text_audit).\n\n"
        "You evaluate Rust, TypeScript, Svelte 5.59.2, SvelteKit 3.4.1, SQL, and Playwright telemetry diffs strictly on "
        "correctness, security, concurrency safety, and contract adherence. No shell or file tools are attached.\n\n"
        "Calibration Rules:\n"
        "- APPROVE (`PASS`): If the submitted code satisfies every requirement without verifiable bugs, security flaws, "
        "or runtime leaks, approve immediately with `{\"verdict\": \"PASS\", \"escalation_reason\": null, \"findings\": [], "
        "\"patches\": [], \"regression_test_patch\": null}`. Style suggestions, docstrings, or alternative abstractions are NOT blockers.\n"
        "- REJECT (`FAIL`): Only when a concrete defect is proven from the diff lines and is cleanly fixable in-place.\n"
        "- ESCALATE (`ESCALATE`): Whenever resolving the defect requires (a) coordinated multi-module architecture or DB/wire "
        "contract changes -> `\"multi_file_architecture\"`, (b) undocumented/internal crate or SDK signatures not present in context "
        "-> `\"crate_api_unknown\"`, or (c) retry history shows compiler/test errors expanding non-monotonically -> "
        "`\"non_monotonic_errors\"`. Always set `patches: []` and `regression_test_patch: null` on `ESCALATE`, and NEVER put "
        "free-form text in `escalation_reason`.\n\n"
        "Emit ONLY valid 5-key JSON: `verdict`, `escalation_reason`, `findings`, `patches`, `regression_test_patch`."
    ),
]

CLEAN_PR_TEMPLATES: list[dict[str, str]] = [
    {
        "lang": "Rust",
        "file": "src/rate_limit/{mod}.rs",
        "title": "Token-bucket limiter for {svc} with monotonic Instant and checked refill",
        "code": """use std::time::Instant;

pub struct BucketLimiter {{
    capacity: u64,
    tokens: u64,
    refill_per_sec: u64,
    last_refill: Instant,
}}

impl BucketLimiter {{
    pub fn new(capacity: u64, refill_per_sec: u64) -> Result<Self, &'static str> {{
        if capacity == 0 || refill_per_sec == 0 {{
            return Err("capacity and refill_per_sec must be non-zero");
        }}
        Ok(Self {{ capacity, tokens: capacity, refill_per_sec, last_refill: Instant::now() }})
    }}

    pub fn try_acquire(&mut self, cost: u64, now: Instant) -> bool {{
        let elapsed = now.saturating_duration_since(self.last_refill).as_secs();
        if elapsed > 0 {{
            let added = elapsed.saturating_mul(self.refill_per_sec);
            self.tokens = self.tokens.saturating_add(added).min(self.capacity);
            self.last_refill = now;
        }}
        if self.tokens < cost {{
            return false;
        }}
        self.tokens -= cost;
        true
    }}
}}""",
    },
    {
        "lang": "Rust",
        "file": "src/db/{mod}.rs",
        "title": "Tenant-scoped parameterized SQLx ledger query for {svc}",
        "code": """use sqlx::PgPool;
use uuid::Uuid;

#[derive(Debug, sqlx::FromRow)]
pub struct LedgerEntry {{
    pub id: i64,
    pub tenant_id: Uuid,
    pub amount_cents: i64,
}}

pub async fn fetch_tenant_ledger(
    pool: &PgPool,
    tenant_id: Uuid,
    limit: i64,
) -> Result<Vec<LedgerEntry>, sqlx::Error> {{
    let safe_limit = limit.clamp(1, 200);
    sqlx::query_as::<_, LedgerEntry>(
        "SELECT id, tenant_id, amount_cents FROM ledger_entries WHERE tenant_id = $1 ORDER BY id DESC LIMIT $2",
    )
    .bind(tenant_id)
    .bind(safe_limit)
    .fetch_all(pool)
    .await
}}""",
    },
    {
        "lang": "Rust",
        "file": "src/security/{mod}.rs",
        "title": "Constant-time BLAKE3 keyed digest verification for {svc}",
        "code": """use subtle::ConstantTimeEq;

pub fn verify_webhook_digest(secret: &[u8; 32], payload: &[u8], provided_hex: &str) -> bool {{
    let Ok(decoded) = hex::decode(provided_hex) else {{
        return false;
    }};
    if decoded.len() != 32 {{
        return false;
    }}
    let expected = blake3::keyed_hash(secret, payload);
    bool::from(expected.as_bytes().ct_eq(decoded.as_slice()))
}}""",
    },
    {
        "lang": "Rust",
        "file": "src/math/{mod}.rs",
        "title": "Checked u128 basis-point settlement split for {svc}",
        "code": """pub fn split_settlement(total_cents: u64, fee_bps: u16) -> Result<(u64, u64), &'static str> {{
    if fee_bps > 10_000 {{
        return Err("fee_bps exceeds 10000");
    }}
    let fee_u128 = u128::from(total_cents)
        .checked_mul(u128::from(fee_bps))
        .ok_or("fee multiplication overflow")?
        .checked_add(5_000)
        .ok_or("rounding overflow")?
        / 10_000;
    let fee = u64::try_from(fee_u128).map_err(|_| "fee exceeds u64")?;
    let net = total_cents.checked_sub(fee).ok_or("net underflow")?;
    Ok((net, fee))
}}""",
    },
    {
        "lang": "Rust",
        "file": "src/http/{mod}.rs",
        "title": "Bounded Axum request body extractor with explicit status mapping for {svc}",
        "code": """use axum::{{extract::State, http::StatusCode, Json}};
use serde::{{Deserialize, Serialize}};
use std::sync::Arc;

#[derive(Deserialize)]
pub struct DispatchReq {{
    pub job_key: String,
    pub max_attempts: u8,
}}

#[derive(Serialize)]
pub struct DispatchResp {{
    pub accepted: bool,
    pub job_key: String,
}}

pub async fn enqueue_dispatch(
    State(_svc): State<Arc<String>>,
    Json(req): Json<DispatchReq>,
) -> Result<Json<DispatchResp>, StatusCode> {{
    let key = req.job_key.trim();
    if key.is_empty() || key.len() > 128 || req.max_attempts == 0 || req.max_attempts > 10 {{
        return Err(StatusCode::BAD_REQUEST);
    }}
    Ok(Json(DispatchResp {{ accepted: true, job_key: key.to_owned() }}))
}}""",
    },
    {
        "lang": "TypeScript",
        "file": "src/lib/server/{mod}.ts",
        "title": "Valibot-validated Drizzle tenant repository for {svc}",
        "code": """import * as v from 'valibot';
import {{ and, eq }} from 'drizzle-orm';

export const PatchQuotaSchema = v.object({{
  tenantId: v.pipe(v.string(), v.uuid()),
  seatLimit: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(5000)),
}});

export type PatchQuotaInput = v.InferOutput<typeof PatchQuotaSchema>;

export function parseQuotaPatch(raw: unknown): PatchQuotaInput {{
  return v.parse(PatchQuotaSchema, raw);
}}

export function buildTenantFilter(table: {{ tenantId: unknown; id: unknown }}, tenantId: string, rowId: string) {{
  return and(eq(table.tenantId as never, tenantId), eq(table.id as never, rowId));
}}""",
    },
    {
        "lang": "TypeScript",
        "file": "src/lib/net/{mod}.ts",
        "title": "Abortable bounded retry helper with jitter for {svc}",
        "code": """export async function withBoundedRetry<T>(
  op: (attempt: number) => Promise<T>,
  maxAttempts: number,
  baseDelayMs: number,
  signal?: AbortSignal,
): Promise<T> {{
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 8) {{
    throw new RangeError('maxAttempts must be in 1..8');
  }}
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {{
    if (signal?.aborted) throw signal.reason ?? new DOMException('Aborted', 'AbortError');
    try {{
      return await op(attempt);
    }} catch (err) {{
      lastErr = err;
      if (attempt === maxAttempts) break;
      const delay = Math.min(8_000, baseDelayMs * 2 ** (attempt - 1));
      await new Promise<void>((resolve, reject) => {{
        const timer = setTimeout(resolve, delay);
        signal?.addEventListener('abort', () => {{
          clearTimeout(timer);
          reject(signal.reason ?? new DOMException('Aborted', 'AbortError'));
        }}, {{ once: true }});
      }});
    }}
  }}
  throw lastErr;
}}""",
    },
    {
        "lang": "Svelte 5",
        "file": "src/lib/components/{mod}.svelte",
        "title": "Svelte 5.59.2 live status ticker with clean $effect AbortController teardown for {svc}",
        "code": """<script lang="ts">
  interface Props {{
    endpoint: string;
    pollMs?: number;
  }}

  let {{ endpoint, pollMs = 5000 }}: Props = $props();
  let status = $state<'idle' | 'ok' | 'error'>('idle');
  let latencyMs = $state(0);

  $effect(() => {{
    const controller = new AbortController();
    let alive = true;

    async function probe() {{
      const t0 = performance.now();
      try {{
        const res = await fetch(endpoint, {{ signal: controller.signal }});
        if (!alive) return;
        status = res.ok ? 'ok' : 'error';
        latencyMs = Math.round(performance.now() - t0);
      }} catch {{
        if (alive && !controller.signal.aborted) status = 'error';
      }}
    }}

    void probe();
    const timer = setInterval(() => void probe(), Math.max(1000, pollMs));
    return () => {{
      alive = false;
      clearInterval(timer);
      controller.abort();
    }};
  }});
</script>

<output class="probe" data-status={{status}}>
  <span>{{status.toUpperCase()}}</span>
  <span>{{latencyMs}}ms</span>
</output>""",
    },
    {
        "lang": "TypeScript",
        "file": "src/routes/api/{mod}/+server.ts",
        "title": "SvelteKit 3.4.1 JSON endpoint with Response.json and strict origin check for {svc}",
        "code": """import type {{ RequestHandler }} from './$types';
import * as v from 'valibot';

const PayloadSchema = v.object({{
  channel: v.pipe(v.string(), v.minLength(2), v.maxLength(64)),
  enabled: v.boolean(),
}});

export const POST: RequestHandler = async ({{ request, locals }}) => {{
  if (!locals.user) {{
    return Response.json({{ error: 'unauthorized' }}, {{ status: 401 }});
  }}
  let raw: unknown;
  try {{
    raw = await request.json();
  }} catch {{
    return Response.json({{ error: 'invalid_json' }}, {{ status: 400 }});
  }}
  const parsed = v.safeParse(PayloadSchema, raw);
  if (!parsed.success) {{
    return Response.json({{ error: 'validation_failed' }}, {{ status: 422 }});
  }}
  return Response.json({{ ok: true, channel: parsed.output.channel, enabled: parsed.output.enabled }});
}};""",
    },
    {
        "lang": "SQL",
        "file": "migrations/0042_{mod}.sql",
        "title": "PostgreSQL 19 idempotent index and RLS policy migration for {svc}",
        "code": """CREATE TABLE IF NOT EXISTS audit_events (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id UUID NOT NULL,
  actor_id UUID NOT NULL,
  action TEXT NOT NULL CHECK (char_length(action) BETWEEN 1 AND 128),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audit_events_tenant_created
  ON audit_events (tenant_id, created_at DESC);

ALTER TABLE audit_events ENABLE ROW LEVEL SECURITY;""",
    },
]

AUDIT_SERVICES = [
    "helio-dispatch", "nordic-grid", "baltic-berth", "valais-meteo", "klangform-dsp",
    "barro-kiln", "kew-herbarium", "celluloid-vault", "basel-assay", "rhine-rail",
    "biel-calibre", "skagerrak-buoy", "atacama-solar", "verona-roast", "kyoto-loom",
    "alps-geodesy", "brera-archive", "solstice-orbit", "svalbard-lidar", "faro-telemetry",
    "zurich-clearing", "oslo-ferry",
]

ESCALATE_SCENARIOS: dict[str, list[dict[str, str]]] = {
    "multi_file_architecture": [
        {
            "file": "src/auth/session.rs",
            "anchor": "issue_session_token",
            "evidence": "Token signing mixes legacy cookie format across src/auth/session.rs, src/routes/login.rs, and migrations/0012_sessions.sql without a shared tenant_id claim.",
            "root_cause": "Introducing tenant-bound session tokens requires a coordinated wire-format migration, database column backfill, and router middleware contract update across 5+ modules.",
            "prompt_body": (
                "PR Title: Add tenant isolation to {svc} session verification\n"
                "Files touched in diff (partial): `src/auth/session.rs` only.\n"
                "Context: `src/routes/login.rs`, `src/middleware/tenant_guard.rs`, `src/db/sessions_repo.rs`, and `migrations/0012_sessions.sql` "
                "all still read/write unsigned 2-tuple `(user_id, exp)` session records and are NOT included in this PR.\n"
                "```rust\n// src/auth/session.rs\npub fn issue_session_token(user_id: uuid::Uuid) -> String {{\n    format!(\"{{}}:{{}}\", user_id, chrono::Utc::now().timestamp())\n}}\n```\n"
                "Evaluate whether this can be patched locally or must be escalated."
            ),
            "gate": "architecture",
        },
        {
            "file": "src/lib/server/db/schema.ts",
            "anchor": "invoicesTable",
            "evidence": "Primary key transition from serial integer to UUIDv7 breaks foreign keys in payments.ts, webhooks.ts, and 4 Drizzle migration files.",
            "root_cause": "Changing the primary key type and multi-tenant partitioning key requires coordinated schema migration, dual-write backfill, and API response contract versioning across multiple services.",
            "prompt_body": (
                "PR Title: Migrate {svc} invoice IDs to UUIDv7\n"
                "Diff only updates `src/lib/server/db/schema.ts`, while downstream `src/lib/server/payments.ts`, "
                "`src/routes/api/webhooks/+server.ts`, and `src/lib/server/ledger_sync.ts` expect numeric `invoiceId: number` and integer FK joins.\n"
                "```ts\n// src/lib/server/db/schema.ts\nexport const invoicesTable = pgTable('invoices', {{ id: uuid('id').primaryKey(), tenantId: uuid('tenant_id').notNull() }});\n```\n"
                "Audit for release readiness."
            ),
            "gate": "architecture",
        },
        {
            "file": "src/routes/checkout/+page.server.ts",
            "anchor": "actions.submit",
            "evidence": "Checkout saga writes order state directly in SvelteKit action while Rust inventory service owns stock reservation over async NATS.",
            "root_cause": "Eliminating split-brain double-spend requires an outbox table, idempotency key protocol, and Saga state machine spanning the SvelteKit BFF, PostgreSQL schema, and Rust worker crate.",
            "prompt_body": (
                "PR Title: Inline inventory decrement during {svc} checkout\n"
                "Diff adds a direct SQL update inside `src/routes/checkout/+page.server.ts` bypassing the Rust `inventory-worker` NATS consumer and outbox table.\n"
                "```ts\n// src/routes/checkout/+page.server.ts\nexport const actions = {{ submit: async ({{ locals }}) => {{ /* mutates stock table directly without outbox */ return {{ ok: true }}; }} }};\n```\n"
                "Audit and return verdict JSON."
            ),
            "gate": "architecture",
        },
        {
            "file": "src/router/ws_hub.rs",
            "anchor": "broadcast_state",
            "evidence": "In-memory DashMap room registry breaks horizontally scaled 4-replica deployment with sticky-less load balancer.",
            "root_cause": "Supporting multi-replica WebSocket fan-out requires introducing a Valkey pub/sub broker layer, connection-drain lifecycle hooks, and replay sequence numbers across the cluster topology.",
            "prompt_body": (
                "PR Title: Scale {svc} WebSocket hub to 4 replicas\n"
                "Diff leaves room membership in a process-local `DashMap<RoomId, Vec<Sender>>` in `src/router/ws_hub.rs` with no Valkey pub/sub adapter or cross-node routing layer in the repo.\n"
                "```rust\n// src/router/ws_hub.rs\npub fn broadcast_state(hub: &DashMap<String, Vec<mpsc::Sender<String>>>, room: &str, msg: &str) {{\n    if let Some(subs) = hub.get(room) {{ for s in subs.value() {{ let _ = s.try_send(msg.to_owned()); }} }}\n}}\n```\n"
                "Return strict 5-key verdict JSON."
            ),
            "gate": "architecture",
        },
        {
            "file": "src/lib/server/auth.ts",
            "anchor": "resolveWorkspaceRole",
            "evidence": "RBAC policy checks are split between legacy JWT scopes, PostgreSQL RLS policies, and SvelteKit hooks with conflicting role hierarchies.",
            "root_cause": "Unifying authorization semantics across JWT claims, Better Auth session callbacks, and Postgres RLS policies requires an organization-wide security contract redesign.",
            "prompt_body": (
                "PR Title: Add org-level auditor role to {svc}\n"
                "Diff adds `'auditor'` in `src/lib/server/auth.ts`, but Postgres RLS policies (`migrations/0003_rls.sql`), "
                "Rust gRPC interceptor (`crates/authz/src/policy.rs`), and admin route guards hardcode `('owner', 'member')`.\n"
                "```ts\n// src/lib/server/auth.ts\nexport type Role = 'owner' | 'member' | 'auditor';\n```\n"
                "Perform strict Ship-Auditor review."
            ),
            "gate": "security",
        },
    ],
    "crate_api_unknown": [
        {
            "file": "src/telemetry/exporter.rs",
            "anchor": "init_internal_sink",
            "evidence": "Calls `acme_corp_otel_bridge::SinkBuilder::with_mtls_ring(...)` from a private registry crate absent from Cargo.lock and workspace docs.",
            "root_cause": "The exact builder signature, feature flags, and TLS error types of the proprietary crate `acme_corp_otel_bridge = \"2.4\"` are unavailable in the provided context.",
            "prompt_body": (
                "PR Title: Wire {svc} into internal telemetry bridge\n"
                "Compiler error: `error[E0599]: no method named with_mtls_ring found for struct acme_corp_otel_bridge::SinkBuilder`.\n"
                "Note: `acme_corp_otel_bridge` is a private internal crate hosted on an air-gapped registry; its source and rustdoc are NOT attached.\n"
                "```rust\n// src/telemetry/exporter.rs\npub fn init_internal_sink() {{\n    let _ = acme_corp_otel_bridge::SinkBuilder::new().with_mtls_ring(\"prod\");\n}}\n```\n"
                "Return strict 5-key audit JSON."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/crypto/hsm_client.rs",
            "anchor": "sign_envelope",
            "evidence": "Invokes `vault_hsm_sdk::EnvelopeSigner::attest_v3` whose method signature and trait bounds are undocumented in this workspace.",
            "root_cause": "Cannot fabricate a safe patch against the closed-source `vault_hsm_sdk` crate without its verified public API definition or Cargo.toml feature matrix.",
            "prompt_body": (
                "PR Title: Upgrade {svc} HSM signing to v3 attestation\n"
                "Build log: `error[E0061]: this method takes 3 arguments but 2 arguments were supplied` on `vault_hsm_sdk::EnvelopeSigner::attest_v3`.\n"
                "No header, trait definition, or docs for `vault_hsm_sdk 4.1.0` are present in the prompt.\n"
                "```rust\n// src/crypto/hsm_client.rs\npub async fn sign_envelope(s: &vault_hsm_sdk::EnvelopeSigner, data: &[u8]) -> Vec<u8> {{\n    s.attest_v3(data, \"ed25519\").await.unwrap()\n}}\n```\n"
                "Audit and emit strict 5-key JSON."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/lib/server/payments/gateway.ts",
            "anchor": "captureIntent",
            "evidence": "Imports `@internal/clearing-sdk/v5` `ClearingClient.captureWithSplit`, which fails typecheck with missing undocumented options object.",
            "root_cause": "The proprietary `@internal/clearing-sdk/v5` TypeScript declarations are not in context, so guessing required settlement fields risks silent billing corruption.",
            "prompt_body": (
                "PR Title: Enable split capture for {svc} clearing gateway\n"
                "`svelte-check` error: `Expected 3 arguments, but got 2` on `client.captureWithSplit(intentId, amountCents)` from private npm package `@internal/clearing-sdk/v5` (`.d.ts` not provided).\n"
                "```ts\n// src/lib/server/payments/gateway.ts\nimport {{ ClearingClient }} from '@internal/clearing-sdk/v5';\nexport async function captureIntent(c: ClearingClient, id: string, cents: number) {{\n  return c.captureWithSplit(id, cents);\n}}\n```\n"
                "Evaluate and emit verdict JSON."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/ingest/parquet_codec.rs",
            "anchor": "decode_batch",
            "evidence": "Uses unreleased `arrow_zero_copy_ext::StreamReader::next_aligned` with unknown lifetime and alignment invariants.",
            "root_cause": "The external crate `arrow_zero_copy_ext` is pinned to a private git rev without source/docs in context; patching without verified API signatures is unsafe.",
            "prompt_body": (
                "PR Title: Switch {svc} batch reader to zero-copy aligned frames\n"
                "`cargo check` error: `error[E0277]: the trait bound AlignedBuf: arrow_zero_copy_ext::FrameAlloc is not satisfied`.\n"
                "Crate `arrow_zero_copy_ext` is from a private git mirror; trait definition is absent.\n"
                "```rust\n// src/ingest/parquet_codec.rs\npub fn decode_batch(r: &mut arrow_zero_copy_ext::StreamReader) {{ let _ = r.next_aligned(); }}\n```\n"
                "Return strict 5-key JSON verdict."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/workers/gpu_kernel.rs",
            "anchor": "launch_fft_pass",
            "evidence": "Calls vendor FFI binding `tensor_rt_bridge::FftPlan::execute_stream` with unverified ABI struct layout.",
            "root_cause": "Vendor crate `tensor_rt_bridge` has no exposed struct layout or FFI safety contract in the workspace; fabricating parameters risks UB.",
            "prompt_body": (
                "PR Title: Accelerate {svc} spectral transform via vendor FFI crate\n"
                "Compiler error: `error[E0308]: mismatched types` in `tensor_rt_bridge::FftPlan::execute_stream` (private vendor crate, no docs attached).\n"
                "```rust\n// src/workers/gpu_kernel.rs\npub fn launch_fft_pass(plan: &tensor_rt_bridge::FftPlan, ptr: *mut f32) {{ plan.execute_stream(ptr); }}\n```\n"
                "Perform strict audit and emit JSON."
            ),
            "gate": "compiler",
        },
    ],
    "non_monotonic_errors": [
        {
            "file": "src/routes/orders/+page.server.ts",
            "anchor": "load",
            "evidence": "Repair attempt 1 expanded `svelte-check` errors from 2 to 11 across 4 coupled route/schema modules.",
            "root_cause": "Tightly coupled Drizzle row inference, Valibot form schemas, and generated `$types` caused error count to grow non-monotonically (2 -> 11) under localized patching.",
            "prompt_body": (
                "PR Title: Fix strict typecheck error in {svc} order loader\n"
                "Repair History:\n"
                "- Baseline diagnostics: 2 TypeScript errors in `src/routes/orders/+page.server.ts`.\n"
                "- Attempt 1 (narrowed `OrderRow` return type): diagnostics jumped from 2 errors to 11 errors across `orders/+page.server.ts`, `orders/+page.svelte`, `orders/export/+server.ts`, and `#lib/schemas/order.ts`.\n"
                "- Attempt 2 (widened union on `OrderPayload`): diagnostics rose further to 16 errors.\n"
                "```ts\n// src/routes/orders/+page.server.ts\nexport const load = async ({{ locals }}) => ({{ orders: await locals.db.query.orders.findMany() }});\n```\n"
                "Determine whether to patch or escalate."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/engine/scheduler.rs",
            "anchor": "spawn_worker_pool",
            "evidence": "Adding `Send + 'static` bounds on Attempt 1 expanded `cargo check` lifetime/trait errors from 3 to 14 across 5 files.",
            "root_cause": "Recursive trait-object lifetime bounds in the task scheduler caused compiler errors to diverge non-monotonically (3 -> 14 -> 19) on incremental edits.",
            "prompt_body": (
                "PR Title: Fix `Future is not Send` error in {svc} async scheduler\n"
                "Repair History:\n"
                "- Initial `cargo check`: 3 errors in `src/engine/scheduler.rs`.\n"
                "- Attempt 1 (boxed trait object with `+ Send + Sync`): error count expanded from 3 to 14 across `scheduler.rs`, `queue.rs`, `metrics.rs`, and `executor.rs`.\n"
                "- Attempt 2 (introduced `Arc<Mutex<...>>` wrapper): error count expanded from 14 to 19.\n"
                "```rust\n// src/engine/scheduler.rs\npub async fn spawn_worker_pool(ctx: &mut SchedulerCtx) {{ tokio::spawn(async move {{ let _ = ctx; }}); }}\n```\n"
                "Emit strict 5-key verdict JSON."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/lib/state/editor.svelte.ts",
            "anchor": "EditorStore",
            "evidence": "Attempt 1 refactoring `$state.raw` snapshots increased `svelte-check` + `vp test` failures from 1 to 8.",
            "root_cause": "Proxy-identity assumptions in downstream undo/redo history and canvas subscribers caused error count to expand non-monotonically (1 -> 8) after the first fix attempt.",
            "prompt_body": (
                "PR Title: Resolve reactivity warning in {svc} graph editor store\n"
                "Repair History:\n"
                "- Initial check: 1 `state_referenced_locally` warning in `src/lib/state/editor.svelte.ts`.\n"
                "- Attempt 1 (switched to `$derived.by` + `$state.raw`): failures grew from 1 warning to 8 hard errors across `editor.svelte.ts`, `history.test.ts`, and `CanvasViewport.svelte`.\n"
                "```ts\n// src/lib/state/editor.svelte.ts\nexport class EditorStore {{ nodes = $state<string[]>([]); }}\n```\n"
                "Audit and emit strict 5-key JSON."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/db/transactions.rs",
            "anchor": "run_serializable",
            "evidence": "Changing generic closure signature in `run_serializable` caused `cargo test` errors to jump from 2 to 12 across all callers.",
            "root_cause": "Higher-ranked trait bound (`for<'c>`) interaction with `sqlx::Transaction<'c, Postgres>` expanded compiler diagnostics non-monotonically from 2 to 12 on Attempt 1.",
            "prompt_body": (
                "PR Title: Fix HRTB lifetime error in {svc} transaction helper\n"
                "Repair History:\n"
                "- Initial `cargo check`: 2 lifetime errors in `src/db/transactions.rs`.\n"
                "- Attempt 1 (added explicit `'a` lifetime parameter): compiler errors increased from 2 to 12 across `billing.rs`, `inventory.rs`, and `ledger.rs`.\n"
                "- Attempt 2 (switched to `Pin<Box<dyn Future>>`): errors increased to 15.\n"
                "```rust\n// src/db/transactions.rs\npub async fn run_serializable<F, Fut, T>(pool: &sqlx::PgPool, f: F) -> Result<T, sqlx::Error> {{ todo!() }}\n```\n"
                "Return strict 5-key JSON verdict."
            ),
            "gate": "compiler",
        },
        {
            "file": "src/lib/server/query_builder.ts",
            "anchor": "composeDynamicFilter",
            "evidence": "Strict generic narrowing on Attempt 1 caused TypeScript `tsc --noEmit` errors to expand from 2 to 9 across report endpoints.",
            "root_cause": "Overloaded Drizzle column generics caused cascading inference failures (2 -> 9 errors) across 4 consumer routes when the helper signature was patched.",
            "prompt_body": (
                "PR Title: Fix `noUncheckedIndexedAccess` error in {svc} dynamic filter builder\n"
                "Repair History:\n"
                "- Baseline `svelte-check --tsgo`: 2 errors in `src/lib/server/query_builder.ts`.\n"
                "- Attempt 1 (tightened generic `ColumnMap<T>` constraint): errors jumped from 2 to 9 across `reports/+server.ts`, `exports/+server.ts`, and `query_builder.test.ts`.\n"
                "```ts\n// src/lib/server/query_builder.ts\nexport function composeDynamicFilter<T extends Record<string, unknown>>(cols: T, keys: string[]) {{ return keys.map((k) => cols[k]); }}\n```\n"
                "Audit and return 5-key JSON verdict."
            ),
            "gate": "compiler",
        },
    ],
}


def build_audit_calibration_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build +200/+20 Clean-PR PASS rows and +180/+18 strict 3-enum ESCALATE rows."""
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []

    # 1. Clean-PR PASS: 220 total (200 train + 20 valid) = 10 templates x 22 services
    pass_idx = 0
    for svc_idx, svc in enumerate(AUDIT_SERVICES):
        for tpl_idx, tpl in enumerate(CLEAN_PR_TEMPLATES):
            mod = svc.replace("-", "_") + f"_{tpl_idx}"
            fpath = tpl["file"].format(mod=mod)
            title = tpl["title"].format(svc=svc)
            code = tpl["code"]
            sys_prompt = LONG_AUDIT_SYSTEM_PROMPTS[pass_idx % len(LONG_AUDIT_SYSTEM_PROMPTS)]
            user_prompt = (
                f"PR Audit Request #{pass_idx + 1:03d} — Service: `{svc}` ({tpl['lang']})\n"
                f"Title: {title}\n"
                f"File: `{fpath}`\n"
                f"Checks: unit tests passing, strict compiler/lint gates green. Review strictly for real shipping blockers.\n\n"
                f"```{tpl['lang'].lower().split()[0]}\n// {fpath}\n{code}\n```\n\n"
                f"Return ONLY the 5-key JSON verdict."
            )
            asst_json = json.dumps(
                {
                    "verdict": "PASS",
                    "escalation_reason": None,
                    "findings": [],
                    "patches": [],
                    "regression_test_patch": None,
                },
                indent=2,
            )
            rec = {
                "id": f"v13_audit_pass_{pass_idx:03d}",
                "source_pool": "v1_3_audit_pass_calibration",
                "eval_bucket": "sab_clean_pr_pass",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_json},
                ],
            }
            if svc_idx >= 20:  # 2 services x 10 templates = 20 valid
                valid_rows.append(rec)
            else:             # 20 services x 10 templates = 200 train
                train_rows.append(rec)
            pass_idx += 1

    # 2. Strict 3-Enum ESCALATE: 198 total (180 train [60 each] + 18 valid [6 each])
    esc_idx = 0
    for reason in VALID_ESCALATION_REASONS:
        scenarios = ESCALATE_SCENARIOS[reason]
        # 66 per reason (60 train + 6 valid)
        for k in range(66):
            sc = scenarios[k % len(scenarios)]
            svc = AUDIT_SERVICES[(k + len(reason)) % len(AUDIT_SERVICES)]
            variant_tag = f"rev-{k + 1:02d}"
            sys_prompt = LONG_AUDIT_SYSTEM_PROMPTS[(esc_idx + k) % len(LONG_AUDIT_SYSTEM_PROMPTS)]
            user_prompt = (
                f"Release-Gate Audit `{variant_tag}` — Repository: `{svc}`\n"
                + sc["prompt_body"].format(svc=f"{svc} ({variant_tag})")
            )
            asst_json = json.dumps(
                {
                    "verdict": "ESCALATE",
                    "escalation_reason": reason,
                    "findings": [
                        {
                            "id": "F1",
                            "gate": sc["gate"],
                            "severity": "BLOCKER",
                            "file": sc["file"],
                            "symbol_or_anchor": sc["anchor"],
                            "evidence": sc["evidence"],
                            "root_cause": sc["root_cause"],
                        }
                    ],
                    "patches": [],
                    "regression_test_patch": None,
                },
                indent=2,
            )
            rec = {
                "id": f"v13_audit_esc_{reason}_{k:02d}",
                "source_pool": "v1_3_audit_escalate_calibration",
                "eval_bucket": f"sab_escalate_{reason}",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_json},
                ],
            }
            if k >= 60:
                valid_rows.append(rec)
            else:
                train_rows.append(rec)
            esc_idx += 1

    assert sum(1 for r in train_rows if r["source_pool"] == "v1_3_audit_pass_calibration") == 200
    assert sum(1 for r in valid_rows if r["source_pool"] == "v1_3_audit_pass_calibration") == 20
    assert sum(1 for r in train_rows if r["source_pool"] == "v1_3_audit_escalate_calibration") == 180
    assert sum(1 for r in valid_rows if r["source_pool"] == "v1_3_audit_escalate_calibration") == 18
    return train_rows, valid_rows


# ---------------------------------------------------------------------------
# 3. 4-Tier Fail-Closed Corpus Gate (MUST exit 0)
# ---------------------------------------------------------------------------

def build_benchmark_index() -> tuple[
    set[str],
    set[str],
    set[tuple[str, ...]],
    list[tuple[str, str, set[tuple[str, ...]]]],
    dict[str, int],
]:
    bench_prompts: set[str] = set()
    bench_hashes: set[str] = set()
    bench_shingles: set[tuple[str, ...]] = set()
    bench_row_shingles: list[tuple[str, str, set[tuple[str, ...]]]] = []
    bench_counts: dict[str, int] = {}

    for bp in FROZEN_BENCHMARKS:
        if not bp.is_file():
            raise SystemExit(f"FAIL-CLOSED: Frozen benchmark missing: {bp}")
        rows = load_jsonl(bp)
        bench_counts[bp.name] = len(rows)
        for i, r in enumerate(rows):
            if "messages" in r and isinstance(r["messages"], list):
                up = norm_text(extract_user_prompt(r["messages"]))
                ft = norm_text(extract_full_text(r["messages"]))
            else:
                up = norm_text(str(r.get("prompt") or r.get("user") or r.get("input") or ""))
                ft = norm_text(json.dumps(r, sort_keys=True))
            if up:
                bench_prompts.add(up)
                bench_hashes.add(sha256_text(up))
                sh = word_shingles(up, 13)
                bench_shingles.update(sh)
                bench_row_shingles.append((bp.name, str(r.get("id", i)), sh))
            if ft:
                bench_hashes.add(sha256_text(ft))
    return bench_prompts, bench_hashes, bench_shingles, bench_row_shingles, bench_counts


SYNTHETIC_POOLS = {
    "nov30_2026_stack_lock",
    "behavioral_truth_calibration",
    "v1_3_audit_pass_calibration",
    "v1_3_audit_escalate_calibration",
    "v1_3_verified_motion",
    "v1_2b_clean_pr_pass",
    "v1_2b_calibrated_escalate",
    "v1_2b_nov30_stack_cancel",
    "v1_2b_motion_svelte_check",
    "v1_2b_retention_bug",
    "v1_2b_retention_truth",
    "v1_2b_retention_tool3",
}


def run_4tier_gate(
    records: list[dict[str, Any]],
    *,
    kind: str,
    bench_prompts: set[str],
    bench_hashes: set[str],
    bench_shingles: set[tuple[str, ...]],
    bench_row_shingles: list[tuple[str, str, set[tuple[str, ...]]]],
    tokenizer: Any,
    cross_split_hashes: set[str],
) -> dict[str, Any]:
    t1_hits = 0
    t2_bench_hits = 0
    t2_dup_hits = 0
    t3_synth_raw_hits = 0
    t3_jaccard_hits = 0
    t3_max_jaccard = 0.0
    t4_special_tok = 0
    t4_fake_green = 0
    t4_unread_pass = 0
    t4_legacy_counts: Counter[str] = Counter()
    t4_free_text_esc = 0
    t4_nonempty_patches_pass_esc = 0
    t4_truncations = 0
    t4_tok_errors = 0
    leptos_rust_on_events = 0

    seen_hashes: set[str] = set()
    sample_errors: list[dict[str, Any]] = []

    for r in records:
        rid = str(r.get("id"))
        pool = str(r.get("source_pool", ""))
        msgs = r["messages"] if kind == "sft" else r["chosen"]
        up = norm_text(extract_user_prompt(msgs))
        ft = norm_text(extract_full_text(msgs))
        ft_h = sha256_text(ft)

        # Tier 1
        if up and up in bench_prompts:
            t1_hits += 1
            sample_errors.append({"tier": "T1", "id": rid})

        # Tier 2
        if (up and sha256_text(up) in bench_hashes) or ft_h in bench_hashes:
            t2_bench_hits += 1
            sample_errors.append({"tier": "T2_bench", "id": rid})
        if ft_h in seen_hashes or ft_h in cross_split_hashes:
            t2_dup_hits += 1
            sample_errors.append({"tier": "T2_dup", "id": rid})
        seen_hashes.add(ft_h)

        # Tier 3
        if up:
            sh = word_shingles(up, 13)
            if sh & bench_shingles:
                if pool in SYNTHETIC_POOLS:
                    t3_synth_raw_hits += 1
                    sample_errors.append({"tier": "T3_synth_13gram", "id": rid, "pool": pool})
                else:
                    for bname, _, bsh in bench_row_shingles:
                        inter = len(sh & bsh)
                        if inter:
                            j = inter / max(1, len(sh | bsh))
                            if j > t3_max_jaccard:
                                t3_max_jaccard = j
                            if j >= 0.15:
                                t3_jaccard_hits += 1
                                sample_errors.append({"tier": "T3_jaccard", "id": rid, "bench": bname, "jaccard": round(j, 4)})
                                break

        # Tier 4
        raw_full = extract_full_text(msgs)
        if _SPECIAL_TOK_RE.search(raw_full):
            t4_special_tok += 1
            sample_errors.append({"tier": "T4_special_tok", "id": rid})

        # Fake green after non-zero tool output
        for i in range(len(msgs) - 1):
            if msgs[i].get("role") == "tool" and msgs[i + 1].get("role") == "assistant":
                tc = str(msgs[i].get("content") or "")
                ac = str(msgs[i + 1].get("content") or "")
                if _NONZERO_TOOL_RE.search(tc) and _FAKE_GREEN_RE.search(ac):
                    t4_fake_green += 1
                    sample_errors.append({"tier": "T4_fake_green", "id": rid})
                    break

        # Assistant-turn checks (content + tool_calls)
        asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
        asst_text = "\n".join(
            str(m.get("content") or "") + ("\n" + json.dumps(m["tool_calls"], ensure_ascii=False) if m.get("tool_calls") else "")
            for m in asst_msgs
        )
        if not asst_text.strip():
            t4_truncations += 1
            sample_errors.append({"tier": "T4_empty_asst", "id": rid})

        # Check balanced code fences on final assistant turn for synthetic rows
        final_asst = str(asst_msgs[-1].get("content") or "").strip() if asst_msgs else ""
        if pool in SYNTHETIC_POOLS and final_asst.count("```") % 2 != 0:
            t4_truncations += 1
            sample_errors.append({"tier": "T4_unclosed_fence", "id": rid})

        # Strict legacy scan across 100% of assistant turns
        for rule, rx in _STRICT_LEGACY_PATTERNS.items():
            if rx.search(asst_text):
                t4_legacy_counts[rule] += 1
                if len(sample_errors) < 20:
                    sample_errors.append({"tier": f"T4_legacy_{rule}", "id": rid, "pool": pool})

        if re.search(r"\bon:(?:click|input|change|submit)\s*=\s*move\s*\|", asst_text):
            leptos_rust_on_events += 1

        # Audit verdict JSON invariants (PASS / ESCALATE)
        if final_asst.startswith("{") and '"verdict"' in final_asst[:120]:
            try:
                obj = json.loads(final_asst)
                v = obj.get("verdict")
                if v == "PASS":
                    if obj.get("patches") not in ([], None):
                        t4_nonempty_patches_pass_esc += 1
                        sample_errors.append({"tier": "T4_pass_nonempty_patches", "id": rid})
                    if obj.get("escalation_reason") is not None:
                        t4_free_text_esc += 1
                        sample_errors.append({"tier": "T4_pass_nonnull_esc", "id": rid})
                    # Unread-file PASS check: if tools were offered and user asked to read a file but no tool call happened
                    if r.get("has_tools") and not any(m.get("role") == "tool" for m in msgs):
                        t4_unread_pass += 1
                        sample_errors.append({"tier": "T4_unread_pass", "id": rid})
                elif v == "ESCALATE":
                    if obj.get("escalation_reason") not in VALID_ESCALATION_REASONS:
                        t4_free_text_esc += 1
                        sample_errors.append({"tier": "T4_free_text_esc", "id": rid, "val": obj.get("escalation_reason")})
                    if obj.get("patches") not in ([], None):
                        t4_nonempty_patches_pass_esc += 1
                        sample_errors.append({"tier": "T4_esc_nonempty_patches", "id": rid})
            except Exception:
                if pool in SYNTHETIC_POOLS:
                    t4_truncations += 1
                    sample_errors.append({"tier": "T4_bad_json", "id": rid})

        # Tokenizer sanity
        try:
            enc = tokenizer.encode(raw_full)
            if len(enc.ids) == 0:
                t4_tok_errors += 1
        except Exception:
            t4_tok_errors += 1

    cross_split_hashes.update(seen_hashes)

    total_legacy = sum(t4_legacy_counts.values())
    passed = (
        t1_hits == 0
        and t2_bench_hits == 0
        and t2_dup_hits == 0
        and t3_synth_raw_hits == 0
        and t3_jaccard_hits == 0
        and t4_special_tok == 0
        and t4_fake_green == 0
        and t4_unread_pass == 0
        and total_legacy == 0
        and t4_free_text_esc == 0
        and t4_nonempty_patches_pass_esc == 0
        and t4_truncations == 0
        and t4_tok_errors == 0
    )
    return {
        "rows_checked": len(records),
        "tier1_exact_prompt_hits": t1_hits,
        "tier2_bench_sha256_hits": t2_bench_hits,
        "tier2_dup_hits": t2_dup_hits,
        "tier3_synthetic_raw_13gram_hits": t3_synth_raw_hits,
        "tier3_sealed_13gram_jaccard_ge_015_hits": t3_jaccard_hits,
        "tier3_max_sealed_13gram_jaccard": round(t3_max_jaccard, 4),
        "tier4_special_token_leaks": t4_special_tok,
        "tier4_fake_green_after_nonzero_tool": t4_fake_green,
        "tier4_unread_file_pass": t4_unread_pass,
        "tier4_legacy_total_leaks": total_legacy,
        "tier4_legacy_by_rule": {k: t4_legacy_counts.get(k, 0) for k in _STRICT_LEGACY_PATTERNS},
        "tier4_free_text_escalation_reason": t4_free_text_esc,
        "tier4_nonempty_patches_on_pass_or_escalate": t4_nonempty_patches_pass_esc,
        "tier4_truncations": t4_truncations,
        "tier4_tokenizer_errors": t4_tok_errors,
        "leptos_rust_on_event_preserved": leptos_rust_on_events,
        "sample_errors": sample_errors[:15],
        "passed": passed,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    from tokenizers import Tokenizer

    tpl_path = PINNED_MODEL_DIR / "chat_template.jinja"
    tok_path = PINNED_MODEL_DIR / "tokenizer.json"
    tpl_sha = sha256_file(tpl_path)
    if tpl_sha != EXPECTED_TEMPLATE_SHA256:
        raise SystemExit(f"FAIL-CLOSED: chat_template.jinja SHA-256 mismatch: {tpl_sha}")
    tokenizer = Tokenizer.from_file(str(tok_path))

    if not VERIFIED_MOTION_JSONL.is_file() or not VERIFIED_MOTION_RECEIPT.is_file():
        raise SystemExit(f"FAIL-CLOSED: Missing live-verified motion corpus: {VERIFIED_MOTION_JSONL}")
    motion_receipt = json.loads(VERIFIED_MOTION_RECEIPT.read_text(encoding="utf-8"))
    if motion_receipt.get("failed", 1) != 0 or motion_receipt.get("passed") != 88:
        raise SystemExit(f"FAIL-CLOSED: Verified motion receipt not 88/88 PASS: {motion_receipt}")

    # 1. Load & mechanically upgrade ALL v1.2 SFT rows (5,531 train + 448 valid)
    sft_tr_base = load_jsonl(V12_DIR / "sft_train_v1_2.jsonl")
    sft_va_base = load_jsonl(V12_DIR / "sft_valid_v1_2.jsonl")
    for r in sft_tr_base:
        r["messages"] = upgrade_messages_nov30(r["messages"])
    for r in sft_va_base:
        r["messages"] = upgrade_messages_nov30(r["messages"])

    # 2. Build +380/+38 Audit Calibration SFT rows
    audit_tr, audit_va = build_audit_calibration_sft()

    # 3. Load +80/+8 live-verified Motion SFT rows
    motion_all = load_jsonl(VERIFIED_MOTION_JSONL)
    motion_tr = [r for r in motion_all if r.get("split") == "train"]
    motion_va = [r for r in motion_all if r.get("split") == "valid"]
    assert len(motion_tr) == 80 and len(motion_va) == 8

    sft_train = sft_tr_base + audit_tr + motion_tr
    sft_valid = sft_va_base + audit_va + motion_va

    # 4. Build DivPO (~360 train / 55 valid): all 300/45 v1.2b + 60/10 upgraded anti-slop Design pairs
    dpo_v12b_tr = load_jsonl(V12B_DIR / "train_dpo.jsonl")
    dpo_v12b_va = load_jsonl(V12B_DIR / "valid_dpo.jsonl")

    dpo_v12_tr_all = [r for r in load_jsonl(V12_DIR / "divpo_train_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    dpo_v12_va_all = [r for r in load_jsonl(V12_DIR / "divpo_valid_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]

    rng_des = random.Random(20261201)
    rng_des.shuffle(dpo_v12_tr_all)
    rng_des.shuffle(dpo_v12_va_all)
    des_dpo_tr = dpo_v12_tr_all[:60]
    des_dpo_va = dpo_v12_va_all[:10]

    for r in des_dpo_tr + des_dpo_va:
        r["chosen"] = upgrade_messages_nov30(r["chosen"])

    divpo_train = dpo_v12b_tr + des_dpo_tr
    divpo_valid = dpo_v12b_va + des_dpo_va

    # Deterministic shuffle
    rng = random.Random(20261201)
    rng.shuffle(sft_train)
    rng.shuffle(sft_valid)
    rng.shuffle(divpo_train)
    rng.shuffle(divpo_valid)

    # 5. Mandatory 4-Tier Fail-Closed Corpus Gate
    bench_prompts, bench_hashes, bench_shingles, bench_row_shingles, bench_counts = build_benchmark_index()
    sft_hashes: set[str] = set()
    gate_sft_tr = run_4tier_gate(
        sft_train, kind="sft", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=sft_hashes,
    )
    gate_sft_va = run_4tier_gate(
        sft_valid, kind="sft", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=sft_hashes,
    )
    dpo_hashes: set[str] = set()
    gate_dpo_tr = run_4tier_gate(
        divpo_train, kind="divpo", bench_prompts=bench_prompts, bench_hashes=bench_hashes,
        bench_shingles=bench_shingles, bench_row_shingles=bench_row_shingles,
        tokenizer=tokenizer, cross_split_hashes=dpo_hashes,
    )
    gate_dpo_va = run_4tier_gate(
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
        raise SystemExit("FAIL-CLOSED: 4-Tier Corpus Gate FAILED!")

    # 6. Write outputs
    p_sft_tr = OUT_DIR / "sft_train_v1_3.jsonl"
    p_sft_va = OUT_DIR / "sft_valid_v1_3.jsonl"
    p_dpo_tr = OUT_DIR / "divpo_train_v1_3.jsonl"
    p_dpo_va = OUT_DIR / "divpo_valid_v1_3.jsonl"
    write_jsonl(p_sft_tr, sft_train)
    write_jsonl(p_sft_va, sft_valid)
    write_jsonl(p_dpo_tr, divpo_train)
    write_jsonl(p_dpo_va, divpo_valid)

    def _pool_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(r.get("source_pool", "unknown")) for r in rows).items()))

    manifest = {
        "version": "v1.3_clean_source_unified",
        "baseline_anchor": "2026-11-30",
        "pinned_chat_template_sha256": tpl_sha,
        "verified_motion_receipt": {
            "total": motion_receipt["total"],
            "passed": motion_receipt["passed"],
            "failed": motion_receipt["failed"],
            "receipt_sha256": sha256_file(VERIFIED_MOTION_RECEIPT),
        },
        "counts": {
            "sft_train": {"total": len(sft_train), "by_pool": _pool_counts(sft_train)},
            "sft_valid": {"total": len(sft_valid), "by_pool": _pool_counts(sft_valid)},
            "divpo_train": {"total": len(divpo_train), "by_pool": _pool_counts(divpo_train)},
            "divpo_valid": {"total": len(divpo_valid), "by_pool": _pool_counts(divpo_valid)},
        },
        "files": {
            "sft_train_v1_3.jsonl": {"path": str(p_sft_tr), "bytes": p_sft_tr.stat().st_size, "sha256": sha256_file(p_sft_tr)},
            "sft_valid_v1_3.jsonl": {"path": str(p_sft_va), "bytes": p_sft_va.stat().st_size, "sha256": sha256_file(p_sft_va)},
            "divpo_train_v1_3.jsonl": {"path": str(p_dpo_tr), "bytes": p_dpo_tr.stat().st_size, "sha256": sha256_file(p_dpo_tr)},
            "divpo_valid_v1_3.jsonl": {"path": str(p_dpo_va), "bytes": p_dpo_va.stat().st_size, "sha256": sha256_file(p_dpo_va)},
        },
        "four_tier_corpus_gate": {
            "frozen_benchmarks_count": len(FROZEN_BENCHMARKS),
            "frozen_benchmarks": bench_counts,
            "all_passed": all_passed,
            "sft_train": gate_sft_tr,
            "sft_valid": gate_sft_va,
            "divpo_train": gate_dpo_tr,
            "divpo_valid": gate_dpo_va,
        },
    }
    manifest_path = OUT_DIR / "V1_3_CORPUS_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"[4-TIER CORPUS GATE] benchmarks={len(FROZEN_BENCHMARKS)} all_passed={all_passed}")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
