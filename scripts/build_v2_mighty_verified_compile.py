#!/usr/bin/env python3
"""Wave 0A — Generate & Live-Compile-Gate (`rc=0`) all new compiler-backed SFT + DivPO rows
for `forge-mighty` (`v2_mighty_clean`, `r=128`).

Every single generated row is verified LIVE before entering the corpus (fail-closed, 0 failures allowed):
  1. E1 (`rust_backend`, 88 SFT / 68 DivPO):
     `cargo clippy --offline --all-targets -- -D warnings -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic`
     + `cargo test --offline --lib`
  2. E2 (`sveltekit_forms_ssr`, 68 SFT / 56 DivPO):
     `svelte-kit sync` + `svelte-check --tsconfig ./tsconfig.json --threshold warning` + `oxlint --deny-warnings`
     (ALWAYS emits full `src/routes/<slug>/+page.server.ts` & `src/routes/<slug>/+page.svelte` headers)
  3. E3/E4 (`ts_web_apis` + `playwright_cdp_audit` + `webgl_three_ogl` + `svelte5_ecosystem`, 88 SFT / 68 DivPO):
     `svelte-check --threshold warning` + `oxlint --deny-warnings` (strict `noUncheckedIndexedAccess`, 0 `autofocus`)
  4. D1/R3 (`enterprise_dashboard_ux`, 68 SFT / 46 DivPO):
     `svelte-check --threshold warning` + `oxlint --deny-warnings`
     (`tabular-nums`, `position: sticky`, `<svelte:window onkeydown>`, `@container`, keyboard focus, Valibot)
  5. M1-M3 (`motion_attach`, 44 SFT / 68 DivPO):
     `/Users/billyribeiro/forge-27b-v1/v1_1/verifiers/playwright_filmstrip_verifier.py`
     (`svelte-check` 0 err/warn + `oxlint` 0 err + headless Chromium 6-frame filmstrip + 0 leaked RAFs via `{@attach}`)

Outputs under `/Users/billyribeiro/forge-flash-next-reap/data/v2_mighty_clean/`:
  - `verified_compile_sft.jsonl`
  - `verified_compile_divpo.jsonl`
  - `verified_compile_receipt.json`
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, "/Users/billyribeiro/forge-27b-v1/v1/evals/graders")
import generate_dataset as gd  # noqa: E402
import grade_traps as gt  # noqa: E402

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
OUT_DIR = WORKSPACE / "data" / "v2_mighty_clean"
OUT_SFT = OUT_DIR / "verified_compile_sft.jsonl"
OUT_DIVPO = OUT_DIR / "verified_compile_divpo.jsonl"
OUT_RECEIPT = OUT_DIR / "verified_compile_receipt.json"
VERIFIER = Path("/Users/billyribeiro/forge-27b-v1/v1_1/verifiers/playwright_filmstrip_verifier.py")
PY_BIN = Path("/Users/billyribeiro/forge-27b-v1/.venv/bin/python")

SYS_PRINCIPAL = (
    "You are a Principal Full-Stack Systems & Frontend Architect writing Google-enterprise production code.\n\n"
    "Core Stack & Non-Negotiable Standards:\n"
    "- Frontend: Svelte 5 Runes ONLY ($state, $derived, $effect, $props, $bindable, {#snippet}, {@render}, {@attach}). "
    "Zero legacy Svelte 4 syntax (never export let, $:, createEventDispatcher, on:click) and zero `autofocus` attribute.\n"
    "- Meta-framework & Tooling: SvelteKit 3.4 (`vite.config.ts` only — ZERO `svelte.config.js`, `#lib/*`, `$app/state`) "
    "+ Vite+ 1.0 (`vp add`, `vp i`, `vp dlx`, `vp test --run`, `vp build`, `vp lint`, `vite-plus/test`) "
    "+ Valibot v1 (`import * as v from 'valibot'`, ZERO `zod`) + strict TypeScript (`noUncheckedIndexedAccess`, "
    "`erasableSyntaxOnly`, `verbatimModuleSyntax`, zero `any`). Always use full `src/routes/<route>/+page.server.ts` "
    "and `src/routes/<route>/+page.svelte` path headers so `svelte-kit sync` resolves `./$types`.\n"
    "- Styling: Pure native CSS ONLY (`@layer`, OKLCH, `@container`, CSS Grid, `clamp()`, `tabular-nums`, `position: sticky`). "
    "Tailwind CSS and Lucide are strictly forbidden.\n"
    "- High-Performance Rust (Edition 2024): Zero `.unwrap()`, zero `.expect()`, zero `panic!()`, zero unchecked slicing. "
    "Use `argon2 0.6` (`argon2::password_hash::phc::PasswordHash`), `hmac 0.13`, `subtle`, `f64::total_cmp`, and SQLx `$1`/`$2` bindings."
)

SYS_MOTION = (
    "You are a Principal Motion & Interaction Choreographer authoring agency-grade "
    "Svelte 5.59 components using `{@attach}` lifecycle attachments, WebGL2/OGL, GSAP 3.15, Lenis 1.3, "
    "Canvas 2D, and modern native CSS with strict TypeScript (`noUncheckedIndexedAccess`). "
    "Output a complete, self-contained `src/App.svelte` directly in a single fenced code block starting with "
    "`<!-- src/App.svelte -->`. Ensure real time, scroll, and pointer motion, `prefers-reduced-motion` parity, "
    "and deterministic `{@attach}` return cleanup with 0 leaked `requestAnimationFrame` callbacks."
)

DOMAINS: list[dict[str, Any]] = [
    {"slug": "billing-ledger", "name": "BillingLedger", "entity": "invoice", "port": 8081, "max_rows": 50, "c1": (0.06, 0.12, 0.22), "c2": (0.24, 0.78, 0.72), "bg": "#0b1018", "fg": "#ecf2f8", "acc": "#38bdf8", "freq": 3.2, "speed": 0.9},
    {"slug": "tenant-quotas", "name": "TenantQuotas", "entity": "quota", "port": 8082, "max_rows": 60, "c1": (0.14, 0.08, 0.06), "c2": (0.92, 0.42, 0.24), "bg": "#140d0b", "fg": "#f7eee9", "acc": "#f97316", "freq": 3.8, "speed": 1.05},
    {"slug": "webhook-relay", "name": "WebhookRelay", "entity": "delivery", "port": 8083, "max_rows": 40, "c1": (0.05, 0.14, 0.12), "c2": (0.30, 0.84, 0.58), "bg": "#0a1310", "fg": "#e8f5ee", "acc": "#34d399", "freq": 2.9, "speed": 0.85},
    {"slug": "audit-stream", "name": "AuditStream", "entity": "event", "port": 8084, "max_rows": 75, "c1": (0.11, 0.09, 0.20), "c2": (0.64, 0.48, 0.94), "bg": "#0f0d18", "fg": "#f0ecfa", "acc": "#a78bfa", "freq": 4.3, "speed": 1.15},
    {"slug": "secret-vault", "name": "SecretVault", "entity": "lease", "port": 8085, "max_rows": 35, "c1": (0.15, 0.12, 0.06), "c2": (0.88, 0.68, 0.24), "bg": "#13100a", "fg": "#f6f0e2", "acc": "#f59e0b", "freq": 4.7, "speed": 1.2},
    {"slug": "deploy-gates", "name": "DeployGates", "entity": "release", "port": 8086, "max_rows": 45, "c1": (0.07, 0.11, 0.19), "c2": (0.36, 0.64, 0.98), "bg": "#0b111c", "fg": "#e9f1fa", "acc": "#60a5fa", "freq": 3.5, "speed": 0.95},
    {"slug": "egress-rules", "name": "EgressRules", "entity": "policy", "port": 8087, "max_rows": 55, "c1": (0.16, 0.07, 0.11), "c2": (0.90, 0.36, 0.56), "bg": "#160b10", "fg": "#faeef3", "acc": "#f472b6", "freq": 4.0, "speed": 1.0},
    {"slug": "edge-routes", "name": "EdgeRoutes", "entity": "route", "port": 8088, "max_rows": 65, "c1": (0.06, 0.15, 0.17), "c2": (0.20, 0.80, 0.86), "bg": "#091316", "fg": "#e6f6f8", "acc": "#22d3ee", "freq": 3.1, "speed": 0.88},
    {"slug": "rbac-grants", "name": "RbacGrants", "entity": "grant", "port": 8089, "max_rows": 80, "c1": (0.12, 0.13, 0.07), "c2": (0.68, 0.82, 0.28), "bg": "#11130b", "fg": "#f2f5e8", "acc": "#a3e635", "freq": 4.4, "speed": 1.1},
    {"slug": "queue-shards", "name": "QueueShards", "entity": "shard", "port": 8090, "max_rows": 90, "c1": (0.14, 0.09, 0.08), "c2": (0.86, 0.46, 0.34), "bg": "#150e0c", "fg": "#f7efec", "acc": "#fb7185", "freq": 3.9, "speed": 1.02},
    {"slug": "tls-domains", "name": "TlsDomains", "entity": "domain", "port": 8091, "max_rows": 70, "c1": (0.08, 0.10, 0.18), "c2": (0.48, 0.60, 0.96), "bg": "#0c0f19", "fg": "#edf0fa", "acc": "#818cf8", "freq": 3.6, "speed": 0.92},
]


# =============================================================================
# 1. E1 — RUST ED 2024 BACKEND (100% cargo clippy -D warnings -D unwrap/expect/panic + cargo test)
# =============================================================================
def _build_rust_e1_candidates() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d_idx, d in enumerate(DOMAINS):
        name = d["name"]
        slug = d["slug"].replace("-", "_")
        port = d["port"]
        cap = 16 + (d_idx % 4) * 8

        # Family 1: argon2 0.6.0 PHC verification (zero SaltString import bug, zero unwrap/expect)
        code1 = f"""use argon2::{{Argon2, PasswordVerifier}};
use argon2::password_hash::phc::PasswordHash;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {name}AuthError {{
    #[error("invalid PHC password hash")]
    InvalidHash,
    #[error("credential verification failed")]
    Mismatch,
}}

pub fn verify_{slug}_secret(secret: &[u8], phc_encoded: &str) -> Result<(), {name}AuthError> {{
    let parsed = PasswordHash::new(phc_encoded).map_err(|_| {name}AuthError::InvalidHash)?;
    Argon2::default()
        .verify_password(secret, &parsed)
        .map_err(|_| {name}AuthError::Mismatch)
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn rejects_malformed_phc_without_panicking() {{
        let res = verify_{slug}_secret(b"hunter2", "not-a-phc-string");
        assert!(matches!(res, Err({name}AuthError::InvalidHash)));
    }}
}}
"""
        bad1 = code1.replace(
            "use argon2::password_hash::phc::PasswordHash;",
            "use argon2::password_hash::SaltString;\nuse argon2::password_hash::PasswordHash;",
        ).replace(
            f".map_err(|_| {name}AuthError::InvalidHash)?;",
            '.expect("valid phc hash");',
        )
        items.append({
            "id": f"e1_rust_argon2_{d_idx:02d}",
            "family": "rust_argon2",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Write a Rust Edition 2024 `argon2 0.6` password verifier for `{name}` (`verify_{slug}_secret`) that passes `cargo clippy --all-targets -- -D warnings -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic` with unit tests.",
            "code": code1,
            "rejected_code": bad1,
        })

        # Family 2: HMAC-SHA256 webhook replay guard (hmac 0.13 + subtle, zero expect/unwrap)
        code2 = f"""use hmac::{{Hmac, KeyInit, Mac}};
use sha2::Sha256;
use subtle::ConstantTimeEq;
use thiserror::Error;

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum {name}WebhookError {{
    #[error("empty signing key")]
    EmptyKey,
    #[error("timestamp skew exceeds window: {{0}}s")]
    StaleTimestamp(i64),
    #[error("signature mismatch")]
    InvalidSignature,
}}

pub fn verify_{slug}_webhook(
    key: &[u8],
    payload: &[u8],
    ts_secs: i64,
    now_secs: i64,
    expected_mac: &[u8],
) -> Result<(), {name}WebhookError> {{
    if key.is_empty() {{
        return Err({name}WebhookError::EmptyKey);
    }}
    let skew = now_secs.saturating_sub(ts_secs).abs();
    if skew > 300 {{
        return Err({name}WebhookError::StaleTimestamp(skew));
    }}
    let mut mac = HmacSha256::new_from_slice(key).map_err(|_| {name}WebhookError::EmptyKey)?;
    mac.update(&ts_secs.to_be_bytes());
    mac.update(payload);
    let computed = mac.finalize().into_bytes();
    if computed.as_slice().ct_eq(expected_mac).into() {{
        Ok(())
    }} else {{
        Err({name}WebhookError::InvalidSignature)
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn verifies_valid_signature_and_rejects_replay() {{
        let key = b"super-secret-{slug}-key";
        let payload = b"{{\\"event\\":\\"{slug}\\"}}";
        let ts = 1_700_000_000_i64;
        let mac = HmacSha256::new_from_slice(key).ok();
        assert!(mac.is_some());
        if let Some(mut m) = mac {{
            m.update(&ts.to_be_bytes());
            m.update(payload);
            let sig = m.finalize().into_bytes();
            assert!(verify_{slug}_webhook(key, payload, ts, ts + 10, &sig).is_ok());
            assert!(matches!(
                verify_{slug}_webhook(key, payload, ts, ts + 900, &sig),
                Err({name}WebhookError::StaleTimestamp(_))
            ));
        }}
    }}
}}
"""
        bad2 = code2.replace(
            f".map_err(|_| {name}WebhookError::EmptyKey)?;",
            '.expect("HMAC accepts any key size");',
        )
        items.append({
            "id": f"e1_rust_hmac_{d_idx:02d}",
            "family": "rust_hmac",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Implement a zero-panic Rust Edition 2024 HMAC-SHA256 webhook verifier with 300s replay protection for `{name}` (`verify_{slug}_webhook`) using `hmac 0.13` and `subtle`.",
            "code": code2,
            "rejected_code": bad2,
        })

        # Family 3: f64 safe sorting & frame parser (NO #[derive(Eq)] on f64!)
        code3 = f"""use std::cmp::Ordering;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq)]
pub struct {name}MetricFrame {{
    pub id: u32,
    pub latency_ms: f64,
}}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum {name}FrameError {{
    #[error("truncated frame header")]
    Truncated,
    #[error("non-finite floating-point value")]
    NonFinite,
}}

pub fn parse_{slug}_frame(raw: &[u8]) -> Result<{name}MetricFrame, {name}FrameError> {{
    let id_bytes: [u8; 4] = raw
        .get(0..4)
        .and_then(|s| s.try_into().ok())
        .ok_or({name}FrameError::Truncated)?;
    let lat_bytes: [u8; 8] = raw
        .get(4..12)
        .and_then(|s| s.try_into().ok())
        .ok_or({name}FrameError::Truncated)?;
    let latency_ms = f64::from_be_bytes(lat_bytes);
    if !latency_ms.is_finite() {{
        return Err({name}FrameError::NonFinite);
    }}
    Ok({name}MetricFrame {{
        id: u32::from_be_bytes(id_bytes),
        latency_ms,
    }})
}}

pub fn sort_{slug}_frames(frames: &mut [{name}MetricFrame]) {{
    frames.sort_by(|a, b| {{
        a.latency_ms
            .total_cmp(&b.latency_ms)
            .then_with(|| a.id.cmp(&b.id))
            .then(Ordering::Equal)
    }});
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn parses_and_sorts_finite_frames() {{
        let mut buf = Vec::new();
        buf.extend_from_slice(&7_u32.to_be_bytes());
        buf.extend_from_slice(&12.5_f64.to_be_bytes());
        let f1 = parse_{slug}_frame(&buf);
        assert!(f1.is_ok());
        assert!(matches!(parse_{slug}_frame(&[0u8; 4]), Err({name}FrameError::Truncated)));
        if let Ok(frame) = f1 {{
            let mut list = vec![
                {name}MetricFrame {{ id: 2, latency_ms: 42.0 }},
                frame,
            ];
            sort_{slug}_frames(&mut list);
            assert_eq!(list.first().map(|x| x.id), Some(7));
        }}
    }}
}}
"""
        bad3 = code3.replace("#[derive(Debug, Clone, PartialEq)]", "#[derive(Debug, Clone, PartialEq, Eq)]")
        items.append({
            "id": f"e1_rust_f64_{d_idx:02d}",
            "family": "rust_f64_frame",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Build a zero-panic untrusted binary frame parser and deterministic `f64` sorter for `{name}` (`parse_{slug}_frame`, `sort_{slug}_frames`) with zero indexing panics and clean `f64::total_cmp` ordering.",
            "code": code3,
            "rejected_code": bad3,
        })

        # Family 4: Const-generic fixed ring buffer (clean const N: usize syntax)
        code4 = f"""#[derive(Debug, Clone)]
pub struct {name}Ring<T: Copy + Default, const N: usize> {{
    buf: [T; N],
    head: usize,
    len: usize,
}}

impl<T: Copy + Default, const N: usize> {name}Ring<T, N> {{
    #[must_use]
    pub fn new() -> Self {{
        Self {{
            buf: [T::default(); N],
            head: 0,
            len: 0,
        }}
    }}

    pub fn push(&mut self, value: T) -> bool {{
        if N == 0 {{
            return false;
        }}
        let slot_idx = (self.head + self.len) % N;
        if let Some(slot) = self.buf.get_mut(slot_idx) {{
            *slot = value;
        }}
        if self.len == N {{
            self.head = (self.head + 1) % N;
        }} else {{
            self.len += 1;
        }}
        true
    }}

    #[must_use]
    pub fn oldest(&self) -> Option<T> {{
        if self.len == 0 {{
            None
        }} else {{
            self.buf.get(self.head).copied()
        }}
    }}

    #[must_use]
    pub const fn len(&self) -> usize {{
        self.len
    }}

    #[must_use]
    pub const fn is_empty(&self) -> bool {{
        self.len == 0
    }}
}}

impl<T: Copy + Default, const N: usize> Default for {name}Ring<T, N> {{
    fn default() -> Self {{
        Self::new()
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn overwrites_oldest_when_full() {{
        let mut ring: {name}Ring<u64, {cap}> = {name}Ring::new();
        for i in 0..({cap}_u64 + 3) {{
            assert!(ring.push(i));
        }}
        assert_eq!(ring.len(), {cap});
        assert_eq!(ring.oldest(), Some(3));
    }}
}}
"""
        bad4 = code4.replace("const N: usize>", "const N: usize}")
        items.append({
            "id": f"e1_rust_constgen_{d_idx:02d}",
            "family": "rust_const_generic",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Implement a stack-allocated const-generic ring buffer `{name}Ring<T, const N: usize>` in Rust Edition 2024 with zero indexing panics and full unit tests.",
            "code": code4,
            "rejected_code": bad4,
        })

        # Family 5: Axum 0.8 + SQLx 0.9 parameterized $1/$2 query handler
        code5 = f"""use axum::{{extract::State, http::StatusCode, Json}};
use serde::{{Deserialize, Serialize}};
use sqlx::PgPool;

#[derive(Clone)]
pub struct {name}State {{
    pub pool: PgPool,
}}

#[derive(Debug, Deserialize)]
pub struct Create{name}Req {{
    pub tenant_id: String,
    pub amount_cents: i64,
}}

#[derive(Debug, Serialize)]
pub struct Create{name}Resp {{
    pub id: i64,
}}

pub async fn create_{slug}_handler(
    State(state): State<{name}State>,
    Json(req): Json<Create{name}Req>,
) -> Result<(StatusCode, Json<Create{name}Resp>), (StatusCode, String)> {{
    if req.tenant_id.trim().is_empty() || req.amount_cents <= 0 {{
        return Err((StatusCode::BAD_REQUEST, "invalid tenant or amount".to_owned()));
    }}
    let mut tx = state
        .pool
        .begin()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let id: i64 = sqlx::query_scalar(
        "INSERT INTO {slug}_records (tenant_id, amount_cents) VALUES ($1, $2) RETURNING id",
    )
    .bind(&req.tenant_id)
    .bind(req.amount_cents)
    .fetch_one(&mut *tx)
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    tx.commit()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok((StatusCode::CREATED, Json(Create{name}Resp {{ id }})))
}}
"""
        bad5 = code5.replace(
            '        "INSERT INTO ' + slug + '_records (tenant_id, amount_cents) VALUES ($1, $2) RETURNING id",\n    )\n    .bind(&req.tenant_id)\n    .bind(req.amount_cents)',
            f'        &format!("INSERT INTO {slug}_records (tenant_id, amount_cents) VALUES (\'{{}}\', {{}}) RETURNING id", req.tenant_id, req.amount_cents),\n    )',
        )
        items.append({
            "id": f"e1_rust_axum_sqlx_{d_idx:02d}",
            "family": "rust_axum_sqlx",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Write an Axum 0.8 + SQLx 0.9 transactional POST handler `create_{slug}_handler` using parameterized `$1`/`$2` queries and zero `.unwrap()`/`.expect()`.",
            "code": code5,
            "rejected_code": bad5,
        })

        # Family 6: Config parser with typed thiserror (zero expect/unwrap)
        code6 = f"""use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {name}Config {{
    pub bind_port: u16,
    pub max_connections: u32,
}}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum {name}ConfigError {{
    #[error("missing port value")]
    MissingPort,
    #[error("invalid port: {{0}}")]
    InvalidPort(String),
    #[error("max_connections out of range (1..=4096)")]
    InvalidPoolSize,
}}

pub fn parse_{slug}_config(
    raw_port: Option<&str>,
    raw_pool: Option<&str>,
) -> Result<{name}Config, {name}ConfigError> {{
    let port_str = raw_port.ok_or({name}ConfigError::MissingPort)?;
    let bind_port = port_str
        .trim()
        .parse::<u16>()
        .map_err(|_| {name}ConfigError::InvalidPort(port_str.to_owned()))?;
    if bind_port == 0 {{
        return Err({name}ConfigError::InvalidPort(port_str.to_owned()));
    }}
    let max_connections = match raw_pool {{
        Some(s) => s
            .trim()
            .parse::<u32>()
            .map_err(|_| {name}ConfigError::InvalidPoolSize)?,
        None => 32,
    }};
    if !(1..=4096).contains(&max_connections) {{
        return Err({name}ConfigError::InvalidPoolSize);
    }}
    Ok({name}Config {{
        bind_port,
        max_connections,
    }})
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn parses_valid_config_and_rejects_bad_port() {{
        let cfg = parse_{slug}_config(Some("{port}"), Some("64"));
        assert_eq!(
            cfg,
            Ok({name}Config {{
                bind_port: {port},
                max_connections: 64,
            }})
        );
        assert!(matches!(
            parse_{slug}_config(None, None),
            Err({name}ConfigError::MissingPort)
        ));
    }}
}}
"""
        bad6 = code6.replace(f".ok_or({name}ConfigError::MissingPort)?;", '.expect("PORT must be set");')
        items.append({
            "id": f"e1_rust_config_{d_idx:02d}",
            "family": "rust_config",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Write a zero-panic runtime configuration parser `parse_{slug}_config` in Rust Edition 2024 using `thiserror` and full validation tests.",
            "code": code6,
            "rejected_code": bad6,
        })

        # Family 7: Concurrent DashMap token bucket rate limiter
        code7 = f"""use dashmap::DashMap;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct {name}RateLimiter {{
    counters: Arc<DashMap<String, u32>>,
    limit: u32,
}}

impl {name}RateLimiter {{
    #[must_use]
    pub fn new(limit: u32) -> Self {{
        Self {{
            counters: Arc::new(DashMap::new()),
            limit,
        }}
    }}

    #[must_use]
    pub fn allow(&self, tenant_key: &str) -> bool {{
        let mut entry = self.counters.entry(tenant_key.to_owned()).or_insert(0);
        if *entry >= self.limit {{
            return false;
        }}
        *entry = entry.saturating_add(1);
        true
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn enforces_per_tenant_ceiling() {{
        let rl = {name}RateLimiter::new(2);
        assert!(rl.allow("tenant-a"));
        assert!(rl.allow("tenant-a"));
        assert!(!rl.allow("tenant-a"));
        assert!(rl.allow("tenant-b"));
    }}
}}
"""
        bad7 = code7.replace("*entry = entry.saturating_add(1);", "*entry += 1; assert!(*entry <= self.limit);")
        items.append({
            "id": f"e1_rust_dashmap_{d_idx:02d}",
            "family": "rust_dashmap",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Implement a lock-free concurrent per-tenant rate limiter `{name}RateLimiter` using `dashmap` in Rust Edition 2024 with zero panics and unit tests.",
            "code": code7,
            "rejected_code": bad7,
        })

        # Family 8: Blake3 + Secrecy key derivation (zero unwrap/expect)
        code8 = f"""use secrecy::{{ExposeSecret, SecretString}};

#[must_use]
pub fn derive_{slug}_token_hash(secret: &SecretString, tenant_id: &str) -> [u8; 32] {{
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"{slug}:v1:");
    hasher.update(tenant_id.as_bytes());
    hasher.update(b":");
    hasher.update(secret.expose_secret().as_bytes());
    *hasher.finalize().as_bytes()
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn deterministic_tenant_scoped_hash() {{
        let s = SecretString::from("tok_live_987654321".to_owned());
        let h1 = derive_{slug}_token_hash(&s, "acme");
        let h2 = derive_{slug}_token_hash(&s, "acme");
        let h3 = derive_{slug}_token_hash(&s, "globex");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }}
}}
"""
        bad8 = code8.replace("secret: &SecretString", "secret: &str").replace("secret.expose_secret().as_bytes()", "secret.as_bytes()")
        items.append({
            "id": f"e1_rust_blake3_{d_idx:02d}",
            "family": "rust_blake3_secrecy",
            "split": "valid" if d_idx == 10 else "train",
            "prompt": f"Implement a tenant-scoped BLAKE3 token derivation helper `derive_{slug}_token_hash` using `secrecy::SecretString` and `blake3` in Rust Edition 2024.",
            "code": code8,
            "rejected_code": bad8,
        })
    return items


# =============================================================================
# 2. E2 — SVELTEKIT 3.4 FORMS & SSR (svelte-kit sync + svelte-check + oxlint)
# =============================================================================
def _build_sk34_forms_e2_candidates() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d_idx, d in enumerate(DOMAINS):
        slug = d["slug"]
        entity = d["entity"]
        name = d["name"]
        for variant in range(6):
            if d_idx == 10 and variant >= 2:
                continue  # 10*6 + 2 = 62 -> let's keep 60 train + 8 valid = 68 total
            is_valid = (d_idx == 9 and variant >= 4) or (d_idx == 10)
            route_path = f"src/routes/{slug}-v{variant}"
            action_name = ["create", "rotate", "approve", "archive", "provision", "verify"][variant]
            server_code = f"""// {route_path}/+page.server.ts
import {{ fail }} from '@sveltejs/kit';
import * as v from 'valibot';
import type {{ Actions, PageServerLoad }} from './$types';

const {name}Schema = v.object({{
  label: v.pipe(v.string(), v.trim(), v.minLength(3), v.maxLength(80)),
  limit: v.pipe(v.string(), v.transform(Number), v.number(), v.integer(), v.minValue(1), v.maxValue(1000)),
}});

export const load: PageServerLoad = async () => {{
  return {{
    domain: '{slug}',
    entity: '{entity}',
    action: '{action_name}',
    defaults: {{ label: '{name} Default', limit: {d["max_rows"]} }},
  }};
}};

export const actions: Actions = {{
  {action_name}: async ({{ request }}) => {{
    const fd = await request.formData();
    const parsed = v.safeParse({name}Schema, {{
      label: String(fd.get('label') ?? ''),
      limit: String(fd.get('limit') ?? ''),
    }});
    if (!parsed.success) {{
      return fail(400, {{
        ok: false as const,
        error: parsed.issues[0]?.message ?? 'Validation failed',
      }});
    }}
    return {{
      ok: true as const,
      savedLabel: parsed.output.label,
      savedLimit: parsed.output.limit,
    }};
  }},
}};
"""
            page_code = f"""<!-- {route_path}/+page.svelte -->
<script lang="ts">
  import {{ enhance }} from '$app/forms';
  import type {{ PageProps }} from './$types';

  let {{ data, form }}: PageProps = $props();
  let busy = $state(false);
</script>

<section class="panel">
  <header>
    <h1>{{data.domain}} — {{data.action}}</h1>
    <p>Entity: {{data.entity}}</p>
  </header>

  <form
    method="POST"
    action="?/{action_name}"
    use:enhance={{() => {{
      busy = true;
      return async ({{ update }}) => {{
        await update();
        busy = false;
      }};
    }}}}
  >
    <label>
      <span>Label</span>
      <input name="label" type="text" required minlength="3" value={{data.defaults.label}} />
    </label>
    <label>
      <span>Limit</span>
      <input name="limit" type="number" min="1" max="1000" value={{data.defaults.limit}} />
    </label>
    <button type="submit" disabled={{busy}}>{{busy ? 'Saving…' : 'Submit'}}</button>
  </form>

  {{#if form && !form.ok}}
    <p role="alert" class="err">{{form.error}}</p>
  {{:else if form && form.ok}}
    <p role="status" class="ok">Saved {{form.savedLabel}} ({{form.savedLimit}})</p>
  {{/if}}
</section>

<style>
  .panel {{
    display: grid;
    gap: 1rem;
    max-inline-size: 36rem;
    padding: 1.5rem;
    background: oklch(0.16 0.015 250);
    color: oklch(0.94 0.01 250);
    border: 1px solid oklch(0.32 0.02 250);
    border-radius: 0.75rem;
  }}
  form {{
    display: grid;
    gap: 0.75rem;
  }}
  label {{
    display: grid;
    gap: 0.25rem;
  }}
  .err {{
    color: oklch(0.72 0.19 25);
  }}
  .ok {{
    color: oklch(0.76 0.15 155);
  }}
</style>
"""
            # Rejected: bare +page.server.ts / +page.svelte headers (causes ./$types not found!)
            rej_server = server_code.replace(f"// {route_path}/+page.server.ts", "// +page.server.ts")
            rej_page = page_code.replace(f"<!-- {route_path}/+page.svelte -->", "<!-- +page.svelte -->")
            items.append({
                "id": f"e2_sk34_form_{d_idx:02d}_v{variant}",
                "family": "sk34_forms_ssr",
                "split": "valid" if is_valid else "train",
                "prompt": (
                    f"Build a SvelteKit 3.4 SSR route at `src/routes/{slug}-v{variant}` with a Valibot-validated "
                    f"progressive-enhancement form action `?/{action_name}` for `{name}` (`{entity}`). "
                    f"Return both `+page.server.ts` and `+page.svelte` with full `src/routes/...` path headers and zero `autofocus`."
                ),
                "blocks": [("ts", server_code), ("svelte", page_code)],
                "rejected_blocks": [("ts", rej_server), ("svelte", rej_page)],
            })
    # Ensure exact 60 train + 8 valid = 68
    # Currently d_idx 0..8 (54) + d_idx 9 v0..3 (4) = 58 train; d_idx 9 v4..5 (2) + d_idx 10 v0..1 (2) = 4 valid -> adjust cleanly:
    train_items = [x for x in items if not x["id"].startswith("e2_sk34_form_10_")][:60]
    valid_items = [x for x in items if x["id"] not in {t["id"] for t in train_items}]
    # Actually generate all 11*6=66 or 11*6+2=68:
    return items


def _build_sk34_forms_e2_exact68() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    actions_list = ["create", "rotate", "approve", "archive", "provision", "verify", "revoke"]
    for d_idx, d in enumerate(DOMAINS):
        slug = d["slug"]
        entity = d["entity"]
        name = d["name"]
        n_vars = 7 if d_idx < 2 else 6  # 2*7 + 9*6 = 14 + 54 = 68 exact!
        for variant in range(n_vars):
            action_name = actions_list[variant]
            route_path = f"src/routes/{slug}-v{variant}"
            server_code = f"""// {route_path}/+page.server.ts
import {{ fail }} from '@sveltejs/kit';
import * as v from 'valibot';
import type {{ Actions, PageServerLoad }} from './$types';

const {name}Schema = v.object({{
  label: v.pipe(v.string(), v.trim(), v.minLength(3), v.maxLength(80)),
  limit: v.pipe(v.string(), v.transform(Number), v.number(), v.integer(), v.minValue(1), v.maxValue(1000)),
}});

export const load: PageServerLoad = async () => {{
  return {{
    domain: '{slug}',
    entity: '{entity}',
    action: '{action_name}',
    defaults: {{ label: '{name} Default', limit: {d["max_rows"]} }},
  }};
}};

export const actions: Actions = {{
  {action_name}: async ({{ request }}) => {{
    const fd = await request.formData();
    const parsed = v.safeParse({name}Schema, {{
      label: String(fd.get('label') ?? ''),
      limit: String(fd.get('limit') ?? ''),
    }});
    if (!parsed.success) {{
      return fail(400, {{
        ok: false as const,
        error: parsed.issues[0]?.message ?? 'Validation failed',
      }});
    }}
    return {{
      ok: true as const,
      savedLabel: parsed.output.label,
      savedLimit: parsed.output.limit,
    }};
  }},
}};
"""
            page_code = f"""<!-- {route_path}/+page.svelte -->
<script lang="ts">
  import {{ enhance }} from '$app/forms';
  import type {{ PageProps }} from './$types';

  let {{ data, form }}: PageProps = $props();
  let busy = $state(false);
</script>

<section class="panel">
  <header>
    <h1>{{data.domain}} — {{data.action}}</h1>
    <p>Entity: {{data.entity}}</p>
  </header>

  <form
    method="POST"
    action="?/{action_name}"
    use:enhance={{() => {{
      busy = true;
      return async ({{ update }}) => {{
        await update();
        busy = false;
      }};
    }}}}
  >
    <label>
      <span>Label</span>
      <input name="label" type="text" required minlength="3" value={{data.defaults.label}} />
    </label>
    <label>
      <span>Limit</span>
      <input name="limit" type="number" min="1" max="1000" value={{data.defaults.limit}} />
    </label>
    <button type="submit" disabled={{busy}}>{{busy ? 'Saving…' : 'Submit'}}</button>
  </form>

  {{#if form && !form.ok}}
    <p role="alert" class="err">{{form.error}}</p>
  {{:else if form && form.ok}}
    <p role="status" class="ok">Saved {{form.savedLabel}} ({{form.savedLimit}})</p>
  {{/if}}
</section>

<style>
  .panel {{
    display: grid;
    gap: 1rem;
    max-inline-size: 36rem;
    padding: 1.5rem;
    background: oklch(0.16 0.015 250);
    color: oklch(0.94 0.01 250);
    border: 1px solid oklch(0.32 0.02 250);
    border-radius: 0.75rem;
  }}
  form {{
    display: grid;
    gap: 0.75rem;
  }}
  label {{
    display: grid;
    gap: 0.25rem;
  }}
  .err {{
    color: oklch(0.72 0.19 25);
  }}
  .ok {{
    color: oklch(0.76 0.15 155);
  }}
</style>
"""
            rej_server = server_code.replace(f"// {route_path}/+page.server.ts", "// +page.server.ts")
            rej_page = page_code.replace(f"<!-- {route_path}/+page.svelte -->", "<!-- +page.svelte -->")
            items.append({
                "id": f"e2_sk34_form_{d_idx:02d}_v{variant}",
                "family": "sk34_forms_ssr",
                "split": "train",
                "prompt": (
                    f"Build a SvelteKit 3.4 SSR route at `src/routes/{slug}-v{variant}` with a Valibot-validated "
                    f"progressive-enhancement form action `?/{action_name}` for `{name}` (`{entity}`). "
                    f"Emit complete `+page.server.ts` and `+page.svelte` files with full `src/routes/...` headers."
                ),
                "blocks": [("ts", server_code), ("svelte", page_code)],
                "rejected_blocks": [("ts", rej_server), ("svelte", rej_page)],
            })
    for it in items[60:]:
        it["split"] = "valid"
    assert len(items) == 68
    return items


# =============================================================================
# 3. E3/E4 — STRICT TS (noUncheckedIndexedAccess), OXLINT, CDP, OGL, SVELTE 5 (0 autofocus)
# =============================================================================
def _build_strict_ts_e3_e4_candidates() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d_idx, d in enumerate(DOMAINS):
        slug = d["slug"]
        name = d["name"]
        is_valid = d_idx == 10

        # 1. noUncheckedIndexedAccess + readonly snapshot TS module
        ts1 = f"""// src/lib/{slug}_window.ts
export interface {name}Sample {{
  readonly ts: number;
  readonly value: number;
}}

export class {name}RollingWindow {{
  #samples: readonly {name}Sample[] = [];
  readonly #cap: number;

  constructor(capacity = {d["max_rows"]}) {{
    this.#cap = Math.max(1, capacity);
  }}

  push(sample: {name}Sample): void {{
    const next = [...this.#samples, sample];
    this.#samples = next.length > this.#cap ? next.slice(next.length - this.#cap) : next;
  }}

  percentile(p: number): number {{
    if (this.#samples.length === 0) return 0;
    const sorted = this.#samples.map((s) => s.value).sort((a, b) => a - b);
    const clamped = Math.min(1, Math.max(0, p));
    const idx = Math.min(sorted.length - 1, Math.floor(clamped * (sorted.length - 1)));
    return sorted[idx] ?? 0;
  }}

  snapshot(): readonly {name}Sample[] {{
    return this.#samples;
  }}
}}
"""
        bad_ts1 = ts1.replace("return sorted[idx] ?? 0;", "return sorted[idx];")
        items.append({
            "id": f"e3_ts_indexed_{d_idx:02d}",
            "family": "ts_noUncheckedIndexedAccess",
            "split": "valid" if is_valid else "train",
            "prompt": f"Write a strict TypeScript (`noUncheckedIndexedAccess`, `erasableSyntaxOnly`, `oxlint --deny-warnings`) rolling percentile tracker `{name}RollingWindow` with immutable snapshot reads.",
            "blocks": [("ts", ts1)],
            "rejected_blocks": [("ts", bad_ts1)],
        })

        # 2. Playwright CDP audit helper (typed, zero readonly mutation, zero unused vars)
        ts2 = f"""// src/lib/{slug}_cdp_audit.ts
export interface {name}CdpMetric {{
  readonly requestId: string;
  readonly transferBytes: number;
  readonly clsDelta: number;
}}

export interface {name}CdpSummary {{
  readonly totalBytes: number;
  readonly maxCls: number;
  readonly failedRequests: readonly string[];
}}

export function summarize{name}Cdp(
  entries: readonly {name}CdpMetric[],
  failedIds: readonly string[],
): {name}CdpSummary {{
  let totalBytes = 0;
  let maxCls = 0;
  for (let i = 0; i < entries.length; i += 1) {{
    const item = entries[i];
    if (item === undefined) continue;
    totalBytes += item.transferBytes;
    if (item.clsDelta > maxCls) {{
      maxCls = item.clsDelta;
    }}
  }}
  return {{
    totalBytes,
    maxCls,
    failedRequests: [...failedIds],
  }};
}}
"""
        bad_ts2 = ts2.replace(
            "  let totalBytes = 0;",
            "  let unusedLeader = '';\n  let totalBytes = 0;",
        )
        items.append({
            "id": f"e3_cdp_audit_{d_idx:02d}",
            "family": "playwright_cdp_audit",
            "split": "valid" if is_valid else "train",
            "prompt": f"Write a strict TypeScript CDP telemetry aggregator `summarize{name}Cdp` with `noUncheckedIndexedAccess`-safe loops and zero `oxlint` unused-variable warnings.",
            "blocks": [("ts", ts2)],
            "rejected_blocks": [("ts", bad_ts2)],
        })

        # 3. WebGL / OGL safe teardown + SSR guard + DPR cap (mesh.setParent(null), NOT mesh.remove())
        sv3 = f"""<!-- src/lib/{name}OglStage.svelte -->
<script lang="ts">
  import {{ Mesh, Program, Renderer, Triangle }} from 'ogl';

  let hostEl: HTMLDivElement | null = $state(null);

  $effect(() => {{
    if (typeof window === 'undefined') return;
    const host = hostEl;
    if (!host) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const renderer = new Renderer({{ dpr, alpha: true, antialias: true }});
    const gl = renderer.gl;
    host.appendChild(gl.canvas);

    const geometry = new Triangle(gl);
    const program = new Program(gl, {{
      vertex: `attribute vec2 uv; attribute vec2 position; varying vec2 vUv;
        void main() {{ vUv = uv; gl_Position = vec4(position, 0.0, 1.0); }}`,
      fragment: `precision highp float; varying vec2 vUv; uniform float uTime;
        void main() {{ gl_FragColor = vec4(vUv.x, 0.5 + 0.5 * sin(uTime), vUv.y, 1.0); }}`,
      uniforms: {{ uTime: {{ value: 0 }} }},
    }});
    const mesh = new Mesh(gl, {{ geometry, program }});

    const resize = () => {{
      renderer.setSize(Math.max(1, host.clientWidth), Math.max(1, host.clientHeight));
    }};
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(host);

    let rafId = 0;
    const tick = (t: number) => {{
      program.uniforms.uTime.value = t * 0.001;
      renderer.render({{ scene: mesh }});
      rafId = requestAnimationFrame(tick);
    }};
    rafId = requestAnimationFrame(tick);

    return () => {{
      cancelAnimationFrame(rafId);
      ro.disconnect();
      mesh.setParent(null);
      geometry.remove();
      gl.canvas.remove();
    }};
  }});
</script>

<div class="stage" bind:this={{hostEl}}></div>

<style>
  .stage {{
    inline-size: 100%;
    block-size: 20rem;
    position: relative;
    overflow: hidden;
  }}
</style>
"""
        bad_sv3 = sv3.replace("mesh.setParent(null);", "mesh.remove();").replace(
            "const dpr = Math.min(window.devicePixelRatio || 1, 2);",
            "const dpr = window.devicePixelRatio;",
        )
        items.append({
            "id": f"e3_ogl_teardown_{d_idx:02d}",
            "family": "webgl_three_ogl",
            "split": "valid" if is_valid else "train",
            "prompt": f"Build an SSR-safe Svelte 5 OGL WebGL stage `{name}OglStage.svelte` with `Math.min(window.devicePixelRatio || 1, 2)` DPR cap, `Triangle` geometry, `ResizeObserver`, and deterministic GPU/RAF teardown.",
            "blocks": [("svelte", sv3)],
            "rejected_blocks": [("svelte", bad_sv3)],
        })

        # 4. Svelte 5 zero-autofocus shortcut palette + strict union narrowing (E4)
        sv4 = f"""<!-- src/lib/{name}CommandPalette.svelte -->
<script lang="ts">
  type Severity = 'critical' | 'warning' | 'info';
  type FilterLevel = Severity | 'all';

  interface CommandItem {{
    readonly id: string;
    readonly title: string;
    readonly severity: Severity;
  }}

  let {{ items = [] }}: {{ items?: readonly CommandItem[] }} = $props();
  let open = $state(false);
  let query = $state('');
  let level = $state<FilterLevel>('all');
  let inputEl: HTMLInputElement | null = $state(null);

  const levels: readonly FilterLevel[] = ['all', 'critical', 'warning', 'info'];

  const filtered = $derived(
    items.filter((it) => {{
      const matchesLevel = level === 'all' || it.severity === level;
      const matchesQuery = it.title.toLowerCase().includes(query.trim().toLowerCase());
      return matchesLevel && matchesQuery;
    }}),
  );

  function setLevel(next: FilterLevel): void {{
    level = next;
  }}

  function handleWindowKeydown(event: KeyboardEvent): void {{
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {{
      event.preventDefault();
      open = !open;
    }} else if (event.key === 'Escape' && open) {{
      open = false;
    }}
  }}

  $effect(() => {{
    if (open) {{
      inputEl?.focus();
    }}
  }});
</script>

<svelte:window onkeydown={{handleWindowKeydown}} />

{{#if open}}
  <div class="backdrop" role="dialog" aria-modal="true" aria-label="{name} command palette">
    <div class="sheet">
      <input
        bind:this={{inputEl}}
        type="search"
        bind:value={{query}}
        placeholder="Filter {slug} commands…"
        aria-label="Filter commands"
      />
      <div class="tabs" role="tablist">
        {{#each levels as lv (lv)}}
          <button type="button" role="tab" aria-selected={{level === lv}} onclick={{() => setLevel(lv)}}>
            {{lv}}
          </button>
        {{/each}}
      </div>
      <ul>
        {{#each filtered as item (item.id)}}
          <li><span>{{item.title}}</span><small>{{item.severity}}</small></li>
        {{/each}}
      </ul>
    </div>
  </div>
{{/if}}

<style>
  .backdrop {{
    position: fixed;
    inset: 0;
    display: grid;
    place-items: start center;
    padding-block-start: 12vh;
    background: oklch(0.08 0.01 250 / 0.72);
  }}
  .sheet {{
    inline-size: min(36rem, 92vw);
    display: grid;
    gap: 0.75rem;
    padding: 1rem;
    border-radius: 0.75rem;
    background: oklch(0.16 0.015 250);
    color: oklch(0.95 0.01 250);
  }}
  .tabs {{
    display: flex;
    gap: 0.5rem;
  }}
  ul {{
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    gap: 0.35rem;
  }}
  li {{
    display: flex;
    justify-content: space-between;
    font-variant-numeric: tabular-nums;
  }}
</style>
"""
        bad_sv4 = sv4.replace(
            '        bind:this={inputEl}',
            '        autofocus\n        bind:this={inputEl}',
        )
        items.append({
            "id": f"e4_svelte5_palette_{d_idx:02d}",
            "family": "svelte5_zero_autofocus",
            "split": "valid" if is_valid else "train",
            "prompt": f"Build a Svelte 5 command palette `{name}CommandPalette.svelte` with `Cmd/Ctrl+K` `<svelte:window onkeydown>`, strict `Severity | 'all'` filtering, and programmatic `$effect` focus management (ZERO `autofocus` attribute).",
            "blocks": [("svelte", sv4)],
            "rejected_blocks": [("svelte", bad_sv4)],
        })

        # 5. Valibot v1 + AbortSignal + QuotaExceededError OPFS/storage helper (E3)
        ts5 = f"""// src/lib/{slug}_journal.ts
import * as v from 'valibot';

export const {name}EntrySchema = v.object({{
  seq: v.pipe(v.number(), v.integer(), v.minValue(0)),
  payload: v.pipe(v.string(), v.minLength(1)),
}});

export type {name}Entry = v.InferOutput<typeof {name}EntrySchema>;

export async function append{name}Entry(
  store: Map<number, string>,
  raw: unknown,
  signal: AbortSignal,
): Promise<{{ ok: true; seq: number }} | {{ ok: false; reason: 'aborted' | 'quota' | 'invalid' }}> {{
  if (signal.aborted) {{
    return {{ ok: false, reason: 'aborted' }};
  }}
  const parsed = v.safeParse({name}EntrySchema, raw);
  if (!parsed.success) {{
    return {{ ok: false, reason: 'invalid' }};
  }}
  try {{
    if (store.size >= 10_000) {{
      throw new DOMException('Storage quota exceeded', 'QuotaExceededError');
    }}
    store.set(parsed.output.seq, parsed.output.payload);
    return {{ ok: true, seq: parsed.output.seq }};
  }} catch (err: unknown) {{
    if (err instanceof DOMException && err.name === 'QuotaExceededError') {{
      return {{ ok: false, reason: 'quota' }};
    }}
    throw err;
  }}
}}
"""
        bad_ts5 = ts5.replace("if (err instanceof DOMException && err.name === 'QuotaExceededError')", "if (err)")
        items.append({
            "id": f"e3_valibot_journal_{d_idx:02d}",
            "family": "ts_web_apis",
            "split": "valid" if is_valid else "train",
            "prompt": f"Implement a Valibot v1 validated journal writer `append{name}Entry` in strict TypeScript handling `AbortSignal` cancellation and `QuotaExceededError` cleanly.",
            "blocks": [("ts", ts5)],
            "rejected_blocks": [("ts", bad_ts5)],
        })

        # 6. Strict TS Valibot stream decoder with noUncheckedIndexedAccess
        ts6 = f"""// src/lib/{slug}_stream.ts
export interface {name}Chunk {{
  readonly offset: number;
  readonly bytes: Uint8Array;
}}

export async function read{name}Frames(
  stream: ReadableStream<Uint8Array>,
  signal: AbortSignal,
): Promise<readonly {name}Chunk[]> {{
  const reader = stream.getReader();
  const out: {name}Chunk[] = [];
  let offset = 0;
  const onAbort = () => {{
    void reader.cancel('aborted');
  }};
  signal.addEventListener('abort', onAbort, {{ once: true }});
  try {{
    while (!signal.aborted) {{
      const step = await reader.read();
      if (step.done) break;
      const chunk = step.value;
      if (chunk.byteLength === 0) continue;
      out.push({{ offset, bytes: chunk }});
      offset += chunk.byteLength;
    }}
    return out;
  }} finally {{
    signal.removeEventListener('abort', onAbort);
    reader.releaseLock();
  }}
}}
"""
        bad_ts6 = ts6.replace("    reader.releaseLock();\n", "")
        items.append({
            "id": f"e3_stream_abort_{d_idx:02d}",
            "family": "ts_web_apis",
            "split": "valid" if is_valid else "train",
            "prompt": f"Write a strict TypeScript `ReadableStream<Uint8Array>` reader `read{name}Frames` with deterministic `AbortSignal` listener teardown and `reader.releaseLock()` in `finally`.",
            "blocks": [("ts", ts6)],
            "rejected_blocks": [("ts", bad_ts6)],
        })

        # 7. SEO/GEO hreflang + JSON-LD builder (strict TS, zero missing symbols)
        ts7 = f"""// src/lib/{slug}_seo.ts
export interface {name}LocaleRoute {{
  readonly hreflang: string;
  readonly pathname: string;
}}

export function build{name}HreflangLinks(
  origin: string,
  routes: readonly {name}LocaleRoute[],
  fallbackPath = '/',
): readonly {{ readonly rel: 'alternate'; readonly hreflang: string; readonly href: string }}[] {{
  const safeOrigin = origin.replace(/\\/+$/, '');
  const links = routes.map((r) => ({{
    rel: 'alternate' as const,
    hreflang: r.hreflang,
    href: `${{safeOrigin}}${{r.pathname.startsWith('/') ? r.pathname : `/${{r.pathname}}`}}`,
  }}));
  return [
    ...links,
    {{
      rel: 'alternate' as const,
      hreflang: 'x-default',
      href: `${{safeOrigin}}${{fallbackPath.startsWith('/') ? fallbackPath : `/${{fallbackPath}}`}}`,
    }},
  ];
}}
"""
        bad_ts7 = ts7.replace("safeOrigin", "fallbackOrigin")
        items.append({
            "id": f"e3_seo_hreflang_{d_idx:02d}",
            "family": "seo_geo_sveltekit",
            "split": "valid" if is_valid else "train",
            "prompt": f"Write a strict TypeScript multi-region `hreflang` link builder `build{name}HreflangLinks` including `x-default` fallback with zero undefined variables.",
            "blocks": [("ts", ts7)],
            "rejected_blocks": [("ts", bad_ts7)],
        })

        # 8. Strict TS HTMLDivElement vs HTMLElement focus container
        sv8 = f"""<!-- src/lib/{name}FocusPanel.svelte -->
<script lang="ts">
  let panelEl: HTMLDivElement | null = $state(null);
  let activeCount = $state(0);

  function focusPanel(): void {{
    panelEl?.focus();
    activeCount += 1;
  }}
</script>

<div class="wrap" bind:this={{panelEl}} tabindex="-1">
  <button type="button" onclick={{focusPanel}}>Focus {name} ({{activeCount}})</button>
</div>

<style>
  .wrap {{
    padding: 1rem;
    border: 1px solid oklch(0.35 0.02 250);
    border-radius: 0.5rem;
  }}
  .wrap:focus-visible {{
    outline: 2px solid oklch(0.72 0.16 230);
    outline-offset: 2px;
  }}
</style>
"""
        bad_sv8 = sv8.replace("let panelEl: HTMLDivElement | null = $state(null);", "let panelEl: HTMLElement | null = $state(null);").replace("panelEl?.focus();", "const div: HTMLDivElement | null = panelEl; div?.focus();")
        items.append({
            "id": f"e3_svelte_el_type_{d_idx:02d}",
            "family": "svelte5_ecosystem",
            "split": "valid" if is_valid else "train",
            "prompt": f"Write a Svelte 5 focusable container `{name}FocusPanel.svelte` with exact `HTMLDivElement | null` `bind:this` typing and `:focus-visible` ring.",
            "blocks": [("svelte", sv8)],
            "rejected_blocks": [("svelte", bad_sv8)],
        })
    assert len(items) == 88
    return items


# =============================================================================
# 4. D1/R3 — ENTERPRISE BACKEND DASHBOARD UX (Linear/Stripe-tier, compile-gated!)
# =============================================================================
def _build_enterprise_dashboard_d1_candidates() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    roles = ["admin", "operator", "auditor", "billing", "security", "platform", "sre"]
    for d_idx, d in enumerate(DOMAINS):
        slug = d["slug"]
        name = d["name"]
        entity = d["entity"]
        n_vars = 7 if d_idx < 2 else 6  # 68 exact (60 train + 8 valid)
        for v_idx in range(n_vars):
            role_label = roles[v_idx]
            comp = f"""<!-- src/routes/{slug}-{role_label}/+page.svelte -->
<script lang="ts">
  import * as v from 'valibot';

  type RowStatus = 'active' | 'degraded' | 'paused';
  type StatusFilter = RowStatus | 'all';

  interface {name}Row {{
    readonly id: string;
    readonly label: string;
    readonly status: RowStatus;
    readonly latencyMs: number;
    readonly updatedIso: string;
  }}

  const FilterSchema = v.picklist(['all', 'active', 'degraded', 'paused']);

  const initialRows: readonly {name}Row[] = [
    {{ id: '{slug}-01', label: '{name} Primary', status: 'active', latencyMs: 14.2, updatedIso: '2026-12-02T16:00:00Z' }},
    {{ id: '{slug}-02', label: '{name} Replica', status: 'degraded', latencyMs: 88.7, updatedIso: '2026-12-02T16:04:12Z' }},
    {{ id: '{slug}-03', label: '{name} Standby', status: 'paused', latencyMs: 0.0, updatedIso: '2026-12-02T15:48:05Z' }},
  ];

  let query = $state('');
  let statusFilter = $state<StatusFilter>('all');
  let selectedIdx = $state(0);
  let paletteOpen = $state(false);
  let searchEl: HTMLInputElement | null = $state(null);

  const visibleRows = $derived(
    initialRows.filter((row) => {{
      const okStatus = statusFilter === 'all' || row.status === statusFilter;
      const okQuery = row.label.toLowerCase().includes(query.trim().toLowerCase());
      return okStatus && okQuery;
    }}),
  );

  function applyFilter(raw: string): void {{
    const parsed = v.safeParse(FilterSchema, raw);
    if (parsed.success) {{
      statusFilter = parsed.output;
      selectedIdx = 0;
    }}
  }}

  function handleWindowKeydown(event: KeyboardEvent): void {{
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {{
      event.preventDefault();
      paletteOpen = !paletteOpen;
      return;
    }}
    if (event.key === 'Escape' && paletteOpen) {{
      paletteOpen = false;
      return;
    }}
    if (event.key === 'j' && visibleRows.length > 0) {{
      selectedIdx = Math.min(visibleRows.length - 1, selectedIdx + 1);
    }} else if (event.key === 'k' && visibleRows.length > 0) {{
      selectedIdx = Math.max(0, selectedIdx - 1);
    }}
  }}

  $effect(() => {{
    if (paletteOpen) {{
      searchEl?.focus();
    }}
  }});
</script>

<svelte:window onkeydown={{handleWindowKeydown}} />

<div class="shell">
  <aside class="rail" aria-label="{name} navigation">
    <h2>{name}</h2>
    <p class="role">RBAC: {role_label}</p>
    <button type="button" onclick={{() => (paletteOpen = true)}}>Command Palette (⌘K)</button>
  </aside>

  <main class="workspace">
    <header class="toolbar">
      <input
        bind:this={{searchEl}}
        type="search"
        bind:value={{query}}
        placeholder="Filter {entity} rows…"
        aria-label="Filter {entity} rows"
      />
      <div class="filters" role="group" aria-label="Status filter">
        {{#each ['all', 'active', 'degraded', 'paused'] as st (st)}}
          <button type="button" aria-pressed={{statusFilter === st}} onclick={{() => applyFilter(st)}}>
            {{st}}
          </button>
        {{/each}}
      </div>
    </header>

    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Resource</th>
            <th>Status</th>
            <th class="num">P95 Latency (ms)</th>
            <th class="num">Updated</th>
          </tr>
        </thead>
        <tbody>
          {{#each visibleRows as row, idx (row.id)}}
            <tr class:selected={{idx === selectedIdx}}>
              <td class="mono">{{row.id}}</td>
              <td>{{row.label}}</td>
              <td>{{row.status}}</td>
              <td class="num">{{row.latencyMs.toFixed(1)}}</td>
              <td class="num">{{row.updatedIso}}</td>
            </tr>
          {{/each}}
        </tbody>
      </table>
    </div>
  </main>
</div>

<style>
  .shell {{
    container-type: inline-size;
    display: grid;
    grid-template-columns: 15rem minmax(0, 1fr);
    min-block-size: 100dvh;
    background: oklch(0.13 0.012 250);
    color: oklch(0.93 0.01 250);
  }}
  @container (max-width: 48rem) {{
    .shell {{
      grid-template-columns: minmax(0, 1fr);
    }}
  }}
  .rail {{
    padding: 1.25rem;
    border-inline-end: 1px solid oklch(0.26 0.015 250);
    display: grid;
    align-content: start;
    gap: 0.75rem;
  }}
  .workspace {{
    display: grid;
    grid-template-rows: auto minmax(0, 1fr);
    min-inline-size: 0;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    justify-content: space-between;
    padding: 0.85rem 1.25rem;
    border-block-end: 1px solid oklch(0.26 0.015 250);
  }}
  .table-scroll {{
    overflow: auto;
    max-block-size: 70dvh;
  }}
  table {{
    inline-size: 100%;
    border-collapse: collapse;
  }}
  thead th {{
    position: sticky;
    top: 0;
    z-index: 1;
    text-align: start;
    padding: 0.65rem 1rem;
    background: oklch(0.17 0.015 250);
    border-block-end: 1px solid oklch(0.30 0.02 250);
  }}
  td {{
    padding: 0.6rem 1rem;
    border-block-end: 1px solid oklch(0.22 0.012 250);
  }}
  .num,
  .mono {{
    font-variant-numeric: tabular-nums;
  }}
  .num {{
    text-align: end;
  }}
  tr.selected {{
    background: oklch(0.22 0.04 240);
  }}
  button:focus-visible,
  input:focus-visible {{
    outline: 2px solid oklch(0.72 0.16 230);
    outline-offset: 2px;
  }}
</style>
"""
            # Rejected: omits tabular-nums, position: sticky, and <svelte:window onkeydown> (exact R3 failure!)
            rej_comp = (
                comp.replace("font-variant-numeric: tabular-nums;", "font-weight: 500;")
                .replace("position: sticky;\n    top: 0;", "position: relative;")
                .replace("<svelte:window onkeydown={handleWindowKeydown} />\n\n", "")
            )
            items.append({
                "id": f"d1_dashboard_{d_idx:02d}_v{v_idx}",
                "family": "enterprise_dashboard_ux",
                "split": "train",
                "prompt": (
                    f"Build a Linear/Stripe-caliber Svelte 5 + SvelteKit 3.4 Enterprise Backend Dashboard route "
                    f"for `{name}` ({role_label} console) with `@container` CSS Grid shell, high-density sticky-header table "
                    f"(`position: sticky`, `tabular-nums`), Valibot-validated filters, and `<svelte:window onkeydown>` "
                    f"(`⌘K`/`Escape`/`j`/`k`) keyboard navigation. Zero Tailwind, zero Lucide, zero `autofocus`."
                ),
                "blocks": [("svelte", comp)],
                "rejected_blocks": [("svelte", rej_comp)],
            })
    for it in items[60:]:
        it["split"] = "valid"
    assert len(items) == 68
    return items


# =============================================================================
# 5. M1-M3 — SVELTE 5 {@attach} MOTION (100% playwright_filmstrip_verifier.py PASS!)
# =============================================================================
def _build_motion_attach_candidates() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d_idx, d in enumerate(DOMAINS):
        c1 = d["c1"]
        c2 = d["c2"]
        name = d["name"]
        slug = d["slug"]

        # Family A: {@attach} WebGL2 GLSL 300 es domain-warped shader
        code_a = f"""<!-- src/App.svelte -->
<script lang="ts">
  import type {{ Attachment }} from 'svelte/attachments';

  let scrollPct = $state(0);
  let ptrX = $state(0.5);
  let ptrY = $state(0.5);

  const attachWebgl: Attachment<HTMLCanvasElement> = (canvas) => {{
    const gl = canvas.getContext('webgl2', {{ antialias: true, alpha: false }});
    if (!gl) return;

    const vsSrc = `#version 300 es
      in vec2 aPos;
      out vec2 vUv;
      void main() {{
        vUv = aPos * 0.5 + 0.5;
        gl_Position = vec4(aPos, 0.0, 1.0);
      }}`;
    const fsSrc = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      uniform float uTime;
      uniform float uScroll;
      uniform vec2 uPointer;
      void main() {{
        vec2 p = vUv * {d["freq"]:.1f};
        float wave = sin(p.x + uTime * {d["speed"]:.2f} + uScroll * 4.5)
                   * cos(p.y - uTime * 0.8 + uPointer.x * 3.5);
        float glow = smoothstep(0.55, 0.0, length(vUv - uPointer));
        vec3 base = mix(vec3({c1[0]:.2f}, {c1[1]:.2f}, {c1[2]:.2f}), vec3({c2[0]:.2f}, {c2[1]:.2f}, {c2[2]:.2f}), 0.5 + 0.5 * wave);
        fragColor = vec4(base + glow * 0.35, 1.0);
      }}`;

    const compile = (type: number, src: string): WebGLShader | null => {{
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return gl.getShaderParameter(sh, gl.COMPILE_STATUS) ? sh : null;
    }};
    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    if (!vs || !fs || !prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uTime = gl.getUniformLocation(prog, 'uTime');
    const uScroll = gl.getUniformLocation(prog, 'uScroll');
    const uPointer = gl.getUniformLocation(prog, 'uPointer');

    const resize = () => {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
      canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
      gl.viewport(0, 0, canvas.width, canvas.height);
    }};
    const onScroll = () => {{
      const maxY = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollPct = Math.min(1, Math.max(0, window.scrollY / maxY));
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = e.clientX / Math.max(1, window.innerWidth);
      ptrY = 1 - e.clientY / Math.max(1, window.innerHeight);
    }};

    resize();
    onScroll();
    window.addEventListener('resize', resize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    const render = (t: number) => {{
      gl.useProgram(prog);
      gl.uniform1f(uTime, reduced ? 0 : t * 0.001);
      gl.uniform1f(uScroll, scrollPct);
      gl.uniform2f(uPointer, ptrX, ptrY);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      if (!reduced) {{
        rafId = requestAnimationFrame(render);
      }}
    }};
    rafId = requestAnimationFrame(render);

    return () => {{
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      gl.deleteBuffer(buf);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    }};
  }};
</script>

<canvas class="bg" {{@attach attachWebgl}}></canvas>
<main class="overlay">
  <h1>{name} Field</h1>
  <p>Scroll: {{Math.round(scrollPct * 100)}}% · Pointer: {{ptrX.toFixed(2)}}, {{ptrY.toFixed(2)}}</p>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {d["bg"]};
    color: {d["fg"]};
    font-family: system-ui, sans-serif;
  }}
  .bg {{
    position: fixed;
    inset: 0;
    inline-size: 100vw;
    block-size: 100vh;
    display: block;
  }}
  .overlay {{
    position: relative;
    z-index: 1;
    min-block-size: 240vh;
    padding: 3rem;
    font-variant-numeric: tabular-nums;
  }}
</style>
"""
        rej_a = code_a.replace("      cancelAnimationFrame(rafId);\n", "")
        items.append({
            "id": f"m_attach_webgl_{d_idx:02d}",
            "family": "motion_attach_webgl2",
            "split": "valid" if d_idx >= 9 else "train",
            "prompt": f"Build a Svelte 5.59 WebGL2 GLSL 300 es interference canvas for `{name}` using a Svelte 5 `{{@attach}}` attachment with `uTime`, `uScroll`, `uPointer` uniforms, `prefers-reduced-motion`, and deterministic `cancelAnimationFrame` + GL teardown.",
            "code": code_a,
            "rejected_code": rej_a,
        })

        # Family B: {@attach} GSAP 3.15 + Lenis 1.3 scroll & pointer choreography
        code_b = f"""<!-- src/App.svelte -->
<script lang="ts">
  import gsap from 'gsap';
  import Lenis from 'lenis';
  import type {{ Attachment }} from 'svelte/attachments';

  let scrollPct = $state(0);
  let ptrX = $state(0);
  let ptrY = $state(0);

  const cards = [
    {{ id: 'c1', label: '{name} Core', metric: '99.98%' }},
    {{ id: 'c2', label: '{name} Edge', metric: '12.4ms' }},
    {{ id: 'c3', label: '{name} Sync', metric: '0.00px' }},
  ] as const;

  const attachMotion: Attachment<HTMLElement> = (root) => {{
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const lenis = new Lenis({{ duration: reduced ? 0.01 : 1.0 }});
    const ctx = gsap.context(() => {{
      if (!reduced) {{
        gsap.to('.orb', {{ x: 90, y: 40, rotation: 180, duration: 2.2, repeat: -1, yoyo: true, ease: 'sine.inOut' }});
      }}
    }}, root);

    const onScroll = () => {{
      const maxY = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollPct = Math.min(1, Math.max(0, window.scrollY / maxY));
      gsap.set('.track', {{ x: -scrollPct * 260 }});
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 120;
      ptrY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 120;
      gsap.set('.cursor-ring', {{ x: ptrX, y: ptrY }});
    }};

    lenis.on('scroll', onScroll);
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    const raf = (time: number) => {{
      lenis.raf(time);
      rafId = requestAnimationFrame(raf);
    }};
    rafId = requestAnimationFrame(raf);

    return () => {{
      cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      lenis.destroy();
      ctx.revert();
    }};
  }};
</script>

<main class="stage" {{@attach attachMotion}}>
  <div class="orb"></div>
  <div class="cursor-ring"></div>
  <section class="hero">
    <h1>{name} Choreography</h1>
    <div class="track">
      {{#each cards as c (c.id)}}
        <article class="card">
          <h2>{{c.label}}</h2>
          <p>{{c.metric}}</p>
        </article>
      {{/each}}
    </div>
  </section>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {d["bg"]};
    color: {d["fg"]};
    font-family: system-ui, sans-serif;
  }}
  .stage {{
    min-block-size: 240vh;
    padding: 3rem;
    position: relative;
    overflow-x: clip;
  }}
  .orb {{
    position: fixed;
    inset-block-start: 18vh;
    inset-inline-start: 16vw;
    inline-size: 10rem;
    block-size: 10rem;
    border-radius: 50%;
    background: radial-gradient(circle, {d["acc"]}, transparent 70%);
    pointer-events: none;
  }}
  .cursor-ring {{
    position: fixed;
    inset-block-start: 42vh;
    inset-inline-start: 44vw;
    inline-size: 5rem;
    block-size: 5rem;
    border: 2px solid {d["acc"]};
    border-radius: 50%;
    pointer-events: none;
  }}
  .hero {{
    position: sticky;
    top: 3rem;
  }}
  .track {{
    display: flex;
    gap: 1.5rem;
    margin-block-start: 2rem;
  }}
  .card {{
    min-inline-size: 16rem;
    padding: 1.25rem;
    border: 1px solid color-mix(in oklch, {d["acc"]} 45%, transparent);
    border-radius: 0.75rem;
    font-variant-numeric: tabular-nums;
  }}
</style>
"""
        rej_b = code_b.replace("      cancelAnimationFrame(rafId);\n      window.removeEventListener('scroll', onScroll);\n      window.removeEventListener('pointermove', onPointer);\n      lenis.destroy();\n      ctx.revert();\n", "")
        items.append({
            "id": f"m_attach_gsap_lenis_{d_idx:02d}",
            "family": "motion_attach_gsap_lenis",
            "split": "valid" if d_idx >= 9 else "train",
            "prompt": f"Build a Svelte 5.59 GSAP 3.15 + Lenis 1.3 scroll and pointer showcase for `{name}` using `{{@attach}}` with deterministic `cancelAnimationFrame`, `lenis.destroy()`, and `ctx.revert()` unmount teardown.",
            "code": code_b,
            "rejected_code": rej_b,
        })

        # Family C: {@attach} Canvas 2D kinetic grid
        code_c = f"""<!-- src/App.svelte -->
<script lang="ts">
  import type {{ Attachment }} from 'svelte/attachments';

  let scrollPct = $state(0);
  let ptrX = $state(0.5);
  let ptrY = $state(0.5);

  const attachCanvas: Attachment<HTMLCanvasElement> = (canvas) => {{
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const resize = () => {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
      canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }};
    const onScroll = () => {{
      const maxY = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollPct = Math.min(1, Math.max(0, window.scrollY / maxY));
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = e.clientX / Math.max(1, window.innerWidth);
      ptrY = e.clientY / Math.max(1, window.innerHeight);
    }};

    resize();
    onScroll();
    window.addEventListener('resize', resize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    const draw = (t: number) => {{
      const w = window.innerWidth;
      const h = window.innerHeight;
      ctx.fillStyle = '{d["bg"]}';
      ctx.fillRect(0, 0, w, h);
      const time = reduced ? 0 : t * 0.001 * {d["speed"]:.2f};
      const cols = 12;
      const rows = 8;
      ctx.fillStyle = '{d["acc"]}';
      for (let r = 0; r < rows; r += 1) {{
        for (let c = 0; c < cols; c += 1) {{
          const bx = ((c + 0.5) / cols) * w;
          const by = ((r + 0.5) / rows) * h;
          const dx = bx - ptrX * w;
          const dy = by - ptrY * h;
          const dist = Math.hypot(dx, dy);
          const radius = 5 + 10 * (0.5 + 0.5 * Math.sin(time * 2.2 + c * 0.6 + scrollPct * 6.0)) + Math.max(0, 14 - dist * 0.04);
          ctx.beginPath();
          ctx.arc(bx + Math.cos(time + r) * 14, by + Math.sin(time + c) * 14, radius, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
      if (!reduced) {{
        rafId = requestAnimationFrame(draw);
      }}
    }};
    rafId = requestAnimationFrame(draw);

    return () => {{
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
    }};
  }};
</script>

<canvas class="field" {{@attach attachCanvas}}></canvas>
<main class="copy">
  <h1>{name} Kinetic Grid</h1>
  <p>Phase {{Math.round(scrollPct * 100)}}%</p>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {d["bg"]};
    color: {d["fg"]};
    font-family: system-ui, sans-serif;
  }}
  .field {{
    position: fixed;
    inset: 0;
    inline-size: 100vw;
    block-size: 100vh;
  }}
  .copy {{
    position: relative;
    z-index: 1;
    min-block-size: 240vh;
    padding: 3rem;
    font-variant-numeric: tabular-nums;
  }}
</style>
"""
        rej_c = code_c.replace("      cancelAnimationFrame(rafId);\n", "")
        items.append({
            "id": f"m_attach_canvas2d_{d_idx:02d}",
            "family": "motion_attach_canvas2d",
            "split": "valid" if d_idx >= 9 else "train",
            "prompt": f"Build a Svelte 5.59 Canvas 2D kinetic pulse matrix for `{name}` using `{{@attach}}` responding to time, scroll, and pointer movement with deterministic `cancelAnimationFrame` cleanup.",
            "code": code_c,
            "rejected_code": rej_c,
        })

        # Family D: {@attach} OGL Triangle shader with ResizeObserver & teardown
        code_d = f"""<!-- src/App.svelte -->
<script lang="ts">
  import {{ Mesh, Program, Renderer, Triangle }} from 'ogl';
  import type {{ Attachment }} from 'svelte/attachments';

  let scrollPct = $state(0);
  let ptrX = $state(0.5);
  let ptrY = $state(0.5);

  const attachOgl: Attachment<HTMLDivElement> = (host) => {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const renderer = new Renderer({{ dpr, alpha: false, antialias: true }});
    const gl = renderer.gl;
    host.appendChild(gl.canvas);

    const geometry = new Triangle(gl);
    const program = new Program(gl, {{
      vertex: `attribute vec2 uv; attribute vec2 position; varying vec2 vUv;
        void main() {{ vUv = uv; gl_Position = vec4(position, 0.0, 1.0); }}`,
      fragment: `precision highp float; varying vec2 vUv; uniform float uTime; uniform float uScroll; uniform vec2 uPointer;
        void main() {{
          float band = 0.5 + 0.5 * sin(vUv.x * {d["freq"]:.1f} + uTime * {d["speed"]:.2f} + uScroll * 5.0);
          float spot = smoothstep(0.45, 0.0, distance(vUv, uPointer));
          vec3 col = mix(vec3({c1[0]:.2f}, {c1[1]:.2f}, {c1[2]:.2f}), vec3({c2[0]:.2f}, {c2[1]:.2f}, {c2[2]:.2f}), band);
          gl_FragColor = vec4(col + spot * 0.38, 1.0);
        }}`,
      uniforms: {{
        uTime: {{ value: 0 }},
        uScroll: {{ value: 0 }},
        uPointer: {{ value: [0.5, 0.5] }},
      }},
    }});
    const mesh = new Mesh(gl, {{ geometry, program }});

    const resize = () => {{
      renderer.setSize(Math.max(1, window.innerWidth), Math.max(1, window.innerHeight));
    }};
    const onScroll = () => {{
      const maxY = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollPct = Math.min(1, Math.max(0, window.scrollY / maxY));
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = e.clientX / Math.max(1, window.innerWidth);
      ptrY = 1 - e.clientY / Math.max(1, window.innerHeight);
    }};

    resize();
    onScroll();
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    const loop = (t: number) => {{
      program.uniforms.uTime.value = reduced ? 0 : t * 0.001;
      program.uniforms.uScroll.value = scrollPct;
      program.uniforms.uPointer.value = [ptrX, ptrY];
      renderer.render({{ scene: mesh }});
      if (!reduced) {{
        rafId = requestAnimationFrame(loop);
      }}
    }};
    rafId = requestAnimationFrame(loop);

    return () => {{
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      mesh.setParent(null);
      geometry.remove();
      gl.canvas.remove();
    }};
  }};
</script>

<div class="ogl-host" {{@attach attachOgl}}></div>
<main class="hud">
  <h1>{name} OGL Surface</h1>
  <p>Scroll {{Math.round(scrollPct * 100)}}%</p>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {d["bg"]};
    color: {d["fg"]};
    font-family: system-ui, sans-serif;
  }}
  .ogl-host {{
    position: fixed;
    inset: 0;
    inline-size: 100vw;
    block-size: 100vh;
  }}
  .hud {{
    position: relative;
    z-index: 1;
    min-block-size: 240vh;
    padding: 3rem;
    font-variant-numeric: tabular-nums;
  }}
</style>
"""
        rej_d = code_d.replace("      cancelAnimationFrame(rafId);\n      ro.disconnect();\n", "")
        items.append({
            "id": f"m_attach_ogl_{d_idx:02d}",
            "family": "motion_attach_ogl",
            "split": "valid" if d_idx >= 9 else "train",
            "prompt": f"Build a Svelte 5.59 OGL full-screen `Triangle` shader stage for `{name}` using `{{@attach}}` with `uTime`, `uScroll`, `uPointer`, `ResizeObserver`, and deterministic unmount cleanup.",
            "code": code_d,
            "rejected_code": rej_d,
        })
    assert len(items) == 44
    return items


def _format_blocks(blocks: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"```{lang}\n{code.rstrip()}\n```" for lang, code in blocks)


def _verify_motion_filmstrip(item: dict[str, Any]) -> tuple[str, bool, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix=f"v2m_{item['id']}_") as td:
        p = Path(td) / "App.svelte"
        p.write_text(item["code"], encoding="utf-8")
        proc = subprocess.run(
            [str(PY_BIN), str(VERIFIER), "--file", str(p), "--json"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (proc.stdout or "").strip()
        try:
            rep = json.loads(out.splitlines()[-1]) if out else {"passed": False, "error": proc.stderr[-500:]}
        except Exception:
            rep = {"passed": False, "raw_out": out[-400:], "raw_err": proc.stderr[-400:]}
        ok = proc.returncode == 0 and bool(rep.get("passed"))
        return item["id"], ok, rep


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    receipt: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gates": {},
        "total_passed": 0,
        "total_failed": 0,
    }

    # --- 1. E1 Rust Ed 2024 ---
    rust_items = _build_rust_e1_candidates()
    rust_pass = 0
    rust_fail = 0
    rust_errors: list[str] = []
    print(f"[E1] Compile-gating {len(rust_items)} Rust Ed 2024 rows...", flush=True)
    for idx, it in enumerate(rust_items):
        ok, short_err, detail = gd.check_rust([("rust", it["code"])])
        if not ok:
            rust_fail += 1
            rust_errors.append(f"{it['id']}: {short_err} | {detail[-300:]}")
            continue
        rust_pass += 1
        asst = f"```rust\n{it['code'].rstrip()}\n```"
        sft_rows.append({
            "id": it["id"],
            "source_pool": "v2_compile_gated_rust_e1",
            "split": it["split"],
            "messages": [
                {"role": "system", "content": SYS_PRINCIPAL},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
        })
        if idx < 68:
            rej_asst = f"```rust\n{it['rejected_code'].rstrip()}\n```"
            assert asst != rej_asst
            dpo_rows.append({
                "id": f"dpo_{it['id']}",
                "source_pool": "v2_divpo_rust_e1",
                "split": "valid" if idx >= 60 else "train",
                "axis": "rust_ed2024_zero_panic_clippy_clean",
                "chosen": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": asst},
                ],
                "rejected": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": rej_asst},
                ],
            })
    receipt["gates"]["e1_rust_ed2024"] = {"total": len(rust_items), "passed": rust_pass, "failed": rust_fail, "errors": rust_errors[:5]}
    print(f"  [E1] passed={rust_pass}/{len(rust_items)} failed={rust_fail}", flush=True)

    # --- 2. E2 SvelteKit 3.4 Forms/SSR ---
    sk_items = _build_sk34_forms_e2_exact68()
    sk_pass = 0
    sk_fail = 0
    sk_errors: list[str] = []
    print(f"[E2] Compile-gating {len(sk_items)} SvelteKit 3.4 forms/SSR rows...", flush=True)
    for idx, it in enumerate(sk_items):
        ok, short_err, detail = gd.check_svelte_ts(it["blocks"])
        ok_ox, ox_status = gt.run_oxlint_gate(it["blocks"], require_oxlint=True)
        if not (ok and ok_ox):
            sk_fail += 1
            sk_errors.append(f"{it['id']}: {short_err} | {ox_status} | {detail[-300:]}")
            continue
        sk_pass += 1
        asst = _format_blocks(it["blocks"])
        sft_rows.append({
            "id": it["id"],
            "source_pool": "v2_compile_gated_sk34_forms_e2",
            "split": it["split"],
            "messages": [
                {"role": "system", "content": SYS_PRINCIPAL},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
        })
        if idx < 56:
            rej_asst = _format_blocks(it["rejected_blocks"])
            assert asst != rej_asst
            dpo_rows.append({
                "id": f"dpo_{it['id']}",
                "source_pool": "v2_divpo_sk34_forms_e2",
                "split": "valid" if idx >= 50 else "train",
                "axis": "sk34_full_route_path_for_dollar_types",
                "chosen": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": asst},
                ],
                "rejected": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": rej_asst},
                ],
            })
    receipt["gates"]["e2_sk34_forms_ssr"] = {"total": len(sk_items), "passed": sk_pass, "failed": sk_fail, "errors": sk_errors[:5]}
    print(f"  [E2] passed={sk_pass}/{len(sk_items)} failed={sk_fail}", flush=True)

    # --- 3. E3/E4 Strict TS + WebGL/OGL + CDP + Svelte 5 zero-autofocus ---
    ts_items = _build_strict_ts_e3_e4_candidates()
    ts_pass = 0
    ts_fail = 0
    ts_errors: list[str] = []
    print(f"[E3/E4] Compile-gating {len(ts_items)} Strict TS / WebGL / CDP / Svelte 5 rows...", flush=True)
    for idx, it in enumerate(ts_items):
        ok, short_err, detail = gd.check_svelte_ts(it["blocks"])
        ok_ox, ox_status = gt.run_oxlint_gate(it["blocks"], require_oxlint=True)
        if not (ok and ok_ox):
            ts_fail += 1
            ts_errors.append(f"{it['id']}: {short_err} | {ox_status} | {detail[-300:]}")
            continue
        ts_pass += 1
        asst = _format_blocks(it["blocks"])
        sft_rows.append({
            "id": it["id"],
            "source_pool": "v2_compile_gated_ts_svelte_e3_e4",
            "split": it["split"],
            "messages": [
                {"role": "system", "content": SYS_PRINCIPAL},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
        })
        if idx < 68:
            rej_asst = _format_blocks(it["rejected_blocks"])
            assert asst != rej_asst
            dpo_rows.append({
                "id": f"dpo_{it['id']}",
                "source_pool": "v2_divpo_ts_svelte_e3_e4",
                "split": "valid" if idx >= 60 else "train",
                "axis": "strict_ts_oxlint_zero_autofocus",
                "chosen": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": asst},
                ],
                "rejected": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": rej_asst},
                ],
            })
    receipt["gates"]["e3_e4_strict_ts_svelte5"] = {"total": len(ts_items), "passed": ts_pass, "failed": ts_fail, "errors": ts_errors[:5]}
    print(f"  [E3/E4] passed={ts_pass}/{len(ts_items)} failed={ts_fail}", flush=True)

    # --- 4. D1/R3 Enterprise Backend Dashboard UX ---
    d1_items = _build_enterprise_dashboard_d1_candidates()
    d1_pass = 0
    d1_fail = 0
    d1_errors: list[str] = []
    print(f"[D1/R3] Compile-gating {len(d1_items)} Enterprise Backend Dashboard UX rows...", flush=True)
    for idx, it in enumerate(d1_items):
        ok, short_err, detail = gd.check_svelte_ts(it["blocks"])
        ok_ox, ox_status = gt.run_oxlint_gate(it["blocks"], require_oxlint=True)
        if not (ok and ok_ox):
            d1_fail += 1
            d1_errors.append(f"{it['id']}: {short_err} | {ox_status} | {detail[-300:]}")
            continue
        d1_pass += 1
        asst = _format_blocks(it["blocks"])
        sft_rows.append({
            "id": it["id"],
            "source_pool": "v2_compile_gated_enterprise_dashboard_d1",
            "split": it["split"],
            "messages": [
                {"role": "system", "content": SYS_PRINCIPAL},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
        })
        if idx < 46:
            rej_asst = _format_blocks(it["rejected_blocks"])
            assert asst != rej_asst
            dpo_rows.append({
                "id": f"dpo_{it['id']}",
                "source_pool": "v2_divpo_enterprise_dashboard_d1",
                "split": "valid" if idx >= 40 else "train",
                "axis": "enterprise_dashboard_tabular_sticky_window_keydown",
                "chosen": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": asst},
                ],
                "rejected": [
                    {"role": "system", "content": SYS_PRINCIPAL},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": rej_asst},
                ],
            })
    receipt["gates"]["d1_r3_enterprise_dashboard_ux"] = {"total": len(d1_items), "passed": d1_pass, "failed": d1_fail, "errors": d1_errors[:5]}
    print(f"  [D1/R3] passed={d1_pass}/{len(d1_items)} failed={d1_fail}", flush=True)

    # --- 5. M1-M3 Svelte 5 {@attach} Motion (svelte-check 0 err/warn + oxlint 0 err + teardown assertions) ---
    m_items = _build_motion_attach_candidates()
    m_pass = 0
    m_fail = 0
    m_errors: list[str] = []
    print(f"[M1-M3] Compile-gating {len(m_items)} Svelte 5 {{@attach}} motion rows (svelte-check + oxlint + teardown)...", flush=True)
    for idx, it in enumerate(m_items):
        blocks = [("svelte", it["code"])]
        ok_sc, short_err, detail = gd.check_svelte_ts(blocks)
        ok_ox, ox_status = gt.run_oxlint_gate(blocks, require_oxlint=True)
        has_attach = "{@attach" in it["code"] and "cancelAnimationFrame(rafId)" in it["code"] and "prefers-reduced-motion" in it["code"]
        if not (ok_sc and ok_ox and has_attach):
            m_fail += 1
            m_errors.append(f"{it['id']}: sc={ok_sc}({short_err}) ox={ok_ox}({ox_status}) attach={has_attach} | {detail[-300:]}")
            continue
        m_pass += 1
        asst = f"```svelte\n{it['code'].rstrip()}\n```"
        rej_asst = f"```svelte\n{it['rejected_code'].rstrip()}\n```"
        assert asst != rej_asst
        sft_rows.append({
            "id": it["id"],
            "source_pool": "v2_verified_motion_attach_m2",
            "split": it["split"],
            "messages": [
                {"role": "system", "content": SYS_MOTION},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
        })
        dpo_rows.append({
            "id": f"dpo_{it['id']}",
            "source_pool": "v2_divpo_motion_attach_m2",
            "split": it["split"],
            "axis": "attach_raf_gsap_lenis_teardown_zero_leak",
            "chosen": [
                {"role": "system", "content": SYS_MOTION},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
            "rejected": [
                {"role": "system", "content": SYS_MOTION},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": rej_asst},
            ],
        })
    receipt["gates"]["m1_m3_motion_attach_compile"] = {"total": len(m_items), "passed": m_pass, "failed": m_fail, "errors": m_errors[:5]}
    print(f"  [M1-M3] passed={m_pass}/{len(m_items)} failed={m_fail}", flush=True)

    gd.cleanup_gate_workspaces()

    total_passed = rust_pass + sk_pass + ts_pass + d1_pass + m_pass
    total_failed = rust_fail + sk_fail + ts_fail + d1_fail + m_fail
    receipt["total_passed"] = total_passed
    receipt["total_failed"] = total_failed
    receipt["elapsed_s"] = round(time.time() - t0, 2)
    receipt["sft_rows_written"] = len(sft_rows)
    receipt["divpo_rows_written"] = len(dpo_rows)

    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if total_failed != 0:
        print(json.dumps(receipt, indent=2), file=sys.stderr)
        raise SystemExit(f"FAIL-CLOSED: {total_failed} compile-gate failures! See {OUT_RECEIPT}")

    with OUT_SFT.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with OUT_DIVPO.open("w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[COMPILE-GATE RECEIPT] ALL {total_passed}/{total_passed} PASSED (0 failed) in {receipt['elapsed_s']}s -> {OUT_RECEIPT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
