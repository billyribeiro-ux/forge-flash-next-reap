#!/usr/bin/env python3
"""0-CU Real Compiler-Gated Template Builder for `forge-mighty` v1.4 (`r=128`).

Every single code template in this file is compiled & linted locally at 0 CU using
the exact `eval_44` compiler gates before emitting a single SFT or DivPO row:
  - Rust Ed 2024 (`E1`):
      `cargo clippy --offline --all-targets -- -D warnings -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic`
      + `cargo test --offline --lib --quiet`
  - SvelteKit 3.4 / Strict TS / WebGL / Playwright / Dashboard UX / `{@attach}` Motion (`E2–E4`, `M1–M3`, `A1–A3`, `R2–R3`, `D1`):
      `svelte-kit sync` (when routes/hooks present)
      + `svelte-check --tsconfig ./tsconfig.json --threshold warning` (0 errors, 0 warnings)
      + `oxlint --deny-warnings` (0 errors, 0 warnings)
      + zero `autofocus`, zero `svelte.config.js`, zero `$lib/`, zero `zod`, zero `tailwind`
  - Tab-escaped JSON Patch-to-Green (`S2`):
      Programmatic `json.loads()` round-trip + `file_body.count(search) == 1` on `\t`-indented files.

Outputs:
  data/mighty_v1_4_unified/COMPILE_GATE_RECEIPT.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, "/Users/billyribeiro/forge-27b-v1/v1/evals/graders")
import generate_dataset as gd  # noqa: E402

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
OUT_DIR = WORKSPACE / "data" / "mighty_v1_4_unified"

# =============================================================================
# 1. RUST ED 2024 TEMPLATES (E1) — zero unwrap/expect/panic, clippy -D warnings
# =============================================================================

RUST_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "rust_e1_argon2_phc",
        "topic": "Argon2id password hashing and constant-time PHC verification with zero panics",
        "prompt": (
            "Write a production Rust module using `argon2 0.6` and `thiserror` that hashes and verifies "
            "passwords using PHC strings with `SecretString` from `secrecy` and zero `.unwrap()`/`.expect()`/`panic!`. "
            "Include unit tests."
        ),
        "code": """use argon2::{
    password_hash::{phc::PasswordHash, PasswordHasher, PasswordVerifier},
    Argon2,
};
use secrecy::{ExposeSecret, SecretString};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AuthHashError {
    #[error("password must be at least 12 bytes")]
    PasswordTooShort,
    #[error("hashing failed: {0}")]
    HashFailed(String),
    #[error("invalid PHC hash encoding")]
    InvalidPhc,
}

pub fn hash_password(password: &SecretString) -> Result<String, AuthHashError> {
    let raw = password.expose_secret().as_bytes();
    if raw.len() < 12 {
        return Err(AuthHashError::PasswordTooShort);
    }
    let phc = Argon2::default()
        .hash_password(raw)
        .map_err(|e| AuthHashError::HashFailed(e.to_string()))?;
    Ok(phc.to_string())
}

pub fn verify_password(password: &SecretString, phc_str: &str) -> Result<bool, AuthHashError> {
    let parsed = PasswordHash::new(phc_str).map_err(|_| AuthHashError::InvalidPhc)?;
    Ok(Argon2::default()
        .verify_password(password.expose_secret().as_bytes(), &parsed)
        .is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_argon2_verify() -> Result<(), AuthHashError> {
        let secret = SecretString::from("correct-horse-battery-staple".to_owned());
        let wrong = SecretString::from("wrong-password-12345".to_owned());
        let phc = hash_password(&secret)?;
        assert!(verify_password(&secret, &phc)?);
        assert!(!verify_password(&wrong, &phc)?);
        Ok(())
    }
}
""",
        "bad_snippet": """use argon2::password_hash::SaltString;\nlet phc = Argon2::default().hash_password(raw, &salt).expect("hash failed");""",
    },
    {
        "id": "rust_e1_hmac_replay_guard",
        "topic": "HMAC-SHA256 webhook signature & replay window verification",
        "prompt": (
            "Implement a zero-panic Rust webhook verifier using `hmac 0.13`, `sha2 0.11`, and `subtle` "
            "that enforces a 300-second replay window, hex-decodes the signature safely, and compares MACs in constant time. "
            "Include unit tests."
        ),
        "code": """use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;
use subtle::ConstantTimeEq;
use thiserror::Error;

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum WebhookError {
    #[error("timestamp outside replay window")]
    ReplayWindowExceeded,
    #[error("malformed hex signature")]
    MalformedSignature,
    #[error("signature mismatch")]
    SignatureMismatch,
    #[error("invalid HMAC key")]
    InvalidKey,
}

fn decode_hex_32(hex_sig: &str) -> Result<[u8; 32], WebhookError> {
    let bytes = hex_sig.as_bytes();
    if bytes.len() != 64 {
        return Err(WebhookError::MalformedSignature);
    }
    let mut out = [0u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi_b = bytes.get(idx * 2).copied().ok_or(WebhookError::MalformedSignature)?;
        let lo_b = bytes.get(idx * 2 + 1).copied().ok_or(WebhookError::MalformedSignature)?;
        let hi = (hi_b as char).to_digit(16).ok_or(WebhookError::MalformedSignature)?;
        let lo = (lo_b as char).to_digit(16).ok_or(WebhookError::MalformedSignature)?;
        *slot = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

pub fn verify_webhook(
    secret: &[u8],
    timestamp_s: i64,
    now_s: i64,
    payload: &[u8],
    sig_hex: &str,
) -> Result<(), WebhookError> {
    if now_s.saturating_sub(timestamp_s).abs() > 300 {
        return Err(WebhookError::ReplayWindowExceeded);
    }
    let expected = decode_hex_32(sig_hex)?;
    let mut mac = HmacSha256::new_from_slice(secret).map_err(|_| WebhookError::InvalidKey)?;
    mac.update(timestamp_s.to_string().as_bytes());
    mac.update(b".");
    mac.update(payload);
    let computed = mac.finalize().into_bytes();
    if computed.as_slice().ct_eq(&expected).unwrap_u8() == 1 {
        Ok(())
    } else {
        Err(WebhookError::SignatureMismatch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_and_rejects_expired() -> Result<(), WebhookError> {
        let secret = b"whsec_test_key";
        let ts = 1_700_000_000_i64;
        let payload = br#"{"event":"invoice.paid"}"#;
        let mut mac = HmacSha256::new_from_slice(secret).map_err(|_| WebhookError::InvalidKey)?;
        mac.update(ts.to_string().as_bytes());
        mac.update(b".");
        mac.update(payload);
        let sig_hex: String = mac
            .finalize()
            .into_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        verify_webhook(secret, ts, ts + 45, payload, &sig_hex)?;
        assert_eq!(
            verify_webhook(secret, ts, ts + 400, payload, &sig_hex),
            Err(WebhookError::ReplayWindowExceeded)
        );
        Ok(())
    }
}
""",
        "bad_snippet": """let mut mac = HmacSha256::new_from_slice(secret).expect("valid hmac key");""",
    },
    {
        "id": "rust_e1_f64_total_cmp_ranking",
        "topic": "Deterministic f64 telemetry ranking without f64: Eq trait bound violations",
        "prompt": (
            "Write a Rust telemetry module that ranks latency samples (`f64`) deterministically, "
            "rejects NaN/infinite readings, computes p95 safely without indexing panics, and avoids "
            "deriving `Eq`/`Hash` on structs containing `f64`. Include unit tests."
        ),
        "code": """use std::cmp::Ordering;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq)]
pub struct LatencySample {
    pub route: String,
    pub duration_ms: f64,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MetricsError {
    #[error("non-finite latency value")]
    NonFinite,
    #[error("empty sample set")]
    Empty,
}

pub fn rank_slowest(samples: &[LatencySample]) -> Result<Vec<LatencySample>, MetricsError> {
    if samples.is_empty() {
        return Err(MetricsError::Empty);
    }
    for s in samples {
        if !s.duration_ms.is_finite() || s.duration_ms < 0.0 {
            return Err(MetricsError::NonFinite);
        }
    }
    let mut ranked = samples.to_vec();
    ranked.sort_by(|a, b| {
        b.duration_ms
            .total_cmp(&a.duration_ms)
            .then_with(|| a.route.cmp(&b.route))
    });
    Ok(ranked)
}

pub fn p95_ms(samples: &[LatencySample]) -> Result<f64, MetricsError> {
    let mut values: Vec<f64> = Vec::with_capacity(samples.len());
    for s in samples {
        if !s.duration_ms.is_finite() || s.duration_ms < 0.0 {
            return Err(MetricsError::NonFinite);
        }
        values.push(s.duration_ms);
    }
    if values.is_empty() {
        return Err(MetricsError::Empty);
    }
    values.sort_by(f64::total_cmp);
    let idx = ((values.len().saturating_mul(95)).div_ceil(100)).saturating_sub(1);
    values.get(idx).copied().ok_or(MetricsError::Empty)
}

pub fn compare_scores(a: f64, b: f64) -> Ordering {
    a.total_cmp(&b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_and_computes_p95() -> Result<(), MetricsError> {
        let data = vec![
            LatencySample { route: "/api/a".into(), duration_ms: 12.5 },
            LatencySample { route: "/api/b".into(), duration_ms: 88.2 },
            LatencySample { route: "/api/c".into(), duration_ms: 41.0 },
        ];
        let ranked = rank_slowest(&data)?;
        assert_eq!(ranked.first().map(|s| s.route.as_str()), Some("/api/b"));
        assert!((p95_ms(&data)? - 88.2).abs() < f64::EPSILON);
        assert_eq!(compare_scores(1.0, 2.0), Ordering::Less);
        Ok(())
    }
}
""",
        "bad_snippet": """#[derive(Debug, Clone, PartialEq, Eq, Hash)]\npub struct LatencySample { pub route: String, pub duration_ms: f64 }""",
    },
    {
        "id": "rust_e1_const_generic_ring",
        "topic": "Const-generic fixed-capacity ring buffer with zero unsafe and zero panics",
        "prompt": (
            "Implement a const-generic `RingBuffer<T, const N: usize>` in Rust with valid const-generic "
            "syntax, `push`, `pop`, `len`, and `as_vec` using `Option<T>` storage and zero `.unwrap()`/`.expect()`/`panic!`. "
            "Include unit tests."
        ),
        "code": """#[derive(Debug)]
pub struct RingBuffer<T, const N: usize> {
    slots: [Option<T>; N],
    head: usize,
    len: usize,
}

impl<T, const N: usize> Default for RingBuffer<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> RingBuffer<T, N> {
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            head: 0,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, value: T) -> Option<T> {
        if N == 0 {
            return Some(value);
        }
        let tail = (self.head + self.len) % N;
        if self.len == N {
            let evicted = self.slots.get_mut(self.head).and_then(|s| s.replace(value));
            self.head = (self.head + 1) % N;
            evicted
        } else {
            if let Some(slot) = self.slots.get_mut(tail) {
                *slot = Some(value);
                self.len += 1;
            }
            None
        }
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 || N == 0 {
            return None;
        }
        let item = self.slots.get_mut(self.head).and_then(Option::take);
        self.head = (self.head + 1) % N;
        self.len -= 1;
        item
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_oldest_when_full() {
        let mut rb: RingBuffer<u32, 3> = RingBuffer::new();
        assert_eq!(rb.push(1), None);
        assert_eq!(rb.push(2), None);
        assert_eq!(rb.push(3), None);
        assert_eq!(rb.push(4), Some(1));
        assert_eq!(rb.len(), 3);
        assert_eq!(rb.pop(), Some(2));
        assert_eq!(rb.pop(), Some(3));
        assert_eq!(rb.pop(), Some(4));
        assert!(rb.is_empty());
    }
}
""",
        "bad_snippet": """impl<T, const N: usize> RingBuffer<T, const N> {""",
    },
    {
        "id": "rust_e1_axum_sqlx_tenant_api",
        "topic": "Axum 0.8 + SQLx 0.9 parameterized tenant query handler with typed AppError",
        "prompt": (
            "Write an Axum 0.8 + SQLx 0.9 handler module that queries tenant audit events using "
            "parameterized `$1`/`$2` bindings, enforces limit clamping, maps errors via `IntoResponse`, "
            "and passes `cargo clippy -- -D warnings -D clippy::unwrap_used -D clippy::expect_used`."
        ),
        "code": """use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use sqlx::{PgPool, Row};
use thiserror::Error;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub pool: PgPool,
}

#[derive(Debug, Deserialize)]
pub struct PageQuery {
    pub limit: Option<i64>,
}

#[derive(Debug, Serialize)]
pub struct AuditEvent {
    pub id: Uuid,
    pub actor: String,
    pub action: String,
}

#[derive(Debug, Error)]
pub enum ApiError {
    #[error("database error")]
    Db(#[from] sqlx::Error),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (StatusCode::INTERNAL_SERVER_ERROR, "internal error").into_response()
    }
}

pub fn clamp_limit(raw: Option<i64>) -> i64 {
    raw.unwrap_or(50).clamp(1, 200)
}

pub async fn list_tenant_events(
    State(state): State<AppState>,
    Path(tenant_id): Path<Uuid>,
    Query(query): Query<PageQuery>,
) -> Result<Json<Vec<AuditEvent>>, ApiError> {
    let limit = clamp_limit(query.limit);
    let raw_rows = sqlx::query(
        "SELECT id, actor, action FROM audit_events WHERE tenant_id = $1 ORDER BY created_at DESC LIMIT $2",
    )
    .bind(tenant_id)
    .bind(limit)
    .fetch_all(&state.pool)
    .await?;
    let mut events = Vec::with_capacity(raw_rows.len());
    for row in raw_rows {
        events.push(AuditEvent {
            id: row.try_get("id")?,
            actor: row.try_get("actor")?,
            action: row.try_get("action")?,
        });
    }
    Ok(Json(events))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_pagination_bounds() {
        assert_eq!(clamp_limit(None), 50);
        assert_eq!(clamp_limit(Some(0)), 1);
        assert_eq!(clamp_limit(Some(999)), 200);
    }
}
""",
        "bad_snippet": """let rows = sqlx::query_as::<_, AuditEvent>(&format!("SELECT * FROM audit_events WHERE tenant_id = '{}'", tenant_id)).fetch_all(&state.pool).await.unwrap();""",
    },
    {
        "id": "rust_e1_binary_frame_parser",
        "topic": "Untrusted length-prefixed binary frame parser with checked bounds",
        "prompt": (
            "Write a zero-panic Rust parser for untrusted binary frames `[u8 version][u16 big-endian len][payload][u32 blake3-prefix]` "
            "using `blake3` and `thiserror`, with zero slice-indexing panics. Include unit tests."
        ),
        "code": """use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum FrameError {
    #[error("frame shorter than header")]
    TruncatedHeader,
    #[error("unsupported version {0}")]
    UnsupportedVersion(u8),
    #[error("payload length mismatch")]
    LengthMismatch,
    #[error("checksum mismatch")]
    ChecksumMismatch,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ParsedFrame<'a> {
    pub version: u8,
    pub payload: &'a [u8],
}

pub fn parse_frame(input: &[u8]) -> Result<ParsedFrame<'_>, FrameError> {
    let version = *input.first().ok_or(FrameError::TruncatedHeader)?;
    if version != 1 {
        return Err(FrameError::UnsupportedVersion(version));
    }
    let len_bytes: [u8; 2] = input
        .get(1..3)
        .and_then(|s| s.try_into().ok())
        .ok_or(FrameError::TruncatedHeader)?;
    let payload_len = usize::from(u16::from_be_bytes(len_bytes));
    let payload_end = 3usize
        .checked_add(payload_len)
        .ok_or(FrameError::LengthMismatch)?;
    let total_len = payload_end
        .checked_add(4)
        .ok_or(FrameError::LengthMismatch)?;
    if input.len() != total_len {
        return Err(FrameError::LengthMismatch);
    }
    let payload = input.get(3..payload_end).ok_or(FrameError::LengthMismatch)?;
    let tag = input.get(payload_end..total_len).ok_or(FrameError::LengthMismatch)?;
    let digest = blake3::hash(payload);
    let expected = digest.as_bytes().get(..4).ok_or(FrameError::ChecksumMismatch)?;
    if tag != expected {
        return Err(FrameError::ChecksumMismatch);
    }
    Ok(ParsedFrame { version, payload })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_rejects_corrupt() -> Result<(), FrameError> {
        let body = b"telemetry-ok";
        let digest = blake3::hash(body);
        let mut buf = Vec::new();
        buf.push(1u8);
        buf.extend_from_slice(&(body.len() as u16).to_be_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(&digest.as_bytes()[..4]);
        let parsed = parse_frame(&buf)?;
        assert_eq!(parsed.payload, body);
        if let Some(last) = buf.last_mut() {
            *last ^= 0xFF;
        }
        assert_eq!(parse_frame(&buf), Err(FrameError::ChecksumMismatch));
        Ok(())
    }
}
""",
        "bad_snippet": """let payload = &input[3..3 + payload_len];""",
    },
]


# =============================================================================
# 2. SVELTEKIT 3.4 FORMS/SSR TEMPLATES (E2, A1-A3, R2) — full `src/routes/...`
# =============================================================================

SK34_FORMS_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "sk34_e2_egress_policy_form",
        "topic": "SvelteKit 3.4 SSR form action with Valibot validation and canonical src/routes paths",
        "prompt": (
            "Build a SvelteKit 3.4 SSR form page for updating a workspace egress allowlist. "
            "Validate input with `valibot`, return structured `fail(400, ...)` errors, use Svelte 5 runes "
            "and native CSS, and include full project-relative file headers (`src/routes/...`)."
        ),
        "blocks": [
            (
                "ts",
                """// src/routes/settings/egress/+page.server.ts
import { fail } from '@sveltejs/kit';
import * as v from 'valibot';
import type { Actions, PageServerLoad } from './$types';

const EgressPolicySchema = v.object({
  cidr: v.pipe(
    v.string(),
    v.trim(),
    v.regex(/^(\\d{1,3}\\.){3}\\d{1,3}\\/(3[0-2]|[12]?\\d)$/, 'Enter a valid IPv4 CIDR block')
  ),
  label: v.pipe(v.string(), v.trim(), v.minLength(2, 'Label must be at least 2 characters'), v.maxLength(64)),
  strictTls: v.boolean()
});

export interface EgressRule {
  id: string;
  cidr: string;
  label: string;
  strictTls: boolean;
}

const rules: EgressRule[] = [
  { id: 'rule-1', cidr: '10.24.0.0/16', label: 'Primary VPC NAT', strictTls: true }
];

export const load: PageServerLoad = async () => {
  return { rules: structuredClone(rules) };
};

export const actions: Actions = {
  addRule: async ({ request }) => {
    const fd = await request.formData();
    const parsed = v.safeParse(EgressPolicySchema, {
      cidr: String(fd.get('cidr') ?? ''),
      label: String(fd.get('label') ?? ''),
      strictTls: fd.get('strictTls') === 'on'
    });
    if (!parsed.success) {
      const firstIssue = parsed.issues[0];
      return fail(400, {
        error: firstIssue ? firstIssue.message : 'Invalid egress rule',
        cidr: String(fd.get('cidr') ?? ''),
        label: String(fd.get('label') ?? '')
      });
    }
    const created: EgressRule = {
      id: `rule-${rules.length + 1}`,
      cidr: parsed.output.cidr,
      label: parsed.output.label,
      strictTls: parsed.output.strictTls
    };
    rules.push(created);
    return { saved: true, createdId: created.id };
  }
};
""",
            ),
            (
                "svelte",
                """<!-- src/routes/settings/egress/+page.svelte -->
<script lang="ts">
  import { enhance } from '$app/forms';
  import type { ActionData, PageData } from './$types';

  let { data, form }: { data: PageData; form: ActionData } = $props();
  let submitting = $state(false);
</script>

<section class="egress-panel">
  <header>
    <h1>Egress Allowlist</h1>
    <p class="count">{data.rules.length} active rules</p>
  </header>

  {#if form?.error}
    <p class="banner error" role="alert">{form.error}</p>
  {:else if form?.saved}
    <p class="banner ok" role="status">Saved rule {form.createdId}</p>
  {/if}

  <form
    method="POST"
    action="?/addRule"
    use:enhance={() => {
      submitting = true;
      return async ({ update }) => {
        await update();
        submitting = false;
      };
    }}
  >
    <label>
      <span>IPv4 CIDR</span>
      <input name="cidr" value={form?.cidr ?? ''} required placeholder="10.42.0.0/16" />
    </label>
    <label>
      <span>Label</span>
      <input name="label" value={form?.label ?? ''} required placeholder="EU Settlement Gateway" />
    </label>
    <label class="toggle">
      <input type="checkbox" name="strictTls" checked />
      <span>Require strict TLS 1.3</span>
    </label>
    <button type="submit" disabled={submitting}>
      {submitting ? 'Saving...' : 'Add egress rule'}
    </button>
  </form>

  <ul>
    {#each data.rules as rule (rule.id)}
      <li>
        <code>{rule.cidr}</code>
        <span>{rule.label}</span>
        <span>{rule.strictTls ? 'TLS 1.3' : 'Standard'}</span>
      </li>
    {/each}
  </ul>
</section>

<style>
  .egress-panel {
    display: grid;
    gap: 1.25rem;
    max-inline-size: 46rem;
    padding: 1.5rem;
    background: oklch(0.99 0.004 250);
    border: 1px solid oklch(0.88 0.01 250);
    border-radius: 0.75rem;
  }
  .count { font-variant-numeric: tabular-nums; color: oklch(0.45 0.02 250); }
  .banner { padding: 0.75rem 1rem; border-radius: 0.5rem; font-weight: 500; }
  .banner.error { background: oklch(0.95 0.04 25); color: oklch(0.42 0.16 25); }
  .banner.ok { background: oklch(0.95 0.04 150); color: oklch(0.36 0.12 150); }
  form { display: grid; gap: 0.85rem; }
  label { display: grid; gap: 0.35rem; font-size: 0.9rem; }
  .toggle { grid-auto-flow: column; justify-content: start; align-items: center; }
  ul { list-style: none; padding: 0; margin: 0; display: grid; gap: 0.5rem; }
  li { display: grid; grid-template-columns: 11rem 1fr auto; gap: 0.75rem; padding: 0.6rem 0.75rem; border: 1px solid oklch(0.9 0.01 250); border-radius: 0.5rem; }
</style>
""",
            ),
        ],
    },
    {
        "id": "sk34_e2_custom_domain_tls",
        "topic": "SvelteKit 3.4 custom domain TLS verification form with Valibot and #lib/* helper",
        "prompt": (
            "Create a SvelteKit 3.4 route for registering custom TLS domains with a `#lib/` domain normalizer, "
            "`valibot` validation, typed `+page.server.ts` actions, and Svelte 5 `+page.svelte`."
        ),
        "blocks": [
            (
                "ts",
                """// src/lib/domains.ts
export type VerifyMethod = 'dns-txt' | 'http-01';

export function normalizeHostname(raw: string): string {
  return raw.trim().toLowerCase().replace(/\\.$/, '');
}

export function verificationTokenFor(host: string): string {
  let acc = 2166136261;
  for (let i = 0; i < host.length; i += 1) {
    acc ^= host.charCodeAt(i);
    acc = Math.imul(acc, 16777619);
  }
  return `forge-verify=${(acc >>> 0).toString(16).padStart(8, '0')}`;
}
""",
            ),
            (
                "ts",
                """// src/routes/domains/+page.server.ts
import { fail } from '@sveltejs/kit';
import * as v from 'valibot';
import { normalizeHostname, verificationTokenFor, type VerifyMethod } from '#lib/domains.ts';
import type { Actions, PageServerLoad } from './$types';

const DomainSchema = v.object({
  hostname: v.pipe(
    v.string(),
    v.transform(normalizeHostname),
    v.regex(/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\\.[a-z0-9-]+)+$/, 'Invalid FQDN')
  ),
  method: v.picklist(['dns-txt', 'http-01'])
});

export interface DomainRecord {
  hostname: string;
  method: VerifyMethod;
  token: string;
}

const domains: DomainRecord[] = [];

export const load: PageServerLoad = async () => {
  return { domains: structuredClone(domains) };
};

export const actions: Actions = {
  register: async ({ request }) => {
    const fd = await request.formData();
    const res = v.safeParse(DomainSchema, {
      hostname: String(fd.get('hostname') ?? ''),
      method: String(fd.get('method') ?? 'dns-txt')
    });
    if (!res.success) {
      const issue = res.issues[0];
      return fail(400, {
        error: issue ? issue.message : 'Validation failed',
        hostname: String(fd.get('hostname') ?? '')
      });
    }
    const rec: DomainRecord = {
      hostname: res.output.hostname,
      method: res.output.method,
      token: verificationTokenFor(res.output.hostname)
    };
    domains.push(rec);
    return { registered: rec.hostname };
  }
};
""",
            ),
            (
                "svelte",
                """<!-- src/routes/domains/+page.svelte -->
<script lang="ts">
  import { enhance } from '$app/forms';
  import type { ActionData, PageData } from './$types';

  let { data, form }: { data: PageData; form: ActionData } = $props();
</script>

<main class="domain-shell">
  <h1>Custom Domains</h1>
  {#if form?.error}
    <p class="err" role="alert">{form.error}</p>
  {/if}
  {#if form?.registered}
    <p class="ok" role="status">Registered {form.registered}</p>
  {/if}
  <form method="POST" action="?/register" use:enhance>
    <input name="hostname" value={form?.hostname ?? ''} placeholder="app.acme.example" required />
    <select name="method">
      <option value="dns-txt">DNS TXT</option>
      <option value="http-01">HTTP-01</option>
    </select>
    <button type="submit">Register Domain</button>
  </form>
  <table>
    <thead>
      <tr><th>Hostname</th><th>Method</th><th>Challenge Token</th></tr>
    </thead>
    <tbody>
      {#each data.domains as item (item.hostname)}
        <tr>
          <td><code>{item.hostname}</code></td>
          <td>{item.method}</td>
          <td><code>{item.token}</code></td>
        </tr>
      {/each}
    </tbody>
  </table>
</main>

<style>
  .domain-shell { display: grid; gap: 1rem; padding: 1.5rem; max-inline-size: 54rem; }
  form { display: flex; flex-wrap: wrap; gap: 0.75rem; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { text-align: start; padding: 0.6rem; border-bottom: 1px solid oklch(0.88 0.01 250); }
  .err { color: oklch(0.45 0.18 25); }
  .ok { color: oklch(0.38 0.14 150); }
</style>
""",
            ),
        ],
    },
    {
        "id": "sk34_e2_api_json_endpoint",
        "topic": "SvelteKit 3.4 typed +server.ts JSON API endpoint with Valibot schema",
        "prompt": (
            "Write a SvelteKit 3.4 `src/routes/api/webhooks/+server.ts` POST handler validated with `valibot` "
            "that returns typed JSON responses and proper HTTP status codes."
        ),
        "blocks": [
            (
                "ts",
                """// src/routes/api/webhooks/+server.ts
import { json } from '@sveltejs/kit';
import * as v from 'valibot';
import type { RequestHandler } from './$types';

const CreateWebhookSchema = v.object({
  url: v.pipe(v.string(), v.url('Must be a valid HTTPS URL'), v.startsWith('https://')),
  events: v.pipe(v.array(v.picklist(['deploy.succeeded', 'deploy.failed', 'audit.alert'])), v.minLength(1))
});

export const POST: RequestHandler = async ({ request }) => {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'Malformed JSON body' }, { status: 400 });
  }
  const parsed = v.safeParse(CreateWebhookSchema, body);
  if (!parsed.success) {
    return json(
      { error: 'Validation failed', issues: parsed.issues.map((i) => i.message) },
      { status: 422 }
    );
  }
  return json(
    {
      id: crypto.randomUUID(),
      url: parsed.output.url,
      events: parsed.output.events,
      active: true
    },
    { status: 201 }
  );
};
""",
            ),
        ],
    },
]


# =============================================================================
# 3. STRICT TS / PLAYWRIGHT CDP / WEBGL / SVELTE 5 (E3, E4)
# =============================================================================

STRICT_TS_SVELTE5_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "ts_e3_unchecked_index_metrics",
        "topic": "Strict TS noUncheckedIndexedAccess percentile & sliding window calculator",
        "prompt": (
            "Write a strict TypeScript module (`noUncheckedIndexedAccess: true`, zero unused vars) "
            "computing rolling latency quantiles and deltas safely without non-null assertions."
        ),
        "blocks": [
            (
                "ts",
                """// src/lib/metrics/quantiles.ts
export interface WindowSummary {
  count: number;
  minMs: number;
  p50Ms: number;
  p95Ms: number;
  maxMs: number;
}

export function summarizeWindow(samples: readonly number[]): WindowSummary | null {
  const finite = samples.filter((n) => Number.isFinite(n) && n >= 0);
  if (finite.length === 0) return null;
  const sorted = [...finite].sort((a, b) => a - b);
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  if (first === undefined || last === undefined) return null;

  const atQuantile = (q: number): number => {
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * q) - 1));
    return sorted[idx] ?? last;
  };

  return {
    count: sorted.length,
    minMs: first,
    p50Ms: atQuantile(0.5),
    p95Ms: atQuantile(0.95),
    maxMs: last
  };
}
""",
            ),
        ],
    },
    {
        "id": "ts_e3_playwright_cdp_audit",
        "topic": "Playwright CDP network failure & CLS audit with strict TS types",
        "prompt": (
            "Write a strict TypeScript Playwright CDP network failure tracker using `playwright-core` "
            "that cleanly attaches to a `CDPSession`, tracks failed request IDs with zero unused variables, "
            "and detaches cleanly."
        ),
        "blocks": [
            (
                "ts",
                """// src/lib/audit/cdpNetwork.ts
import type { CDPSession, Page } from 'playwright-core';

export interface FailedRequestEntry {
  requestId: string;
  errorText: string;
  canceled: boolean;
}

export async function collectFailedRequests(
  page: Page,
  url: string
): Promise<readonly FailedRequestEntry[]> {
  const cdp: CDPSession = await page.context().newCDPSession(page);
  const failures: FailedRequestEntry[] = [];

  const onFailed = (evt: { requestId: string; errorText: string; canceled?: boolean }): void => {
    failures.push({
      requestId: evt.requestId,
      errorText: evt.errorText,
      canceled: Boolean(evt.canceled)
    });
  };

  try {
    await cdp.send('Network.enable');
    cdp.on('Network.loadingFailed', onFailed);
    await page.goto(url, { waitUntil: 'networkidle' });
    return failures;
  } finally {
    cdp.off('Network.loadingFailed', onFailed);
    await cdp.detach();
  }
}
""",
            ),
        ],
    },
    {
        "id": "ts_e3_ogl_dpr_cleanup",
        "topic": "OGL WebGL2 Svelte 5 canvas with DPR cap and full GPU/RAF cleanup",
        "prompt": (
            "Create a Svelte 5 OGL WebGL2 component that caps `dpr` with `Math.min(window.devicePixelRatio, 2)`, "
            "uses `Triangle` (never `ScreenTriangle`), handles `webglcontextlost`, and tears down RAF and "
            "ResizeObserver cleanly with zero `svelte-check` or `oxlint` warnings."
        ),
        "blocks": [
            (
                "svelte",
                """<!-- src/lib/webgl/AuroraField.svelte -->
<script lang="ts">
  import { Mesh, Program, Renderer, Triangle } from 'ogl';

  let hostEl = $state<HTMLDivElement | null>(null);

  const VERT = /* glsl */ `
    attribute vec2 position;
    attribute vec2 uv;
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = vec4(position, 0.0, 1.0);
    }
  `;

  const FRAG = /* glsl */ `
    precision highp float;
    uniform float uTime;
    uniform vec2 uPointer;
    varying vec2 vUv;
    void main() {
      float wave = 0.5 + 0.5 * sin(vUv.x * 6.0 + uTime + uPointer.x * 2.0);
      vec3 col = mix(vec3(0.06, 0.08, 0.14), vec3(0.18, 0.45, 0.62), wave);
      gl_FragColor = vec4(col, 1.0);
    }
  `;

  $effect(() => {
    const container = hostEl;
    if (!container) return;

    const renderer = new Renderer({
      dpr: Math.min(window.devicePixelRatio || 1, 2),
      alpha: false,
      antialias: false
    });
    const gl = renderer.gl;
    container.appendChild(gl.canvas);

    const geometry = new Triangle(gl);
    const pointer = [0.5, 0.5];
    const program = new Program(gl, {
      vertex: VERT,
      fragment: FRAG,
      uniforms: {
        uTime: { value: 0 },
        uPointer: { value: pointer }
      }
    });
    const mesh = new Mesh(gl, { geometry, program });

    let rafId = 0;
    let alive = true;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const resize = (): void => {
      renderer.setSize(container.clientWidth || 1, container.clientHeight || 1);
    };
    resize();

    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const onPointerMove = (e: PointerEvent): void => {
      const rect = container.getBoundingClientRect();
      pointer[0] = rect.width > 0 ? (e.clientX - rect.left) / rect.width : 0.5;
      pointer[1] = rect.height > 0 ? 1 - (e.clientY - rect.top) / rect.height : 0.5;
    };
    const onContextLost = (e: Event): void => {
      e.preventDefault();
      alive = false;
      cancelAnimationFrame(rafId);
    };
    container.addEventListener('pointermove', onPointerMove, { passive: true });
    gl.canvas.addEventListener('webglcontextlost', onContextLost);

    const tick = (now: number): void => {
      if (!alive) return;
      program.uniforms.uTime.value = reduced ? 0 : now * 0.001;
      renderer.render({ scene: mesh });
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);

    return () => {
      alive = false;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      container.removeEventListener('pointermove', onPointerMove);
      gl.canvas.removeEventListener('webglcontextlost', onContextLost);
      geometry.remove();
      gl.canvas.remove();
    };
  });
</script>

<div class="aurora-stage" bind:this={hostEl} aria-hidden="true"></div>

<style>
  .aurora-stage {
    position: relative;
    inline-size: 100%;
    block-size: 24rem;
    overflow: hidden;
    border-radius: 0.75rem;
  }
</style>
""",
            ),
        ],
    },
    {
        "id": "svelte5_e4_shortcut_palette_no_autofocus",
        "topic": "Svelte 5 accessible shortcut command palette with programmatic focus (zero autofocus)",
        "prompt": (
            "Build a Svelte 5 command palette component with `Severity | 'all'` typed filtering, "
            "`<svelte:window onkeydown>` `⌘K`/`Escape` handling, and programmatic `$effect` focus management "
            "(NEVER use the `autofocus` HTML attribute)."
        ),
        "blocks": [
            (
                "svelte",
                """<!-- src/lib/ui/ShortcutPalette.svelte -->
<script lang="ts">
  export type Severity = 'info' | 'warn' | 'critical';
  export type SeverityFilter = Severity | 'all';

  export interface CommandItem {
    id: string;
    label: string;
    severity: Severity;
  }

  let {
    items,
    onSelect
  }: {
    items: readonly CommandItem[];
    onSelect: (item: CommandItem) => void;
  } = $props();

  let open = $state(false);
  let query = $state('');
  let filter = $state<SeverityFilter>('all');
  let inputEl = $state<HTMLInputElement | null>(null);

  const filtered = $derived(
    items.filter((item) => {
      const matchesSeverity = filter === 'all' || item.severity === filter;
      const matchesQuery = item.label.toLowerCase().includes(query.trim().toLowerCase());
      return matchesSeverity && matchesQuery;
    })
  );

  $effect(() => {
    if (open && inputEl) {
      inputEl.focus();
    }
  });

  function setFilter(next: SeverityFilter): void {
    filter = next;
  }

  function handleWindowKeydown(e: KeyboardEvent): void {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      open = !open;
    } else if (e.key === 'Escape' && open) {
      e.preventDefault();
      open = false;
    }
  }
</script>

<svelte:window onkeydown={handleWindowKeydown} />

<button type="button" class="trigger" onclick={() => (open = true)}>
  Command Palette <kbd>⌘K</kbd>
</button>

{#if open}
  <div class="backdrop" role="dialog" aria-modal="true" aria-label="Command palette">
    <div class="panel">
      <input
        bind:this={inputEl}
        type="search"
        bind:value={query}
        placeholder="Filter commands..."
        aria-label="Filter commands"
      />
      <div class="filters" role="group" aria-label="Severity filter">
        {#each (['all', 'info', 'warn', 'critical'] as const) as level (level)}
          <button
            type="button"
            class:active={filter === level}
            onclick={() => setFilter(level)}
          >
            {level}
          </button>
        {/each}
      </div>
      <ul role="listbox">
        {#each filtered as item (item.id)}
          <li>
            <button
              type="button"
              onclick={() => {
                onSelect(item);
                open = false;
              }}
            >
              <span>{item.label}</span>
              <span class="sev">{item.severity}</span>
            </button>
          </li>
        {/each}
      </ul>
    </div>
  </div>
{/if}

<style>
  .trigger {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.45rem 0.75rem;
    border: 1px solid oklch(0.84 0.01 250);
    border-radius: 0.5rem;
    background: oklch(0.99 0.002 250);
  }
  .backdrop {
    position: fixed;
    inset: 0;
    display: grid;
    place-items: start center;
    padding-block-start: 12vh;
    background: oklch(0.15 0.01 250 / 0.45);
  }
  .panel {
    inline-size: min(36rem, 92vw);
    display: grid;
    gap: 0.75rem;
    padding: 1rem;
    background: oklch(0.99 0.003 250);
    border: 1px solid oklch(0.85 0.01 250);
    border-radius: 0.75rem;
  }
  .filters { display: flex; gap: 0.4rem; }
  .filters button.active { background: oklch(0.24 0.03 250); color: oklch(0.98 0 0); }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 0.25rem; }
  li button { width: 100%; display: flex; justify-content: space-between; padding: 0.5rem 0.65rem; border: 0; background: transparent; text-align: start; }
  li button:focus-visible { outline: 2px solid oklch(0.55 0.16 250); outline-offset: -2px; }
  .sev { font-size: 0.75rem; text-transform: uppercase; color: oklch(0.45 0.02 250); }
</style>
""",
            ),
        ],
    },
]


# =============================================================================
# 4. ENTERPRISE BACKEND DASHBOARD UX TEMPLATES (D1, R3)
# =============================================================================

ENTERPRISE_DASHBOARD_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "dash_d1_linear_stripe_ledger",
        "topic": "Linear/Stripe-caliber Enterprise Backend Dashboard with @container, sticky table, tabular-nums, and ⌘K",
        "prompt": (
            "Build a Linear/Stripe-caliber Svelte 5 enterprise backend settlement dashboard shell with "
            "`@container` + CSS Grid layout, a high-density sticky table (`position: sticky` headers, "
            "`font-variant-numeric: tabular-nums`), bulk row selection, `<svelte:window onkeydown>` `⌘K` "
            "command search + `Escape` close, and keyboard focus styling. Pure native CSS, zero Tailwind."
        ),
        "blocks": [
            (
                "svelte",
                """<!-- src/lib/dashboard/SettlementConsole.svelte -->
<script lang="ts">
  export type TxStatus = 'settled' | 'pending' | 'flagged';

  export interface LedgerRow {
    id: string;
    merchant: string;
    region: string;
    amountCents: number;
    latencyMs: number;
    status: TxStatus;
  }

  let {
    rows,
    onBulkExport
  }: {
    rows: readonly LedgerRow[];
    onBulkExport: (ids: readonly string[]) => void;
  } = $props();

  let query = $state('');
  let statusFilter = $state<TxStatus | 'all'>('all');
  let selectedIds = $state<string[]>([]);
  let paletteOpen = $state(false);
  let searchInput = $state<HTMLInputElement | null>(null);

  const visibleRows = $derived(
    rows.filter((r) => {
      const okStatus = statusFilter === 'all' || r.status === statusFilter;
      const q = query.trim().toLowerCase();
      const okQuery = q === '' || r.merchant.toLowerCase().includes(q) || r.id.toLowerCase().includes(q);
      return okStatus && okQuery;
    })
  );

  const totalCents = $derived(visibleRows.reduce((sum, r) => sum + r.amountCents, 0));

  $effect(() => {
    if (paletteOpen && searchInput) {
      searchInput.focus();
    }
  });

  function toggleRow(id: string): void {
    selectedIds = selectedIds.includes(id)
      ? selectedIds.filter((item) => item !== id)
      : [...selectedIds, id];
  }

  function formatUsd(cents: number): string {
    return `$${(cents / 100).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function onWindowKeydown(e: KeyboardEvent): void {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      paletteOpen = !paletteOpen;
    } else if (e.key === 'Escape') {
      if (paletteOpen) {
        paletteOpen = false;
      } else if (selectedIds.length > 0) {
        selectedIds = [];
      }
    }
  }
</script>

<svelte:window onkeydown={onWindowKeydown} />

<div class="console-shell">
  <header class="toolbar">
    <div class="title-block">
      <h1>Settlement Ledger</h1>
      <span class="numeric-pill">{visibleRows.length} rows · {formatUsd(totalCents)}</span>
    </div>
    <div class="controls">
      <button type="button" class="kbd-btn" onclick={() => (paletteOpen = true)}>
        Search <kbd>⌘K</kbd>
      </button>
      {#each (['all', 'settled', 'pending', 'flagged'] as const) as st (st)}
        <button
          type="button"
          class="filter-btn"
          class:active={statusFilter === st}
          onclick={() => (statusFilter = st)}
        >
          {st}
        </button>
      {/each}
      {#if selectedIds.length > 0}
        <button type="button" class="primary-btn" onclick={() => onBulkExport(selectedIds)}>
          Export ({selectedIds.length})
        </button>
      {/if}
    </div>
  </header>

  {#if paletteOpen}
    <div class="cmd-bar" role="search">
      <input
        bind:this={searchInput}
        type="search"
        bind:value={query}
        placeholder="Filter by merchant or settlement ID (Esc to close)..."
        aria-label="Filter settlements"
      />
      <button type="button" onclick={() => (paletteOpen = false)}>Close</button>
    </div>
  {/if}

  <div class="table-viewport">
    <table class="ledger-table">
      <thead>
        <tr>
          <th scope="col">Sel</th>
          <th scope="col">ID</th>
          <th scope="col">Merchant</th>
          <th scope="col">Region</th>
          <th scope="col" class="num">Amount</th>
          <th scope="col" class="num">Latency</th>
          <th scope="col">Status</th>
        </tr>
      </thead>
      <tbody>
        {#each visibleRows as row (row.id)}
          <tr class:selected={selectedIds.includes(row.id)}>
            <td>
              <input
                type="checkbox"
                checked={selectedIds.includes(row.id)}
                onchange={() => toggleRow(row.id)}
                aria-label={`Select ${row.id}`}
              />
            </td>
            <td class="mono">{row.id}</td>
            <td>{row.merchant}</td>
            <td>{row.region}</td>
            <td class="num">{formatUsd(row.amountCents)}</td>
            <td class="num">{row.latencyMs.toFixed(1)} ms</td>
            <td><span class={`badge ${row.status}`}>{row.status}</span></td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</div>

<style>
  .console-shell {
    container-type: inline-size;
    display: grid;
    grid-template-rows: auto auto 1fr;
    gap: 0.75rem;
    block-size: min(44rem, 85vh);
    padding: 1rem;
    background: oklch(0.985 0.003 255);
    border: 1px solid oklch(0.88 0.01 255);
    border-radius: 0.75rem;
    color: oklch(0.2 0.015 255);
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
  }
  .title-block { display: flex; align-items: baseline; gap: 0.75rem; }
  .title-block h1 { margin: 0; font-size: 1.05rem; font-weight: 600; }
  .numeric-pill {
    font-size: 0.8rem;
    font-variant-numeric: tabular-nums;
    color: oklch(0.45 0.02 255);
  }
  .controls { display: flex; flex-wrap: wrap; gap: 0.4rem; }
  .filter-btn, .kbd-btn, .primary-btn {
    padding: 0.35rem 0.65rem;
    border-radius: 0.4rem;
    border: 1px solid oklch(0.84 0.01 255);
    background: oklch(1 0 0);
    font-size: 0.8rem;
    cursor: pointer;
  }
  .filter-btn.active, .primary-btn {
    background: oklch(0.22 0.02 255);
    color: oklch(0.98 0 0);
    border-color: oklch(0.22 0.02 255);
  }
  .filter-btn:focus-visible, .kbd-btn:focus-visible, .primary-btn:focus-visible, input:focus-visible {
    outline: 2px solid oklch(0.55 0.16 255);
    outline-offset: 2px;
  }
  .cmd-bar { display: flex; gap: 0.5rem; }
  .cmd-bar input { flex: 1; padding: 0.45rem 0.65rem; border: 1px solid oklch(0.82 0.01 255); border-radius: 0.4rem; }
  .table-viewport {
    overflow: auto;
    border: 1px solid oklch(0.9 0.008 255);
    border-radius: 0.5rem;
    background: oklch(1 0 0);
  }
  .ledger-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    font-variant-numeric: tabular-nums;
  }
  .ledger-table thead th {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: oklch(0.965 0.005 255);
    text-align: start;
    padding: 0.55rem 0.7rem;
    border-bottom: 1px solid oklch(0.86 0.01 255);
    font-weight: 600;
  }
  .ledger-table td {
    padding: 0.5rem 0.7rem;
    border-bottom: 1px solid oklch(0.93 0.006 255);
  }
  .ledger-table tr.selected { background: oklch(0.95 0.02 255); }
  .num { text-align: end; font-variant-numeric: tabular-nums; }
  .mono { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.78rem; }
  .badge { padding: 0.15rem 0.45rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }
  .badge.settled { background: oklch(0.93 0.05 150); color: oklch(0.32 0.11 150); }
  .badge.pending { background: oklch(0.95 0.06 85); color: oklch(0.42 0.12 75); }
  .badge.flagged { background: oklch(0.94 0.05 25); color: oklch(0.42 0.16 25); }
  @container (max-width: 40rem) {
    .toolbar { flex-direction: column; align-items: stretch; }
  }
</style>
""",
            ),
        ],
    },
]


# =============================================================================
# 5. SVELTE 5 {@attach} MOTION TEARDOWN TEMPLATES (M1-M3)
# =============================================================================

ATTACH_MOTION_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "motion_m2_attach_raf_lenis",
        "topic": "Svelte 5 {@attach} attachment with deterministic RAF + Lenis + ResizeObserver teardown",
        "prompt": (
            "Write a Svelte 5 motion component using `{@attach}` that drives a smooth Canvas 2D kinetic ribbon "
            "responding to time, pointer, and Lenis scroll, respects `prefers-reduced-motion`, and returns a "
            "teardown function canceling `requestAnimationFrame`, `Lenis.destroy()`, and `ResizeObserver.disconnect()`."
        ),
        "blocks": [
            (
                "svelte",
                """<!-- src/App.svelte -->
<script lang="ts">
  import Lenis from 'lenis';
  import type { Attachment } from 'svelte/attachments';

  let scrollProgress = $state(0);

  const kineticRibbon: Attachment<HTMLCanvasElement> = (canvas) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const lenis = new Lenis({ autoRaf: false, smoothWheel: true });
    let rafId = 0;
    let alive = true;
    let pointerX = 0.5;
    let pointerY = 0.5;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const resize = (): void => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const onScroll = (e: { progress: number }): void => {
      scrollProgress = e.progress;
    };
    lenis.on('scroll', onScroll);

    const onPointerMove = (e: PointerEvent): void => {
      const rect = canvas.getBoundingClientRect();
      pointerX = rect.width > 0 ? (e.clientX - rect.left) / rect.width : 0.5;
      pointerY = rect.height > 0 ? (e.clientY - rect.top) / rect.height : 0.5;
    };
    window.addEventListener('pointermove', onPointerMove, { passive: true });

    const frame = (time: number): void => {
      if (!alive) return;
      lenis.raf(time);
      const w = canvas.clientWidth || 1;
      const h = canvas.clientHeight || 1;
      ctx.fillStyle = '#0b101b';
      ctx.fillRect(0, 0, w, h);

      const t = reduced ? 0 : time * 0.0014;
      ctx.strokeStyle = '#5eead4';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i <= 48; i += 1) {
        const u = i / 48;
        const x = u * w;
        const y = h * 0.5 + Math.sin(u * 8 + t + pointerX * 4 + scrollProgress * 6) * (h * 0.22 * (0.4 + pointerY));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      rafId = requestAnimationFrame(frame);
    };
    rafId = requestAnimationFrame(frame);

    return () => {
      alive = false;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener('pointermove', onPointerMove);
      lenis.destroy();
    };
  };
</script>

<main class="stage">
  <canvas class="ribbon" {@attach kineticRibbon} aria-label="Kinetic ribbon"></canvas>
  <p class="readout">Scroll {(scrollProgress * 100).toFixed(1)}%</p>
</main>

<style>
  .stage { min-block-size: 200vh; background: oklch(0.14 0.02 250); color: oklch(0.95 0.01 250); }
  .ribbon { position: sticky; inset-block-start: 0; inline-size: 100%; block-size: 100vh; display: block; }
  .readout { position: fixed; inset-block-end: 1rem; inset-inline-end: 1rem; font-variant-numeric: tabular-nums; }
</style>
""",
            ),
        ],
    },
    {
        "id": "motion_m2_attach_gsap_context",
        "topic": "Svelte 5 {@attach} GSAP 3.15 context with clean revert() teardown",
        "prompt": (
            "Write a Svelte 5 kinetic hero component using `{@attach}` and `gsap.context()` that animates "
            "headlines and pointer parallax, respects `prefers-reduced-motion`, and calls `ctx.revert()` on teardown."
        ),
        "blocks": [
            (
                "svelte",
                """<!-- src/App.svelte -->
<script lang="ts">
  import gsap from 'gsap';
  import type { Attachment } from 'svelte/attachments';

  const heroMotion: Attachment<HTMLElement> = (root) => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const ctx = gsap.context(() => {
      if (reduced) return;
      gsap.from('.line', {
        yPercent: 40,
        opacity: 0,
        duration: 0.85,
        stagger: 0.1,
        ease: 'power3.out'
      });
    }, root);

    const onMove = (e: PointerEvent): void => {
      if (reduced) return;
      const rect = root.getBoundingClientRect();
      const nx = rect.width > 0 ? (e.clientX - rect.left) / rect.width - 0.5 : 0;
      const ny = rect.height > 0 ? (e.clientY - rect.top) / rect.height - 0.5 : 0;
      gsap.to('.orb', { x: nx * 36, y: ny * 24, duration: 0.45, overwrite: 'auto' });
    };
    root.addEventListener('pointermove', onMove, { passive: true });

    return () => {
      root.removeEventListener('pointermove', onMove);
      ctx.revert();
    };
  };
</script>

<section class="hero" {@attach heroMotion}>
  <div class="orb" aria-hidden="true"></div>
  <h1>
    <span class="line">Precision Motion</span>
    <span class="line">Zero Leaked Frames</span>
  </h1>
</section>

<style>
  .hero {
    position: relative;
    display: grid;
    place-items: center;
    min-block-size: 100vh;
    overflow: hidden;
    background: oklch(0.13 0.015 255);
    color: oklch(0.96 0.01 255);
  }
  .orb {
    position: absolute;
    inline-size: 18rem;
    block-size: 18rem;
    border-radius: 999px;
    background: radial-gradient(circle, oklch(0.65 0.16 200 / 0.45), transparent 70%);
  }
  h1 { position: relative; display: grid; gap: 0.25rem; font-size: clamp(2.25rem, 6vw, 4.75rem); margin: 0; }
  .line { display: block; }
</style>
""",
            ),
        ],
    },
]


# =============================================================================
# 6. TAB-ESCAPED JSON PATCH TEMPLATES (S2: \t -> \\t)
# =============================================================================

TAB_ESCAPED_PATCH_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "sab_s2_tab_svelte_store_cleanup",
        "file": "src/lib/telemetry/Heartbeat.svelte",
        "gate": "svelte5_runes",
        "anchor": "$effect",
        "issue": "Leaks setInterval handle in tab-indented Svelte 5 component",
        "root_cause": "Interval timer is never cleared in $effect teardown.",
        "buggy_code": (
            "<script lang=\"ts\">\n"
            "\tlet ticks = $state(0);\n"
            "\t$effect(() => {\n"
            "\t\tsetInterval(() => {\n"
            "\t\t\tticks += 1;\n"
            "\t\t}, 1000);\n"
            "\t});\n"
            "</script>\n"
            "<output>{ticks}</output>\n"
        ),
        "search": (
            "\t$effect(() => {\n"
            "\t\tsetInterval(() => {\n"
            "\t\t\tticks += 1;\n"
            "\t\t}, 1000);\n"
            "\t});"
        ),
        "replace": (
            "\t$effect(() => {\n"
            "\t\tconst id = setInterval(() => {\n"
            "\t\t\tticks += 1;\n"
            "\t\t}, 1000);\n"
            "\t\treturn () => clearInterval(id);\n"
            "\t});"
        ),
    },
    {
        "id": "sab_s2_tab_sk_csp_hook",
        "file": "src/lib/security/response_headers.ts",
        "gate": "security",
        "anchor": "applyHardeningHeaders",
        "issue": "Missing Content-Security-Policy and nosniff directives in tab-indented response header helper",
        "root_cause": "Outbound HTTP responses omit frame-ancestors and MIME-sniffing protections.",
        "buggy_code": (
            "export function applyHardeningHeaders(headers: Headers, requestId: string): void {\n"
            "\theaders.set('X-Request-Id', requestId);\n"
            "\theaders.set('Cache-Control', 'no-store');\n"
            "}\n"
        ),
        "search": (
            "\theaders.set('X-Request-Id', requestId);\n"
            "\theaders.set('Cache-Control', 'no-store');"
        ),
        "replace": (
            "\theaders.set('X-Request-Id', requestId);\n"
            "\theaders.set('Cache-Control', 'no-store');\n"
            "\theaders.set('Content-Security-Policy', \"default-src 'self'; frame-ancestors 'none'\");\n"
            "\theaders.set('X-Content-Type-Options', 'nosniff');"
        ),
    },
    {
        "id": "sab_s2_tab_valibot_migration",
        "file": "src/lib/schemas/billing.ts",
        "gate": "stack_lock",
        "anchor": "InvoiceSchema",
        "issue": "Uses forbidden zod import instead of valibot in tab-indented schema module",
        "root_cause": "Project stack lock mandates valibot v1 instead of zod.",
        "buggy_code": (
            "import { z } from 'zod';\n\n"
            "export const InvoiceSchema = z.object({\n"
            "\tid: z.string().min(1),\n"
            "\tamountCents: z.number().int().positive()\n"
            "});\n"
        ),
        "search": (
            "import { z } from 'zod';\n\n"
            "export const InvoiceSchema = z.object({\n"
            "\tid: z.string().min(1),\n"
            "\tamountCents: z.number().int().positive()\n"
            "});"
        ),
        "replace": (
            "import * as v from 'valibot';\n\n"
            "export const InvoiceSchema = v.object({\n"
            "\tid: v.pipe(v.string(), v.minLength(1)),\n"
            "\tamountCents: v.pipe(v.number(), v.integer(), v.minValue(1))\n"
            "});"
        ),
    },
    {
        "id": "sab_s2_tab_rust_no_expect",
        "file": "src/auth/jwt.rs",
        "gate": "clippy",
        "anchor": "decode_expiry",
        "issue": "Calls .expect() on header parse in tab-indented Rust module",
        "root_cause": "Panics on malformed header instead of returning Result.",
        "buggy_code": (
            "pub fn decode_expiry(raw: &str) -> Result<u64, std::num::ParseIntError> {\n"
            "\tlet val = raw.trim().parse::<u64>().expect(\"valid expiry\");\n"
            "\tOk(val)\n"
            "}\n"
        ),
        "search": "\tlet val = raw.trim().parse::<u64>().expect(\"valid expiry\");",
        "replace": "\tlet val = raw.trim().parse::<u64>()?;",
    },
]


def _run_oxlint_on_svelte_gate() -> tuple[bool, str]:
    ox_bin = gd.SVELTE_GATE / "node_modules" / ".bin" / "oxlint"
    p = subprocess.run(
        [str(ox_bin), "--deny-warnings", "src"],
        cwd=gd.SVELTE_GATE,
        env=gd.ENV_BASE,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if p.returncode != 0:
        err = (p.stdout + "\n" + p.stderr).strip()
        return False, err[-1200:]
    return True, "ok"


def run_all_compile_gates() -> dict[str, Any]:
    t0 = time.time()
    results: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    # 1. Rust Ed 2024 compile + clippy -D warnings -D unwrap_used -D expect_used -D panic + cargo test
    for tpl in RUST_TEMPLATES:
        ok, msg, detail = gd.check_rust([("rust", tpl["code"])])
        rec = {"id": tpl["id"], "gate": "rust_clippy_test", "passed": ok, "msg": msg}
        if not ok:
            rec["detail"] = detail
            failed.append(rec)
        results.append(rec)
        print(f"  [{'PASS' if ok else 'FAIL'}] {tpl['id']} (rust): {msg}", flush=True)

    # 2. SvelteKit 3.4 + Strict TS + Dashboard UX + {@attach} Motion -> svelte-kit sync + svelte-check + oxlint
    web_groups = [
        ("sk34_forms_ssr", SK34_FORMS_TEMPLATES),
        ("strict_ts_svelte5", STRICT_TS_SVELTE5_TEMPLATES),
        ("enterprise_dashboard", ENTERPRISE_DASHBOARD_TEMPLATES),
        ("attach_motion", ATTACH_MOTION_TEMPLATES),
    ]
    for group_name, group in web_groups:
        for tpl in group:
            blocks = tpl["blocks"]
            # Run svelte-check (includes svelte-kit sync when src/routes/ present)
            ok_sc, msg_sc, detail_sc = gd.check_svelte_ts(blocks)
            # Also check oxlint on the written files before cleanup
            ok_ox, msg_ox = _run_oxlint_on_svelte_gate() if ok_sc else (False, "skipped_after_sc_fail")
            # Hygiene assertions on template
            joined = "\n".join(c for _, c in blocks)
            hygiene_errs: list[str] = []
            if re.search(r"\bautofocus\b", joined):
                hygiene_errs.append("autofocus_found")
            if re.search(r"""from\s+['"]zod['"]""", joined):
                hygiene_errs.append("zod_found")
            if re.search(r"\bsvelte\.config\.(?:js|ts|mjs|cjs)\b", joined):
                hygiene_errs.append("svelte_config_found")
            if re.search(r"""['"]\$lib(?:/|['"])""", joined):
                hygiene_errs.append("dollar_lib_found")
            ok = ok_sc and ok_ox and not hygiene_errs
            rec = {
                "id": tpl["id"],
                "gate": f"{group_name}_svelte_check_oxlint",
                "passed": ok,
                "svelte_check": msg_sc,
                "oxlint": msg_ox if ok_ox else msg_ox[:200],
                "hygiene_errors": hygiene_errs,
            }
            if not ok:
                rec["detail"] = detail_sc if not ok_sc else msg_ox
                failed.append(rec)
            results.append(rec)
            print(f"  [{'PASS' if ok else 'FAIL'}] {tpl['id']} ({group_name}): sc={msg_sc} ox={'ok' if ok_ox else 'FAIL'}", flush=True)

    # 3. Tab-escaped JSON Patch-to-Green programmatic round-trip check
    for tpl in TAB_ESCAPED_PATCH_TEMPLATES:
        payload = json.dumps({
            "verdict": "FAIL",
            "escalation_reason": None,
            "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["issue"], "root_cause": tpl["root_cause"]}],
            "patches": [{"file": tpl["file"], "search": tpl["search"], "replace": tpl["replace"]}],
            "regression_test_patch": None,
        }, indent=2)
        parsed = json.loads(payload)
        p0 = parsed["patches"][0]
        has_escaped_tab = "\\t" in payload
        exact_once = tpl["buggy_code"].count(p0["search"]) == 1
        applied = tpl["buggy_code"].replace(p0["search"], p0["replace"], 1)
        changed = applied != tpl["buggy_code"]
        ok = has_escaped_tab and exact_once and changed
        rec = {
            "id": tpl["id"],
            "gate": "tab_escaped_json_patch_roundtrip",
            "passed": ok,
            "has_escaped_tab": has_escaped_tab,
            "exact_once": exact_once,
        }
        if not ok:
            failed.append(rec)
        results.append(rec)
        print(f"  [{'PASS' if ok else 'FAIL'}] {tpl['id']} (tab_patch): escaped_tab={has_escaped_tab} exact_once={exact_once}", flush=True)

    gd.cleanup_gate_workspaces()
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": len(failed),
        "all_passed": len(failed) == 0,
        "results": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT_DIR / "COMPILE_GATE_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[COMPILE GATE] passed={receipt['passed']}/{receipt['total']} failed={receipt['failed']} elapsed={receipt['elapsed_s']}s -> {receipt_path}", flush=True)
    if failed:
        print(json.dumps(failed, indent=2), file=sys.stderr)
        raise SystemExit(1)
    return receipt


if __name__ == "__main__":
    run_all_compile_gates()
