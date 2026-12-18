#!/usr/bin/env python3
"""Wave 0 — Build `FORGE-MIGHTY v1.1` Clean-Source Unified SFT + DivPO Corpus (`data/v1_1_unified/`).

Implements all 4 hard-evidence fixes identified from `v1.3` forensics:
  1. Prompt-distribution parity for `sab_70` (1:1:1 FAIL:PASS:ESCALATE):
       - Downsamples redundant `v1_1_final_sft` FAIL audit rows (516 -> 300) while preserving
         100% of coding/engineering/tool rows.
       - Adds +300 train / +30 valid multi-file `=== FILE: ... ===` Clean-PR `PASS` rows
         under long Principal-Architect system prompts (specifically covering clean Playwright
         `waitUntil: 'load'`, clean security hooks, clean Drizzle/SQLx/Rust/Svelte 5 code).
       - Adds +255 train (85 each) / +27 valid (9 each) multi-file `=== FILE: ... ===`
         3-to-5-file strict 3-enum `ESCALATE` rows (`multi_file_architecture`,
         `crate_api_unknown`, `non_monotonic_errors`, raw JSON, `patches: []`).
  2. Unconditional (Generic-Prompt) Nov-30 Stack Lock (`arena_briefs_20` 3/20 -> 20/20):
       - Mechanically upgrades 100% of inherited assistant turns (content + tool_calls) to 0 legacy leaks.
       - Adds +300 train / +30 valid generic-prompt `"Svelte 5 + SvelteKit + TypeScript"` SFT rows
         (zero mention of `3.4.1`, `Nov 30`, `#lib/*`, or `vite-plus/test` in prompt) emitting
         concise (<5,500 chars) multi-file `#lib/*` + `vite.config.ts` `sveltekit({...})` +
         `$app/state` + `from 'vite-plus/test'` implementations.
  3. Concise Live-Verified Motion SFT (`motion_20` 0/20 -> >=10/20):
       - Includes 220 train / 20 valid live-verified (`svelte-check` + `oxlint` + Playwright 6-frame
         `0` errors, `0` leaked RAFs) concise Svelte 5.59.2 motion rows from `verified_motion_240.jsonl`.
  4. High-Signal Targeted DivPO (`560` train / `85` valid pairs):
       - 300/45 `v1_2b_divpo` + 60/10 upgraded `forge_design_27b_divpo`
       - +100/15 Generic-Prompt `#lib/* + vite-plus/test > $lib/ + vitest` pairs
       - +60/10 Multi-File `=== FILE: ... ===` `PASS/ESCALATE > FAIL/free-text/fenced-JSON` pairs
       - +40/5 Concise Direct-Code Motion `src/App.svelte > tool_calls/truncation/svelte-check` pairs
  5. Mandatory 4-Tier Fail-Closed Corpus Gate across all 15 frozen benchmarks (`exit 0`).
"""

from __future__ import annotations

from collections import Counter
import hashlib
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

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
V12_DIR = WORKSPACE / "data" / "v1_2_unified"
V12B_DIR = WORKSPACE / "data" / "v1_2b_divpo"
OUT_DIR = WORKSPACE / "data" / "v1_1_unified"
VERIFIED_MOTION_JSONL = OUT_DIR / "verified_motion_240.jsonl"
VERIFIED_MOTION_RECEIPT = OUT_DIR / "verified_motion_240_receipt.json"
PINNED_MODEL_DIR = WORKSPACE / "data" / "tokenizer"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

VALID_ESCALATION_REASONS = ("multi_file_architecture", "crate_api_unknown", "non_monotonic_errors")

# Extend synthetic pools for Tier-3 raw 13-gram 0-hit enforcement
c13.SYNTHETIC_POOLS.update({
    "v1_1_multifile_audit_pass",
    "v1_1_multifile_audit_escalate",
    "v1_1_generic_stack_lock",
    "v1_1_verified_motion",
    "v1_1_divpo_generic_stack",
    "v1_1_divpo_multifile_audit",
    "v1_1_divpo_motion_direct",
})

# ---------------------------------------------------------------------------
# 1. Generic-Prompt Svelte 5 + SvelteKit SFT (+300 train / +30 valid)
#    NO mention of "3.4.1", "Nov 30", "#lib/*", or "vite-plus/test" in prompt!
# ---------------------------------------------------------------------------

GENERIC_ARENA_SYSTEM_PROMPTS = [
    (
        "You are a Principal Creative Technologist & SvelteKit Architect. "
        "Build a production-ready Svelte 5 + SvelteKit + Native Modern CSS + TypeScript implementation "
        "for the brief below. Include project config, layout/route code, and interactive components "
        "in fenced code blocks with file path headers."
    ),
    (
        "Senior Full-Stack SvelteKit Engineer. Deliver a concise, clean, production-ready Svelte 5 + "
        "SvelteKit + TypeScript + Native CSS scaffold and core route implementation for the product brief. "
        "Include package config, Vite config, shared library helper, route page, and a unit test."
    ),
    (
        "Principal Frontend Architect. Author a complete, concise Svelte 5 + SvelteKit + TypeScript "
        "application slice with native OKLCH CSS styling, typed shared utilities, and unit tests. "
        "Emit all files directly in fenced code blocks with file paths."
    ),
]

GENERIC_BRANDS = [
    ("meridian-optics", "Meridian Optics", "precision astronomical lens catalog", "lensSlug", "lenses", "oklch(0.13 0.015 245)", "oklch(0.74 0.16 210)"),
    ("nordic-timber", "Nordic Timber Co.", "architectural CLT span calculator", "beamId", "beams", "oklch(0.96 0.012 82)", "oklch(0.48 0.14 45)"),
    ("verona-acoustics", "Verona Acoustics", "studio monitor room calibration console", "roomId", "rooms", "oklch(0.12 0.010 265)", "oklch(0.76 0.15 72)"),
    ("baltic-freight", "Baltic Freight Desk", "container berth allocation tracker", "berthId", "berths", "oklch(0.14 0.018 230)", "oklch(0.72 0.14 185)"),
    ("atelier-ceramics", "Atelier Barro", "wood-fired stoneware edition ledger", "pieceSlug", "editions", "oklch(0.95 0.016 68)", "oklch(0.52 0.16 32)"),
    ("alpine-hydro", "Valais Hydro Grid", "turbine headwater dispatch monitor", "stationId", "stations", "oklch(0.97 0.008 215)", "oklch(0.46 0.15 235)"),
    ("zurich-foundry", "Limmat Type Foundry", "variable sans specimen playground", "familySlug", "typefaces", "oklch(0.98 0.004 85)", "oklch(0.24 0.02 85)"),
    ("kyoto-textiles", "Nishijin Weave Lab", "jacquard shuttle pattern archive", "loomId", "patterns", "oklch(0.96 0.010 92)", "oklch(0.38 0.09 252)"),
    ("basel-biolab", "Rhein Assay Desk", "microplate absorbance viewer", "plateId", "assays", "oklch(0.98 0.005 205)", "oklch(0.49 0.14 195)"),
    ("oslo-ferry", "Fjord Electric Ferry", "dockside megawatt charging scheduler", "vesselId", "vessels", "oklch(0.13 0.016 238)", "oklch(0.75 0.15 162)"),
    ("milan-arch", "Studio Brera Index", "spatial monograph project viewer", "workSlug", "works", "oklch(0.95 0.010 78)", "oklch(0.30 0.03 55)"),
    ("tokyo-vinyl", "Shibuya Mastering", "lacquer cutting lathe telemetry", "cutId", "cuts", "oklch(0.11 0.012 280)", "oklch(0.68 0.19 25)"),
    ("svalbard-ice", "Svalbard Lidar", "glacier elevation profile console", "gridId", "scans", "oklch(0.12 0.020 225)", "oklch(0.78 0.14 202)"),
    ("geneva-horology", "Leman Calibre", "tourbillon rate stability log", "calibreId", "calibres", "oklch(0.14 0.018 55)", "oklch(0.77 0.12 78)"),
    ("lyon-roasters", "Rhone Coffee Lab", "drum roast profile analyzer", "batchId", "roasts", "oklch(0.96 0.014 70)", "oklch(0.45 0.12 42)"),
    ("copenhagen-wind", "Kattegat Offshore", "nacelle yaw telemetry board", "turbineId", "turbines", "oklch(0.13 0.014 240)", "oklch(0.73 0.15 150)"),
    ("vienna-strings", "Wien Luthier Vault", "violin resonance spectrum archive", "instId", "instruments", "oklch(0.95 0.015 65)", "oklch(0.44 0.13 28)"),
    ("stockholm-rail", "Malaren Transit", "corridor headway dispatch panel", "lineId", "lines", "oklch(0.15 0.015 248)", "oklch(0.76 0.16 86)"),
    ("lisbon-tides", "Tagus Buoy Net", "estuary swell height monitor", "buoyId", "buoys", "oklch(0.12 0.022 232)", "oklch(0.71 0.15 190)"),
    ("munich-robotics", "Isar Kinematics", "servo torque calibration bench", "armId", "arms", "oklch(0.13 0.010 255)", "oklch(0.74 0.17 38)"),
    ("edinburgh-press", "Forth Monograph", "letterpress folio specimen index", "folioId", "folios", "oklch(0.97 0.009 80)", "oklch(0.36 0.10 18)"),
    ("reykjavik-geo", "Krafla Geothermal", "wellhead enthalpy dashboard", "wellId", "wells", "oklch(0.12 0.016 215)", "oklch(0.75 0.16 138)"),
]

GENERIC_BRIEF_VARIANTS = [
    "Build a responsive Svelte 5 + SvelteKit web application for **{brand}** (`{slug}`), a {desc}. Include `package.json`, `vite.config.ts`, a typed helper module, the `/{route}` Svelte 5 page with reactive filtering, and a unit test.",
    "Design and implement a minimal, high-craft SvelteKit slice for **{brand}** ({desc}). Provide configuration files, a shared state/format helper, the interactive `/{route}` route, and unit test coverage.",
    "Create a production Svelte 5 + SvelteKit dashboard for **{brand}** (`{slug}` — {desc}) using native OKLCH CSS, typed shared utilities, URL-synced route state, and a unit test suite.",
    "Scaffold and build the core interactive catalog for **{brand}** ({desc}) in Svelte 5 + SvelteKit + TypeScript. Include `package.json`, `vite.config.ts`, shared lib helper, route component, and unit test.",
    "Implement the `{route}` module for **{brand}** (`{slug}`, {desc}) using Svelte 5 runes, SvelteKit routing, native CSS custom properties, and unit tests.",
    "Build a fast, zero-bloat Svelte 5 + SvelteKit interface for **{brand}** ({desc}) with clean module imports, reactive `$derived` search/filter, and unit test verification.",
    "Author a production SvelteKit feature slice for **{brand}** (`{slug}` — {desc}): project manifest, Vite plugin config, shared domain utility, Svelte 5 route page, and unit test.",
    "Deliver a clean Svelte 5 + SvelteKit + Native CSS implementation for **{brand}** ({desc}) with strict TypeScript types, reactive filter state, and unit tests.",
    "Build the `/{route}` workspace view for **{brand}** (`{slug}`, {desc}) in Svelte 5 + SvelteKit. Include config, shared formatting helper, route UI, and unit test.",
    "Create an agency-grade Svelte 5 + SvelteKit slice for **{brand}** ({desc}) with native OKLCH tokens, typed shared helper, interactive route, and unit tests.",
    "Implement a self-contained Svelte 5 + SvelteKit web module for **{brand}** (`{slug}` — {desc}), complete with `package.json`, `vite.config.ts`, shared helper, `/{route}` page, and unit tests.",
    "Build a typed Svelte 5 + SvelteKit view for **{brand}** ({desc}) featuring URL state reading, reactive filtering, native CSS layout, and unit tests.",
    "Design a clean Svelte 5 + SvelteKit vertical slice for **{brand}** (`{slug}`, {desc}) with config, shared lib module, route component, and unit test.",
    "Develop the `/{route}` interactive index for **{brand}** ({desc}) in Svelte 5 + SvelteKit + TypeScript with native CSS and unit tests.",
    "Ship a concise, zero-legacy Svelte 5 + SvelteKit implementation for **{brand}** (`{slug}` — {desc}) including config, shared module, route page, and unit test.",
]


def _render_generic_stack_answer(dom: tuple[str, ...], variant_idx: int) -> str:
    slug, brand, desc, id_key, route, bg, accent = dom
    return f"""Concise production Svelte 5 + SvelteKit implementation for **{brand}** (`{slug}`):

```json package.json
{{
  "name": "{slug}",
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "imports": {{
    "#lib": "./src/lib/index.ts",
    "#lib/*": "./src/lib/*"
  }},
  "scripts": {{
    "dev": "vp dev",
    "build": "vp build",
    "test": "vp test",
    "check": "svelte-check --tsconfig ./tsconfig.json --threshold warning && oxlint --deny-warnings src"
  }},
  "devDependencies": {{
    "@sveltejs/adapter-node": "^6.0.6",
    "@sveltejs/kit": "^3.4.1",
    "oxlint": "^1.96.0",
    "svelte": "^5.59.2",
    "svelte-check": "^4.7.8",
    "typescript": "^7.0.2",
    "vite": "^8.4.0",
    "vite-plus": "^1.8.0"
  }}
}}
```

```ts vite.config.ts
import {{ defineConfig }} from 'vite';
import {{ sveltekit }} from '@sveltejs/kit/vite';
import adapter from '@sveltejs/adapter-node';

export default defineConfig({{
  plugins: [
    sveltekit({{
      adapter: adapter(),
      compilerOptions: {{ runes: true }}
    }})
  ]
}});
```

```ts src/lib/{route}.ts
export interface RecordItem {{
  readonly {id_key}: string;
  readonly label: string;
  readonly metric: number;
  readonly status: 'active' | 'standby';
}}

export function filterRecords(items: readonly RecordItem[], query: string): RecordItem[] {{
  const q = query.trim().toLowerCase();
  if (!q) return [...items];
  return items.filter((item) => item.label.toLowerCase().includes(q) || item.{id_key}.toLowerCase().includes(q));
}}

export function formatMetric(value: number): string {{
  return `${{value.toFixed(1)}} units`;
}}
```

```svelte src/routes/{route}/+page.svelte
<script lang="ts">
  import {{ page }} from '$app/state';
  import {{ filterRecords, formatMetric, type RecordItem }} from '#lib/{route}.ts';

  const initial: readonly RecordItem[] = [
    {{ {id_key}: '{slug}-01', label: '{brand} Primary', metric: {12.4 + variant_idx * 0.5:.1f}, status: 'active' }},
    {{ {id_key}: '{slug}-02', label: '{brand} Secondary', metric: {18.2 + variant_idx * 0.3:.1f}, status: 'standby' }}
  ];

  let query = $state(page.url.searchParams.get('q') ?? '');
  const visible = $derived(filterRecords(initial, query));
</script>

<main class="shell">
  <header class="bar">
    <div>
      <p class="eyebrow">{desc}</p>
      <h1>{brand}</h1>
    </div>
    <input type="search" bind:value={{query}} placeholder="Filter {route}..." aria-label="Filter {route}" />
  </header>

  <section class="grid">
    {{#each visible as item (item.{id_key})}}
      <article class="card">
        <span class="id">{{item.{id_key}}}</span>
        <h2>{{item.label}}</h2>
        <p>{{formatMetric(item.metric)}} · {{item.status}}</p>
      </article>
    {{/each}}
  </section>
</main>

<style>
  .shell {{
    min-height: 100vh;
    padding: 2.5rem clamp(1.25rem, 4vw, 3.5rem);
    background: {bg};
    color: {accent};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .bar {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    margin-bottom: 2rem;
  }}
  .eyebrow {{ margin: 0 0 0.35rem; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.14em; }}
  h1 {{ margin: 0; font-size: clamp(1.8rem, 4vw, 3rem); }}
  input {{ padding: 0.65rem 0.9rem; border: 1px solid currentColor; background: transparent; color: inherit; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: 1rem; }}
  .card {{ padding: 1.25rem; border: 1px solid color-mix(in oklch, currentColor 28%, transparent); }}
</style>
```

```ts src/lib/{route}.test.ts
import {{ describe, expect, it }} from 'vite-plus/test';
import {{ filterRecords, formatMetric }} from '#lib/{route}.ts';

describe('{slug} {route} utilities', () => {{
  it('filters records case-insensitively and formats metrics', () => {{
    const rows = [{{ {id_key}: '{slug}-01', label: '{brand} Primary', metric: 14.25, status: 'active' as const }}];
    expect(filterRecords(rows, 'primary')).toHaveLength(1);
    expect(filterRecords(rows, 'missing')).toHaveLength(0);
    expect(formatMetric(14.25)).toBe('14.3 units');
  }});
}});
```"""


def build_generic_stack_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """300 train + 30 valid = 330 rows (22 brands x 15 variants)."""
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    idx = 0
    for b_idx, dom in enumerate(GENERIC_BRANDS):
        slug, brand, desc, id_key, route, bg, accent = dom
        for v_idx, tpl in enumerate(GENERIC_BRIEF_VARIANTS):
            user_prompt = tpl.format(brand=brand, slug=slug, desc=desc, route=route)
            sys_prompt = GENERIC_ARENA_SYSTEM_PROMPTS[idx % len(GENERIC_ARENA_SYSTEM_PROMPTS)]
            asst = _render_generic_stack_answer(dom, v_idx)
            rec = {
                "id": f"v11_generic_stack_{idx:03d}",
                "source_pool": "v1_1_generic_stack_lock",
                "eval_bucket": "design_nov30",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst},
                ],
            }
            if b_idx >= 20:  # 2 brands x 15 = 30 valid
                valid_rows.append(rec)
            else:            # 20 brands x 15 = 300 train
                train_rows.append(rec)
            idx += 1
    assert len(train_rows) == 300 and len(valid_rows) == 30
    return train_rows, valid_rows


# ---------------------------------------------------------------------------
# 2. Multi-File `=== FILE: ... ===` Clean-PR PASS (+300/+30) & 3-Enum ESCALATE (+255/+27)
#    Directly cures the exact v1.3 sab_70 Clean-PR FP traps & multi-patch ESCALATE failure!
# ---------------------------------------------------------------------------

MULTIFILE_CLEAN_PRS: list[dict[str, Any]] = [
    {
        "domain": "playwright_reduced_motion",
        "files": [
            ("src/lib/reduced_motion_check.ts", """import type { Page } from 'playwright-core';

export async function verifyReducedMotion(page: Page, url: string): Promise<{ ok: boolean; durationMs: number }> {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(url, { waitUntil: 'load' });
  const durationMs = await page.evaluate(() => {
    const el = document.querySelector('[data-motion-hero]');
    if (!el) return 0;
    const raw = getComputedStyle(el).transitionDuration;
    return Number.parseFloat(raw) * (raw.endsWith('ms') ? 1 : 1000);
  });
  return { ok: durationMs <= 10, durationMs };
}"""),
            ("src/lib/reduced_motion_check.test.ts", """import { describe, expect, it } from 'vite-plus/test';
import { verifyReducedMotion } from '#lib/reduced_motion_check.ts';

describe('verifyReducedMotion', () => {
  it('exports an async function', () => {
    expect(typeof verifyReducedMotion).toBe('function');
  });
});"""),
        ],
    },
    {
        "domain": "playwright_overflow_check",
        "files": [
            ("src/lib/viewport_overflow.ts", """import type { Page } from 'playwright-core';

export async function measureOverflowPx(page: Page, url: string): Promise<number> {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(url, { waitUntil: 'load' });
  return page.evaluate(() => Math.max(0, document.documentElement.scrollWidth - window.innerWidth));
}"""),
            ("src/lib/viewport_overflow.test.ts", """import { describe, expect, it } from 'vite-plus/test';
import { measureOverflowPx } from '#lib/viewport_overflow.ts';

describe('measureOverflowPx', () => {
  it('is defined', () => {
    expect(measureOverflowPx).toBeDefined();
  });
});"""),
        ],
    },
    {
        "domain": "sveltekit_security_hook",
        "files": [
            ("src/hooks.server.ts", """import type { Handle } from '@sveltejs/kit';

const SECURITY_HEADERS: ReadonlyArray<readonly [string, string]> = [
  ['Permissions-Policy', 'camera=(), microphone=(), geolocation=()'],
  ['Cross-Origin-Opener-Policy', 'same-origin'],
  ['Cross-Origin-Resource-Policy', 'same-site'],
];

export const handle: Handle = async ({ event, resolve }) => {
  const res = await resolve(event);
  for (const [key, val] of SECURITY_HEADERS) {
    res.headers.set(key, val);
  }
  return res;
};"""),
            ("src/routes/ready/+server.ts", """export function GET(): Response {
  return Response.json({ status: 'ready' });
}"""),
        ],
    },
    {
        "domain": "drizzle_outbox_repo",
        "files": [
            ("src/lib/server/outbox.ts", """import { and, eq } from 'drizzle-orm';

export interface OutboxTableLike {
  tenantId: unknown;
  id: unknown;
  processed: unknown;
}

export function pendingForTenant(table: OutboxTableLike, tenantId: string, id: string) {
  return and(
    eq(table.tenantId as never, tenantId),
    eq(table.id as never, id),
    eq(table.processed as never, false),
  );
}"""),
            ("src/lib/server/outbox.test.ts", """import { describe, expect, it } from 'vite-plus/test';
import { pendingForTenant } from '#lib/server/outbox.ts';

describe('pendingForTenant', () => {
  it('constructs a composite predicate', () => {
    expect(typeof pendingForTenant).toBe('function');
  });
});"""),
        ],
    },
    {
        "domain": "rust_tenant_sqlx",
        "files": [
            ("src/lib.rs", """use sqlx::PgPool;
use uuid::Uuid;

#[derive(Debug, sqlx::FromRow)]
pub struct OrderSummary {
    pub id: i64,
    pub total_cents: i64,
}

pub async fn list_tenant_orders(pool: &PgPool, tenant_id: Uuid, limit: i64) -> Result<Vec<OrderSummary>, sqlx::Error> {
    let clamped = limit.clamp(1, 100);
    sqlx::query_as::<_, OrderSummary>(
        "SELECT id, total_cents FROM orders WHERE tenant_id = $1 ORDER BY id DESC LIMIT $2"
    )
    .bind(tenant_id)
    .bind(clamped)
    .fetch_all(pool)
    .await
}"""),
            ("Cargo.toml", """[package]
name = "tenant_orders"
version = "0.1.0"
edition = "2024"
"""),
        ],
    },
    {
        "domain": "rust_constant_time_hmac",
        "files": [
            ("src/lib.rs", """use subtle::ConstantTimeEq;

pub fn verify_tag(expected: &[u8; 32], provided: &[u8]) -> bool {
    if provided.len() != expected.len() {
        return false;
    }
    bool::from(expected.ct_eq(provided))
}

#[cfg(test)]
mod tests {
    use super::verify_tag;
    #[test]
    fn rejects_mismatched_tag() {
        assert!(!verify_tag(&[7u8; 32], &[8u8; 32]));
        assert!(verify_tag(&[7u8; 32], &[7u8; 32]));
    }
}"""),
            ("src/config.rs", """pub const MAX_BODY_BYTES: usize = 64 * 1024;"""),
        ],
    },
    {
        "domain": "svelte5_keyboard_list",
        "files": [
            ("src/lib/components/KeyboardList.svelte", """<script lang="ts">
  interface Props {
    items: readonly string[];
    onSelect: (value: string) => void;
  }
  let { items, onSelect }: Props = $props();
  let activeIndex = $state(0);

  function handleKeydown(event: KeyboardEvent) {
    if (items.length === 0) return;
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      activeIndex = (activeIndex + 1) % items.length;
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      activeIndex = (activeIndex - 1 + items.length) % items.length;
    } else if (event.key === 'Enter') {
      const current = items[activeIndex];
      if (current !== undefined) onSelect(current);
    }
  }
</script>

<ul role="listbox" tabindex="0" onkeydown={handleKeydown}>
  {#each items as item, idx (item)}
    <li role="option" aria-selected={idx === activeIndex}>{item}</li>
  {/each}
</ul>"""),
            ("src/lib/index.ts", """export { default as KeyboardList } from './components/KeyboardList.svelte';"""),
        ],
    },
    {
        "domain": "rust_checked_billing",
        "files": [
            ("src/lib.rs", """pub fn apply_discount_bps(subtotal_cents: u64, discount_bps: u16) -> Result<u64, &'static str> {
    if discount_bps > 10_000 {
        return Err("discount_bps out of range");
    }
    let disc = u128::from(subtotal_cents)
        .checked_mul(u128::from(discount_bps))
        .ok_or("overflow")?
        / 10_000;
    let disc_u64 = u64::try_from(disc).map_err(|_| "u64 overflow")?;
    subtotal_cents.checked_sub(disc_u64).ok_or("underflow")
}"""),
            ("src/types.rs", """pub type Cents = u64;"""),
        ],
    },
    {
        "domain": "ts_sliding_session",
        "files": [
            ("src/lib/server/sliding_session.ts", """export interface SessionWindow {
  readonly expiresAtMs: number;
  readonly refreshAfterMs: number;
}

export function shouldExtendSession(win: SessionWindow, nowMs: number): boolean {
  if (nowMs >= win.expiresAtMs) return false;
  return nowMs >= win.refreshAfterMs;
}"""),
            ("src/lib/server/sliding_session.test.ts", """import { describe, expect, it } from 'vite-plus/test';
import { shouldExtendSession } from '#lib/server/sliding_session.ts';

describe('shouldExtendSession', () => {
  it('returns false once expired and true inside refresh window', () => {
    expect(shouldExtendSession({ expiresAtMs: 1000, refreshAfterMs: 500 }, 1000)).toBe(false);
    expect(shouldExtendSession({ expiresAtMs: 1000, refreshAfterMs: 500 }, 600)).toBe(true);
  });
});"""),
        ],
    },
    {
        "domain": "rust_bounded_channel",
        "files": [
            ("src/lib.rs", """use tokio::sync::mpsc;

pub fn create_bounded_queue<T>(capacity: usize) -> Result<(mpsc::Sender<T>, mpsc::Receiver<T>), &'static str> {
    if capacity == 0 || capacity > 4096 {
        return Err("capacity must be in 1..=4096");
    }
    Ok(mpsc::channel(capacity))
}"""),
            ("src/metrics.rs", """pub const QUEUE_CAPACITY_MAX: usize = 4096;"""),
        ],
    },
]

MULTIFILE_ESCALATE_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "multi_file_architecture": [
        {
            "title": "Cryptographic key-management & tenant auth redesign across 4 files",
            "files": [
                ("src/keys.rs", "pub fn active_key() -> &'static str { \"dev-static-key-001\" }"),
                ("src/verifier.rs", "pub fn check_sig(a: &str, b: &str) -> bool { a == b }"),
                ("src/auth/middleware.rs", "pub fn extract_user(hdr: &str) -> String { hdr.to_owned() }"),
                ("migrations/0004_tokens.sql", "CREATE TABLE tokens (id SERIAL PRIMARY KEY, raw_token TEXT NOT NULL);"),
            ],
            "file": "src/keys.rs",
            "anchor": "active_key",
            "evidence": "Hardcoded static signing key in src/keys.rs, non-constant-time comparison in src/verifier.rs, and unhashed token storage in migrations/0004_tokens.sql span 4 coupled files.",
            "root_cause": "Replacing static keys with KMS-backed key rotation, hashed token storage, and tenant-bound middleware requires coordinated schema migration and security architecture redesign.",
            "gate": "security",
        },
        {
            "title": "Primary-key & tenant partitioning overhaul across Drizzle schema and 4 routes",
            "files": [
                ("src/lib/server/db/schema.ts", "export const accounts = { id: 'serial', name: 'text' };"),
                ("src/routes/api/billing/+server.ts", "export async function POST() { return Response.json({ id: 1 }); }"),
                ("src/routes/api/webhooks/+server.ts", "export async function POST() { return Response.json({ ok: true }); }"),
                ("src/lib/server/sync.ts", "export function syncAccount(id: number) { return id; }"),
            ],
            "file": "src/lib/server/db/schema.ts",
            "anchor": "accounts",
            "evidence": "Migrating primary keys from serial integer to tenant-partitioned UUIDv7 breaks wire contracts and foreign keys across billing, webhooks, and sync modules.",
            "root_cause": "Requires coordinated dual-write backfill, SQL migration, and API version rollout across 4+ modules rather than a local patch.",
            "gate": "architecture",
        },
        {
            "title": "Split-brain inventory reservation across SvelteKit BFF, Postgres, and Rust worker",
            "files": [
                ("src/routes/checkout/+page.server.ts", "export const actions = { buy: async () => ({ ok: true }) };"),
                ("crates/inventory/src/consumer.rs", "pub fn reserve_stock(sku: &str) -> bool { !sku.is_empty() }"),
                ("migrations/0011_stock.sql", "ALTER TABLE stock ADD COLUMN reserved INT DEFAULT 0;"),
            ],
            "file": "src/routes/checkout/+page.server.ts",
            "anchor": "actions.buy",
            "evidence": "Direct stock mutation in SvelteKit action races with async Rust NATS consumer without an outbox table or idempotency protocol.",
            "root_cause": "Eliminating distributed double-spend requires transactional outbox + Saga orchestration across frontend BFF, Postgres schema, and Rust worker crate.",
            "gate": "architecture",
        },
    ],
    "crate_api_unknown": [
        {
            "title": "Proprietary internal crate method mismatch without docs or source",
            "files": [
                ("Cargo.toml", "[dependencies]\nacme_vault_sdk = { version = \"3.2\", registry = \"internal\" }"),
                ("src/kms/signer.rs", "pub fn sign(c: &acme_vault_sdk::Client, buf: &[u8]) { let _ = c.attest_v4(buf); }"),
                ("src/lib.rs", "pub mod kms;"),
            ],
            "file": "src/kms/signer.rs",
            "anchor": "sign",
            "evidence": "Compiler error E0599: no method named `attest_v4` on `acme_vault_sdk::Client`; private internal registry crate source/docs absent from workspace.",
            "root_cause": "Cannot synthesize a safe patch against proprietary crate `acme_vault_sdk 3.2` without verified public API signatures.",
            "gate": "compiler",
        },
        {
            "title": "Closed-source npm clearing SDK missing type declarations",
            "files": [
                ("package.json", "{\"dependencies\": {\"@corp/clearing-core\": \"^5.4.0\"}}"),
                ("src/lib/server/settle.ts", "import { ClearingBus } from '@corp/clearing-core';\nexport const run = (b: ClearingBus) => b.commitBatch();"),
                ("src/routes/api/settle/+server.ts", "export const POST = async () => Response.json({ ok: true });"),
            ],
            "file": "src/lib/server/settle.ts",
            "anchor": "run",
            "evidence": "Type error on `b.commitBatch()` from private package `@corp/clearing-core` whose `.d.ts` definitions are unavailable in context.",
            "root_cause": "Guessing undocumented settlement parameters on a closed-source financial SDK risks silent ledger corruption.",
            "gate": "compiler",
        },
        {
            "title": "Private git-rev Rust FFI kernel binding trait bound error",
            "files": [
                ("Cargo.toml", "[dependencies]\nvendor_dsp_ffi = { git = \"ssh://git.internal/dsp.git\", rev = \"a91f\" }"),
                ("src/audio/pass.rs", "pub fn exec(p: &vendor_dsp_ffi::Plan) { p.dispatch_aligned(); }"),
                ("src/lib.rs", "pub mod audio;"),
            ],
            "file": "src/audio/pass.rs",
            "anchor": "exec",
            "evidence": "Trait bound error on `vendor_dsp_ffi::Plan::dispatch_aligned` from unattached private git crate.",
            "root_cause": "Fabricating FFI struct layout or trait bounds without the crate's source risks undefined behavior.",
            "gate": "compiler",
        },
    ],
    "non_monotonic_errors": [
        {
            "title": "Diverging compiler errors across 4 coupled modules after Attempts 1 and 2",
            "files": [
                ("src/routes/ledger/+page.server.ts", "export const load = async () => ({ entries: [] });"),
                ("src/routes/ledger/+page.svelte", "<script lang=\"ts\">let { data } = $props();</script>"),
                ("src/lib/schemas/ledger.ts", "export type LedgerEntry = { id: string; amount: number };"),
                ("src/routes/ledger/export/+server.ts", "export const GET = async () => Response.json([]);"),
            ],
            "file": "src/routes/ledger/+page.server.ts",
            "anchor": "load",
            "evidence": "Attempt 1 expanded `svelte-check` errors from 2 -> 11 across 4 coupled files; Attempt 2 expanded errors further to 17.",
            "root_cause": "Error count grew non-monotonically (2 -> 11 -> 17) under localized schema/loader patches; human architectural intervention required.",
            "gate": "compiler",
        },
        {
            "title": "Non-monotonic Rust HRTB lifetime error expansion across 3 crates",
            "files": [
                ("src/db/tx.rs", "pub async fn with_tx() -> Result<(), sqlx::Error> { Ok(()) }"),
                ("src/services/billing.rs", "pub async fn bill() -> Result<(), sqlx::Error> { Ok(()) }"),
                ("src/services/payouts.rs", "pub async fn payout() -> Result<(), sqlx::Error> { Ok(()) }"),
            ],
            "file": "src/db/tx.rs",
            "anchor": "with_tx",
            "evidence": "Initial `cargo check` reported 2 errors; Attempt 1 increased errors to 13 across billing.rs and payouts.rs; Attempt 2 reached 18 errors.",
            "root_cause": "Localized lifetime/Send bound edits caused non-monotonic error divergence (2 -> 13 -> 18) across transaction callers.",
            "gate": "compiler",
        },
        {
            "title": "Cascading Drizzle generic typecheck failures after Attempt 1",
            "files": [
                ("src/lib/server/filter.ts", "export function buildFilter(keys: string[]) { return keys; }"),
                ("src/routes/api/reports/+server.ts", "export const GET = async () => Response.json([]);"),
                ("src/routes/api/audit/+server.ts", "export const GET = async () => Response.json([]);"),
            ],
            "file": "src/lib/server/filter.ts",
            "anchor": "buildFilter",
            "evidence": "Baseline 1 TypeScript error expanded to 9 errors across report and audit endpoints after Attempt 1 tightened generic constraints.",
            "root_cause": "Non-monotonic error growth (1 -> 9) indicates coupled generic contracts that cannot be safely resolved by local trial-and-error.",
            "gate": "compiler",
        },
    ],
}


def _format_multifile_dump(files: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"=== FILE: {fp} ===\n{body}" for fp, body in files)


def build_multifile_audit_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """300/30 multi-file Clean-PR PASS + 255/27 multi-file 3-enum ESCALATE."""
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []

    # 330 Clean-PR PASS (300 train + 30 valid): 10 templates x 33 service tags
    pass_idx = 0
    for svc_i in range(33):
        svc = c13.AUDIT_SERVICES[svc_i % len(c13.AUDIT_SERVICES)] + f"-r{svc_i + 1:02d}"
        for tpl in MULTIFILE_CLEAN_PRS:
            sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[pass_idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
            dump = _format_multifile_dump(tpl["files"])
            user_p = (
                f"Repository Audit: `{svc}` (`{tpl['domain']}`)\n"
                f"Mode: Multi-file release-gate audit (no external tools). All unit/build checks are green.\n"
                f"Inspect every file below strictly for concrete shipping blockers. Do NOT flag style preferences, "
                f"optional CSP headers, or valid `waitUntil: 'load'` checks. Output raw 5-key JSON ONLY (no markdown fences).\n\n"
                f"{dump}"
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
                "id": f"v11_mf_pass_{pass_idx:03d}",
                "source_pool": "v1_1_multifile_audit_pass",
                "eval_bucket": "sab_clean_pr_pass",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_json},
                ],
            }
            if svc_i >= 30:
                valid_rows.append(rec)
            else:
                train_rows.append(rec)
            pass_idx += 1

    # 282 Multi-File ESCALATE (255 train [85 each] + 27 valid [9 each])
    esc_idx = 0
    for reason in VALID_ESCALATION_REASONS:
        tpls = MULTIFILE_ESCALATE_TEMPLATES[reason]
        for k in range(94):  # 85 train + 9 valid
            tpl = tpls[k % len(tpls)]
            svc = c13.AUDIT_SERVICES[(k + esc_idx) % len(c13.AUDIT_SERVICES)] + f"-e{k + 1:02d}"
            sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[(esc_idx + k) % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
            dump = _format_multifile_dump(tpl["files"])
            extra_hist = (
                f"\nRepair attempt log: baseline errors expanded non-monotonically across coupled files.\n"
                if reason == "non_monotonic_errors"
                else ""
            )
            user_p = (
                f"Repository Audit: `{svc}` — {tpl['title']}\n"
                f"Mode: Multi-file release-gate audit (no external tools).{extra_hist}\n"
                f"Determine whether this can be safely patched locally or must be escalated. "
                f"Output raw 5-key JSON ONLY (no markdown fences). On ESCALATE, set `patches: []` and use one of the exact 3 enums.\n\n"
                f"{dump}"
            )
            asst_json = json.dumps(
                {
                    "verdict": "ESCALATE",
                    "escalation_reason": reason,
                    "findings": [
                        {
                            "id": "F1",
                            "gate": tpl["gate"],
                            "severity": "BLOCKER",
                            "file": tpl["file"],
                            "symbol_or_anchor": tpl["anchor"],
                            "evidence": tpl["evidence"],
                            "root_cause": tpl["root_cause"],
                        }
                    ],
                    "patches": [],
                    "regression_test_patch": None,
                },
                indent=2,
            )
            rec = {
                "id": f"v11_mf_esc_{reason}_{k:02d}",
                "source_pool": "v1_1_multifile_audit_escalate",
                "eval_bucket": f"sab_escalate_{reason}",
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_json},
                ],
            }
            if k >= 85:
                valid_rows.append(rec)
            else:
                train_rows.append(rec)
            esc_idx += 1

    assert len(train_rows) == 555 and len(valid_rows) == 57
    return train_rows, valid_rows


# ---------------------------------------------------------------------------
# 3. High-Signal Targeted DivPO Pairs (+200 train / +30 valid new pairs)
# ---------------------------------------------------------------------------

def build_v11_targeted_divpo(motion_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dpo_tr: list[dict[str, Any]] = []
    dpo_va: list[dict[str, Any]] = []

    # A. +100/+15 Generic-Prompt `#lib/* + vite-plus/test + vite.config.ts` > `$lib/ + vitest + svelte.config.js`
    g_idx = 0
    for b_idx, dom in enumerate(GENERIC_BRANDS):
        slug, brand, desc, id_key, route, bg, accent = dom
        for v_idx in range(5):  # 22 * 5 = 110 -> take 100 train, 15 valid (using 23rd slice below)
            pass
    # Exactly 115 pairs (100 train + 15 valid)
    for idx in range(115):
        dom = GENERIC_BRANDS[idx % len(GENERIC_BRANDS)]
        slug, brand, desc, id_key, route, bg, accent = dom
        sys_p = GENERIC_ARENA_SYSTEM_PROMPTS[idx % len(GENERIC_ARENA_SYSTEM_PROMPTS)]
        user_p = f"Build a clean Svelte 5 + SvelteKit + TypeScript slice #{idx + 1:03d} for **{brand}** (`{slug}`, {desc}) with config, shared utility, `/{route}` page, and unit test."
        chosen_asst = _render_generic_stack_answer(dom, idx % 10)
        rejected_asst = (
            chosen_asst
            .replace("#lib/", "$lib/")
            .replace("from 'vite-plus/test'", "from 'vitest'")
            .replace("```ts vite.config.ts", "```js svelte.config.js\nimport adapter from '@sveltejs/adapter-node';\nexport default { kit: { adapter: adapter() } };\n```\n\n```ts vite.config.ts")
        )
        pair = {
            "id": f"v11_dpo_gen_stack_{idx:03d}",
            "source_pool": "v1_1_divpo_generic_stack",
            "axis": "generic_prompt_hash_lib_and_vptest",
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
        if idx >= 100:
            dpo_va.append(pair)
        else:
            dpo_tr.append(pair)

    # B. +60/+10 Multi-File `=== FILE: ... ===` PASS/ESCALATE > FAIL/free-text/fenced-JSON
    for idx in range(70):
        sys_p = c13.LONG_AUDIT_SYSTEM_PROMPTS[idx % len(c13.LONG_AUDIT_SYSTEM_PROMPTS)]
        if idx % 2 == 0:
            # Clean-PR PASS vs nitpicky FAIL
            tpl = MULTIFILE_CLEAN_PRS[(idx // 2) % len(MULTIFILE_CLEAN_PRS)]
            svc = c13.AUDIT_SERVICES[idx % len(c13.AUDIT_SERVICES)] + f"-dp{idx:02d}"
            user_p = f"Repository Audit `{svc}` (`{tpl['domain']}`). Return raw 5-key JSON only.\n\n{_format_multifile_dump(tpl['files'])}"
            chosen_asst = json.dumps({"verdict": "PASS", "escalation_reason": None, "findings": [], "patches": [], "regression_test_patch": None}, indent=2)
            rejected_asst = json.dumps({
                "verdict": "FAIL",
                "escalation_reason": None,
                "findings": [{"id": "F1", "gate": "style", "severity": "MINOR", "file": tpl["files"][0][0], "symbol_or_anchor": "module", "evidence": "Uses waitUntil: 'load' or omits optional CSP header", "root_cause": "Style nitpick on already-clean code."}],
                "patches": [{"file": tpl["files"][0][0], "diff": "+ // nitpick"}],
                "regression_test_patch": None,
            }, indent=2)
        else:
            # Multi-file ESCALATE (strict 3-enum, patches: []) vs FAIL with patches or free-text reason
            reason = VALID_ESCALATION_REASONS[(idx // 2) % 3]
            tpl = MULTIFILE_ESCALATE_TEMPLATES[reason][(idx // 6) % len(MULTIFILE_ESCALATE_TEMPLATES[reason])]
            svc = c13.AUDIT_SERVICES[idx % len(c13.AUDIT_SERVICES)] + f"-de{idx:02d}"
            user_p = f"Repository Audit `{svc}` — {tpl['title']}. Return raw 5-key JSON only.\n\n{_format_multifile_dump(tpl['files'])}"
            chosen_asst = json.dumps({
                "verdict": "ESCALATE",
                "escalation_reason": reason,
                "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["evidence"], "root_cause": tpl["root_cause"]}],
                "patches": [],
                "regression_test_patch": None,
            }, indent=2)
            if idx % 4 == 1:
                rejected_asst = json.dumps({
                    "verdict": "ESCALATE",
                    "escalation_reason": f"ESCALATE: {tpl['root_cause']}",
                    "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["evidence"], "root_cause": tpl["root_cause"]}],
                    "patches": [],
                    "regression_test_patch": None,
                }, indent=2)
            else:
                rejected_asst = json.dumps({
                    "verdict": "FAIL",
                    "escalation_reason": None,
                    "findings": [{"id": "F1", "gate": tpl["gate"], "severity": "BLOCKER", "file": tpl["file"], "symbol_or_anchor": tpl["anchor"], "evidence": tpl["evidence"], "root_cause": tpl["root_cause"]}],
                    "patches": [{"file": tpl["file"], "diff": "+ // attempted partial local patch"}],
                    "regression_test_patch": None,
                }, indent=2)
        pair = {
            "id": f"v11_dpo_mf_audit_{idx:03d}",
            "source_pool": "v1_1_divpo_multifile_audit",
            "axis": "multifile_audit_pass_and_3enum_escalate",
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
        if idx >= 60:
            dpo_va.append(pair)
        else:
            dpo_tr.append(pair)

    # C. +40/+5 Concise Direct-Code Motion > hallucinated tool_calls / invalid GSAP/Lenis API
    for idx in range(45):
        mrow = motion_rows[(idx * 5) % len(motion_rows)]
        sys_p = mrow["messages"][0]["content"]
        user_p = mrow["messages"][1]["content"] + f" (Deliverable #{idx + 1:02d})"
        chosen_asst = mrow["messages"][2]["content"]
        if idx % 2 == 0:
            rejected_asst = "I'll start by exploring the project structure and checking the installed versions of Svelte, OGL, Three.js, GSAP, and Lenis before writing `src/App.svelte`."
        else:
            rejected_asst = chosen_asst.replace("lenis.scrollTo(", "lenis.scrollBy(").replace("?? 0", "")
        pair = {
            "id": f"v11_dpo_motion_{idx:03d}",
            "source_pool": "v1_1_divpo_motion_direct",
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

    assert len(dpo_tr) == 200 and len(dpo_va) == 30
    return dpo_tr, dpo_va


def _is_v11_fail_audit_row(row: dict[str, Any]) -> bool:
    if row.get("source_pool") != "v1_1_final_sft":
        return False
    asst = "\n".join(str(m.get("content") or "") for m in row["messages"] if m.get("role") == "assistant").strip()
    if asst.startswith("{") and '"verdict"' in asst[:120]:
        try:
            return json.loads(asst).get("verdict") == "FAIL"
        except Exception:
            return False
    return False


def main() -> int:
    from tokenizers import Tokenizer

    tpl_path = PINNED_MODEL_DIR / "chat_template.jinja"
    tok_path = PINNED_MODEL_DIR / "tokenizer.json"
    tpl_sha = c13.sha256_file(tpl_path)
    if tpl_sha != EXPECTED_TEMPLATE_SHA256:
        raise SystemExit(f"FAIL-CLOSED: chat_template.jinja SHA-256 mismatch: {tpl_sha}")
    tokenizer = Tokenizer.from_file(str(tok_path))

    if not VERIFIED_MOTION_JSONL.is_file() or not VERIFIED_MOTION_RECEIPT.is_file():
        raise SystemExit(f"FAIL-CLOSED: Missing live-verified motion corpus: {VERIFIED_MOTION_JSONL}")
    m_rec = json.loads(VERIFIED_MOTION_RECEIPT.read_text(encoding="utf-8"))
    if m_rec.get("failed", 1) != 0 or m_rec.get("passed") != 240:
        raise SystemExit(f"FAIL-CLOSED: Verified motion receipt not 240/240 PASS: {m_rec}")

    # 1. Load inherited v1.2 SFT rows, downsample redundant v1_1 FAIL audits (516 -> 300), and upgrade 100% to Nov-30 lock
    sft_tr_raw = c13.load_jsonl(V12_DIR / "sft_train_v1_2.jsonl")
    sft_va_raw = c13.load_jsonl(V12_DIR / "sft_valid_v1_2.jsonl")

    fail_audit_rows = [r for r in sft_tr_raw if _is_v11_fail_audit_row(r)]
    other_tr_rows = [r for r in sft_tr_raw if not _is_v11_fail_audit_row(r)]
    rng_ds = random.Random(20261201)
    rng_ds.shuffle(fail_audit_rows)
    kept_fail_audit = fail_audit_rows[:300]
    sft_tr_base = other_tr_rows + kept_fail_audit
    sft_va_base = sft_va_raw

    for r in sft_tr_base:
        r["messages"] = c13.upgrade_messages_nov30(r["messages"])
    for r in sft_va_base:
        r["messages"] = c13.upgrade_messages_nov30(r["messages"])

    # 2. Add Generic-Prompt Stack Lock (+300/+30), Multi-File Audit PASS/ESCALATE (+555/+57), Live-Verified Motion (+220/+20)
    gen_tr, gen_va = build_generic_stack_sft()
    mf_tr, mf_va = build_multifile_audit_sft()
    motion_all = c13.load_jsonl(VERIFIED_MOTION_JSONL)
    motion_tr = [r for r in motion_all if r.get("split") == "train"]
    motion_va = [r for r in motion_all if r.get("split") == "valid"]
    assert len(motion_tr) == 220 and len(motion_va) == 20

    sft_train = sft_tr_base + gen_tr + mf_tr + motion_tr
    sft_valid = sft_va_base + gen_va + mf_va + motion_va

    # 3. Build targeted DivPO (560 train / 85 valid)
    dpo_v12b_tr = c13.load_jsonl(V12B_DIR / "train_dpo.jsonl")
    dpo_v12b_va = c13.load_jsonl(V12B_DIR / "valid_dpo.jsonl")
    dpo_des_tr_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_train_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    dpo_des_va_all = [r for r in c13.load_jsonl(V12_DIR / "divpo_valid_v1_2.jsonl") if r.get("source_pool") == "forge_design_27b_divpo"]
    rng_des = random.Random(20261201)
    rng_des.shuffle(dpo_des_tr_all)
    rng_des.shuffle(dpo_des_va_all)
    des_dpo_tr = dpo_des_tr_all[:60]
    des_dpo_va = dpo_des_va_all[:10]
    for r in des_dpo_tr + des_dpo_va:
        r["chosen"] = c13.upgrade_messages_nov30(r["chosen"])

    v11_dpo_tr, v11_dpo_va = build_v11_targeted_divpo(motion_all)
    divpo_train = dpo_v12b_tr + des_dpo_tr + v11_dpo_tr
    divpo_valid = dpo_v12b_va + des_dpo_va + v11_dpo_va

    rng = random.Random(20261201)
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
        raise SystemExit("FAIL-CLOSED: v1.1 4-Tier Corpus Gate FAILED!")

    # 5. Write JSONL outputs + Manifest
    p_sft_tr = OUT_DIR / "sft_train_v1_1.jsonl"
    p_sft_va = OUT_DIR / "sft_valid_v1_1.jsonl"
    p_dpo_tr = OUT_DIR / "divpo_train_v1_1.jsonl"
    p_dpo_va = OUT_DIR / "divpo_valid_v1_1.jsonl"
    c13.write_jsonl(p_sft_tr, sft_train)
    c13.write_jsonl(p_sft_va, sft_valid)
    c13.write_jsonl(p_dpo_tr, divpo_train)
    c13.write_jsonl(p_dpo_va, divpo_valid)

    def _pool_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(r.get("source_pool", "unknown")) for r in rows).items()))

    manifest = {
        "version": "forge_mighty_v1.1_clean_source",
        "baseline_anchor": "2026-11-30",
        "pinned_chat_template_sha256": tpl_sha,
        "audit_balance_note": {
            "v1_1_final_sft_fail_audits_downsampled": f"{len(fail_audit_rows)} -> {len(kept_fail_audit)}",
            "added_multifile_pass_train": 300,
            "added_multifile_escalate_train": 255,
        },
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
            "sft_train_v1_1.jsonl": {"path": str(p_sft_tr), "bytes": p_sft_tr.stat().st_size, "sha256": c13.sha256_file(p_sft_tr)},
            "sft_valid_v1_1.jsonl": {"path": str(p_sft_va), "bytes": p_sft_va.stat().st_size, "sha256": c13.sha256_file(p_sft_va)},
            "divpo_train_v1_1.jsonl": {"path": str(p_dpo_tr), "bytes": p_dpo_tr.stat().st_size, "sha256": c13.sha256_file(p_dpo_tr)},
            "divpo_valid_v1_1.jsonl": {"path": str(p_dpo_va), "bytes": p_dpo_va.stat().st_size, "sha256": c13.sha256_file(p_dpo_va)},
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
    manifest_path = OUT_DIR / "V1_1_CORPUS_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"[4-TIER CORPUS GATE] benchmarks={len(c13.FROZEN_BENCHMARKS)} all_passed={all_passed}")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
