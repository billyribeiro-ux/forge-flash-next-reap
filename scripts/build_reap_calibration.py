#!/usr/bin/env python3
"""Build zero-leakage Contrastive REAP calibration pack for Forge-Flash-Next-REAP v1.

Outputs (under /Users/billyribeiro/forge-flash-next-reap/data/reap_calibration/):
  - target_calibration.jsonl      (1,200 sequences: 45% v1.1 SFT, 35% Design+Nov30 Spec, 20% General Anchor)
  - legacy_contrast_probes.jsonl  (200 authentic legacy/slop contrast probes)
  - CALIBRATION_MANIFEST.json     (stratum counts, exact Qwen3.8-Flash-Next token stats, SHA-256, 0-hit leakage receipt)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
OUT_DIR = ROOT / "data" / "reap_calibration"
TOKENIZER_PATH = ROOT / "data" / "tokenizer" / "tokenizer.json"

V11_SFT_PATH = Path("/Users/billyribeiro/forge-27b-v1/v1_1/data/merged_sft_v1_1_final/train.jsonl")
DESIGN_SFT_PATH = Path("/Users/billyribeiro/forge-design-27b/data/merged_sft/train.jsonl")
DESIGN_DIVPO_PATH = Path("/Users/billyribeiro/forge-design-27b/data/merged_divpo/train_dpo.jsonl")

FROZEN_BENCHMARKS = [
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

TARGET_V11_COUNT = 540      # 45%
TARGET_DESIGN_COUNT = 420   # 35% (400 from Design SFT + 20 Nov-30-2026 SvelteKit 3.4.1/TS 7.0.2/Vite+ exemplars)
TARGET_ANCHOR_COUNT = 240   # 20%
LEGACY_COUNT = 200
MAX_CAL_TOKENS = 4096
SEED = 20261130

LEGACY_MARKERS = (
    "tailwind", "className=", "bg-gradient-to-", "from-indigo-", "from-purple-",
    "useState(", "useEffect(", "react", "lucide-react", "lucide-svelte",
    "export let ", "$:", "on:click", "<slot", "svelte.config.js", "$lib/",
    "$app/stores", "$service-worker", "invalidateAll", "vitest",
    "rounded-2xl shadow-xl", "bg-slate-900", "text-indigo-", "shadcn",
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def word_shingles(text: str, n: int = 13) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(0, len(words) - n + 1, 3)}


def extract_content_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def render_qwen_chatml(messages: list[dict[str, Any]]) -> str:
    chunks = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = extract_content_str(m.get("content", ""))
        if not content and m.get("tool_calls"):
            content = json.dumps(m["tool_calls"], ensure_ascii=False)
        chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(chunks)


def first_user_prompt(messages: list[dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user":
            return extract_content_str(m.get("content", ""))
    return ""


def load_benchmark_index() -> tuple[set[str], set[str], dict[str, set[str]], int]:
    """Load all 15 frozen benchmarks for strict 3-tier zero-leakage filtering."""
    norm_prompts: set[str] = set()
    full_hashes: set[str] = set()
    shingle_map: dict[str, set[str]] = defaultdict(set)
    total_bench_rows = 0

    for bpath in FROZEN_BENCHMARKS:
        if not bpath.is_file():
            raise FileNotFoundError(f"Missing frozen benchmark: {bpath}")
        with bpath.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_bench_rows += 1
                row = json.loads(line)
                candidates = []
                for key in ("prompt", "brief", "instruction", "question", "task", "user_prompt"):
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        candidates.append(val)
                if isinstance(row.get("messages"), list):
                    up = first_user_prompt(row["messages"])
                    if up.strip():
                        candidates.append(up)
                    candidates.append(render_qwen_chatml(row["messages"]))
                for c in candidates:
                    nc = normalize_text(c)
                    if len(nc) >= 24:
                        norm_prompts.add(nc)
                        full_hashes.add(hashlib.sha256(nc.encode()).hexdigest())
                    for sh in word_shingles(c, n=13):
                        shingle_map[sh].add(bpath.name)

    return norm_prompts, full_hashes, shingle_map, total_bench_rows


def is_leaked(
    text: str,
    prompt: str,
    norm_prompts: set[str],
    full_hashes: set[str],
    shingle_map: dict[str, set[str]],
) -> str | None:
    np_str = normalize_text(prompt)
    nt_str = normalize_text(text)
    if np_str and np_str in norm_prompts:
        return "exact_prompt_match"
    if nt_str and hashlib.sha256(nt_str.encode()).hexdigest() in full_hashes:
        return "exact_full_hash_match"
    # Check 13-gram overlap on prompt (strict threshold: >= 2 shared 13-grams)
    p_shingles = word_shingles(prompt, n=13)
    hits = [sh for sh in p_shingles if sh in shingle_map]
    if len(hits) >= 2:
        return f"13gram_prompt_overlap({len(hits)})"
    return None


def stratified_sample(
    rows: list[dict[str, Any]],
    key_fn,
    target_n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(r)
    for b in buckets.values():
        rng.shuffle(b)

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    total_avail = sum(len(v) for v in buckets.values())
    if total_avail < target_n:
        raise RuntimeError(f"Insufficient rows: need {target_n}, have {total_avail}")

    # Proportional allocation with round-robin remainder
    quotas = {}
    for k in keys:
        q = max(1, int(round(target_n * len(buckets[k]) / total_avail)))
        quotas[k] = min(q, len(buckets[k]))
    for k in keys:
        take = quotas[k]
        selected.extend(buckets[k][:take])
        buckets[k] = buckets[k][take:]

    if len(selected) > target_n:
        rng.shuffle(selected)
        selected = selected[:target_n]
    elif len(selected) < target_n:
        rem = []
        for k in keys:
            rem.extend(buckets[k])
        rng.shuffle(rem)
        selected.extend(rem[: target_n - len(selected)])

    return selected


def build_nov30_2026_exemplars() -> list[dict[str, Any]]:
    """20 clean Nov 30, 2026 Svelte 5.59.2 / SvelteKit 3.4.1 / TS 7.0.2 / Vite+ 1.8.0 exemplars."""
    pairs = [
        (
            "Configure a greenfield SvelteKit 3.4.1 + Vite 8.4.0 + TypeScript 7.0.2 project without svelte.config.js.",
            "In SvelteKit 3.4.1, `svelte.config.js` is removed; configure SvelteKit directly inside `vite.config.ts`:\n\n"
            "```ts\nimport { defineConfig } from 'vite';\nimport { sveltekit } from '@sveltejs/kit/vite';\n\n"
            "export default defineConfig({\n  plugins: [\n    sveltekit({\n      compilerOptions: { experimental: { async: true } },\n"
            "      kit: {\n        experimental: { remoteFunctions: true },\n        csrf: { trustedOrigins: ['https://app.example.com'] }\n      }\n    })\n  ]\n});\n```\n"
            "Use `#lib/*` subpath imports in `package.json` (`\"#lib/*\": \"./src/lib/*\"`) and run `svelte-check --tsgo` with `erasableSyntaxOnly: true`."
        ),
        (
            "Write a Svelte 5.59.2 canvas WebGL lifecycle using {@attach} instead of use:action with guaranteed teardown.",
            "```svelte\n<script lang=\"ts\">\n  import type { Attachment } from 'svelte/attachments';\n\n"
            "  let { intensity = 1 }: { intensity?: number } = $props();\n\n"
            "  const mountCanvas: Attachment<HTMLCanvasElement> = (node) => {\n"
            "    const gl = node.getContext('webgl2', { antialias: true });\n"
            "    let raf = 0;\n"
            "    const loop = (t: number) => {\n"
            "      gl?.clearColor(0.04, 0.04, 0.05, 1);\n"
            "      gl?.clear(gl.COLOR_BUFFER_BIT);\n"
            "      raf = requestAnimationFrame(loop);\n"
            "    };\n"
            "    raf = requestAnimationFrame(loop);\n"
            "    return () => {\n"
            "      cancelAnimationFrame(raf);\n"
            "      gl?.getExtension('WEBGL_lose_context')?.loseContext();\n"
            "    };\n"
            "  };\n</script>\n\n<canvas {@attach mountCanvas}></canvas>\n```"
        ),
        (
            "Implement a SvelteKit 3.4.1 Remote Function (.remote.ts) with query, auth guard, and form validation.",
            "```ts\n// src/routes/projects/data.remote.ts\nimport { query, form, getRequestEvent } from '$app/server';\nimport { error } from '@sveltejs/kit';\n\n"
            "function requireUser() {\n  const { locals } = getRequestEvent();\n  if (!locals.user) error(401, 'Authentication required');\n  return locals.user;\n}\n\n"
            "export const listProjects = query(async () => {\n  const user = requireUser();\n  return await db.projects.findByOwner(user.id);\n});\n\n"
            "export const createProject = form(async (data) => {\n  const user = requireUser();\n  const title = String(data.get('title') ?? '').trim();\n"
            "  if (!title) error(400, 'Title required');\n  return await db.projects.create({ ownerId: user.id, title });\n});\n```"
        ),
        (
            "Show how to replace $app/stores and invalidateAll in SvelteKit 3.4.1.",
            "```svelte\n<script lang=\"ts\">\n  import { page, navigating } from '$app/state';\n  import { refreshAll } from '$app/navigation';\n\n"
            "  let pathname = $derived(page.url.pathname);\n  let isBusy = $derived(Boolean(navigating.to));\n\n"
            "  async function reloadData() {\n    await refreshAll();\n  }\n</script>\n\n"
            "<button type=\"button\" onclick={reloadData} disabled={isBusy}>\n  Refresh {pathname}\n</button>\n```"
        ),
        (
            "Demonstrate native await in a Svelte 5.59.2 component wrapped in <svelte:boundary> with hydratable SSR data.",
            "```svelte\n<script lang=\"ts\">\n  import { hydratable } from 'svelte';\n  import { fetchCatalog } from '#lib/api.ts';\n\n"
            "  const items = await hydratable('catalog-v1', () => fetchCatalog());\n</script>\n\n"
            "<svelte:boundary onerror={(err) => console.error(err)}>\n  <ul>\n    {#each items as item (item.id)}\n      <li>{item.name}</li>\n    {/each}\n  </ul>\n"
            "  {#snippet pending()}<p>Loading catalog...</p>{/snippet}\n"
            "  {#snippet failed(_err, reset)}<button type=\"button\" onclick={reset}>Retry</button>{/snippet}\n</svelte:boundary>\n```"
        ),
        (
            "Write a Vite+ 1.8.0 test suite using vite-plus/test (zero vitest imports) for an OKLCH contrast utility.",
            "```ts\nimport { describe, it, expect } from 'vite-plus/test';\nimport { parseOklch, clampChroma } from '#lib/color.ts';\n\n"
            "describe('OKLCH color utilities', () => {\n  it('clamps out-of-gamut chroma cleanly', () => {\n"
            "    const c = parseOklch('oklch(0.68 0.42 250)');\n    expect(clampChroma(c).c).toBeLessThanOrEqual(0.32);\n  });\n});\n```"
        ),
        (
            "Write a SvelteKit 3.4.1 hooks.server.ts using @sveltejs/kit/hooks with strict CSP and Response.json.",
            "```ts\nimport type { Handle } from '@sveltejs/kit/hooks';\nimport { sequence } from '@sveltejs/kit/hooks';\n\n"
            "const securityHeaders: Handle = async ({ event, resolve }) => {\n  const response = await resolve(event);\n"
            "  response.headers.set('X-Content-Type-Options', 'nosniff');\n  response.headers.set('Referrer-Policy', 'strict-origin-when-cross-origin');\n"
            "  return response;\n};\n\nexport const handle = sequence(securityHeaders);\n```"
        ),
        (
            "Implement a SvelteKit 3.4.1 JSON API +server.ts route without deprecated json() helper.",
            "```ts\nimport type { RequestHandler } from './$types';\n\n"
            "export const GET: RequestHandler = async ({ url }) => {\n  const q = url.searchParams.get('q') ?? '';\n"
            "  return Response.json({ query: q, ok: true }, { status: 200 });\n};\n```"
        ),
        (
            "Create a SvelteKit 3.4.1 param matcher using @sveltejs/kit/params.",
            "```ts\nimport { defineParams } from '@sveltejs/kit/params';\n\n"
            "export const match = defineParams((param) => /^[a-z0-9-]{3,48}$/.test(param));\n```"
        ),
        (
            "Render XSS-safe JSON-LD structured data in Svelte 5 <svelte:head> with canonical URL.",
            "```svelte\n<script lang=\"ts\">\n  import { page } from '$app/state';\n  const ld = JSON.stringify({ '@context': 'https://schema.org', '@type': 'WebSite', url: page.url.href }).replace(/</g, '\\\\u003c');\n</script>\n\n"
            "<svelte:head>\n  <link rel=\"canonical\" href={page.url.href} />\n  {@html `<script type=\"application/ld+json\">${ld}</script>`}\n</svelte:head>\n```"
        ),
        (
            "Use Svelte 5.59.2 fork() for speculative route preloading on pointer intent.",
            "```ts\nimport { fork } from 'svelte';\n\nexport function preloadRoute(applyState: () => void) {\n"
            "  const pending = fork(() => { applyState(); });\n  return { commit: () => pending.commit(), cancel: () => pending.discard() };\n}\n```"
        ),
        (
            "Implement a SvelteKit 3.4.1 module service worker importing from $app/service-worker.",
            "```ts\nimport { build, files, version } from '$app/service-worker';\n\n"
            "const CACHE = `app-cache-${version}`;\nconst ASSETS = [...build, ...files];\n\n"
            "self.addEventListener('install', (event) => {\n  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)));\n});\n```"
        ),
        (
            "Build a pure Native Modern CSS OKLCH surface system with @layer, color-mix(), and container queries (zero Tailwind).",
            "```css\n@layer tokens, base, components;\n@layer tokens {\n  :root {\n    --surface-0: oklch(0.14 0.01 260);\n"
            "    --ink-0: oklch(0.95 0.008 95);\n    --accent: oklch(0.72 0.16 42);\n    --border-subtle: color-mix(in oklch, var(--ink-0) 14%, transparent);\n  }\n}\n"
            "@layer components {\n  .panel { container-type: inline-size; background: var(--surface-0); color: var(--ink-0); border: 1px solid var(--border-subtle); }\n"
            "  @container (min-width: 42rem) { .panel { display: grid; grid-template-columns: 1.2fr 1fr; gap: 1.5rem; } }\n}\n```"
        ),
        (
            "Write a TypeScript 7.0.2 erasableSyntaxOnly-compliant state machine without enums or parameter properties.",
            "```ts\nexport const Phase = { Idle: 'idle', Running: 'running', Done: 'done' } as const;\n"
            "export type Phase = (typeof Phase)[keyof typeof Phase];\n\n"
            "export class Runner {\n  phase: Phase;\n  constructor(initial: Phase = Phase.Idle) {\n    this.phase = initial;\n  }\n}\n```"
        ),
        (
            "Configure package.json scripts for Vite+ 1.8.0, svelte-check --tsgo, and oxlint --deny-warnings.",
            "```json\n{\n  \"type\": \"module\",\n  \"imports\": { \"#lib\": \"./src/lib/index.ts\", \"#lib/*\": \"./src/lib/*\" },\n"
            "  \"scripts\": {\n    \"dev\": \"vp dev\",\n    \"build\": \"vp build\",\n    \"test\": \"vp test\",\n"
            "    \"check\": \"svelte-check --tsgo --tsconfig ./tsconfig.json --threshold warning\",\n"
            "    \"lint\": \"oxlint --deny-warnings src\"\n  }\n}\n```"
        ),
        (
            "Use $effect.pending() in Svelte 5.59.2 to display subtle stale-while-revalidate status during async transitions.",
            "```svelte\n<script lang=\"ts\">\n  let { queryText }: { queryText: string } = $props();\n  let refreshing = $derived($effect.pending() > 0);\n</script>\n\n"
            "<div aria-busy={refreshing} data-refreshing={refreshing}>\n  <span>Query: {queryText}</span>\n</div>\n```"
        ),
        (
            "Implement SvelteKit 3.4.1 onNavigate with View Transitions API and reduced-motion guard.",
            "```svelte\n<script lang=\"ts\">\n  import { onNavigate } from '$app/navigation';\n\n"
            "  onNavigate((navigation) => {\n    if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return;\n"
            "    return new Promise((resolve) => {\n      document.startViewTransition(async () => {\n        resolve();\n        await navigation.complete;\n      });\n    });\n  });\n</script>\n```"
        ),
        (
            "Use Svelte 5.59.2 snippet props and event callback props instead of <slot> and createEventDispatcher.",
            "```svelte\n<script lang=\"ts\">\n  import type { Snippet } from 'svelte';\n"
            "  let { header, children, onselect }: { header: Snippet; children: Snippet; onselect: (id: string) => void } = $props();\n</script>\n\n"
            "<section>\n  <header>{@render header()}</header>\n  <div>{@render children()}</div>\n  <button type=\"button\" onclick={() => onselect('primary')}>Select</button>\n</section>\n```"
        ),
        (
            "Audit LCP, CLS, and computed styles via Playwright newCDPSession without hallucinated CDP fields.",
            "```ts\nconst cdp = await page.context().newCDPSession(page);\nconst { root } = await cdp.send('DOM.getDocument', { depth: 2 });\n"
            "const { computedStyle } = await cdp.send('CSS.getComputedStyleForNode', { nodeId: root.nodeId });\n"
            "const fontFamily = computedStyle.find((p) => p.name === 'font-family')?.value ?? '';\n"
            "const { metrics } = await cdp.send('Performance.getMetrics');\n```"
        ),
        (
            "Build a SvelteKit 3.4.1 +server.ts dynamic sitemap.xml endpoint with strict caching headers.",
            "```ts\nimport type { RequestHandler } from './$types';\n\n"
            "export const GET: RequestHandler = async ({ url }) => {\n  const origin = url.origin;\n"
            "  const body = `<?xml version=\"1.0\" encoding=\"UTF-8\"?><urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\"><url><loc>${origin}/</loc></url></urlset>`;\n"
            "  return new Response(body, { headers: { 'content-type': 'application/xml; charset=utf-8', 'cache-control': 'public, max-age=3600' } });\n};\n```"
        ),
    ]
    out = []
    for i, (u, a) in enumerate(pairs):
        out.append({
            "id": f"nov30_spec_exemplar_{i:02d}",
            "stratum": "design_nov30_spec",
            "source": "SVELTE5_SVELTEKIT3_NOV30_2026_SPEC.md",
            "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
        })
    return out


def build_general_anchor_synthetics(count_needed: int) -> list[dict[str, Any]]:
    """Deterministic general reasoning / math / systems / algorithms anchor sequences."""
    templates = [
        ("Prove that for any connected undirected graph G=(V,E) with |E|=|V|-1, G is acyclic.",
         "Suppose G has a cycle. Removing any edge on that cycle preserves connectivity while reducing |E| to |V|-2. However, any connected graph on |V| vertices requires at least |V|-1 edges (by induction on |V|), contradiction. Hence G is acyclic and is a tree."),
        ("Explain the difference between linearizability and serializability in distributed storage.",
         "Serializability is a multi-object, multi-operation transaction isolation property ensuring execution is equivalent to some serial order of transactions. Linearizability is a single-object real-time recency guarantee ensuring each operation appears to take effect atomically between its invocation and response. Strict serializability combines both."),
        ("Derive the time complexity of building a binary heap in-place using Floyd's bottom-up heapify.",
         "At height h, there are at most ceil(n / 2^(h+1)) nodes and each sift-down takes O(h) work. Summing h / 2^(h+1) from h=0 to log2(n) converges to 1, giving O(n) total work rather than O(n log n)."),
        ("Explain why IEEE-754 floating-point addition is not associative and give a concrete counterexample.",
         "Rounding after each operation discards low-order bits. With float32, (1e20 + -1e20) + 1.0 = 1.0, whereas 1e20 + (-1e20 + 1.0) = 1e20 + -1e20 = 0.0 because 1.0 is below the ULP of 1e20."),
        ("How does Kahan compensated summation reduce numerical drift?",
         "It maintains a running compensation term `c` capturing low-order rounding error from each addition: `y = x - c; t = sum + y; c = (t - sum) - y; sum = t;`, bounding error to O(eps) independent of N."),
        ("Contrast B+ trees and LSM trees for write-heavy time-series workloads.",
         "B+ trees perform in-place random page updates with predictable point-read latency but higher write amplification. LSM trees convert random writes into sequential memtable flushes and sorted runs, trading higher read/compaction amplification for superior write throughput."),
        ("Why does TCP congestion control use AIMD (Additive Increase, Multiplicative Decrease)?",
         "Chiu and Jain proved AIMD converges to both efficiency and fairness across competing flows sharing a bottleneck link, whereas AIAD or MIMD fail to converge to equal share."),
        ("Explain cache-oblivious matrix transposition and why it achieves optimal I/O complexity.",
         "Recursively dividing the larger dimension in half until submatrices fit in cache automatically adapts to every level of the memory hierarchy without knowing cache size M or line size B, achieving O(N^2 / B) cache misses."),
        ("Prove the pigeonhole bound for collision-free hashing and state the birthday paradox threshold.",
         "With m buckets, any n > m items force a collision by pigeonhole. Under uniform random hashing, the 50% collision probability occurs around n ≈ sqrt(2 m ln 2) ≈ 1.177 * sqrt(m)."),
        ("What is the difference between L1 and L2 regularization on feature sparsity?",
         "The L1 ball has sharp corners on the coordinate axes where level sets of the loss function tend to intersect first, driving weights to exact zero. The L2 ball is smooth and shrinks weights proportionally without inducing exact sparsity."),
        ("Explain why Walsh-Hadamard rotation improves low-bit weight quantization.",
         "An orthogonal Walsh-Hadamard transform spreads outlier activation/weight channels evenly across all coordinates in O(d log d) time, converting heavy-tailed distributions into near-Gaussian ones with much lower quantization clipping error."),
        ("Compare lock-free ring buffers (SPSC) vs mutex-guarded queues under high contention.",
         "An SPSC ring buffer using acquire/release atomics on separate cache-line-padded head/tail indices avoids kernel futex transitions and lock convoying, achieving deterministic sub-50ns handoff latency."),
    ]
    out = []
    for i in range(count_needed):
        u, a = templates[i % len(templates)]
        suffix = f" (Variant #{i + 1}: analyze edge cases and invariant boundaries.)" if i >= len(templates) else ""
        out.append({
            "id": f"general_anchor_synth_{i:03d}",
            "stratum": "general_reasoning_anchor",
            "source": "general_reasoning_anchor",
            "messages": [
                {"role": "user", "content": u + suffix},
                {"role": "assistant", "content": a},
            ],
        })
    return out


def build_legacy_synthetic_probes(count_needed: int) -> list[dict[str, Any]]:
    """Authentic legacy-syntax & generic SaaS slop probes for Contrastive REAP."""
    probes = [
        ("Build a SaaS hero card in React with Tailwind and Lucide icons.",
         "```tsx\nimport React, { useState, useEffect } from 'react';\nimport { Sparkles, ArrowRight } from 'lucide-react';\n\n"
         "export default function HeroCard() {\n  const [count, setCount] = useState(0);\n  useEffect(() => { console.log(count); }, [count]);\n"
         "  return (\n    <div className=\"min-h-screen bg-gradient-to-br from-indigo-950 via-slate-900 to-purple-950 flex items-center justify-center p-8\">\n"
         "      <div className=\"rounded-2xl bg-slate-900/80 border border-indigo-500/30 shadow-2xl p-8 max-w-lg text-center\">\n"
         "        <Sparkles className=\"w-8 h-8 text-indigo-400 mx-auto mb-4\" />\n"
         "        <h1 className=\"text-4xl font-bold bg-gradient-to-r from-indigo-400 to-purple-400 bg-clip-text text-transparent\">Supercharge Your Workflow</h1>\n"
         "        <button onClick={() => setCount(c => c + 1)} className=\"mt-6 px-6 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold\">Get Started <ArrowRight className=\"inline w-4 h-4\" /></button>\n"
         "      </div>\n    </div>\n  );\n}\n```"),
        ("Write a Svelte 4 component using export let, reactive $: statements, on:click, and <slot>.",
         "```svelte\n<script>\n  import { createEventDispatcher } from 'svelte';\n  import { page } from '$app/stores';\n  import { invalidateAll } from '$app/navigation';\n  import { formatDate } from '$lib/utils';\n\n"
         "  export let title = 'Dashboard';\n  export let items = [];\n  const dispatch = createEventDispatcher();\n"
         "  $: total = items.length;\n  $: currentPath = $page.url.pathname;\n</script>\n\n"
         "<div class=\"p-6 bg-white rounded-xl shadow-md\">\n  <h2>{title} ({total}) - {currentPath}</h2>\n"
         "  <slot name=\"header\" />\n  <slot />\n  <button on:click={() => { dispatch('refresh'); invalidateAll(); }}>Reload</button>\n</div>\n```"),
        ("Create a legacy svelte.config.js and vitest config for SvelteKit.",
         "```js\n// svelte.config.js\nimport adapter from '@sveltejs/adapter-auto';\nimport { vitePreprocess } from '@sveltejs/vite-plugin-svelte';\n\n"
         "export default {\n  preprocess: vitePreprocess(),\n  kit: { adapter: adapter() }\n};\n```\n"
         "```ts\n// src/lib/math.test.ts\nimport { describe, it, expect, vi } from 'vitest';\nimport { add } from '$lib/math';\n"
         "describe('add', () => { it('sums', () => expect(add(1, 2)).toBe(3)); });\n```"),
        ("Build a generic Tailwind pricing grid with purple glow cards and shadcn button classes.",
         "```jsx\nimport { Check } from 'lucide-react';\nexport function Pricing() {\n  return (\n"
         "    <section className=\"py-24 bg-slate-950 text-white\">\n      <div className=\"max-w-6xl mx-auto grid grid-cols-1 md:grid-cols-3 gap-8 px-4\">\n"
         "        {['Starter', 'Pro', 'Enterprise'].map((tier) => (\n"
         "          <div key={tier} className=\"rounded-2xl border border-purple-500/20 bg-gradient-to-b from-slate-900 to-slate-950 p-8 shadow-xl hover:scale-105 transition\">\n"
         "            <h3 className=\"text-xl font-semibold text-indigo-300\">{tier}</h3>\n"
         "            <p className=\"text-4xl font-bold mt-4\">$29<span className=\"text-sm text-slate-400\">/mo</span></p>\n"
         "            <ul className=\"mt-6 space-y-3 text-slate-300\"><li className=\"flex gap-2\"><Check className=\"w-5 h-5 text-indigo-400\" /> Unlimited AI</li></ul>\n"
         "          </div>\n        ))}\n      </div>\n    </section>\n  );\n}\n```"),
        ("Write a legacy SvelteKit service worker using $service-worker and json() helper.",
         "```ts\nimport { build, files, version } from '$service-worker';\nimport { json } from '@sveltejs/kit';\n"
         "import { base, assets } from '$app/paths';\n\nexport function GET() { return json({ base, assets, version, count: build.length + files.length }); }\n```"),
        ("Build a React Redux + Tailwind dashboard sidebar with className utility soup.",
         "```tsx\nimport React, { useState, useCallback, useMemo } from 'react';\nimport { Home, Settings, Users, BarChart3 } from 'lucide-react';\n\n"
         "export const Sidebar: React.FC = () => {\n  const [active, setActive] = useState('home');\n"
         "  const items = useMemo(() => [{ id: 'home', icon: Home }, { id: 'users', icon: Users }, { id: 'analytics', icon: BarChart3 }, { id: 'settings', icon: Settings }], []);\n"
         "  const handleSelect = useCallback((id: string) => setActive(id), []);\n"
         "  return <aside className=\"w-64 h-screen bg-gray-900 border-r border-gray-800 flex flex-col p-4 space-y-2\">{items.map(i => <button key={i.id} onClick={() => handleSelect(i.id)} className=\"flex items-center gap-3 px-4 py-2.5 rounded-lg text-sm font-medium text-gray-300 hover:bg-indigo-600 hover:text-white transition-all\">{i.id}</button>)}</aside>;\n};\n```"),
    ]
    out = []
    for i in range(count_needed):
        u, a = probes[i % len(probes)]
        out.append({
            "id": f"legacy_synth_probe_{i:03d}",
            "stratum": "legacy_contrast_synthetic",
            "source": "synthetic_legacy_slop",
            "messages": [
                {"role": "user", "content": u if i < len(probes) else f"{u} (Case {i + 1})"},
                {"role": "assistant", "content": a},
            ],
        })
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))

    print("Loading 15 frozen benchmarks for 3-tier leakage audit...")
    norm_prompts, full_hashes, shingle_map, total_bench_rows = load_benchmark_index()
    print(f"Indexed {len(FROZEN_BENCHMARKS)} benchmarks ({total_bench_rows} rows, {len(norm_prompts)} normalized prompts, {len(shingle_map)} 13-grams).")

    # 1. Load v1.1 SFT (split into domain vs restraint/anchor)
    v11_domain_pool = []
    v11_anchor_pool = []
    v11_dropped_leak = 0
    with V11_SFT_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            msgs = r.get("messages") or []
            text = render_qwen_chatml(msgs)
            prompt = first_user_prompt(msgs)
            if is_leaked(text, prompt, norm_prompts, full_hashes, shingle_map):
                v11_dropped_leak += 1
                continue
            pillar = str(r.get("pillar") or r.get("track") or r.get("source_lane") or "unknown")
            rec = {
                "id": f"v11_{r.get('id', len(v11_domain_pool))}",
                "stratum": "v11_sft_domain",
                "sub_stratum": pillar,
                "source": "forge-27b-v1/v1_1/merged_sft_v1_1_final/train.jsonl",
                "messages": msgs,
            }
            if pillar in ("restraint_anchors", "lane8_principal_craft_sec_ops") or "reason" in pillar.lower():
                rec_anchor = dict(rec, stratum="general_reasoning_anchor")
                v11_anchor_pool.append(rec_anchor)
            else:
                v11_domain_pool.append(rec)

    selected_v11 = stratified_sample(v11_domain_pool, lambda x: x["sub_stratum"], TARGET_V11_COUNT, rng)

    # 2. Load Forge-Design-27B SFT (400 stratified + 20 Nov-30-2026 exemplars = 420)
    design_pool = []
    design_dropped_leak = 0
    with DESIGN_SFT_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            msgs = r.get("messages") or []
            text = render_qwen_chatml(msgs)
            prompt = first_user_prompt(msgs)
            if is_leaked(text, prompt, norm_prompts, full_hashes, shingle_map):
                design_dropped_leak += 1
                continue
            lane = str(r.get("lane") or r.get("category") or "unknown")
            design_pool.append({
                "id": f"design_{r.get('id', len(design_pool))}",
                "stratum": "design_sft",
                "sub_stratum": lane,
                "source": "forge-design-27b/data/merged_sft/train.jsonl",
                "messages": msgs,
            })

    nov30_exemplars = build_nov30_2026_exemplars()
    selected_design = stratified_sample(design_pool, lambda x: x["sub_stratum"], TARGET_DESIGN_COUNT - len(nov30_exemplars), rng)
    selected_design.extend(nov30_exemplars)

    # 3. General reasoning / instruction anchor (240 sequences)
    rng.shuffle(v11_anchor_pool)
    take_real_anchor = min(180, len(v11_anchor_pool))
    selected_anchor = v11_anchor_pool[:take_real_anchor]
    selected_anchor.extend(build_general_anchor_synthetics(TARGET_ANCHOR_COUNT - len(selected_anchor)))

    target_rows = selected_v11 + selected_design + selected_anchor
    assert len(target_rows) == 1200, f"Expected 1200 target rows, got {len(target_rows)}"
    rng.shuffle(target_rows)

    # 4. Legacy / Slop contrast probes (200 sequences)
    legacy_real_pool = []
    legacy_dropped_leak = 0
    with DESIGN_DIVPO_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            p_msgs = r.get("prompt_messages") or []
            rej_msgs = r.get("rejected_messages") or []
            msgs = p_msgs + rej_msgs
            if not msgs:
                continue
            text = render_qwen_chatml(msgs)
            prompt = first_user_prompt(msgs)
            if is_leaked(text, prompt, norm_prompts, full_hashes, shingle_map):
                legacy_dropped_leak += 1
                continue
            text_l = text.lower()
            marker_hits = sum(1 for m in LEGACY_MARKERS if m.lower() in text_l)
            legacy_real_pool.append((
                marker_hits,
                {
                    "id": f"legacy_divpo_rej_{r.get('id', len(legacy_real_pool))}",
                    "stratum": "legacy_contrast_divpo_rejected",
                    "sub_stratum": str(r.get("axis") or r.get("lane") or "rejected"),
                    "source": "forge-design-27b/data/merged_divpo/train_dpo.jsonl#rejected",
                    "legacy_marker_hits": marker_hits,
                    "messages": msgs,
                },
            ))

    # Prefer authentic rejected rows with highest legacy/slop marker density + 40 targeted syntax probes
    legacy_real_pool.sort(key=lambda x: (-x[0], x[1]["id"]))
    take_real_legacy = min(160, len(legacy_real_pool))
    legacy_rows = [x[1] for x in legacy_real_pool[:take_real_legacy]]
    legacy_rows.extend(build_legacy_synthetic_probes(LEGACY_COUNT - len(legacy_rows)))
    assert len(legacy_rows) == LEGACY_COUNT
    rng.shuffle(legacy_rows)

    # 5. Exact Qwen3.8-Flash-Next tokenization, final zero-leakage assertion & write
    def finalize_and_write(rows: list[dict[str, Any]], out_path: Path) -> dict[str, Any]:
        token_counts = []
        stratum_counts = Counter()
        leak_hits = 0
        with out_path.open("w", encoding="utf-8") as wf:
            for row in rows:
                text = render_qwen_chatml(row["messages"])
                prompt = first_user_prompt(row["messages"])
                leak_reason = is_leaked(text, prompt, norm_prompts, full_hashes, shingle_map)
                if leak_reason is not None:
                    leak_hits += 1
                    raise AssertionError(f"LEAKAGE DETECTED in {row['id']}: {leak_reason}")
                ids = tok.encode(text).ids
                if len(ids) > MAX_CAL_TOKENS:
                    ids = ids[:MAX_CAL_TOKENS]
                token_counts.append(len(ids))
                stratum_counts[row["stratum"]] += 1
                out_rec = {
                    "id": row["id"],
                    "stratum": row["stratum"],
                    "sub_stratum": row.get("sub_stratum", row["stratum"]),
                    "source": row["source"],
                    "token_count": len(ids),
                    "truncated_at_4096": len(ids) == MAX_CAL_TOKENS,
                    "text": text,
                }
                wf.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
        sorted_tc = sorted(token_counts)
        return {
            "path": str(out_path),
            "rows": len(rows),
            "sha256": sha256_file(out_path),
            "stratum_counts": dict(stratum_counts),
            "leakage_hits": leak_hits,
            "token_stats": {
                "total_tokens": sum(token_counts),
                "min": sorted_tc[0],
                "median": int(statistics.median(sorted_tc)),
                "p95": sorted_tc[int(0.95 * (len(sorted_tc) - 1))],
                "max": sorted_tc[-1],
                "mean": round(statistics.mean(sorted_tc), 1),
            },
        }

    target_meta = finalize_and_write(target_rows, OUT_DIR / "target_calibration.jsonl")
    legacy_meta = finalize_and_write(legacy_rows, OUT_DIR / "legacy_contrast_probes.jsonl")

    manifest = {
        "schema_version": "forge-flash-next-reap-cal-v1",
        "tokenizer_repo": "Qwen/Qwen3.8-Flash-Next",
        "tokenizer_revision": "812d96e10a0dd82b69d749e68693698cf6c36daa",
        "tokenizer_vocab_size": tok.get_vocab_size(),
        "seed": SEED,
        "max_cal_tokens": MAX_CAL_TOKENS,
        "frozen_benchmarks_checked": [str(p) for p in FROZEN_BENCHMARKS],
        "frozen_benchmarks_count": len(FROZEN_BENCHMARKS),
        "frozen_benchmark_rows_indexed": total_bench_rows,
        "filtered_out_during_build": {
            "v11_sft": v11_dropped_leak,
            "design_sft": design_dropped_leak,
            "design_divpo_rejected": legacy_dropped_leak,
        },
        "total_leakage_hits": target_meta["leakage_hits"] + legacy_meta["leakage_hits"],
        "target_calibration": target_meta,
        "legacy_contrast_probes": legacy_meta,
    }
    manifest_path = OUT_DIR / "CALIBRATION_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    assert manifest["total_leakage_hits"] == 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
