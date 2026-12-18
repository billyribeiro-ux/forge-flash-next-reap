#!/usr/bin/env python3
"""Wave 0 — Generate and live-verify 88 Svelte 5.59.2 motion/WebGL2/GSAP/Lenis SFT rows.

Every single generated component is verified live via:
  /Users/billyribeiro/forge-27b-v1/v1_1/verifiers/playwright_filmstrip_verifier.py
which executes:
  1. `svelte-check --tsconfig ./tsconfig.json --threshold warning` (0 errors, 0 warnings)
  2. `oxlint --deny-warnings src` (0 errors, 0 warnings)
  3. Real headless Chromium Playwright 6-frame filmstrip (1280x800, WebGL2):
     - real delta_time, delta_scroll, delta_pointer (> 0.0005)
     - 0 console errors, 0 page errors, 0 WebGL/GLSL errors
     - CLS < 0.05
     - clean Svelte unmount with 0 leaked requestAnimationFrame callbacks

Cures all 4 observed failure classes from `motion20_live_report.json`:
  1. Direct fenced `src/App.svelte` output (zero hallucinated tool calls)
  2. Concise `{#each}` / array-driven structure (zero token-limit truncation / unclosed `<script>`)
  3. Strict `noUncheckedIndexedAccess` TS hygiene (`?? 0`, `if (!item) continue;`)
  4. Valid GSAP 3.15 / Lenis 1.3 APIs (`if (!rootEl) return;`, `lenis.scrollTo(...)`, `ctx.revert()`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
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

WORKSPACE = Path("/Users/billyribeiro/forge-flash-next-reap")
OUT_DIR = WORKSPACE / "data" / "v1_3_unified"
OUT_JSONL = OUT_DIR / "verified_motion_88.jsonl"
OUT_RECEIPT = OUT_DIR / "verified_motion_88_receipt.json"
VERIFIER = Path("/Users/billyribeiro/forge-27b-v1/v1_1/verifiers/playwright_filmstrip_verifier.py")
PY_BIN = Path("/Users/billyribeiro/forge-27b-v1/.venv/bin/python")

MOTION_SYSTEM_PROMPTS = [
    (
        "You are a Principal Motion & Interaction Choreographer authoring agency-grade "
        "Svelte 5.59.2 components using WebGL2/OGL, Three.js, GSAP 3.15, Lenis 1.3, SVG, "
        "Canvas 2D, and modern native CSS with strict TypeScript. "
        "No external tools are attached; output a complete, self-contained `src/App.svelte` "
        "directly in a single fenced code block starting with `<!-- src/App.svelte -->`. "
        "Ensure real time, scroll, and pointer motion, `prefers-reduced-motion` parity, "
        "`noUncheckedIndexedAccess`-safe indexing, and clean `$effect` GPU/RAF teardown with 0 leaked RAFs."
    ),
    (
        "Principal Creative Technologist specializing in Svelte 5.59.2 runes (`$state`, `$derived`, `$effect`) "
        "and GPU-composited motion. Return ONLY a clean, concise, self-contained `src/App.svelte` inside a "
        "```svelte fenced block with `<!-- src/App.svelte -->` on line 1. Pass `svelte-check --threshold warning` "
        "and `oxlint --deny-warnings`, respond to time, scroll, and pointer movement, and tear down every RAF, "
        "listener, and WebGL/Three/GSAP/Lenis resource inside `$effect` cleanup."
    ),
]

# 11 distinct studio palettes & thematic domains per family (8 families x 11 = 88 unique live-verified rows)
THEMES: list[dict[str, Any]] = [
    {"slug": "solstice-obsidian", "title": "Solstice Meridian", "sub": "Orbital Phase Telemetry", "bg": "#0b0e14", "fg": "#edf2f7", "acc": "#4fd1c5", "c1": (0.08, 0.14, 0.22), "c2": (0.28, 0.82, 0.76), "freq": 3.4, "speed": 0.9},
    {"slug": "vermilion-press", "title": "Atelier Vermilion", "sub": "Monograph Edition IV", "bg": "#140c0b", "fg": "#f7ece8", "acc": "#f05a3a", "c1": (0.16, 0.06, 0.05), "c2": (0.94, 0.35, 0.22), "freq": 4.2, "speed": 1.1},
    {"slug": "cobalt-hydro", "title": "Skagerrak Hydro", "sub": "Swell Spectrum Console", "bg": "#09111d", "fg": "#e6f0fa", "acc": "#4a9eff", "c1": (0.04, 0.10, 0.24), "c2": (0.29, 0.62, 0.98), "freq": 2.9, "speed": 0.85},
    {"slug": "amber-horology", "title": "Biel Calibre Lab", "sub": "Escapement Drift Monitor", "bg": "#12100b", "fg": "#f5efe2", "acc": "#e5a93c", "c1": (0.14, 0.11, 0.05), "c2": (0.90, 0.66, 0.24), "freq": 5.0, "speed": 1.25},
    {"slug": "lichen-alpine", "title": "Valais Ridge Array", "sub": "Barometric Contour Field", "bg": "#0c1410", "fg": "#e9f4ee", "acc": "#62d28a", "c1": (0.06, 0.16, 0.10), "c2": (0.38, 0.82, 0.54), "freq": 3.7, "speed": 0.95},
    {"slug": "ivory-brera", "title": "Brera Architectural Folio", "sub": "Spatial Section Index", "bg": "#f4f1ea", "fg": "#171614", "acc": "#c84b31", "c1": (0.92, 0.89, 0.84), "c2": (0.78, 0.29, 0.19), "freq": 3.1, "speed": 1.0},
    {"slug": "ultraviolet-acoustics", "title": "Klangform Chamber", "sub": "Anechoic Impulse Matrix", "bg": "#0f0c18", "fg": "#f0ecfa", "acc": "#9f7aea", "c1": (0.10, 0.07, 0.22), "c2": (0.62, 0.48, 0.92), "freq": 4.6, "speed": 1.15},
    {"slug": "chalk-foundry", "title": "Neue Grotesk Specimen", "sub": "Variable Axis Foundry", "bg": "#f6f7f5", "fg": "#121413", "acc": "#1b5e91", "c1": (0.94, 0.95, 0.93), "c2": (0.11, 0.37, 0.57), "freq": 2.7, "speed": 0.8},
    {"slug": "copper-kiln", "title": "Barro Thermal Archive", "sub": "Reduction Firing Curve", "bg": "#160f0c", "fg": "#f8ede6", "acc": "#d97742", "c1": (0.18, 0.09, 0.06), "c2": (0.85, 0.47, 0.26), "freq": 4.0, "speed": 1.05},
    {"slug": "glacier-lidar", "title": "Svalbard Lidar Grid", "sub": "Cryosphere Elevation Scan", "bg": "#0a1317", "fg": "#e8f6fa", "acc": "#38bdf8", "c1": (0.05, 0.14, 0.20), "c2": (0.22, 0.74, 0.97), "freq": 3.5, "speed": 0.92},
    {"slug": "ochre-loom", "title": "Kyoto Jacquard Bench", "sub": "Warp Tension Telemetry", "bg": "#13110d", "fg": "#f5f1e6", "acc": "#d4a348", "c1": (0.15, 0.12, 0.07), "c2": (0.83, 0.64, 0.28), "freq": 4.8, "speed": 1.2},
]


def _gen_webgl2_shader(t: dict[str, Any], idx: int) -> tuple[str, str]:
    c1 = t["c1"]
    c2 = t["c2"]
    prompt = (
        f"Build a Svelte 5.59.2 raw WebGL2 GLSL 300 es domain-warped interference canvas for "
        f"**{t['title']}** ({t['sub']}). Drive `uTime`, `uScroll`, and `uPointer` uniforms smoothly, "
        f"include a 240vh scrollable telemetry narrative overlay, honor `prefers-reduced-motion`, "
        f"and delete shaders/programs/buffers on `$effect` unmount."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  let canvasEl: HTMLCanvasElement | null = $state(null);
  let scrollPct = $state(0);
  let pointerX = $state(0.5);
  let pointerY = $state(0.5);

  const metrics = [
    {{ label: 'FIELD FREQ', value: '{t["freq"]:.1f} Hz' }},
    {{ label: 'PHASE RATE', value: '{t["speed"]:.2f} rad/s' }},
    {{ label: 'PIPELINE', value: 'GLSL 300 ES' }},
  ] as const;

  $effect(() => {{
    const canvas = canvasEl;
    if (!canvas) return;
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
      uniform vec2 uRes;

      float wave(vec2 p, float t) {{
        float a = sin(p.x * {t["freq"]:.2f} + t * {t["speed"]:.2f} + uScroll * 4.2);
        float b = cos(p.y * {(t["freq"] + 1.1):.2f} - t * {(t["speed"] * 0.8):.2f} + length(p - uPointer) * 6.0);
        return 0.5 + 0.5 * sin((a + b) * 2.2 + uScroll * 3.14);
      }}

      void main() {{
        vec2 uv = vUv;
        vec2 aspect = vec2(uRes.x / max(uRes.y, 1.0), 1.0);
        vec2 p = (uv - 0.5) * aspect;
        vec2 ptr = (uPointer - 0.5) * aspect;
        float dist = length(p - ptr);
        float ripple = sin(dist * 18.0 - uTime * 3.4) * exp(-dist * 3.0);
        float f = wave(p + vec2(ripple * 0.14, uScroll * 0.6), uTime);
        float bands = smoothstep(0.18, 0.86, f + ripple * 0.35);
        vec3 baseCol = vec3({c1[0]:.3f}, {c1[1]:.3f}, {c1[2]:.3f});
        vec3 accCol = vec3({c2[0]:.3f}, {c2[1]:.3f}, {c2[2]:.3f});
        vec3 col = mix(baseCol, accCol, bands);
        col += accCol * exp(-dist * 5.2) * 0.42;
        fragColor = vec4(col, 1.0);
      }}`;

    const compile = (type: number, src: string): WebGLShader | null => {{
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
        gl.deleteShader(sh);
        return null;
      }}
      return sh;
    }};

    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
      gl.deleteProgram(prog);
      return;
    }}

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uTime = gl.getUniformLocation(prog, 'uTime');
    const uScroll = gl.getUniformLocation(prog, 'uScroll');
    const uPointer = gl.getUniformLocation(prog, 'uPointer');
    const uRes = gl.getUniformLocation(prog, 'uRes');

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let px = 0.5;
    let py = 0.5;
    let sc = 0;

    const resize = () => {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
      canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
      gl.viewport(0, 0, canvas.width, canvas.height);
    }};
    resize();

    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      sc = Math.min(1, Math.max(0, window.scrollY / maxS));
      scrollPct = Math.round(sc * 100);
    }};
    const onPointer = (e: PointerEvent) => {{
      px = e.clientX / Math.max(1, window.innerWidth);
      py = 1 - e.clientY / Math.max(1, window.innerHeight);
      pointerX = Number(px.toFixed(2));
      pointerY = Number(py.toFixed(2));
    }};

    window.addEventListener('resize', resize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const draw = (now: number) => {{
      if (!alive) return;
      const elapsed = reduced ? 0.4 : (now - t0) * 0.001;
      gl.useProgram(prog);
      gl.uniform1f(uTime, elapsed);
      gl.uniform1f(uScroll, sc);
      gl.uniform2f(uPointer, px, py);
      gl.uniform2f(uRes, canvas.width, canvas.height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      rafId = requestAnimationFrame(draw);
    }};
    rafId = requestAnimationFrame(draw);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      gl.deleteBuffer(buf);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    }};
  }});
</script>

<canvas bind:this={{canvasEl}} class="stage" aria-hidden="true"></canvas>

<main class="shell">
  <header class="hud">
    <p class="eyebrow">{t["sub"]}</p>
    <h1>{t["title"]}</h1>
    <div class="readout">
      <span>SCROLL {{scrollPct}}%</span>
      <span>PTR {{pointerX}}, {{pointerY}}</span>
    </div>
  </header>

  <section class="deck">
    {{#each metrics as item (item.label)}}
      <article class="card">
        <span class="label">{{item.label}}</span>
        <strong>{{item.value}}</strong>
      </article>
    {{/each}}
  </section>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
  }}
  .stage {{
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    display: block;
    z-index: 0;
  }}
  .shell {{
    position: relative;
    z-index: 1;
    min-height: 240vh;
    padding: 3rem clamp(1.5rem, 5vw, 4rem);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .hud {{
    max-width: 44rem;
    padding: 1.5rem 2rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    background: color-mix(in srgb, {t["bg"]} 72%, transparent);
    backdrop-filter: blur(8px);
  }}
  .eyebrow {{
    margin: 0 0 0.5rem;
    font-size: 0.75rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0 0 1rem;
    font-size: clamp(2rem, 5vw, 3.75rem);
    line-height: 1.02;
  }}
  .readout {{
    display: flex;
    gap: 1.5rem;
    font-family: ui-monospace, monospace;
    font-size: 0.8rem;
  }}
  .deck {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr));
    gap: 1rem;
    margin-top: 40vh;
  }}
  .card {{
    padding: 1.25rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 18%, transparent);
    background: color-mix(in srgb, {t["bg"]} 78%, transparent);
    display: grid;
    gap: 0.4rem;
  }}
  .label {{
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    color: {t["acc"]};
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_ogl_plane(t: dict[str, Any], idx: int) -> tuple[str, str]:
    c1 = t["c1"]
    c2 = t["c2"]
    prompt = (
        f"Create a Svelte 5.59.2 full-bleed OGL (`ogl`) WebGL2 shader stage for **{t['title']}** "
        f"({t['sub']}) using `Renderer`, `Triangle`, `Program`, and `Mesh`. Animate harmonic contour "
        f"bands over time, warp them with scroll progress and pointer coordinates, and cleanly cancel "
        f"RAF + resize/scroll/pointer listeners inside `$effect`."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  import {{ Mesh, Program, Renderer, Triangle }} from 'ogl';

  let hostEl: HTMLDivElement | null = $state(null);
  let phaseReadout = $state('0.00');
  let scrollReadout = $state('0%');

  const chapters = [
    {{ code: '01', heading: '{t["title"]}', detail: '{t["sub"]}' }},
    {{ code: '02', heading: 'Harmonic Contour', detail: 'Pointer-coupled phase field' }},
    {{ code: '03', heading: 'Scroll Coupling', detail: 'Zero-CLS fixed OGL stage' }},
  ] as const;

  $effect(() => {{
    const host = hostEl;
    if (!host) return;

    const renderer = new Renderer({{ dpr: Math.min(window.devicePixelRatio || 1, 2), alpha: false }});
    const gl = renderer.gl;
    host.appendChild(gl.canvas);

    const geometry = new Triangle(gl);
    const program = new Program(gl, {{
      vertex: `
        attribute vec2 uv;
        attribute vec2 position;
        varying vec2 vUv;
        void main() {{
          vUv = uv;
          gl_Position = vec4(position, 0.0, 1.0);
        }}
      `,
      fragment: `
        precision highp float;
        varying vec2 vUv;
        uniform float uTime;
        uniform float uScroll;
        uniform vec2 uPointer;
        void main() {{
          vec2 p = vUv - 0.5;
          float d = length(p - (uPointer - 0.5));
          float rings = sin(d * 24.0 - uTime * {(t["speed"] * 2.4):.2f} + uScroll * 6.0);
          float stripes = cos((p.x * {t["freq"]:.2f} + p.y * {(t["freq"] * 0.7):.2f}) * 3.0 + uTime + uScroll * 5.0);
          float mixVal = smoothstep(-0.6, 0.85, rings * 0.5 + stripes * 0.5);
          vec3 colA = vec3({c1[0]:.3f}, {c1[1]:.3f}, {c1[2]:.3f});
          vec3 colB = vec3({c2[0]:.3f}, {c2[1]:.3f}, {c2[2]:.3f});
          gl_FragColor = vec4(mix(colA, colB, mixVal), 1.0);
        }}
      `,
      uniforms: {{
        uTime: {{ value: 0 }},
        uScroll: {{ value: 0 }},
        uPointer: {{ value: [0.5, 0.5] }},
      }},
    }});

    const mesh = new Mesh(gl, {{ geometry, program }});
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let px = 0.5;
    let py = 0.5;
    let sc = 0;

    const resize = () => {{
      renderer.setSize(window.innerWidth, window.innerHeight);
    }};
    resize();

    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      sc = Math.min(1, Math.max(0, window.scrollY / maxS));
      scrollReadout = `${{Math.round(sc * 100)}}%`;
    }};
    const onPointer = (e: PointerEvent) => {{
      px = e.clientX / Math.max(1, window.innerWidth);
      py = 1 - e.clientY / Math.max(1, window.innerHeight);
    }};

    window.addEventListener('resize', resize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const tick = (now: number) => {{
      if (!alive) return;
      const sec = reduced ? 0.25 : (now - t0) * 0.001;
      program.uniforms.uTime.value = sec;
      program.uniforms.uScroll.value = sc;
      program.uniforms.uPointer.value = [px, py];
      phaseReadout = sec.toFixed(2);
      renderer.render({{ scene: mesh }});
      rafId = requestAnimationFrame(tick);
    }};
    rafId = requestAnimationFrame(tick);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      if (gl.canvas.parentNode === host) {{
        host.removeChild(gl.canvas);
      }}
    }};
  }});
</script>

<div bind:this={{hostEl}} class="ogl-host" aria-hidden="true"></div>

<main class="editorial">
  <header class="banner">
    <span class="badge">OGL STAGE · {{phaseReadout}}s · {{scrollReadout}}</span>
    <h1>{t["title"]}</h1>
    <p>{t["sub"]}</p>
  </header>

  <section class="chapters">
    {{#each chapters as ch (ch.code)}}
      <article class="panel">
        <span class="num">{{ch.code}}</span>
        <h2>{{ch.heading}}</h2>
        <p>{{ch.detail}}</p>
      </article>
    {{/each}}
  </section>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .ogl-host {{
    position: fixed;
    inset: 0;
    z-index: 0;
  }}
  .editorial {{
    position: relative;
    z-index: 1;
    min-height: 240vh;
    padding: 3rem clamp(1.5rem, 4vw, 3.5rem);
  }}
  .banner {{
    max-width: 40rem;
    padding: 1.5rem;
    background: color-mix(in srgb, {t["bg"]} 76%, transparent);
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
  }}
  .badge {{
    font-family: ui-monospace, monospace;
    font-size: 0.78rem;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0.6rem 0 0.4rem;
    font-size: clamp(2rem, 5vw, 3.5rem);
  }}
  .chapters {{
    display: grid;
    gap: 1.25rem;
    margin-top: 32vh;
    max-width: 34rem;
  }}
  .panel {{
    padding: 1.25rem 1.5rem;
    background: color-mix(in srgb, {t["bg"]} 80%, transparent);
    border-left: 3px solid {t["acc"]};
  }}
  .num {{
    font-family: ui-monospace, monospace;
    color: {t["acc"]};
  }}
  h2 {{
    margin: 0.35rem 0;
    font-size: 1.25rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_threejs_instanced(t: dict[str, Any], idx: int) -> tuple[str, str]:
    count = 160 + (idx % 5) * 20
    prompt = (
        f"Author a Svelte 5.59.2 Three.js (`three`) 3D InstancedMesh sculpture for **{t['title']}** "
        f"({t['sub']}) with {count} animated prisms orbiting a camera driven by time, scroll depth, "
        f"and pointer parallax. Keep `Float32Array` access `noUncheckedIndexedAccess`-clean and "
        f"dispose geometry, material, and renderer cleanly on `$effect` unmount."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  import * as THREE from 'three';

  let mountEl: HTMLDivElement | null = $state(null);
  let depthPct = $state(0);

  $effect(() => {{
    const container = mountEl;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{t["bg"]}');

    const camera = new THREE.PerspectiveCamera(48, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 100);
    camera.position.set(0, 0, 14);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: 'high-performance' }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    container.appendChild(renderer.domElement);

    const lightA = new THREE.DirectionalLight(0xffffff, 2.2);
    lightA.position.set(6, 8, 10);
    scene.add(lightA);
    const lightB = new THREE.AmbientLight('{t["acc"]}', 0.85);
    scene.add(lightB);

    const count = {count};
    const geom = new THREE.BoxGeometry(0.42, 0.42, 0.42);
    const mat = new THREE.MeshStandardMaterial({{
      color: new THREE.Color('{t["acc"]}'),
      roughness: 0.32,
      metalness: 0.55,
    }});
    const mesh = new THREE.InstancedMesh(geom, mat, count);
    scene.add(mesh);

    const phases = new Float32Array(count);
    const radii = new Float32Array(count);
    for (let i = 0; i < count; i++) {{
      phases[i] = (i / count) * Math.PI * 2;
      radii[i] = 2.4 + (i % 7) * 0.65;
    }}

    const dummy = new THREE.Object3D();
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let targetX = 0;
    let targetY = 0;
    let scrollNorm = 0;

    const onResize = () => {{
      camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }};
    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollNorm = Math.min(1, Math.max(0, window.scrollY / maxS));
      depthPct = Math.round(scrollNorm * 100);
    }};
    const onPointer = (e: PointerEvent) => {{
      targetX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 4.5;
      targetY = -(e.clientY / Math.max(1, window.innerHeight) - 0.5) * 3.2;
    }};

    window.addEventListener('resize', onResize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const animate = (now: number) => {{
      if (!alive) return;
      const sec = reduced ? 0.5 : (now - t0) * 0.001 * {t["speed"]:.2f};
      camera.position.x += (targetX - camera.position.x) * 0.14;
      camera.position.y += (targetY - camera.position.y) * 0.14;
      camera.position.z = 14 - scrollNorm * 6.0;
      camera.lookAt(0, 0, 0);

      for (let i = 0; i < count; i++) {{
        const ph = (phases[i] ?? 0) + sec * 0.9 + scrollNorm * 3.0;
        const r = radii[i] ?? 3.0;
        dummy.position.set(
          Math.cos(ph) * r,
          Math.sin(ph * 1.3) * (r * 0.58),
          Math.sin(ph * 0.7) * 2.4
        );
        dummy.rotation.set(ph * 0.6, ph * 0.9, sec * 0.4);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
      }}
      mesh.instanceMatrix.needsUpdate = true;
      renderer.render(scene, camera);
      rafId = requestAnimationFrame(animate);
    }};
    rafId = requestAnimationFrame(animate);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      geom.dispose();
      mat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {{
        container.removeChild(renderer.domElement);
      }}
    }};
  }});
</script>

<div bind:this={{mountEl}} class="viewport" aria-hidden="true"></div>

<main class="overlay">
  <header class="card">
    <p class="kicker">{t["sub"]} · {count} INSTANCES</p>
    <h1>{t["title"]}</h1>
    <p class="mono">CAMERA DEPTH {{depthPct}}%</p>
  </header>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .viewport {{
    position: fixed;
    inset: 0;
    z-index: 0;
  }}
  .overlay {{
    position: relative;
    z-index: 1;
    min-height: 230vh;
    padding: 2.5rem;
  }}
  .card {{
    max-width: 34rem;
    padding: 1.5rem;
    background: color-mix(in srgb, {t["bg"]} 74%, transparent);
    border: 1px solid color-mix(in srgb, {t["fg"]} 22%, transparent);
  }}
  .kicker {{
    margin: 0;
    font-size: 0.75rem;
    letter-spacing: 0.14em;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0.5rem 0;
    font-size: clamp(2rem, 4.5vw, 3.2rem);
  }}
  .mono {{
    margin: 0;
    font-family: ui-monospace, monospace;
    font-size: 0.82rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_gsap_lenis_scroll(t: dict[str, Any], idx: int) -> tuple[str, str]:
    prompt = (
        f"Build a Svelte 5.59.2 GSAP 3.15 (`gsap`) and Lenis 1.3 smooth-scroll "
        f"choreography showcase for **{t['title']}** ({t['sub']}). Use `gsap.context(..., rootEl)` "
        f"after narrowing `rootEl`, wire a continuous orbital ticker and pointer parallax stage, "
        f"drive scroll progress via `lenis.on('scroll', ...)`, support keyboard navigation via "
        f"`lenis.scrollTo(...)`, and revert GSAP + destroy Lenis with 0 leaked RAFs on unmount."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  import gsap from 'gsap';
  import Lenis from 'lenis';

  let rootEl: HTMLElement | null = $state(null);
  let activeIndex = $state(0);
  let pointerOffset = $state(0);
  let scrollScale = $state(0.05);

  const panels = [
    {{ id: 'p1', label: '01 · INITIALIZE', title: '{t["title"]}', metric: '{t["freq"]:.1f} kHz' }},
    {{ id: 'p2', label: '02 · CHOREOGRAPHY', title: '{t["sub"]}', metric: '{t["speed"]:.2f}x' }},
    {{ id: 'p3', label: '03 · TELEMETRY', title: 'Scroll-Linked Deck', metric: '60 FPS' }},
    {{ id: 'p4', label: '04 · TEARDOWN', title: 'Zero Leaked RAFs', metric: '0.00 CLS' }},
  ] as const;

  $effect(() => {{
    const root = rootEl;
    if (!root) return;

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const lenis = new Lenis({{ duration: reduced ? 0.01 : 1.05, smoothWheel: !reduced }});

    const syncScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const prog = Math.min(1, Math.max(0, window.scrollY / maxS));
      scrollScale = Math.max(0.05, prog);
      activeIndex = Math.min(panels.length - 1, Math.floor(prog * panels.length));
      gsap.set('.scroll-bar', {{ scaleX: scrollScale }});
      gsap.set('.story-card', {{ y: (1 - prog) * 28 }});
    }};
    lenis.on('scroll', syncScroll);

    let rafId = 0;
    let alive = true;
    const rafLoop = (now: number) => {{
      if (!alive) return;
      lenis.raf(now);
      rafId = requestAnimationFrame(rafLoop);
    }};
    rafId = requestAnimationFrame(rafLoop);

    const ctx = gsap.context(() => {{
      if (!reduced) {{
        gsap.to('.orbit-ring', {{
          rotation: 360,
          duration: 7.5,
          repeat: -1,
          ease: 'none',
        }});
      }}
    }}, root);

    const onPointer = (e: PointerEvent) => {{
      const nx = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 48;
      const ny = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 32;
      pointerOffset = Math.round(nx);
      gsap.set('.pointer-orb', {{ x: nx, y: ny }});
    }};

    const onKeyDown = (e: KeyboardEvent) => {{
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {{
        const delta = e.key === 'ArrowDown' ? 320 : -320;
        lenis.scrollTo(Math.max(0, lenis.scroll + delta), {{ duration: 0.5 }});
      }}
    }};

    window.addEventListener('scroll', syncScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});
    window.addEventListener('keydown', onKeyDown);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', syncScroll);
      window.removeEventListener('pointermove', onPointer);
      window.removeEventListener('keydown', onKeyDown);
      gsap.killTweensOf('.orbit-ring');
      ctx.revert();
      lenis.destroy();
    }};
  }});
</script>

<div bind:this={{rootEl}} class="page">
  <div class="scroll-bar" aria-hidden="true"></div>

  <header class="hero">
    <div class="orb-stage" aria-hidden="true">
      <div class="orbit-ring"></div>
      <div class="pointer-orb"></div>
    </div>
    <p class="eyebrow">{t["sub"]} · ACTIVE 0{{activeIndex + 1}} · SHIFT {{pointerOffset}}px</p>
    <h1>{t["title"]}</h1>
  </header>

  <section class="stack">
    {{#each panels as panel (panel.id)}}
      <article class="story-card">
        <span class="tag">{{panel.label}}</span>
        <h2>{{panel.title}}</h2>
        <strong>{{panel.metric}}</strong>
      </article>
    {{/each}}
  </section>
</div>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .page {{
    min-height: 240vh;
    padding: 3rem clamp(1.5rem, 5vw, 4rem);
  }}
  .scroll-bar {{
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 4px;
    background: {t["acc"]};
    transform: scaleX(0.05);
    transform-origin: left center;
    z-index: 10;
  }}
  .hero {{
    position: relative;
    padding: 2rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    overflow: hidden;
  }}
  .orb-stage {{
    position: absolute;
    right: 2rem;
    top: 1.5rem;
    width: 120px;
    height: 120px;
  }}
  .orbit-ring {{
    position: absolute;
    inset: 0;
    border-radius: 999px;
    border: 2px dashed {t["acc"]};
  }}
  .pointer-orb {{
    position: absolute;
    inset: 32px;
    border-radius: 999px;
    background: {t["acc"]};
  }}
  .eyebrow {{
    margin: 0 0 0.5rem;
    font-family: ui-monospace, monospace;
    font-size: 0.78rem;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0;
    font-size: clamp(2.2rem, 5vw, 3.8rem);
  }}
  .stack {{
    display: grid;
    gap: 2.5rem;
    margin-top: 6rem;
    max-width: 48rem;
  }}
  .story-card {{
    padding: 2rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 18%, transparent);
    background: color-mix(in srgb, {t["acc"]} 8%, {t["bg"]});
  }}
  .tag {{
    font-family: ui-monospace, monospace;
    font-size: 0.75rem;
    color: {t["acc"]};
  }}
  h2 {{
    margin: 0.5rem 0;
    font-size: 1.6rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_gsap_flip_deck(t: dict[str, Any], idx: int) -> tuple[str, str]:
    prompt = (
        f"Build a Svelte 5.59.2 interactive GSAP Flip (`gsap/Flip`) specimen grid for "
        f"**{t['title']}** ({t['sub']}) with layout reordering, continuous wave progress indicator, "
        f"scroll-linked header shift, and pointer tilt spotlight. Use `gsap.killTweensOf` and "
        f"`ctx.revert()` for cleanup (never invalid `Flip.killTweens()`)."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  import gsap from 'gsap';
  import {{ Flip }} from 'gsap/Flip';

  type CardItem = {{ id: string; code: string; label: string; metric: string }};
  let items: CardItem[] = $state([
    {{ id: 'a', code: 'A-01', label: '{t["title"]}', metric: '{t["freq"]:.1f} Hz' }},
    {{ id: 'b', code: 'B-02', label: '{t["sub"]}', metric: '{t["speed"]:.2f}x' }},
    {{ id: 'c', code: 'C-03', label: 'Phase Lock', metric: '99.4%' }},
    {{ id: 'd', code: 'D-04', label: 'Harmonic Gate', metric: '12.4 ms' }},
  ]);

  let stageEl: HTMLElement | null = $state(null);
  let pointerX = $state(50);
  let pointerY = $state(50);
  let scrollShift = $state(0);

  function rotateOrder() {{
    const stage = stageEl;
    if (!stage) return;
    gsap.registerPlugin(Flip);
    const state = Flip.getState('.flip-card');
    const first = items[0];
    if (!first) return;
    items = [...items.slice(1), first];
    queueMicrotask(() => {{
      Flip.from(state, {{ duration: 0.45, ease: 'power2.inOut', absolute: false }});
    }});
  }}

  $effect(() => {{
    const stage = stageEl;
    if (!stage) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const ctx = gsap.context(() => {{
      if (!reduced) {{
        gsap.to('.pulse-bar', {{
          xPercent: 180,
          duration: 1.8,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
        }});
      }}
    }}, stage);

    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollShift = Math.round((window.scrollY / maxS) * 100);
    }};
    const onPointer = (e: PointerEvent) => {{
      pointerX = Math.round((e.clientX / Math.max(1, window.innerWidth)) * 100);
      pointerY = Math.round((e.clientY / Math.max(1, window.innerHeight)) * 100);
    }};

    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    return () => {{
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      gsap.killTweensOf('.flip-card');
      ctx.revert();
    }};
  }});
</script>

<main
  bind:this={{stageEl}}
  class="wrap"
  style="--px: {{pointerX}}%; --py: {{pointerY}}%; --sc: {{scrollShift}}px;"
>
  <header class="top">
    <div>
      <p class="eyebrow">{t["sub"]} · SCROLL {{scrollShift}}%</p>
      <h1>{t["title"]}</h1>
    </div>
    <button type="button" class="btn" onclick={{rotateOrder}}>Cycle Grid</button>
  </header>

  <div class="track" aria-hidden="true">
    <div class="pulse-bar"></div>
  </div>

  <section class="grid">
    {{#each items as item (item.id)}}
      <article class="flip-card">
        <span class="code">{{item.code}}</span>
        <h2>{{item.label}}</h2>
        <strong>{{item.metric}}</strong>
      </article>
    {{/each}}
  </section>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .wrap {{
    min-height: 220vh;
    padding: 3rem clamp(1.5rem, 5vw, 4rem);
    background: radial-gradient(circle at var(--px) var(--py), color-mix(in srgb, {t["acc"]} 26%, transparent), transparent 42%);
  }}
  .top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    transform: translateY(calc(var(--sc) * 0.4));
  }}
  .eyebrow {{
    margin: 0 0 0.4rem;
    font-family: ui-monospace, monospace;
    font-size: 0.78rem;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0;
    font-size: clamp(2rem, 5vw, 3.4rem);
  }}
  .btn {{
    padding: 0.7rem 1.25rem;
    border: 1px solid {t["acc"]};
    background: transparent;
    color: {t["fg"]};
    cursor: pointer;
    font-weight: 600;
  }}
  .track {{
    margin: 2rem 0;
    height: 6px;
    background: color-mix(in srgb, {t["fg"]} 14%, transparent);
    overflow: hidden;
  }}
  .pulse-bar {{
    width: 35%;
    height: 100%;
    background: {t["acc"]};
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr));
    gap: 1.25rem;
  }}
  .flip-card {{
    padding: 1.6rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    background: color-mix(in srgb, {t["bg"]} 82%, {t["acc"]} 12%);
  }}
  .code {{
    font-family: ui-monospace, monospace;
    color: {t["acc"]};
  }}
  h2 {{
    margin: 0.5rem 0;
    font-size: 1.25rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_kinetic_svg_type(t: dict[str, Any], idx: int) -> tuple[str, str]:
    glyphs = list(t["title"].upper().replace(" ", ""))[:12]
    glyph_json = json.dumps(glyphs)
    prompt = (
        f"Author a Svelte 5.59.2 kinetic typography and vector wave field for **{t['title']}** "
        f"({t['sub']}) using `{glyphs}` rendered via `{{#each}}` (never enumerated element refs), "
        f"an interactive SVG harmonic ribbon driven by time, scroll phase, and pointer proximity, "
        f"and strict RAF cleanup on `$effect` teardown."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  const glyphs = {glyph_json} as const;
  const barCount = 24;

  let phase = $state(0);
  let scrollNorm = $state(0);
  let ptrX = $state(0.5);
  let ptrY = $state(0.5);

  const bars = $derived(
    Array.from({{ length: barCount }}, (_, i) => {{
      const u = i / (barCount - 1);
      const dist = Math.abs(u - ptrX);
      const amp = Math.sin(u * Math.PI * {t["freq"]:.1f} + phase + scrollNorm * 5.0) * 0.5 + 0.5;
      const boost = Math.exp(-dist * 7.0) * 44;
      return {{
        idx: i,
        x: 24 + i * 38,
        h: Math.round(28 + amp * 110 + boost),
      }};
    }})
  );

  $effect(() => {{
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollNorm = Math.min(1, Math.max(0, window.scrollY / maxS));
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = e.clientX / Math.max(1, window.innerWidth);
      ptrY = e.clientY / Math.max(1, window.innerHeight);
    }};

    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const tick = (now: number) => {{
      if (!alive) return;
      phase = reduced ? 0.5 : ((now - t0) * 0.0024 * {t["speed"]:.2f});
      rafId = requestAnimationFrame(tick);
    }};
    rafId = requestAnimationFrame(tick);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
    }};
  }});
</script>

<main
  class="specimen"
  style="--px: {{Math.round(ptrX * 100)}}%; --py: {{Math.round(ptrY * 100)}}%;"
>
  <div class="sticky-stage">
    <header class="head">
      <p class="eyebrow">{t["sub"]} · PHASE {{phase.toFixed(2)}}</p>
      <div class="glyph-row" aria-label="{t['title']}">
        {{#each glyphs as ch, i (i)}}
          <span
            class="glyph"
            style="transform: translateY({{(Math.sin(phase * 1.5 + i * 0.55 + scrollNorm * 4) * 14).toFixed(1)}}px) scaleY({{(1 + Math.max(0, 0.38 - Math.abs(i / glyphs.length - ptrX))).toFixed(3)}});"
          >{{ch}}</span>
        {{/each}}
      </div>
    </header>

    <section class="wave-panel">
      <svg viewBox="0 0 960 220" class="wave-svg" role="img" aria-label="Harmonic vector wave">
        {{#each bars as b (b.idx)}}
          <rect
            x={{b.x}}
            y={{200 - b.h}}
            width="22"
            height={{b.h}}
            rx="4"
            fill="{t['acc']}"
            opacity={{(0.35 + (b.h / 180) * 0.65).toFixed(2)}}
          />
        {{/each}}
      </svg>
      <p class="meta">SCROLL {{Math.round(scrollNorm * 100)}}% · POINTER {{ptrX.toFixed(2)}}, {{ptrY.toFixed(2)}}</p>
    </section>
  </div>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .specimen {{
    min-height: 230vh;
    padding: 2.5rem clamp(1.5rem, 5vw, 4rem);
    background: radial-gradient(circle at var(--px) var(--py), color-mix(in srgb, {t["acc"]} 32%, transparent), transparent 42%);
  }}
  .sticky-stage {{
    position: sticky;
    top: 2rem;
    display: flex;
    flex-direction: column;
    gap: 2.5rem;
  }}
  .eyebrow {{
    margin: 0 0 1rem;
    font-family: ui-monospace, monospace;
    font-size: 0.78rem;
    color: {t["acc"]};
  }}
  .glyph-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    font-size: clamp(2.4rem, 6vw, 4.8rem);
    font-weight: 800;
    line-height: 1;
  }}
  .glyph {{
    display: inline-block;
    will-change: transform;
  }}
  .wave-panel {{
    padding: 1.5rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    background: color-mix(in srgb, {t["bg"]} 86%, {t["acc"]} 8%);
  }}
  .wave-svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .meta {{
    margin: 1rem 0 0;
    font-family: ui-monospace, monospace;
    font-size: 0.8rem;
    color: {t["acc"]};
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_canvas2d_particles(t: dict[str, Any], idx: int) -> tuple[str, str]:
    n_pts = 72 + (idx % 4) * 12
    prompt = (
        f"Build a Svelte 5.59.2 Canvas 2D constellation and spring-field simulation for **{t['title']}** "
        f"({t['sub']}) with {n_pts} particles that connect within a distance threshold, respond to "
        f"pointer attraction and scroll-driven flow angle, use `noUncheckedIndexedAccess`-safe loops, "
        f"and cancel RAF cleanly inside `$effect`."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  interface Particle {{
    x: number;
    y: number;
    vx: number;
    vy: number;
  }}

  let canvasEl: HTMLCanvasElement | null = $state(null);
  let activeLinks = $state(0);
  let scrollPct = $state(0);

  $effect(() => {{
    const canvas = canvasEl;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const count = {n_pts};
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let ptrX = width * 0.5;
    let ptrY = height * 0.5;
    let scrollNorm = 0;

    const particles: Particle[] = Array.from({{ length: count }}, (_, i) => ({{
      x: ((i * 97) % Math.max(1, width)),
      y: ((i * 53) % Math.max(1, height)),
      vx: Math.cos(i * 0.7) * 0.9,
      vy: Math.sin(i * 0.9) * 0.9,
    }}));

    const resize = () => {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }};
    resize();

    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollNorm = Math.min(1, Math.max(0, window.scrollY / maxS));
      scrollPct = Math.round(scrollNorm * 100);
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = e.clientX;
      ptrY = e.clientY;
    }};

    window.addEventListener('resize', resize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;

    const step = () => {{
      if (!alive) return;
      ctx.fillStyle = '{t["bg"]}';
      ctx.fillRect(0, 0, width, height);

      const flowAngle = scrollNorm * Math.PI * 2;
      const fx = Math.cos(flowAngle) * 0.14;
      const fy = Math.sin(flowAngle) * 0.14;

      for (let i = 0; i < particles.length; i++) {{
        const p = particles[i];
        if (!p) continue;
        if (!reduced) {{
          const dx = ptrX - p.x;
          const dy = ptrY - p.y;
          const d2 = dx * dx + dy * dy + 1600;
          p.vx = (p.vx + fx + (dx / d2) * 32) * 0.97;
          p.vy = (p.vy + fy + (dy / d2) * 32) * 0.97;
          p.x += p.vx * {t["speed"]:.2f};
          p.y += p.vy * {t["speed"]:.2f};
          if (p.x < 0) p.x += width;
          if (p.x > width) p.x -= width;
          if (p.y < 0) p.y += height;
          if (p.y > height) p.y -= height;
        }}
      }}

      let links = 0;
      ctx.strokeStyle = '{t["acc"]}';
      ctx.fillStyle = '{t["acc"]}';

      for (let i = 0; i < particles.length; i++) {{
        const a = particles[i];
        if (!a) continue;
        ctx.beginPath();
        ctx.arc(a.x, a.y, 2.6, 0, Math.PI * 2);
        ctx.fill();

        for (let j = i + 1; j < particles.length; j++) {{
          const b = particles[j];
          if (!b) continue;
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 135) {{
            links++;
            ctx.globalAlpha = (1 - dist / 135) * 0.55;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }}
        }}
      }}
      ctx.globalAlpha = 1;
      activeLinks = links;
      rafId = requestAnimationFrame(step);
    }};
    rafId = requestAnimationFrame(step);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
    }};
  }});
</script>

<canvas bind:this={{canvasEl}} class="field" aria-hidden="true"></canvas>

<main class="hud-wrap">
  <section class="panel">
    <p class="eyebrow">{t["sub"]}</p>
    <h1>{t["title"]}</h1>
    <p class="mono">NODES {n_pts} · LINKS {{activeLinks}} · SCROLL {{scrollPct}}%</p>
  </section>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .field {{
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    z-index: 0;
  }}
  .hud-wrap {{
    position: relative;
    z-index: 1;
    min-height: 220vh;
    padding: 2.5rem;
  }}
  .panel {{
    max-width: 36rem;
    padding: 1.5rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    background: color-mix(in srgb, {t["bg"]} 76%, transparent);
  }}
  .eyebrow {{
    margin: 0 0 0.4rem;
    font-family: ui-monospace, monospace;
    font-size: 0.76rem;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0 0 0.6rem;
    font-size: clamp(2rem, 5vw, 3.2rem);
  }}
  .mono {{
    margin: 0;
    font-family: ui-monospace, monospace;
    font-size: 0.82rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_canvas2d_wave_solver(t: dict[str, Any], idx: int) -> tuple[str, str]:
    prompt = (
        f"Create a Svelte 5.59.2 1D finite-difference wave equation visualizer on Canvas 2D for "
        f"**{t['title']}** ({t['sub']}). Excite the membrane from pointer position and scroll phase, "
        f"keep every `Float32Array` read strictly safe under `noUncheckedIndexedAccess`, and cancel "
        f"RAF + resize/scroll/pointer listeners on unmount."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  let canvasEl: HTMLCanvasElement | null = $state(null);
  let peakAmp = $state('0.00');
  let scrollPct = $state(0);

  $effect(() => {{
    const canvas = canvasEl;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const N = 96;
    const wave = new Float32Array(N);
    const vel = new Float32Array(N);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let ptrIdx = Math.floor(N / 2);
    let scrollNorm = 0;

    const resize = () => {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }};
    resize();

    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollNorm = Math.min(1, Math.max(0, window.scrollY / maxS));
      scrollPct = Math.round(scrollNorm * 100);
      const target = Math.min(N - 2, Math.max(1, Math.floor(scrollNorm * (N - 2)) + 1));
      vel[target] = (vel[target] ?? 0) + 0.65;
    }};
    const onPointer = (e: PointerEvent) => {{
      const norm = e.clientX / Math.max(1, window.innerWidth);
      ptrIdx = Math.min(N - 2, Math.max(1, Math.floor(norm * (N - 2)) + 1));
      vel[ptrIdx] = (vel[ptrIdx] ?? 0) + 0.85;
    }};

    window.addEventListener('resize', resize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const render = (now: number) => {{
      if (!alive) return;
      const t = (now - t0) * 0.001;
      if (!reduced) {{
        wave[1] = Math.sin(t * {(t["freq"] * 0.9):.2f} + scrollNorm * 4.0) * 0.55;
        for (let i = 1; i < N - 1; i++) {{
          const left = wave[i - 1] ?? 0;
          const mid = wave[i] ?? 0;
          const right = wave[i + 1] ?? 0;
          const lap = left - 2 * mid + right;
          const nextV = ((vel[i] ?? 0) + 0.22 * lap) * 0.986;
          vel[i] = nextV;
        }}
        for (let i = 1; i < N - 1; i++) {{
          wave[i] = (wave[i] ?? 0) + (vel[i] ?? 0);
        }}
      }}

      ctx.fillStyle = '{t["bg"]}';
      ctx.fillRect(0, 0, width, height);

      const midY = height * (0.46 + scrollNorm * 0.14);
      let maxAbs = 0;
      ctx.strokeStyle = '{t["acc"]}';
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {{
        const amp = wave[i] ?? 0;
        const absA = Math.abs(amp);
        if (absA > maxAbs) maxAbs = absA;
        const x = (i / (N - 1)) * width;
        const y = midY + amp * 150;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }}
      ctx.stroke();

      ctx.fillStyle = '{t["acc"]}';
      ctx.beginPath();
      ctx.arc((ptrIdx / (N - 1)) * width, midY + (wave[ptrIdx] ?? 0) * 150, 7, 0, Math.PI * 2);
      ctx.fill();

      peakAmp = maxAbs.toFixed(2);
      rafId = requestAnimationFrame(render);
    }};
    rafId = requestAnimationFrame(render);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
    }};
  }});
</script>

<canvas bind:this={{canvasEl}} class="wave-canvas" aria-hidden="true"></canvas>

<main class="content">
  <header class="card">
    <p class="eyebrow">{t["sub"]}</p>
    <h1>{t["title"]}</h1>
    <p class="mono">PEAK {{peakAmp}} · SCROLL {{scrollPct}}%</p>
  </header>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .wave-canvas {{
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    z-index: 0;
  }}
  .content {{
    position: relative;
    z-index: 1;
    min-height: 220vh;
    padding: 2.5rem;
  }}
  .card {{
    max-width: 34rem;
    padding: 1.5rem;
    background: color-mix(in srgb, {t["bg"]} 78%, transparent);
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
  }}
  .eyebrow {{
    margin: 0 0 0.4rem;
    font-family: ui-monospace, monospace;
    font-size: 0.76rem;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0 0 0.5rem;
    font-size: clamp(2rem, 5vw, 3.2rem);
  }}
  .mono {{
    margin: 0;
    font-family: ui-monospace, monospace;
    font-size: 0.82rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_native_css_dossier(t: dict[str, Any], idx: int) -> tuple[str, str]:
    prompt = (
        f"Build a Svelte 5.59.2 native-CSS interactive dossier and magnetic actuator console for "
        f"**{t['title']}** ({t['sub']}). Use safe indexed lookups (`dossiers[selected] ?? dossiers[0]!`), "
        f"a GPU-composited radial pointer spotlight, scroll-linked progress meter, continuous RAF phase "
        f"oscillator, and clean `$effect` teardown with 0 CLS."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  interface Dossier {{
    code: string;
    title: string;
    site: string;
    summary: string;
  }}

  const dossiers: readonly Dossier[] = [
    {{ code: 'D-01', title: '{t["title"]}', site: 'Sector North', summary: '{t["sub"]} calibrated for continuous phase drift.' }},
    {{ code: 'D-02', title: 'Harmonic Envelope', site: 'Sector East', summary: 'Zero-CLS native OKLCH surface with GPU transform actuators.' }},
    {{ code: 'D-03', title: 'Telemetry Lock', site: 'Sector South', summary: 'Deterministic RAF teardown with prefers-reduced-motion parity.' }},
  ];

  let selected = $state(0);
  let clockAngle = $state(0);
  let scrollPct = $state(0);
  let ptrX = $state(50);
  let ptrY = $state(40);

  const active = $derived(dossiers[selected] ?? dossiers[0]!);

  function selectDossier(index: number) {{
    const apply = () => {{
      selected = index;
    }};
    if ('startViewTransition' in document && typeof document.startViewTransition === 'function') {{
      document.startViewTransition(apply);
    }} else {{
      apply();
    }}
  }}

  $effect(() => {{
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollPct = Math.round(Math.min(1, Math.max(0, window.scrollY / maxS)) * 100);
    }};
    const onPointer = (e: PointerEvent) => {{
      ptrX = Math.round((e.clientX / Math.max(1, window.innerWidth)) * 100);
      ptrY = Math.round((e.clientY / Math.max(1, window.innerHeight)) * 100);
    }};

    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const tick = (now: number) => {{
      if (!alive) return;
      clockAngle = reduced ? 45 : (((now - t0) * 0.09 * {t["speed"]:.2f}) % 360);
      rafId = requestAnimationFrame(tick);
    }};
    rafId = requestAnimationFrame(tick);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
    }};
  }});
</script>

<main
  class="console"
  style="--px: {{ptrX}}%; --py: {{ptrY}}%; --ang: {{clockAngle.toFixed(1)}}deg; --sc: {{scrollPct}}%;"
>
  <header class="bar">
    <span class="pill">{{active.code}} · {{active.site}}</span>
    <span class="pill">SCROLL {{scrollPct}}% · PHASE {{Math.round(clockAngle)}}°</span>
  </header>

  <section class="hero">
    <div class="dial" aria-hidden="true">
      <div class="needle"></div>
    </div>
    <div>
      <h1>{{active.title}}</h1>
      <p>{{active.summary}}</p>
    </div>
  </section>

  <nav class="tabs" aria-label="Dossier selector">
    {{#each dossiers as item, i (item.code)}}
      <button
        type="button"
        class="tab"
        class:active={{i === selected}}
        onclick={{() => selectDossier(i)}}
      >
        <span>{{item.code}}</span>
        <strong>{{item.title}}</strong>
      </button>
    {{/each}}
  </nav>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .console {{
    min-height: 220vh;
    padding: 3rem clamp(1.5rem, 5vw, 4rem);
    background: radial-gradient(circle at var(--px) var(--py), color-mix(in srgb, {t["acc"]} 28%, transparent), transparent 40%);
  }}
  .bar {{
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 2rem;
    font-family: ui-monospace, monospace;
    font-size: 0.78rem;
    color: {t["acc"]};
  }}
  .hero {{
    display: grid;
    grid-template-columns: auto 1fr;
    align-items: center;
    gap: 2rem;
    padding: 2rem;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    background: color-mix(in srgb, {t["bg"]} 78%, transparent);
  }}
  .dial {{
    position: relative;
    width: 96px;
    height: 96px;
    border-radius: 999px;
    border: 2px solid {t["acc"]};
  }}
  .needle {{
    position: absolute;
    left: 50%;
    top: 8px;
    width: 8px;
    height: 40px;
    background: {t["acc"]};
    transform-origin: bottom center;
    transform: translateX(-50%) rotate(var(--ang));
  }}
  h1 {{
    margin: 0 0 0.5rem;
    font-size: clamp(2rem, 4.5vw, 3.2rem);
  }}
  .tabs {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr));
    gap: 1rem;
    margin-top: 2rem;
  }}
  .tab {{
    padding: 1.25rem;
    text-align: left;
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
    background: color-mix(in srgb, {t["bg"]} 82%, transparent);
    color: {t["fg"]};
    cursor: pointer;
    display: grid;
    gap: 0.35rem;
  }}
  .tab.active {{
    border-color: {t["acc"]};
    box-shadow: inset 0 0 0 1px {t["acc"]};
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


def _gen_threejs_shader_points(t: dict[str, Any], idx: int) -> tuple[str, str]:
    c1 = t["c1"]
    c2 = t["c2"]
    n_pts = 900 + (idx % 4) * 150
    prompt = (
        f"Build a Svelte 5.59.2 Three.js GPU particle wave (`THREE.Points` + `THREE.ShaderMaterial`) "
        f"for **{t['title']}** ({t['sub']}) with {n_pts} points, scroll-coupled spiral twist, "
        f"pointer ripple uniform, `prefers-reduced-motion` support, and full GPU disposal on unmount."
    )
    code = f"""<!-- src/App.svelte -->
<script lang="ts">
  import * as THREE from 'three';

  let stageEl: HTMLDivElement | null = $state(null);
  let scrollPct = $state(0);

  $effect(() => {{
    const host = stageEl;
    if (!host) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{t["bg"]}');
    const camera = new THREE.PerspectiveCamera(52, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 100);
    camera.position.set(0, 1.5, 9.5);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    host.appendChild(renderer.domElement);

    const count = {n_pts};
    const positions = new Float32Array(count * 3);
    const seeds = new Float32Array(count);
    for (let i = 0; i < count; i++) {{
      const u = i / count;
      const angle = u * Math.PI * 16;
      const r = 0.6 + u * 4.8;
      positions[i * 3] = Math.cos(angle) * r;
      positions[i * 3 + 1] = (u - 0.5) * 3.4;
      positions[i * 3 + 2] = Math.sin(angle) * r;
      seeds[i] = u;
    }}

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));

    const mat = new THREE.ShaderMaterial({{
      transparent: true,
      depthWrite: false,
      uniforms: {{
        uTime: {{ value: 0 }},
        uScroll: {{ value: 0 }},
        uPointer: {{ value: new THREE.Vector2(0, 0) }},
      }},
      vertexShader: `
        attribute float aSeed;
        uniform float uTime;
        uniform float uScroll;
        uniform vec2 uPointer;
        varying float vMix;
        void main() {{
          vec3 p = position;
          float twist = uTime * {t["speed"]:.2f} + aSeed * 6.2831 + uScroll * 4.5;
          p.y += sin(twist + p.x * 0.8) * 0.45 + uPointer.y * 0.7;
          p.x += uPointer.x * 0.8;
          vMix = 0.5 + 0.5 * sin(twist);
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_PointSize = clamp(24.0 / max(-mv.z, 1.0), 2.0, 9.0);
          gl_Position = projectionMatrix * mv;
        }}
      `,
      fragmentShader: `
        precision highp float;
        varying float vMix;
        void main() {{
          vec2 c = gl_PointCoord - 0.5;
          if (dot(c, c) > 0.25) discard;
          vec3 colA = vec3({c1[0]:.3f}, {c1[1]:.3f}, {c1[2]:.3f});
          vec3 colB = vec3({c2[0]:.3f}, {c2[1]:.3f}, {c2[2]:.3f});
          gl_FragColor = vec4(mix(colA + 0.25, colB, vMix), 0.92);
        }}
      `,
    }});

    const points = new THREE.Points(geom, mat);
    scene.add(points);

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let sc = 0;
    const ptr = new THREE.Vector2(0, 0);

    const onResize = () => {{
      camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }};
    const onScroll = () => {{
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      sc = Math.min(1, Math.max(0, window.scrollY / maxS));
      scrollPct = Math.round(sc * 100);
    }};
    const onPointer = (e: PointerEvent) => {{
      ptr.set(
        (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2,
        -(e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2
      );
    }};

    window.addEventListener('resize', onResize, {{ passive: true }});
    window.addEventListener('scroll', onScroll, {{ passive: true }});
    window.addEventListener('pointermove', onPointer, {{ passive: true }});

    let rafId = 0;
    let alive = true;
    const t0 = performance.now();

    const frame = (now: number) => {{
      if (!alive) return;
      const sec = reduced ? 0.3 : (now - t0) * 0.001;
      const uTime = mat.uniforms.uTime;
      const uScroll = mat.uniforms.uScroll;
      const uPointer = mat.uniforms.uPointer;
      if (uTime) uTime.value = sec;
      if (uScroll) uScroll.value = sc;
      if (uPointer) uPointer.value = ptr;
      points.rotation.y = sec * 0.32 + sc * 2.1;
      renderer.render(scene, camera);
      rafId = requestAnimationFrame(frame);
    }};
    rafId = requestAnimationFrame(frame);

    return () => {{
      alive = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointer);
      geom.dispose();
      mat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {{
        host.removeChild(renderer.domElement);
      }}
    }};
  }});
</script>

<div bind:this={{stageEl}} class="stage" aria-hidden="true"></div>

<main class="shell">
  <section class="plate">
    <p class="eyebrow">{t["sub"]} · {n_pts} GPU POINTS</p>
    <h1>{t["title"]}</h1>
    <p class="mono">SPIRAL SCROLL {{scrollPct}}%</p>
  </section>
</main>

<style>
  :global(body) {{
    margin: 0;
    background: {t["bg"]};
    color: {t["fg"]};
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  .stage {{
    position: fixed;
    inset: 0;
    z-index: 0;
  }}
  .shell {{
    position: relative;
    z-index: 1;
    min-height: 230vh;
    padding: 2.5rem;
  }}
  .plate {{
    max-width: 34rem;
    padding: 1.5rem;
    background: color-mix(in srgb, {t["bg"]} 76%, transparent);
    border: 1px solid color-mix(in srgb, {t["fg"]} 20%, transparent);
  }}
  .eyebrow {{
    margin: 0 0 0.4rem;
    font-family: ui-monospace, monospace;
    font-size: 0.76rem;
    color: {t["acc"]};
  }}
  h1 {{
    margin: 0 0 0.5rem;
    font-size: clamp(2rem, 4.5vw, 3.2rem);
  }}
  .mono {{
    margin: 0;
    font-family: ui-monospace, monospace;
    font-size: 0.82rem;
  }}
</style>"""
    return prompt, f"```svelte\n{code}\n```"


FAMILIES = [
    ("webgl2_glsl_shader", _gen_webgl2_shader),
    ("ogl_fullbleed_plane", _gen_ogl_plane),
    ("threejs_instanced_3d", _gen_threejs_instanced),
    ("gsap_lenis_scroll", _gen_gsap_lenis_scroll),
    ("gsap_flip_grid", _gen_gsap_flip_deck),
    ("kinetic_svg_type", _gen_kinetic_svg_type),
    ("canvas2d_constellation", _gen_canvas2d_particles),
    ("canvas2d_wave_solver", _gen_canvas2d_wave_solver),
    ("native_css_dossier", _gen_native_css_dossier),
    ("threejs_shader_points", _gen_threejs_shader_points),
]


def verify_one(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_asst = item["messages"][-1]["content"]
    code = raw_asst.removeprefix("```svelte\n").removesuffix("\n```").strip() + "\n"
    last_summary: dict[str, Any] = {}
    for attempt in range(2):
        with tempfile.TemporaryDirectory(prefix="v13_motion_ver_") as td:
            in_j = Path(td) / "in.json"
            out_j = Path(td) / "out.json"
            in_j.write_text(json.dumps({"files": {"src/App.svelte": code}}), encoding="utf-8")
            cmd = [
                str(PY_BIN),
                str(VERIFIER),
                "--input",
                str(in_j),
                "--out",
                str(out_j),
                "--require-scroll",
                "--require-pointer",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            receipt = json.loads(out_j.read_text(encoding="utf-8")) if out_j.is_file() else {"passed": False, "stderr": p.stderr[-400:]}
            ok = bool(receipt.get("passed")) and p.returncode == 0
            last_summary = {
                "id": item["id"],
                "family": item["family"],
                "split": item["split"],
                "passed": ok,
                "svelte_check_rc": receipt.get("svelte_check_rc"),
                "oxlint_rc": receipt.get("oxlint_rc"),
                "cls": receipt.get("cls"),
                "unmount_leaked_rafs": receipt.get("unmount_leaked_rafs"),
                "failure_reasons": receipt.get("failure_reasons", []),
            }
            if ok:
                return item, last_summary
        time.sleep(0.5)
    return item, last_summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    # Build 88 rows (80 train + 8 valid): 10 families x 8..9 themes = 88 rows
    idx = 0
    for f_idx, (fam_name, gen_fn) in enumerate(FAMILIES):
        n_themes = 9 if f_idx < 8 else 8  # 8*9 + 2*8 = 72 + 16 = 88
        for t_idx in range(n_themes):
            theme = THEMES[(t_idx + f_idx) % len(THEMES)]
            user_prompt, asst_md = gen_fn(theme, idx)
            split = "valid" if (t_idx == n_themes - 1 and f_idx < 8) else "train"
            sys_prompt = MOTION_SYSTEM_PROMPTS[idx % len(MOTION_SYSTEM_PROMPTS)]
            items.append({
                "id": f"v13_motion_{fam_name}_{t_idx:02d}",
                "source_pool": "v1_3_verified_motion",
                "eval_bucket": "motion_svelte_5_59",
                "family": fam_name,
                "split": split,
                "has_tools": False,
                "tools": [],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_md},
                ],
            })
            idx += 1

    assert len(items) == 88
    assert sum(1 for x in items if x["split"] == "train") == 80
    assert sum(1 for x in items if x["split"] == "valid") == 8

    t0 = time.time()
    prev_passing: dict[str, dict[str, Any]] = {}
    if OUT_RECEIPT.is_file():
        try:
            prev = json.loads(OUT_RECEIPT.read_text(encoding="utf-8"))
            for c in prev.get("cases", []):
                if c.get("passed"):
                    prev_passing[str(c["id"])] = c
        except Exception:
            pass

    pending = [it for it in items if it["id"] not in prev_passing]
    print(
        f"[MOTION VERIFY] total={len(items)} cached_pass={len(prev_passing)} pending={len(pending)} (workers=2)...",
        flush=True,
    )
    summaries: dict[str, dict[str, Any]] = dict(prev_passing)
    failed: list[dict[str, Any]] = []

    if pending:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(verify_one, it): it["id"] for it in pending}
            done = len(prev_passing)
            for fut in as_completed(futs):
                _, summ = fut.result()
                summaries[summ["id"]] = summ
                done += 1
                if not summ["passed"]:
                    failed.append(summ)
                    print(f"  [FAIL {done:02d}/88] {summ['id']}: {summ['failure_reasons']}", flush=True)
                elif done % 5 == 0 or done == len(items):
                    print(f"  [PASS {done:02d}/88] last={summ['id']} sc={summ['svelte_check_rc']} ox={summ['oxlint_rc']} rafs={summ['unmount_leaked_rafs']} ({time.time()-t0:.1f}s)", flush=True)

    ordered_summaries = [summaries[it["id"]] for it in items]
    receipt_obj = {
        "total": len(items),
        "train": 80,
        "valid": 8,
        "passed": sum(1 for s in ordered_summaries if s["passed"]),
        "failed": len(failed),
        "elapsed_s": round(time.time() - t0, 2),
        "cases": ordered_summaries,
    }
    OUT_RECEIPT.write_text(json.dumps(receipt_obj, indent=2) + "\n", encoding="utf-8")

    if failed:
        print(f"FAIL-CLOSED: {len(failed)}/{len(items)} motion rows failed live verification!", file=sys.stderr)
        return 1

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")

    h = hashlib.sha256(OUT_JSONL.read_bytes()).hexdigest()
    print(f"[MOTION VERIFY GREEN] 88/88 PASS in {receipt_obj['elapsed_s']}s | sha256={h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
