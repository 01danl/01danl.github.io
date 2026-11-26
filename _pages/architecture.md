---
layout: default
title: architecture
permalink: /architecture/
nav: true
nav_order: 2
description: An interactive walk through the prefill stage of a DeepSeek-V2 style LLM — MLA, causal attention and MoE routing.
---

<link rel="stylesheet" href="{{ '/assets/css/architecture.css' | relative_url }}">

<div class="arch-lab">

  <!-- ============================ HERO ============================ -->
  <section class="arch-hero">
    <span class="arch-eyebrow"><span class="dot"></span> LLM architecture · interactive lab</span>
    <h1>Inside the <em>prefill</em> of DeepSeek-V2</h1>
    <p class="lede">
      Type a prompt and watch it flow through one transformer block. During <strong>prefill</strong> all prompt tokens are
      processed in parallel: each position builds a compressed latent (MLA), attends causally to everything before it,
      then gets routed to a handful of experts (MoE). Everything below is animated step by step.
    </p>
    <div class="arch-stats">
      <div class="arch-stat"><div class="val">5,120</div><div class="lbl">model dim <small>d_model</small></div></div>
      <div class="arch-stat"><div class="val">128</div><div class="lbl">attention heads</div></div>
      <div class="arch-stat"><div class="val">512</div><div class="lbl">KV latent <small>d_c</small></div></div>
      <div class="arch-stat"><div class="val">160</div><div class="lbl">routed experts</div></div>
      <div class="arch-stat"><div class="val">6 <small>/ token</small></div><div class="lbl">active experts</div></div>
      <div class="arch-stat"><div class="val">236B <small>/ 21B</small></div><div class="lbl">total / active params</div></div>
    </div>
  </section>

  <!-- ============================ CONTROLS ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">▶</span><h2>Run the prefill</h2></div>
      <span class="arch-sub" id="arch-token-count">0 / 12 tokens</span>
    </div>
    <div class="arch-controls">
      <div class="arch-input-wrap">
        <label class="arch-input-label" for="arch-prompt">prompt</label>
        <textarea id="arch-prompt" class="arch-textarea" spellcheck="false">The capital of France is</textarea>
        <div class="arch-presets">
          <button class="arch-preset" data-prompt="The capital of France is">The capital of France is</button>
          <button class="arch-preset" data-prompt="Attention is all you need">Attention is all you need</button>
          <button class="arch-preset" data-prompt="The quick brown fox jumps over the lazy dog">quick brown fox...</button>
          <button class="arch-preset" data-prompt="def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)">fibonacci code</button>
        </div>
      </div>
      <div>
        <div class="arch-buttons">
          <button id="arch-run" class="arch-btn primary">✦ Run prefill</button>
          <button id="arch-pause" class="arch-btn ghost">❚❚ Pause</button>
          <button id="arch-reset" class="arch-btn ghost">↺ Reset</button>
        </div>
        <div class="arch-speed" style="margin-top:12px">
          <span>speed</span>
          <input id="arch-speed" type="range" min="0.5" max="3" step="0.1" value="1">
          <span class="speed-val" id="arch-speed-val">1.0×</span>
        </div>
        <div class="arch-flowchips">
          <span class="arch-flowchip" data-phase="1"><b>1</b> tokenize</span>
          <span class="arch-flowchip" data-phase="2"><b>2</b> MLA</span>
          <span class="arch-flowchip" data-phase="3"><b>3</b> attention</span>
          <span class="arch-flowchip" data-phase="4"><b>4</b> MoE</span>
          <span class="arch-flowchip" data-phase="5"><b>5</b> decode</span>
        </div>
      </div>
    </div>
  </section>

  <!-- ============================ 1. TOKENS ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">1</span><h2>Tokenize the prompt</h2></div>
      <span class="arch-sub">the prefill sees every token at once</span>
    </div>
    <div id="arch-tokens" class="arch-tokenstrip"></div>
  </section>

  <!-- ============================ 2. MLA ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">2</span><h2>Multi-head Latent Attention</h2></div>
      <span class="arch-sub">compress KV into a small latent, expand it only when needed</span>
    </div>
    <div class="arch-pipeline">
      <div class="arch-node" data-node="h" style="--nc:#e9eefb">
        <div class="nt">h<sub>t</sub></div><div class="nd">token state<br>d = 5,120</div>
      </div>
      <span class="arch-arrow" data-arrow="a1">──▸</span>
      <div class="arch-node" data-node="down" style="--nc:#a78bfa">
        <div class="nt">W<sub>D</sub>↓</div><div class="nd">down-proj<br>5,120 → 512</div>
      </div>
      <span class="arch-arrow" data-arrow="a2">──▸</span>
      <div class="arch-node" data-node="latent" style="--nc:#a78bfa">
        <div class="nt">c<sub>t</sub></div><div class="nd">latent KV<br>512 dims · cached</div>
      </div>
      <span class="arch-arrow" data-arrow="a3">──▸</span>
      <div class="arch-node" data-node="upk" style="--nc:#ff6ba9">
        <div class="nt">W<sub>UK</sub>↑</div><div class="nd">up-proj<br>512 → 128×128</div>
      </div>
      <span class="arch-arrow" data-arrow="a4">──▸</span>
      <div class="arch-node" data-node="k" style="--nc:#ff6ba9">
        <div class="nt">K<sub>t</sub></div><div class="nd">keys<br>128 heads</div>
      </div>
      <span class="arch-arrow" data-arrow="a6">──▸</span>
      <div class="arch-node" data-node="upv" style="--nc:#4ade80">
        <div class="nt">W<sub>UV</sub>↑</div><div class="nd">up-proj<br>512 → V</div>
      </div>
      <span class="arch-arrow" data-arrow="a6b">──▸</span>
      <div class="arch-node" data-node="v" style="--nc:#4ade80">
        <div class="nt">V<sub>t</sub></div><div class="nd">values<br>128 heads</div>
      </div>
      <span class="arch-arrow" data-arrow="a7">──▸</span>
      <div class="arch-node" data-node="rope" style="--nc:#f9a8d4">
        <div class="nt">k<sub>R</sub> ⊕ RoPE</div><div class="nd">decoupled rope<br>64 dims</div>
      </div>
    </div>
    <div class="arch-pipe-foot">
      <span>query path: <b>W<sub>UQ</sub>↑</b> from a 1,536-dim query latent</span>
      <span>cache per token: <b>512 + 64</b> values instead of <b>32,768</b></span>
    </div>
  </section>

  <!-- ============================ 3. ATTENTION ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">3</span><h2>Causal attention</h2></div>
      <span class="arch-sub">row = query token, column = key token · upper triangle is masked</span>
    </div>
    <div class="arch-attn-wrap">
      <div>
        <div id="arch-heat" class="arch-heat"></div>
        <div class="arch-legend" style="margin-top:12px">
          <span><i style="background:#a78bfa"></i> self (diagonal)</span>
          <span><i style="background:#38e1ff"></i> previous token</span>
          <span><i style="background:rgba(255,255,255,0.08)"></i> masked (future)</span>
        </div>
        <p class="arch-hint" style="margin-top:10px">Hover a cell to inspect its score. Click a stage chip above to replay up to that point.</p>
      </div>
      <div class="arch-attn-side">
        <div class="arch-focus-card">
          <div class="fc-label">current query</div>
          <div class="fc-token" id="arch-focus-token">—</div>
          <div class="fc-label" style="margin-bottom:8px">top attended keys</div>
          <div id="arch-focus-bars"></div>
        </div>
        <div class="arch-note" style="border-color:rgba(56,225,255,.25)">
          <div class="nn">why it matters</div>
          <p style="font-size:12px">Softmax weights are computed from <code>Q·Kᵀ</code>, then multiply <code>V</code>. Because MLA reconstructs K/V from the cached latent, the huge KV cache of standard MHA disappears.</p>
        </div>
      </div>
    </div>
  </section>

  <!-- ============================ 4. MoE ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">4</span><h2>Mixture of Experts routing</h2></div>
      <span class="arch-sub">160 routed experts + 1 shared · top-6 per token</span>
    </div>
    <div class="arch-moe-wrap">
      <div>
        <div id="arch-expert-map" class="arch-expert-map"></div>
        <p class="arch-hint" style="margin-top:10px">Each row is a token, each column an expert. Bright cells are the six experts that token activates.</p>
      </div>
      <div class="arch-router">
        <div class="arch-note" style="border-color:rgba(251,191,36,.3)">
          <div class="nn" style="color:var(--expert)">router · top 6 gates</div>
          <div id="arch-router-bars" class="arch-router-bars" style="margin-top:10px"></div>
        </div>
        <p class="arch-moe-note">Only ~21B of 236B parameters fire per token. The shared expert always runs; the router picks 6 more from the 160 routed experts.</p>
      </div>
    </div>
  </section>

  <!-- ============================ 5. DECODE / COMPARE ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">5</span><h2>After prefill → first logits</h2></div>
      <span class="arch-sub">the last position predicts the next token; then decode starts with a filled KV cache</span>
    </div>
    <div class="arch-decode">
      <span class="arch-nexthint">next token →</span>
      <span id="arch-nexttoken" class="arch-nexttoken"></span>
      <div id="arch-candidates" class="arch-candidates" style="flex-basis:100%"></div>
    </div>
    <div class="arch-compare-grid" style="margin-top:20px">
      <div class="arch-compare-card mha">
        <h4>standard MHA · KV cache / token / layer</h4>
        <div class="arch-numline">32,768 <small>values (K + V)</small></div>
        <div class="arch-bigbar"><i id="arch-bar-mha" style="width:100%"></i></div>
        <span class="arch-sub">128 heads × 128 dims × 2</span>
      </div>
      <div class="arch-compare-card mla">
        <h4>MLA · KV cache / token / layer</h4>
        <div class="arch-numline">576 <small>values (latent + rope)</small></div>
        <div class="arch-bigbar"><i id="arch-bar-mla" style="width:1.8%"></i></div>
        <span class="arch-sub">512 latent + 64 decoupled RoPE</span>
      </div>
    </div>
    <div class="arch-savings">
      In this simplified view MLA stores <b>~57×</b> fewer cached values per token. The DeepSeek-V2 paper reports a
      <b>93.3%</b> KV cache reduction and up to <b>5.76×</b> higher generation throughput.
    </div>
  </section>

  <!-- ============================ NOTES ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">i</span><h2>What to look for</h2></div>
    </div>
    <div class="arch-notes-grid">
      <div class="arch-note">
        <div class="nn">prefill</div>
        <h3>Parallel, not sequential</h3>
        <p>Every prompt token is projected and attended to in one pass. The lower-triangular heatmap is the causal mask: position <code>i</code> can only see positions <code>≤ i</code>.</p>
      </div>
      <div class="arch-note">
        <div class="nn">MLA</div>
        <h3>Compress once, expand per head</h3>
        <p>Instead of caching a full K and V for every head, DeepSeek-V2 caches the low-rank latent <code>c</code> and a small decoupled RoPE key. K and V are reconstructed with <code>W<sup>UK</sup></code>, <code>W<sup>UV</sup></code>.</p>
      </div>
      <div class="arch-note">
        <div class="nn">MoE</div>
        <h3>Sparse activation</h3>
        <p>A router picks 6 of 160 experts per token. The grid shows which experts fire — different tokens take different paths through the same block.</p>
      </div>
    </div>
  </section>

  <p class="arch-foot">
    Weights in this demo are illustrative and deterministic — they are not the outputs of a real model.
    Architecture numbers follow <a href="https://arxiv.org/abs/2405.04434" target="_blank" rel="noopener">DeepSeek-V2</a>.
  </p>

  <div id="arch-tooltip" class="arch-tooltip"></div>
</div>

<script src="{{ '/assets/js/architecture.js' | relative_url }}"></script>
