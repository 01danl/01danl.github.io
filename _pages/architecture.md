---
layout: default
title: architecture
permalink: /architecture/
nav: true
nav_order: 2
description: Watch a prompt crawl through the DeepSeek-V2 transformer block, weight matrix by weight matrix — the MLA projections, causal attention and MoE routing.
---

<link rel="stylesheet" href="{{ '/assets/css/architecture.css' | relative_url }}">

<div class="arch-lab">

  <!-- ============================ HERO ============================ -->
  <section class="arch-hero">
    <span class="arch-eyebrow"><span class="dot"></span> llm architecture · interactive lab</span>
    <h1>One transformer block, <em>step by step</em></h1>
    <p class="lede">
      Type a prompt and watch the first token crawl through the DeepSeek-V2 block: every weight matrix fills in
      row by row — the MLA compress → cache → expand pair — then causal attention, then the router dispatching
      the token to experts. The remaining tokens follow the <strong>same weights</strong> in a parallel batch,
      exactly like a real prefill.
    </p>
    <div class="arch-select-wrap">
      <div class="arch-select" id="arch-select">
        <button type="button" id="arch-select-btn" class="arch-select-btn" aria-haspopup="listbox" aria-expanded="false" aria-label="choose model">
          <span class="ms-dot"></span>
          <span class="ms-name" id="arch-select-name">DeepSeek-V2</span>
          <span class="ms-meta" id="arch-select-meta">MLA · MoE 160 · top-6</span>
          <svg class="ms-chev" width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 4.25 6 7.75l3.5-3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
        <div class="arch-select-menu" id="arch-select-menu" role="listbox" aria-label="model" hidden>
          <button type="button" class="arch-option selected" role="option" aria-selected="true" data-model="dsv2">
            <span class="opt-row"><span class="opt-name">DeepSeek-V2</span><span class="opt-tick">✓</span></span>
            <span class="opt-meta">MLA · MoE 160 experts · top-6 · 236B total / 21B active</span>
          </button>
        </div>
      </div>
    </div>
    <div class="arch-stats" id="arch-stats"></div>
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
          <span class="arch-flowchip" data-phase="2"><b>2</b> weight matrices</span>
          <span class="arch-flowchip" data-phase="3"><b>3</b> attention</span>
          <span class="arch-flowchip" data-phase="4"><b>4</b> ffn · moe</span>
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

  <!-- ============================ 2. WEIGHT MATRICES ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">2</span><h2 id="arch-flow-title">Attention path — the weight matrices</h2></div>
      <span class="arch-sub">token t0 crawls through every matrix · the rest of the batch follows the same weights</span>
    </div>
    <div id="arch-flow" class="arch-flow"></div>
    <div class="arch-flow-foot">
      <span id="arch-flow-status" class="arch-status"></span>
      <span id="arch-flow-foot"></span>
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
          <span><i class="sw diag"></i> self (diagonal)</span>
          <span><i class="sw fill"></i> earlier tokens</span>
          <span><i class="sw mask"></i> masked (future)</span>
        </div>
        <p class="arch-hint" style="margin-top:10px">Hover a cell to inspect its weight. Click a stage chip above to replay up to that point.</p>
      </div>
      <div class="arch-attn-side">
        <div class="arch-focus-card">
          <div class="fc-label">current query</div>
          <div class="fc-token" id="arch-focus-token">—</div>
          <div class="fc-label" style="margin-bottom:8px">top attended keys</div>
          <div id="arch-focus-bars"></div>
        </div>
        <div class="arch-note">
          <div class="nn">why it matters</div>
          <p style="font-size:12px">Softmax weights from <code>Q·Kᵀ/√d</code> multiply <code>V</code>; <code>W_O</code> projects the concatenated heads back to the model dim and <code>⊕</code> adds the residual <code>hₜ</code>. MLA caches only the 512-dim latent and rebuilds K/V on the fly through <code>W_UK</code>/<code>W_UV</code>.</p>
        </div>
      </div>
    </div>
  </section>

  <!-- ============================ 4. FFN / MOE ============================ -->
  <section class="arch-panel">
    <div class="arch-panel-head">
      <div class="arch-panel-title"><span class="arch-num">4</span><h2 id="arch-ffn-title">Feed-forward — dense FFN or sparse MoE</h2></div>
      <span class="arch-sub">RMSNorm → router → top-6 experts → gate-weighted sum → residual</span>
    </div>
    <div id="arch-ffn-flow" class="arch-flow"></div>
    <span id="arch-ffn-status" class="arch-status"></span>
    <div class="arch-moe-wrap" id="arch-moe-wrap">
      <div>
        <div id="arch-expert-map" class="arch-expert-map"></div>
        <p class="arch-hint" style="margin-top:10px">Each row is a token, each column an expert. Solid cells are the experts that token activates.</p>
      </div>
      <div class="arch-router">
        <div class="arch-note">
          <div class="nn">router · top gates</div>
          <div id="arch-router-bars" class="arch-router-bars" style="margin-top:10px"></div>
        </div>
        <p class="arch-moe-note" id="arch-moe-note"></p>
      </div>
    </div>
    <div class="arch-note" id="arch-dense-note" style="display:none">
      <div class="nn">dense ffn</div>
      <p id="arch-dense-note-text" style="font-size:12.5px"></p>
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
        <h4>full MHA · KV cache / token / layer</h4>
        <div class="arch-numline"><span id="arch-mha-count">32,768</span> <small>values (K + V)</small></div>
        <div class="arch-bigbar"><i id="arch-bar-mha"></i></div>
        <span class="arch-sub" id="arch-mha-sub">every head keeps its own K and V</span>
      </div>
      <div class="arch-compare-card model">
        <h4 id="arch-model-cache-title">MLA · KV cache / token / layer</h4>
        <div class="arch-numline"><span id="arch-model-count">576</span> <small>values</small></div>
        <div class="arch-bigbar"><i id="arch-bar-model"></i></div>
        <span class="arch-sub" id="arch-model-cache-sub">512 latent + 64 decoupled RoPE</span>
      </div>
    </div>
    <div class="arch-savings" id="arch-savings"></div>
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
        <div class="nn">kv cache</div>
        <h3>Compress or share</h3>
        <p>MLA caches a 512-dim latent (+ 64 RoPE dims) and rebuilds K/V on demand. GQA just keeps fewer KV heads and shares them across all query heads. Both cut the per-token cache that dominates long-context memory.</p>
      </div>
      <div class="arch-note">
        <div class="nn">ffn vs moe</div>
        <h3>Dense vs sparse</h3>
        <p>A dense FFN computes every unit for every token. MoE models keep many small experts and route each token to just a few — capacity grows, FLOPs per token stay flat.</p>
      </div>
    </div>
  </section>

  <p class="arch-foot">
    Weights in this demo are illustrative and deterministic — they are not the outputs of a real model.
    Architecture numbers follow <a href="https://arxiv.org/abs/2405.04434" target="_blank" rel="noopener">DeepSeek-V2</a>,
    <a href="https://arxiv.org/abs/2412.19437" target="_blank" rel="noopener">DeepSeek-V3</a>,
    <a href="https://arxiv.org/abs/2407.21783" target="_blank" rel="noopener">Llama 3</a> and
    <a href="https://arxiv.org/abs/2401.04088" target="_blank" rel="noopener">Mixtral</a>.
  </p>

  <div id="arch-tooltip" class="arch-tooltip"></div>
</div>

<script src="{{ '/assets/js/architecture.js' | relative_url }}"></script>
