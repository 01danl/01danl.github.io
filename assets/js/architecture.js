/* ============================================================
   Prefill Lab — model-switchable transformer block explorer
   DeepSeek-V2 / V3 (MLA + MoE), Llama 3 70B (GQA + dense FFN),
   Mixtral 8x7B (GQA + MoE).
   No dependencies. All weights are illustrative / deterministic.
   ============================================================ */
(function () {
  "use strict";

  var MAX_TOKENS = 12;
  var CANCELLED = {};

  /* ---------- base timing (ms) at 1x speed — slow on purpose ---------- */
  var T = {
    chip: 170,      // io / cache / op pop
    arrow: 150,     // arrow light-up
    cell: 26,       // one matrix cell
    rowPause: 115,  // pause between matrix rows
    outSeg: 26,     // one output-vector segment
    laneGap: 260,   // pause between lanes
    heatCell: 88,   // one attention cell
    heatRow: 170,   // pause per attention row
    moeRow: 230,    // one token row in the expert map
    batch: 70       // batch-pass pulse step
  };

  /* ---------- model zoo ---------- */
  var MODELS = {
    dsv2: {
      name: "DeepSeek-V2",
      meta: "MLA · MoE 160 · top-6",
      attn: "mla",
      dModel: "5,120",
      heads: 128, kvHeads: 128, headDim: 128,
      kvLatent: "512", qLatent: "1,536", rope: 64,
      ffn: "moe", experts: 160, topK: 6, shared: true,
      stats: [
        ["5,120", "model dim"],
        ["128", "attention heads"],
        ["512+64", "KV latent + rope"],
        ["160", "routed experts"],
        ["6+1", "active / token"],
        ["236B / 21B", "total / active"]
      ],
      cache: 576, mhaCache: 32768,
      cacheSub: "512 latent + 64 decoupled RoPE",
      mhaSub: "128 heads × 128 dims × 2",
      flowTitle: "MLA — compress, cache, expand",
      flowFoot: "cache per token: <b>512 + 64</b> values instead of <b>32,768</b> — K and V are rebuilt from the latent on the fly",
      moeNote: "Only ~21B of 236B parameters fire per token. The router gates 160 experts and keeps the top-6 by gate value; the shared expert always runs. Each expert is itself a SwiGLU stack: 5,120 → 1,536 → 5,120."
    }
  };

  var $ = function (s, root) { return (root || document).querySelector(s); };
  var $$ = function (s, root) { return Array.prototype.slice.call((root || document).querySelectorAll(s)); };

  var el = {};
  var generation = 0;
  var paused = false;
  var speed = 1;
  var model = null;
  var modelId = null;
  var currentTokens = [];
  var attention = [];
  var router = [];
  var tooltip;

  /* ---------- deterministic pseudo-randomness ---------- */
  function hashString(str) {
    var h = 2166136261;
    for (var i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }
  function seeded(seed) {
    var s = seed >>> 0 || 1;
    return function () {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  /* ---------- timing / cancellation ---------- */
  function wait(ms) {
    var g = generation;
    return new Promise(function (resolve, reject) {
      var remaining = ms;
      function tick() {
        if (g !== generation) return reject(CANCELLED);
        if (paused) { setTimeout(tick, 70); return; }
        if (remaining <= 0) return resolve();
        var d = Math.min(22, remaining);
        remaining -= d;
        setTimeout(tick, Math.max(1, d / speed));
      }
      tick();
    });
  }

  /* ---------- tokenization ---------- */
  function tokenize(prompt) {
    var raw = prompt.match(/[\p{L}\p{N}'A-Za-z]+|[^\s\p{L}\p{N}]/gu) || [];
    raw = raw.slice(0, MAX_TOKENS);
    return raw.map(function (t, i) { return { id: i, text: t }; });
  }

  /* ---------- illustrative attention (causal, row-normalized) ---------- */
  function computeAttention(tokens) {
    var rnd = seeded(hashString(tokens.map(function (t) { return t.text; }).join("|")));
    var n = tokens.length;
    var m = [];
    for (var i = 0; i < n; i++) {
      var raw = [];
      for (var j = 0; j <= i; j++) {
        var base = i === j ? 1.9 : 1.3 * Math.exp(-(i - j) / 2.6);
        if (i !== j && tokens[j].text.toLowerCase() === tokens[i].text.toLowerCase()) base += 0.55;
        base *= 0.78 + rnd() * 0.44;
        raw.push(base);
      }
      var sum = raw.reduce(function (a, b) { return a + b; }, 0);
      m.push(raw.map(function (v) { return v / sum; }));
    }
    return m;
  }

  /* ---------- illustrative MoE router ---------- */
  function computeRouter(tokens) {
    var n = model.experts;
    var k = model.topK;
    return tokens.map(function (t) {
      var rnd = seeded(hashString(modelId + "::" + t.text + "::router"));
      var arr = [];
      for (var e = 0; e < n; e++) arr.push(rnd() * 0.9);
      var bias = hashString(modelId + "::" + t.text) % n;
      arr[bias] += 0.75;
      arr[(bias + 37) % n] += 0.45;
      if (k > 2) arr[(bias + 91) % n] += 0.3;
      var sum = arr.reduce(function (a, b) { return a + b; }, 0);
      var probs = arr.map(function (v) { return v / sum; });
      var top = probs
        .map(function (p, i) { return { i: i, p: p }; })
        .sort(function (a, b) { return b.p - a.p; })
        .slice(0, k);
      return { probs: probs, top: top };
    });
  }

  /* ---------- dom helpers ---------- */
  function clear(node) { while (node && node.firstChild) node.removeChild(node.firstChild); }
  function make(tag, cls, text) {
    var d = document.createElement(tag);
    if (cls) d.className = cls;
    if (text !== undefined) d.textContent = text;
    return d;
  }
  function esc(s) {
    return String(s).replace(/[&<>]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c];
    });
  }
  function fmt(s) {
    return esc(s).replace(/([A-Za-z])_([A-Za-z0-9]+)/g, "$1<sub>$2</sub>");
  }
  function setPhase(n) {
    $$(".arch-flowchip").forEach(function (c) {
      var p = Number(c.getAttribute("data-phase"));
      c.classList.toggle("active", p === n);
      c.classList.toggle("done", p < n && n > 0);
    });
  }
  function setStatus(node, text) {
    if (node) node.innerHTML = text;
  }
  function showTip(e, html) {
    if (!tooltip) return;
    tooltip.innerHTML = html;
    tooltip.style.left = e.clientX + "px";
    tooltip.style.top = e.clientY + "px";
    tooltip.classList.add("show");
  }
  function hideTip() { if (tooltip) tooltip.classList.remove("show"); }

  /* ---------- stage & lane definitions ---------- */
  function io(id, label, color, sub, eq) { return { kind: "io", id: id, label: label, color: color, sub: sub, eq: eq }; }
  function mx(id, label, shape, color, rows, cols, sub, eq) {
    return { kind: "matrix", id: id, label: label, shape: shape, color: color, rows: rows, cols: cols, sub: sub, eq: eq };
  }
  function cacheCard(id, label, color, sub, eq) { return { kind: "cache", id: id, label: label, color: color, sub: sub, eq: eq }; }
  function op(id, symbol, color, sub) { return { kind: "op", id: id, symbol: symbol, color: color, sub: sub }; }

  function buildAttnLanes(m) {
    if (m.attn === "mla") {
      return [
        {
          title: "KV lane · the compressed path — this is what the cache stores",
          stages: [
            io("h1", "hₜ", null, "token · " + m.dModel),
            op("rms1", "RMSNorm", "ink", "ḣ = RMSNorm(hₜ)"),
            mx("wdkv", "W_DKV", m.dModel + " → " + m.kvLatent, "wd", 4, 8, "down-projection", "c_KV = W_DKV · ḣ"),
            cacheCard("ckv", "c_KV", "wd", m.kvLatent + " dims · this is the KV cache"),
            mx("wuk", "W_UK", m.kvLatent + " → K", "wk", 3, 9, "up-projection · head i", "k_C = W_UK,ᵢ · c_KV"),
            io("kout", "K", "wk", m.heads + " heads"),
            mx("wuv", "W_UV", m.kvLatent + " → V", "wv", 3, 9, "up-projection · head i", "v_C = W_UV,ᵢ · c_KV"),
            io("vout", "V", "wv", m.heads + " heads")
          ]
        },
        {
          title: "Query lane · two-step projection",
          stages: [
            io("h2", "hₜ", null, "token · " + m.dModel),
            mx("wdq", "W_DQ", m.dModel + " → " + m.qLatent, "wd", 4, 6, "down-projection", "c_Q = W_DQ · hₜ"),
            io("cq", "c_Q", "wd", m.qLatent + " dims"),
            mx("wuq", "W_UQ", m.qLatent + " → Q", "wq", 3, 9, "up-projection · head i", "q_C = W_UQ,ᵢ · c_Q"),
            io("qout", "Q", "wq", m.heads + " heads")
          ]
        },
        {
          title: "Decoupled RoPE lane · small side vectors that carry position",
          stages: [
            io("cq2", "c_Q", "wd", m.qLatent + " dims"),
            mx("wqr", "W_QR", m.qLatent + " → " + m.rope, "wk", 2, 6, "rope query", "q_R = RoPE(W_QR · c_Q)"),
            op("ropeq", "⊕ RoPE", null, "rotary embedding"),
            io("qrout", "q_R", "wk", m.rope + " dims"),
            io("h3", "hₜ", null, "token · " + m.dModel),
            mx("wkr", "W_KR", m.dModel + " → " + m.rope, "wk", 2, 6, "rope key", "k_R = RoPE(W_KR · hₜ)"),
            op("ropek", "⊕ RoPE", null, "rotary embedding"),
            io("krout", "k_R", "wk", m.rope + " dims")
          ]
        },
        {
          title: "Output lane · heads are concatenated, projected back, residual added",
          stages: [
            op("concat", "⧉ concat", null, "[q_C|q_R] · [k_C|k_R] · v_C × 128 heads"),
            op("mha", "MHA", null, "O = softmax(QKᵀ/√d) · V"),
            mx("wo", "W_O", m.dModel + " → " + m.dModel, "ink", 3, 8, "output projection", "u_t = W_O · O"),
            op("resadd1", "⊕ + hₜ", null, "residual connection")
          ]
        }
      ];
    }
    return [
      {
        title: "Query lane · " + m.heads + " heads",
        stages: [
          io("h1", "hₜ", null, "token · " + m.dModel),
          mx("wq", "W_Q", m.dModel + " → Q", "wq", 4, 9, m.heads + " × " + m.headDim + " dims"),
          op("ropeq", "⊕ RoPE", null, "rotary embedding"),
          io("qout", "Q", "wq", m.heads + " heads")
        ]
      },
      {
        title: "KV lane · " + m.kvHeads + " heads shared by " + m.heads + " queries",
        stages: [
          io("h2", "hₜ", null, "token · " + m.dModel),
          mx("wk", "W_K", m.dModel + " → K", "wk", 3, 8, m.kvHeads + " × " + m.headDim + " dims"),
          op("ropek", "⊕ RoPE", null, "keys get position"),
          io("kout", "K", "wk", m.kvHeads + " heads"),
          mx("wv", "W_V", m.dModel + " → V", "wv", 3, 8, m.kvHeads + " × " + m.headDim + " dims"),
          io("vout", "V", "wv", m.kvHeads + " heads")
        ]
      }
    ];
  }

  function buildFfnLanes(m) {
    if (m.ffn === "dense") {
      return [
        {
          title: "SwiGLU feed-forward · every unit, every token",
          stages: [
            io("fh", "h′", null, "after attention · " + m.dModel),
            mx("wgate", "W_gate", m.dModel + " → " + m.ffnDim, "wf", 4, 8, "gate projection"),
            mx("wup", "W_up", m.dModel + " → " + m.ffnDim, "wf", 4, 8, "up projection"),
            op("swiglu", "silu ⊙", "wf", "silu(gate) · up"),
            mx("wdown", "W_down", m.ffnDim + " → " + m.dModel, "wf", 4, 8, "down projection"),
            io("fout", "h″", null, m.dModel)
          ]
        }
      ];
    }
    return [
      {
        title: "MoE block · RMSNorm → router → top-" + m.topK + " experts → weighted sum → residual",
        stages: [
          io("fu", "uₜ", null, "after attention · " + m.dModel),
          op("rms2", "RMSNorm", "ink", "stabilises the router input"),
          mx("wrouter", "W_R", m.dModel + " → " + m.experts, "wr", 3, 8, "router scores", "g = W_R · RMSNorm(uₜ)"),
          op("topk", "top-" + m.topK, "wr", "highest gates win"),
          op("shared", "N_s shared", "wv", m.shared ? "always active, gate = 1" : "no shared expert"),
          op("wsum", "Σ gᵢ · Eᵢ", "wr", "expert outputs, gate-weighted"),
          op("resadd2", "⊕ + uₜ", null, "residual connection")
        ]
      }
    ];
  }

  /* ---------- stage & lane rendering ---------- */
  function stageNode(st) {
    if (st.kind === "matrix") {
      var d = make("div", "arch-stage matrix");
      d.setAttribute("data-stage", st.id);
      d.style.setProperty("--mc", "var(--" + st.color + ")");
      d.setAttribute("data-rows", st.rows);
      d.setAttribute("data-cols", st.cols);
      var head = make("div", "st-head");
      var lab = make("span", "st-label");
      lab.innerHTML = fmt(st.label);
      head.appendChild(lab);
      head.appendChild(make("span", "st-shape", st.shape));
      d.appendChild(head);
      var grid = make("div", "mx");
      grid.style.gridTemplateColumns = "repeat(" + st.cols + ", 1fr)";
      for (var r = 0; r < st.rows; r++)
        for (var c = 0; c < st.cols; c++) grid.appendChild(make("i"));
      d.appendChild(grid);
      var out = make("div", "st-out");
      for (var s = 0; s < st.cols; s++) out.appendChild(make("i"));
      d.appendChild(out);
      if (st.sub) d.appendChild(make("div", "st-sub", st.sub));
      if (st.eq) d.appendChild(makeEq(st.eq));
      return d;
    }
    if (st.kind === "cache") {
      var c2 = make("div", "arch-stage cache");
      c2.setAttribute("data-stage", st.id);
      c2.style.setProperty("--mc", "var(--" + st.color + ")");
      var line = make("div", "st-line");
      var l2 = make("span", "st-label");
      l2.innerHTML = fmt(st.label);
      line.appendChild(l2);
      line.appendChild(make("span", "st-badge", "cached"));
      c2.appendChild(line);
      if (st.sub) c2.appendChild(make("div", "st-sub", st.sub));
      if (st.eq) c2.appendChild(makeEq(st.eq));
      return c2;
    }
    if (st.kind === "op") {
      var o = make("div", "arch-stage opcard");
      o.setAttribute("data-stage", st.id);
      if (st.color) o.style.setProperty("--mc", "var(--" + st.color + ")");
      o.appendChild(make("div", "st-symbol", st.symbol));
      if (st.sub) {
        var osub = make("div", "st-sub");
        osub.innerHTML = fmt(st.sub);
        o.appendChild(osub);
      }
      return o;
    }
    var s2 = make("div", "arch-stage io");
    s2.setAttribute("data-stage", st.id);
    if (st.color) s2.style.setProperty("--mc", "var(--" + st.color + ")");
    var l3 = make("div", "st-label");
    l3.innerHTML = fmt(st.label);
    s2.appendChild(l3);
    if (st.sub) s2.appendChild(make("div", "st-sub", st.sub));
    if (st.eq) s2.appendChild(makeEq(st.eq));
    return s2;
  }

  function makeEq(txt) {
    var d = make("div", "st-eq");
    d.innerHTML = fmt(txt);
    return d;
  }

  function renderLanes(container, lanes) {
    clear(container);
    lanes.forEach(function (lane) {
      var wrap = make("div", "arch-lane");
      wrap.appendChild(make("div", "arch-lane-title", lane.title));
      var flow = make("div", "arch-lane-flow");
      lane.stages.forEach(function (st, si) {
        if (si > 0) flow.appendChild(make("span", "arch-arrow", "▸"));
        flow.appendChild(stageNode(st));
      });
      wrap.appendChild(flow);
      container.appendChild(wrap);
    });
  }

  /* ---------- flow animation ---------- */
  async function fillMatrix(card, statusFn, tokenLabel) {
    var rows = Number(card.getAttribute("data-rows"));
    var cols = Number(card.getAttribute("data-cols"));
    var cells = $$(".mx i", card);
    var label = card.querySelector(".st-label").textContent;
    card.classList.add("active");
    for (var r = 0; r < rows; r++) {
      if (statusFn) statusFn(tokenLabel + " · " + label + " — row " + (r + 1) + "/" + rows);
      for (var c = 0; c < cols; c++) {
        cells[r * cols + c].classList.add("on");
        await wait(T.cell);
      }
      await wait(T.rowPause);
    }
    var outs = $$(".st-out i", card);
    for (var s = 0; s < outs.length; s++) {
      outs[s].classList.add("on");
      await wait(T.outSeg);
    }
    await wait(60);
    card.classList.remove("active");
    card.classList.add("done");
  }

  async function runLane(laneEl, statusFn, tokenLabel) {
    var parts = $$(".arch-arrow, .arch-stage", laneEl);
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i];
      if (p.classList.contains("arch-arrow")) {
        p.classList.add("lit");
        await wait(T.arrow);
      } else if (p.classList.contains("matrix")) {
        await fillMatrix(p, statusFn, tokenLabel);
      } else {
        p.classList.add("lit");
        if (statusFn) {
          var lab = p.querySelector(".st-label, .st-symbol");
          statusFn(tokenLabel + " · " + (lab ? lab.textContent.trim() : ""));
        }
        await wait(T.chip);
      }
    }
  }

  async function batchPass(laneEls, statusFn) {
    for (var li = 0; li < laneEls.length; li++) {
      var parts = $$(".arch-arrow, .arch-stage", laneEls[li]);
      for (var i = 0; i < parts.length; i++) {
        parts[i].classList.add("lit", "pulse");
      }
      await wait(T.batch);
      for (var j = 0; j < parts.length; j++) parts[j].classList.remove("pulse");
    }
    if (statusFn) statusFn("");
  }

  function tokenLabel(i) {
    return "t" + i + " · " + currentTokens[i].text;
  }

  /* ---------- renderers ---------- */
  function renderTokenStrip() {
    clear(el.tokens);
    currentTokens.forEach(function (t) {
      var chip = make("div", "arch-token");
      chip.appendChild(make("span", "tid", "#" + String(t.id).padStart(2, "0")));
      chip.appendChild(document.createTextNode(t.text));
      chip.setAttribute("data-id", t.id);
      el.tokens.appendChild(chip);
    });
  }

  function focusToken(i) {
    $$(".arch-token", el.tokens).forEach(function (c) {
      c.classList.toggle("focus", Number(c.getAttribute("data-id")) === i);
    });
  }

  function buildHeatmap() {
    clear(el.heat);
    var n = currentTokens.length;
    el.heat.style.gridTemplateColumns = "54px repeat(" + n + ", minmax(0, 1fr))";
    el.heat.appendChild(make("div", "axis", "q ↓ / k →"));
    for (var c = 0; c < n; c++) {
      var col = make("div", "axis col", currentTokens[c].text);
      el.heat.appendChild(col);
    }
    for (var i = 0; i < n; i++) {
      var rowLabel = make("div", "axis", "q" + i + " " + currentTokens[i].text);
      el.heat.appendChild(rowLabel);
      for (var j = 0; j < n; j++) {
        var cell = make("div", "hcell");
        cell.setAttribute("data-i", i);
        cell.setAttribute("data-j", j);
        if (j > i) {
          cell.classList.add("masked", "in");
          cell.textContent = "×";
        }
        el.heat.appendChild(cell);
      }
    }
  }

  function revealAttentionCell(i, j) {
    var cell = $('.hcell[data-i="' + i + '"][data-j="' + j + '"]', el.heat);
    if (!cell) return;
    var w = attention[i][j];
    var alpha = Math.min(0.94, 0.08 + w * 1.9);
    cell.style.setProperty("--a", alpha.toFixed(3));
    if (alpha > 0.55) cell.classList.add("strong");
    if (i === j) cell.classList.add("diag");
    cell.textContent = w.toFixed(2);
    var score = (Math.log(w) + 3.2).toFixed(2);
    var html = "q" + i + " <b>" + esc(currentTokens[i].text) +
      "</b> ← k" + j + " <b>" + esc(currentTokens[j].text) + "</b><br>" +
      "<span style='opacity:.6'>weight " + w.toFixed(3) + " · score " + score + "</span>";
    cell.onmousemove = function (e) { showTip(e, html); };
    cell.onmouseleave = hideTip;
    cell.classList.add("in");
  }

  function updateFocus(i, upto) {
    el.focusToken.textContent = "q" + i + " · " + currentTokens[i].text;
    clear(el.focusBars);
    var pairs = [];
    for (var j = 0; j <= upto; j++) pairs.push({ j: j, w: attention[i][j] });
    pairs.sort(function (a, b) { return b.w - a.w; });
    pairs.slice(0, 4).forEach(function (p) {
      var row = make("div", "fc-row");
      row.appendChild(make("span", "fc-name", currentTokens[p.j].text));
      var track = make("span", "fc-bar");
      var fill = make("i");
      fill.style.width = Math.min(100, p.w * 180) + "%";
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(make("span", "fc-w", p.w.toFixed(2)));
      el.focusBars.appendChild(row);
    });
  }

  function buildExpertMap() {
    clear(el.expertMap);
    var n = model.experts;
    el.expertMap.style.gridTemplateColumns = "34px repeat(" + n + ", minmax(0, 1fr))";
    el.expertMap.appendChild(make("div", "elabel", "tok ↓"));
    for (var e = 0; e < n; e++) el.expertMap.appendChild(make("div", "elabel", ""));
    currentTokens.forEach(function (t, i) {
      el.expertMap.appendChild(make("div", "elabel", "t" + i));
      for (var e2 = 0; e2 < n; e2++) {
        var cell = make("div", "ecell");
        cell.setAttribute("data-i", i);
        cell.setAttribute("data-e", e2);
        el.expertMap.appendChild(cell);
      }
    });
  }

  function renderRouterBars(row) {
    clear(el.routerBars);
    row.top.forEach(function (o, rank) {
      var rb = make("div", "arch-rb" + (rank === 0 ? " lead" : ""));
      rb.appendChild(make("span", "rb-id", "E" + String(o.i).padStart(3, "0")));
      var track = make("span", "rb-track");
      var fill = make("i", "rb-fill");
      fill.style.width = Math.min(100, o.p * 420) + "%";
      track.appendChild(fill);
      rb.appendChild(track);
      rb.appendChild(make("span", "rb-w", o.p.toFixed(3)));
      el.routerBars.appendChild(rb);
    });
  }

  function revealExpertRow(i) {
    var row = router[i];
    var topSet = {};
    row.top.forEach(function (o, rank) {
      topSet[o.i] = { gate: o.p, rank: rank };
    });
    row.probs.forEach(function (p, e) {
      var cell = $('.ecell[data-i="' + i + '"][data-e="' + e + '"]', el.expertMap);
      if (!cell) return;
      if (topSet[e]) {
        cell.classList.add("on");
        if (topSet[e].rank === 0) cell.classList.add("lead");
        cell.onmousemove = function (ev) {
          showTip(ev, "token <b>" + esc(currentTokens[i].text) + "</b> → expert E" +
            String(e).padStart(3, "0") + " · gate " + p.toFixed(4));
        };
        cell.onmouseleave = hideTip;
      }
    });
    renderRouterBars(row);
  }

  var CANDIDATES = [
    { t: " Paris", p: 0.31 }, { t: " the", p: 0.19 }, { t: " city", p: 0.12 },
    { t: " and", p: 0.09 }, { t: " beautiful", p: 0.07 }, { t: ".", p: 0.05 }
  ];
  function renderDecode() {
    var rnd = seeded(hashString(currentTokens.map(function (t) { return t.text; }).join("|") + "decode"));
    clear(el.candidates);
    CANDIDATES.forEach(function (c) {
      var p = c.p * (0.8 + rnd() * 0.4);
      var d = make("span", "arch-cand");
      d.appendChild(make("b", null, c.t.trim() || "␣"));
      d.appendChild(document.createTextNode(" " + p.toFixed(2)));
      el.candidates.appendChild(d);
    });
    el.nextToken.textContent = CANDIDATES[0].t;
    el.nextToken.classList.add("in");
  }

  /* ---------- model-dependent copy ---------- */
  function renderStats() {
    clear(el.stats);
    model.stats.forEach(function (s) {
      var d = make("div", "arch-stat");
      d.appendChild(make("div", "val", s[0]));
      d.appendChild(make("div", "lbl", s[1]));
      el.stats.appendChild(d);
    });
  }

  function savingsText(m) {
    var factor = Math.round(m.mhaCache / m.cache);
    if (m.attn === "mla") {
      return "In this simplified view " + m.name + " stores <b>~" + factor + "×</b> fewer cached values per token than full MHA. " +
        "The DeepSeek-V2 paper reports a <b>93.3%</b> KV-cache reduction and up to <b>5.76×</b> higher generation throughput.";
    }
    return m.name + " keeps <b>~" + factor + "×</b> fewer cached values per token: " + m.kvHeads +
      " KV heads serve all " + m.heads + " query heads. Quality stays close to MHA at a fraction of the memory traffic.";
  }

  function updateCompare() {
    el.mhaCount.textContent = model.mhaCache.toLocaleString("en-US");
    el.modelCount.textContent = model.cache.toLocaleString("en-US");
    el.modelCacheTitle.textContent = (model.attn === "mla" ? "MLA" : "GQA") + " · KV cache / token / layer";
    el.modelCacheSub.textContent = model.cacheSub;
    el.mhaSub.textContent = model.mhaSub;
    el.savings.innerHTML = savingsText(model);
    el.barMha.style.width = "100%";
    el.barModel.style.width = (model.cache / model.mhaCache * 100).toFixed(2) + "%";
  }

  /* ---------- reset ---------- */
  function resetFlow(container) {
    $$(".arch-stage", container).forEach(function (n) {
      n.classList.remove("lit", "active", "done", "pulse");
    });
    $$(".arch-arrow", container).forEach(function (n) { n.classList.remove("lit"); });
    $$(".mx i", container).forEach(function (n) { n.classList.remove("on"); });
    $$(".st-out i", container).forEach(function (n) { n.classList.remove("on"); });
  }

  function resetVisuals() {
    clear(el.tokens);
    el.tokens.appendChild(make("span", "arch-empty", "// type a prompt and press Run prefill"));
    resetFlow(el.flow);
    resetFlow(el.ffnFlow);
    clear(el.heat);
    clear(el.expertMap);
    clear(el.focusBars);
    clear(el.routerBars);
    clear(el.candidates);
    el.focusToken.textContent = "—";
    el.nextToken.textContent = "";
    el.nextToken.classList.remove("in");
    el.barMha.style.width = "100%";
    el.barModel.style.width = (model.cache / model.mhaCache * 100).toFixed(2) + "%";
    setStatus(el.flowStatus, "");
    setStatus(el.ffnStatus, "");
    setPhase(0);
  }

  /* ---------- phase animations ---------- */
  async function phaseTokenize() {
    setPhase(1);
    renderTokenStrip();
    await wait(140);
    var chips = $$(".arch-token", el.tokens);
    for (var i = 0; i < chips.length; i++) {
      chips[i].classList.add("in");
      await wait(110);
    }
    await wait(200);
  }

  async function phaseWeights() {
    setPhase(2);
    var lanes = $$(".arch-lane", el.flow);
    await wait(160);
    var t0 = currentTokens.length ? tokenLabel(0) : "t0";
    for (var li = 0; li < lanes.length; li++) {
      await runLane(lanes[li], function (s) { setStatus(el.flowStatus, s); }, t0);
      await wait(T.laneGap);
    }
    if (currentTokens.length > 1) {
      setStatus(el.flowStatus,
        "t1–t" + (currentTokens.length - 1) + " · same weights, batch pass");
      await batchPass(lanes);
    }
    await wait(200);
  }

  async function phaseAttention() {
    setPhase(3);
    buildHeatmap();
    await wait(220);
    for (var i = 0; i < currentTokens.length; i++) {
      focusToken(i);
      for (var j = 0; j <= i; j++) {
        revealAttentionCell(i, j);
        await wait(T.heatCell);
      }
      updateFocus(i, i);
      await wait(T.heatRow);
    }
    await wait(260);
  }

  async function phaseFfn() {
    setPhase(4);
    var lanes = $$(".arch-lane", el.ffnFlow);
    await wait(160);
    var t0 = currentTokens.length ? tokenLabel(0) : "t0";
    var status = function (s) { setStatus(el.ffnStatus, s); };
    for (var li = 0; li < lanes.length; li++) {
      await runLane(lanes[li], status, t0);
    }
    if (model.ffn === "dense") {
      if (currentTokens.length > 1) {
        status("t1–t" + (currentTokens.length - 1) + " · dense FFN runs for every token");
        await batchPass(lanes, status);
      }
    } else {
      buildExpertMap();
      await wait(180);
      for (var i = 0; i < currentTokens.length; i++) {
        focusToken(i);
        revealExpertRow(i);
        await wait(T.moeRow);
      }
    }
    await wait(220);
  }

  async function phaseDecode() {
    setPhase(5);
    renderDecode();
    el.barMha.style.width = "100%";
    el.barModel.style.width = (model.cache / model.mhaCache * 100).toFixed(2) + "%";
    await wait(700);
  }

  /* ---------- orchestrator ---------- */
  async function runTo(target) {
    generation++;
    var g = generation;
    paused = false;
    el.pause.textContent = "❚❚ Pause";
    currentTokens = tokenize(el.prompt.value.trim() || "The capital of France is");
    if (!currentTokens.length) currentTokens = tokenize("hello world");
    attention = computeAttention(currentTokens);
    router = computeRouter(currentTokens);
    resetVisuals();
    var phases = [phaseTokenize, phaseWeights, phaseAttention, phaseFfn, phaseDecode];
    try {
      for (var p = 0; p < target; p++) {
        if (g !== generation) return;
        await phases[p]();
      }
    } catch (e) {
      if (e !== CANCELLED) console.error(e);
    }
  }

  /* ---------- model selection ---------- */
  function selectModel(id, autorun) {
    modelId = id;
    model = MODELS[id];
    if (el.selectName) el.selectName.textContent = model.name;
    if (el.selectMeta) el.selectMeta.textContent = model.meta;
    $$(".arch-option").forEach(function (o) {
      var on = o.getAttribute("data-model") === id;
      o.classList.toggle("selected", on);
      o.setAttribute("aria-selected", on ? "true" : "false");
    });
    renderStats();
    el.flowTitle.textContent = model.flowTitle;
    el.flowFoot.innerHTML = model.flowFoot;
    el.ffnTitle.textContent = model.ffn === "dense"
      ? "Feed-forward — dense SwiGLU"
      : "Feed-forward — MoE routing";
    renderLanes(el.flow, buildAttnLanes(model));
    renderLanes(el.ffnFlow, buildFfnLanes(model));
    var moe = model.ffn === "moe";
    el.moeWrap.style.display = moe ? "" : "none";
    el.denseNote.style.display = moe ? "none" : "";
    el.moeNote.textContent = moe ? model.moeNote : "";
    el.denseNoteText.textContent = moe ? "" : model.denseNote;
    updateCompare();
    currentTokens = [];
    resetVisuals();
    if (autorun) runTo(5);
  }

  /* ---------- init ---------- */
  function init() {
    el.prompt = $("#arch-prompt");
    el.run = $("#arch-run");
    el.pause = $("#arch-pause");
    el.reset = $("#arch-reset");
    el.speed = $("#arch-speed");
    el.speedVal = $("#arch-speed-val");
    el.tokens = $("#arch-tokens");
    el.flow = $("#arch-flow");
    el.flowTitle = $("#arch-flow-title");
    el.flowStatus = $("#arch-flow-status");
    el.flowFoot = $("#arch-flow-foot");
    el.heat = $("#arch-heat");
    el.focusToken = $("#arch-focus-token");
    el.focusBars = $("#arch-focus-bars");
    el.ffnFlow = $("#arch-ffn-flow");
    el.ffnTitle = $("#arch-ffn-title");
    el.ffnStatus = $("#arch-ffn-status");
    el.moeWrap = $("#arch-moe-wrap");
    el.expertMap = $("#arch-expert-map");
    el.routerBars = $("#arch-router-bars");
    el.moeNote = $("#arch-moe-note");
    el.denseNote = $("#arch-dense-note");
    el.denseNoteText = $("#arch-dense-note-text");
    el.nextToken = $("#arch-nexttoken");
    el.candidates = $("#arch-candidates");
    el.mhaCount = $("#arch-mha-count");
    el.modelCount = $("#arch-model-count");
    el.mhaSub = $("#arch-mha-sub");
    el.modelCacheTitle = $("#arch-model-cache-title");
    el.modelCacheSub = $("#arch-model-cache-sub");
    el.barMha = $("#arch-bar-mha");
    el.barModel = $("#arch-bar-model");
    el.savings = $("#arch-savings");
    el.stats = $("#arch-stats");
    el.tokenCount = $("#arch-token-count");
    tooltip = $("#arch-tooltip");
    if (!el.prompt || !el.flow) return;

    /* model dropdown */
    el.select = $("#arch-select");
    el.selectBtn = $("#arch-select-btn");
    el.selectMenu = $("#arch-select-menu");
    el.selectName = $("#arch-select-name");
    el.selectMeta = $("#arch-select-meta");

    function closeSelect() {
      el.select.classList.remove("open");
      el.selectMenu.hidden = true;
      el.selectBtn.setAttribute("aria-expanded", "false");
    }
    el.selectBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      var open = el.select.classList.toggle("open");
      el.selectMenu.hidden = !open;
      el.selectBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    document.addEventListener("click", function (e) {
      if (el.select.classList.contains("open") && !el.select.contains(e.target)) closeSelect();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeSelect();
    });
    $$(".arch-option").forEach(function (o) {
      o.addEventListener("click", function () {
        closeSelect();
        selectModel(o.getAttribute("data-model"), true);
      });
    });

    el.run.addEventListener("click", function () { runTo(5); });
    el.pause.addEventListener("click", function () {
      paused = !paused;
      el.pause.textContent = paused ? "▶ Resume" : "❚❚ Pause";
    });
    el.reset.addEventListener("click", function () {
      generation++;
      paused = false;
      el.pause.textContent = "❚❚ Pause";
      currentTokens = [];
      resetVisuals();
    });
    el.speed.addEventListener("input", function () {
      speed = Number(el.speed.value);
      el.speedVal.textContent = speed.toFixed(1) + "×";
    });
    el.prompt.addEventListener("input", function () {
      var n = tokenize(el.prompt.value.trim()).length;
      el.tokenCount.textContent = n + " / " + MAX_TOKENS + " tokens";
    });
    $$(".arch-preset").forEach(function (b) {
      b.addEventListener("click", function () {
        el.prompt.value = b.getAttribute("data-prompt");
        el.prompt.dispatchEvent(new Event("input"));
        runTo(5);
      });
    });
    $$(".arch-flowchip").forEach(function (c) {
      c.addEventListener("click", function () { runTo(Number(c.getAttribute("data-phase"))); });
    });
    el.prompt.dispatchEvent(new Event("input"));
    selectModel("dsv2", false);
    setTimeout(function () { runTo(5); }, 700);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
