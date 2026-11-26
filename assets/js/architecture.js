/* ============================================================
   Prefill Lab — interactive DeepSeek-V2 style prefill explorer
   No dependencies. All weights are illustrative / deterministic.
   ============================================================ */
(function () {
  "use strict";

  var MAX_TOKENS = 12;
  var N_EXPERTS = 160;
  var TOP_K = 6;
  var CANCELLED = {};

  var $ = function (s, root) { return (root || document).querySelector(s); };
  var $$ = function (s, root) { return Array.prototype.slice.call((root || document).querySelectorAll(s)); };

  var el = {};
  var generation = 0;
  var paused = false;
  var speed = 1;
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
    return tokens.map(function (t) {
      var rnd = seeded(hashString(t.text + "::router"));
      var arr = [];
      for (var e = 0; e < N_EXPERTS; e++) arr.push(rnd() * 0.9);
      var bias = hashString(t.text) % N_EXPERTS;
      arr[bias] += 0.75;
      arr[(bias + 37) % N_EXPERTS] += 0.45;
      arr[(bias + 91) % N_EXPERTS] += 0.3;
      var sum = arr.reduce(function (a, b) { return a + b; }, 0);
      var probs = arr.map(function (v) { return v / sum; });
      var top = probs
        .map(function (p, i) { return { i: i, p: p }; })
        .sort(function (a, b) { return b.p - a.p; })
        .slice(0, TOP_K);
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
  function setPhase(n) {
    $$(".arch-flowchip").forEach(function (c) {
      var p = Number(c.getAttribute("data-phase"));
      c.classList.toggle("active", p === n);
      c.classList.toggle("done", p < n);
    });
  }
  function showTip(e, html) {
    if (!tooltip) return;
    tooltip.innerHTML = html;
    tooltip.style.left = e.clientX + "px";
    tooltip.style.top = e.clientY + "px";
    tooltip.classList.add("show");
  }
  function hideTip() { if (tooltip) tooltip.classList.remove("show"); }

  /* ---------- reset all visuals ---------- */
  function resetVisuals() {
    clear(el.tokens);
    el.tokens.appendChild(make("span", "arch-empty", "// type a prompt and press Run prefill"));
    $$(".arch-node").forEach(function (n) { n.classList.remove("lit"); });
    $$(".arch-arrow").forEach(function (n) { n.classList.remove("lit"); });
    clear(el.heat);
    clear(el.expertMap);
    clear(el.focusBars);
    clear(el.routerBars);
    clear(el.candidates);
    el.focusToken.textContent = "—";
    el.nextToken.textContent = "";
    el.nextToken.classList.remove("in");
    el.barMha.style.width = "100%";
    el.barMla.style.width = "2%";
    setPhase(0);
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
    // header corner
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
    var alpha = Math.min(0.92, 0.07 + w * 1.75);
    var color = i === j ? "167,139,250" : "56,225,255";
    cell.style.background = "rgba(" + color + "," + alpha.toFixed(3) + ")";
    if (i === j) cell.classList.add("diag");
    cell.textContent = w.toFixed(2);
    var score = (Math.log(w) + 3.2).toFixed(2);
    var html = "q<span style='color:#38e1ff'>" + i + "</span> <b>" + esc(currentTokens[i].text) +
      "</b> ← k<span style='color:#ff6ba9'>" + j + "</span> <b>" + esc(currentTokens[j].text) + "</b><br>" +
      "<span style='color:#8b95ab'>score " + score + " · weight " + w.toFixed(3) + "</span>";
    cell.onmousemove = function (e) { showTip(e, html); };
    cell.onmouseleave = hideTip;
    cell.classList.add("in");
  }

  function esc(s) {
    return String(s).replace(/[&<>]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c];
    });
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
    el.expertMap.style.gridTemplateColumns = "34px repeat(" + N_EXPERTS + ", minmax(0, 1fr))";
    el.expertMap.appendChild(make("div", "elabel", "tok ↓"));
    for (var e = 0; e < N_EXPERTS; e++) el.expertMap.appendChild(make("div", "elabel", ""));
    currentTokens.forEach(function (t, i) {
      el.expertMap.appendChild(make("div", "elabel", "t" + i));
      for (var e = 0; e < N_EXPERTS; e++) {
        var cell = make("div", "ecell");
        cell.setAttribute("data-i", i);
        cell.setAttribute("data-e", e);
        el.expertMap.appendChild(cell);
      }
    });
  }

  function revealExpertRow(i) {
    var row = router[i];
    var topSet = {};
    row.top.forEach(function (o) { topSet[o.i] = true; });
    row.probs.forEach(function (p, e) {
      var cell = $('.ecell[data-i="' + i + '"][data-e="' + e + '"]', el.expertMap);
      if (!cell) return;
      if (topSet[e]) {
        cell.classList.add("on");
        var alpha = Math.min(1, 0.35 + p * 9);
        cell.style.background = "rgba(251,191,36," + alpha.toFixed(2) + ")";
        cell.onmousemove = function (ev) {
          showTip(ev, "token <b>" + esc(currentTokens[i].text) + "</b> → expert E" +
            String(e).padStart(3, "0") + " · gate " + p.toFixed(4));
        };
        cell.onmouseleave = hideTip;
      }
    });
    clear(el.routerBars);
    row.top.forEach(function (o, rank) {
      var rb = make("div", "arch-rb" + (rank === 0 ? " top" : ""));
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

  async function phaseProject() {
    setPhase(2);
    var order = [
      ["h", "a1"], ["down", "a2"], ["latent", "a3"],
      ["upk", "a4"], ["k", "a5"], ["upv", "a6"], ["v", "a6b"], ["rope", "a7"]
    ];
    for (var i = 0; i < currentTokens.length; i++) {
      focusToken(i);
      for (var s = 0; s < order.length; s++) {
        var node = $('.arch-node[data-node="' + order[s][0] + '"]');
        if (node) node.classList.add("lit");
        var arrow = $('.arch-arrow[data-arrow="' + order[s][1] + '"]');
        if (arrow) arrow.classList.add("lit");
        await wait(i === 0 ? 150 : 85);
        if (node) node.classList.remove("lit");
        if (arrow) arrow.classList.remove("lit");
      }
    }
    $$(".arch-node").forEach(function (n) { n.classList.add("lit"); });
    await wait(380);
    $$(".arch-node").forEach(function (n) { n.classList.remove("lit"); });
  }

  async function phaseAttention() {
    setPhase(3);
    buildHeatmap();
    await wait(220);
    for (var i = 0; i < currentTokens.length; i++) {
      focusToken(i);
      for (var j = 0; j <= i; j++) {
        revealAttentionCell(i, j);
        await wait(95);
      }
      updateFocus(i, i);
      await wait(180);
    }
    await wait(260);
  }

  async function phaseMoe() {
    setPhase(4);
    buildExpertMap();
    await wait(200);
    for (var i = 0; i < currentTokens.length; i++) {
      focusToken(i);
      revealExpertRow(i);
      await wait(230);
    }
    await wait(220);
  }

  async function phaseDecode() {
    setPhase(5);
    renderDecode();
    el.barMha.style.width = "100%";
    el.barMla.style.width = "1.8%";
    await wait(650);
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
    var phases = [phaseTokenize, phaseProject, phaseAttention, phaseMoe, phaseDecode];
    try {
      for (var p = 0; p < target; p++) {
        if (g !== generation) return;
        await phases[p]();
      }
    } catch (e) {
      if (e !== CANCELLED) console.error(e);
    }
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
    el.heat = $("#arch-heat");
    el.focusToken = $("#arch-focus-token");
    el.focusBars = $("#arch-focus-bars");
    el.expertMap = $("#arch-expert-map");
    el.routerBars = $("#arch-router-bars");
    el.nextToken = $("#arch-nexttoken");
    el.candidates = $("#arch-candidates");
    el.barMha = $("#arch-bar-mha");
    el.barMla = $("#arch-bar-mla");
    el.tokenCount = $("#arch-token-count");
    tooltip = $("#arch-tooltip");
    if (!el.prompt) return;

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
    resetVisuals();
    setTimeout(function () { runTo(5); }, 700);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
