"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const ns = "http://www.w3.org/2000/svg";
  // Color per model, marker shape per context, hollow marker for 3 layers
  // Validated categorical slots (light and dark steps live in viewer.css)
  const modelColors = {"DTQN-kNN": "var(--series-1)", "DTQN": "var(--series-2)", "DRQN": "var(--series-3)", "DQN": "var(--series-4)", "DTQN-kNN-cached": "var(--series-3)"};
  const shapes = ["circle", "square", "triangle", "diamond"];
  let data = null, task = null, view = "final", metric = "success", shown = new Set(), pinned = false;

  const node = (tag, value, cls) => { const item = document.createElement(tag); if (value !== undefined) item.textContent = value; if (cls) item.className = cls; return item; };
  const svg = (tag, attrs, value) => {
    const item = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, val]) => {
      if (typeof val === "string" && val.startsWith("var(")) item.style.setProperty(key, val);
      else item.setAttribute(key, String(val));
    });
    if (value !== undefined) item.textContent = value;
    return item;
  };
  const fmt = value => Number.isFinite(value) ? value.toFixed(2) : "–";
  const colorOf = config => modelColors[config.model] || "var(--map-muted)";
  const subtitle = config => config.model === "DQN" ? "memoryless" : `context ${config.context} · ${config.layers} layers`;
  const shapeOf = (config, contexts) => shapes[Math.max(0, contexts.indexOf(config.context)) % shapes.length];
  const finalOf = (config, m) => { const series = config[m]; const last = series.mean.length - 1; return {mean: series.mean[last], interval: series.interval[last], seeds: Object.values(series.seeds).map(values => values[last]).filter(Number.isFinite)}; };
  const randomOf = m => task.random?.[m];

  function marker(shape, x, y, size, fill, stroke, hollow) {
    // Filled markers get a surface ring so overlapping marks stay separate
    const common = {fill: hollow ? "var(--surface)" : fill, stroke: hollow ? fill : stroke, "stroke-width": 2};
    if (shape === "square") return svg("rect", {...common, x: x - size, y: y - size, width: size * 2, height: size * 2});
    if (shape === "triangle") return svg("path", {...common, d: `M${x} ${y - size * 1.2}L${x + size * 1.1} ${y + size * .8}L${x - size * 1.1} ${y + size * .8}Z`});
    if (shape === "diamond") return svg("path", {...common, d: `M${x} ${y - size * 1.3}L${x + size * 1.2} ${y}L${x} ${y + size * 1.3}L${x - size * 1.2} ${y}Z`});
    return svg("circle", {...common, cx: x, cy: y, r: size});
  }

  // ---------- URL state ----------
  function readHash() {
    const state = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
    if (["final", "curve"].includes(state.v)) view = state.v;
    if (["success", "return"].includes(state.m)) metric = state.m;
    if (state.r) $("show-random").checked = state.r !== "0";
    return state;
  }
  function writeHash() {
    const state = new URLSearchParams({t: task.id, v: view, m: metric, r: $("show-random").checked ? 1 : 0, s: [...shown].join(",")});
    history.replaceState(null, "", `#${state}`);
  }
  function defaultShown(item) {
    // T-Maze has many configurations: start with the main comparison
    const main = item.configurations.filter(c => (c.model === "DTQN-kNN" || c.model === "DTQN") && c.layers === 2);
    return new Set((main.length ? main : item.configurations).map(c => c.id));
  }

  // ---------- controls ----------
  function selectTask(id, keepShown) {
    task = data.tasks.find(item => item.id === id) || data.tasks[0];
    if (!keepShown) shown = defaultShown(task);
    $("task-chips").querySelectorAll("button").forEach(button => button.setAttribute("aria-pressed", button.dataset.task === task.id));
    renderList(); render();
  }
  function renderList() {
    const contexts = [...new Set(task.configurations.map(c => c.context))].sort((a, b) => a - b);
    $("config-list").replaceChildren(...task.configurations.map(config => {
      const row = node("div", undefined, "config-row"), label = node("label", undefined, "check");
      const box = node("input"); box.type = "checkbox"; box.checked = shown.has(config.id);
      box.onchange = () => { box.checked ? shown.add(config.id) : shown.delete(config.id); render(); };
      const swatch = svg("svg", {viewBox: "0 0 20 20", width: 18, height: 18, "aria-hidden": true});
      swatch.append(marker(shapeOf(config, contexts), 10, 10, 6, colorOf(config), colorOf(config), config.layers === 3));
      const final = finalOf(config, metric);
      label.append(box, swatch, node("span", config.name));
      const meta = node("div", undefined, "config-meta");
      meta.append(node("span", `${fmt(final.mean)} · ${final.seeds.length} seeds`, "mono"));
      if (config.episodes) {
        const link = node("a", "Episodes →", "episodes-link");
        link.href = `index.html#${new URLSearchParams({e: config.episodes.e, r: config.episodes.r})}`;
        meta.append(link);
      }
      row.append(label, meta);
      return row;
    }));
    $("config-count").textContent = `${shown.size} / ${task.configurations.length}`;
  }

  // ---------- reading ----------
  function reading(configs) {
    if (!configs.length) return "Select at least one model.";
    const final = c => ({c, ...finalOf(c, metric)});
    const compare = (a, b) => a.interval[0] > b.interval[1] ? "clearly higher" : a.interval[1] < b.interval[0] ? "clearly lower" : "intervals overlap, no clear difference";
    const parts = [];
    // The paper's comparison: DTQN-kNN against DTQN with the same context and layers
    for (const knn of configs.filter(c => c.model === "DTQN-kNN")) {
      const base = configs.find(c => c.model === "DTQN" && c.context === knn.context && c.layers === knn.layers);
      if (!base) continue;
      const a = final(knn), b = final(base);
      parts.push(`Context ${knn.context}, ${knn.layers} layers: DTQN-kNN ${fmt(a.mean)} vs DTQN ${fmt(b.mean)} (${compare(a, b)}).`);
    }
    if (!parts.length) {
      const sorted = configs.map(final).sort((x, y) => y.mean - x.mean);
      parts.push(`Best: ${sorted[0].c.name}, ${fmt(sorted[0].mean)} [${fmt(sorted[0].interval[0])}, ${fmt(sorted[0].interval[1])}].`);
    }
    const chance = metric === "success" ? (task.random?.guess ?? task.random?.success) : task.random?.return;
    if (Number.isFinite(chance)) {
      const finals = configs.map(final), above = finals.filter(f => f.interval[0] > chance).length, below = finals.filter(f => f.interval[1] < chance).length;
      const reference = task.random?.guess !== undefined && metric === "success" ? "a coin flip at the junction" : "the random policy";
      parts.push(`${above} of ${finals.length} shown models are clearly above ${reference} (${fmt(chance)})${below ? `, ${below} clearly below` : ""}.`);
    }
    return parts.join(" ");
  }

  // ---------- chart ----------
  // Charts are drawn at the container's pixel size, so text keeps its size on any screen
  function showTooltip(event, title, rows) {
    const box = $("tooltip"), wrap = $("chart").parentElement.getBoundingClientRect();
    box.replaceChildren(node("strong", title), ...rows.map(row => {
      const line = node("span", undefined, "tip-row");
      if (row.color) { const dot = node("i", undefined, "tip-dot"); dot.style.background = row.color; line.append(dot); }
      line.append(node("span", row.text)); return line;
    }));
    box.hidden = false;
    const x = Math.min(event.clientX - wrap.left + 14, wrap.width - box.offsetWidth - 4);
    const y = Math.max(4, event.clientY - wrap.top - box.offsetHeight - 12);
    box.style.left = `${Math.max(4, x)}px`; box.style.top = `${y}px`;
  }
  function hideTooltip() { if (!pinned) $("tooltip").hidden = true; }
  function hoverable(element, title, rows) {
    element.style.cursor = "pointer";
    element.addEventListener("pointermove", event => { if (!pinned) showTooltip(event, title, rows); });
    element.addEventListener("pointerleave", hideTooltip);
    element.addEventListener("click", event => { event.stopPropagation(); pinned = true; showTooltip(event, title, rows); });
    return element;
  }
  // A halo in the surface color keeps labels readable over grid and reference lines
  const text = (x, y, value, size, fill, extra = {}) => svg("text", {x, y, "font-size": size, fill, "font-family": "system-ui, sans-serif", stroke: "var(--scene-bg)", "stroke-width": 3, "paint-order": "stroke", "stroke-linejoin": "round", ...extra}, value);
  function references() {
    if (!$("show-random").checked) return [];
    const lines = [];
    if (Number.isFinite(randomOf(metric))) lines.push({value: randomOf(metric), name: "random policy"});
    if (metric === "success" && Number.isFinite(task.random?.guess)) lines.push({value: task.random.guess, name: "coin flip at junction"});
    return lines;
  }
  function valueRange(values) {
    const low = Math.min(0, ...values), high = Math.max(1, ...values);
    return [low, high];
  }
  function ticksBetween(low, high) {
    return [0, .25, .5, .75, 1].filter(t => t >= low - 1e-9 && t <= high + 1e-9);
  }
  function renderFinal(chart, configs, contexts, width) {
    const narrow = width < 560, refs = references();
    const labelWidth = narrow ? 0 : Math.min(260, Math.max(170, width * .3));
    // One line per reference label above the plot, so labels never collide
    const x0 = narrow ? 10 : labelWidth + 16, x1 = width - 18, top = 14 + refs.length * 14;
    const rowHeight = narrow ? 64 : 48, axisGap = 30, height = top + configs.length * rowHeight + axisGap;
    const values = configs.flatMap(c => { const f = finalOf(c, metric); return [f.interval[0], f.interval[1], ...f.seeds]; }).concat(refs.map(r => r.value));
    const [low, high] = valueRange(values), scale = v => x0 + (v - low) / (high - low) * (x1 - x0);
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`); chart.setAttribute("height", height);
    const plotBottom = top + configs.length * rowHeight;
    for (const t of ticksBetween(low, high)) {
      chart.append(svg("line", {x1: scale(t), y1: top - 6, x2: scale(t), y2: plotBottom, stroke: "var(--line-soft)", "stroke-width": 1}));
      chart.append(text(scale(t), plotBottom + 18, t.toFixed(2), 11, "var(--muted)", {"text-anchor": t === 0 ? "start" : t === 1 ? "end" : "middle"}));
    }
    refs.forEach((ref, i) => {
      const x = scale(ref.value);
      chart.append(svg("line", {x1: x, y1: top - 6, x2: x, y2: plotBottom, stroke: "var(--map-muted)", "stroke-width": 1.5, "stroke-dasharray": "5 4"}));
      const anchor = x > x1 - 120 ? "end" : x < x0 + 40 ? "start" : "middle";
      chart.append(text(x, top - 10 - (refs.length - 1 - i) * 14, `${ref.name} ${fmt(ref.value)}`, 11, "var(--muted)", {"text-anchor": anchor}));
    });
    configs.forEach((config, i) => {
      const rowTop = top + i * rowHeight, y = narrow ? rowTop + 42 : rowTop + rowHeight / 2;
      const color = colorOf(config), f = finalOf(config, metric), shape = shapeOf(config, contexts), hollow = config.layers === 3;
      if (i % 2 === 0) chart.append(svg("rect", {x: 0, y: rowTop, width, height: rowHeight, fill: "var(--surface-2)", opacity: .5}));
      const labelX = narrow ? x0 : 0, labelY = narrow ? rowTop + 16 : y - 3;
      const name = text(labelX, labelY, config.model, 13, "var(--text)", {"font-weight": 600});
      chart.append(name);
      // On narrow screens the subtitle follows the measured name on the same line
      chart.append(text(labelX + (narrow ? name.getComputedTextLength() + 8 : 0), narrow ? labelY : y + 13, subtitle(config), 11, "var(--muted)"));
      const seeds = Object.keys(config[metric].seeds);
      f.seeds.forEach((value, s) => chart.append(hoverable(svg("circle", {cx: scale(value), cy: y + ((s % 3) - 1) * 7, r: 3.5, fill: color, "fill-opacity": .45}), config.name, [{text: `Seed ${seeds[s]}: ${fmt(value)}`}])));
      chart.append(svg("line", {x1: scale(f.interval[0]), y1: y, x2: scale(f.interval[1]), y2: y, stroke: color, "stroke-width": 4, "stroke-linecap": "round", "stroke-opacity": .7}));
      chart.append(marker(shape, scale(f.mean), y, 7, color, "var(--surface)", hollow));
      // Hit target larger than the mark
      chart.append(hoverable(svg("circle", {cx: scale(f.mean), cy: y, r: 16, fill: "transparent"}), config.name,
        [{color, text: `Mean ${fmt(f.mean)}`}, {text: `95% interval ${fmt(f.interval[0])} – ${fmt(f.interval[1])}`}, {text: `${f.seeds.length} seeds · final evaluation`}]));
    });
  }
  function renderCurve(chart, configs, contexts, width) {
    const refs = references(), labels = configs.length <= 4 && width >= 560;
    const height = Math.round(Math.min(360, Math.max(240, width * .45)));
    const x0 = 42, x1 = width - (labels ? 150 : 16), y0 = 14, y1 = height - 34;
    const steps = [...new Set(configs.flatMap(c => c.steps))].sort((a, b) => a - b);
    const values = configs.flatMap(c => c[metric].interval.flat()).concat(refs.map(r => r.value));
    const [low, high] = valueRange(values);
    const sx = v => x0 + (v - steps[0]) / ((steps[steps.length - 1] - steps[0]) || 1) * (x1 - x0), sy = v => y1 - (v - low) / (high - low) * (y1 - y0);
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`); chart.setAttribute("height", height);
    for (const t of ticksBetween(low, high)) {
      chart.append(svg("line", {x1: x0, y1: sy(t), x2: x1, y2: sy(t), stroke: "var(--line-soft)", "stroke-width": 1}));
      chart.append(text(x0 - 8, sy(t) + 4, t.toFixed(2), 11, "var(--muted)", {"text-anchor": "end"}));
    }
    const xTicks = steps.length <= 6 ? steps : [steps[0], steps[Math.floor(steps.length / 3)], steps[Math.floor(2 * steps.length / 3)], steps[steps.length - 1]];
    for (const t of xTicks) chart.append(text(sx(t), y1 + 18, t >= 1000 ? `${Math.round(t / 1000)}k` : String(t), 11, "var(--muted)", {"text-anchor": "middle"}));
    chart.append(text((x0 + x1) / 2, height - 2, "training steps", 11, "var(--muted)", {"text-anchor": "middle"}));
    for (const ref of refs) {
      chart.append(svg("line", {x1: x0, y1: sy(ref.value), x2: x1, y2: sy(ref.value), stroke: "var(--map-muted)", "stroke-width": 1.5, "stroke-dasharray": "5 4"}));
      chart.append(text(x1, sy(ref.value) - 5, `${ref.name} ${fmt(ref.value)}`, 11, "var(--muted)", {"text-anchor": "end"}));
    }
    const ends = [];
    for (const config of configs) {
      const color = colorOf(config), series = config[metric];
      const band = config.steps.map((step, i) => `${sx(step)},${sy(series.interval[i][1])}`).concat(config.steps.map((step, i) => `${sx(step)},${sy(series.interval[i][0])}`).reverse());
      chart.append(svg("polygon", {points: band.join(" "), fill: color, "fill-opacity": .12}));
      chart.append(svg("polyline", {points: config.steps.map((step, i) => `${sx(step)},${sy(series.mean[i])}`).join(" "), fill: "none", stroke: color, "stroke-width": 2, "stroke-dasharray": config.layers === 3 ? "6 4" : "none", "stroke-linejoin": "round"}));
      config.steps.forEach((step, i) => chart.append(marker(shapeOf(config, contexts), sx(step), sy(series.mean[i]), 3.5, color, "var(--surface)", config.layers === 3)));
      ends.push({config, y: sy(series.mean[series.mean.length - 1])});
    }
    if (labels) {
      // Direct labels at the line ends, pushed apart so they never overlap
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
      for (const end of ends) chart.append(text(x1 + 8, end.y + 4, `${end.config.model} ${end.config.model === "DQN" ? "" : `· ctx ${end.config.context}`}`, 12, "var(--text)"));
    }
    // Crosshair: every shown model at the nearest evaluation step
    const cross = svg("line", {x1: 0, y1: y0, x2: 0, y2: y1, stroke: "var(--map-muted)", "stroke-width": 1, visibility: "hidden"});
    chart.append(cross);
    const hit = svg("rect", {x: x0, y: y0, width: x1 - x0, height: y1 - y0, fill: "transparent"});
    const show = event => {
      const box = chart.getBoundingClientRect(), x = (event.clientX - box.left) * (width / box.width);
      const step = steps.reduce((best, s) => Math.abs(sx(s) - x) < Math.abs(sx(best) - x) ? s : best, steps[0]);
      cross.setAttribute("x1", sx(step)); cross.setAttribute("x2", sx(step)); cross.setAttribute("visibility", "visible");
      const rows = configs.map(config => { const i = config.steps.indexOf(step); return i < 0 ? null : {color: colorOf(config), text: `${config.model} ${subtitle(config)}: ${fmt(config[metric].mean[i])} [${fmt(config[metric].interval[i][0])}, ${fmt(config[metric].interval[i][1])}]`}; }).filter(Boolean);
      showTooltip(event, `Step ${step.toLocaleString("en")}`, rows);
    };
    hit.addEventListener("pointermove", event => { if (!pinned) show(event); });
    hit.addEventListener("pointerleave", () => { if (!pinned) { cross.setAttribute("visibility", "hidden"); $("tooltip").hidden = true; } });
    hit.addEventListener("click", event => { event.stopPropagation(); pinned = false; show(event); pinned = true; });
    chart.append(hit);
  }
  function drawChart() {
    const contexts = [...new Set(task.configurations.map(c => c.context))].sort((a, b) => a - b);
    const configs = task.configurations.filter(c => shown.has(c.id));
    const chart = $("chart"), width = Math.max(280, Math.round(chart.parentElement.clientWidth));
    chart.replaceChildren(); pinned = false; $("tooltip").hidden = true;
    chart.setAttribute("aria-label", `${task.name}: ${view === "final" ? "final" : "learning curve of"} ${metric} for ${configs.length} models`);
    if (configs.length) (view === "final" ? renderFinal : renderCurve)(chart, configs, contexts, width);
  }
  function render() {
    const configs = task.configurations.filter(c => shown.has(c.id));
    document.querySelectorAll("[data-view]").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === view));
    document.querySelectorAll("[data-metric]").forEach(b => b.setAttribute("aria-pressed", b.dataset.metric === metric));
    drawChart();
    $("reading").textContent = reading(configs);
    $("config-count").textContent = `${shown.size} / ${task.configurations.length}`;
    $("config-list").querySelectorAll(".config-row .mono").forEach((cell, i) => { const f = finalOf(task.configurations[i], metric); cell.textContent = `${fmt(f.mean)} · ${f.seeds.length} seeds`; });
    writeHash();
  }

  // ---------- startup ----------
  document.addEventListener("click", () => { pinned = false; $("tooltip").hidden = true; });
  let lastWidth = 0;
  new ResizeObserver(entries => { const w = Math.round(entries[0].contentRect.width); if (task && w !== lastWidth) { lastWidth = w; drawChart(); } }).observe($("chart").parentElement);
  document.querySelectorAll("[data-view]").forEach(b => { b.onclick = () => { view = b.dataset.view; render(); }; });
  document.querySelectorAll("[data-metric]").forEach(b => { b.onclick = () => { metric = b.dataset.metric; render(); }; });
  $("show-random").onchange = render;
  $("theme-select").value = document.documentElement.dataset.theme || "auto";
  $("theme-select").onchange = event => {
    const theme = event.target.value;
    if (theme === "auto") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = theme;
    try { if (theme === "auto") localStorage.removeItem("viewer-theme"); else localStorage.setItem("viewer-theme", theme); } catch {}
  };
  fetch("results.json", {cache: "no-cache"}).then(response => { if (!response.ok) throw new Error(`Could not load results (${response.status})`); return response.json(); }).then(value => {
    data = value;
    $("task-chips").replaceChildren(...data.tasks.map(item => { const b = node("button", item.name); b.type = "button"; b.dataset.task = item.id; b.onclick = () => selectTask(item.id); return b; }));
    const state = readHash();
    const restored = data.tasks.find(item => item.id === state.t);
    if (restored && state.s) { task = restored; shown = new Set(state.s.split(",").filter(id => restored.configurations.some(c => c.id === id))); selectTask(restored.id, true); }
    else selectTask(restored?.id || data.tasks[0].id);
    const seeds = data.tasks.map(item => `${item.name}: ${Math.max(...item.configurations.map(c => Object.keys(c.success.seeds).length))}`);
    $("data-note").textContent = `Greedy evaluation of 100 episodes per run at each evaluation step. Training seeds per environment — ${seeds.join(", ")}. Intervals: 95% percentile bootstrap of the mean over seeds. Return is min–max normalized per environment over all runs.`;
  }).catch(error => { $("message").textContent = error.message; });
})();
