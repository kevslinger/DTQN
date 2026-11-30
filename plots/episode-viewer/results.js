"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const ns = "http://www.w3.org/2000/svg";
  // Color per model, marker shape per context, hollow marker for 3 layers
  const modelColors = {"DTQN-kNN": "#2f7ed8", "DTQN-kNN-cached": "#1aa6a6", "DTQN": "#e07b39", "DRQN": "#8e6cc4", "DQN": "#8a8f96"};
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
  const colorOf = config => modelColors[config.model] || "#888";
  const shapeOf = (config, contexts) => shapes[Math.max(0, contexts.indexOf(config.context)) % shapes.length];
  const finalOf = (config, m) => { const series = config[m]; const last = series.mean.length - 1; return {mean: series.mean[last], interval: series.interval[last], seeds: Object.values(series.seeds).map(values => values[last]).filter(Number.isFinite)}; };
  const randomOf = m => task.random?.[m];

  function marker(shape, x, y, size, fill, stroke, hollow) {
    const common = {fill: hollow ? "var(--surface)" : fill, stroke, "stroke-width": 2};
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
  function tooltip(event, lines) {
    const box = $("tooltip"), wrap = $("chart").parentElement.getBoundingClientRect();
    box.replaceChildren(...lines.map((line, i) => node(i ? "span" : "strong", line)));
    box.hidden = false;
    const x = Math.min(event.clientX - wrap.left + 12, wrap.width - box.offsetWidth - 4), y = Math.max(4, event.clientY - wrap.top - box.offsetHeight - 10);
    box.style.left = `${Math.max(4, x)}px`; box.style.top = `${y}px`;
  }
  function hoverable(element, lines) {
    element.style.cursor = "pointer";
    element.addEventListener("pointerenter", event => { if (!pinned) tooltip(event, lines); });
    element.addEventListener("pointermove", event => { if (!pinned) tooltip(event, lines); });
    element.addEventListener("pointerleave", () => { if (!pinned) $("tooltip").hidden = true; });
    element.addEventListener("click", event => { event.stopPropagation(); pinned = true; tooltip(event, lines); });
    return element;
  }
  function axisX(chart, x0, x1, y, ticks, scale, label) {
    chart.append(svg("line", {x1: x0, y1: y, x2: x1, y2: y, stroke: "var(--map-muted)"}));
    for (const t of ticks) {
      chart.append(svg("line", {x1: scale(t), y1: y, x2: scale(t), y2: y + 6, stroke: "var(--map-muted)"}));
      chart.append(svg("text", {x: scale(t), y: y + 26, "text-anchor": "middle", "font-size": 19, fill: "var(--muted)"}, label(t)));
    }
  }
  function referenceLines(chart, place, orientation) {
    if (!$("show-random").checked) return;
    const lines = [];
    if (Number.isFinite(randomOf(metric))) lines.push([randomOf(metric), "random"]);
    if (metric === "success" && Number.isFinite(task.random?.guess)) lines.push([task.random.guess, "coin flip at junction"]);
    for (const [value, name] of lines) place(value, name, orientation);
  }
  function renderFinal(chart, configs, contexts) {
    const width = 640, left = 20, right = 620, row = 76, top = 50, height = top + configs.length * row + 56;
    const values = configs.flatMap(c => { const f = finalOf(c, metric); return [f.interval[0], f.interval[1], ...f.seeds]; }).concat([randomOf(metric) ?? 0, 0, 1]);
    const low = Math.min(0, ...values), high = Math.max(1, ...values), scale = v => left + (v - low) / (high - low) * (right - left);
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.append(svg("rect", {width, height, fill: "var(--scene-bg)"}));
    referenceLines(chart, (value, name) => {
      chart.append(svg("line", {x1: scale(value), y1: top - 10, x2: scale(value), y2: height - 40, stroke: "var(--map-muted)", "stroke-dasharray": "6 5", "stroke-width": 2}));
      chart.append(svg("text", {x: scale(value) + 4, y: top - 22, "font-size": 18, fill: "var(--muted)"}, `${name} ${fmt(value)}`));
    });
    configs.forEach((config, i) => {
      const y = top + i * row + 40, color = colorOf(config), f = finalOf(config, metric), shape = shapeOf(config, contexts);
      chart.append(svg("text", {x: left, y: y - 22, "font-size": 22, fill: "var(--map-text)"}, config.name));
      f.seeds.forEach((value, s) => chart.append(hoverable(svg("circle", {cx: scale(value), cy: y + ((s % 3) - 1) * 6, r: 5, fill: color, "fill-opacity": .35}), [config.name, `Seed ${Object.keys(config[metric].seeds)[s]}: ${fmt(value)}`])));
      chart.append(svg("line", {x1: scale(f.interval[0]), y1: y, x2: scale(f.interval[1]), y2: y, stroke: color, "stroke-width": 4, "stroke-linecap": "round"}));
      chart.append(hoverable(marker(shape, scale(f.mean), y, 9, color, color, config.layers === 3), [config.name, `Mean ${fmt(f.mean)}`, `95% interval ${fmt(f.interval[0])} – ${fmt(f.interval[1])}`, `${f.seeds.length} seeds · final evaluation`]));
    });
    const ticks = [0, .25, .5, .75, 1].filter(t => t >= low && t <= high);
    axisX(chart, left, right, height - 40, ticks, scale, t => t.toFixed(2));
  }
  function renderCurve(chart, configs, contexts) {
    const width = 640, height = 380, left = 50, right = 620, top = 20, bottom = 320;
    const steps = configs.flatMap(c => c.steps), xMax = Math.max(...steps), xMin = Math.min(...steps, 0);
    const values = configs.flatMap(c => c[metric].interval.flat()).concat([randomOf(metric) ?? 0, 0, 1]);
    const low = Math.min(0, ...values), high = Math.max(1, ...values);
    const sx = v => left + (v - xMin) / (xMax - xMin || 1) * (right - left), sy = v => bottom - (v - low) / (high - low) * (bottom - top);
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.append(svg("rect", {width, height, fill: "var(--scene-bg)"}));
    for (const t of [0, .25, .5, .75, 1].filter(t => t >= low && t <= high)) {
      chart.append(svg("line", {x1: left, y1: sy(t), x2: right, y2: sy(t), stroke: "var(--line-soft)"}));
      chart.append(svg("text", {x: left - 8, y: sy(t) + 5, "text-anchor": "end", "font-size": 18, fill: "var(--muted)"}, t.toFixed(2)));
    }
    referenceLines(chart, (value, name) => {
      chart.append(svg("line", {x1: left, y1: sy(value), x2: right, y2: sy(value), stroke: "var(--map-muted)", "stroke-dasharray": "6 5", "stroke-width": 2}));
      chart.append(svg("text", {x: right, y: sy(value) - 6, "text-anchor": "end", "font-size": 18, fill: "var(--muted)"}, `${name} ${fmt(value)}`));
    });
    for (const config of configs) {
      const color = colorOf(config), series = config[metric], points = config.steps.map((step, i) => [sx(step), sy(series.mean[i])]);
      const band = config.steps.map((step, i) => `${sx(step)},${sy(series.interval[i][1])}`).concat(config.steps.map((step, i) => `${sx(step)},${sy(series.interval[i][0])}`).reverse());
      chart.append(svg("polygon", {points: band.join(" "), fill: color, "fill-opacity": .12}));
      chart.append(svg("polyline", {points: points.map(p => p.join(",")).join(" "), fill: "none", stroke: color, "stroke-width": 3, "stroke-dasharray": config.layers === 3 ? "8 5" : "none"}));
      config.steps.forEach((step, i) => chart.append(hoverable(marker(shapeOf(config, contexts), points[i][0], points[i][1], 6, color, color, config.layers === 3),
        [config.name, `Step ${step.toLocaleString()}: ${fmt(series.mean[i])}`, `95% interval ${fmt(series.interval[i][0])} – ${fmt(series.interval[i][1])}`])));
    }
    const ticks = [...new Set([xMin, Math.round((xMin + xMax) / 2), xMax])];
    axisX(chart, left, right, bottom, ticks, sx, t => t >= 1000 ? `${Math.round(t / 1000)}k` : String(t));
    chart.append(svg("text", {x: (left + right) / 2, y: height - 8, "text-anchor": "middle", "font-size": 18, fill: "var(--muted)"}, "training steps"));
  }
  function render() {
    const contexts = [...new Set(task.configurations.map(c => c.context))].sort((a, b) => a - b);
    const configs = task.configurations.filter(c => shown.has(c.id));
    document.querySelectorAll("[data-view]").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === view));
    document.querySelectorAll("[data-metric]").forEach(b => b.setAttribute("aria-pressed", b.dataset.metric === metric));
    const chart = $("chart"); chart.replaceChildren(); pinned = false; $("tooltip").hidden = true;
    chart.setAttribute("aria-label", `${task.name}: ${view === "final" ? "final" : "learning curve of"} ${metric} for ${configs.length} models`);
    if (configs.length) (view === "final" ? renderFinal : renderCurve)(chart, configs, contexts);
    $("reading").textContent = reading(configs);
    $("config-count").textContent = `${shown.size} / ${task.configurations.length}`;
    $("config-list").querySelectorAll(".config-row .mono").forEach((cell, i) => { const f = finalOf(task.configurations[i], metric); cell.textContent = `${fmt(f.mean)} · ${f.seeds.length} seeds`; });
    writeHash();
  }

  // ---------- startup ----------
  document.addEventListener("click", () => { pinned = false; $("tooltip").hidden = true; });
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
