"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const names = ["Right", "Up", "Left", "Down"];
  const ns = "http://www.w3.org/2000/svg";
  const mapColors = {
    context: {fill: "var(--context)", stroke: "var(--context-stroke)", label: "Local context", description: "Source observations in the local input window, including the current observation."},
    memory: {fill: "var(--memory)", stroke: "var(--memory-stroke)", label: "In memory", description: "Source observation of an entry in external memory. The stored representation is shown in the memory panel."},
    retrieved: {fill: "var(--retrieved)", stroke: "var(--retrieved-stroke)", label: "Retrieved source", description: "Source observation retrieved by one of the attention heads currently shown."},
    corridor: {fill: "var(--cell)", stroke: "var(--cell-stroke)", label: "Open cell", description: "Corridor or branch cell. An open branch can still be the wrong answer."},
    wall: {fill: "var(--wall)", stroke: "var(--cell-stroke)", label: "Wall", description: "Blocked area, shown with the same diagonal hatching as the map."},
  };
  let data = null, episodeIndex = 0, frameIndex = 0, timer = null;
  let memoryCapacity = 0, contextCapacity = 0;
  let library = null, liveLibrary = false, staticLibrary = false, requestNumber = 0, pendingRequest = null;
  const embeddedRecordings = new Map();
  // Episode outcomes per phase, the view restored from the URL, and autoplay on load
  const outcomes = new Map();
  let restoring = null;
  const phone = matchMedia("(max-width: 700px)");
  // Respect reduced motion: open episodes paused
  const autoplay = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const readHash = () => Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  function writeHash() {
    const phase = currentPhase();
    if (!data || !phase) return;
    const state = new URLSearchParams({e: $("experiment-select").value, r: $("run-select").value, p: phase.id, ep: episode().id, f: frameIndex});
    history.replaceState(null, "", `#${state}`);
  }
  const episode = () => data.episodes[episodeIndex];
  const frame = () => episode().frames[frameIndex];
  const text = (id, value) => { $(id).textContent = value; };
  const node = (tag, value, cls) => {
    const item = document.createElement(tag);
    if (value !== undefined) item.textContent = value;
    if (cls) item.className = cls;
    return item;
  };
  const svgNode = (tag, attrs, value) => {
    const item = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, val]) => {
      // Theme colors are CSS variables, which SVG presentation attributes do not resolve
      if (typeof val === "string" && val.startsWith("var(")) item.style.setProperty(key, val);
      else item.setAttribute(key, String(val));
    });
    if (value !== undefined) item.textContent = value;
    return item;
  };
  const number = value => Number.isFinite(value) ? value.toFixed(3) : String(value);
  const percent = value => `${(100 * value).toFixed(1)}%`;
  const actionName = index => episode().action_names?.[index] ?? names[index];
  // Exports may omit what follows from the step number (keeps long episodes small)
  const contextSteps = (f, index) => f.terminal ? [] : f.context_steps || (episode().context ? Array.from({length: Math.min(episode().context, index + 1)}, (_, i) => index - Math.min(episode().context, index + 1) + 1 + i) : []);
  const memoryEntries = (f, index) => {
    if (!f.memory) return [];
    if (f.memory.entries) return f.memory.entries;
    const size = f.memory.capacity, newest = index - (episode().context || 0);
    const entries = [];
    for (let step = Math.max(0, newest - size + 1); step <= newest; step++) entries.push({slot: step % size, step});
    return entries;
  };
  const sceneNames = {AssociativeCorridor: "Associative corridor", NoisyTMaze: "Noisy T-Maze", PassiveTMaze: "Passive T-Maze", CarFlag: "Car Flag", Hallway: "Hallway", HeavenHell: "Heaven/Hell", GridVerse: "GridVerse Memory"};
  const selectedHeads = () => (frame().memory?.heads || []).filter(h => $("head-select").value === "all" || String(h.head) === $("head-select").value);
  const retrievals = () => {
    const result = new Map();
    for (const head of selectedHeads()) for (const hit of head.neighbors) {
      if (!result.has(hit.step)) result.set(hit.step, []);
      result.get(hit.step).push(head.head);
    }
    return result;
  };
  function stop() { if (timer) clearInterval(timer); timer = null; text("play", "Play"); }
  function go(index) { frameIndex = Math.max(0, Math.min(episode().frames.length - 1, index)); render(); }
  function display(value, selectedEpisode) {
    if (!value || value.schema_version !== 1 || !Array.isArray(value.episodes) || !value.episodes.length) throw new Error("This is not an episode export. Generate one with scripts/export_episode.py.");
    for (const ep of value.episodes) {
      const corridor = !ep.map?.kind || ep.map.kind === "corridor";
      if (!Array.isArray(ep.frames) || !ep.frames.length || !ep.map || (corridor && (ep.map.width !== 9 || ![3, 6].includes(ep.map.height))) || !["corridor", "grid", "track", undefined].includes(ep.map.kind)) throw new Error("Episode data has no supported map.");
      if (!ep.frames.every(f => Array.isArray(f.coordinate) && f.coordinate.length === 2)) throw new Error("Episode data has missing coordinates.");
    }
    stop(); data = value; episodeIndex = data.episodes.findIndex(ep => ep.id === selectedEpisode); frameIndex = 0;
    if (episodeIndex < 0) throw new Error("Episode is not included in this recording.");
    $("empty").hidden = true; $("workspace").hidden = false;
    text("message", ""); prepareBanks(); prepareHeads(); render();
    const frameToRestore = restoring && Number(restoring.ep) === selectedEpisode ? Number(restoring.f) : null;
    restoring = null;
    if (Number.isInteger(frameToRestore) && frameToRestore > 0) go(frameToRestore);
    else if (autoplay) $("play").click();
  }
  const currentExperiment = () => library?.experiments.find(item => item.id === $("experiment-select").value);
  const currentRun = () => currentExperiment()?.runs.find(item => item.id === $("run-select").value);
  const currentPhase = () => currentRun()?.phases.find(item => item.id === $("phase-select").value);
  function options(id, items) {
    $(id).replaceChildren(...items.map(item => {
      const option = node("option", item.label); option.value = item.id; option.title = item.label; return option;
    }));
    $(id).disabled = !items.length;
  }
  function setLibrary(value, live) {
    stop(); pendingRequest?.abort(); requestNumber++;
    library = value; liveLibrary = live;
    $("refresh-library").hidden = !live; $("library-link").hidden = live;
    options("experiment-select", library.experiments);
    const hidden = (library.unsupported || []).map(item => `${item.experiment}: ${item.recordings} × ${item.adapter}`);
    text("library-note", (live ? "Saved recordings · episodes load on demand. Checkpoint exports are labeled separately in Phase." : staticLibrary ? "Greedy evaluation episodes replayed from the saved policies." : "Selected exported episodes.") + (hidden.length ? ` Not viewable (environment not supported): ${hidden.join("; ")}.` : ""));
    restoring = readHash();
    if (library.experiments.some(item => item.id === restoring.e)) {
      $("experiment-select").value = restoring.e;
      const run = currentExperiment().runs.find(item => item.id === restoring.r);
      if (run) {
        options("run-select", visibleRuns()); $("run-select").value = run.id; updateRunCount(currentExperiment().runs.length);
        options("phase-select", run.phases);
        if (run.phases.some(item => item.id === restoring.p)) { $("phase-select").value = restoring.p; selectPhase(); return; }
      }
    }
    restoring = null;
    if (!library.experiments.length) {
      options("run-select", []); options("phase-select", []); $("episode-number").disabled = true;
      $("workspace").hidden = true; $("empty").hidden = false;
      text("message", "No supported episode recordings found in this results directory."); return;
    }
    selectExperiment();
  }
  // The filter matches the experiment's name too, e.g. "Hallway kNN" or "context 6 seed 3"
  const filterWords = () => $("run-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
  const matchingRuns = (experiment, words) => (experiment?.runs || []).filter(run => words.every(word => `${experiment.label} ${run.label} ${run.id}`.toLowerCase().includes(word)));
  function visibleRuns() {
    const runs = matchingRuns(currentExperiment(), filterWords());
    const sort = $("run-sort").value;
    if (sort === "name") runs.sort((a, b) => a.label.localeCompare(b.label));
    else if (sort === "success") runs.sort((a, b) => (b.success ?? -1) - (a.success ?? -1));
    else if (sort === "seed") runs.sort((a, b) => (a.training_seed ?? 0) - (b.training_seed ?? 0) || a.label.localeCompare(b.label));
    return runs.map(run => ({...run, label: Number.isFinite(run.success) ? `${run.label} · ${percent(run.success)} success` : run.label}));
  }
  function updateRunCount(shown) {
    const words = filterWords(), total = currentExperiment()?.runs.length || 0;
    const elsewhere = words.length ? library.experiments.filter(item => item !== currentExperiment() && matchingRuns(item, words).length).length : 0;
    text("run-count", words.length ? `${shown} of ${total} runs${elsewhere ? ` · also in ${elsewhere} other experiment${elsewhere > 1 ? "s" : ""}` : ""}` : `${total} runs`);
  }
  function selectExperiment(fromFilter) {
    // Typing jumps to the first experiment with a match when the current one has none
    const words = filterWords();
    if (fromFilter === true && words.length && !matchingRuns(currentExperiment(), words).length) {
      const other = library.experiments.find(item => matchingRuns(item, words).length);
      if (other) $("experiment-select").value = other.id;
    }
    const previous = $("run-select").value, runs = visibleRuns();
    options("run-select", runs); updateRunCount(runs.length);
    if (runs.some(run => run.id === previous)) $("run-select").value = previous;
    if (!runs.length) { options("phase-select", []); text("message", "No run matches the filter."); return; }
    text("message", "");
    selectRun();
  }
  function selectRun() {
    options("phase-select", currentRun()?.phases || []); selectPhase();
  }
  function selectPhase() {
    const phase = currentPhase();
    if (!phase) return;
    const bounds = phase.episodes, input = $("episode-number");
    const wanted = restoring && restoring.p === phase.id ? Number(restoring.ep) : NaN;
    input.min = bounds.min; input.max = bounds.max; input.value = Number.isInteger(wanted) ? wanted : bounds.max;
    loadOutcomes(phase);
    input.disabled = false;
    $("episode-options").replaceChildren(...(bounds.ids || []).map(id => {
      const option = node("option"); option.value = id; return option;
    }));
    text("episode-range", `${bounds.min}–${bounds.max} · ${bounds.count.toLocaleString()} saved`);
    selectEpisode();
  }
  async function fetchJSON(url, signal) {
    const response = await fetch(url, {signal});
    const value = await response.json();
    if (!response.ok) throw new Error(value.error || `Could not load recording (${response.status})`);
    return value;
  }
  async function selectEpisode() {
    const phase = currentPhase(), input = $("episode-number"), id = Number(input.value);
    if (!phase) return;
    if (input.value === "" || !Number.isInteger(id) || !input.checkValidity() || (phase.episodes.ids && !phase.episodes.ids.includes(id))) {
      text("message", `Choose a saved episode number between ${phase.episodes.min} and ${phase.episodes.max}.`); return;
    }
    stop(); pendingRequest?.abort(); const ticket = ++requestNumber;
    const controller = new AbortController(); pendingRequest = controller;
    $("workspace").hidden = true; $("empty").hidden = true; input.disabled = true;
    $("message").classList.add("loading"); text("message", `Loading episode ${id}…`);
    try {
      const value = liveLibrary ? await fetchJSON(`/api/episode?recording=${encodeURIComponent(phase.id)}&episode=${id}`, controller.signal)
        : staticLibrary ? await fetchFresh(`episodes/${phase.id}/${id}.json`, controller.signal)
        : embeddedRecordings.get(phase.id);
      if (ticket !== requestNumber) return;
      display(value, id);
    } catch (error) {
      if (ticket === requestNumber && error.name !== "AbortError") text("message", error.message);
    } finally {
      if (ticket === requestNumber) { input.disabled = false; $("message").classList.remove("loading"); }
    }
  }
  function embeddedIdentity(value) {
    const path = (value.model_path || value.source_path || "").replaceAll("\\", "/").split("/");
    const start = path.lastIndexOf("results");
    const parts = start >= 0 ? path.slice(start + 1, -1) : [];
    const runPosition = parts.indexOf("runs");
    const runParts = runPosition >= 0 ? parts.slice(0, runPosition + 2) : parts;
    const experiment = value.experiment || runParts[0] || "Episode exports";
    const run = value.run || (runParts.length ? runParts.join("/") : "Selected export");
    return {experiment, run};
  }
  function load(input, live = false) {
    const values = Array.isArray(input) ? input : [input], groups = new Map();
    embeddedRecordings.clear();
    for (const value of values) {
    if (!value || value.schema_version !== 1 || !Array.isArray(value.episodes) || !value.episodes.length) throw new Error("This is not an episode export.");
    const identity = embeddedIdentity(value);
    const mixed = new Set(value.episodes.map(ep => ep.adapter)).size > 1;
    for (const ep of value.episodes) {
      const experiment = ep.experiment || identity.experiment;
      if (!groups.has(experiment)) groups.set(experiment, {id: experiment, label: experiment, runs: new Map()});
      const runId = ep.run || identity.run + (mixed ? ` / ${ep.adapter}` : "");
      const runs = groups.get(experiment).runs;
      if (!runs.has(runId)) runs.set(runId, {id: runId, label: runId.replace(experiment + "/", ""), phases: new Map()});
      const phaseName = ep.phase || "eval", phases = runs.get(runId).phases;
      if (!phases.has(phaseName)) {
        const id = `embedded-${embeddedRecordings.size}`;
        phases.set(phaseName, {id, phase: phaseName, label: phaseName + (value.source === "checkpoint_rollout" ? " · checkpoint export" : ""), episodes: {ids: []}});
        embeddedRecordings.set(id, {...value, episodes: []});
      }
      const phase = phases.get(phaseName);
      if (phase.episodes.ids.includes(ep.id)) throw new Error("Duplicate episode number in this run and phase.");
      phase.episodes.ids.push(ep.id); embeddedRecordings.get(phase.id).episodes.push(ep);
    }
    }
    const experiments = [...groups.values()];
    for (const experiment of experiments) {
      experiment.runs = [...experiment.runs.values()];
      for (const run of experiment.runs) {
        run.phases = [...run.phases.values()];
        for (const phase of run.phases) {
          const ids = phase.episodes.ids.sort((a,b) => a-b);
          Object.assign(phase.episodes, {min: ids[0], max: ids[ids.length-1], count: ids.length});
        }
      }
    }
    setLibrary({schema_version: 1, experiments}, live);
  }
  async function loadOutcomes(phase) {
    if (outcomes.has(phase.id)) { updateEpisodeNav(); return; }
    try {
      const list = liveLibrary
        ? (await fetchJSON(`/api/outcomes?recording=${encodeURIComponent(phase.id)}`)).episodes
        : (embeddedRecordings.get(phase.id)?.episodes || []).filter(ep => "success" in ep).map(ep => [ep.id, Boolean(ep.success)]);
      outcomes.set(phase.id, list);
    } catch { outcomes.set(phase.id, []); }
    updateEpisodeNav();
  }
  function episodeIds(phase) {
    const bounds = phase.episodes;
    if (bounds.ids) return bounds.ids;
    const list = outcomes.get(phase.id);
    return list && list.length ? list.map(([id]) => id) : null;
  }
  function stepEpisode(direction, success) {
    const phase = currentPhase(); if (!phase) return;
    const current = Number($("episode-number").value);
    let target = null;
    if (success === undefined) {
      const ids = episodeIds(phase);
      if (ids) { const candidates = ids.filter(id => direction > 0 ? id > current : id < current); target = candidates.length ? (direction > 0 ? Math.min(...candidates) : Math.max(...candidates)) : null; }
      else { const next = current + direction; target = next >= phase.episodes.min && next <= phase.episodes.max ? next : null; }
    } else {
      const list = (outcomes.get(phase.id) || []).filter(([id, ok]) => ok === success && id > current);
      target = list.length ? list[0][0] : null;
      if (target === null) { text("message", `No later ${success ? "successful" : "failed"} episode.`); return; }
    }
    if (target === null) return;
    $("episode-number").value = target; selectEpisode();
  }
  function updateEpisodeNav() {
    const phase = currentPhase(), known = phase && (outcomes.get(phase.id) || []).length > 0;
    $("next-failure").disabled = $("next-success").disabled = !known;
    $("previous-episode").disabled = $("next-episode").disabled = !phase;
  }
  // Revalidate on every visit, so a republished site never shows stale files
  async function fetchFresh(url, signal) {
    const response = await fetch(url, {cache: "no-cache", signal});
    if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
    return response.json();
  }
  async function loadStaticSite() {
    // Published copy (e.g. GitHub Pages): a catalog, then one file per episode on demand
    const catalog = await fetchFresh("catalog.json");
    staticLibrary = true;
    $("results-link").hidden = !catalog.has_results;
    for (const experiment of catalog.experiments) for (const run of experiment.runs) for (const phase of run.phases) if (phase.outcomes) outcomes.set(phase.id, phase.outcomes);
    setLibrary(catalog, false);
    $("library-link").hidden = true; $("refresh-library").hidden = true;
  }
  async function refreshLibrary() {
    $("refresh-library").disabled = true; text("message", "Finding saved runs…"); $("message").classList.add("loading");
    try { setLibrary(await fetchJSON("/api/catalog"), true); }
    catch (error) {
      try { await loadStaticSite(); }
      catch { text("message", "Start the run library with: venv/bin/python scripts/view_episodes.py"); $("empty").hidden = false; }
    }
    finally { $("refresh-library").disabled = false; $("message").classList.remove("loading"); }
  }
  function prepareBanks() {
    // Reserve every slot once, before playback. Filling memory never resizes it.
    const recorded = data.episodes.flatMap(ep => ep.frames.map(f => f.memory?.capacity || 0));
    const hasMemory = data.episodes.some(ep => ep.memory_available);
    contextCapacity = Math.max(0, data.parameters?.context || 0, ...data.episodes.map(ep => ep.context || 0));
    memoryCapacity = Math.max(0, hasMemory ? data.parameters?.memory_size || 0 : 0, ...recorded);
    if (!memoryCapacity && hasMemory) {
      memoryCapacity = Math.max(0, ...data.episodes.map(ep => ((ep.world?.corridor_length || 0) + (ep.adapter === "AssociativeCorridor" ? 0 : 1)) - (ep.context || 1)));
    }
    for (const [id, capacity] of [["memory-bank", memoryCapacity], ["context-bank", contextCapacity]]) {
      const side = Math.max(1, Math.ceil(Math.sqrt(capacity)));
      // Phones: fill the panel's width; wider screens keep the fixed side column
      const panelWidth = phone.matches ? $(id).parentElement.clientWidth - 2 : 0;
      const maxWidth = panelWidth > 100 ? panelWidth : id === "memory-bank" ? 296 : 236;
      const size = Math.min(56, Math.max(8, Math.floor((maxWidth - (side - 1) * 4) / side)));
      const bank = $(id);
      bank.style.setProperty("--grid-side", side);
      bank.style.setProperty("--slot-size", `${size}px`);
      bank.classList.toggle("compact-grid", size < 48);
      bank.dataset.capacity = capacity;
      bank.dataset.side = side;
      bank.hidden = capacity === 0;
    }
  }
  function renderSlots(id, capacity, occupied) {
    const bank = $(id), side = Number(bank.dataset.side);
    const cells = [];
    for (let slot = 0; slot < side * side && capacity; slot++) {
      const item = occupied.get(slot);
      if (item) {
        item.dataset.slot = slot;
        item.title = `Slot ${slot + 1} · ${item.title}`;
        cells.push(item);
      } else {
        const padded = slot >= capacity;
        const empty = node("span", undefined, `token ${padded ? "padding-slot" : "empty-slot"}`);
        if (padded) empty.setAttribute("aria-hidden", "true");
        else {
          empty.dataset.slot = slot;
          empty.title = `Slot ${slot + 1} · empty`;
          empty.append(node("span", `Slot ${slot + 1}`, "token-step"), node("span", "Empty", "token-label"));
        }
        cells.push(empty);
      }
    }
    bank.replaceChildren(...cells);
  }
  function prepareHeads() {
    const heads = episode().frames.find(f => f.memory?.heads?.length)?.memory.heads || [];
    const previous = $("head-select").value, all = node("option", "All heads"); all.value = "all";
    $("head-select").replaceChildren(all, ...heads.map(h => {
      const option = node("option", `Head ${h.head + 1}`); option.value = h.head; return option;
    }));
    if (heads.some(h => String(h.head) === previous)) $("head-select").value = previous;
  }
  function drawLegend(visibleKinds, hasTrail) {
    const legend = $("scene-legend");
    legend.replaceChildren(node("span", "Map key:", "legend-heading"));
    for (const kind of ["agent", "context", "memory", "retrieved", "corridor", "wall", "trail"]) {
      if (kind !== "agent" && (kind === "trail" ? !hasTrail : !visibleKinds.has(kind))) continue;
      const item = node("span", undefined, "legend-item");
      item.dataset.legendKind = kind; item.setAttribute("role", "listitem");
      const icon = svgNode("svg", {viewBox:"0 0 20 18", "aria-hidden":true});
      let label;
      if (kind === "agent") {
        label = "Agent"; item.title = frame().terminal ? "Final position; the episode has ended." : "Current position; the arrow points toward the selected action.";
        icon.append(svgNode("circle",{cx:10,cy:9,r:7,fill:"var(--agent)",stroke:"var(--agent-stroke)"}));
        if (Number.isInteger(frame().action)) icon.append(svgNode("path",{d:"M8 5l5 4-5 4",fill:"none",stroke:"var(--agent-arrow)","stroke-width":1.5,
          transform:`rotate(${arrowAngle(frame())} 10 9)`}));
      } else if (kind === "trail") {
        label = "Path taken"; item.title = "The agent's recorded movements up to this frame.";
        icon.append(svgNode("line",{x1:1,y1:9,x2:19,y2:9,stroke:"var(--trail)","stroke-width":3,"stroke-opacity":.55}));
      } else {
        const color = mapColors[kind]; label = color.label; item.title = color.description;
        icon.append(svgNode("rect",{x:2,y:1,width:16,height:16,fill:color.fill,stroke:color.stroke,"stroke-width":kind === "retrieved" ? 2 : 1}));
        if (kind === "wall") for (let x=4;x<=12;x+=4) icon.append(svgNode("path",{d:`M${x} 14l5 -10`,stroke:"var(--hatch)","stroke-width":1.2}));
      }
      item.append(icon,node("span",label)); legend.append(item);
    }
  }
  // Arrow direction: corridors point toward the action; grid worlds show the heading
  const headingAngles = {N: -90, E: 0, S: 90, W: 180};
  function arrowAngle(f) {
    if (episode().map.kind === "grid") return headingAngles[f.heading] ?? -90;
    return [0,-90,180,90][f.action] ?? 0;
  }
  function stepSets(f) {
    return {ctx: new Set(contextSteps(f, frameIndex)), memory: new Set(memoryEntries(f, frameIndex).map(e => e.step)), hits: retrievals()};
  }
  function highlightOf(indices, sets) {
    return indices.some(i => sets.hits.has(i)) ? "retrieved" : indices.some(i => sets.ctx.has(i)) ? "context" : indices.some(i => sets.memory.has(i)) ? "memory" : "corridor";
  }
  const cellStyles = {
    Heaven: {fill: "var(--heaven)", stroke: "var(--heaven-stroke)", label: "Heaven"},
    Hell: {fill: "var(--hell)", stroke: "var(--hell-stroke)", label: "Hell"},
    Priest: {fill: "var(--priest)", stroke: "var(--priest-stroke)", label: "Priest"},
    Goal: {fill: "var(--heaven)", stroke: "var(--heaven-stroke)", label: "Goal"},
    Landmark: {label: "Landmark"},
  };
  const gridColors = {RED: "#c0392b", GREEN: "#2e8b57", BLUE: "#2f6fb0", YELLOW: "#d4a017"};
  function drawAgent(scene, ax, ay, f, radius) {
    const agent = svgNode("g", {"data-agent": true});
    agent.append(svgNode("circle", {cx:ax,cy:ay,r:radius,fill:"var(--agent)",stroke:"var(--agent-stroke)","stroke-width":2}));
    if (!f.terminal && (Number.isInteger(f.action) || f.heading)) agent.append(svgNode("path", {d:`M${ax-radius/4} ${ay-radius*3/8}l${radius*9/16} ${radius*3/8} ${-radius*9/16} ${radius*3/8}`,fill:"none",stroke:"var(--agent-arrow)","stroke-width":2.5,"stroke-linecap":"square",transform:`rotate(${arrowAngle(f)} ${ax} ${ay})`}));
    scene.append(agent);
  }
  function drawGridWorld() {
    const ep = episode(), f = frame(), scene = $("scene"), map = ep.map;
    const size = Math.min(64, Math.floor(704 / Math.max(map.width, 1))), width = map.width * size, height = map.height * size;
    const key = p => `${p[0]},${p[1]}`, sets = stepSets(f), byPosition = new Map();
    ep.frames.forEach((item, index) => {
      if (item.terminal) return;
      const k = key(item.coordinate);
      if (!byPosition.has(k)) byPosition.set(k, []);
      byPosition.get(k).push(index);
    });
    scene.setAttribute("viewBox", `0 0 ${width} ${height}`);
    scene.setAttribute("aria-label", `${sceneNames[ep.adapter] || ep.adapter}, ${map.width} by ${map.height} grid, observation ${frameIndex + 1}, agent at ${f.coordinate.join(", ")}`);
    scene.replaceChildren(svgNode("title", {}, `${ep.adapter} · ${f.terminal ? "Terminal" : `Observation ${frameIndex + 1}`}`));
    scene.append(svgNode("rect", {width, height, fill: "var(--scene-bg)"}));
    const visibleKinds = new Set();
    map.cells.forEach((row, y) => row.forEach((type, x) => {
      const [base, color] = type.split(":"), walkable = base !== "Wall";
      const indices = byPosition.get(key([x, y])) || [], kind = walkable ? highlightOf(indices, sets) : "wall";
      const style = mapColors[kind], special = cellStyles[base];
      visibleKinds.add(kind);
      const group = svgNode("g", {"data-cell": `${x},${y}`, "data-type": type, "data-highlight": kind});
      group.append(svgNode("rect", {x: x*size+2, y: y*size+2, width: size-4, height: size-4,
        fill: kind === "corridor" && special?.fill ? special.fill : style.fill, stroke: special?.stroke && kind === "corridor" ? special.stroke : style.stroke, "stroke-width": kind === "retrieved" ? 2 : 1}));
      if (!walkable) for (let n = 0; n < 3; n++) group.append(svgNode("path", {d: `M${x*size+size*.23+n*size*.19} ${y*size+size*.69}l${size*.2} ${-size*.38}`, stroke: "var(--hatch)", "stroke-width": 2}));
      if (color && gridColors[color]) group.append(svgNode("rect", {x: x*size+size*.22, y: y*size+size*.22, width: size*.56, height: size*.56, fill: gridColors[color], rx: base === "Beacon" ? size*.28 : 2, opacity: .85}));
      const label = special?.label || (color ? base : "");
      if (label) group.append(svgNode("text", {x: (x+.5)*size, y: y*size+size-6, "text-anchor": "middle", "font-size": Math.max(11, size/4.5), "font-family": "system-ui", fill: "var(--map-text)"}, label));
      const descriptions = indices.map(i => `Step ${i + 1}: ${ep.frames[i].label}`);
      if (label) descriptions.unshift(color ? `${base} (${color.toLowerCase()})` : label);
      descriptions.push(style.description);
      group.append(svgNode("title", {}, descriptions.join("\n")));
      scene.append(group);
    }));
    const path = ep.frames.slice(0, frameIndex + 1).map(item => `${(item.coordinate[0]+.5)*size},${(item.coordinate[1]+.5)*size}`);
    if (path.length > 1) scene.append(svgNode("polyline", {points: path.join(" "), fill: "none", stroke: "var(--trail)", "stroke-width": 3, "stroke-opacity": .55}));
    drawAgent(scene, (f.coordinate[0]+.5)*size, (f.coordinate[1]+.5)*size, f, size/4);
    drawLegend(visibleKinds, path.length > 1);
  }
  function drawTrack() {
    const ep = episode(), f = frame(), scene = $("scene"), map = ep.map, width = 640, height = 190, pad = 40;
    const sx = value => pad + (value - map.min) / (map.max - map.min) * (width - 2 * pad), road = 110, sets = stepSets(f);
    scene.setAttribute("viewBox", `0 0 ${width} ${height}`);
    scene.setAttribute("aria-label", `Car Flag road, observation ${frameIndex + 1}, car at ${f.coordinate[0].toFixed(3)}`);
    scene.replaceChildren(svgNode("title", {}, `Car Flag · ${f.terminal ? "Terminal" : `Observation ${frameIndex + 1}`}`));
    scene.append(svgNode("rect", {width, height, fill: "var(--scene-bg)"}));
    scene.append(svgNode("rect", {x: sx(map.priest[0]), y: road - 44, width: sx(map.priest[1]) - sx(map.priest[0]), height: 60, fill: "var(--priest)", stroke: "var(--priest-stroke)"}));
    scene.append(svgNode("text", {x: (sx(map.priest[0]) + sx(map.priest[1])) / 2, y: road - 52, "text-anchor": "middle", "font-size": 20, "font-family": "system-ui", fill: "var(--priest-text)"}, "Priest zone"));
    scene.append(svgNode("line", {x1: pad, y1: road, x2: width - pad, y2: road, stroke: "var(--map-muted)", "stroke-width": 3}));
    for (const [position, label, fill] of [[map.heaven, "Heaven", "#2e8b57"], [map.hell, "Hell", "#c0392b"]]) {
      const x = sx(position);
      scene.append(svgNode("line", {x1: x, y1: road, x2: x, y2: road - 70, stroke: "var(--map-strong)", "stroke-width": 2}));
      scene.append(svgNode("path", {d: `M${x} ${road-70}l${position < 0 ? -26 : 26} 9 ${position < 0 ? 26 : -26} 9z`, fill}));
      scene.append(svgNode("text", {x, y: road - 78, "text-anchor": "middle", "font-size": 20, "font-family": "system-ui", fill: "var(--map-text)"}, label));
    }
    // One tick per observed step, colored by whether the step is in context, in memory or retrieved
    const visibleKinds = new Set(["corridor"]);
    ep.frames.slice(0, frameIndex + 1).forEach((item, index) => {
      if (item.terminal) return;
      const kind = highlightOf([index], sets), style = mapColors[kind];
      visibleKinds.add(kind);
      const tick = svgNode("rect", {x: sx(item.coordinate[0]) - 3, y: road + 10 + (kind === "corridor" ? 0 : 10), width: 6, height: kind === "corridor" ? 12 : 24, fill: kind === "corridor" ? "var(--tick)" : style.stroke});
      tick.append(svgNode("title", {}, `Step ${index + 1}: ${item.label}`));
      scene.append(tick);
    });
    const x = sx(f.coordinate[0]);
    drawAgent(scene, x, road, f, 16);
    if (Number.isFinite(f.velocity) && Math.abs(f.velocity) > 1e-4) scene.append(svgNode("line", {x1: x, y1: road - 20, x2: x + Math.sign(f.velocity) * Math.min(60, Math.abs(f.velocity) * 900), y2: road - 20, stroke: "var(--agent)", "stroke-width": 2}));
    drawLegend(visibleKinds, false);
  }
  function drawScene() {
    const kind = episode().map.kind;
    if (kind === "grid") drawGridWorld();
    else if (kind === "track") drawTrack();
    else drawCorridor();
  }
  function drawCorridor() {
    const ep = episode(), f = frame(), scene = $("scene"), size = 64, width = 9, height = ep.map.height;
    const centerX = 4, centerY = Math.floor(height / 2);
    const startX = f.coordinate[0] - centerX, startY = f.coordinate[1] + centerY;
    const key = p => `${p[0]},${p[1]}`;
    const floor = new Set(ep.map.positions.map(key));
    const route = new Set(floor), passages = new Set(), branches = new Map(), markers = new Map();
    const edge = (a,b) => [key(a),key(b)].sort().join("|");
    const marker = (point, label, seen, kind) => {
      const location = key(point);
      if (!markers.has(location)) markers.set(location, []);
      if (!markers.get(location).some(item => item.label === label)) markers.get(location).push({label, seen, kind});
    };
    for (let i = 1; i < ep.map.positions.length; i++) passages.add(edge(ep.map.positions[i-1], ep.map.positions[i]));
    for (const j of ep.map.junctions) for (const dy of [-1,1]) {
      const destination = [j.x,j.y+dy];
      floor.add(key(destination)); passages.add(edge([j.x,j.y],destination));
      if (!branches.has(key(destination))) branches.set(key(destination), []);
      branches.get(key(destination)).push(dy > 0 ? "Up" : "Down");
    }
    if (ep.adapter === "AssociativeCorridor") {
      // Geometry and annotations must come from the same full task schedule.
      // A failed/partial recording has no observation frames for later junctions.
      const currentPosition = f.world_state.position;
      for (const [position, label] of Object.entries(ep.world.queries)) {
        marker(ep.map.positions[Number(position)], `?${"ABCD"[label]}`, Number(position) <= currentPosition, "query");
      }
      for (const [position, instruction] of Object.entries(ep.world.instructions)) {
        marker(ep.map.positions[Number(position)], `${"ABCD"[instruction[0]]} ${instruction[1] > 0 ? "↑" : "↓"}`, Number(position) <= currentPosition, "instruction");
      }
    } else {
      ep.frames.forEach((item, index) => {
        if (!item.terminal && item.label !== "Corridor" && item.label !== "Junction") marker(item.coordinate, item.label.replace("Up", "↑").replace("Down", "↓"), index <= frameIndex, "observation");
      });
      for (const j of ep.map.junctions) marker([j.x,j.y], "?", f.world_state.x === j.x, "query");
    }
    const byPosition = new Map(), byColumn = new Map();
    ep.frames.forEach((item, index) => {
      if (item.terminal) return;
      const k = key(item.coordinate);
      if (!byPosition.has(k)) byPosition.set(k, []);
      byPosition.get(k).push(index);
      const x = item.coordinate[0];
      if (!byColumn.has(x)) byColumn.set(x, []);
      byColumn.get(x).push(index);
    });
    const header = 42, fullHeight = header + height * size + 6;
    scene.setAttribute("viewBox", `0 0 ${width * size} ${fullHeight}`);
    scene.setAttribute("data-grid-rows", height); scene.setAttribute("data-grid-columns", width);
    scene.setAttribute("aria-label", `${ep.adapter}, ${height} by 9 grid, observation ${frameIndex + 1}, agent centered at display coordinates ${f.coordinate.join(", ")}`);
    scene.replaceChildren(svgNode("title", {}, `${ep.adapter} · ${f.terminal ? "Terminal" : `Observation ${frameIndex + 1}`}`));
    const defs=svgNode("defs",{}), clip=svgNode("clipPath",{id:"grid-clip"});
    clip.append(svgNode("rect",{x:0,y:header,width:width*size,height:height*size}));defs.append(clip);scene.append(defs);
    scene.append(svgNode("rect", {width: width * size, height: fullHeight, fill: "var(--scene-bg)"}));
    scene.append(svgNode("text", {x: 2, y: 12, fill: "var(--muted)", "font-size": 11, "font-family": "system-ui"}, "OBSERVATION STEPS"));
    const {ctx, memory, hits} = stepSets(f);
    for (let col = 0; col < width; col++) {
      const indices = [...(byColumn.get(startX + col) || [])].sort((a,b) => a-b);
      if (!indices.length) continue;
      const digits = indices.reduce((total, index) => total + String(index + 1).length, 0);
      const gap = Math.min(4, size / (indices.length * 4));
      const fontSize = Math.min(13, (size - 12 - gap * (indices.length - 1)) / (digits * .6));
      const labelWidth = digits * fontSize * .6 + gap * (indices.length - 1);
      let labelX = col * size + (size - labelWidth) / 2;
      const labels = svgNode("g", {"data-step-column": col});
      labels.append(svgNode("title", {}, `Observation steps: ${indices.map(index => index + 1).join(", ")}`));
      for (const index of indices) {
        const numberWidth = String(index + 1).length * fontSize * .6;
        labels.append(svgNode("text", {
          x: labelX + numberWidth / 2, y: 30, "text-anchor": "middle", "font-family": "ui-monospace,monospace", "font-size": fontSize,
          "data-step-label": index + 1,
          fill: index === frameIndex ? "var(--step-current)" : hits.has(index) ? "var(--step-hit)" : index > frameIndex ? "var(--map-faint)" : "var(--map-strong)",
          "font-weight": index === frameIndex ? 700 : 400,
        }, index + 1));
        labelX += numberWidth + gap;
      }
      scene.append(labels);
    }
    const visibleKinds = new Set();
    for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
      const x = startX + col, y = startY - row, k = `${x},${y}`, walkable = floor.has(k);
      const indices = byPosition.get(k) || [], isHit = indices.some(i => hits.has(i)), isContext = indices.some(i => ctx.has(i)), isMemory = indices.some(i => memory.has(i));
      const kind = !walkable ? "wall" : isHit ? "retrieved" : isContext ? "context" : isMemory ? "memory" : "corridor";
      const color = mapColors[kind]; visibleKinds.add(kind);
      const group = svgNode("g", {"data-cell": `${col},${row}`, "data-world": k, "data-floor": walkable, "data-branch": walkable && !route.has(k), "data-highlight": kind});
      group.append(svgNode("rect", {x: col * size + 2, y: header + row * size + 2, width: size - 4, height: size - 4,
        fill: color.fill, stroke: color.stroke, "stroke-width": kind === "retrieved" ? 2 : 1}));
      if (!walkable) {
        for (let n = 0; n < 3; n++) group.append(svgNode("path", {d: `M${col*size+15+n*12} ${header+row*size+44}l13 -24`, stroke: "var(--hatch)", "stroke-width": 2}));
      } else {
        const annotations = markers.get(k) || [];
        const descriptions = indices.map(i => `Step ${i + 1}: ${ep.frames[i].label}`);
        descriptions.push(...annotations.map(item => `${item.kind === "query" ? "Query " : ""}${item.label.replace(/^\?/, "")}${item.seen ? "" : " (layout; not yet observed)"}`));
        if (!route.has(k)) descriptions.push(`${(branches.get(k) || []).join(" / ")} branch choice`);
        descriptions.push(color.description);
        group.append(svgNode("title", {}, descriptions.join("\n")));
        const lineHeight = Math.min(14, (size - 8) / Math.max(1, annotations.length));
        annotations.forEach((item, i) => group.append(svgNode("text", {x: (col+.5)*size, y: header+row*size+14+i*lineHeight,
          "data-map-label": item.kind, "text-anchor":"middle", fill: item.seen ? "var(--map-text)" : "var(--map-muted)", "font-size":Math.min(11,lineHeight-2), "font-family":"system-ui"}, item.label)));
        if (!route.has(k) && !annotations.length) group.append(svgNode("text", {x:(col+.5)*size,y:header+(row+.5)*size+4,
          "data-map-label":"branch", "text-anchor":"middle",fill:"var(--map-muted)","font-size":12,"font-family":"system-ui"}, (branches.get(k)||[]).map(direction=>direction === "Up" ? "↑" : "↓").join(" ")));
      }
      scene.append(group);
    }
    // Adjacent branches can touch in the projection without sharing a passage.
    // Keep that boundary closed instead of drawing an apparent open room.
    for (let row=0;row<height;row++) for (let col=0;col<width;col++) {
      const point=[startX+col,startY-row];
      if (!floor.has(key(point))) continue;
      for (const [dx,dy] of [[1,0],[0,-1]]) {
        const next=[point[0]+dx,point[1]+dy];
        if (col+dx>=width || row-dy>=height || !floor.has(key(next)) || passages.has(edge(point,next))) continue;
        const x=(col+dx)*size,y=header+(row-dy)*size;
        const wall=svgNode("line",{x1:dx?x:col*size+1,y1:dx?header+row*size+1:y,x2:dx?x:(col+1)*size-1,y2:dx?header+(row+1)*size-1:y,
          stroke:"var(--map-muted)","stroke-width":4,"data-passage-wall":true});
        wall.append(svgNode("title",{},"Wall: these cells are not connected"));scene.append(wall);
      }
    }
    const path = ep.frames.slice(0, frameIndex + 1).map(item => `${(item.coordinate[0]-startX+.5)*size},${header+(startY-item.coordinate[1]+.5)*size}`);
    if (path.length > 1) scene.append(svgNode("polyline", {points:path.join(" "), fill:"none", stroke:"var(--trail)", "stroke-width":3, "stroke-opacity":.55, "stroke-linejoin":"miter", "clip-path":"url(#grid-clip)"}));
    const ax = (centerX+.5)*size, ay = header+(centerY+.5)*size;
    const agent = svgNode("g", {"data-agent":true});
    agent.append(svgNode("circle", {cx:ax,cy:ay,r:16,fill:"var(--agent)",stroke:"var(--agent-stroke)","stroke-width":2}));
    if (Number.isInteger(f.action)) agent.append(svgNode("path", {d:`M${ax-4} ${ay-6}l9 6 -9 6`,fill:"none",stroke:"var(--agent-arrow)","stroke-width":2.5,"stroke-linecap":"square","stroke-linejoin":"miter",transform:`rotate(${arrowAngle(f)} ${ax} ${ay})`}));
    scene.append(agent);
    const hasTrail = ep.frames.slice(0,frameIndex).some(item=>key(item.coordinate)!==key(f.coordinate));
    drawLegend(visibleKinds, hasTrail);
  }
  function tokenButton(step, cls, heads) {
    const source = episode().frames[step], button = node("button", undefined, `token ${cls}`);
    button.type = "button"; button.dataset.step = step;
    const label = (source?.label || "Observation").replace(/^Query /, "? ").replace(/ Up$/, " ↑").replace(/ Down$/, " ↓").replace(/^Corridor$/, "·");
    button.append(node("span", `Step ${step+1}`, "token-step"), node("span", label, "token-label"));
    if (heads?.length) button.append(node("span", heads.length === 1 ? `H${heads[0]+1}` : `${heads.length} heads`, "token-heads"));
    button.title = source ? `Inspect step ${step+1} · ${source.label}: ${JSON.stringify(source.observation)}` : `Step ${step+1}`;
    if (heads?.length) button.title += ` · Heads ${heads.map(h=>h+1).join(", ")}`;
    button.onclick = () => { stop(); go(step); };
    return button;
  }
  function renderMemory() {
    const ep = episode(), f = frame(), hits = retrievals();
    const context = contextSteps(f, frameIndex);
    text("context-count", ep.context ? `${context.length} / ${ep.context}` : "Unknown");
    renderSlots("context-bank", contextCapacity, new Map(context.map((step, slot) => [slot, tokenButton(step, "", null)])));
    const entries = memoryEntries(f, frameIndex);
    text("memory-count", f.memory ? `${entries.length} / ${f.memory.capacity ?? memoryCapacity}` : "");
    text("memory-note", f.terminal ? "No memory read at the terminal frame." : !ep.memory_available ? ep.memory_note || "This model has no external kNN memory." : !entries.length ? "Empty: earlier observations are still inside the local context." : "Fixed memory slots. Select an entry to inspect its source observation.");
    renderSlots("memory-bank", memoryCapacity, new Map(entries.map(e => [e.slot, tokenButton(e.step, hits.has(e.step) ? "retrieved-token" : "memory-token", hits.get(e.step))])));
    text("retrieval-note", f.memory?.heads?.length ? `One read per head${f.memory.top_k ? ` · top-k ${f.memory.top_k}` : ""}. Read weights are the softmax over the retrieved entries and sum to 100%.` : "No retrieval records for this frame.");
    $("heads").replaceChildren();
    for (const head of selectedHeads()) {
      const card = node("div", undefined, "head-card");
      const title = node("div", undefined, "head-title"); title.append(node("strong", `Head ${head.head+1}`), node("span", `${percent(head.gate)} memory gate`, "mono"));
      const track = node("div", undefined, "gate-track"), fill = node("span"); fill.style.width = `${head.gate*100}%`; track.append(fill);
      card.append(title, track);
      if (!head.neighbors.length) card.append(node("p", "No external entry read.", "muted"));
      for (const hit of head.neighbors) {
        const row = node("div", undefined, "neighbor"), button = node("button");
        button.type="button"; button.append(node("span", `Step ${hit.step+1} · ${ep.frames[hit.step]?.label || "Observation"}`), node("small", `Cosine ${number(hit.similarity)} · slot ${hit.slot+1}`));
        button.onclick=()=>{stop();go(hit.step);};
        row.append(button, node("span", `${percent(hit.weight)} read`, "read-weight")); card.append(row);
        const fragment=node("details"), sourceSteps=Array.from({length:Math.min(ep.context || 1,hit.step+1)},(_,i)=>Math.max(0,hit.step-(ep.context || 1)+1)+i);
        fragment.append(node("summary",`Encoded from steps ${sourceSteps[0]+1}–${hit.step+1}`));
        const sourceBank=node("div",undefined,"token-bank");sourceBank.append(...sourceSteps.map(step=>tokenButton(step,"",null)));fragment.append(sourceBank);card.append(fragment);
        const vectors = ep.memory_vectors?.[String(hit.step)];
        if (vectors) {
          const details = node("details"); details.append(node("summary", `Head ${head.head+1} query / key / value vectors`), node("pre", JSON.stringify({query:head.query,key:vectors.keys[head.head],value:vectors.values[head.head]},null,2))); card.append(details);
        }
      }
      $("heads").append(card);
    }
  }
  function render() {
    const ep=episode(), f=frame();
    const sceneName = sceneNames[ep.adapter] || ep.adapter;
    text("env-name", sceneName); text("scene-heading", sceneName);
    text("map-note", ep.map.kind === "track" ? "The road shows the car, the priest zone and both flags; ticks mark earlier observations. The model receives only the observation below."
      : ep.map.kind === "grid" ? "The map shows the whole layout and the path taken; the model receives only the observation below."
      : "Camera follows the agent. The map shows the episode layout; the model receives only the observation below.");
    text("run-settings", `${ep.world?.corridor_length ? `Length ${ep.world.corridor_length} · ` : ""}context ${ep.context ?? "unknown"}${data.parameters?.model ? ` · ${data.parameters.model} · ${data.parameters.heads} heads` : ""}`);
    const outcome = ep.success === true ? "Success" : ep.success === false ? "Failed" : "Incomplete";
    text("outcome", `${outcome} · return ${ep.episode_return ?? "unknown"}`); $("outcome").className=`badge ${ep.success === true ? "success" : ep.success === false ? "failure" : ""}`;
    text("provenance", `${data.source === "checkpoint_rollout" ? `Frozen checkpoint rollout · seed ${data.seed}` : "Recorded historical episode"}${data.note ? ` · ${data.note}` : ""}`);
    text("coordinate", ep.map.kind === "track" ? `position ${number(f.coordinate[0])}` : `x ${f.coordinate[0]} · y ${f.coordinate[1]}${f.heading ? ` · facing ${f.heading}` : ""}`);
    text("step-label", f.terminal ? `Terminal · ${frameIndex} actions completed` : `Observation ${frameIndex+1} / ${ep.frames.filter(item=>!item.terminal).length}`);
    text("action-label", f.terminal ? "Episode ended" : `Action: ${actionName(f.action) ?? "not recorded"}${f.epsilon > 0 ? ` · ε ${number(f.epsilon)}` : ""}`);
    text("observation-label", f.label); text("observation", JSON.stringify(f.observation));
    text("reward", f.reward === undefined || f.reward === null ? "" : `Action reward ${number(f.reward)}`);
    text("world-state", JSON.stringify(f.world_state,null,2));
    $("timeline").max=ep.frames.length-1; $("timeline").value=frameIndex;
    $("first").disabled=$("previous").disabled=frameIndex===0; $("next").disabled=frameIndex===ep.frames.length-1;
    $("q-values").replaceChildren();
    if (Array.isArray(f.q_values)) {
      const low=Math.min(0,...f.q_values), high=Math.max(...f.q_values), span=high-low || 1;
      f.q_values.forEach((q,i)=>{
        const row=node("div",undefined,`q-row ${f.action===i ? "chosen" : ""}`), track=node("div",undefined,"q-track"), fill=node("span"); fill.style.width=`${Math.max(1,(q-low)/span*100)}%`; track.append(fill);
        row.append(node("span",actionName(i)),track,node("span",number(q),"mono")); $("q-values").append(row);
      });
    }
    drawScene(); renderMemory(); writeHash();
  }
  function download(blob, filename) {
    const url=URL.createObjectURL(blob), a=node("a"); a.href=url; a.download=filename; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  const filename=ext=>`${episode().adapter}-episode-${episode().id}-step-${frameIndex+1}.${ext}`;
  function sceneBlob() {
    // Replace theme variables with the colors currently shown, so the file renders outside the page
    const original = $("scene"), copy = original.cloneNode(true), sources = [original, ...original.querySelectorAll("*")], targets = [copy, ...copy.querySelectorAll("*")];
    sources.forEach((source, i) => {
      if (!source.getAttribute("style")?.includes("var(")) return;
      const computed = getComputedStyle(source);
      for (const property of ["fill", "stroke"]) if (source.style.getPropertyValue(property)) targets[i].style.setProperty(property, computed.getPropertyValue(property));
    });
    return new Blob([new XMLSerializer().serializeToString(copy)],{type:"image/svg+xml;charset=utf-8"});
  }
  $("first").onclick=()=>{stop();go(0);}; $("previous").onclick=()=>{stop();go(frameIndex-1);}; $("next").onclick=()=>{stop();go(frameIndex+1);};
  $("timeline").oninput=event=>{stop();go(Number(event.target.value));};
  $("play").onclick=()=>{
    if(timer){stop();return;} if(frameIndex===episode().frames.length-1)go(0); text("play","Pause");
    timer=setInterval(()=>{if(frameIndex>=episode().frames.length-1)stop();else go(frameIndex+1);},Number($("speed").value));
  };
  $("speed").onchange=()=>{if(timer){stop();$("play").click();}};
  $("experiment-select").onchange=selectExperiment;
  $("run-select").onchange=selectRun;
  // Theme: Auto follows the device; Light/Dark are kept in this browser
  $("theme-select").value=document.documentElement.dataset.theme||"auto";
  $("theme-select").onchange=event=>{
    const theme=event.target.value;
    if(theme==="auto")delete document.documentElement.dataset.theme;else document.documentElement.dataset.theme=theme;
    try{if(theme==="auto")localStorage.removeItem("viewer-theme");else localStorage.setItem("viewer-theme",theme);}catch{}
  };
  $("run-filter").oninput=()=>selectExperiment(true);
  // Phones: banks follow the screen width; swipe on the scene steps through frames
  let resizeTimer=null;
  new ResizeObserver(()=>{ if(!data)return; clearTimeout(resizeTimer); resizeTimer=setTimeout(()=>{prepareBanks();renderMemory();},100); }).observe($("workspace"));
  let swipeStart=null;
  $("scene").addEventListener("touchstart",event=>{swipeStart=event.touches[0]?{x:event.touches[0].clientX,y:event.touches[0].clientY}:null;},{passive:true});
  $("scene").addEventListener("touchend",event=>{
    const touch=event.changedTouches[0]; if(!swipeStart||!touch||!data)return;
    const dx=touch.clientX-swipeStart.x, dy=touch.clientY-swipeStart.y; swipeStart=null;
    if(Math.abs(dx)>40&&Math.abs(dx)>Math.abs(dy)*1.5){stop();go(frameIndex+(dx<0?1:-1));}
  }); $("run-sort").onchange=selectExperiment;
  $("previous-episode").onclick=()=>stepEpisode(-1); $("next-episode").onclick=()=>stepEpisode(1);
  $("next-failure").onclick=()=>stepEpisode(1,false); $("next-success").onclick=()=>stepEpisode(1,true);
  $("phase-select").onchange=selectPhase;
  $("episode-number").onchange=selectEpisode;
  $("refresh-library").onclick=refreshLibrary;
  $("head-select").onchange=()=>render();
  $("export-svg").onclick=()=>download(sceneBlob(),filename("svg"));
  $("export-png").onclick=()=>{
    const image=new Image(), url=URL.createObjectURL(sceneBlob());
    image.onload=()=>{
      const canvas=document.createElement("canvas"), box=$("scene").viewBox.baseVal;
      canvas.width=box.width*2;canvas.height=box.height*2;canvas.getContext("2d").drawImage(image,0,0,canvas.width,canvas.height);
      canvas.toBlob(blob=>{if(blob)download(blob,filename("png"));},"image/png"); URL.revokeObjectURL(url);
    };
    image.onerror=()=>{text("message","Could not export this frame as PNG. SVG export is available.");URL.revokeObjectURL(url);}; image.src=url;
  };
  $("export-json").onclick=()=>download(new Blob([JSON.stringify({...data,episodes:[episode()]})],{type:"application/json"}),`episode-${episode().id}.json`);
  $("file-input").onchange=async event=>{
    const file=event.target.files[0]; if(!file)return;
    try{load(JSON.parse(await file.text()));}catch(error){text("message",error.message);} event.target.value="";
  };
  window.addEventListener("keydown",event=>{
    if(!data||/INPUT|SELECT|TEXTAREA|SUMMARY/.test(event.target.tagName)||(event.target.tagName==="BUTTON"&&/^( |Enter)$/.test(event.key)))return;
    if(event.key==="ArrowRight"){event.preventDefault();stop();go(frameIndex+1);}
    else if(event.key==="ArrowLeft"){event.preventDefault();stop();go(frameIndex-1);}
    else if(event.key==="Home"){event.preventDefault();stop();go(0);}
    else if(event.key==="End"){event.preventDefault();stop();go(episode().frames.length-1);}
    else if(event.code==="Space"){event.preventDefault();$("play").click();}
    else if(event.key==="n"){stepEpisode(1);} else if(event.key==="p"){stepEpisode(-1);}
    else if(event.key==="f"){stepEpisode(1,false);} else if(event.key==="s"){stepEpisode(1,true);}
  });
  try{const embedded=JSON.parse($("episode-data").textContent);if(embedded)load(embedded);else if(location.protocol.startsWith("http"))refreshLibrary();}catch(error){text("message",error.message);}
})();
