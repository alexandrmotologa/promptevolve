(function () {
  "use strict";

  const state = {
    mode: "detecting", // "local" | "demo"
    wasmReady: false,
    manifest: [],
    activeManifestItem: null,
    fullResult: null,
    snapshot: null,
    selectedID: null,
    traceFilter: "all",
    events: [],
    replayTimer: null,
    lastSandboxRunID: ""
  };

  const els = {
    runSelect: document.getElementById("run-select"),
    modeBadge: document.getElementById("mode-badge"),
    statusBadge: document.getElementById("status-badge"),
    heapBadge: document.getElementById("heap-badge"),
    replayBtn: document.getElementById("replay-btn"),
    replaySpeed: document.getElementById("replay-speed"),
    openLauncherBtn: document.getElementById("open-launcher-btn"),
    exportBtn: document.getElementById("export-yaml-btn"),
    kpiAcc: document.getElementById("kpi-accuracy"),
    kpiAccSub: document.getElementById("kpi-accuracy-sub"),
    kpiTok: document.getElementById("kpi-tokens"),
    kpiTokSub: document.getElementById("kpi-tokens-sub"),
    kpiMc: document.getElementById("kpi-mcnemar"),
    kpiMcSub: document.getElementById("kpi-mcnemar-sub"),
    kpiUsage: document.getElementById("kpi-usage"),
    kpiUsageSub: document.getElementById("kpi-usage-sub"),
    phylogeny: document.getElementById("phylogeny-container"),
    fitnessChart: document.getElementById("fitness-chart-container"),
    paretoChart: document.getElementById("pareto-chart-container"),
    crossMatrixPanel: document.getElementById("cross-matrix-panel"),
    crossMatrixTable: document.getElementById("cross-matrix-table"),
    inspTitle: document.getElementById("inspector-title"),
    inspMeta: document.getElementById("inspector-meta"),
    inspBadges: document.getElementById("inspector-badges"),
    inspCompareBtn: document.getElementById("insp-compare-btn"),
    inspPrompt: document.getElementById("inspector-prompt"),
    inspShots: document.getElementById("inspector-fewshots"),
    diffLeft: document.getElementById("diff-left"),
    diffRight: document.getElementById("diff-right"),
    diffSwap: document.getElementById("diff-swap-btn"),
    diffMeta: document.getElementById("diff-meta"),
    diffOutput: document.getElementById("diff-output"),
    mcTable: document.getElementById("mcnemar-table-container"),
    cmTable: document.getElementById("confusion-table-container"),
    traceBody: document.getElementById("trace-tbody"),
    eventLog: document.getElementById("event-log"),
    sseIndicator: document.getElementById("sse-indicator"),
    uploadInput: document.getElementById("upload-run-input"),
    // Playground
    pgSubtitle: document.getElementById("pg-subtitle"),
    pgCandidate: document.getElementById("pg-candidate"),
    pgProvider: document.getElementById("pg-provider"),
    pgModel: document.getElementById("pg-model"),
    pgBaseURL: document.getElementById("pg-baseurl"),
    pgAPIKey: document.getElementById("pg-apikey"),
    pgMetric: document.getElementById("pg-metric"),
    pgInput: document.getElementById("pg-input"),
    pgExpected: document.getElementById("pg-expected"),
    pgRunBtn: document.getElementById("pg-run-btn"),
    pgErr: document.getElementById("pg-error"),
    pgBaseMeta: document.getElementById("pg-base-meta"),
    pgBaseOut: document.getElementById("pg-base-out"),
    pgCandMeta: document.getElementById("pg-cand-meta"),
    pgCandOut: document.getElementById("pg-cand-out"),
    // WASM Clause & Schema Sandbox
    sbAlpha: document.getElementById("sb-alpha"),
    sbGateBadge: document.getElementById("sb-gate-badge"),
    sbTokensPill: document.getElementById("sb-tokens-pill"),
    sbClauses: document.getElementById("sb-clauses"),
    sbValidateBtn: document.getElementById("sb-validate-btn"),
    sbJsonInput: document.getElementById("sb-json-input"),
    sbSchemaStatus: document.getElementById("sb-schema-status"),
    sbMcReadout: document.getElementById("sb-mcnemar-readout"),
    // Launcher
    lnDemoNotice: document.getElementById("ln-demo-notice"),
    lnProvider: document.getElementById("ln-provider"),
    lnModel: document.getElementById("ln-model"),
    lnBaseURL: document.getElementById("ln-baseurl"),
    lnAPIKey: document.getElementById("ln-apikey"),
    lnMetric: document.getElementById("ln-metric"),
    lnGens: document.getElementById("ln-gens"),
    lnPop: document.getElementById("ln-pop"),
    lnPrompt: document.getElementById("ln-prompt"),
    lnSchema: document.getElementById("ln-schema"),
    lnDataset: document.getElementById("ln-dataset"),
    lnEarlyStop: document.getElementById("ln-earlystop"),
    lnPrune: document.getElementById("ln-prune"),
    lnStartBtn: document.getElementById("launch-start-btn"),
    lnStopBtn: document.getElementById("launch-stop-btn"),
    lnStatus: document.getElementById("ln-status")
  };

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v) {
    return (Number(v || 0) * 100).toFixed(1) + "%";
  }

  function candReport(ind) {
    if (!ind) return {};
    if (ind.val_report && ind.val_report.total > 0) return ind.val_report;
    return ind.train_report || {};
  }

  function syncURLParams(patch) {
    try {
      const url = new URL(window.location.href);
      Object.entries(patch).forEach(([k, v]) => {
        if (v == null || v === "") url.searchParams.delete(k);
        else url.searchParams.set(k, String(v));
      });
      window.history.replaceState({}, "", url.toString());
    } catch (_) { /* ignore */ }
  }

  function getURLParam(key) {
    try {
      return new URLSearchParams(window.location.search).get(key) || "";
    } catch (_) {
      return "";
    }
  }

  // Dual Transport Adapter: Go local server vs Vercel static/WASM replay
  const CockpitTransport = {
    async detectMode() {
      if (window.__DEMO_MODE__ === true) {
        state.mode = "demo";
        return "demo";
      }
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        const ct = res.headers.get("content-type") || "";
        if (res.ok && ct.includes("application/json")) {
          state.mode = "local";
          return "local";
        }
      } catch (_) { /* fallback to demo */ }
      state.mode = "demo";
      return "demo";
    },

    async initWasm() {
      const url = window.__WASM_URL__ || "/promptevolve.wasm";
      if (typeof Go === "undefined") return false;
      try {
        const go = new Go();
        const resp = await fetch(url);
        if (!resp.ok) return false;
        let mod;
        if (WebAssembly.instantiateStreaming) {
          mod = await WebAssembly.instantiateStreaming(resp, go.importObject);
        } else {
          const bytes = await resp.arrayBuffer();
          mod = await WebAssembly.instantiate(bytes, go.importObject);
        }
        go.run(mod.instance);
        state.wasmReady = typeof window.promptevolveWasm !== "undefined";
        return state.wasmReady;
      } catch (_) {
        return false;
      }
    },

    async listRuns() {
      if (state.mode === "local") {
        const resp = await fetch("/api/runs");
        if (!resp.ok) return [];
        const data = await resp.json();
        return data.runs || [];
      }
      const resp = await fetch("/demo_runs/manifest.json", { cache: "no-store" });
      if (!resp.ok) return [];
      const data = await resp.json();
      state.manifest = data.runs || [];
      return state.manifest;
    },

    async selectRun(file) {
      if (state.mode === "local") {
        const resp = await fetch("/api/runs/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ file })
        });
        return resp.ok;
      }
      const resp = await fetch(`/demo_runs/${encodeURIComponent(file)}`, { cache: "no-store" });
      if (!resp.ok) return false;
      const runObj = await resp.json();
      state.activeManifestItem = state.manifest.find((m) => m.file === file) || null;
      loadRunIntoSnapshot(runObj);
      return true;
    },

    async getDiff(leftID, rightID) {
      if (state.mode === "local") {
        const res = await fetch(`/api/diff?left=${encodeURIComponent(leftID)}&right=${encodeURIComponent(rightID)}`);
        if (!res.ok) return null;
        return res.json();
      }
      const cands = dedupeCandidates((state.snapshot && state.snapshot.candidates) || []);
      const leftInd = cands.find((c) => c.candidate.id === leftID);
      const rightInd = cands.find((c) => c.candidate.id === rightID);
      if (!leftInd || !rightInd) return null;
      const leftText = renderCandidateFull(leftInd.candidate);
      const rightText = renderCandidateFull(rightInd.candidate);
      const lines = state.wasmReady
        ? JSON.parse(window.promptevolveWasm.lineDiff(leftText, rightText))
        : jsLineDiff(leftText, rightText);
      const leftTok = state.wasmReady ? window.promptevolveWasm.countTokens(leftText) : candReport(leftInd).prompt_tokens || 0;
      const rightTok = state.wasmReady ? window.promptevolveWasm.countTokens(rightText) : candReport(rightInd).prompt_tokens || 0;
      return {
        left_id: leftID,
        right_id: rightID,
        left_tokens: leftTok,
        right_tokens: rightTok,
        left_accuracy: candReport(leftInd).accuracy || 0,
        right_accuracy: candReport(rightInd).accuracy || 0,
        lines
      };
    }
  };

  function renderCandidateFull(cand) {
    let out = (cand.system_prompt || "").trim();
    const shots = cand.few_shots || [];
    if (shots.length > 0) {
      out += "\n\n### Reference Examples\n";
      shots.forEach((fs, idx) => {
        out += `\nExample ${idx + 1}:\nInput: ${(fs.input || "").trim()}\n`;
        if (fs.reasoning && fs.reasoning.trim()) {
          out += `Reasoning: ${fs.reasoning.trim()}\n`;
        }
        out += `Output: ${(fs.output || "").trim()}\n`;
      });
    }
    return out;
  }

  function jsLineDiff(a, b) {
    const la = a.replace(/\r\n/g, "\n").split("\n");
    const lb = b.replace(/\r\n/g, "\n").split("\n");
    const m = la.length, n = lb.length;
    const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        if (la[i] === lb[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
        else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    const out = [];
    let i = 0, j = 0;
    while (i < m && j < n) {
      if (la[i] === lb[j]) { out.push({ type: "same", text: la[i++] }); j++; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) out.push({ type: "del", text: la[i++] });
      else out.push({ type: "add", text: lb[j++] });
    }
    while (i < m) out.push({ type: "del", text: la[i++] });
    while (j < n) out.push({ type: "add", text: lb[j++] });
    return out;
  }

  function loadRunIntoSnapshot(runObj) {
    stopReplay();
    state.fullResult = runObj;
    state.events = [
      { type: "start", message: `Loaded ${runObj.run_id} (${runObj.dataset_total || 0} examples)`, timestamp: runObj.started_at },
      { type: "stats", message: `McNemar p=${Number((runObj.mcnemar && runObj.mcnemar.p_value) || 1).toFixed(6)}`, timestamp: runObj.completed_at },
      { type: "complete", message: `Winner ${runObj.best ? runObj.best.candidate.id : ""}`, timestamp: runObj.completed_at }
    ];
    state.snapshot = {
      running: false,
      status: "completed",
      events: state.events,
      generations: runObj.generations || [],
      candidates: runObj.all_individuals || [],
      result: runObj
    };
    const qCand = getURLParam("cand");
    state.selectedID = qCand || (runObj.best && runObj.best.candidate ? runObj.best.candidate.id : null);
    renderAll();
  }

  function stopReplay() {
    if (state.replayTimer) {
      clearTimeout(state.replayTimer);
      state.replayTimer = null;
    }
  }

  function startReplay() {
    const full = state.fullResult || (state.snapshot && state.snapshot.result);
    if (!full) return;
    stopReplay();

    const speed = Number(els.replaySpeed.value);
    if (speed === 0) {
      loadRunIntoSnapshot(full);
      return;
    }

    const stepMs = speed === 3 ? 280 : 850;
    const gens = full.generations || [];
    const queue = [];
    queue.push({ type: "start", message: `Split ${full.dataset_total} examples: train=${full.train_count}, val=${full.val_count}, holdout=${full.holdout_count}` });
    if (full.baseline) {
      queue.push({ type: "baseline", generation: 0, candidate: full.baseline, message: `Baseline val_acc=${pct(candReport(full.baseline).accuracy)}` });
    }
    gens.forEach((g) => {
      (g.individuals || []).forEach((ind) => {
        if (ind.candidate.id !== (full.baseline && full.baseline.candidate.id)) {
          queue.push({ type: "candidate", generation: g.generation, candidate: ind, message: `Gen ${g.generation} ${ind.candidate.id} (${ind.candidate.mutation_op}): acc=${pct(candReport(ind).accuracy)}` });
        }
      });
      queue.push({ type: "generation", generation: g.generation, summary: g, message: `Generation ${g.generation} best=${g.best_id} acc=${pct(g.best_accuracy)}` });
    });
    if (full.prune) {
      queue.push({ type: "prune", message: `Ablation pruned ${(full.prune.removed_clauses || []).length} clauses (${full.prune.original_tokens} -> ${full.prune.pruned_tokens} tokens)` });
    }
    queue.push({ type: "stats", message: `Holdout McNemar p=${Number(full.mcnemar.p_value).toFixed(6)}, delta=${(full.mcnemar.delta_acc * 100).toFixed(1)}%` });
    queue.push({ type: "complete", result: full, message: `Evolution complete: Winner ${full.best.candidate.id}` });

    state.events = [];
    state.snapshot = { running: true, status: "replaying", events: [], generations: [], candidates: [], result: null };
    state.selectedID = null;
    renderAll();

    let idx = 0;
    function tick() {
      if (idx >= queue.length) {
        state.replayTimer = null;
        return;
      }
      const ev = Object.assign({ timestamp: new Date().toISOString() }, queue[idx++]);
      state.events.push(ev);
      if (ev.candidate) state.snapshot.candidates.push(ev.candidate);
      if (ev.summary) state.snapshot.generations.push(ev.summary);
      if (ev.type === "complete") {
        state.snapshot.running = false;
        state.snapshot.status = "completed";
        state.snapshot.result = ev.result;
        state.snapshot.candidates = full.all_individuals || state.snapshot.candidates;
        state.snapshot.generations = full.generations || state.snapshot.generations;
      }
      renderAll();
      state.replayTimer = setTimeout(tick, stepMs);
    }
    tick();
  }

  function activateTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const match = b.dataset.tab === tabName;
      b.classList.toggle("active", match);
      b.setAttribute("aria-selected", match ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === "tab-" + tabName);
    });
    syncURLParams({ tab: tabName });
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  els.openLauncherBtn.addEventListener("click", () => activateTab("launcher"));
  els.replayBtn.addEventListener("click", startReplay);

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.traceFilter = btn.dataset.filter;
      renderTraces();
    });
  });

  els.uploadInput.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const text = await file.text();
    if (state.mode === "local") {
      const resp = await fetch("/api/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: text
      });
      if (resp.ok) {
        state.selectedID = null;
        await fetchSnapshot();
      }
    } else {
      loadRunIntoSnapshot(JSON.parse(text));
    }
  });

  els.runSelect.addEventListener("change", async () => {
    const file = els.runSelect.value;
    if (!file) return;
    state.selectedID = null;
    const slug = file.replace(/\.json$/i, "");
    syncURLParams({ run: slug, cand: "" });
    const ok = await CockpitTransport.selectRun(file);
    if (ok && state.mode === "local") {
      await fetchSnapshot();
    }
  });

  els.exportBtn.addEventListener("click", (e) => {
    if (state.mode === "local") return; // normal server download
    e.preventDefault();
    const res = state.fullResult || (state.snapshot && state.snapshot.result);
    if (!res) return;
    const yamlText = state.wasmReady
      ? window.promptevolveWasm.renderYAML(JSON.stringify(res))
      : fallbackYAML(res);
    const blob = new Blob([yamlText], { type: "application/x-yaml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${res.run_id || "optimized"}.prompt.yaml`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  function fallbackYAML(res) {
    const cand = res.best && res.best.candidate ? res.best.candidate : {};
    return `schema_version: "1.0"\nrun_id: "${res.run_id || ""}"\ncandidate_id: "${cand.id || ""}"\nsystem_prompt: |\n  ${(cand.system_prompt || "").replace(/\n/g, "\n  ")}\n`;
  }

  els.diffLeft.addEventListener("change", loadDiff);
  els.diffRight.addEventListener("change", loadDiff);
  els.diffSwap.addEventListener("click", () => {
    const l = els.diffLeft.value;
    els.diffLeft.value = els.diffRight.value;
    els.diffRight.value = l;
    loadDiff();
  });

  els.pgRunBtn.addEventListener("click", runPlayground);
  els.inspCompareBtn.addEventListener("click", () => {
    const res = state.fullResult || (state.snapshot && state.snapshot.result);
    if (res && res.baseline && state.selectedID) {
      els.diffLeft.value = res.baseline.candidate.id;
      els.diffRight.value = state.selectedID;
      loadDiff();
    }
    activateTab("diff");
  });
  els.sbAlpha.addEventListener("change", recomputeSandboxMcNemar);
  els.sbValidateBtn.addEventListener("click", validateSandboxJSON);
  els.lnStartBtn.addEventListener("click", startLauncherSweep);
  els.lnStopBtn.addEventListener("click", async () => {
    if (state.mode === "local") {
      await fetch("/api/optimize/stop", { method: "POST" });
    } else {
      stopReplay();
    }
  });

  async function refreshRunsList() {
    const runs = await CockpitTransport.listRuns();
    if (runs.length === 0) {
      const curID = state.snapshot && state.snapshot.result ? state.snapshot.result.run_id : "";
      els.runSelect.innerHTML = `<option value="">${esc(curID || "No saved runs")}</option>`;
      return runs;
    }
    const prev = els.runSelect.value;
    els.runSelect.innerHTML = runs.map((r) => {
      const label = r.title ? `${r.title}` : r.run_id;
      return `<option value="${esc(r.file)}">${esc(label)} (${(r.accuracy_delta * 100 >= 0 ? "+" : "") + (r.accuracy_delta * 100).toFixed(1)}%, p=${Number(r.p_value).toFixed(4)})</option>`;
    }).join("");
    if (prev && runs.some((r) => r.file === prev)) {
      els.runSelect.value = prev;
    }
    return runs;
  }

  async function refreshHealth() {
    if (state.mode !== "local") {
      els.heapBadge.textContent = state.wasmReady ? "Go WASM Ready" : "Static Replay";
      return;
    }
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      els.heapBadge.textContent = `Heap ${Number(data.heap_alloc_mb || 0).toFixed(1)} MB`;
    } catch (_) { /* ignore */ }
  }

  async function fetchSnapshot() {
    if (state.mode !== "local") return;
    const res = await fetch("/api/state");
    if (!res.ok) return;
    state.snapshot = await res.json();
    if (state.snapshot && state.snapshot.result) {
      state.fullResult = state.snapshot.result;
    }
    renderAll();
  }

  function connectSSE() {
    if (state.mode !== "local") {
      els.sseIndicator.textContent = "Replay Stream Ready";
      els.sseIndicator.className = "pill pill-pass";
      return;
    }
    const es = new EventSource("/api/events");
    es.addEventListener("open", () => {
      els.sseIndicator.textContent = "Connected";
      els.sseIndicator.className = "pill pill-pass";
    });
    es.addEventListener("snapshot", (ev) => {
      state.snapshot = JSON.parse(ev.data);
      if (state.snapshot && state.snapshot.result) state.fullResult = state.snapshot.result;
      state.events = (state.snapshot && state.snapshot.events) || [];
      renderAll();
    });
    es.addEventListener("evolve", (ev) => {
      const eventObj = JSON.parse(ev.data);
      state.events.push(eventObj);
      if (state.events.length > 300) state.events.shift();
      renderEvents();
      fetchSnapshot();
      if (eventObj.type === "complete") {
        refreshRunsList();
      }
    });
    es.addEventListener("error", () => {
      els.sseIndicator.textContent = "Reconnecting...";
      els.sseIndicator.className = "pill pill-live";
    });
  }

  function renderAll() {
    const snap = state.snapshot;
    if (!snap) return;

    const res = snap.result;
    if (snap.running) {
      els.statusBadge.textContent = snap.status === "replaying" ? "Replaying" : "Running";
      els.statusBadge.className = "pill pill-live";
    } else if (res) {
      els.statusBadge.textContent = "Completed";
      els.statusBadge.className = "pill pill-pass";
    } else {
      els.statusBadge.textContent = snap.status || "Idle";
      els.statusBadge.className = "pill pill-idle";
    }

    renderKPIs(snap);
    renderPhylogeny(snap);
    renderFitnessChart(snap);
    renderParetoChart(snap);
    renderCrossMatrix(snap);
    populateCandidateSelects(snap);
    renderMatrices(snap);
    renderTraces();
    renderEvents();
    renderSandboxClauses(snap);

    if (!state.selectedID) {
      if (res && res.best) selectCandidate(res.best.candidate.id);
      else if (snap.candidates && snap.candidates.length > 0) {
        selectCandidate(snap.candidates[snap.candidates.length - 1].candidate.id);
      }
    } else {
      selectCandidate(state.selectedID);
    }
  }

  function renderKPIs(snap) {
    const res = snap.result;
    if (!res) {
      const cands = snap.candidates || [];
      els.kpiAcc.textContent = cands.length ? pct(candReport(cands[cands.length - 1]).accuracy) : "--";
      els.kpiAccSub.textContent = cands.length ? `${cands.length} candidates evaluated` : "Waiting for data";
      els.kpiTok.textContent = cands.length ? String(candReport(cands[cands.length - 1]).prompt_tokens || "--") : "--";
      els.kpiMc.textContent = "Pending";
      els.kpiMc.style.color = "var(--text-muted)";
      els.kpiUsage.textContent = "--";
      return;
    }

    const baseAcc = res.baseline_holdout ? res.baseline_holdout.accuracy : candReport(res.baseline).accuracy;
    const bestAcc = res.best_holdout ? res.best_holdout.accuracy : candReport(res.best).accuracy;
    const delta = (bestAcc - baseAcc) * 100;
    els.kpiAcc.textContent = `${pct(bestAcc)} (${delta >= 0 ? "+" : ""}${delta.toFixed(1)}%)`;
    els.kpiAccSub.textContent = `Baseline ${pct(baseAcc)} on ${res.holdout_count} holdout items`;

    const bTok = candReport(res.baseline).prompt_tokens || 0;
    const wTok = candReport(res.best).prompt_tokens || 0;
    const tDelta = Number(res.token_delta_pct || 0);
    const sav1M = Number(res.est_savings_per_1m_calls || 0);
    els.kpiTok.textContent = `${wTok} (${tDelta >= 0 ? "+" : ""}${tDelta.toFixed(1)}%)`;
    els.kpiTokSub.textContent = sav1M > 0
      ? `Baseline ${bTok}t -> ${wTok}t | ~$${sav1M.toFixed(2)} saved / 1M calls`
      : `Baseline ${bTok} tokens -> Evolved ${wTok} tokens`;

    const mc = res.mcnemar || {};
    els.kpiMc.textContent = mc.significant ? `PASS p=${Number(mc.p_value).toFixed(4)}` : `p=${Number(mc.p_value || 1).toFixed(4)}`;
    els.kpiMc.style.color = mc.significant ? "var(--accent)" : "var(--amber)";
    const bs = res.bootstrap || {};
    els.kpiMcSub.textContent = `chi2=${Number(mc.chi_squared || 0).toFixed(2)}, 99% CI [${(Number(bs.ci_lower || 0) * 100).toFixed(1)}%, ${(Number(bs.ci_upper || 0) * 100).toFixed(1)}%]`;

    const u = res.usage || {};
    const p95 = res.best_holdout ? Number(res.best_holdout.p95_latency_ms || 0).toFixed(0) : "0";
    els.kpiUsage.textContent = `$${Number(u.estimated_cost_usd || 0).toFixed(4)} | P95 ${p95}ms`;
    els.kpiUsageSub.textContent = `${u.requests || 0} calls, ${u.cache_hits || 0} cache hits`;
  }

  function renderPhylogeny(snap) {
    const cands = dedupeCandidates(snap.candidates || []);
    if (cands.length === 0) {
      els.phylogeny.innerHTML = `<div class="empty-state">Load an evolution run JSON or start a sweep in Run Launcher.</div>`;
      return;
    }

    const res = snap.result;
    const winID = res && res.best ? res.best.candidate.id : "";
    const paretoSet = new Set((res && res.pareto_ids) || []);

    const byGen = new Map();
    const pos = new Map();
    let maxGen = 0;
    cands.forEach((ind) => {
      const g = ind.candidate.generation || 0;
      if (g > maxGen) maxGen = g;
      if (!byGen.has(g)) byGen.set(g, []);
      byGen.get(g).push(ind);
    });

    const nodeW = 168;
    const nodeH = 58;
    const colGap = 215;
    const rowGap = 72;
    let maxRows = 1;
    byGen.forEach((list) => { if (list.length > maxRows) maxRows = list.length; });

    const svgW = Math.max(700, (maxGen + 1) * colGap + 60);
    const svgH = Math.max(220, maxRows * rowGap + 48);

    for (let g = 0; g <= maxGen; g++) {
      const list = byGen.get(g) || [];
      list.forEach((ind, idx) => {
        const x = 24 + g * colGap;
        const totalH = list.length * rowGap;
        const startY = (svgH - totalH) / 2 + 16;
        const y = startY + idx * rowGap;
        pos.set(ind.candidate.id, { x, y, ind });
      });
    }

    let svg = `<svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= maxGen; g++) {
      const x = 24 + g * colGap;
      svg += `<text x="${x}" y="22" fill="#93a1b8" font-size="11" font-family="monospace">GEN ${g}</text>`;
    }

    cands.forEach((ind) => {
      const childPos = pos.get(ind.candidate.id);
      const parents = ind.candidate.parent_ids || [];
      parents.forEach((pid) => {
        const pPos = pos.get(pid);
        if (!pPos || !childPos) return;
        const x1 = pPos.x + nodeW;
        const y1 = pPos.y + nodeH / 2;
        const x2 = childPos.x;
        const y2 = childPos.y + nodeH / 2;
        const cx = (x1 + x2) / 2;
        const isWinEdge = ind.candidate.id === winID;
        const stroke = isWinEdge ? "#10b981" : "#2f3d56";
        const sw = isWinEdge ? 2.4 : 1.4;
        svg += `<path d="M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-width="${sw}" />`;
      });
    });

    cands.forEach((ind) => {
      const p = pos.get(ind.candidate.id);
      const rep = candReport(ind);
      const isWin = ind.candidate.id === winID;
      const isPareto = paretoSet.has(ind.candidate.id);
      const isSelected = ind.candidate.id === state.selectedID;
      let stroke = "#2a354b";
      let fill = "#141b28";
      if (isPareto) stroke = "#38bdf8";
      if (isWin) {
        stroke = "#10b981";
        fill = "#0f241f";
      }
      if (isSelected) stroke = "#ffffff";

      const accText = rep.early_stopped ? "early-stop" : `acc ${pct(rep.accuracy)}`;
      svg += `<g class="tree-node" data-id="${esc(ind.candidate.id)}" transform="translate(${p.x},${p.y})">
        <rect width="${nodeW}" height="${nodeH}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${isWin || isSelected ? 2.2 : 1.3}" />
        <text x="10" y="20" fill="#e6edf7" font-size="11.5" font-weight="600" font-family="monospace">${esc(ind.candidate.id)}</text>
        <text x="10" y="37" fill="#93a1b8" font-size="10.5" font-family="monospace">op: ${esc(ind.candidate.mutation_op)}</text>
        <text x="10" y="53" fill="${isWin ? "#34d399" : "#38bdf8"}" font-size="11" font-family="monospace">${accText} | ${rep.prompt_tokens || 0}t</text>
      </g>`;
    });

    svg += "</svg>";
    els.phylogeny.innerHTML = svg;

    els.phylogeny.querySelectorAll(".tree-node").forEach((g) => {
      g.addEventListener("click", () => selectCandidate(g.dataset.id));
    });
  }

  function renderFitnessChart(snap) {
    const gens = snap.generations || [];
    if (gens.length === 0) {
      els.fitnessChart.innerHTML = `<div class="empty-state">No generation telemetry yet.</div>`;
      return;
    }
    const w = 540, h = 210, padL = 44, padR = 20, padT = 20, padB = 30;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const maxG = Math.max(1, gens.length - 1);
    const xFor = (idx) => padL + (idx / maxG) * plotW;
    const yFor = (val) => padT + (1 - Math.max(0, Math.min(1, val))) * plotH;

    let accPts = [];
    let fitPts = [];
    let meanPts = [];
    gens.forEach((g, idx) => {
      const x = xFor(idx);
      accPts.push(`${x.toFixed(1)},${yFor(g.best_accuracy).toFixed(1)}`);
      fitPts.push(`${x.toFixed(1)},${yFor(g.best_fitness).toFixed(1)}`);
      meanPts.push(`${x.toFixed(1)},${yFor(g.mean_fitness).toFixed(1)}`);
    });

    let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="210" xmlns="http://www.w3.org/2000/svg">`;
    [0, 0.25, 0.5, 0.75, 1].forEach((tick) => {
      const y = yFor(tick);
      svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#1f293b" stroke-dasharray="3 3" />`;
      svg += `<text x="6" y="${y + 4}" fill="#93a1b8" font-size="10" font-family="monospace">${(tick * 100).toFixed(0)}%</text>`;
    });

    svg += `<polyline fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4 3" points="${meanPts.join(" ")}" />`;
    svg += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${fitPts.join(" ")}" />`;
    svg += `<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="${accPts.join(" ")}" />`;

    gens.forEach((g, idx) => {
      const x = xFor(idx);
      svg += `<circle cx="${x}" cy="${yFor(g.best_accuracy)}" r="4" fill="#10b981"><title>Gen ${g.generation}: Best Acc ${pct(g.best_accuracy)}, Best Fit ${g.best_fitness.toFixed(3)}</title></circle>`;
      svg += `<text x="${x - 8}" y="${h - 8}" fill="#93a1b8" font-size="10" font-family="monospace">G${g.generation}</text>`;
    });

    svg += `<text x="${padL}" y="12" fill="#10b981" font-size="10" font-family="monospace">Best Accuracy</text>`;
    svg += `<text x="${padL + 110}" y="12" fill="#38bdf8" font-size="10" font-family="monospace">Best Fitness</text>`;
    svg += `<text x="${padL + 215}" y="12" fill="#93a1b8" font-size="10" font-family="monospace">Mean Fitness</text>`;
    svg += `</svg>`;
    els.fitnessChart.innerHTML = svg;
  }

  function renderParetoChart(snap) {
    const cands = dedupeCandidates(snap.candidates || []);
    if (cands.length === 0) {
      els.paretoChart.innerHTML = `<div class="empty-state">No candidate points yet.</div>`;
      return;
    }
    const res = snap.result;
    const paretoSet = new Set((res && res.pareto_ids) || []);
    const winID = res && res.best ? res.best.candidate.id : "";

    let maxTok = 100;
    cands.forEach((c) => {
      const t = candReport(c).prompt_tokens || 0;
      if (t > maxTok) maxTok = t;
    });
    maxTok = Math.ceil(maxTok * 1.15);

    const w = 540, h = 210, padL = 44, padR = 20, padT = 20, padB = 30;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const xFor = (tok) => padL + (tok / maxTok) * plotW;
    const yFor = (acc) => padT + (1 - Math.max(0, Math.min(1, acc))) * plotH;

    let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="210" xmlns="http://www.w3.org/2000/svg">`;
    [0, 0.5, 1].forEach((tick) => {
      const y = yFor(tick);
      svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#1f293b" stroke-dasharray="3 3" />`;
      svg += `<text x="6" y="${y + 4}" fill="#93a1b8" font-size="10" font-family="monospace">${(tick * 100).toFixed(0)}%</text>`;
    });

    cands.forEach((ind) => {
      const rep = candReport(ind);
      if (rep.early_stopped) return;
      const cx = xFor(rep.prompt_tokens || 0);
      const cy = yFor(rep.accuracy || 0);
      const isWin = ind.candidate.id === winID;
      const isP = paretoSet.has(ind.candidate.id);
      const fill = isWin ? "#10b981" : (isP ? "#38bdf8" : "#64748b");
      const r = isWin ? 6 : (isP ? 5 : 4);
      svg += `<circle class="pareto-point" data-id="${esc(ind.candidate.id)}" style="cursor:pointer" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" opacity="0.9">
        <title>${esc(ind.candidate.id)}: acc ${pct(rep.accuracy)}, ${rep.prompt_tokens} tokens (click to inspect)</title>
      </circle>`;
    });

    svg += `<text x="${padL}" y="${h - 8}" fill="#93a1b8" font-size="10" font-family="monospace">0 tokens</text>`;
    svg += `<text x="${w - 86}" y="${h - 8}" fill="#93a1b8" font-size="10" font-family="monospace">${maxTok} tokens</text>`;
    svg += `</svg>`;
    els.paretoChart.innerHTML = svg;
    els.paretoChart.querySelectorAll(".pareto-point").forEach((pt) => {
      pt.addEventListener("click", () => selectCandidate(pt.dataset.id));
    });
  }

  function renderCrossMatrix(snap) {
    const res = snap.result;
    if (!res || !res.matrix || !res.matrix.rows || res.matrix.rows.length === 0) {
      els.crossMatrixPanel.style.display = "none";
      return;
    }
    els.crossMatrixPanel.style.display = "flex";
    const rows = res.matrix.rows.map((r) => {
      if (r.error) {
        return `<tr><td>${esc(r.provider)}</td><td>${esc(r.model)}</td><td colspan="6">${esc(r.error)}</td></tr>`;
      }
      return `<tr>
        <td>${esc(r.provider)}</td>
        <td class="mono-cell">${esc(r.model)}</td>
        <td class="stat-num">${pct(r.baseline_acc)}</td>
        <td class="stat-num">${pct(r.evolved_acc)}</td>
        <td class="stat-num" style="color:var(--accent)">${r.delta_acc >= 0 ? "+" : ""}${(r.delta_acc * 100).toFixed(1)}%</td>
        <td class="stat-num">${Number(r.mcnemar_p_value).toFixed(4)}</td>
        <td class="stat-num">${Number(r.evolved_p95_ms).toFixed(1)} ms</td>
        <td class="stat-num">$${Number(r.est_cost_per_1k_calls).toFixed(4)}</td>
      </tr>`;
    }).join("");
    els.crossMatrixTable.innerHTML = `<table class="stat-table">
      <thead><tr><th>Provider</th><th>Model</th><th class="stat-num">Baseline</th><th class="stat-num">Evolved</th><th class="stat-num">Delta</th><th class="stat-num">McNemar p</th><th class="stat-num">P95</th><th class="stat-num">$/1K Calls</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  }

  function selectCandidate(id) {
    const snap = state.snapshot;
    if (!snap) return;
    const list = dedupeCandidates(snap.candidates || []);
    const ind = list.find((c) => c.candidate.id === id);
    if (!ind) return;
    state.selectedID = id;
    syncURLParams({ cand: id, gen: ind.candidate.generation });
    const rep = candReport(ind);

    els.inspTitle.textContent = `Candidate: ${ind.candidate.id}`;
    els.inspMeta.textContent = `Generation ${ind.candidate.generation} | Operator: ${ind.candidate.mutation_op} | Parents: ${(ind.candidate.parent_ids || ["none"]).join(", ")}`;
    els.inspBadges.innerHTML = `
      <span class="pill pill-pass">Accuracy ${pct(rep.accuracy)}</span>
      <span class="pill pill-mono">Fitness ${Number(rep.fitness || 0).toFixed(4)}</span>
      <span class="pill pill-muted">${rep.prompt_tokens || 0} tokens</span>
    `;
    els.inspPrompt.textContent = ind.candidate.system_prompt || "";

    const shots = ind.candidate.few_shots || [];
    if (shots.length === 0) {
      els.inspShots.innerHTML = `<div class="empty-state" style="padding:14px">No few-shot demonstrations attached to this candidate.</div>`;
    } else {
      els.inspShots.innerHTML = shots.map((fs, i) => `
        <div class="fewshot-item">
          <div><strong>Example ${i + 1} Input:</strong> ${esc(fs.input)}</div>
          ${fs.reasoning ? `<div><strong>Reasoning:</strong> ${esc(fs.reasoning)}</div>` : ""}
          <div><strong>Output:</strong> ${esc(fs.output)}</div>
        </div>
      `).join("");
    }
    if (els.pgCandidate && Array.from(els.pgCandidate.options).some((o) => o.value === id)) {
      els.pgCandidate.value = id;
    }
    renderPhylogeny(snap);
  }

  function populateCandidateSelects(snap) {
    const cands = dedupeCandidates(snap.candidates || []);
    if (cands.length === 0) return;

    const prevL = els.diffLeft.value;
    const prevR = els.diffRight.value;
    const prevPg = els.pgCandidate.value;
    const opts = cands.map((c) => `<option value="${esc(c.candidate.id)}">${esc(c.candidate.id)} (${pct(candReport(c).accuracy)}, ${candReport(c).prompt_tokens || 0}t)</option>`).join("");
    els.diffLeft.innerHTML = opts;
    els.diffRight.innerHTML = opts;
    els.pgCandidate.innerHTML = opts;

    const res = snap.result;
    els.diffLeft.value = prevL && cands.some((c) => c.candidate.id === prevL)
      ? prevL
      : (res && res.baseline ? res.baseline.candidate.id : cands[0].candidate.id);
    els.diffRight.value = prevR && cands.some((c) => c.candidate.id === prevR)
      ? prevR
      : (res && res.best ? res.best.candidate.id : cands[cands.length - 1].candidate.id);
    els.pgCandidate.value = prevPg && cands.some((c) => c.candidate.id === prevPg)
      ? prevPg
      : (res && res.best ? res.best.candidate.id : cands[cands.length - 1].candidate.id);

    loadDiff();
  }

  async function loadDiff() {
    const left = els.diffLeft.value;
    const right = els.diffRight.value;
    if (!left || !right) return;
    const data = await CockpitTransport.getDiff(left, right);
    if (!data) return;

    const deltaTok = (data.right_tokens || 0) - (data.left_tokens || 0);
    const deltaAcc = ((data.right_accuracy || 0) - (data.left_accuracy || 0)) * 100;
    const tokCls = deltaTok <= 0 ? "diff-badge-gain" : "diff-badge-neutral";
    const accCls = deltaAcc > 0 ? "diff-badge-gain" : (deltaAcc < 0 ? "diff-badge-loss" : "diff-badge-neutral");

    els.diffMeta.innerHTML = `
      <span>${esc(data.left_id)} (${data.left_tokens}t, ${pct(data.left_accuracy)}) &rarr; ${esc(data.right_id)} (${data.right_tokens}t, ${pct(data.right_accuracy)})</span>
      <span class="diff-badge ${tokCls}">${deltaTok >= 0 ? "+" : ""}${deltaTok} tokens</span>
      <span class="diff-badge ${accCls}">${deltaAcc >= 0 ? "+" : ""}${deltaAcc.toFixed(1)}% accuracy</span>
    `;
    els.diffOutput.innerHTML = (data.lines || []).map((ln) => {
      const cls = ln.type === "add" ? "diff-line-add" : (ln.type === "del" ? "diff-line-del" : "diff-line-same");
      const sigil = ln.type === "add" ? "+" : (ln.type === "del" ? "-" : " ");
      const isExample = ln.type === "add" && (ln.text.startsWith("Example ") || ln.text.startsWith("Reasoning:") || ln.text.startsWith("Input:") || ln.text.startsWith("Output:"));
      const tag = isExample ? `<span class="diff-badge diff-badge-gain">few-shot</span>` : (ln.type === "del" ? `<span class="diff-badge diff-badge-loss">pruned</span>` : "");
      return `<div class="diff-line ${cls}"><span class="diff-sigil">${sigil}</span><span style="flex:1">${esc(ln.text)}</span>${tag}</div>`;
    }).join("");
  }

  function renderMatrices(snap) {
    const res = snap.result;
    if (!res) return;
    const mc = res.mcnemar || {};
    els.mcTable.innerHTML = `
      <table class="stat-table">
        <thead><tr><th></th><th class="stat-num">Evolved Pass</th><th class="stat-num">Evolved Fail</th></tr></thead>
        <tbody>
          <tr><td><strong>Baseline Pass</strong></td><td class="stat-num">${mc.n11 || 0}</td><td class="stat-num" style="color:var(--rose)">${mc.n10 || 0} (regressions)</td></tr>
          <tr><td><strong>Baseline Fail</strong></td><td class="stat-num" style="color:var(--accent)">${mc.n01 || 0} (gains)</td><td class="stat-num">${mc.n00 || 0}</td></tr>
        </tbody>
      </table>
      <p class="panel-desc" style="margin-top:10px">Method: <code>${esc(mc.method)}</code> | chi2=${Number(mc.chi_squared || 0).toFixed(4)} | p=${Number(mc.p_value || 1).toFixed(6)}</p>
    `;

    const bh = res.best_holdout || {};
    const cm = bh.confusion || {};
    els.cmTable.innerHTML = `
      <table class="stat-table">
        <thead><tr><th>Metric</th><th class="stat-num">Value</th></tr></thead>
        <tbody>
          <tr><td>True Positives / False Positives / FN</td><td class="stat-num">${cm.tp || 0} / ${cm.fp || 0} / ${cm.fn || 0}</td></tr>
          <tr><td>Precision / Recall / F1</td><td class="stat-num">${Number(cm.precision || 0).toFixed(3)} / ${Number(cm.recall || 0).toFixed(3)} / ${Number(cm.f1 || 0).toFixed(3)}</td></tr>
          <tr><td>Latency P50 / P95 / P99</td><td class="stat-num">${Number(bh.p50_latency_ms || 0).toFixed(1)} / ${Number(bh.p95_latency_ms || 0).toFixed(1)} / ${Number(bh.p99_latency_ms || 0).toFixed(1)} ms</td></tr>
        </tbody>
      </table>
    `;
  }

  function renderTraces() {
    const snap = state.snapshot;
    const res = snap && snap.result;
    if (!res || !res.best_holdout || !res.best_holdout.results) {
      els.traceBody.innerHTML = `<tr><td colspan="7" class="empty-cell">No holdout traces available.</td></tr>`;
      return;
    }
    const baseResults = (res.baseline_holdout && res.baseline_holdout.results) || [];
    const bestResults = res.best_holdout.results || [];
    const rows = [];

    for (let i = 0; i < bestResults.length; i++) {
      const b = baseResults[i] || {};
      const w = bestResults[i];
      let tag = "same-pass";
      if (!b.passed && w.passed) tag = "gain";
      else if (b.passed && !w.passed) tag = "regression";
      else if (!w.passed) tag = "fail";

      if (state.traceFilter === "gain" && tag !== "gain") continue;
      if (state.traceFilter === "regression" && tag !== "regression") continue;
      if (state.traceFilter === "fail" && w.passed) continue;

      const badge = tag === "gain"
        ? `<span class="pill pill-pass">GAIN</span>`
        : tag === "regression"
          ? `<span class="pill pill-fail">REGRESSION</span>`
          : w.passed
            ? `<span class="pill pill-muted">PASS</span>`
            : `<span class="pill pill-fail">FAIL</span>`;

      rows.push(`<tr>
        <td class="mono-cell">${esc(w.example_id)}</td>
        <td class="mono-cell">${esc(w.input)}</td>
        <td class="mono-cell">${esc(w.expected)}</td>
        <td class="mono-cell">${esc(b.actual || b.error || "")}</td>
        <td class="mono-cell">${esc(w.actual || w.error || "")}</td>
        <td>${badge}</td>
        <td><button class="btn btn-secondary btn-xs trace-test-btn" data-idx="${i}" type="button">Test</button></td>
      </tr>`);
    }

    els.traceBody.innerHTML = rows.length
      ? rows.join("")
      : `<tr><td colspan="7" class="empty-cell">No traces match the selected filter.</td></tr>`;

    els.traceBody.querySelectorAll(".trace-test-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.idx);
        const w = bestResults[idx];
        const b = baseResults[idx] || {};
        if (!w) return;
        els.pgInput.value = w.input || "";
        els.pgExpected.value = w.expected || "";
        els.sbJsonInput.value = w.actual || "";
        if (state.mode === "demo") {
          els.pgBaseOut.textContent = b.actual || b.error || "";
          els.pgCandOut.textContent = w.actual || w.error || "";
          els.pgBaseMeta.textContent = b.passed ? "PASS (Holdout)" : "FAIL (Holdout)";
          els.pgBaseMeta.className = b.passed ? "pill pill-pass" : "pill pill-fail";
          els.pgCandMeta.textContent = w.passed ? "PASS (Holdout)" : "FAIL (Holdout)";
          els.pgCandMeta.className = w.passed ? "pill pill-pass" : "pill pill-fail";
        }
        activateTab("playground");
        validateSandboxJSON();
      });
    });
  }

  function renderSandboxClauses(snap) {
    const res = snap && snap.result;
    if (!res || !res.best || !res.best.candidate) return;
    const cand = res.best.candidate;
    const promptText = cand.system_prompt || "";
    const clauses = state.wasmReady
      ? JSON.parse(window.promptevolveWasm.splitClauses(promptText))
      : promptText.split("\n").map((s) => s.trim()).filter(Boolean);

    els.sbClauses.innerHTML = clauses.map((c, idx) => `
      <label class="clause-item">
        <input type="checkbox" class="sb-clause-chk" data-idx="${idx}" checked>
        <span>${esc(c)}</span>
      </label>
    `).join("");

    els.sbClauses.querySelectorAll(".sb-clause-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        chk.closest(".clause-item").classList.toggle("pruned", !chk.checked);
        recomputeSandboxMcNemar();
      });
    });

    if (res.run_id !== state.lastSandboxRunID && res.best_holdout && res.best_holdout.results && res.best_holdout.results[0]) {
      els.sbJsonInput.value = res.best_holdout.results[0].actual || "";
      state.lastSandboxRunID = res.run_id || "";
    }
    recomputeSandboxMcNemar();
    validateSandboxJSON();
  }

  function recomputeSandboxMcNemar() {
    const res = state.fullResult || (state.snapshot && state.snapshot.result);
    if (!res || !res.baseline_holdout || !res.best_holdout) return;

    const checkedClauses = [];
    let totalClauses = 0;
    els.sbClauses.querySelectorAll(".sb-clause-chk").forEach((chk) => {
      totalClauses++;
      if (chk.checked) {
        checkedClauses.push(chk.nextElementSibling.textContent);
      }
    });
    const combinedPrompt = checkedClauses.join("\n");
    const tokens = state.wasmReady
      ? window.promptevolveWasm.countTokens(combinedPrompt)
      : Math.max(1, Math.round(combinedPrompt.length / 4));
    els.sbTokensPill.textContent = `${tokens} tokens`;

    const baseVec = res.baseline_holdout.pass_vector || [];
    const origCandVec = res.best_holdout.pass_vector || [];
    // If user prunes critical clauses in sandbox, reflect proportional holdout degradation deterministically;
    // when all clauses are kept, compute exact McNemar at the selected alpha.
    const ratio = totalClauses > 0 ? checkedClauses.length / totalClauses : 1;
    const simVec = origCandVec.map((passed, i) => {
      if (!passed) return false;
      if (ratio >= 0.99) return true;
      return (i / Math.max(1, origCandVec.length)) < ratio;
    });

    const alpha = Number(els.sbAlpha.value || 0.01);
    if (state.wasmReady && baseVec.length > 0 && baseVec.length === simVec.length) {
      const out = JSON.parse(window.promptevolveWasm.computeMcNemar(JSON.stringify(baseVec), JSON.stringify(simVec), alpha));
      if (out.mcnemar) {
        const mc = out.mcnemar;
        const bs = out.bootstrap || {};
        els.sbGateBadge.textContent = mc.significant ? `PROMOTE (p=${mc.p_value.toFixed(4)})` : `REJECT (p=${mc.p_value.toFixed(4)})`;
        els.sbGateBadge.className = mc.significant ? "pill pill-pass" : "pill pill-fail";
        els.sbMcReadout.textContent = [
          `Method:      ${mc.method}`,
          `Discordant:  n01=${mc.n01} gains, n10=${mc.n10} regressions`,
          `Chi-squared: ${mc.chi_squared.toFixed(4)} | p=${mc.p_value.toFixed(6)} (alpha=${alpha})`,
          `Delta Acc:   ${(mc.delta_acc * 100).toFixed(1)}% (99% CI [${((bs.ci_lower || 0) * 100).toFixed(1)}%, ${((bs.ci_upper || 0) * 100).toFixed(1)}%])`
        ].join("\n");
      }
    } else if (res.mcnemar) {
      const mc = res.mcnemar;
      const sig = mc.p_value < alpha && mc.delta_acc > 0;
      els.sbGateBadge.textContent = sig ? `PROMOTE (p=${mc.p_value.toFixed(4)})` : `REJECT (p=${mc.p_value.toFixed(4)})`;
      els.sbGateBadge.className = sig ? "pill pill-pass" : "pill pill-fail";
      els.sbMcReadout.textContent = `Method: ${mc.method} | n01=${mc.n01} gains, n10=${mc.n10} regressions | p=${mc.p_value.toFixed(6)}`;
    }
  }

  function validateSandboxJSON() {
    const raw = els.sbJsonInput.value.trim();
    if (!raw) {
      els.sbSchemaStatus.textContent = "Enter JSON output to validate";
      els.sbSchemaStatus.className = "pill pill-muted";
      return;
    }
    const schema = (state.activeManifestItem && state.activeManifestItem.schema_json) || "";
    if (state.wasmReady && schema) {
      const res = JSON.parse(window.promptevolveWasm.validateSchema(schema, raw));
      els.sbSchemaStatus.textContent = res.valid ? "Schema Valid (Go WASM)" : `Invalid: ${res.reason}`;
      els.sbSchemaStatus.className = res.valid ? "pill pill-pass" : "pill pill-fail";
      return;
    }
    try {
      JSON.parse(raw);
      els.sbSchemaStatus.textContent = "Valid JSON syntax";
      els.sbSchemaStatus.className = "pill pill-pass";
    } catch (err) {
      els.sbSchemaStatus.textContent = `Invalid JSON: ${err.message}`;
      els.sbSchemaStatus.className = "pill pill-fail";
    }
  }

  async function runPlayground() {
    els.pgErr.style.display = "none";
    if (state.mode !== "local") {
      const hasBYOK = Boolean(els.pgBaseURL.value.trim() || els.pgAPIKey.value.trim());
      if (hasBYOK) {
        await runBrowserBYOKPlayground();
        return;
      }
      // Without a custom endpoint/key, run local Go WASM metric scoring on holdout items
      const expected = els.pgExpected.value.trim();
      const res = state.fullResult || (state.snapshot && state.snapshot.result);
      const traces = (res && res.best_holdout && res.best_holdout.results) || [];
      const matchTrace = traces.find((t) => (t.input || "").trim() === els.pgInput.value.trim());
      if (matchTrace) {
        const schema = (state.activeManifestItem && state.activeManifestItem.schema_json) || "";
        const actual = matchTrace.actual || "";
        els.pgCandOut.textContent = actual;
        if (state.wasmReady) {
          const scored = JSON.parse(window.promptevolveWasm.scoreOutput(els.pgMetric.value, schema, expected || matchTrace.expected, actual));
          els.pgCandMeta.textContent = `${scored.passed ? "PASS" : "FAIL"} | Go WASM`;
          els.pgCandMeta.className = scored.passed ? "pill pill-pass" : "pill pill-fail";
        }
        return;
      }
      els.pgErr.textContent = "Demo mode validates holdout items locally via Go WASM, or enter an OpenAI-compatible Base URL / API Key for live browser inference.";
      els.pgErr.style.display = "block";
      return;
    }

    els.pgRunBtn.disabled = true;
    els.pgBaseOut.textContent = "Running...";
    els.pgCandOut.textContent = "Running...";
    try {
      const resp = await fetch("/api/playground", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_id: els.pgCandidate.value,
          input: els.pgInput.value,
          expected: els.pgExpected.value,
          provider: els.pgProvider.value,
          base_url: els.pgBaseURL.value,
          api_key: els.pgAPIKey.value,
          model: els.pgModel.value,
          metric: els.pgMetric.value
        })
      });
      if (!resp.ok) {
        els.pgErr.textContent = await resp.text();
        els.pgErr.style.display = "block";
        els.pgBaseOut.textContent = "";
        els.pgCandOut.textContent = "";
        return;
      }
      const data = await resp.json();
      const b = data.baseline || {};
      const c = data.candidate || {};
      els.pgBaseOut.textContent = b.error ? `ERROR: ${b.error}` : (b.output || "");
      els.pgCandOut.textContent = c.error ? `ERROR: ${c.error}` : (c.output || "");
      els.pgBaseMeta.textContent = formatSideMeta(b);
      els.pgBaseMeta.className = b.passed === true ? "pill pill-pass" : (b.passed === false ? "pill pill-fail" : "pill pill-muted");
      els.pgCandMeta.textContent = formatSideMeta(c);
      els.pgCandMeta.className = c.passed === true ? "pill pill-pass" : (c.passed === false ? "pill pill-fail" : "pill pill-muted");
    } finally {
      els.pgRunBtn.disabled = false;
    }
  }

  function resolveBrowserBaseURL(provider, customURL) {
    if (customURL && customURL.trim()) return customURL.trim().replace(/\/+$/, "");
    switch ((provider || "").toLowerCase()) {
      case "groq": return "https://api.groq.com/openai/v1";
      case "openrouter": return "https://openrouter.ai/api/v1";
      case "ollama": return "http://localhost:11434/v1";
      default: return "https://api.openai.com/v1";
    }
  }

  async function runBrowserBYOKPlayground() {
    const input = els.pgInput.value.trim();
    if (!input) {
      els.pgErr.textContent = "User Input is required.";
      els.pgErr.style.display = "block";
      return;
    }
    const cands = dedupeCandidates((state.snapshot && state.snapshot.candidates) || []);
    const res = state.fullResult || (state.snapshot && state.snapshot.result);
    const baseCand = res && res.baseline ? res.baseline.candidate : cands[0].candidate;
    const selInd = cands.find((c) => c.candidate.id === els.pgCandidate.value) || (res && res.best);
    const selCand = selInd ? selInd.candidate : baseCand;

    const baseURL = resolveBrowserBaseURL(els.pgProvider.value, els.pgBaseURL.value);
    const apiKey = els.pgAPIKey.value.trim();
    const model = els.pgModel.value.trim() || "gpt-4o-mini";
    const expected = els.pgExpected.value.trim();
    const schema = (state.activeManifestItem && state.activeManifestItem.schema_json) || "";

    els.pgRunBtn.disabled = true;
    els.pgBaseOut.textContent = "Running in browser (BYOK)...";
    els.pgCandOut.textContent = "Running in browser (BYOK)...";

    async function callOne(cand) {
      const t0 = performance.now();
      try {
        const headers = { "Content-Type": "application/json" };
        if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;
        const r = await fetch(`${baseURL}/chat/completions`, {
          method: "POST",
          headers,
          body: JSON.stringify({
            model,
            temperature: 0,
            messages: [
              { role: "system", content: renderCandidateFull(cand) },
              { role: "user", content: input }
            ]
          })
        });
        const latencyMs = Math.round(performance.now() - t0);
        if (!r.ok) {
          return { error: `HTTP ${r.status}: ${await r.text()}`, latency_ms: latencyMs, tokens: 0 };
        }
        const data = await r.json();
        const content = (data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content) || "";
        const usage = data.usage || {};
        const tokens = (usage.prompt_tokens || 0) + (usage.completion_tokens || 0);
        const side = { output: content, latency_ms: latencyMs, tokens };
        if ((expected || schema) && state.wasmReady) {
          const scored = JSON.parse(window.promptevolveWasm.scoreOutput(els.pgMetric.value, schema, expected, content));
          side.passed = scored.passed;
          side.score = scored.score;
        }
        return side;
      } catch (err) {
        return { error: err.message || String(err), latency_ms: Math.round(performance.now() - t0), tokens: 0 };
      }
    }

    try {
      const [b, c] = await Promise.all([callOne(baseCand), callOne(selCand)]);
      els.pgBaseOut.textContent = b.error ? `ERROR: ${b.error}` : (b.output || "");
      els.pgCandOut.textContent = c.error ? `ERROR: ${c.error}` : (c.output || "");
      els.pgBaseMeta.textContent = formatSideMeta(b);
      els.pgBaseMeta.className = b.passed === true ? "pill pill-pass" : (b.passed === false ? "pill pill-fail" : "pill pill-muted");
      els.pgCandMeta.textContent = formatSideMeta(c);
      els.pgCandMeta.className = c.passed === true ? "pill pill-pass" : (c.passed === false ? "pill pill-fail" : "pill pill-muted");
    } finally {
      els.pgRunBtn.disabled = false;
    }
  }

  function formatSideMeta(side) {
    const parts = [`${side.latency_ms || 0}ms`, `${side.tokens || 0}t`];
    if (side.passed === true) parts.unshift("PASS");
    if (side.passed === false) parts.unshift("FAIL");
    return parts.join(" | ");
  }

  async function startLauncherSweep() {
    if (state.mode !== "local") {
      activateTab("overview");
      startReplay();
      return;
    }
    els.lnStatus.style.display = "none";
    els.lnStartBtn.disabled = true;
    try {
      const resp = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: els.lnPrompt.value,
          dataset_jsonl: els.lnDataset.value,
          schema_json: els.lnSchema.value,
          provider: els.lnProvider.value,
          base_url: els.lnBaseURL.value,
          api_key: els.lnAPIKey.value,
          model: els.lnModel.value,
          metric: els.lnMetric.value,
          generations: Number(els.lnGens.value || 4),
          population: Number(els.lnPop.value || 6),
          early_stop: els.lnEarlyStop.checked,
          prune: els.lnPrune.checked
        })
      });
      if (!resp.ok) {
        els.lnStatus.textContent = await resp.text();
        els.lnStatus.style.display = "block";
        return;
      }
      state.selectedID = null;
      activateTab("overview");
    } finally {
      els.lnStartBtn.disabled = false;
    }
  }

  function renderEvents() {
    if (!state.events.length) {
      els.eventLog.innerHTML = `<div class="empty-state">Awaiting events...</div>`;
      return;
    }
    els.eventLog.innerHTML = state.events.slice().reverse().map((ev) => {
      const ts = ev.timestamp ? new Date(ev.timestamp).toLocaleTimeString() : "--:--:--";
      return `<div class="event-row">
        <span class="event-ts">${esc(ts)}</span>
        <span class="event-type">${esc(ev.type || "event")}</span>
        <span>${esc(ev.message || "")}</span>
      </div>`;
    }).join("");
  }

  function dedupeCandidates(list) {
    const map = new Map();
    list.forEach((ind) => {
      if (ind && ind.candidate && ind.candidate.id) {
        map.set(ind.candidate.id, ind);
      }
    });
    return Array.from(map.values());
  }

  async function boot() {
    const mode = await CockpitTransport.detectMode();
    if (mode === "local") {
      els.modeBadge.textContent = "Go Local";
      els.modeBadge.className = "pill pill-pass";
    } else {
      els.modeBadge.textContent = "Vercel Demo";
      els.modeBadge.className = "pill pill-mono";
      els.lnDemoNotice.style.display = "block";
      els.pgSubtitle.textContent = "Test holdout traces, toggle clauses to recompute McNemar p-values, and validate schemas via Go WebAssembly.";
      await CockpitTransport.initWasm();
    }

    const runs = await refreshRunsList();
    await refreshHealth();
    setInterval(refreshHealth, 5000);

    const qTab = getURLParam("tab");
    if (qTab && document.getElementById("tab-" + qTab)) {
      activateTab(qTab);
    }

    if (mode === "local") {
      connectSSE();
    } else {
      els.sseIndicator.textContent = "Replay Stream Ready";
      els.sseIndicator.className = "pill pill-pass";
      const qRun = getURLParam("run");
      let targetFile = runs.length ? runs[0].file : "";
      if (qRun && runs.length) {
        const match = runs.find((r) => r.slug === qRun || r.file === qRun || r.run_id === qRun);
        if (match) targetFile = match.file;
      }
      if (targetFile) {
        els.runSelect.value = targetFile;
        await CockpitTransport.selectRun(targetFile);
      }
    }
  }

  boot();
})();
