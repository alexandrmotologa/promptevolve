(function () {
  "use strict";

  const state = {
    snapshot: null,
    selectedID: null,
    traceFilter: "all",
    events: []
  };

  const els = {
    runSelect: document.getElementById("run-select"),
    statusBadge: document.getElementById("status-badge"),
    heapBadge: document.getElementById("heap-badge"),
    openLauncherBtn: document.getElementById("open-launcher-btn"),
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
    // Launcher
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

  function activateTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const match = b.dataset.tab === tabName;
      b.classList.toggle("active", match);
      b.setAttribute("aria-selected", match ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === "tab-" + tabName);
    });
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  els.openLauncherBtn.addEventListener("click", () => activateTab("launcher"));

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
    const resp = await fetch("/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: text
    });
    if (resp.ok) {
      state.selectedID = null;
      await fetchSnapshot();
    }
  });

  els.runSelect.addEventListener("change", async () => {
    const file = els.runSelect.value;
    if (!file) return;
    const resp = await fetch("/api/runs/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file })
    });
    if (resp.ok) {
      state.selectedID = null;
      await fetchSnapshot();
    }
  });

  els.diffLeft.addEventListener("change", loadDiff);
  els.diffRight.addEventListener("change", loadDiff);
  els.diffSwap.addEventListener("click", () => {
    const l = els.diffLeft.value;
    els.diffLeft.value = els.diffRight.value;
    els.diffRight.value = l;
    loadDiff();
  });

  els.pgRunBtn.addEventListener("click", runPlayground);
  els.lnStartBtn.addEventListener("click", startLauncherSweep);
  els.lnStopBtn.addEventListener("click", async () => {
    await fetch("/api/optimize/stop", { method: "POST" });
  });

  async function refreshRunsList() {
    try {
      const resp = await fetch("/api/runs");
      if (!resp.ok) return;
      const data = await resp.json();
      const runs = data.runs || [];
      if (runs.length === 0) {
        const curID = state.snapshot && state.snapshot.result ? state.snapshot.result.run_id : "";
        els.runSelect.innerHTML = `<option value="">${esc(curID || "No saved runs")}</option>`;
        return;
      }
      const prev = els.runSelect.value;
      els.runSelect.innerHTML = runs.map((r) =>
        `<option value="${esc(r.file)}">${esc(r.run_id)} (${(r.accuracy_delta * 100 >= 0 ? "+" : "") + (r.accuracy_delta * 100).toFixed(1)}% | p=${Number(r.p_value).toFixed(4)})</option>`
      ).join("");
      if (prev && runs.some((r) => r.file === prev)) {
        els.runSelect.value = prev;
      }
    } catch (_) { /* ignore */ }
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      els.heapBadge.textContent = `Heap ${Number(data.heap_alloc_mb || 0).toFixed(1)} MB`;
    } catch (_) { /* ignore */ }
  }

  async function fetchSnapshot() {
    const res = await fetch("/api/state");
    if (!res.ok) return;
    state.snapshot = await res.json();
    renderAll();
  }

  function connectSSE() {
    const es = new EventSource("/api/events");
    es.addEventListener("open", () => {
      els.sseIndicator.textContent = "Connected";
      els.sseIndicator.className = "pill pill-pass";
    });
    es.addEventListener("snapshot", (ev) => {
      state.snapshot = JSON.parse(ev.data);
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
      els.statusBadge.textContent = "Running";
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
    els.kpiTok.textContent = `${wTok} (${tDelta >= 0 ? "+" : ""}${tDelta.toFixed(1)}%)`;
    els.kpiTokSub.textContent = `Baseline ${bTok} tokens -> Evolved ${wTok} tokens`;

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
    const nodeH = 62;
    const colGap = 220;
    const rowGap = 86;
    let maxRows = 1;
    byGen.forEach((list) => { if (list.length > maxRows) maxRows = list.length; });

    const svgW = Math.max(700, (maxGen + 1) * colGap + 60);
    const svgH = Math.max(240, maxRows * rowGap + 60);

    for (let g = 0; g <= maxGen; g++) {
      const list = byGen.get(g) || [];
      list.forEach((ind, idx) => {
        const x = 30 + g * colGap;
        const totalH = list.length * rowGap;
        const startY = (svgH - totalH) / 2 + 12;
        const y = startY + idx * rowGap;
        pos.set(ind.candidate.id, { x, y, ind });
      });
    }

    let svg = `<svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= maxGen; g++) {
      const x = 30 + g * colGap;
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
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" opacity="0.9">
        <title>${esc(ind.candidate.id)}: acc ${pct(rep.accuracy)}, ${rep.prompt_tokens} tokens</title>
      </circle>`;
    });

    svg += `<text x="${padL}" y="${h - 8}" fill="#93a1b8" font-size="10" font-family="monospace">0 tokens</text>`;
    svg += `<text x="${w - 86}" y="${h - 8}" fill="#93a1b8" font-size="10" font-family="monospace">${maxTok} tokens</text>`;
    svg += `</svg>`;
    els.paretoChart.innerHTML = svg;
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
    const res = await fetch(`/api/diff?left=${encodeURIComponent(left)}&right=${encodeURIComponent(right)}`);
    if (!res.ok) return;
    const data = await res.json();
    const delta = (data.right_tokens || 0) - (data.left_tokens || 0);
    els.diffMeta.textContent = `${data.left_id} (${data.left_tokens} tokens) -> ${data.right_id} (${data.right_tokens} tokens, ${delta >= 0 ? "+" : ""}${delta} tokens)`;
    els.diffOutput.innerHTML = (data.lines || []).map((ln) => {
      const cls = ln.type === "add" ? "diff-line-add" : (ln.type === "del" ? "diff-line-del" : "diff-line-same");
      const sigil = ln.type === "add" ? "+" : (ln.type === "del" ? "-" : " ");
      return `<div class="diff-line ${cls}"><span class="diff-sigil">${sigil}</span><span>${esc(ln.text)}</span></div>`;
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
        const w = bestResults[Number(btn.dataset.idx)];
        if (!w) return;
        els.pgInput.value = w.input || "";
        els.pgExpected.value = w.expected || "";
        activateTab("playground");
      });
    });
  }

  async function runPlayground() {
    els.pgErr.style.display = "none";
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

  function formatSideMeta(side) {
    const parts = [`${side.latency_ms || 0}ms`, `${side.tokens || 0}t`];
    if (side.passed === true) parts.unshift("PASS");
    if (side.passed === false) parts.unshift("FAIL");
    return parts.join(" | ");
  }

  async function startLauncherSweep() {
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

  refreshRunsList();
  refreshHealth();
  setInterval(refreshHealth, 5000);
  connectSSE();
})();
