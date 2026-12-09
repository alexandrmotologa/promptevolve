# Live Demo & Product Improvement Plan: `promptevolve`

> **Execution Goal for Coding Agents:** Decouple and deploy the rich cockpit inside `promptevolve/pkg/cockpit/web/` to **Vercel Free Tier** as an interactive Evolutionary Prompt Compiler Sandbox featuring real multi-generation evolution traces (`examples/ticket_triage/` plus 2 new enterprise tasks), interactive Prompt Diff inspection, live client-side/serverless McNemar (`p < 0.01`) gate computation, and downloadable compiled YAML artifacts.

---

## 1. Current Verified Baseline (Do Not Break)
- **Go Engine (`go 1.27.0`, zero heavy external framework deps):**
  - `cmd/promptevolve/main.go`
  - `pkg/evolve/{engine,matrix,mutators,population}.go` — genetic optimization loop, instruction mutation, pruning redundant clauses.
  - `pkg/bootstrapper/{failure_collector,mmr,reasoning_synth,synth_data}.go` — MMR-diverse few-shot bootstrapping from clustered failure cases.
  - `pkg/evaluator/{metrics,runner,schema,types}.go` — JSON schema validation and evaluation scoring.
  - `pkg/stats/` — McNemar's paired statistical significance gate (`p < 0.01`).
  - `pkg/cockpit/server.go` (`//go:embed web/*`) exposing:
    - `/api/health`, `/api/state`, `/api/events` (SSE), `/api/diff`, `/api/export.yaml`, `/api/upload`, `/api/runs`, `/api/runs/select`, `/api/optimize`, `/api/optimize/stop`, `/api/playground`.
  - Embedded Frontend: `pkg/cockpit/web/{index.html,app.js,style.css}` (Phylogeny tree, Generation Fitness & Pareto charts, Diff Studio, McNemar Matrix & Holdout traces, Live Prompt Playground).
  - Example Dataset: `examples/ticket_triage/{dataset.jsonl,prompt.txt,schema.json}`.

---

## 2. Workstream A: Vercel Free-Tier Hosted Interactive Cockpit (`demo-deploy/`)

Because `pkg/cockpit/web/` is already vanilla HTML/JS/CSS (`index.html`, `app.js`, `style.css`) communicating strictly over `/api/*`, you can publish it to Vercel **without duplicating the UI** by maintaining one shared frontend + a clean Demo/WASM/Serverless adapter!

### A.1 Two Clean Deployment Options (Recommended: Hybrid Static Replay + Go WASM / Serverless McNemar API)
1. **Frontend Transport Layer Upgrade (`pkg/cockpit/web/app.js`):**
   - Wrap `fetch('/api/...')` and `EventSource('/api/events')` inside a `CockpitTransport` adapter.
   - When running under the local Go binary (`promptevolve serve`), use real HTTP/SSE endpoints (`pkg/cockpit/server.go`).
   - When running on Vercel (`window.__DEMO_MODE__ = true` injected by build script or auto-fallback when `/api/health` is static-404), route calls cleanly to:
     - Pre-exported multi-generation run bundles (`runs/ticket_triage.json`, `runs/invoice_extraction.json`, `runs/rag_citation_verifier.json`), generated deterministically from the Go engine!
     - Live interactive **Replay Streaming Player**: clicking **"Run Simulated Evolution"** streams Generation 0 -> Generation 5 mutations step-by-step via virtual SSE events (`< 15s` full replay, with speed toggle `1x / 3x / Instant`) so visitors watch the Phylogeny tree grow, Pareto frontier shift, and candidate prompts fail or pass the McNemar `p < 0.01` gate in real time!
2. **Real Live Computation on Vercel (`api/mcnemar.go` + `api/validate-schema.go` OR JS engine):**
   - Implement Vercel Serverless endpoints (or pure Go WASM module compiled from `pkg/stats` + `pkg/evaluator/schema.go`) backing `/api/playground` and `/api/diff`:
     - Visitors can edit a candidate prompt or toggle specific clauses on/off, run schema validation + rule-based accuracy delta against sample holdout items, and watch McNemar `(b, c, chi2, pValue)` + Gate badge (`PROMOTE` vs `REJECT`) recompute live!
     - Provide an **"Export Compiled YAML Prompt"** action downloading the real YAML output matching `/api/export.yaml`.

### A.2 Two New Real-World Enterprise Presets (`examples/`)
Alongside `examples/ticket_triage/`, add two high-ROI domain datasets and pre-compiled run logs:
1. **`examples/invoice_extraction/`:** Unstructured messy vendor invoice OCR text -> strict JSON Schema (`vendor_tax_id`, `po_number`, `line_items`, `vat_total`) showing how Generation 0 drops from 71% to 95.5% accuracy after failure-clustered few-shot bootstrapping (`p = 0.0021 < 0.01`).
2. **`examples/agent_tool_routing/`:** Multi-tool selection + parameter extraction (`get_invoice`, `issue_refund`, `escalate_security`) demonstrating clause pruning (-38% prompt tokens) with non-inferior accuracy on the Pareto frontier.

---

## 3. Workstream B: Go Engine Enhancements

1. **`promptevolve export-demo` Subcommand (`cmd/promptevolve/main.go`):**
   - Outputs self-contained static site directory (`index.html`, `app.js`, `style.css`, `demo_runs/*.json`) directly from embedded `pkg/cockpit/web` + recorded SQLite/JSON runs so `pkg/cockpit/web` remains the **single source of truth** for both local Go CLI users and Vercel live visitors.
2. **Shareable Generation Deep-Links & Regression Diff Highlighting:**
   - Update `app.js` to sync `?run=ticket_triage&gen=4` to URL hash/query params.
   - Inside Diff Studio, highlight added few-shot failure exemplars in emerald and pruned redundant clauses in rose, annotated with the exact `Δtokens` and `Δaccuracy`.

---

## 4. Visual, CI, and Documentation Deliverables

1. **Vercel Config (`vercel.json`):**
   - Build step builds static bundle via Node/Go script or serves `dist-demo/` cleanly on Vercel Hobby free tier.
2. **CI Workflow (`.github/workflows/ci.yml`):**
   - Keep `go test ./...`.
   - Add verification step running `promptevolve export-demo` and asserting valid JSON bundles + clean HTML/JS bundle without console errors.
3. **UI Pre-Capture Audit (`pkg/cockpit/web/style.css`):**
   - Verify header controls, generation selector pills, and McNemar matrix cards obey `white-space: nowrap; flex-shrink: 0;` on interactive buttons and adapt cleanly at `390px` mobile width.
4. **Top-of-README CTA (`README.md`):**
   - Add prominent **"Live Prompt Evolution Cockpit (No Install)"** badge and link right below the badges at lines 11-17.

---

## 5. Verification Checklist (Definition of Done)
- [ ] `go test ./...` passes all statistical gating (`McNemar`), evaluator, bootstrapper, and cockpit tests.
- [ ] `examples/invoice_extraction` and `examples/agent_tool_routing` added with valid `dataset.jsonl`, `prompt.txt`, `schema.json`.
- [ ] Exported Vercel static/serverless demo boots with zero 404s, streams multi-generation evolution playback smoothly, computes live Playground diffs + McNemar gate badges, and exports valid YAML.
- [ ] Checked at `1440x900` and `390x844` with zero button wrapping or chart clipping.
- [ ] `README.md` updated with direct Vercel live demo URL and instructions.
