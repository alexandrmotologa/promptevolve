<p align="center">
  <img src="docs/images/logo.png?raw=true" alt="promptevolve Logo" width="130" style="border-radius: 24px;" />
</p>

<h1 align="center">promptevolve</h1>

<p align="center">
  Autonomous evolutionary prompt compiler and few-shot optimizer in pure Go
</p>

<p align="center">
  <a href="https://github.com/alexandrmotologa/promptevolve/actions/workflows/ci.yml"><img src="https://github.com/alexandrmotologa/promptevolve/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go&logoColor=white" alt="Go 1.24+" />
  <img src="https://img.shields.io/badge/Memory-%3C20MB%20RSS-10B981" alt="Memory < 20MB RSS" />
  <img src="https://img.shields.io/badge/Gate-McNemar%20p%3C0.01-38BDF8" alt="McNemar p < 0.01" />
  <img src="https://img.shields.io/badge/License-MIT-slate" alt="MIT License" />
</p>

<p align="center">
  <a href="https://promptevolve.vercel.app"><img src="https://img.shields.io/badge/Live%20Prompt%20Evolution%20Cockpit%20(No%20Install)-Open%20Sandbox-10B981?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Prompt Evolution Cockpit (No Install)" /></a>
</p>

<p align="center">
  Try pre-compiled multi-generation runs (<code>ticket_triage</code>, <code>invoice_extraction</code>, <code>agent_tool_routing</code>), replay mutations live, toggle prompt clauses with Go WebAssembly McNemar re-gating, and export compiled YAML directly at <a href="https://promptevolve.vercel.app">https://promptevolve.vercel.app</a>.
</p>

`promptevolve` treats system prompts like compiled code. Given a baseline prompt, a JSONL validation dataset, and an evaluation metric, it runs a concurrent genetic optimization loop that refines instructions, bootstraps verified few-shot examples from clustered failures, strips redundant clauses, gates promotion with McNemar's paired statistical test (`p < 0.01`), and opens a GitHub Pull Request with the compiled YAML prompt and confusion matrix.

## Demo

<p align="center">
  <img src="docs/images/promptevolve_demo.gif?raw=true" alt="promptevolve Cockpit Demo" width="900" />
</p>

## Screenshots

| Phylogeny Tree & 1M Call Savings | Fitness, Pareto Click & Cross-Model Matrix |
| :---: | :---: |
| <img src="docs/images/cockpit_phylogeny.png?raw=true" alt="Prompt Phylogeny Tree" /> | <img src="docs/images/cockpit_charts.png?raw=true" alt="Fitness, Pareto Frontier, and Cross-Model Matrix" /> |

| Side-by-Side Diff Studio | McNemar Matrix & Holdout Traces |
| :---: | :---: |
| <img src="docs/images/cockpit_diff.png?raw=true" alt="Interactive Prompt Diff Studio" /> | <img src="docs/images/cockpit_matrix.png?raw=true" alt="McNemar Contingency and Traces" /> |

| WASM Clause Ablation & McNemar Gate | Mobile Responsive View (390px) |
| :---: | :---: |
| <img src="docs/images/cockpit_playground.png?raw=true" alt="WASM Clause Ablation and Live McNemar Gate" /> | <img src="docs/images/cockpit_mobile.png?raw=true" alt="Mobile Responsive Cockpit" width="280" /> |

## Capabilities

- Pure Go single binary with zero CGo or Python dependencies and sub-20MB heap footprint.
- Multi-provider HTTP clients for OpenAI, Anthropic, Google Gemini, Groq, OpenRouter, Ollama, and custom OpenAI-compatible endpoints, supporting multi-turn conversation `history`, token-bucket rate limiting, retries, and SHA-256 completion caching.
- Declarative `promptevolve.yaml` configuration and `promptevolve init` project scaffolding with a ready-to-run GitHub Actions workflow.
- Template variable preservation (`{{var}}`) across mutations and clustered validation error feedback (`ClusterFailures`).
- Six evaluation metrics (`exact`, `regex`, pure-Go `json-schema`, CPU `semantic`, `llm-judge`, `tool-call-trajectory`) plus weighted `composite` metrics with hard-gate short-circuiting (`json-schema=0.6!,semantic=0.4`).
- Pareto selection strategies (`--strategy balanced | max-accuracy | min-cost`), Wilson upper-bound early-futility pruning (`--early-stop`), safety invariant suites (`--invariants`), P95 latency / cost SLA gates, and 1M-call cost savings projection.
- Failure-driven few-shot bootstrapper using MinHash deduplication, TF-IDF Maximal Marginal Relevance (MMR), rejection-sampled reasoning synthesis, and adversarial dataset generation (`synth-data`).
- Cross-model transfer matrix (`matrix`) evaluating baseline vs evolved prompts across multiple providers and models, plus scheduled model drift detection (`drift`) with reverse McNemar alerting and GitHub Issue creation.
- Statistical gating via McNemar's test (exact binomial for small discordant counts and continuity-corrected chi-squared for larger samples) plus 99% paired bootstrap confidence intervals.
- Automated Git branch, commit, `.prompt.yaml` artifact generation, standalone HTML reports (`report`), GitHub Step Summaries, and Pull Request creation.
- Dual-transport web cockpit (`:8282` local Go SSE or static Vercel + Go WebAssembly) with live Replay Evolution, multi-run switcher, in-browser Run Launcher, BYOK Live Prompt Playground, WASM clause ablation sandbox, interactive Pareto scatter selection, and line-by-line Diff Studio.

## Installation

Build from source with Go 1.24 or newer:

```bash
git clone https://github.com/alexandrmotologa/promptevolve.git
cd promptevolve
go build -ldflags="-s -w" -o promptevolve ./cmd/promptevolve
```

## Quick start

Scaffold a starter project or run directly on the included datasets:

```bash
export OPENAI_API_KEY="sk-..."

./promptevolve init --dir ./my-prompt-project
./promptevolve optimize \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --strategy balanced \
  --provider openai \
  --model gpt-4o-mini \
  --early-stop \
  --cockpit
```

Check a deployed `.prompt.yaml` for silent model drift in CI:

```bash
./promptevolve drift \
  --prompt .prompts/optimized.prompt.yaml \
  --baseline-run ./data/evolution_run.json \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --alpha 0.05
```

## Enterprise presets and static WASM demo

Three example benchmarks are included under `examples/`:

- `examples/ticket_triage/`: customer support classification and priority routing.
- `examples/invoice_extraction/`: messy vendor invoice OCR text mapped to a strict accounting JSON Schema.
- `examples/agent_tool_routing/`: multi-tool dispatch (`get_invoice`, `issue_refund`, `escalate_security`, `reset_2fa`) with parameter extraction and confirmation gating.

Export the self-contained static demo bundle (including the Go WebAssembly module compiled from `cmd/wasm`) with:

```bash
./promptevolve export-demo --out ./dist-demo --runs-dir ./demo_runs
```

## Documentation

- [Architecture overview](docs/architecture.md)
- [CLI reference](docs/cli-reference.md)
- [Statistical gating and McNemar's test](docs/statistical-gating.md)
- [Master plan](MASTER_PLAN.md)

## Verification

Run the unit and end-to-end test suite:

```bash
go test -v ./...
```

## License

MIT. See [LICENSE](LICENSE).
