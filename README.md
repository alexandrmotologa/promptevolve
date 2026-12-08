# promptevolve

Autonomous evolutionary prompt compiler and few-shot optimizer in pure Go.

`promptevolve` treats system prompts like compiled code. Given a baseline prompt, a JSONL validation dataset, and an evaluation metric, it runs a concurrent genetic optimization loop that refines instructions, bootstraps verified few-shot examples from clustered failures, strips redundant clauses, gates promotion with McNemar's paired statistical test (`p < 0.01`), and opens a GitHub Pull Request with the compiled YAML prompt and confusion matrix.

## Capabilities

- Pure Go single binary with zero CGo or Python dependencies and sub-20MB heap footprint.
- Multi-provider HTTP clients for OpenAI, Anthropic, Google Gemini, Groq, OpenRouter, Ollama, and custom OpenAI-compatible endpoints, with token-bucket rate limiting, retries, and SHA-256 disk/memory completion caching.
- Declarative `promptevolve.yaml` configuration and `promptevolve init` project scaffolding with a ready-to-run GitHub Actions workflow.
- Template variable preservation (`{{var}}`) across mutations and clustered validation error feedback (`ClusterFailures`).
- Five evaluation metrics (`exact`, `regex`, pure-Go `json-schema`, CPU `semantic`, `llm-judge`) plus weighted `composite` metrics with hard-gate short-circuiting (`json-schema=0.6!,semantic=0.4`).
- Two-stage Wilson upper-bound early-futility pruning (`--early-stop`) to cut optimization API spend, plus mandatory safety invariant suites (`--invariants`) and P95 latency / cost SLA gates.
- Failure-driven few-shot bootstrapper using MinHash deduplication, TF-IDF Maximal Marginal Relevance (MMR), rejection-sampled reasoning synthesis, and adversarial dataset generation (`synth-data`).
- Cross-model transfer matrix (`matrix`) evaluating baseline vs evolved prompts across multiple providers and models.
- Statistical gating via McNemar's test (exact binomial for small discordant counts and continuity-corrected chi-squared for larger samples) plus 99% paired bootstrap confidence intervals.
- Automated Git branch, commit, `.prompt.yaml` artifact generation, standalone HTML reports (`report`), GitHub Step Summaries, and Pull Request creation.
- Interactive web cockpit on port `8282` with live SSE streaming, multi-run switcher, in-browser Run Launcher, live side-by-side Prompt Playground, SVG phylogeny tree, fitness and Pareto charts, and line-by-line Diff Studio.

## Installation

Build from source with Go 1.24 or newer:

```bash
git clone https://github.com/alexandrmotologa/promptevolve.git
cd promptevolve
go build -ldflags="-s -w" -o promptevolve ./cmd/promptevolve
```

## Quick start

Scaffold a starter project or run directly on the included ticket triage example:

```bash
export OPENAI_API_KEY="sk-..."

./promptevolve init --dir ./my-prompt-project
./promptevolve optimize \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --provider openai \
  --model gpt-4o-mini \
  --early-stop \
  --cockpit
```

Open `http://localhost:8282` to inspect the phylogeny tree, launch new runs, or test prompts live side-by-side in the Playground.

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
