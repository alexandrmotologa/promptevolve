# promptevolve

Autonomous evolutionary prompt compiler and few-shot optimizer in pure Go.

`promptevolve` treats system prompts like compiled code. Given a baseline prompt, a JSONL validation dataset, and an evaluation metric, it runs a concurrent genetic optimization loop that refines instructions, bootstraps verified few-shot examples from validation failures, strips redundant clauses, gates promotion with McNemar's paired statistical test (`p < 0.01`), and opens a GitHub Pull Request with the compiled YAML prompt and confusion matrix.

## Capabilities

- Pure Go single binary with zero CGo or Python dependencies and sub-20MB heap footprint.
- Multi-provider HTTP clients for OpenAI, Anthropic, Google Gemini, Groq, OpenRouter, Ollama, and custom OpenAI-compatible endpoints, with token-bucket rate limiting and exponential backoff retries.
- SHA-256 completion cache stored in memory (LRU) and optional JSONL disk log so repeated evaluations across generations do not repeat API spend.
- Five evaluation metrics: `exact`, `regex`, pure-Go `json-schema` validation, CPU `semantic` similarity, and `llm-judge`.
- Failure-driven few-shot bootstrapper using MinHash deduplication, TF-IDF Maximal Marginal Relevance (MMR) selection, and rejection-sampled teacher reasoning synthesis.
- Backward clause ablation pruner (`prune`) that removes zero-value prompt boilerplate within a configurable accuracy loss tolerance.
- Strict statistical significance gate on an untouched holdout split using McNemar's test (exact binomial for small discordant counts and continuity-corrected chi-squared for larger samples) plus 99% paired bootstrap confidence intervals.
- Automated Git branch, commit, `.prompt.yaml` artifact generation, and GitHub Pull Request creation with confusion matrices and prompt diffs.
- Embedded web cockpit on port `8282` served directly from the binary with live SSE updates, an interactive SVG prompt phylogeny tree, fitness trajectory charts, Pareto scatter plot, side-by-side diff studio, and holdout trace explorer.

## Installation

Build from source with Go 1.24 or newer:

```bash
git clone https://github.com/alexandrmotologa/promptevolve.git
cd promptevolve
go build -ldflags="-s -w" -o promptevolve ./cmd/promptevolve
```

## Quick start

Run an optimization sweep against the included ticket triage example:

```bash
export OPENAI_API_KEY="sk-..."

./promptevolve optimize \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --provider openai \
  --model gpt-4o-mini \
  --generations 5 \
  --population 8 \
  --cockpit \
  --port 8282
```

Open `http://localhost:8282` to inspect the live phylogeny tree, generation fitness curve, Pareto frontier, and line-by-line diffs.

To open a GitHub Pull Request automatically when the McNemar gate passes (`p < 0.01`):

```bash
./promptevolve optimize \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --github-pr \
  --repo owner/repo
```

Add `--dry-run` to generate `.prompts/optimized.prompt.yaml` and preview the PR scorecard locally without pushing a branch.

## Documentation

- [Architecture overview](docs/architecture.md)
- [CLI reference](docs/cli-reference.md)
- [Statistical gating and McNemar's test](docs/statistical-gating.md)
- [Master plan](MASTER_PLAN.md)

## Verification

Run the unit and end-to-end test suite (including the 20-generation memory ceiling check):

```bash
go test -race -v ./...
```

## License

MIT. See [LICENSE](LICENSE).
