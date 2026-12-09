# Architecture

`promptevolve` compiles system prompts through a closed evolutionary loop in pure Go without CGo or Python runtime dependencies.

## Execution pipeline

1. Configuration and dataset partitioning: `config.Load` reads optional `promptevolve.yaml` defaults, while `evaluator.SplitDataset` deterministically shuffles the JSONL dataset into `train` (50%), `val` (25%), and `holdout` (25%). Template variables (`{{var}}`) bind dynamically per example, and optional multi-turn conversation `history` turns pass through OpenAI, Anthropic, and Gemini providers.
2. Concurrent evaluation with early-futility pruning: `evaluator.Runner` dispatches prompts across a worker pool to any configured LLM provider (`openai`, `anthropic`, `gemini`, `groq`, `openrouter`, `ollama`, or `custom`). Requests pass through `llm.ManagedProvider` for token-bucket rate limiting, exponential backoff retries, and SHA-256 caching (`pkg/cache`). When `--early-stop` is active, candidates are probed on 35% of `train` and stopped early if their Wilson 99% upper bound falls below the minimum elite fitness.
3. Composite scoring, trajectory evaluation, and safety invariants: Metrics (`exact`, `regex`, `json-schema`, `semantic`, `llm-judge`, `tool-call-trajectory`, and short-circuiting `composite`) compute accuracy, P50/P95/P99 latencies, and USD cost. Any candidate failing an assertion in `--invariants` receives fitness `-1.0` and is excluded from elite selection.
4. Failure clustering, mutation, and placeholder guardrails: `bootstrapper.ClusterFailures` groups validation errors by root-cause pattern before feeding mutators (`clarification`, `constraint`, `persona`, `crossover`, `fewshot`). `tokenizer.ValidatePlaceholders` rejects any mutant that drops a required `{{var}}` placeholder.
5. Pareto selection and clause ablation pruning: `evolve.SelectByStrategy` picks the winning candidate according to `balanced`, `max-accuracy`, or `min-cost`, then `evolve.PruneCandidate` tests deleting individual clauses within `--prune-tolerance`.
6. Statistical, SLA, and drift gating: `stats.ComputeMcNemar` and `stats.PairedBootstrapCI` compare baseline and evolved candidates on the untouched `holdout` split, alongside optional `--max-p95-ms` and `--max-cost-usd` SLA checks. `evolve.CheckDrift` re-evaluates deployed `.prompt.yaml` artifacts against recorded baseline runs to detect model regressions via reverse McNemar testing.
7. Cross-model matrix, PRs, and reports: `evolve.EvaluateMatrix` benchmarks baseline vs evolved prompts across multiple models, while `pkg/github` generates `.prompt.yaml` artifacts, standalone HTML reports, GitHub Step Summaries, automated Pull Requests, and drift alert Issues.

## Dual-transport cockpit and WebAssembly sandbox

`pkg/cockpit` embeds the static dashboard (`//go:embed web/*`) and serves live SSE updates (`/api/events`), multi-run switching (`/api/runs`), an in-browser optimization launcher (`/api/optimize`), a live side-by-side Playground (`/api/playground`), and line diffs (`/api/diff`).

The same frontend adapts automatically via `CockpitTransport` to static hosting (`promptevolve export-demo`), loading pre-compiled run bundles, replaying mutations step-by-step, executing browser BYOK inference, and running `pkg/stats`, `pkg/evaluator`, `pkg/tokenizer`, and `pkg/github` inside the browser through `cmd/wasm` (`promptevolve.wasm`).
