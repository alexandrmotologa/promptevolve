# Architecture

`promptevolve` compiles system prompts through a closed evolutionary loop in pure Go without CGo or Python runtime dependencies.

## Execution pipeline

1. Configuration and dataset partitioning: `config.Load` reads optional `promptevolve.yaml` defaults, while `evaluator.SplitDataset` deterministically shuffles the JSONL dataset into `train` (50%), `val` (25%), and `holdout` (25%). Template variables (`{{var}}`) from JSONL `vars` fields bind dynamically per example.
2. Concurrent evaluation with early-futility pruning: `evaluator.Runner` dispatches prompts across a worker pool to any configured LLM provider (`openai`, `anthropic`, `gemini`, `groq`, `openrouter`, `ollama`, or `custom`). Requests pass through `llm.ManagedProvider` for token-bucket rate limiting, exponential backoff retries, and SHA-256 caching (`pkg/cache`). When `--early-stop` is active, candidates are probed on 35% of `train` and stopped early if their Wilson 99% upper bound falls below the minimum elite fitness.
3. Composite scoring and safety invariants: Metrics (`exact`, `regex`, `json-schema`, `semantic`, `llm-judge`, and short-circuiting `composite`) compute accuracy, P50/P95/P99 latencies, and USD cost. Any candidate failing an assertion in `--invariants` receives fitness `-1.0` and is excluded from elite selection.
4. Failure clustering, mutation, and placeholder guardrails: `bootstrapper.ClusterFailures` groups validation errors by root-cause pattern (`invalid_json_format`, `missing_schema_field`, `schema_type_or_enum_error`, `semantic_drift`) before feeding mutators (`clarification`, `constraint`, `persona`, `crossover`, `fewshot`). `tokenizer.ValidatePlaceholders` rejects any mutant that drops a required `{{var}}` placeholder.
5. Clause ablation pruning: `evolve.PruneCandidate` splits the winning prompt into logical clauses and tests deleting one clause at a time within `--prune-tolerance`.
6. Statistical and SLA gating: `stats.ComputeMcNemar` and `stats.PairedBootstrapCI` compare baseline and evolved candidates on the untouched `holdout` split, alongside optional `--max-p95-ms` and `--max-cost-usd` SLA checks.
7. Cross-model matrix, PRs, and reports: `evolve.EvaluateMatrix` benchmarks baseline vs evolved prompts across multiple models, while `pkg/github` generates `.prompt.yaml` artifacts, standalone HTML reports, GitHub Step Summaries, and automated Pull Requests.

## Interactive cockpit and persistence

Optimization sweeps emit live events through `store.LiveHub` and save atomic JSON snapshots (`store.SaveRun`). `pkg/cockpit` embeds the static dashboard via `//go:embed web/*` and exposes SSE updates (`/api/events`), multi-run switching (`/api/runs`), an in-browser optimization launcher (`/api/optimize`), a live side-by-side prompt playground (`/api/playground`), and line diffs (`/api/diff`).
