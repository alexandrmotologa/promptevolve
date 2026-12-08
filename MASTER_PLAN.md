# promptevolve: Architecture and Engineering Master Plan

Autonomous evolutionary prompt compiler and few-shot optimizer in pure Go.
Target runtime budget: < 20MB RSS memory with embedded web cockpit on port 8282.

## 1. Problem Statement and Scope

### 1.1 Limits of Manual Prompt Tuning

Teams often treat system prompt authoring as manual trial and error. Engineers tweak wording by hand, add generic instructions, or invent few-shot examples without measuring impact across a representative distribution. That workflow creates four recurring problems:

1. Unmeasured iteration: fixing one edge case often regresses three others because changes are never tested against a fixed benchmark with statistical validation.
2. Sensitivity to model updates: checkpoint changes or migrations across providers (for example from OpenAI GPT models to Anthropic Claude or open-weight Llama models) can silently break fragile instructions.
3. Prompt bloat and cost: ad-hoc rules and contradictory guardrails accumulate over time, inflating input token counts on every production call.
4. Runtime mismatch: frameworks such as DSPy proved that programmatic prompt compilation improves accuracy by 20% to 40%, yet Python-based optimization pipelines do not fit lightweight Go microservices or fast CI/CD binaries.

### 1.2 The promptevolve Solution

`promptevolve` compiles and optimizes system prompts in pure Go with zero CGo or Python dependencies:

- Multi-provider HTTP LLM client (`pkg/llm`): supports OpenAI-compatible endpoints (OpenAI, Groq, OpenRouter, Together, vLLM, Ollama), Anthropic Messages API, Google Gemini REST API, and custom endpoints.
- Content-addressed response cache (`pkg/cache`): caches LLM completions by `SHA-256(provider, model, temperature, system_prompt, input)` so elite survivors and repeated evaluations avoid redundant API costs.
- Declarative project configuration (`pkg/config`): `promptevolve.yaml` project file with `promptevolve init` scaffolding and CLI flag overrides.
- Template variable protection & failure clustering: preserves `{{variable}}` placeholders across mutations and aggregates validation errors by failure category.
- Early-futility pruning & composite metrics (`pkg/evaluator`): two-stage Wilson upper-bound early stopping cuts optimization API spend by 40% to 60%, while composite metrics short-circuit expensive LLM judges when deterministic schema gates fail.
- Safety & invariant guardrails (`--invariants`): enforces 100% pass requirements on critical red-team or compliance assertions so mutations cannot strip safety rules.
- Evolutionary optimization loop (`pkg/evolve`): maintains a population of prompt candidates across generations, applying LLM-guided and structural mutations (clarification, constraint injection, persona modulation, genetic crossover, and Pareto ablation pruning).
- Train/Validation/Holdout anti-overfitting split: evolves candidates on `train`, ranks elites on `val`, and verifies the final winner against baseline on an untouched `holdout` split.
- Failure-driven few-shot bootstrapper (`pkg/bootstrapper`): extracts validation failures, selects maximally diverse items via TF-IDF Maximal Marginal Relevance (MMR) and MinHash deduplication, synthesizes verified reasoning chains, and provides adversarial dataset generation (`synth-data`).
- Statistical significance & SLA gating (`pkg/stats`): computes McNemar's paired test ($p < 0.01$), paired bootstrap confidence intervals, P50/P95/P99 latency percentiles, and cost/latency budget checks.
- Cross-model transfer matrix (`promptevolve matrix`): evaluates baseline vs evolved prompts across multiple target models simultaneously.
- Automated GitHub PR & standalone reports (`pkg/github`): writes versioned `.prompt.yaml` artifacts, generates self-contained HTML reports (`promptevolve report`) and GitHub Step Summaries, and opens GitHub Pull Requests via REST API.
- Embedded interactive web cockpit (`pkg/cockpit`): serves a studio on port 8282 with live SSE updates, a prompt phylogeny tree, fitness and Pareto charts, multi-run switcher, live optimization launcher, side-by-side diff studio, and interactive prompt playground.

## 2. System Architecture

```
+-------------------------------------------------------------------+
|                         Baseline Input                            |
|   Prompt ({{vars}}) | JSONL Dataset | Invariants | promptevolve.yaml |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                        promptevolve Core                          |
|                                                                   |
|  +----------------------+        +-----------------------------+  |
|  | Population Manager   |------->| Concurrent Evaluation Pool  |  |
|  | (K Prompt Variants)  |        | (Rate Limit + SHA256 Cache  |  |
|  +----------------------+        |  + Early-Futility Pruning)  |  |
|             ^                    +-----------------------------+  |
|             |                                   |                 |
|             |                                   v                 |
|  +-------------------------------------------------------------+  |
|  |               Composite Scoring & Invariant Gate            |  |
|  |  - Metrics: Exact / Regex / Schema / Semantic / Judge / Comp|  |
|  |  - P50 / P95 / P99 Latency + Total Token Cost Tracking      |  |
|  |  - Invariants: 100% Mandatory Pass Filter                   |  |
|  +-------------------------------------------------------------+  |
|             |                                   |                 |
|             | Generation Loop                   v                 |
|             |                                                     |
|  +-------------------------------------------------------------+  |
|  |               Mutation, Crossover & Bootstrapper            |  |
|  |  1. Elite Selection + Placeholder Preservation Guard        |  |
|  |  2. Failure Clustering + Mutators + Crossover               |  |
|  |  3. Few-Shot Bootstrapper: MMR + MinHash + Teacher Synth    |  |
|  |  4. Pareto Pruner: Clause ablation within loss tolerance    |  |
|  +-------------------------------------------------------------+  |
|                                                 |                 |
|                                  Generations Complete / Converged |
|                                                 v                 |
|  +-------------------------------------------------------------+  |
|  |               Statistical & SLA Significance Gate           |  |
|  |  - Holdout Evaluation: Baseline vs Best Candidate           |  |
|  |  - McNemar's Paired Test (chi^2 & exact binomial p < 0.01)  |  |
|  |  - Paired Bootstrap 99% CI + Max P95 / Max Cost SLA Check   |  |
|  +-------------------------------------------------------------+  |
+---------------------------------|---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                        Outputs & Actions                          |
|  1. Versioned Prompt Artifact (.prompts/<name>.prompt.yaml)       |
|  2. Run Store Snapshot (.json) + Standalone HTML / Step Summary   |
|  3. Cross-Model Transfer Matrix + Automated GitHub Pull Request   |
|  4. Interactive Cockpit (:8282) Launcher, Playground & Diffs      |
+-------------------------------------------------------------------+
```

## 3. Command-Line Interface

- `promptevolve init`: scaffolds `promptevolve.yaml`, starter prompt, dataset, schema, and GitHub Actions workflow.
- `promptevolve optimize`: runs evolutionary optimization (reads `promptevolve.yaml` when present, overridden by CLI flags).
- `promptevolve evaluate`: benchmarks one prompt file with P50/P95/P99 latency and confusion matrix.
- `promptevolve prune`: ablates zero-value clauses from a prompt within accuracy tolerance.
- `promptevolve stats`: runs McNemar's test and paired bootstrap CI between two prompts.
- `promptevolve matrix`: evaluates baseline vs evolved prompt across multiple models/providers.
- `promptevolve synth-data`: generates schema-verified, MinHash-deduplicated adversarial JSONL test cases from seed examples.
- `promptevolve report`: exports a standalone HTML report or GitHub Step Summary Markdown from a saved run JSON.
- `promptevolve cockpit`: starts the interactive web cockpit on port 8282 with multi-run switcher, launcher, and live playground.
