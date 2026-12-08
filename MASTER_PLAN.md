# promptevolve: Architecture and Engineering Master Plan

Autonomous evolutionary prompt compiler and few-shot optimizer in pure Go.
Target runtime budget: < 20MB RSS memory with embedded web cockpit on port 8282.

## 1. Problem Statement and Scope

### 1.1 Limits of Manual Prompt Tuning

Teams often treat system prompt authoring as manual trial and error. Engineers tweak wording by hand, add generic instructions, or invent few-shot examples without measuring impact across a representative distribution. That workflow creates four recurring problems:

1. Unmeasured iteration: fixing one edge case often regresses three others because changes are never tested against a fixed benchmark with statistical validation.
2. Sensitivity to model updates: checkpoint changes or migrations across providers (for example from OpenAI GPT models to Anthropic Claude or open-weight Llama models) can silently break fragile instructions.
3. Prompt bloat and token cost: ad-hoc rules and contradictory guardrails accumulate over time, inflating input token counts on every production call.
4. Runtime mismatch: frameworks such as DSPy proved that programmatic prompt compilation improves accuracy by 20% to 40%, yet Python-based optimization pipelines do not fit lightweight Go microservices or fast CI/CD binaries.

### 1.2 The promptevolve Solution

`promptevolve` compiles and optimizes system prompts in pure Go with zero CGo or Python dependencies:

- Multi-provider HTTP LLM client (`pkg/llm`): supports OpenAI-compatible endpoints (OpenAI, Groq, OpenRouter, Together, vLLM, Ollama), Anthropic Messages API, Google Gemini REST API, and a deterministic local simulator for offline CI verification.
- Content-addressed response cache (`pkg/cache`): caches LLM completions by `SHA-256(provider, model, temperature, system_prompt, input)` so elite survivors and repeated evaluations avoid redundant API costs.
- Evolutionary optimization loop (`pkg/evolve`): maintains a population of prompt candidates across generations, applying LLM-guided and structural mutations (clarification, constraint injection, persona modulation, genetic crossover, and Pareto ablation pruning).
- Train/Validation/Holdout anti-overfitting split: evolves candidates on `train`, ranks elites on `val`, and verifies the final winner against baseline on an untouched `holdout` split.
- Failure-driven few-shot bootstrapper (`pkg/bootstrapper`): extracts validation failures, selects maximally diverse items via TF-IDF Maximal Marginal Relevance (MMR) and MinHash deduplication, and synthesizes verified reasoning chains through rejection sampling.
- Statistical significance gate (`pkg/stats`): computes McNemar's paired test (Edwards continuity-corrected chi-squared plus exact binomial p-value for small discordant counts) and paired bootstrap confidence intervals, promoting a prompt only when $p < 0.01$.
- Automated Git and GitHub PR dispatcher (`pkg/github`): writes versioned `.prompt.yaml` artifacts, generates a markdown scorecard with confusion matrix and token savings, commits to a branch, pushes, and opens a GitHub Pull Request via the REST API.
- Embedded web cockpit (`pkg/cockpit`): serves an interactive dashboard on port 8282 with live SSE updates, a prompt phylogeny tree, generation fitness charts, confusion matrix views, and side-by-side diffs.

## 2. System Architecture

```
+-------------------------------------------------------------------+
|                         Baseline Input                            |
|   Prompt Template | JSONL Dataset (train/val/holdout) | Metric    |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                        promptevolve Core                          |
|                                                                   |
|  +----------------------+        +-----------------------------+  |
|  | Population Manager   |------->| Concurrent Evaluation Pool  |  |
|  | (K Prompt Variants)  |        | (Rate Limit + SHA256 Cache) |  |
|  +----------------------+        +-----------------------------+  |
|             ^                                   |                 |
|             |                                   v                 |
|  +-------------------------------------------------------------+  |
|  |                   Composite Fitness Scoring                 |  |
|  |  - Metric Score (Exact / Regex / JSON Schema / Cosine / LLM)|  |
|  |  - Token Penalty: lambda * (Tokens(P) / TokenBudget)        |  |
|  |  - Pareto Frontier Tracking (Accuracy vs Token Count)       |  |
|  +-------------------------------------------------------------+  |
|             |                                   |                 |
|             | Generation Loop                   v                 |
|             |                                                     |
|  +-------------------------------------------------------------+  |
|  |               Mutation, Crossover & Bootstrapper            |  |
|  |  1. Elite Selection: Retains top candidates                 |  |
|  |  2. Mutators: Clarification, Constraint, Persona, Crossover |  |
|  |  3. Few-Shot Bootstrapper: MMR + MinHash + Teacher Synth    |  |
|  |  4. Pareto Pruner: Clause ablation within loss tolerance    |  |
|  +-------------------------------------------------------------+  |
|                                                 |                 |
|                                  Generations Complete / Converged |
|                                                 v                 |
|  +-------------------------------------------------------------+  |
|  |               Statistical Significance Gate                 |  |
|  |  - Holdout Evaluation: Baseline vs Best Candidate           |  |
|  |  - McNemar's Paired Test (chi^2 & exact binomial p < 0.01)  |  |
|  |  - Paired Bootstrap 99% Confidence Interval                 |  |
|  +-------------------------------------------------------------+  |
+---------------------------------|---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                        Outputs & Actions                          |
|  1. Versioned Prompt Artifact (.prompts/<name>.prompt.yaml)       |
|  2. Run Store Snapshot (.json) + Live SSE Stream                  |
|  3. Automated Git Branch, Commit & GitHub Pull Request            |
|  4. Embedded Web Cockpit (:8282) Phylogeny, Charts & Diff Studio  |
+-------------------------------------------------------------------+
```

## 3. Mathematical and Algorithmic Formulation

### 3.1 Composite Fitness Function

For a candidate prompt $P$ evaluated across dataset $\mathcal{D}_{\text{val}} = \{(x_i, y_i)\}_{i=1}^M$:

$$\mathcal{F}(P) = \frac{1}{M} \sum_{i=1}^M \text{Score}\Big(\text{LLM}(x_i; P), y_i\Big) - \lambda \cdot \frac{\text{Tokens}(P)}{\text{Tokens}_{\text{budget}}}$$

Here $\text{Tokens}(P)$ estimates token count using the built-in BPE-aligned tokenizer, penalizing verbose prompts so the optimizer favors compact instructions ($\lambda = 0.05$ by default).

### 3.2 Few-Shot Failure Bootstrapping

Let $\mathcal{E}_{\text{failed}} \subset \mathcal{D}_{\text{train}}$ denote inputs where $P$ failed. `promptevolve` vectorizes failed inputs into TF-IDF character and word n-gram vectors, removes near-duplicates with MinHash signatures, and selects up to $k$ diverse failures using Maximal Marginal Relevance (MMR):

$$\text{MMR}(e) = \arg\max_{e \in \mathcal{E}} \left[ \text{Sim}(e, \mu_{\mathcal{E}}) - \beta \max_{s \in \mathcal{S}} \text{Sim}(e, s) \right]$$

For each selected failure, the teacher/optimizer LLM synthesizes a step-by-step reasoning trace and candidate output. Rejection sampling evaluates that trace with the configured metric and keeps only verified demonstrations.

### 3.3 Statistical Significance via McNemar's Test

On the untouched holdout split (or validation set when holdout is disabled), paired per-item pass/fail outcomes form a 2x2 contingency table:

- $n_{01}$: cases failed by baseline $P_{\text{base}}$ and solved by evolved $P_{\text{opt}}$.
- $n_{10}$: cases solved by baseline $P_{\text{base}}$ and failed by evolved $P_{\text{opt}}$.

When $n_{01} + n_{10} \ge 25$, the continuity-corrected McNemar statistic is:

$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$$

When $n_{01} + n_{10} < 25$, `promptevolve` computes the exact two-sided binomial p-value directly. Promotion requires $p < \alpha$ (default `0.01`) and $\Delta \text{Accuracy} > 0$, supported by a paired bootstrap confidence interval over 2,000 resamples.

## 4. Subsystems and Package Design

1. `pkg/tokenizer`: pure-Go token counter and text segmenter (sentence/clause splitter for ablation pruning and n-gram shingling).
2. `pkg/llm`: HTTP client interface (`Provider`) with OpenAI-compatible, Anthropic, Gemini, and deterministic local simulator implementations, token-bucket rate limiter, retries, and usage accounting.
3. `pkg/cache`: thread-safe memory + disk SHA-256 response cache.
4. `pkg/evaluator`: JSONL dataset loader with deterministic train/val/holdout splitting, concurrent worker pool, confusion matrix aggregator, and five metrics (`exact`, `regex`, `json-schema`, `semantic`, `llm-judge`).
5. `pkg/bootstrapper`: failure collector, TF-IDF MMR selector, MinHash LSH deduplicator, and verified CoT synthesizer.
6. `pkg/evolve`: population manager, elite & tournament selection, Pareto frontier tracker, five mutation/crossover operators, and clause ablation pruner.
7. `pkg/stats`: McNemar contingency table, chi-squared & exact binomial p-values, and paired bootstrap confidence intervals.
8. `pkg/store`: lightweight JSON run persistence and SSE event broker (< 1MB overhead).
9. `pkg/github`: `.prompt.yaml` artifact serializer, markdown scorecard + confusion matrix formatter, git CLI wrapper, and GitHub REST PR client.
10. `pkg/cockpit`: embedded HTTP + SSE server on port 8282 serving static web assets via `//go:embed`.
11. `cmd/promptevolve`: CLI supporting `optimize`, `evaluate`, `prune`, `cockpit`, `stats`, and `version`.

## 5. Command-Line Interface

```bash
# Run full optimization sweep with live cockpit and GitHub PR
promptevolve optimize \
  --prompt ./examples/sql/prompt.txt \
  --dataset ./examples/sql/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/sql/schema.json \
  --provider openai \
  --model gpt-4o-mini \
  --generations 6 \
  --population 8 \
  --cockpit \
  --github-pr \
  --repo owner/repo

# Evaluate a prompt and output confusion matrix + metrics
promptevolve evaluate \
  --prompt ./examples/sql/prompt.txt \
  --dataset ./examples/sql/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/sql/schema.json \
  --format json

# Ablation-prune redundant clauses from a verbose prompt
promptevolve prune \
  --prompt ./examples/sql/verbose_prompt.txt \
  --dataset ./examples/sql/dataset.jsonl \
  --metric exact \
  --tolerance 0.01 \
  --out ./examples/sql/lean_prompt.txt

# Inspect an existing optimization run in the web cockpit
promptevolve cockpit --db ./data/evolution_run.json --port 8282
```

## 6. Directory Structure

```
promptevolve/
├── cmd/promptevolve/main.go
├── pkg/
│   ├── tokenizer/
│   ├── llm/
│   ├── cache/
│   ├── evaluator/
│   ├── bootstrapper/
│   ├── evolve/
│   ├── stats/
│   ├── store/
│   ├── github/
│   └── cockpit/
│       └── web/
├── examples/
├── docs/
├── test/
├── .github/workflows/
├── go.mod
├── Makefile
├── LICENSE
├── MASTER_PLAN.md
└── README.md
```

## 7. Implementation Roadmap & Additions

- Phase 1: Module setup, `pkg/tokenizer`, `pkg/llm`, `pkg/cache`, and `pkg/evaluator` (including pure-Go JSON Schema validator and dataset splitting).
- Phase 2: `pkg/evolve` (population, 5 mutation/crossover operators, Pareto frontier, and ablation pruner).
- Phase 3: `pkg/bootstrapper` (TF-IDF MMR, MinHash, verified reasoning synthesizer) and `pkg/stats` (McNemar chi-squared + exact binomial + bootstrap CI).
- Phase 4: `pkg/store` (persistence + SSE), `pkg/github` (YAML prompt artifacts, confusion matrix markdown, git + GitHub REST PR), and full CLI commands.
- Phase 5: `pkg/cockpit` embedded UI on port 8282 (phylogeny tree, fitness trajectory, Pareto scatter, confusion matrix, side-by-side diff).
- Phase 6: Realistic examples, comprehensive unit/integration/memory (< 20MB RSS) tests, CI workflow, humanized `README.md` + `docs/`, and final verification.
