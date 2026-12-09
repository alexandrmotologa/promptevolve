# CLI reference

`promptevolve` automatically reads `promptevolve.yaml` from the working directory (or `--config <path>`) and lets CLI flags override any setting. All commands reading prompts accept either plain `.txt` files or compiled `.prompt.yaml` artifacts.

## `init`

Scaffolds `promptevolve.yaml`, starter prompt, JSON Schema, sample dataset, invariants file, and a weekly GitHub Actions workflow.

```bash
promptevolve init --dir .
```

## `optimize`

Runs evolutionary optimization, few-shot bootstrapping, pruning, invariant checks, and holdout McNemar gating.

```bash
promptevolve optimize \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --invariants ./data/invariants.jsonl \
  --metric "composite:json-schema=0.6!,semantic=0.4" \
  --schema ./examples/ticket_triage/schema.json \
  --strategy balanced \
  --provider openai \
  --model gpt-4o-mini \
  --early-stop \
  --max-p95-ms 1500 \
  --cockpit
```

Notable flags:
- `--strategy`: `balanced` (default composite fitness), `max-accuracy`, or `min-cost` (leanest Pareto candidate within 2% of peak accuracy).
- `--metric`: `exact`, `regex`, `json-schema`, `semantic`, `llm-judge`, `tool-call-trajectory`, or `composite:<spec>`.

## `evaluate`

Evaluates one prompt file or `.prompt.yaml` artifact against a JSONL dataset and reports accuracy, F1, P50/P95/P99 latency, and API spend.

```bash
promptevolve evaluate --prompt .prompts/optimized.prompt.yaml --dataset ./data/dataset.jsonl --metric json-schema --schema ./schemas/output.json
```

## `drift`

Re-evaluates a deployed prompt against a saved baseline run (`evolution_run.json`) and applies reverse McNemar testing to detect statistically significant model regressions. Exits non-zero when drift is detected and can open a GitHub Issue with `--github-issue`.

```bash
promptevolve drift \
  --prompt .prompts/optimized.prompt.yaml \
  --baseline-run ./data/evolution_run.json \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --alpha 0.05 \
  --github-issue \
  --repo owner/repo
```

## `prune`

Runs greedy clause ablation on a verbose prompt and writes the shorter prompt when accuracy stays within `--tolerance`.

```bash
promptevolve prune --prompt ./verbose.txt --dataset ./data/dataset.jsonl --tolerance 0.01 --out ./lean.txt
```

## `stats`

Compares a baseline prompt and candidate prompt on the same dataset using McNemar's test and 99% paired bootstrap CI.

```bash
promptevolve stats --baseline ./base.txt --candidate ./evolved.txt --dataset ./data/dataset.jsonl
```

## `matrix`

Evaluates baseline vs evolved prompts across multiple target models and providers simultaneously.

```bash
promptevolve matrix \
  --baseline ./prompts/baseline.txt \
  --candidate .prompts/optimized.prompt.yaml \
  --dataset ./data/dataset.jsonl \
  --metric json-schema \
  --schema ./schemas/output.json \
  --targets "openai:gpt-4o-mini,anthropic:claude-3-5-haiku-latest,gemini:gemini-2.5-flash"
```

## `synth-data`

Expands seed examples into schema-validated, MinHash-deduplicated adversarial JSONL test items.

```bash
promptevolve synth-data \
  --prompt ./prompts/baseline.txt \
  --seed-dataset ./data/dataset.jsonl \
  --schema ./schemas/output.json \
  --count 30 \
  --out ./data/synth_dataset.jsonl
```

## `report`

Exports a self-contained HTML report or GitHub Actions Step Summary Markdown from a saved run JSON.

```bash
promptevolve report --db ./data/evolution_run.json --format html --out ./report.html
promptevolve report --db ./data/evolution_run.json --format step-summary >> "$GITHUB_STEP_SUMMARY"
```

## `cockpit`

Launches the interactive web cockpit on port `8282` with multi-run switching, live optimization launcher, and side-by-side playground.

```bash
promptevolve cockpit --db ./data/evolution_run.json --runs-dir ./data --port 8282
```

## `export-demo`

Exports the self-contained static web demo bundle (Cockpit UI, Go WebAssembly module, and recorded run JSONs) for static hosting on Vercel or GitHub Pages.

```bash
promptevolve export-demo --out ./dist-demo --runs-dir ./demo_runs
```
