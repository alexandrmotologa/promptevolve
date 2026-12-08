# CLI reference

`promptevolve` automatically reads `promptevolve.yaml` from the working directory (or `--config <path>`) and lets CLI flags override any setting.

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
  --provider openai \
  --model gpt-4o-mini \
  --early-stop \
  --max-p95-ms 1500 \
  --cockpit
```

## `evaluate`

Evaluates one prompt file against a JSONL dataset and reports accuracy, F1, P50/P95/P99 latency, and API spend.

```bash
promptevolve evaluate --prompt ./prompts/baseline.txt --dataset ./data/dataset.jsonl --metric json-schema --schema ./schemas/output.json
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
  --candidate ./evolved.txt \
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
