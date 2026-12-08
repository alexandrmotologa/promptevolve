# CLI reference

`promptevolve` exposes five primary subcommands.

## `optimize`

Runs evolutionary optimization, few-shot bootstrapping, pruning, and holdout statistical gating.

```bash
promptevolve optimize \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --provider openai \
  --model gpt-4o-mini \
  --generations 6 \
  --population 8 \
  --cockpit \
  --port 8282
```

Key flags:
- `--prompt`: path to the baseline system prompt file.
- `--dataset`: path to the JSONL dataset (`input` and `expected` fields, plus optional `regex` and `label`).
- `--metric`: `exact`, `regex`, `json-schema`, `semantic`, or `llm-judge`.
- `--schema`: JSON Schema file used when `--metric json-schema` is active.
- `--provider`: `openai`, `anthropic`, `gemini`, `groq`, `openrouter`, `ollama`, or `custom`.
- `--base-url`: custom OpenAI-compatible `/v1` endpoint URL.
- `--generations`, `--population`, `--elite-ratio`, `--few-shot-k`: evolutionary loop parameters.
- `--lambda`, `--token-budget`: token-length penalty weight and normalization budget.
- `--alpha`: McNemar p-value gate threshold (default `0.01`).
- `--prune`, `--prune-tolerance`: enable backward clause ablation on the winning prompt.
- `--github-pr`, `--repo`, `--dry-run`, `--require-gate`: automate branch creation, YAML artifact commit, and GitHub Pull Request submission.
- `--cockpit`, `--port`: serve the live web cockpit during and after the sweep.

## `evaluate`

Evaluates one prompt file against a JSONL dataset and reports accuracy, F1, latency, and API spend.

```bash
promptevolve evaluate \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --format json
```

## `prune`

Runs greedy clause ablation on a verbose prompt and writes the shorter prompt when accuracy stays within `--tolerance`.

```bash
promptevolve prune \
  --prompt ./examples/ticket_triage/prompt.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric json-schema \
  --schema ./examples/ticket_triage/schema.json \
  --tolerance 0.01 \
  --out ./lean_prompt.txt
```

## `stats`

Evaluates a baseline prompt and a candidate prompt on the same dataset and prints McNemar's test and 99% paired bootstrap confidence intervals as JSON.

```bash
promptevolve stats \
  --baseline ./base.txt \
  --candidate ./evolved.txt \
  --dataset ./examples/ticket_triage/dataset.jsonl \
  --metric exact
```

## `cockpit`

Launches the embedded web UI on an existing run file or in idle mode waiting for an uploaded run JSON.

```bash
promptevolve cockpit --db ./data/evolution_run.json --port 8282
```
