package bootstrapper

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
)

// SynthConfig configures synthetic and adversarial dataset generation.
type SynthConfig struct {
	Provider    llm.Provider
	Model       string
	TaskPrompt  string
	SchemaBytes []byte
	Metric      evaluator.Metric
	TargetCount int
}

// GenerateSyntheticDataset expands seed examples into schema-valid, MinHash-deduplicated
// adversarial and edge-case test items.
func GenerateSyntheticDataset(ctx context.Context, cfg SynthConfig, seeds []evaluator.Example) ([]evaluator.Example, error) {
	if cfg.Provider == nil {
		return nil, fmt.Errorf("LLM provider is required for synthetic dataset generation")
	}
	if cfg.TargetCount <= 0 {
		cfg.TargetCount = 20
	}

	var existingSigs []MinHashSignature
	for _, s := range seeds {
		existingSigs = append(existingSigs, ComputeMinHash(s.Input))
	}

	var seedPreview strings.Builder
	limit := len(seeds)
	if limit > 6 {
		limit = 6
	}
	for i := 0; i < limit; i++ {
		fmt.Fprintf(&seedPreview, "- input: %q | expected: %q\n", seeds[i].Input, seeds[i].Expected)
	}

	schemaNote := ""
	if len(cfg.SchemaBytes) > 0 {
		schemaNote = "\nExpected Output JSON Schema:\n" + string(cfg.SchemaBytes)
	}

	var generated []evaluator.Example
	maxRounds := (cfg.TargetCount / 5) + 4

	for round := 0; round < maxRounds && len(generated) < cfg.TargetCount; round++ {
		if ctx.Err() != nil {
			break
		}
		batchSize := cfg.TargetCount - len(generated)
		if batchSize > 10 {
			batchSize = 10
		}

		sys := `You are a QA and AI evaluation dataset engineer. Generate diverse, realistic, and adversarial edge-case test examples for the given task. Include ambiguous phrasing, boundary cases, and multi-signal inputs.
Respond ONLY with a JSON array of objects: [{"input": "...", "expected": "...", "label": "..."}]`
		usr := fmt.Sprintf("Task Prompt:\n%s\n\nSeed Examples:\n%s%s\n\nGenerate %d unique new test items distinct from the seeds.",
			cfg.TaskPrompt, seedPreview.String(), schemaNote, batchSize)

		resp, err := cfg.Provider.Complete(ctx, llm.Request{
			Model:        cfg.Model,
			SystemPrompt: sys,
			UserPrompt:   usr,
			Temperature:  0.7,
			MaxTokens:    1600,
			JSONMode:     true,
		})
		if err != nil {
			return generated, fmt.Errorf("synthetic batch %d: %w", round+1, err)
		}

		items, err := parseSynthItems(resp.Content)
		if err != nil {
			continue
		}

		for _, item := range items {
			if len(generated) >= cfg.TargetCount {
				break
			}
			if strings.TrimSpace(item.Input) == "" || strings.TrimSpace(item.Expected) == "" {
				continue
			}
			if len(cfg.SchemaBytes) > 0 {
				if ok, _ := evaluator.ValidateJSONSchema(cfg.SchemaBytes, item.Expected); !ok {
					continue
				}
			}
			if cfg.Metric != nil {
				if _, ok, _ := cfg.Metric.Score(ctx, item, item.Expected); !ok {
					continue
				}
			}
			sig := ComputeMinHash(item.Input)
			dup := false
			for _, exSig := range existingSigs {
				if EstimateJaccard(sig, exSig) >= 0.80 {
					dup = true
					break
				}
			}
			if dup {
				continue
			}
			existingSigs = append(existingSigs, sig)
			item.ID = fmt.Sprintf("synth-%03d", len(generated)+1)
			generated = append(generated, item)
		}
	}
	return generated, nil
}

func parseSynthItems(raw string) ([]evaluator.Example, error) {
	cleaned := evaluator.ExtractJSON(raw)
	var arr []evaluator.Example
	if err := json.Unmarshal([]byte(cleaned), &arr); err == nil && len(arr) > 0 {
		return arr, nil
	}
	// Handle {"examples": [...]} or {"items": [...]} wrapper object if JSONMode wraps array.
	var wrapper map[string]json.RawMessage
	if err := json.Unmarshal([]byte(cleaned), &wrapper); err == nil {
		for _, v := range wrapper {
			var sub []evaluator.Example
			if err := json.Unmarshal(v, &sub); err == nil && len(sub) > 0 {
				return sub, nil
			}
		}
	}
	return nil, fmt.Errorf("no synthetic examples decoded")
}
