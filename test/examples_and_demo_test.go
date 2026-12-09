package test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
)

func TestEnterpriseExampleDatasetsConformToSchemas(t *testing.T) {
	presets := []string{"ticket_triage", "invoice_extraction", "agent_tool_routing"}
	for _, slug := range presets {
		t.Run(slug, func(t *testing.T) {
			baseDir := filepath.Join("..", "examples", slug)
			schemaBytes, err := os.ReadFile(filepath.Join(baseDir, "schema.json"))
			if err != nil {
				t.Fatalf("read schema: %v", err)
			}
			dataset, err := evaluator.LoadJSONL(filepath.Join(baseDir, "dataset.jsonl"))
			if err != nil {
				t.Fatalf("load dataset: %v", err)
			}
			if len(dataset) < 20 {
				t.Fatalf("expected >= 20 examples in %s, got %d", slug, len(dataset))
			}
			metric := &evaluator.JSONSchemaMetric{SchemaBytes: schemaBytes}
			for _, ex := range dataset {
				score, passed, reason := metric.Score(context.Background(), ex, ex.Expected)
				if !passed || score < 0.999 {
					t.Fatalf("%s example %s expected fails schema check: score=%.2f reason=%s", slug, ex.ID, score, reason)
				}
			}
		})
	}
}
