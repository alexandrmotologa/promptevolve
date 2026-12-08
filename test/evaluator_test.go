package test

import (
	"context"
	"testing"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
)

func TestJSONSchemaAndMetrics(t *testing.T) {
	schema := []byte(`{
		"type": "object",
		"required": ["category", "priority"],
		"additionalProperties": false,
		"properties": {
			"category": {"type": "string", "enum": ["billing", "technical", "account"]},
			"priority": {"type": "string", "enum": ["low", "medium", "high"]}
		}
	}`)

	ex := evaluator.Example{
		ID:       "t1",
		Input:    "Production API outage",
		Expected: `{"category":"technical","priority":"high"}`,
	}

	m := &evaluator.JSONSchemaMetric{SchemaBytes: schema}
	ctx := context.Background()

	// Valid exact JSON
	score, passed, reason := m.Score(ctx, ex, `{"category":"technical","priority":"high"}`)
	if !passed || score != 1.0 {
		t.Fatalf("expected pass, got score=%.2f reason=%s", score, reason)
	}

	// Markdown fenced JSON extracts cleanly, but strict schema with extra prop fails
	_, passedBadProp, _ := m.Score(ctx, ex, `{"category":"technical","priority":"high","extra":1}`)
	if passedBadProp {
		t.Fatalf("expected additionalProperties=false to reject extra field")
	}

	// Invalid enum value
	_, passedBadEnum, _ := m.Score(ctx, ex, `{"category":"sales","priority":"high"}`)
	if passedBadEnum {
		t.Fatalf("expected invalid enum value to fail")
	}

	// Exact and Regex metrics
	exactM := &evaluator.ExactMetric{}
	if _, ok, _ := exactM.Score(ctx, evaluator.Example{Expected: "Yes"}, "  yes  "); !ok {
		t.Fatalf("expected normalized exact match to pass")
	}

	regexM, err := evaluator.NewMetric(evaluator.MetricConfig{Kind: "regex", Regex: `Answer:\s*(\w+)`})
	if err != nil {
		t.Fatalf("new regex metric: %v", err)
	}
	if _, ok, _ := regexM.Score(ctx, evaluator.Example{Expected: "42"}, "Reasoning...\nAnswer: 42"); !ok {
		t.Fatalf("expected regex capture match to pass")
	}

	// Semantic metric
	semM := &evaluator.SemanticMetric{Threshold: 0.6}
	if s, ok, _ := semM.Score(ctx, evaluator.Example{Expected: "Reset user password via email link"}, "Reset the user password using an email link"); !ok || s < 0.6 {
		t.Fatalf("expected semantic match to pass, got %.3f", s)
	}
}
