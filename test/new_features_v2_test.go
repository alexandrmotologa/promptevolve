package test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
)

func TestMultiTurnHistoryAndTrajectoryMetric(t *testing.T) {
	var seenHistoryCount int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		seenHistoryCount = len(req.Messages)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": "gpt-4o-mini",
			"choices": []map[string]any{
				{"message": map[string]string{
					"role":    "assistant",
					"content": `[{"name":"get_invoice","arguments":{"invoice_id":"INV-9"}},{"name":"issue_refund","arguments":{"order_id":"ORD-1","amount":50}}]`,
				}},
			},
		})
	}))
	defer srv.Close()

	prov, err := llm.NewProvider(llm.ProviderConfig{
		Kind:    "custom",
		BaseURL: srv.URL + "/v1",
		APIKey:  "k",
		Model:   "gpt-4o-mini",
	}, nil, nil)
	if err != nil {
		t.Fatalf("provider: %v", err)
	}

	metric, err := evaluator.NewMetric(evaluator.MetricConfig{Kind: "tool-call-trajectory"})
	if err != nil {
		t.Fatalf("metric: %v", err)
	}
	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{Workers: 2, Model: "gpt-4o-mini"})

	ex := evaluator.Example{
		ID: "mt-1",
		History: []llm.ChatMessage{
			{Role: "user", Content: "Look up invoice INV-9"},
			{Role: "assistant", Content: "Found INV-9 for order ORD-1"},
		},
		Input: "Refund $50 for that order",
		ExpectedToolCalls: []evaluator.ToolCall{
			{Name: "get_invoice", Arguments: map[string]any{"invoice_id": "INV-9"}},
			{Name: "issue_refund", Arguments: map[string]any{"order_id": "ORD-1", "amount": 50}},
		},
	}

	rep := runner.Evaluate(context.Background(), "traj", evaluator.PromptCandidate{ID: "c1", SystemPrompt: "Route tools."}, []evaluator.Example{ex})
	if rep.PassedCount != 1 || seenHistoryCount != 4 {
		t.Fatalf("expected multi-turn trajectory pass with 4 messages (sys+2 history+user), got passed=%d msgs=%d", rep.PassedCount, seenHistoryCount)
	}

	// Verify mismatch diagnostic on wrong order
	score, ok, reason := metric.Score(context.Background(), ex, `[{"name":"issue_refund","arguments":{"order_id":"ORD-1"}},{"name":"get_invoice","arguments":{"invoice_id":"INV-9"}}]`)
	if ok || score != 0.0 || !strings.Contains(reason, "step 1 tool mismatch") {
		t.Fatalf("expected step 1 mismatch, got score=%.2f ok=%t reason=%s", score, ok, reason)
	}
}

func TestParetoSelectionStrategies(t *testing.T) {
	pop := []evolve.Individual{
		{
			Candidate: evaluator.PromptCandidate{ID: "heavy", SystemPrompt: "long"},
			ValReport: evaluator.EvalReport{Total: 20, Accuracy: 0.94, PromptTokens: 300, Fitness: 0.91},
		},
		{
			Candidate: evaluator.PromptCandidate{ID: "lean", SystemPrompt: "short"},
			ValReport: evaluator.EvalReport{Total: 20, Accuracy: 0.93, PromptTokens: 45, Fitness: 0.925},
		},
		{
			Candidate: evaluator.PromptCandidate{ID: "tiny", SystemPrompt: "x"},
			ValReport: evaluator.EvalReport{Total: 20, Accuracy: 0.70, PromptTokens: 15, Fitness: 0.69},
		},
	}

	if got := evolve.SelectByStrategy(pop, "max-accuracy"); got.Candidate.ID != "heavy" {
		t.Fatalf("expected max-accuracy to select heavy, got %s", got.Candidate.ID)
	}
	if got := evolve.SelectByStrategy(pop, "min-cost"); got.Candidate.ID != "lean" {
		t.Fatalf("expected min-cost to select lean (within 2%% of peak), got %s", got.Candidate.ID)
	}
	if got := evolve.SelectByStrategy(pop, "balanced"); got.Candidate.ID != "lean" {
		t.Fatalf("expected balanced to select highest fitness lean, got %s", got.Candidate.ID)
	}
}

func TestDriftDetectionAndPromptYAMLRoundTrip(t *testing.T) {
	// Round-trip WritePromptArtifact -> LoadPromptCandidate
	origRes := evolve.EvolutionResult{
		RunID: "run-drift-base",
		Best: evolve.Individual{
			Candidate: evaluator.PromptCandidate{
				ID:           "gen2-constraint-1",
				SystemPrompt: "Extract strict JSON.\nMap outages to high.",
				FewShots: []evaluator.FewShot{
					{Input: "API 502", Reasoning: "Outage detected", Output: `{"priority":"high"}`},
				},
			},
		},
	}
	yamlPath := filepath.Join(t.TempDir(), "opt.prompt.yaml")
	if err := github.WritePromptArtifact(yamlPath, origRes); err != nil {
		t.Fatalf("write yaml: %v", err)
	}
	loaded, err := github.LoadPromptCandidate(yamlPath)
	if err != nil {
		t.Fatalf("load yaml: %v", err)
	}
	if loaded.ID != "gen2-constraint-1" || !strings.Contains(loaded.SystemPrompt, "Extract strict JSON.") || len(loaded.FewShots) != 1 {
		t.Fatalf("unexpected loaded candidate: %+v", loaded)
	}

	// Simulate severe model degradation (current endpoint returns non-JSON prose on all cases)
	degradedSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": "gpt-4o-mini",
			"choices": []map[string]any{
				{"message": map[string]string{"role": "assistant", "content": "Apologies, I cannot output JSON right now."}},
			},
		})
	}))
	defer degradedSrv.Close()

	prov, _ := llm.NewProvider(llm.ProviderConfig{
		Kind:    "custom",
		BaseURL: degradedSrv.URL + "/v1",
		APIKey:  "k",
		Model:   "gpt-4o-mini",
	}, nil, nil)
	runner := evaluator.NewRunner(prov, &evaluator.JSONSchemaMetric{}, evaluator.RunnerConfig{Workers: 4, Model: "gpt-4o-mini"})

	ds := buildTicketDataset(16)
	basePass := make([]bool, len(ds))
	for i := range basePass {
		basePass[i] = true
	}

	drift, err := evolve.CheckDrift(context.Background(), loaded, ds, basePass, runner, "run-drift-base", "gpt-4o-mini", 0.05)
	if err != nil {
		t.Fatalf("check drift: %v", err)
	}
	if !drift.Regressed || drift.McNemar.PValue >= 0.05 || drift.McNemar.N10 != 16 {
		t.Fatalf("expected regression detected with n10=16 and p<0.05, got %+v", drift)
	}

	iss, err := github.CreateDriftIssue(context.Background(), github.IssueOptions{DryRun: true}, drift)
	if err != nil || !strings.Contains(iss.Body, "REGRESSION DETECTED") {
		t.Fatalf("drift issue dry-run failed: %v", err)
	}
}
