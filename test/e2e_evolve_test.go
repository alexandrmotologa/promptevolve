package test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/cache"
	"github.com/alexandrmotologa/promptevolve/pkg/cockpit"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/store"
)

func buildTicketDataset(n int) []evaluator.Example {
	templates := []struct {
		input    string
		expected string
	}{
		{"Production API outage returning 502 errors", `{"category":"technical","priority":"high"}`},
		{"Customer invoice double charge urgent refund", `{"category":"billing","priority":"high"}`},
		{"User locked out of account after 2FA reset", `{"category":"account","priority":"medium"}`},
		{"App crash on login screen after update", `{"category":"technical","priority":"high"}`},
		{"Question about how to download monthly invoice", `{"category":"billing","priority":"low"}`},
		{"Payment failed during renewal subscription", `{"category":"billing","priority":"high"}`},
		{"How to change password in profile settings", `{"category":"account","priority":"low"}`},
		{"Database connection timeout in staging worker", `{"category":"technical","priority":"medium"}`},
	}
	out := make([]evaluator.Example, 0, n)
	for i := 0; i < n; i++ {
		tpl := templates[i%len(templates)]
		out = append(out, evaluator.Example{
			ID:       fmt.Sprintf("ticket-%03d", i+1),
			Input:    fmt.Sprintf("[case %d] %s", i+1, tpl.input),
			Expected: tpl.expected,
		})
	}
	return out
}

func TestEndToEndEvolutionMemoryAndCockpit(t *testing.T) {
	mockSrv := NewMockOpenAIServer()
	defer mockSrv.Close()

	cs, err := cache.New(5000, "")
	if err != nil {
		t.Fatalf("cache init: %v", err)
	}
	tracker := &llm.UsageTracker{}
	prov, err := llm.NewProvider(llm.ProviderConfig{
		Kind:       "custom",
		BaseURL:    mockSrv.BaseURL(),
		APIKey:     "test-key",
		Model:      "gpt-4o-mini",
		MaxRetries: 2,
	}, cs, tracker)
	if err != nil {
		t.Fatalf("provider init: %v", err)
	}

	schema := []byte(`{
		"type": "object",
		"required": ["category", "priority"],
		"properties": {
			"category": {"type": "string", "enum": ["billing", "technical", "account"]},
			"priority": {"type": "string", "enum": ["low", "medium", "high"]}
		}
	}`)
	metric := &evaluator.JSONSchemaMetric{SchemaBytes: schema}
	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers:     8,
		Model:       "gpt-4o-mini",
		Lambda:      0.05,
		TokenBudget: 256,
		KeepResults: true,
	})
	mutator := &evolve.Mutator{Optimizer: prov, Model: "gpt-4o-mini"}
	bs := &bootstrapper.Synthesizer{Teacher: prov, Model: "gpt-4o-mini", Metric: metric}

	hub := store.NewLiveHub()
	hub.SetRunning(true, "running")
	engine := evolve.NewEngine(runner, mutator, bs, tracker, "gpt-4o-mini", evolve.EngineConfig{
		Generations:    20,
		PopulationSize: 6,
		EliteRatio:     0.3,
		FewShotK:       2,
		Alpha:          0.01,
		PruneFinal:     true,
		PruneTolerance: 0.01,
		Seed:           42,
		TrainRatio:     0.4,
		ValRatio:       0.2,
		HoldoutRatio:   0.4,
	}, func(ev evolve.Event) {
		hub.Publish(ev)
	})

	// Deliberately verbose baseline prompt without strict raw JSON formatting rules
	baselinePrompt := "You are a helpful and world-class customer support assistant.\nPlease read the incoming support message very carefully and think through what the customer needs.\nClassify the ticket category and priority."
	dataset := buildTicketDataset(60)

	res, err := engine.Run(context.Background(), baselinePrompt, dataset)
	if err != nil {
		t.Fatalf("evolution failed: %v", err)
	}
	hub.SetResult(res)

	if res.BestHoldout.Accuracy <= res.BaselineHoldout.Accuracy {
		t.Fatalf("expected evolved holdout accuracy > baseline: base=%.2f best=%.2f",
			res.BaselineHoldout.Accuracy, res.BestHoldout.Accuracy)
	}
	if !res.McNemar.Significant || res.McNemar.PValue >= 0.01 {
		t.Fatalf("expected McNemar p < 0.01 significance, got p=%.6f (n01=%d n10=%d)",
			res.McNemar.PValue, res.McNemar.N01, res.McNemar.N10)
	}

	// Verify memory ceiling strictly < 20MB during 20-generation sweep
	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	heapMB := float64(ms.HeapAlloc) / (1024 * 1024)
	t.Logf("20-generation sweep complete: base=%.1f%% best=%.1f%% p=%.6f HeapAlloc=%.2f MB",
		res.BaselineHoldout.Accuracy*100, res.BestHoldout.Accuracy*100, res.McNemar.PValue, heapMB)
	if heapMB >= 20.0 {
		t.Fatalf("memory ceiling exceeded: HeapAlloc=%.2f MB >= 20 MB", heapMB)
	}

	// Verify persistence round-trip
	tmpDir := t.TempDir()
	runPath := filepath.Join(tmpDir, "run.json")
	if err := store.SaveRun(runPath, res); err != nil {
		t.Fatalf("save run: %v", err)
	}
	loaded, err := store.LoadRun(runPath)
	if err != nil || loaded.RunID != res.RunID {
		t.Fatalf("load run mismatch: %v", err)
	}

	// Verify GitHub PR dry-run & artifact generation
	artPath := filepath.Join(tmpDir, ".prompts", "ticket.prompt.yaml")
	prRes, err := github.CreatePullRequest(context.Background(), github.PROptions{
		ArtifactPath: artPath,
		RequireGate:  true,
		DryRun:       true,
	}, res)
	if err != nil {
		t.Fatalf("dry-run PR failed: %v", err)
	}
	if !strings.Contains(prRes.Body, "McNemar Paired Contingency Table") {
		t.Fatalf("PR body missing McNemar table")
	}
	if _, err := os.Stat(artPath); err != nil {
		t.Fatalf("expected prompt YAML artifact at %s: %v", artPath, err)
	}

	// Verify embedded Cockpit HTTP endpoints
	srv := cockpit.NewServer(hub, 0)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	for _, path := range []string{"/", "/style.css", "/app.js", "/api/health", "/api/state", "/api/diff", "/api/export.yaml"} {
		resp, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatalf("GET %s failed: %v", path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s returned HTTP %d", path, resp.StatusCode)
		}
	}

	diffResp, err := http.Get(ts.URL + "/api/diff")
	if err != nil {
		t.Fatalf("GET /api/diff: %v", err)
	}
	defer diffResp.Body.Close()
	var diffPayload map[string]any
	if err := json.NewDecoder(diffResp.Body).Decode(&diffPayload); err != nil {
		t.Fatalf("decode diff: %v", err)
	}
	if diffPayload["left_id"] != res.Baseline.Candidate.ID {
		t.Fatalf("unexpected diff left_id: %v", diffPayload["left_id"])
	}
}
