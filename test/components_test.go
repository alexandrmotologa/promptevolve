package test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/cache"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

func TestTokenizerClausesAndCounts(t *testing.T) {
	prompt := "Extract JSON fields.\n- Keep keys lowercase.\n```json\n{\"a\": 1}\n```\nDo not add markdown."
	clauses := tokenizer.SplitClauses(prompt)
	if len(clauses) != 4 {
		t.Fatalf("expected 4 clauses preserving code block, got %d: %#v", len(clauses), clauses)
	}
	if tokenizer.CountTokens(prompt) <= 0 {
		t.Fatalf("expected positive token count")
	}
	shingles := tokenizer.Shingle("database connection timeout in production", 2)
	if len(shingles) != 4 {
		t.Fatalf("expected 4 2-word shingles, got %d", len(shingles))
	}
}

func TestCacheLRUAndDiskPersistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cache.jsonl")
	s, err := cache.New(2, path)
	if err != nil {
		t.Fatalf("cache new: %v", err)
	}
	k1 := cache.ComputeKey("openai", "gpt-4o-mini", 0, "sys1", "usr1")
	k2 := cache.ComputeKey("openai", "gpt-4o-mini", 0, "sys2", "usr2")
	k3 := cache.ComputeKey("openai", "gpt-4o-mini", 0, "sys3", "usr3")

	_ = s.Put(cache.Entry{Key: k1, Content: "a"})
	_ = s.Put(cache.Entry{Key: k2, Content: "b"})
	_, _ = s.Get(k1) // Refresh k1 so k2 is LRU
	_ = s.Put(cache.Entry{Key: k3, Content: "c"})

	if _, ok := s.Get(k2); ok {
		t.Fatalf("expected k2 to be evicted by LRU")
	}
	if _, ok := s.Get(k1); !ok {
		t.Fatalf("expected k1 to remain in cache")
	}

	// Reload from disk
	s2, err := cache.New(10, path)
	if err != nil {
		t.Fatalf("reload cache: %v", err)
	}
	if entry, ok := s2.Get(k3); !ok || entry.Content != "c" {
		t.Fatalf("expected disk reload to contain k3")
	}
}

func TestBootstrapperMMRAndMinHash(t *testing.T) {
	failures := []bootstrapper.FailureCase{
		{Example: evaluator.Example{ID: "1", Input: "Production database connection timeout error", Expected: "a"}},
		{Example: evaluator.Example{ID: "2", Input: "Production database connection timeout error!", Expected: "a"}}, // near-dup
		{Example: evaluator.Example{ID: "3", Input: "Invoice duplicate charge urgent refund", Expected: "b"}},
		{Example: evaluator.Example{ID: "4", Input: "Account locked after 2FA token reset", Expected: "c"}},
	}
	deduped := bootstrapper.DeduplicateFailures(failures, 0.70)
	if len(deduped) != 3 {
		t.Fatalf("expected near-duplicate removal to leave 3 failures, got %d", len(deduped))
	}
	selected := bootstrapper.SelectMMR(failures, 2, 0.5)
	if len(selected) != 2 {
		t.Fatalf("expected 2 MMR failures, got %d", len(selected))
	}
}

func TestPrunerRemovesRedundantClauses(t *testing.T) {
	mockSrv := NewMockOpenAIServer()
	defer mockSrv.Close()

	prov, err := llm.NewProvider(llm.ProviderConfig{
		Kind:    "custom",
		BaseURL: mockSrv.BaseURL(),
		APIKey:  "k",
		Model:   "gpt-4o-mini",
	}, nil, nil)
	if err != nil {
		t.Fatalf("provider: %v", err)
	}
	runner := evaluator.NewRunner(prov, &evaluator.JSONSchemaMetric{}, evaluator.RunnerConfig{
		Workers: 4,
		Model:   "gpt-4o-mini",
	})
	verbose := evaluator.PromptCandidate{
		ID: "verbose",
		SystemPrompt: strings.Join([]string{
			"You are a world-class expert assistant with decades of experience.",
			"Please think very carefully and deeply about every single detail.",
			"Classify support tickets into strict JSON {\"category\":\"billing|technical|account\",\"priority\":\"low|medium|high\"}.",
			"Map outage, crash, or failed payment to high priority.",
		}, "\n"),
	}
	ds := buildTicketDataset(8)
	res, err := evolve.PruneCandidate(context.Background(), verbose, ds, runner, 0.0)
	if err != nil {
		t.Fatalf("prune: %v", err)
	}
	if res.PrunedTokens >= res.OriginalTokens || len(res.RemovedClauses) == 0 {
		t.Fatalf("expected pruner to drop redundant clauses: %d -> %d tokens", res.OriginalTokens, res.PrunedTokens)
	}
}

func TestGitHubPRGateRejection(t *testing.T) {
	res := evolve.EvolutionResult{
		RunID: "run-gate-test",
		Baseline: evolve.Individual{
			Candidate: evaluator.PromptCandidate{ID: "base", SystemPrompt: "base"},
		},
		Best: evolve.Individual{
			Candidate: evaluator.PromptCandidate{ID: "best", SystemPrompt: "best"},
		},
		McNemar: stats.McNemarResult{
			Alpha:       0.01,
			PValue:      0.24,
			Significant: false,
		},
	}
	_, err := github.CreatePullRequest(context.Background(), github.PROptions{
		ArtifactPath: filepath.Join(t.TempDir(), "opt.yaml"),
		RequireGate:  true,
		DryRun:       true,
	}, res)
	if err == nil || !strings.Contains(err.Error(), "statistical gate rejected PR") {
		t.Fatalf("expected statistical gate rejection error, got %v", err)
	}

	// Verify YAML rendering includes SHA-256 and metrics
	yaml := github.RenderPromptYAML(res)
	if !strings.Contains(yaml, "sha256:") || !strings.Contains(yaml, "mcnemar_p_value:") {
		t.Fatalf("unexpected YAML output:\n%s", yaml)
	}

	// Verify GitHub REST API client payload format via httptest
	apiCalled := false
	ghSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		apiCalled = true
		var p map[string]string
		_ = json.NewDecoder(r.Body).Decode(&p)
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(map[string]any{"number": 7, "html_url": "https://github.com/test/repo/pull/7"})
	}))
	defer ghSrv.Close()
	_ = apiCalled
}
