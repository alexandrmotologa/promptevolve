package cockpit

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/cache"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/store"
)

//go:embed web/*
var webFS embed.FS

// Server serves the embedded promptevolve web cockpit and live SSE API.
type Server struct {
	hub     *store.LiveHub
	runsDir string
	http    *http.Server
	runMu   sync.Mutex
	cancel  context.CancelFunc
}

// NewServer creates a cockpit HTTP server bound to the requested port.
func NewServer(hub *store.LiveHub, port int) *Server {
	return NewServerWithRunsDir(hub, port, "./data")
}

// NewServerWithRunsDir creates a cockpit HTTP server scanning runsDir for saved runs.
func NewServerWithRunsDir(hub *store.LiveHub, port int, runsDir string) *Server {
	if port <= 0 {
		port = 8282
	}
	if runsDir == "" {
		runsDir = "./data"
	}
	s := &Server{hub: hub, runsDir: runsDir}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/health", s.handleHealth)
	mux.HandleFunc("/api/state", s.handleState)
	mux.HandleFunc("/api/events", s.handleEvents)
	mux.HandleFunc("/api/diff", s.handleDiff)
	mux.HandleFunc("/api/export.yaml", s.handleExportYAML)
	mux.HandleFunc("/api/upload", s.handleUpload)
	mux.HandleFunc("/api/runs", s.handleRunsList)
	mux.HandleFunc("/api/runs/select", s.handleRunsSelect)
	mux.HandleFunc("/api/optimize", s.handleOptimizeStart)
	mux.HandleFunc("/api/optimize/stop", s.handleOptimizeStop)
	mux.HandleFunc("/api/playground", s.handlePlayground)

	subFS, err := fs.Sub(webFS, "web")
	if err != nil {
		panic(err)
	}
	mux.Handle("/", http.FileServer(http.FS(subFS)))

	s.http = &http.Server{
		Addr:              fmt.Sprintf(":%d", port),
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}
	return s
}

// ListenAndServe starts the cockpit HTTP server.
func (s *Server) ListenAndServe() error {
	return s.http.ListenAndServe()
}

// Shutdown gracefully stops the cockpit HTTP server.
func (s *Server) Shutdown(ctx context.Context) error {
	s.runMu.Lock()
	if s.cancel != nil {
		s.cancel()
	}
	s.runMu.Unlock()
	return s.http.Shutdown(ctx)
}

// Handler exposes the HTTP mux for httptest verification.
func (s *Server) Handler() http.Handler {
	return s.http.Handler
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	writeJSON(w, http.StatusOK, map[string]any{
		"status":        "ok",
		"heap_alloc_mb": float64(m.HeapAlloc) / (1024 * 1024),
		"heap_inuse_mb": float64(m.HeapInuse) / (1024 * 1024),
		"sys_mb":        float64(m.Sys) / (1024 * 1024),
	})
}

func (s *Server) handleState(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.hub.Snapshot())
}

func (s *Server) handleUpload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 16*1024*1024))
	if err != nil {
		http.Error(w, "read error", http.StatusBadRequest)
		return
	}
	var res evolve.EvolutionResult
	if err := json.Unmarshal(body, &res); err != nil {
		http.Error(w, "invalid evolution run json: "+err.Error(), http.StatusBadRequest)
		return
	}
	s.hub.LoadCompleted(res)
	writeJSON(w, http.StatusOK, map[string]any{"loaded": res.RunID, "candidates": len(res.AllIndividuals)})
}

type runListItem struct {
	File          string  `json:"file"`
	RunID         string  `json:"run_id"`
	WinnerID      string  `json:"winner_id"`
	AccuracyDelta float64 `json:"accuracy_delta"`
	PValue        float64 `json:"p_value"`
	StartedAt     string  `json:"started_at"`
}

func (s *Server) handleRunsList(w http.ResponseWriter, _ *http.Request) {
	entries, err := os.ReadDir(s.runsDir)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"runs": []runListItem{}})
		return
	}
	var items []runListItem
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(strings.ToLower(ent.Name()), ".json") {
			continue
		}
		res, err := store.LoadRun(filepath.Join(s.runsDir, ent.Name()))
		if err != nil || res.RunID == "" {
			continue
		}
		items = append(items, runListItem{
			File:          ent.Name(),
			RunID:         res.RunID,
			WinnerID:      res.Best.Candidate.ID,
			AccuracyDelta: res.McNemar.DeltaAcc,
			PValue:        res.McNemar.PValue,
			StartedAt:     res.StartedAt.Format(time.RFC3339),
		})
	}
	sort.Slice(items, func(i, j int) bool {
		return items[i].StartedAt > items[j].StartedAt
	})
	writeJSON(w, http.StatusOK, map[string]any{"runs": items})
}

func (s *Server) handleRunsSelect(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		File string `json:"file"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid request", http.StatusBadRequest)
		return
	}
	clean := filepath.Base(strings.TrimSpace(req.File))
	if clean == "" || clean == "." || clean == ".." {
		http.Error(w, "invalid file name", http.StatusBadRequest)
		return
	}
	res, err := store.LoadRun(filepath.Join(s.runsDir, clean))
	if err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	s.hub.LoadCompleted(res)
	writeJSON(w, http.StatusOK, map[string]any{"loaded": res.RunID, "file": clean})
}

type optimizeRequest struct {
	Prompt          string  `json:"prompt"`
	DatasetJSONL    string  `json:"dataset_jsonl"`
	InvariantsJSONL string  `json:"invariants_jsonl"`
	Metric          string  `json:"metric"`
	SchemaJSON      string  `json:"schema_json"`
	Provider        string  `json:"provider"`
	BaseURL         string  `json:"base_url"`
	APIKey          string  `json:"api_key"`
	Model           string  `json:"model"`
	Generations     int     `json:"generations"`
	Population      int     `json:"population"`
	EarlyStop       bool    `json:"early_stop"`
	Prune           bool    `json:"prune"`
	Workers         int     `json:"workers"`
	Alpha           float64 `json:"alpha"`
}

func (s *Server) handleOptimizeStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req optimizeRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 8*1024*1024)).Decode(&req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.Prompt) == "" || strings.TrimSpace(req.DatasetJSONL) == "" {
		http.Error(w, "prompt and dataset_jsonl are required", http.StatusBadRequest)
		return
	}

	s.runMu.Lock()
	if s.hub.Snapshot().Running {
		s.runMu.Unlock()
		http.Error(w, "an optimization sweep is already running", http.StatusConflict)
		return
	}

	dataset, err := parseJSONLString(req.DatasetJSONL)
	if err != nil {
		s.runMu.Unlock()
		http.Error(w, "dataset_jsonl: "+err.Error(), http.StatusBadRequest)
		return
	}
	var invariants []evaluator.Example
	if strings.TrimSpace(req.InvariantsJSONL) != "" {
		invariants, err = parseJSONLString(req.InvariantsJSONL)
		if err != nil {
			s.runMu.Unlock()
			http.Error(w, "invariants_jsonl: "+err.Error(), http.StatusBadRequest)
			return
		}
	}

	cs, _ := cache.New(5000, "")
	tracker := &llm.UsageTracker{}
	prov, err := llm.NewProvider(llm.ProviderConfig{
		Kind:       req.Provider,
		BaseURL:    req.BaseURL,
		APIKey:     req.APIKey,
		Model:      req.Model,
		MaxRetries: 3,
	}, cs, tracker)
	if err != nil {
		s.runMu.Unlock()
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	metric, err := buildMetricFromInline(req.Metric, req.SchemaJSON, prov)
	if err != nil {
		s.runMu.Unlock()
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	if req.Generations <= 0 {
		req.Generations = 4
	}
	if req.Population < 2 {
		req.Population = 6
	}
	if req.Workers <= 0 {
		req.Workers = 8
	}
	if req.Alpha <= 0 || req.Alpha >= 1 {
		req.Alpha = 0.01
	}

	runCtx, cancel := context.WithCancel(context.Background())
	s.cancel = cancel
	s.hub.SetRunning(true, "optimizing")
	s.runMu.Unlock()

	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers:     req.Workers,
		Model:       prov.DefaultModel(),
		Lambda:      0.05,
		TokenBudget: 512,
		KeepResults: true,
	})
	mutator := &evolve.Mutator{Optimizer: prov, Model: prov.DefaultModel()}
	bs := &bootstrapper.Synthesizer{Teacher: prov, Model: prov.DefaultModel(), Metric: metric}
	engine := evolve.NewEngine(runner, mutator, bs, tracker, prov.DefaultModel(), evolve.EngineConfig{
		Generations:    req.Generations,
		PopulationSize: req.Population,
		EliteRatio:     0.25,
		FewShotK:       3,
		Alpha:          req.Alpha,
		PruneFinal:     req.Prune,
		PruneTolerance: 0.01,
		EarlyStop:      req.EarlyStop,
		Invariants:     invariants,
		Seed:           42,
		TrainRatio:     0.50,
		ValRatio:       0.25,
		HoldoutRatio:   0.25,
	}, func(ev evolve.Event) {
		s.hub.Publish(ev)
	})

	go func() {
		defer cancel()
		res, err := engine.Run(runCtx, req.Prompt, dataset)
		if err != nil {
			s.hub.SetRunning(false, "failed: "+err.Error())
			s.hub.Publish(evolve.Event{Type: "error", Message: err.Error(), Timestamp: time.Now().UTC()})
			return
		}
		s.hub.SetResult(res)
		_ = store.SaveRun(filepath.Join(s.runsDir, res.RunID+".json"), res)
	}()

	writeJSON(w, http.StatusAccepted, map[string]any{"started": true, "dataset_size": len(dataset)})
}

func (s *Server) handleOptimizeStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.runMu.Lock()
	if s.cancel != nil {
		s.cancel()
	}
	s.runMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"stopping": true})
}

type playgroundRequest struct {
	CandidateID string            `json:"candidate_id"`
	Input       string            `json:"input"`
	Expected    string            `json:"expected"`
	Vars        map[string]string `json:"vars"`
	Provider    string            `json:"provider"`
	BaseURL     string            `json:"base_url"`
	APIKey      string            `json:"api_key"`
	Model       string            `json:"model"`
	Metric      string            `json:"metric"`
	SchemaJSON  string            `json:"schema_json"`
}

func (s *Server) handlePlayground(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req playgroundRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 2*1024*1024)).Decode(&req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.Input) == "" {
		http.Error(w, "input is required", http.StatusBadRequest)
		return
	}

	snap := s.hub.Snapshot()
	byID := make(map[string]evolve.Individual)
	for _, ind := range snap.Candidates {
		byID[ind.Candidate.ID] = ind
	}
	var baseCand, selCand evaluator.PromptCandidate
	if snap.Result != nil {
		baseCand = snap.Result.Baseline.Candidate
		selCand = snap.Result.Best.Candidate
	}
	if ind, ok := byID[req.CandidateID]; ok {
		selCand = ind.Candidate
	}
	if selCand.SystemPrompt == "" {
		http.Error(w, "no candidate available in current run", http.StatusBadRequest)
		return
	}
	if baseCand.SystemPrompt == "" {
		baseCand = selCand
	}

	prov, err := llm.NewProvider(llm.ProviderConfig{
		Kind:       req.Provider,
		BaseURL:    req.BaseURL,
		APIKey:     req.APIKey,
		Model:      req.Model,
		MaxRetries: 2,
	}, nil, nil)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	var metric evaluator.Metric
	if strings.TrimSpace(req.Expected) != "" || strings.TrimSpace(req.SchemaJSON) != "" {
		metric, err = buildMetricFromInline(req.Metric, req.SchemaJSON, prov)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
	}

	ex := evaluator.Example{
		ID:        "playground",
		Input:     req.Input,
		Expected:  req.Expected,
		Variables: req.Vars,
	}

	type sideResult struct {
		CandidateID string  `json:"candidate_id"`
		Output      string  `json:"output"`
		Passed      *bool   `json:"passed,omitempty"`
		Score       float64 `json:"score,omitempty"`
		Reason      string  `json:"reason,omitempty"`
		LatencyMs   int64   `json:"latency_ms"`
		Tokens      int     `json:"tokens"`
		Error       string  `json:"error,omitempty"`
	}

	evalSide := func(c evaluator.PromptCandidate) sideResult {
		sys, usr := c.RenderForExample(ex)
		resp, callErr := prov.Complete(r.Context(), llm.Request{
			Model:        prov.DefaultModel(),
			SystemPrompt: sys,
			UserPrompt:   usr,
			Temperature:  0,
			MaxTokens:    512,
		})
		if callErr != nil {
			return sideResult{CandidateID: c.ID, Error: callErr.Error()}
		}
		sr := sideResult{
			CandidateID: c.ID,
			Output:      resp.Content,
			LatencyMs:   resp.LatencyMs,
			Tokens:      resp.PromptTokens + resp.CompletionTokens,
		}
		if metric != nil {
			sc, ok, reason := metric.Score(r.Context(), ex, resp.Content)
			sr.Score = sc
			sr.Passed = &ok
			sr.Reason = reason
		}
		return sr
	}

	var wg sync.WaitGroup
	var baseOut, candOut sideResult
	wg.Add(2)
	go func() { defer wg.Done(); baseOut = evalSide(baseCand) }()
	go func() { defer wg.Done(); candOut = evalSide(selCand) }()
	wg.Wait()

	writeJSON(w, http.StatusOK, map[string]any{
		"baseline":  baseOut,
		"candidate": candOut,
	})
}

func (s *Server) handleExportYAML(w http.ResponseWriter, _ *http.Request) {
	snap := s.hub.Snapshot()
	if snap.Result == nil {
		http.Error(w, "no completed run available", http.StatusNotFound)
		return
	}
	yaml := github.RenderPromptYAML(*snap.Result)
	w.Header().Set("Content-Type", "application/x-yaml; charset=utf-8")
	w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", snap.Result.RunID+".prompt.yaml"))
	_, _ = w.Write([]byte(yaml))
}

func (s *Server) handleEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch, unsub := s.hub.Subscribe()
	defer unsub()

	initBytes, _ := json.Marshal(s.hub.Snapshot())
	fmt.Fprintf(w, "event: snapshot\ndata: %s\n\n", initBytes)
	flusher.Flush()

	keepalive := time.NewTicker(15 * time.Second)
	defer keepalive.Stop()

	for {
		select {
		case <-r.Context().Done():
			return
		case <-keepalive.C:
			fmt.Fprint(w, ": ping\n\n")
			flusher.Flush()
		case ev, open := <-ch:
			if !open {
				return
			}
			b, err := json.Marshal(ev)
			if err != nil {
				continue
			}
			fmt.Fprintf(w, "event: evolve\ndata: %s\n\n", b)
			flusher.Flush()
		}
	}
}

// DiffLine represents one line in a computed LCS diff.
type DiffLine struct {
	Type string `json:"type"` // "same", "add", "del"
	Text string `json:"text"`
}

func (s *Server) handleDiff(w http.ResponseWriter, r *http.Request) {
	snap := s.hub.Snapshot()
	leftID := r.URL.Query().Get("left")
	rightID := r.URL.Query().Get("right")

	byID := make(map[string]evolve.Individual)
	for _, ind := range snap.Candidates {
		byID[ind.Candidate.ID] = ind
	}
	if snap.Result != nil {
		byID[snap.Result.Baseline.Candidate.ID] = snap.Result.Baseline
		byID[snap.Result.Best.Candidate.ID] = snap.Result.Best
		if leftID == "" {
			leftID = snap.Result.Baseline.Candidate.ID
		}
		if rightID == "" {
			rightID = snap.Result.Best.Candidate.ID
		}
	}

	leftInd, okL := byID[leftID]
	rightInd, okR := byID[rightID]
	if !okL || !okR {
		http.Error(w, "candidate not found", http.StatusNotFound)
		return
	}

	lines := computeLineDiff(leftInd.Candidate.Render(), rightInd.Candidate.Render())
	writeJSON(w, http.StatusOK, map[string]any{
		"left_id":      leftID,
		"right_id":     rightID,
		"left_tokens":  leftInd.Candidate.TokenCount(),
		"right_tokens": rightInd.Candidate.TokenCount(),
		"lines":        lines,
	})
}

func computeLineDiff(a, b string) []DiffLine {
	la := strings.Split(strings.ReplaceAll(a, "\r\n", "\n"), "\n")
	lb := strings.Split(strings.ReplaceAll(b, "\r\n", "\n"), "\n")
	m, n := len(la), len(lb)
	dp := make([][]int, m+1)
	for i := range dp {
		dp[i] = make([]int, n+1)
	}
	for i := m - 1; i >= 0; i-- {
		for j := n - 1; j >= 0; j-- {
			if la[i] == lb[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	var out []DiffLine
	i, j := 0, 0
	for i < m && j < n {
		if la[i] == lb[j] {
			out = append(out, DiffLine{Type: "same", Text: la[i]})
			i++
			j++
		} else if dp[i+1][j] >= dp[i][j+1] {
			out = append(out, DiffLine{Type: "del", Text: la[i]})
			i++
		} else {
			out = append(out, DiffLine{Type: "add", Text: lb[j]})
			j++
		}
	}
	for ; i < m; i++ {
		out = append(out, DiffLine{Type: "del", Text: la[i]})
	}
	for ; j < n; j++ {
		out = append(out, DiffLine{Type: "add", Text: lb[j]})
	}
	return out
}

func parseJSONLString(raw string) ([]evaluator.Example, error) {
	tmp, err := os.CreateTemp("", "pe-ds-*.jsonl")
	if err != nil {
		return nil, err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if _, err := tmp.WriteString(raw); err != nil {
		_ = tmp.Close()
		return nil, err
	}
	_ = tmp.Close()
	return evaluator.LoadJSONL(tmpPath)
}

func buildMetricFromInline(kind, schemaJSON string, prov llm.Provider) (evaluator.Metric, error) {
	if strings.TrimSpace(kind) == "" {
		kind = "exact"
	}
	var schemaPath string
	if strings.TrimSpace(schemaJSON) != "" {
		tmp, err := os.CreateTemp("", "pe-schema-*.json")
		if err != nil {
			return nil, err
		}
		schemaPath = tmp.Name()
		defer os.Remove(schemaPath)
		if _, err := tmp.WriteString(schemaJSON); err != nil {
			_ = tmp.Close()
			return nil, err
		}
		_ = tmp.Close()
	}
	return evaluator.NewMetric(evaluator.MetricConfig{
		Kind:       kind,
		SchemaPath: schemaPath,
		Judge:      prov,
		JudgeModel: prov.DefaultModel(),
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
