package cockpit

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"runtime"
	"strings"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/store"
)

//go:embed web/*
var webFS embed.FS

// Server serves the embedded promptevolve web cockpit and live SSE API.
type Server struct {
	hub  *store.LiveHub
	http *http.Server
}

// NewServer creates a cockpit HTTP server bound to the requested port.
func NewServer(hub *store.LiveHub, port int) *Server {
	if port <= 0 {
		port = 8282
	}
	s := &Server{hub: hub}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/health", s.handleHealth)
	mux.HandleFunc("/api/state", s.handleState)
	mux.HandleFunc("/api/events", s.handleEvents)
	mux.HandleFunc("/api/diff", s.handleDiff)
	mux.HandleFunc("/api/export.yaml", s.handleExportYAML)
	mux.HandleFunc("/api/upload", s.handleUpload)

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

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
