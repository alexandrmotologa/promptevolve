package store

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
)

// SaveRun atomically writes an EvolutionResult snapshot to disk as JSON.
func SaveRun(path string, res evolve.EvolutionResult) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("create run directory: %w", err)
	}
	data, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal run result: %w", err)
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return fmt.Errorf("write temp run file: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("rename run file: %w", err)
	}
	return nil
}

// LoadRun reads an EvolutionResult snapshot from disk.
func LoadRun(path string) (evolve.EvolutionResult, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return evolve.EvolutionResult{}, fmt.Errorf("read run file %s: %w", path, err)
	}
	var res evolve.EvolutionResult
	if err := json.Unmarshal(data, &res); err != nil {
		return evolve.EvolutionResult{}, fmt.Errorf("decode run file %s: %w", path, err)
	}
	return res, nil
}

// LiveState represents the current snapshot and event log served by the embedded cockpit.
type LiveState struct {
	Running     bool                    `json:"running"`
	Status      string                  `json:"status"`
	Events      []evolve.Event          `json:"events"`
	Generations []evolve.GenerationSummary `json:"generations"`
	Candidates  []evolve.Individual     `json:"candidates"`
	Result      *evolve.EvolutionResult `json:"result,omitempty"`
}

// LiveHub coordinates live evolutionary events and SSE subscribers safely across goroutines.
type LiveHub struct {
	mu          sync.RWMutex
	running     bool
	status      string
	events      []evolve.Event
	generations []evolve.GenerationSummary
	candidates  []evolve.Individual
	result      *evolve.EvolutionResult
	subs        map[chan evolve.Event]struct{}
}

// NewLiveHub creates a new SSE and state broker.
func NewLiveHub() *LiveHub {
	return &LiveHub{
		status: "idle",
		subs:   make(map[chan evolve.Event]struct{}),
	}
}

// LoadCompleted populates the hub with an already-finished run loaded from disk.
func (h *LiveHub) LoadCompleted(res evolve.EvolutionResult) {
	h.mu.Lock()
	defer h.mu.Unlock()
	cp := res
	h.running = false
	h.status = "completed"
	h.result = &cp
	h.generations = append([]evolve.GenerationSummary(nil), res.Generations...)
	h.candidates = append([]evolve.Individual(nil), res.AllIndividuals...)
}

// SetRunning updates the running flag and human-readable status.
func (h *LiveHub) SetRunning(running bool, status string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.running = running
	h.status = status
}

// SetResult stores the final completed EvolutionResult.
func (h *LiveHub) SetResult(res evolve.EvolutionResult) {
	h.mu.Lock()
	defer h.mu.Unlock()
	cp := res
	h.running = false
	h.status = "completed"
	h.result = &cp
	h.generations = append([]evolve.GenerationSummary(nil), res.Generations...)
	h.candidates = append([]evolve.Individual(nil), res.AllIndividuals...)
}

// Publish records an optimization event and fans it out to active SSE clients.
func (h *LiveHub) Publish(ev evolve.Event) {
	h.mu.Lock()
	h.events = append(h.events, ev)
	if len(h.events) > 500 {
		h.events = h.events[len(h.events)-500:]
	}
	if ev.Candidate != nil {
		h.candidates = append(h.candidates, *ev.Candidate)
	}
	if ev.Summary != nil {
		h.generations = append(h.generations, *ev.Summary)
	}
	subs := make([]chan evolve.Event, 0, len(h.subs))
	for ch := range h.subs {
		subs = append(subs, ch)
	}
	h.mu.Unlock()

	for _, ch := range subs {
		select {
		case ch <- ev:
		default:
			// Drop slow-consumer frame instead of blocking evolution workers.
		}
	}
}

// Snapshot returns a consistent copy of the current live state.
func (h *LiveHub) Snapshot() LiveState {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return LiveState{
		Running:     h.running,
		Status:      h.status,
		Events:      append([]evolve.Event(nil), h.events...),
		Generations: append([]evolve.GenerationSummary(nil), h.generations...),
		Candidates:  append([]evolve.Individual(nil), h.candidates...),
		Result:      h.result,
	}
}

// Subscribe registers an SSE listener and returns an unsubscribe cleanup function.
func (h *LiveHub) Subscribe() (<-chan evolve.Event, func()) {
	ch := make(chan evolve.Event, 64)
	h.mu.Lock()
	h.subs[ch] = struct{}{}
	h.mu.Unlock()
	return ch, func() {
		h.mu.Lock()
		if _, ok := h.subs[ch]; ok {
			delete(h.subs, ch)
			close(ch)
		}
		h.mu.Unlock()
	}
}
