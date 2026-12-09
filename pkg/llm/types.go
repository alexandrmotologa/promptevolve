package llm

import (
	"context"
	"strings"
	"sync/atomic"
)

// ChatMessage represents a single turn in conversation history.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Request defines a chat completion request sent to an LLM provider.
type Request struct {
	Model        string
	SystemPrompt string
	History      []ChatMessage
	UserPrompt   string
	Temperature  float64
	MaxTokens    int
	JSONMode     bool
}

// Response captures completion text and execution telemetry.
type Response struct {
	Content          string
	PromptTokens     int
	CompletionTokens int
	LatencyMs        int64
	Cached           bool
	Model            string
}

// Provider executes completion requests against an LLM backend.
type Provider interface {
	Name() string
	DefaultModel() string
	Complete(ctx context.Context, req Request) (Response, error)
}

// ProviderConfig holds credentials, endpoints, and throttling configuration.
type ProviderConfig struct {
	Kind       string  // openai, anthropic, gemini, groq, openrouter, ollama, custom
	BaseURL    string  // Optional override for OpenAI-compatible or self-hosted endpoints
	APIKey     string  // API key (resolved from env when omitted)
	Model      string  // Default model identifier
	RateLimit  float64 // Requests per second (0 = unlimited)
	MaxRetries int     // Retry attempts on transient HTTP errors (429/5xx)
	TimeoutSec int     // Per-request HTTP timeout in seconds
}

// UsageTracker aggregates token usage, request counts, and estimated USD cost across goroutines.
type UsageTracker struct {
	Requests         atomic.Int64
	CacheHits        atomic.Int64
	PromptTokens     atomic.Int64
	CompletionTokens atomic.Int64
	Errors           atomic.Int64
}

// Record updates atomic counters from a single completion response.
func (u *UsageTracker) Record(resp Response, err error) {
	u.Requests.Add(1)
	if err != nil {
		u.Errors.Add(1)
		return
	}
	if resp.Cached {
		u.CacheHits.Add(1)
		return
	}
	u.PromptTokens.Add(int64(resp.PromptTokens))
	u.CompletionTokens.Add(int64(resp.CompletionTokens))
}

// UsageSnapshot provides a consistent readout of accumulated telemetry.
type UsageSnapshot struct {
	Requests         int64   `json:"requests"`
	CacheHits        int64   `json:"cache_hits"`
	PromptTokens     int64   `json:"prompt_tokens"`
	CompletionTokens int64   `json:"completion_tokens"`
	Errors           int64   `json:"errors"`
	EstimatedCostUSD float64 `json:"estimated_cost_usd"`
}

// Snapshot returns current usage metrics and estimated USD cost for the given model.
func (u *UsageTracker) Snapshot(model string) UsageSnapshot {
	pt := u.PromptTokens.Load()
	ct := u.CompletionTokens.Load()
	return UsageSnapshot{
		Requests:         u.Requests.Load(),
		CacheHits:        u.CacheHits.Load(),
		PromptTokens:     pt,
		CompletionTokens: ct,
		Errors:           u.Errors.Load(),
		EstimatedCostUSD: EstimateCostUSD(model, pt, ct),
	}
}

// EstimateCostUSD approximates API spend in USD per 1M input/output tokens.
func EstimateCostUSD(model string, promptTokens, completionTokens int64) float64 {
	m := strings.ToLower(model)
	inPer1M, outPer1M := 0.50, 1.50
	switch {
	case strings.Contains(m, "gpt-4o-mini"):
		inPer1M, outPer1M = 0.15, 0.60
	case strings.Contains(m, "gpt-4o"):
		inPer1M, outPer1M = 2.50, 10.00
	case strings.Contains(m, "gpt-4.1-mini") || strings.Contains(m, "gpt-4.1-nano"):
		inPer1M, outPer1M = 0.40, 1.60
	case strings.Contains(m, "claude-3-5-haiku") || strings.Contains(m, "claude-haiku"):
		inPer1M, outPer1M = 0.80, 4.00
	case strings.Contains(m, "claude-3-5-sonnet") || strings.Contains(m, "claude-sonnet"):
		inPer1M, outPer1M = 3.00, 15.00
	case strings.Contains(m, "gemini-2.5-flash") || strings.Contains(m, "gemini-2.0-flash"):
		inPer1M, outPer1M = 0.15, 0.60
	case strings.Contains(m, "gemini-2.5-pro"):
		inPer1M, outPer1M = 1.25, 10.00
	case strings.Contains(m, "llama") && strings.Contains(m, "groq"):
		inPer1M, outPer1M = 0.05, 0.08
	case strings.Contains(m, "ollama") || strings.Contains(m, "local"):
		inPer1M, outPer1M = 0.0, 0.0
	}
	return (float64(promptTokens)/1_000_000.0)*inPer1M + (float64(completionTokens)/1_000_000.0)*outPer1M
}
