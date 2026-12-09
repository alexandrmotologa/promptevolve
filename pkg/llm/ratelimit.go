package llm

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"net/http"
	"sync"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/cache"
)

// HTTPError represents an HTTP failure returned by an upstream LLM endpoint.
type HTTPError struct {
	StatusCode int
	Body       string
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("HTTP %d: %s", e.StatusCode, e.Body)
}

// Retryable reports whether an error is transient and safe to retry.
func Retryable(err error) bool {
	var httpErr *HTTPError
	if errors.As(err, &httpErr) {
		return httpErr.StatusCode == http.StatusTooManyRequests ||
			httpErr.StatusCode >= http.StatusInternalServerError
	}
	return false
}

// ManagedProvider wraps a concrete Provider with rate limiting, retries, SHA-256 caching, and usage tracking.
type ManagedProvider struct {
	inner      Provider
	cache      *cache.Store
	tracker    *UsageTracker
	maxRetries int

	rateMu     sync.Mutex
	minSpacing time.Duration
	lastCall   time.Time
}

// NewManagedProvider decorates a Provider with caching, rate limiting, and retry handling.
func NewManagedProvider(inner Provider, c *cache.Store, tracker *UsageTracker, rps float64, maxRetries int) *ManagedProvider {
	if maxRetries < 0 {
		maxRetries = 0
	}
	var spacing time.Duration
	if rps > 0 {
		spacing = time.Duration(float64(time.Second) / rps)
	}
	return &ManagedProvider{
		inner:      inner,
		cache:      c,
		tracker:    tracker,
		maxRetries: maxRetries,
		minSpacing: spacing,
	}
}

func (m *ManagedProvider) Name() string         { return m.inner.Name() }
func (m *ManagedProvider) DefaultModel() string { return m.inner.DefaultModel() }

func (m *ManagedProvider) Complete(ctx context.Context, req Request) (Response, error) {
	if req.Model == "" {
		req.Model = m.inner.DefaultModel()
	}

	var cacheKey string
	if m.cache != nil {
		var histParts []string
		for _, h := range req.History {
			histParts = append(histParts, h.Role+":"+h.Content)
		}
		cacheKey = cache.ComputeKey(m.inner.Name(), req.Model, req.Temperature, req.SystemPrompt, req.UserPrompt, histParts...)
		if entry, ok := m.cache.Get(cacheKey); ok {
			resp := Response{
				Content:          entry.Content,
				PromptTokens:     entry.PromptTokens,
				CompletionTokens: entry.CompletionTokens,
				Cached:           true,
				Model:            req.Model,
			}
			if m.tracker != nil {
				m.tracker.Record(resp, nil)
			}
			return resp, nil
		}
	}

	var resp Response
	var err error
	for attempt := 0; attempt <= m.maxRetries; attempt++ {
		if err = m.waitRateLimit(ctx); err != nil {
			break
		}
		resp, err = m.inner.Complete(ctx, req)
		if err == nil {
			break
		}
		if !Retryable(err) || attempt == m.maxRetries {
			break
		}
		backoff := time.Duration(250*(1<<attempt)) * time.Millisecond
		jitter := time.Duration(rand.Intn(150)) * time.Millisecond
		select {
		case <-ctx.Done():
			err = ctx.Err()
		case <-time.After(backoff + jitter):
		}
		if err == ctx.Err() {
			break
		}
	}

	if err == nil && m.cache != nil && cacheKey != "" {
		_ = m.cache.Put(cache.Entry{
			Key:              cacheKey,
			Content:          resp.Content,
			PromptTokens:     resp.PromptTokens,
			CompletionTokens: resp.CompletionTokens,
		})
	}
	if m.tracker != nil {
		m.tracker.Record(resp, err)
	}
	return resp, err
}

func (m *ManagedProvider) waitRateLimit(ctx context.Context) error {
	if m.minSpacing <= 0 {
		return nil
	}
	m.rateMu.Lock()
	now := time.Now()
	wait := time.Duration(0)
	if !m.lastCall.IsZero() {
		next := m.lastCall.Add(m.minSpacing)
		if next.After(now) {
			wait = next.Sub(now)
			m.lastCall = next
		} else {
			m.lastCall = now
		}
	} else {
		m.lastCall = now
	}
	m.rateMu.Unlock()

	if wait <= 0 {
		return nil
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(wait):
		return nil
	}
}
