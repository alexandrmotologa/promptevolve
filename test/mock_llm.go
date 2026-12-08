package test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
)

// MockOpenAIServer runs an in-process HTTP server speaking the OpenAI /chat/completions protocol.
// Completion quality responds deterministically to the instructions and few-shot examples in the
// system prompt so evolutionary optimization, pruning, and McNemar gating can be tested end-to-end.
type MockOpenAIServer struct {
	Server       *httptest.Server
	RequestCount atomic.Int64
}

// NewMockOpenAIServer starts a local OpenAI-compatible test server.
func NewMockOpenAIServer() *MockOpenAIServer {
	m := &MockOpenAIServer{}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", m.handleChat)
	m.Server = httptest.NewServer(mux)
	return m
}

// Close shuts down the underlying httptest.Server.
func (m *MockOpenAIServer) Close() {
	m.Server.Close()
}

// BaseURL returns the /v1 OpenAI-compatible base URL.
func (m *MockOpenAIServer) BaseURL() string {
	return m.Server.URL + "/v1"
}

func (m *MockOpenAIServer) handleChat(w http.ResponseWriter, r *http.Request) {
	m.RequestCount.Add(1)
	var req struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	var sys, usr string
	for _, msg := range req.Messages {
		switch msg.Role {
		case "system":
			sys = msg.Content
		case "user":
			usr = msg.Content
		}
	}

	content := m.respond(sys, usr)
	resp := map[string]any{
		"model": req.Model,
		"choices": []map[string]any{
			{"message": map[string]string{"role": "assistant", "content": content}},
		},
		"usage": map[string]int{
			"prompt_tokens":     len(sys)/4 + len(usr)/4 + 10,
			"completion_tokens": len(content)/4 + 5,
		},
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (m *MockOpenAIServer) respond(sys, usr string) string {
	lowSys := strings.ToLower(sys)

	// 1. Judge metric call
	if strings.Contains(lowSys, "strict evaluation judge") {
		return `{"score": 1.0, "passed": true, "reason": "exact semantic match"}`
	}

	// 1b. Synthetic dataset generator
	if strings.Contains(lowSys, "evaluation dataset engineer") {
		return `[
			{"input":"Checkout API throws 504 gateway error during flash sale","expected":"{\"category\":\"technical\",\"priority\":\"high\"}","label":"technical"},
			{"input":"Duplicate VAT charge appeared on March invoice","expected":"{\"category\":\"billing\",\"priority\":\"medium\"}","label":"billing"},
			{"input":"Need to unlock admin account after SSO certificate expiry","expected":"{\"category\":\"account\",\"priority\":\"high\"}","label":"account"}
		]`
	}

	// 2. Few-shot teacher reasoning synthesizer
	if strings.Contains(lowSys, "you are a prompt teacher") {
		expected := extractSection(usr, "Expected Output:", "Prior Failed Output:")
		if expected == "" {
			expected = classifyTicket(usr)
		}
		outObj := map[string]string{
			"reasoning": "Identify the primary domain issue, map urgency keywords to priority, and format strictly as JSON.",
			"output":    expected,
		}
		b, _ := json.Marshal(outObj)
		return string(b)
	}

	// 3. Genetic mutation / crossover directives
	if strings.Contains(lowSys, "observed failure modes") || strings.Contains(lowSys, "rewrite the system prompt") {
		return "Classify each support ticket into strict JSON with keys category (billing, technical, account) and priority (low, medium, high).\nOutput raw JSON only."
	}
	if strings.Contains(lowSys, "negative constraints") || strings.Contains(lowSys, "validation failures") {
		return "Extract ticket category and priority as valid JSON matching {\"category\":\"...\",\"priority\":\"...\"}.\nNever output prose.\nMap outage, crash, or failed payment to priority high."
	}
	if strings.Contains(lowSys, "precise task specification") {
		return "Role: Ticket Classifier.\nReturn raw JSON: {\"category\":\"billing|technical|account\",\"priority\":\"low|medium|high\"}.\nClassify app crashes under technical even if login is mentioned. Map outage/crash/failed to high."
	}
	if strings.Contains(lowSys, "genetic crossover") {
		return "Classify support tickets into strict JSON {\"category\":\"billing|technical|account\",\"priority\":\"low|medium|high\"}.\nClassify app crashes as technical.\nMap outage, crash, or failed payment to high priority.\nReturn raw JSON only."
	}

	// 4. Target task inference: respond with accuracy determined by prompt quality
	expectedJSON := classifyTicket(usr)
	hasStrictJSON := strings.Contains(lowSys, "strict json") || strings.Contains(lowSys, "raw json") || strings.Contains(lowSys, "valid json")
	hasOutageRule := strings.Contains(lowSys, "outage") || strings.Contains(lowSys, "crash") || strings.Contains(lowSys, "failed")
	hasFewShot := strings.Contains(lowSys, "reference examples")

	hash := simpleHash(usr)
	if !hasStrictJSON {
		// Vague baseline prompt frequently answers in natural prose instead of JSON.
		if hash%4 != 0 {
			return "This looks like a support ticket that should be routed to the appropriate team."
		}
		return expectedJSON
	}
	if !hasOutageRule && !hasFewShot {
		// Prompt enforces JSON format, but misses urgency/crash edge cases (~33% error).
		if hash%3 == 0 {
			return `{"category":"technical","priority":"low"}`
		}
		return expectedJSON
	}
	return expectedJSON
}

func classifyTicket(input string) string {
	low := strings.ToLower(input)
	cat := "technical"
	switch {
	case strings.Contains(low, "invoice") || strings.Contains(low, "charge") || strings.Contains(low, "refund") || strings.Contains(low, "payment"):
		cat = "billing"
	case strings.Contains(low, "crash") || strings.Contains(low, "outage") || strings.Contains(low, "timeout") || strings.Contains(low, "api"):
		cat = "technical"
	case strings.Contains(low, "password") || strings.Contains(low, "login") || strings.Contains(low, "2fa") || strings.Contains(low, "locked"):
		cat = "account"
	}
	prio := "medium"
	switch {
	case strings.Contains(low, "outage") || strings.Contains(low, "down") || strings.Contains(low, "crash") || strings.Contains(low, "urgent") || strings.Contains(low, "failed"):
		prio = "high"
	case strings.Contains(low, "question") || strings.Contains(low, "typo") || strings.Contains(low, "how to"):
		prio = "low"
	}
	return fmt.Sprintf(`{"category":"%s","priority":"%s"}`, cat, prio)
}

func extractSection(text, startMarker, endMarker string) string {
	sIdx := strings.Index(text, startMarker)
	if sIdx < 0 {
		return ""
	}
	rest := text[sIdx+len(startMarker):]
	eIdx := strings.Index(rest, endMarker)
	if eIdx >= 0 {
		rest = rest[:eIdx]
	}
	return strings.TrimSpace(rest)
}

func simpleHash(s string) uint32 {
	var h uint32 = 2166136261
	for i := 0; i < len(s); i++ {
		h ^= uint32(s[i])
		h *= 16777619
	}
	return h
}
