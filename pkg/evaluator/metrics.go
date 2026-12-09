package evaluator

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

// Metric scores an LLM output against an expected Example.
type Metric interface {
	Name() string
	Score(ctx context.Context, ex Example, actual string) (score float64, passed bool, reason string)
}

// MetricConfig parameterizes construction of built-in evaluation metrics.
type MetricConfig struct {
	Kind        string
	SchemaPath  string
	Regex       string
	Threshold   float64
	Judge       llm.Provider
	JudgeModel  string
	CaseSensitive bool
}

// NewMetric constructs a Metric implementation from config.
func NewMetric(cfg MetricConfig) (Metric, error) {
	kind := strings.ToLower(strings.TrimSpace(cfg.Kind))
	if kind == "" {
		kind = "exact"
	}
	switch kind {
	case "exact":
		return &ExactMetric{CaseSensitive: cfg.CaseSensitive}, nil
	case "regex":
		var compiled *regexp.Regexp
		if cfg.Regex != "" {
			r, err := regexp.Compile(cfg.Regex)
			if err != nil {
				return nil, fmt.Errorf("compile regex %q: %w", cfg.Regex, err)
			}
			compiled = r
		}
		return &RegexMetric{DefaultPattern: compiled, CaseSensitive: cfg.CaseSensitive}, nil
	case "json-schema", "schema":
		var schemaBytes []byte
		if cfg.SchemaPath != "" {
			b, err := os.ReadFile(cfg.SchemaPath)
			if err != nil {
				return nil, fmt.Errorf("read schema %s: %w", cfg.SchemaPath, err)
			}
			schemaBytes = b
		}
		return &JSONSchemaMetric{SchemaBytes: schemaBytes}, nil
	case "semantic", "cosine":
		th := cfg.Threshold
		if th <= 0 {
			th = 0.65
		}
		return &SemanticMetric{Threshold: th}, nil
	case "llm-judge", "judge":
		if cfg.Judge == nil {
			return nil, fmt.Errorf("llm-judge metric requires a configured LLM provider")
		}
		th := cfg.Threshold
		if th <= 0 {
			th = 0.70
		}
		return &LLMJudgeMetric{Provider: cfg.Judge, Model: cfg.JudgeModel, Threshold: th}, nil
	case "tool-call-trajectory", "trajectory":
		th := cfg.Threshold
		if th <= 0 || th > 1 {
			th = 0.999
		}
		return &TrajectoryMetric{Threshold: th}, nil
	default:
		if strings.HasPrefix(kind, "composite:") {
			return parseCompositeMetric(strings.TrimPrefix(kind, "composite:"), cfg)
		}
		return nil, fmt.Errorf("unknown metric %q (supported: exact, regex, json-schema, semantic, llm-judge, tool-call-trajectory, composite:<spec>)", kind)
	}
}

// CompositeComponent defines one sub-metric inside a CompositeMetric.
type CompositeComponent struct {
	Metric   Metric
	Weight   float64
	HardGate bool
}

// CompositeMetric combines multiple metrics with weighted averaging and hard-gate short-circuiting.
// Example spec: "json-schema=0.5!,semantic=0.5" where "!" stops downstream metrics if that component fails.
type CompositeMetric struct {
	Components []CompositeComponent
	Threshold  float64
}

func (m *CompositeMetric) Name() string { return "composite" }

func (m *CompositeMetric) Score(ctx context.Context, ex Example, actual string) (float64, bool, string) {
	if len(m.Components) == 0 {
		return 0.0, false, "empty composite metric"
	}
	totalWeight := 0.0
	weightedScore := 0.0
	var reasons []string
	allGatesPassed := true

	for _, c := range m.Components {
		s, passed, reason := c.Metric.Score(ctx, ex, actual)
		if c.HardGate && !passed {
			return 0.0, false, fmt.Sprintf("hard gate %s failed: %s", c.Metric.Name(), reason)
		}
		if !passed {
			allGatesPassed = false
			if reason != "" {
				reasons = append(reasons, fmt.Sprintf("%s: %s", c.Metric.Name(), reason))
			}
		}
		weightedScore += s * c.Weight
		totalWeight += c.Weight
	}
	if totalWeight <= 0 {
		totalWeight = 1.0
	}
	finalScore := weightedScore / totalWeight
	th := m.Threshold
	if th <= 0 {
		th = 0.70
	}
	passed := allGatesPassed || finalScore >= th
	return finalScore, passed, strings.Join(reasons, "; ")
}

func parseCompositeMetric(spec string, baseCfg MetricConfig) (*CompositeMetric, error) {
	parts := strings.Split(spec, ",")
	var comps []CompositeComponent
	for _, raw := range parts {
		part := strings.TrimSpace(raw)
		if part == "" {
			continue
		}
		hardGate := strings.HasSuffix(part, "!")
		part = strings.TrimSuffix(part, "!")

		kind := part
		weight := 1.0
		if eqIdx := strings.IndexByte(part, '='); eqIdx >= 0 {
			kind = strings.TrimSpace(part[:eqIdx])
			wStr := strings.TrimSpace(part[eqIdx+1:])
			w, err := strconv.ParseFloat(wStr, 64)
			if err != nil || w <= 0 {
				return nil, fmt.Errorf("invalid composite weight %q in %q", wStr, raw)
			}
			weight = w
		}
		subCfg := baseCfg
		subCfg.Kind = kind
		subMetric, err := NewMetric(subCfg)
		if err != nil {
			return nil, fmt.Errorf("composite sub-metric %q: %w", kind, err)
		}
		comps = append(comps, CompositeComponent{
			Metric:   subMetric,
			Weight:   weight,
			HardGate: hardGate,
		})
	}
	if len(comps) == 0 {
		return nil, fmt.Errorf("composite metric requires at least one sub-metric")
	}
	th := baseCfg.Threshold
	if th <= 0 {
		th = 0.70
	}
	return &CompositeMetric{Components: comps, Threshold: th}, nil
}

// ExactMetric compares normalized strings (trimmed, collapsed spaces, optional case sensitivity).
type ExactMetric struct {
	CaseSensitive bool
}

func (m *ExactMetric) Name() string { return "exact" }

func (m *ExactMetric) Score(_ context.Context, ex Example, actual string) (float64, bool, string) {
	exp := normalizeText(ex.Expected, m.CaseSensitive)
	act := normalizeText(actual, m.CaseSensitive)
	if exp == act {
		return 1.0, true, ""
	}
	return 0.0, false, fmt.Sprintf("expected %q, got %q", ex.Expected, strings.TrimSpace(actual))
}

// RegexMetric extracts a regex capture group (or full match) and compares with expected.
type RegexMetric struct {
	DefaultPattern *regexp.Regexp
	CaseSensitive  bool
}

func (m *RegexMetric) Name() string { return "regex" }

func (m *RegexMetric) Score(_ context.Context, ex Example, actual string) (float64, bool, string) {
	re := m.DefaultPattern
	if ex.Regex != "" {
		compiled, err := regexp.Compile(ex.Regex)
		if err != nil {
			return 0.0, false, fmt.Sprintf("invalid example regex %q: %v", ex.Regex, err)
		}
		re = compiled
	}
	if re == nil {
		return 0.0, false, "no regex pattern configured"
	}
	matches := re.FindStringSubmatch(actual)
	if len(matches) == 0 {
		return 0.0, false, fmt.Sprintf("regex %q did not match output", re.String())
	}
	extracted := matches[0]
	if len(matches) > 1 {
		extracted = matches[1]
	}
	if normalizeText(extracted, m.CaseSensitive) == normalizeText(ex.Expected, m.CaseSensitive) {
		return 1.0, true, ""
	}
	return 0.0, false, fmt.Sprintf("extracted %q != expected %q", extracted, ex.Expected)
}

// JSONSchemaMetric validates JSON structure against a JSON Schema and, when expected JSON
// is provided, verifies expected field values match.
type JSONSchemaMetric struct {
	SchemaBytes []byte
}

func (m *JSONSchemaMetric) Name() string { return "json-schema" }

func (m *JSONSchemaMetric) Score(_ context.Context, ex Example, actual string) (float64, bool, string) {
	cleaned := ExtractJSON(actual)
	if !json.Valid([]byte(cleaned)) {
		return 0.0, false, "output is not valid JSON"
	}
	if len(m.SchemaBytes) > 0 {
		ok, reason := ValidateJSONSchema(m.SchemaBytes, cleaned)
		if !ok {
			return 0.0, false, reason
		}
	}
	if strings.TrimSpace(ex.Expected) == "" {
		return 1.0, true, ""
	}
	var expObj, actObj any
	if errExp := json.Unmarshal([]byte(ExtractJSON(ex.Expected)), &expObj); errExp == nil {
		if errAct := json.Unmarshal([]byte(cleaned), &actObj); errAct == nil {
			sim := jsonSubsetMatchScore(expObj, actObj)
			passed := sim >= 0.999
			if !passed {
				return sim, false, fmt.Sprintf("schema valid, semantic field match %.2f < 1.00", sim)
			}
			return 1.0, true, ""
		}
	}
	if normalizeText(cleaned, false) == normalizeText(ex.Expected, false) {
		return 1.0, true, ""
	}
	return 0.25, false, "schema valid, content mismatch"
}

func jsonSubsetMatchScore(expected, actual any) float64 {
	switch exp := expected.(type) {
	case map[string]any:
		act, ok := actual.(map[string]any)
		if !ok || len(exp) == 0 {
			if ok && len(exp) == 0 {
				return 1.0
			}
			return 0.0
		}
		score := 0.0
		for k, v := range exp {
			if av, exists := act[k]; exists {
				score += jsonSubsetMatchScore(v, av)
			}
		}
		return score / float64(len(exp))
	case []any:
		act, ok := actual.([]any)
		if !ok {
			return 0.0
		}
		if len(exp) == 0 && len(act) == 0 {
			return 1.0
		}
		if len(exp) != len(act) {
			return 0.0
		}
		sum := 0.0
		for i := range exp {
			sum += jsonSubsetMatchScore(exp[i], act[i])
		}
		return sum / float64(len(exp))
	case string:
		act, ok := actual.(string)
		if !ok {
			return 0.0
		}
		if normalizeText(exp, false) == normalizeText(act, false) {
			return 1.0
		}
		return 0.0
	default:
		if jsonValuesEqual(expected, actual) {
			return 1.0
		}
		return 0.0
	}
}

// SemanticMetric scores text similarity using pure-Go word + trigram cosine and Jaccard overlap.
type SemanticMetric struct {
	Threshold float64
}

func (m *SemanticMetric) Name() string { return "semantic" }

func (m *SemanticMetric) Score(_ context.Context, ex Example, actual string) (float64, bool, string) {
	sim := TextSimilarity(ex.Expected, actual)
	passed := sim >= m.Threshold
	reason := ""
	if !passed {
		reason = fmt.Sprintf("semantic similarity %.3f < %.3f", sim, m.Threshold)
	}
	return sim, passed, reason
}

// TextSimilarity computes blended word-frequency cosine and character 3-gram Jaccard similarity.
func TextSimilarity(a, b string) float64 {
	wa := tokenizer.NormalizeWords(a)
	wb := tokenizer.NormalizeWords(b)
	if len(wa) == 0 && len(wb) == 0 {
		return 1.0
	}
	if len(wa) == 0 || len(wb) == 0 {
		return 0.0
	}
	fa := freqMap(wa)
	fb := freqMap(wb)
	cos := cosineMap(fa, fb)
	jac := trigramJaccard(strings.ToLower(a), strings.ToLower(b))
	return 0.65*cos + 0.35*jac
}

// LLMJudgeMetric invokes a teacher/judge LLM to grade semantic equivalence on a 0..1 scale.
type LLMJudgeMetric struct {
	Provider  llm.Provider
	Model     string
	Threshold float64
}

func (m *LLMJudgeMetric) Name() string { return "llm-judge" }

func (m *LLMJudgeMetric) Score(ctx context.Context, ex Example, actual string) (float64, bool, string) {
	sys := `You are a strict evaluation judge. Compare the model output against the expected answer for the given input.
Respond ONLY with JSON matching: {"score": <float 0.0 to 1.0>, "passed": <boolean>, "reason": "<short reason>"}`
	usr := fmt.Sprintf("Input:\n%s\n\nExpected:\n%s\n\nActual:\n%s", ex.Input, ex.Expected, actual)

	resp, err := m.Provider.Complete(ctx, llm.Request{
		Model:        m.Model,
		SystemPrompt: sys,
		UserPrompt:   usr,
		Temperature:  0.0,
		MaxTokens:    200,
		JSONMode:     true,
	})
	if err != nil {
		return 0.0, false, fmt.Sprintf("judge error: %v", err)
	}
	var verdict struct {
		Score  float64 `json:"score"`
		Passed bool    `json:"passed"`
		Reason string  `json:"reason"`
	}
	cleaned := ExtractJSON(resp.Content)
	if err := json.Unmarshal([]byte(cleaned), &verdict); err != nil {
		return 0.0, false, fmt.Sprintf("judge invalid json: %v", err)
	}
	if verdict.Score < 0 {
		verdict.Score = 0
	}
	if verdict.Score > 1 {
		verdict.Score = 1
	}
	passed := verdict.Passed && verdict.Score >= m.Threshold
	return verdict.Score, passed, verdict.Reason
}

// TrajectoryMetric evaluates multi-step agent tool-calling sequences and argument accuracy.
type TrajectoryMetric struct {
	Threshold float64
}

func (m *TrajectoryMetric) Name() string { return "tool-call-trajectory" }

func (m *TrajectoryMetric) Score(_ context.Context, ex Example, actual string) (float64, bool, string) {
	expectedCalls := ex.ExpectedToolCalls
	if len(expectedCalls) == 0 && strings.TrimSpace(ex.Expected) != "" {
		parsed, err := parseToolCallSequence(ex.Expected)
		if err != nil {
			return 0.0, false, "invalid expected tool trajectory: " + err.Error()
		}
		expectedCalls = parsed
	}
	if len(expectedCalls) == 0 {
		return 0.0, false, "no expected tool calls configured"
	}

	actualCalls, err := parseToolCallSequence(actual)
	if err != nil {
		return 0.0, false, "output is not valid tool-call trajectory JSON: " + err.Error()
	}
	if len(actualCalls) != len(expectedCalls) {
		return 0.0, false, fmt.Sprintf("trajectory length mismatch: expected %d steps, got %d", len(expectedCalls), len(actualCalls))
	}

	totalScore := 0.0
	var reasons []string
	for i := range expectedCalls {
		exp := expectedCalls[i]
		act := actualCalls[i]
		if !strings.EqualFold(strings.TrimSpace(exp.Name), strings.TrimSpace(act.Name)) {
			reasons = append(reasons, fmt.Sprintf("step %d tool mismatch: expected %q, got %q", i+1, exp.Name, act.Name))
			continue
		}
		if len(exp.Arguments) == 0 {
			totalScore += 1.0
			continue
		}
		argScore := jsonSubsetMatchScore(toAnyMap(exp.Arguments), toAnyMap(act.Arguments))
		totalScore += 0.5 + 0.5*argScore
		if argScore < 0.999 {
			reasons = append(reasons, fmt.Sprintf("step %d (%s) argument mismatch (%.2f)", i+1, exp.Name, argScore))
		}
	}

	score := totalScore / float64(len(expectedCalls))
	th := m.Threshold
	if th <= 0 {
		th = 0.999
	}
	passed := len(reasons) == 0 && score >= th
	return score, passed, strings.Join(reasons, "; ")
}

func parseToolCallSequence(raw string) ([]ToolCall, error) {
	cleaned := ExtractJSON(raw)
	if !json.Valid([]byte(cleaned)) {
		return nil, fmt.Errorf("invalid json")
	}

	var rawItems []map[string]any
	if strings.HasPrefix(strings.TrimSpace(cleaned), "[") {
		if err := json.Unmarshal([]byte(cleaned), &rawItems); err != nil {
			return nil, err
		}
	} else {
		var obj map[string]any
		if err := json.Unmarshal([]byte(cleaned), &obj); err != nil {
			return nil, err
		}
		if tcRaw, ok := obj["tool_calls"]; ok {
			b, _ := json.Marshal(tcRaw)
			if err := json.Unmarshal(b, &rawItems); err != nil {
				return nil, err
			}
		} else {
			rawItems = []map[string]any{obj}
		}
	}

	out := make([]ToolCall, 0, len(rawItems))
	for _, item := range rawItems {
		name, _ := item["name"].(string)
		if name == "" {
			name, _ = item["tool"].(string)
		}
		var args map[string]any
		if a, ok := item["arguments"].(map[string]any); ok {
			args = a
		} else if p, ok := item["params"].(map[string]any); ok {
			args = p
		}
		out = append(out, ToolCall{Name: name, Arguments: args})
	}
	return out, nil
}

func toAnyMap(m map[string]any) map[string]any {
	if m == nil {
		return map[string]any{}
	}
	return m
}

func normalizeText(s string, caseSensitive bool) string {
	fields := strings.Fields(strings.TrimSpace(s))
	joined := strings.Join(fields, " ")
	if !caseSensitive {
		return strings.ToLower(joined)
	}
	return joined
}

func freqMap(words []string) map[string]float64 {
	m := make(map[string]float64, len(words))
	for _, w := range words {
		m[w]++
	}
	return m
}

func cosineMap(a, b map[string]float64) float64 {
	var dot, na, nb float64
	for k, va := range a {
		na += va * va
		if vb, ok := b[k]; ok {
			dot += va * vb
		}
	}
	for _, vb := range b {
		nb += vb * vb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func trigramJaccard(a, b string) float64 {
	sa := charTrigrams(a)
	sb := charTrigrams(b)
	if len(sa) == 0 && len(sb) == 0 {
		return 1.0
	}
	if len(sa) == 0 || len(sb) == 0 {
		return 0.0
	}
	inter := 0
	for k := range sa {
		if _, ok := sb[k]; ok {
			inter++
		}
	}
	union := len(sa) + len(sb) - inter
	if union == 0 {
		return 0
	}
	return float64(inter) / float64(union)
}

func charTrigrams(s string) map[string]struct{} {
	runes := []rune(strings.TrimSpace(s))
	out := make(map[string]struct{})
	if len(runes) < 3 {
		if len(runes) > 0 {
			out[string(runes)] = struct{}{}
		}
		return out
	}
	for i := 0; i <= len(runes)-3; i++ {
		out[string(runes[i:i+3])] = struct{}{}
	}
	return out
}
