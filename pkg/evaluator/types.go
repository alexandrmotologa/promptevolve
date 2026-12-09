package evaluator

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

// ToolCall represents an expected agent tool invocation and its arguments.
type ToolCall struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments,omitempty"`
}

// Example represents one labeled test or validation item in a JSONL dataset.
type Example struct {
	ID                string            `json:"id"`
	Input             string            `json:"input"`
	Expected          string            `json:"expected"`
	Regex             string            `json:"regex,omitempty"`
	Label             string            `json:"label,omitempty"`
	Tags              []string          `json:"tags,omitempty"`
	Variables         map[string]string `json:"vars,omitempty"`
	Metadata          map[string]string `json:"metadata,omitempty"`
	History           []llm.ChatMessage `json:"history,omitempty"`
	ExpectedToolCalls []ToolCall        `json:"expected_tool_calls,omitempty"`
	Invariant         bool              `json:"invariant,omitempty"`
}

// FewShot is an auto-bootstrapped demonstration appended to a prompt.
type FewShot struct {
	ExampleID string `json:"example_id,omitempty"`
	Input     string `json:"input"`
	Reasoning string `json:"reasoning,omitempty"`
	Output    string `json:"output"`
}

// PromptCandidate represents one prompt variant in the evolutionary lineage.
type PromptCandidate struct {
	ID           string    `json:"id"`
	ParentIDs    []string  `json:"parent_ids,omitempty"`
	Generation   int       `json:"generation"`
	MutationOp   string    `json:"mutation_op"`
	SystemPrompt string    `json:"system_prompt"`
	FewShots     []FewShot `json:"few_shots,omitempty"`
}

// Render builds the complete system prompt including any bootstrapped few-shot examples.
func (p PromptCandidate) Render() string {
	base := strings.TrimSpace(p.SystemPrompt)
	if len(p.FewShots) == 0 {
		return base
	}
	var sb strings.Builder
	sb.WriteString(base)
	sb.WriteString("\n\n### Reference Examples\n")
	for i, fs := range p.FewShots {
		fmt.Fprintf(&sb, "\nExample %d:\nInput: %s\n", i+1, strings.TrimSpace(fs.Input))
		if strings.TrimSpace(fs.Reasoning) != "" {
			fmt.Fprintf(&sb, "Reasoning: %s\n", strings.TrimSpace(fs.Reasoning))
		}
		fmt.Fprintf(&sb, "Output: %s\n", strings.TrimSpace(fs.Output))
	}
	return sb.String()
}

// RenderForExample binds template variables into the system prompt and user input for one Example.
func (p PromptCandidate) RenderForExample(ex Example) (systemPrompt, userPrompt string) {
	sys := p.Render()
	usr := ex.Input
	if len(ex.Variables) > 0 {
		sys = tokenizer.RenderTemplate(sys, ex.Variables)
		usr = tokenizer.RenderTemplate(usr, ex.Variables)
	}
	return sys, usr
}

// TokenCount returns the estimated prompt token count for the rendered candidate.
func (p PromptCandidate) TokenCount() int {
	return tokenizer.CountTokens(p.Render())
}

// SampleResult captures the outcome of evaluating one Example against a PromptCandidate.
type SampleResult struct {
	ExampleID        string  `json:"example_id"`
	Input            string  `json:"input"`
	Expected         string  `json:"expected"`
	Actual           string  `json:"actual"`
	Score            float64 `json:"score"`
	Passed           bool    `json:"passed"`
	Reason           string  `json:"reason,omitempty"`
	LatencyMs        int64   `json:"latency_ms"`
	PromptTokens     int     `json:"prompt_tokens,omitempty"`
	CompletionTokens int     `json:"completion_tokens,omitempty"`
	Error            string  `json:"error,omitempty"`
}

// ConfusionMatrix aggregates prediction outcomes for binary pass/fail and discrete classes.
type ConfusionMatrix struct {
	TP          int                       `json:"tp"`
	FP          int                       `json:"fp"`
	TN          int                       `json:"tn"`
	FN          int                       `json:"fn"`
	Precision   float64                   `json:"precision"`
	Recall      float64                   `json:"recall"`
	F1          float64                   `json:"f1"`
	ClassCounts map[string]map[string]int `json:"class_counts,omitempty"`
}

// EvalReport summarizes performance, latency percentiles, cost, and fitness on a dataset split.
type EvalReport struct {
	CandidateID           string          `json:"candidate_id"`
	Split                 string          `json:"split"`
	Total                 int             `json:"total"`
	EvaluatedCount        int             `json:"evaluated_count"`
	PassedCount           int             `json:"passed_count"`
	Accuracy              float64         `json:"accuracy"`
	MeanScore             float64         `json:"mean_score"`
	PromptTokens          int             `json:"prompt_tokens"`
	Fitness               float64         `json:"fitness"`
	AvgLatencyMs          float64         `json:"avg_latency_ms"`
	P50LatencyMs          float64         `json:"p50_latency_ms"`
	P95LatencyMs          float64         `json:"p95_latency_ms"`
	P99LatencyMs          float64         `json:"p99_latency_ms"`
	TotalPromptTokens     int64           `json:"total_prompt_tokens"`
	TotalCompletionTokens int64           `json:"total_completion_tokens"`
	EstimatedCostUSD      float64         `json:"estimated_cost_usd"`
	EarlyStopped          bool            `json:"early_stopped,omitempty"`
	InvariantsPassed      bool            `json:"invariants_passed"`
	PassVector            []bool          `json:"pass_vector"`
	Confusion             ConfusionMatrix `json:"confusion"`
	Results               []SampleResult  `json:"results,omitempty"`
}

// LoadJSONL reads a JSONL file of Examples. Supports {"input":..., "expected":...}
// or {"prompt":..., "answer":...} aliases plus optional "vars" template variables.
func LoadJSONL(path string) ([]Example, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open dataset %s: %w", path, err)
	}
	defer f.Close()

	var examples []Example
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var raw map[string]any
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return nil, fmt.Errorf("dataset line %d: invalid json: %w", lineNo, err)
		}
		var ex Example
		if err := json.Unmarshal([]byte(line), &ex); err != nil {
			return nil, fmt.Errorf("dataset line %d: %w", lineNo, err)
		}
		if ex.Input == "" {
			if v, ok := raw["prompt"].(string); ok {
				ex.Input = v
			} else if v, ok := raw["query"].(string); ok {
				ex.Input = v
			}
		}
		if ex.Expected == "" {
			if v, ok := raw["answer"].(string); ok {
				ex.Expected = v
			} else if v, ok := raw["output"].(string); ok {
				ex.Expected = v
			} else if obj, ok := raw["expected"]; ok && obj != nil {
				b, _ := json.Marshal(obj)
				ex.Expected = string(b)
			}
		}
		if ex.ID == "" {
			ex.ID = fmt.Sprintf("ex-%04d", len(examples)+1)
		}
		if len(ex.History) == 0 {
			if rawMsgs, ok := raw["messages"]; ok {
				if b, mErr := json.Marshal(rawMsgs); mErr == nil {
					_ = json.Unmarshal(b, &ex.History)
				}
			}
		}
		for k, v := range raw {
			if s, ok := v.(string); ok {
				switch k {
				case "id", "input", "prompt", "query", "expected", "answer", "output", "regex", "label":
					continue
				default:
					if ex.Variables == nil {
						ex.Variables = make(map[string]string)
					}
					if _, exists := ex.Variables[k]; !exists {
						ex.Variables[k] = s
					}
				}
			}
		}
		examples = append(examples, ex)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read dataset %s: %w", path, err)
	}
	if len(examples) == 0 {
		return nil, fmt.Errorf("dataset %s contains zero examples", path)
	}
	return examples, nil
}

// SplitDataset deterministically partitions examples into train, val, and holdout slices.
// Small datasets (< 6 items) keep all items in train/val to avoid empty splits.
func SplitDataset(examples []Example, trainRatio, valRatio, holdoutRatio float64, seed int64) (train, val, holdout []Example) {
	n := len(examples)
	if n == 0 {
		return nil, nil, nil
	}
	shuffled := make([]Example, n)
	copy(shuffled, examples)
	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(n, func(i, j int) { shuffled[i], shuffled[j] = shuffled[j], shuffled[i] })

	if n < 6 {
		return shuffled, shuffled, shuffled
	}

	sum := trainRatio + valRatio + holdoutRatio
	if sum <= 0 {
		trainRatio, valRatio, holdoutRatio = 0.5, 0.25, 0.25
		sum = 1.0
	}
	nTrain := int(float64(n) * (trainRatio / sum))
	nVal := int(float64(n) * (valRatio / sum))
	if nTrain < 2 {
		nTrain = 2
	}
	if nVal < 2 && n-nTrain >= 4 {
		nVal = 2
	}
	if nTrain+nVal >= n {
		nVal = n - nTrain
		if nVal == 0 {
			return shuffled, shuffled, shuffled
		}
		return shuffled[:nTrain], shuffled[nTrain:], shuffled[nTrain:]
	}
	return shuffled[:nTrain], shuffled[nTrain : nTrain+nVal], shuffled[nTrain+nVal:]
}
