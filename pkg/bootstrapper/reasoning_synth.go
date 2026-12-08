package bootstrapper

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
)

// Synthesizer generates verified few-shot chain-of-thought demonstrations from failure cases.
type Synthesizer struct {
	Teacher llm.Provider
	Model   string
	Metric  evaluator.Metric
}

// Bootstrap generates up to k verified few-shot examples from failed evaluation cases.
// Each synthesized demonstration is rejection-sampled through Metric before acceptance.
func (s *Synthesizer) Bootstrap(ctx context.Context, systemPrompt string, failures []FailureCase, k int) ([]evaluator.FewShot, error) {
	if len(failures) == 0 || k <= 0 {
		return nil, nil
	}
	selected := SelectMMR(failures, k*2, 0.5)
	var shots []evaluator.FewShot

	for _, f := range selected {
		if len(shots) >= k {
			break
		}
		if s.Teacher == nil {
			shots = append(shots, evaluator.FewShot{
				ExampleID: f.Example.ID,
				Input:     f.Example.Input,
				Output:    f.Example.Expected,
			})
			continue
		}

		fs, ok := s.synthesizeOne(ctx, systemPrompt, f)
		if ok {
			shots = append(shots, fs)
		}
	}
	return shots, nil
}

func (s *Synthesizer) synthesizeOne(ctx context.Context, systemPrompt string, f FailureCase) (evaluator.FewShot, bool) {
	sys := `You are a prompt teacher. Given a system instruction, an input, the expected answer, and a prior failed attempt, produce a concise step-by-step reasoning trace and the exact correct output.
Respond ONLY with JSON matching: {"reasoning": "<1-3 concise steps>", "output": "<exact target output>"}`

	usr := fmt.Sprintf("System Prompt:\n%s\n\nInput:\n%s\n\nExpected Output:\n%s\n\nPrior Failed Output:\n%s\n\nFailure Reason:\n%s",
		systemPrompt, f.Example.Input, f.Example.Expected, f.Result.Actual, f.Result.Reason)

	resp, err := s.Teacher.Complete(ctx, llm.Request{
		Model:        s.Model,
		SystemPrompt: sys,
		UserPrompt:   usr,
		Temperature:  0.2,
		MaxTokens:    400,
		JSONMode:     true,
	})
	if err != nil {
		return evaluator.FewShot{}, false
	}

	var parsed struct {
		Reasoning string `json:"reasoning"`
		Output    string `json:"output"`
	}
	cleaned := evaluator.ExtractJSON(resp.Content)
	if err := json.Unmarshal([]byte(cleaned), &parsed); err != nil || strings.TrimSpace(parsed.Output) == "" {
		return evaluator.FewShot{}, false
	}

	// Rejection sampling: verify synthesized output actually passes the target metric.
	if s.Metric != nil {
		_, passed, _ := s.Metric.Score(ctx, f.Example, parsed.Output)
		if !passed {
			// Fall back to expected output if reasoning is solid and expected itself passes.
			if strings.TrimSpace(f.Example.Expected) == "" {
				return evaluator.FewShot{}, false
			}
			_, expPassed, _ := s.Metric.Score(ctx, f.Example, f.Example.Expected)
			if !expPassed {
				return evaluator.FewShot{}, false
			}
			parsed.Output = f.Example.Expected
		}
	}

	return evaluator.FewShot{
		ExampleID: f.Example.ID,
		Input:     f.Example.Input,
		Reasoning: strings.TrimSpace(parsed.Reasoning),
		Output:    strings.TrimSpace(parsed.Output),
	}, true
}
