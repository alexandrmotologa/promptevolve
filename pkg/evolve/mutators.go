package evolve

import (
	"context"
	"fmt"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

// Mutator applies evolutionary prompt transformations guided by observed validation failures.
type Mutator struct {
	Optimizer llm.Provider
	Model     string
}

// MutateClarification rewrites ambiguous clauses into explicit operational rules based on failures.
func (m *Mutator) MutateClarification(ctx context.Context, parent evaluator.PromptCandidate, failures []bootstrapper.FailureCase) (evaluator.PromptCandidate, error) {
	return m.applyLLMMutation(ctx, parent, "clarification", failures,
		`Rewrite the system prompt so every instruction is unambiguous and directly addresses the observed failure modes. Remove filler phrases and keep the prompt concise. Return ONLY the improved system prompt text without commentary or markdown fences.`)
}

// MutateConstraint extracts failure patterns and adds compact negative constraints.
func (m *Mutator) MutateConstraint(ctx context.Context, parent evaluator.PromptCandidate, failures []bootstrapper.FailureCase) (evaluator.PromptCandidate, error) {
	return m.applyLLMMutation(ctx, parent, "constraint", failures,
		`Inspect the validation failures and revise the system prompt by adding explicit output format rules or negative constraints that prevent those exact errors. Strip any redundant wording. Return ONLY the revised system prompt text without commentary or markdown fences.`)
}

// MutatePersona restructures the system role and execution steps for higher precision.
func (m *Mutator) MutatePersona(ctx context.Context, parent evaluator.PromptCandidate, failures []bootstrapper.FailureCase) (evaluator.PromptCandidate, error) {
	return m.applyLLMMutation(ctx, parent, "persona", failures,
		`Restructure the system prompt around a precise task specification, explicit input-to-output rules, and strict adherence to required structure. Avoid generic praise or fluff. Return ONLY the revised system prompt text without commentary or markdown fences.`)
}

// Crossover combines clauses and few-shot exemplars from two high-performing parents.
func (m *Mutator) Crossover(ctx context.Context, parentA, parentB evaluator.PromptCandidate) (evaluator.PromptCandidate, error) {
	mergedShots := mergeFewShots(parentA.FewShots, parentB.FewShots, 4)

	if m.Optimizer != nil {
		sys := `You are a prompt compiler performing genetic crossover. Merge the clearest operational rules from Parent A and the formatting/edge-case constraints from Parent B into one concise, non-redundant system prompt. Return ONLY the merged system prompt text.`
		usr := fmt.Sprintf("Parent A:\n%s\n\nParent B:\n%s", parentA.SystemPrompt, parentB.SystemPrompt)
		resp, err := m.Optimizer.Complete(ctx, llm.Request{
			Model:        m.Model,
			SystemPrompt: sys,
			UserPrompt:   usr,
			Temperature:  0.4,
			MaxTokens:    600,
		})
		if err == nil && strings.TrimSpace(resp.Content) != "" {
			return evaluator.PromptCandidate{
				ParentIDs:    []string{parentA.ID, parentB.ID},
				MutationOp:   "crossover",
				SystemPrompt: cleanPromptOutput(resp.Content),
				FewShots:     mergedShots,
			}, nil
		}
	}

	// Deterministic structural crossover: interleave unique clauses from both parents.
	clausesA := tokenizer.SplitClauses(parentA.SystemPrompt)
	clausesB := tokenizer.SplitClauses(parentB.SystemPrompt)
	seen := make(map[string]struct{})
	var combined []string
	maxLen := len(clausesA)
	if len(clausesB) > maxLen {
		maxLen = len(clausesB)
	}
	for i := 0; i < maxLen; i++ {
		if i < len(clausesA) {
			c := strings.TrimSpace(clausesA[i])
			key := strings.ToLower(c)
			if _, ok := seen[key]; !ok && c != "" {
				seen[key] = struct{}{}
				combined = append(combined, c)
			}
		}
		if i < len(clausesB) {
			c := strings.TrimSpace(clausesB[i])
			key := strings.ToLower(c)
			if _, ok := seen[key]; !ok && c != "" {
				seen[key] = struct{}{}
				combined = append(combined, c)
			}
		}
	}

	return evaluator.PromptCandidate{
		ParentIDs:    []string{parentA.ID, parentB.ID},
		MutationOp:   "crossover",
		SystemPrompt: tokenizer.JoinClauses(combined),
		FewShots:     mergedShots,
	}, nil
}

func (m *Mutator) applyLLMMutation(
	ctx context.Context,
	parent evaluator.PromptCandidate,
	opName string,
	failures []bootstrapper.FailureCase,
	directive string,
) (evaluator.PromptCandidate, error) {
	if m.Optimizer == nil {
		return evaluator.PromptCandidate{}, fmt.Errorf("optimizer provider is required for %s mutation", opName)
	}

	var failureText strings.Builder
	limit := len(failures)
	if limit > 4 {
		limit = 4
	}
	for i := 0; i < limit; i++ {
		f := failures[i]
		fmt.Fprintf(&failureText, "Failure %d:\n  Input: %s\n  Expected: %s\n  Actual: %s\n  Reason: %s\n",
			i+1, truncate(f.Example.Input, 240), truncate(f.Example.Expected, 180),
			truncate(f.Result.Actual, 180), truncate(f.Result.Reason, 160))
	}
	if limit == 0 {
		failureText.WriteString("No validation failures observed; focus on removing redundant tokens while preserving behavior.")
	}

	usr := fmt.Sprintf("Current System Prompt:\n%s\n\nObserved Validation Failures:\n%s",
		parent.SystemPrompt, failureText.String())

	resp, err := m.Optimizer.Complete(ctx, llm.Request{
		Model:        m.Model,
		SystemPrompt: directive,
		UserPrompt:   usr,
		Temperature:  0.5,
		MaxTokens:    650,
	})
	if err != nil {
		return evaluator.PromptCandidate{}, err
	}
	cleaned := cleanPromptOutput(resp.Content)
	if cleaned == "" {
		return evaluator.PromptCandidate{}, fmt.Errorf("optimizer returned empty prompt for %s", opName)
	}

	return evaluator.PromptCandidate{
		ParentIDs:    []string{parent.ID},
		MutationOp:   opName,
		SystemPrompt: cleaned,
		FewShots:     append([]evaluator.FewShot(nil), parent.FewShots...),
	}, nil
}

func cleanPromptOutput(raw string) string {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "```") {
		lines := strings.Split(s, "\n")
		if len(lines) >= 2 {
			lines = lines[1:]
			if len(lines) > 0 && strings.HasPrefix(strings.TrimSpace(lines[len(lines)-1]), "```") {
				lines = lines[:len(lines)-1]
			}
			s = strings.TrimSpace(strings.Join(lines, "\n"))
		}
	}
	return s
}

func mergeFewShots(a, b []evaluator.FewShot, limit int) []evaluator.FewShot {
	seen := make(map[string]struct{})
	var out []evaluator.FewShot
	for _, list := range [][]evaluator.FewShot{a, b} {
		for _, fs := range list {
			key := strings.TrimSpace(fs.Input)
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			out = append(out, fs)
			if len(out) >= limit {
				return out
			}
		}
	}
	return out
}

func truncate(s string, maxChars int) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= maxChars {
		return s
	}
	return string(runes[:maxChars]) + "..."
}
