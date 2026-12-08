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

// Mutator applies evolutionary prompt transformations guided by clustered validation failures
// while enforcing template placeholder preservation.
type Mutator struct {
	Optimizer llm.Provider
	Model     string
}

// MutateClarification rewrites ambiguous clauses into explicit operational rules based on failures.
func (m *Mutator) MutateClarification(ctx context.Context, parent evaluator.PromptCandidate, failures []bootstrapper.FailureCase) (evaluator.PromptCandidate, error) {
	return m.applyLLMMutation(ctx, parent, "clarification", failures,
		`Rewrite the system prompt so every instruction is unambiguous and directly addresses the dominant failure clusters. Preserve all {{variable}} placeholders verbatim. Remove filler phrases and keep the prompt concise. Return ONLY the improved system prompt text without commentary or markdown fences.`)
}

// MutateConstraint extracts failure patterns and adds compact negative constraints.
func (m *Mutator) MutateConstraint(ctx context.Context, parent evaluator.PromptCandidate, failures []bootstrapper.FailureCase) (evaluator.PromptCandidate, error) {
	return m.applyLLMMutation(ctx, parent, "constraint", failures,
		`Inspect the failure clusters and revise the system prompt by adding explicit output format rules or negative constraints that prevent those exact errors. Preserve all {{variable}} placeholders verbatim. Strip redundant wording. Return ONLY the revised system prompt text without commentary or markdown fences.`)
}

// MutatePersona restructures the system role and execution steps for higher precision.
func (m *Mutator) MutatePersona(ctx context.Context, parent evaluator.PromptCandidate, failures []bootstrapper.FailureCase) (evaluator.PromptCandidate, error) {
	return m.applyLLMMutation(ctx, parent, "persona", failures,
		`Restructure the system prompt around a precise task specification, explicit input-to-output rules, and strict adherence to required structure. Preserve all {{variable}} placeholders verbatim. Avoid generic praise or fluff. Return ONLY the revised system prompt text without commentary or markdown fences.`)
}

// Crossover combines clauses and few-shot exemplars from two high-performing parents.
func (m *Mutator) Crossover(ctx context.Context, parentA, parentB evaluator.PromptCandidate) (evaluator.PromptCandidate, error) {
	mergedShots := mergeFewShots(parentA.FewShots, parentB.FewShots, 4)

	if m.Optimizer != nil {
		sys := `You are a prompt compiler performing genetic crossover. Merge the clearest operational rules from Parent A and the formatting/edge-case constraints from Parent B into one concise, non-redundant system prompt. Preserve every {{variable}} placeholder found in either parent. Return ONLY the merged system prompt text.`
		usr := fmt.Sprintf("Parent A:\n%s\n\nParent B:\n%s", parentA.SystemPrompt, parentB.SystemPrompt)
		resp, err := m.Optimizer.Complete(ctx, llm.Request{
			Model:        m.Model,
			SystemPrompt: sys,
			UserPrompt:   usr,
			Temperature:  0.4,
			MaxTokens:    600,
		})
		if err == nil && strings.TrimSpace(resp.Content) != "" {
			cleaned := cleanPromptOutput(resp.Content)
			if errA := tokenizer.ValidatePlaceholders(parentA.SystemPrompt, cleaned); errA == nil {
				if errB := tokenizer.ValidatePlaceholders(parentB.SystemPrompt, cleaned); errB == nil {
					return evaluator.PromptCandidate{
						ParentIDs:    []string{parentA.ID, parentB.ID},
						MutationOp:   "crossover",
						SystemPrompt: cleaned,
						FewShots:     mergedShots,
					}, nil
				}
			}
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

	joined := tokenizer.JoinClauses(combined)
	if err := tokenizer.ValidatePlaceholders(parentA.SystemPrompt, joined); err != nil {
		return evaluator.PromptCandidate{}, err
	}
	return evaluator.PromptCandidate{
		ParentIDs:    []string{parentA.ID, parentB.ID},
		MutationOp:   "crossover",
		SystemPrompt: joined,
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

	clusters := bootstrapper.ClusterFailures(failures)
	failureSummary := bootstrapper.FormatClusterSummary(clusters, 4)

	placeholders := tokenizer.ExtractPlaceholders(parent.SystemPrompt)
	var phNote string
	if len(placeholders) > 0 {
		phNote = "\n\nRequired template variables to preserve verbatim: {{" + strings.Join(placeholders, "}}, {{") + "}}"
	}

	usr := fmt.Sprintf("Current System Prompt:\n%s%s\n\n%s",
		parent.SystemPrompt, phNote, failureSummary)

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
	if err := tokenizer.ValidatePlaceholders(parent.SystemPrompt, cleaned); err != nil {
		return evaluator.PromptCandidate{}, err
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
