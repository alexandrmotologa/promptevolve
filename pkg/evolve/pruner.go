package evolve

import (
	"context"
	"sort"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

// PruneResult summarizes clause-level ablation pruning outcomes.
type PruneResult struct {
	Original       evaluator.PromptCandidate `json:"original"`
	Pruned         evaluator.PromptCandidate `json:"pruned"`
	RemovedClauses []string                  `json:"removed_clauses"`
	OriginalTokens int                       `json:"original_tokens"`
	PrunedTokens   int                       `json:"pruned_tokens"`
	OriginalAcc    float64                   `json:"original_accuracy"`
	PrunedAcc      float64                   `json:"pruned_accuracy"`
	Iterations     int                       `json:"iterations"`
}

// PruneCandidate iteratively ablates clauses and few-shot exemplars from a candidate,
// permanently removing any segment whose deletion keeps validation accuracy within tolerance.
func PruneCandidate(
	ctx context.Context,
	cand evaluator.PromptCandidate,
	examples []evaluator.Example,
	runner *evaluator.Runner,
	tolerance float64,
) (PruneResult, error) {
	if tolerance < 0 {
		tolerance = 0
	}

	baseReport := runner.Evaluate(ctx, "prune", cand, examples)
	cur := cand
	curAcc := baseReport.Accuracy
	minAllowedAcc := baseReport.Accuracy - tolerance

	clauses := tokenizer.SplitClauses(cur.SystemPrompt)
	var removed []string
	iterations := 0

	// Try removing longer clauses first to maximize token savings early.
	type indexedClause struct {
		idx    int
		tokens int
	}
	order := make([]indexedClause, len(clauses))
	for i, c := range clauses {
		order[i] = indexedClause{idx: i, tokens: tokenizer.CountTokens(c)}
	}
	sort.Slice(order, func(i, j int) bool {
		return order[i].tokens > order[j].tokens
	})

	active := make([]bool, len(clauses))
	for i := range active {
		active[i] = true
	}

	activeCount := len(clauses)
	for _, item := range order {
		if ctx.Err() != nil {
			break
		}
		if activeCount <= 1 {
			break
		}
		active[item.idx] = false
		var remaining []string
		for i, c := range clauses {
			if active[i] {
				remaining = append(remaining, c)
			}
		}
		trial := cur
		trial.SystemPrompt = tokenizer.JoinClauses(remaining)
		iterations++
		rep := runner.Evaluate(ctx, "prune", trial, examples)
		if rep.Accuracy >= minAllowedAcc {
			cur = trial
			curAcc = rep.Accuracy
			activeCount--
			removed = append(removed, clauses[item.idx])
		} else {
			active[item.idx] = true
		}
	}

	// Also ablate redundant few-shot demonstrations from the end backward.
	for i := len(cur.FewShots) - 1; i >= 0; i-- {
		if ctx.Err() != nil {
			break
		}
		trialShots := make([]evaluator.FewShot, 0, len(cur.FewShots)-1)
		trialShots = append(trialShots, cur.FewShots[:i]...)
		trialShots = append(trialShots, cur.FewShots[i+1:]...)
		trial := cur
		trial.FewShots = trialShots
		iterations++
		rep := runner.Evaluate(ctx, "prune", trial, examples)
		if rep.Accuracy >= minAllowedAcc {
			cur = trial
			curAcc = rep.Accuracy
			removed = append(removed, "[few-shot] "+truncate(cur.FewShots[i].Input, 60))
		}
	}

	return PruneResult{
		Original:       cand,
		Pruned:         cur,
		RemovedClauses: removed,
		OriginalTokens: cand.TokenCount(),
		PrunedTokens:   cur.TokenCount(),
		OriginalAcc:    baseReport.Accuracy,
		PrunedAcc:      curAcc,
		Iterations:     iterations,
	}, nil
}
