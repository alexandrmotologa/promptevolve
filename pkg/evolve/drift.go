package evolve

import (
	"context"
	"fmt"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
)

// DriftReport captures paired regression verification of a deployed prompt against a baseline run.
type DriftReport struct {
	BaselineRunID string              `json:"baseline_run_id,omitempty"`
	CandidateID   string              `json:"candidate_id"`
	Model         string              `json:"model"`
	Total         int                 `json:"total"`
	BaselineAcc   float64             `json:"baseline_acc"`
	CurrentAcc    float64             `json:"current_acc"`
	DeltaAcc      float64             `json:"delta_acc"`
	CurrentP95Ms  float64             `json:"current_p95_ms"`
	McNemar       stats.McNemarResult `json:"mcnemar"`
	Regressed     bool                `json:"regressed"`
	Summary       string              `json:"summary"`
	CheckedAt     time.Time           `json:"checked_at"`
}

// CheckDrift re-evaluates cand on dataset and applies reverse McNemar testing against baselinePass.
// Regressed is true when accuracy drops significantly (p < alpha and delta < 0).
func CheckDrift(
	ctx context.Context,
	cand evaluator.PromptCandidate,
	dataset []evaluator.Example,
	baselinePass []bool,
	runner *evaluator.Runner,
	baselineRunID string,
	model string,
	alpha float64,
) (DriftReport, error) {
	if len(dataset) == 0 {
		return DriftReport{}, fmt.Errorf("empty dataset for drift check")
	}
	if len(baselinePass) != len(dataset) {
		return DriftReport{}, fmt.Errorf("baseline pass vector length (%d) does not match dataset (%d)",
			len(baselinePass), len(dataset))
	}
	if alpha <= 0 || alpha >= 1 {
		alpha = 0.05
	}

	curRep := runner.Evaluate(ctx, "drift", cand, dataset)
	mc, err := stats.ComputeMcNemar(baselinePass, curRep.PassVector, alpha)
	if err != nil {
		return DriftReport{}, fmt.Errorf("drift mcnemar: %w", err)
	}

	regressed := mc.PValue < alpha && mc.DeltaAcc < 0
	summary := fmt.Sprintf("No statistically significant drift (delta=%+.2f%%, p=%.5f, alpha=%.2f)",
		mc.DeltaAcc*100, mc.PValue, alpha)
	if regressed {
		summary = fmt.Sprintf("REGRESSION DETECTED: accuracy dropped %+.2f%% (n10=%d regressions vs n01=%d gains, p=%.5f < %.2f)",
			mc.DeltaAcc*100, mc.N10, mc.N01, mc.PValue, alpha)
	}

	return DriftReport{
		BaselineRunID: baselineRunID,
		CandidateID:   cand.ID,
		Model:         model,
		Total:         len(dataset),
		BaselineAcc:   mc.BaselineAcc,
		CurrentAcc:    mc.CandidateAcc,
		DeltaAcc:      mc.DeltaAcc,
		CurrentP95Ms:  curRep.P95LatencyMs,
		McNemar:       mc,
		Regressed:     regressed,
		Summary:       summary,
		CheckedAt:     time.Now().UTC(),
	}, nil
}
