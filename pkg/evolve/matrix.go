package evolve

import (
	"context"
	"fmt"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/cache"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
)

// MatrixTarget identifies a provider and model to benchmark for cross-model transfer.
type MatrixTarget struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
	BaseURL  string `json:"base_url,omitempty"`
	APIKey   string `json:"api_key,omitempty"`
}

// MatrixRow summarizes baseline vs evolved performance on one target model.
type MatrixRow struct {
	Provider           string  `json:"provider"`
	Model              string  `json:"model"`
	BaselineAcc        float64 `json:"baseline_acc"`
	EvolvedAcc         float64 `json:"evolved_acc"`
	DeltaAcc           float64 `json:"delta_acc"`
	McNemarPValue      float64 `json:"mcnemar_p_value"`
	Significant        bool    `json:"significant"`
	EvolvedP95Ms       float64 `json:"evolved_p95_ms"`
	EstCostPer1KCalls  float64 `json:"est_cost_per_1k_calls"`
	Error              string  `json:"error,omitempty"`
}

// MatrixReport holds cross-model transfer evaluation results.
type MatrixReport struct {
	DatasetCount int         `json:"dataset_count"`
	Alpha        float64     `json:"alpha"`
	Rows         []MatrixRow `json:"rows"`
}

// ParseMatrixSpec parses a comma-separated list of "provider:model" targets.
func ParseMatrixSpec(spec string) ([]MatrixTarget, error) {
	parts := strings.Split(spec, ",")
	var targets []MatrixTarget
	for _, raw := range parts {
		item := strings.TrimSpace(raw)
		if item == "" {
			continue
		}
		colon := strings.IndexByte(item, ':')
		if colon <= 0 || colon == len(item)-1 {
			return nil, fmt.Errorf("invalid matrix target %q (expected provider:model)", item)
		}
		targets = append(targets, MatrixTarget{
			Provider: strings.TrimSpace(item[:colon]),
			Model:    strings.TrimSpace(item[colon+1:]),
		})
	}
	if len(targets) == 0 {
		return nil, fmt.Errorf("no matrix targets specified")
	}
	return targets, nil
}

// EvaluateMatrix benchmarks baseline vs evolved candidates across multiple models/providers.
func EvaluateMatrix(
	ctx context.Context,
	baseCand evaluator.PromptCandidate,
	optCand evaluator.PromptCandidate,
	dataset []evaluator.Example,
	metricCfg evaluator.MetricConfig,
	targets []MatrixTarget,
	cs *cache.Store,
	tracker *llm.UsageTracker,
	workers int,
	alpha float64,
) (MatrixReport, error) {
	if alpha <= 0 || alpha >= 1 {
		alpha = 0.01
	}
	report := MatrixReport{
		DatasetCount: len(dataset),
		Alpha:        alpha,
		Rows:         make([]MatrixRow, 0, len(targets)),
	}

	for _, t := range targets {
		if ctx.Err() != nil {
			break
		}
		prov, err := llm.NewProvider(llm.ProviderConfig{
			Kind:       t.Provider,
			BaseURL:    t.BaseURL,
			APIKey:     t.APIKey,
			Model:      t.Model,
			MaxRetries: 3,
		}, cs, tracker)
		if err != nil {
			report.Rows = append(report.Rows, MatrixRow{
				Provider: t.Provider,
				Model:    t.Model,
				Error:    err.Error(),
			})
			continue
		}

		subCfg := metricCfg
		if subCfg.Judge != nil || strings.Contains(strings.ToLower(subCfg.Kind), "judge") {
			subCfg.Judge = prov
			subCfg.JudgeModel = prov.DefaultModel()
		}
		metric, err := evaluator.NewMetric(subCfg)
		if err != nil {
			report.Rows = append(report.Rows, MatrixRow{
				Provider: t.Provider,
				Model:    prov.DefaultModel(),
				Error:    err.Error(),
			})
			continue
		}

		runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
			Workers: workers,
			Model:   prov.DefaultModel(),
		})
		bRep := runner.Evaluate(ctx, "matrix-base", baseCand, dataset)
		oRep := runner.Evaluate(ctx, "matrix-opt", optCand, dataset)

		mc, err := stats.ComputeMcNemar(bRep.PassVector, oRep.PassVector, alpha)
		if err != nil {
			report.Rows = append(report.Rows, MatrixRow{
				Provider: t.Provider,
				Model:    prov.DefaultModel(),
				Error:    err.Error(),
			})
			continue
		}

		costPer1K := 0.0
		if oRep.EvaluatedCount > 0 {
			costPer1K = (oRep.EstimatedCostUSD / float64(oRep.EvaluatedCount)) * 1000.0
		}
		report.Rows = append(report.Rows, MatrixRow{
			Provider:          t.Provider,
			Model:             prov.DefaultModel(),
			BaselineAcc:       bRep.Accuracy,
			EvolvedAcc:        oRep.Accuracy,
			DeltaAcc:          mc.DeltaAcc,
			McNemarPValue:     mc.PValue,
			Significant:       mc.Significant,
			EvolvedP95Ms:      oRep.P95LatencyMs,
			EstCostPer1KCalls: costPer1K,
		})
	}
	return report, nil
}
