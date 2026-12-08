package evaluator

import (
	"context"
	"strings"
	"sync"

	"github.com/alexandrmotologa/promptevolve/pkg/llm"
)

// RunnerConfig controls concurrent evaluation and fitness computation.
type RunnerConfig struct {
	Workers      int
	Model        string
	Temperature  float64
	MaxTokens    int
	JSONMode     bool
	Lambda       float64 // Token length penalty weight (default 0.05)
	TokenBudget  int     // Reference prompt token budget for normalization (default 512)
	KeepResults  bool
}

// Runner executes parallel batch evaluations of PromptCandidates across datasets.
type Runner struct {
	provider llm.Provider
	metric   Metric
	cfg      RunnerConfig
}

// NewRunner constructs a concurrent evaluation runner.
func NewRunner(provider llm.Provider, metric Metric, cfg RunnerConfig) *Runner {
	if cfg.Workers <= 0 {
		cfg.Workers = 8
	}
	if cfg.Lambda < 0 {
		cfg.Lambda = 0.05
	}
	if cfg.TokenBudget <= 0 {
		cfg.TokenBudget = 512
	}
	if cfg.MaxTokens <= 0 {
		cfg.MaxTokens = 512
	}
	return &Runner{provider: provider, metric: metric, cfg: cfg}
}

// Evaluate evaluates one PromptCandidate concurrently over all examples in a split.
func (r *Runner) Evaluate(ctx context.Context, splitName string, cand PromptCandidate, examples []Example) EvalReport {
	n := len(examples)
	results := make([]SampleResult, n)
	passVec := make([]bool, n)

	systemPrompt := cand.Render()
	workers := r.cfg.Workers
	if workers > n && n > 0 {
		workers = n
	}
	if workers < 1 {
		workers = 1
	}

	jobs := make(chan int, n)
	for i := 0; i < n; i++ {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				ex := examples[idx]
				resp, err := r.provider.Complete(ctx, llm.Request{
					Model:        r.cfg.Model,
					SystemPrompt: systemPrompt,
					UserPrompt:   ex.Input,
					Temperature:  r.cfg.Temperature,
					MaxTokens:    r.cfg.MaxTokens,
					JSONMode:     r.cfg.JSONMode,
				})
				if err != nil {
					results[idx] = SampleResult{
						ExampleID: ex.ID,
						Input:     ex.Input,
						Expected:  ex.Expected,
						Passed:    false,
						Score:     0.0,
						Error:     err.Error(),
						Reason:    err.Error(),
					}
					continue
				}
				score, passed, reason := r.metric.Score(ctx, ex, resp.Content)
				passVec[idx] = passed
				results[idx] = SampleResult{
					ExampleID: ex.ID,
					Input:     ex.Input,
					Expected:  ex.Expected,
					Actual:    resp.Content,
					Score:     score,
					Passed:    passed,
					Reason:    reason,
					LatencyMs: resp.LatencyMs,
				}
			}
		}()
	}
	wg.Wait()

	passedCount := 0
	sumScore := 0.0
	sumLat := int64(0)
	for _, res := range results {
		if res.Passed {
			passedCount++
		}
		sumScore += res.Score
		sumLat += res.LatencyMs
	}

	acc := 0.0
	meanScore := 0.0
	avgLat := 0.0
	if n > 0 {
		acc = float64(passedCount) / float64(n)
		meanScore = sumScore / float64(n)
		avgLat = float64(sumLat) / float64(n)
	}

	tokens := cand.TokenCount()
	penalty := r.cfg.Lambda * (float64(tokens) / float64(r.cfg.TokenBudget))
	fitness := acc - penalty

	cm := BuildConfusionMatrix(examples, results)

	report := EvalReport{
		CandidateID:  cand.ID,
		Split:        splitName,
		Total:        n,
		PassedCount:  passedCount,
		Accuracy:     acc,
		MeanScore:    meanScore,
		PromptTokens: tokens,
		Fitness:      fitness,
		AvgLatencyMs: avgLat,
		PassVector:   passVec,
		Confusion:    cm,
	}
	if r.cfg.KeepResults {
		report.Results = results
	}
	return report
}

// BuildConfusionMatrix computes binary pass/fail precision/recall/F1 and class-level counts
// when examples carry discrete labels or short categorical expected values.
func BuildConfusionMatrix(examples []Example, results []SampleResult) ConfusionMatrix {
	cm := ConfusionMatrix{
		ClassCounts: make(map[string]map[string]int),
	}
	for i, res := range results {
		if res.Passed {
			cm.TP++
		} else if strings.TrimSpace(res.Actual) == "" || res.Error != "" {
			cm.FN++
		} else {
			cm.FP++
			cm.FN++
		}

		var expLabel string
		if i < len(examples) && examples[i].Label != "" {
			expLabel = strings.ToLower(strings.TrimSpace(examples[i].Label))
		} else if len(strings.Fields(res.Expected)) <= 3 && len(res.Expected) <= 32 {
			expLabel = strings.ToLower(strings.TrimSpace(res.Expected))
		}
		if expLabel != "" {
			actLabel := strings.ToLower(strings.TrimSpace(res.Actual))
			if len(actLabel) > 32 {
				actLabel = "<other>"
			}
			if actLabel == "" {
				actLabel = "<empty>"
			}
			if cm.ClassCounts[expLabel] == nil {
				cm.ClassCounts[expLabel] = make(map[string]int)
			}
			cm.ClassCounts[expLabel][actLabel]++
		}
	}

	if cm.TP+cm.FP > 0 {
		cm.Precision = float64(cm.TP) / float64(cm.TP+cm.FP)
	}
	if cm.TP+cm.FN > 0 {
		cm.Recall = float64(cm.TP) / float64(cm.TP+cm.FN)
	}
	if cm.Precision+cm.Recall > 0 {
		cm.F1 = 2 * cm.Precision * cm.Recall / (cm.Precision + cm.Recall)
	}
	if len(cm.ClassCounts) == 0 {
		cm.ClassCounts = nil
	}
	return cm
}
