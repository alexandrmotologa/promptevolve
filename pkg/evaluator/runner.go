package evaluator

import (
	"context"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

// RunnerConfig controls concurrent evaluation and fitness computation.
type RunnerConfig struct {
	Workers     int
	Model       string
	Temperature float64
	MaxTokens   int
	JSONMode    bool
	Lambda      float64 // Token length penalty weight (default 0.05)
	TokenBudget int     // Reference prompt token budget for normalization (default 512)
	KeepResults bool
}

// EvalOptions controls per-call optimization behaviors such as two-stage early-futility pruning.
type EvalOptions struct {
	EarlyStop        bool
	MinTargetFitness float64
	ProbeFraction    float64 // Default 0.35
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
	return r.EvaluateWithOptions(ctx, splitName, cand, examples, EvalOptions{})
}

// EvaluateWithOptions runs parallel evaluation with optional two-stage Wilson upper-bound early-futility pruning.
func (r *Runner) EvaluateWithOptions(
	ctx context.Context,
	splitName string,
	cand PromptCandidate,
	examples []Example,
	opts EvalOptions,
) EvalReport {
	n := len(examples)
	results := make([]SampleResult, n)
	passVec := make([]bool, n)

	tokens := cand.TokenCount()
	penalty := r.cfg.Lambda * (float64(tokens) / float64(r.cfg.TokenBudget))

	if n == 0 {
		return EvalReport{
			CandidateID:      cand.ID,
			Split:            splitName,
			PromptTokens:     tokens,
			Fitness:          -penalty,
			InvariantsPassed: true,
		}
	}

	probeN := n
	if opts.EarlyStop && n >= 12 {
		frac := opts.ProbeFraction
		if frac <= 0 || frac >= 1 {
			frac = 0.35
		}
		probeN = int(math.Ceil(float64(n) * frac))
		if probeN < 4 {
			probeN = 4
		}
		if probeN > n {
			probeN = n
		}
	}

	r.evalRange(ctx, cand, examples, 0, probeN, results, passVec)
	evaluated := probeN
	earlyStopped := false

	if probeN < n && opts.EarlyStop {
		probePass := 0
		for i := 0; i < probeN; i++ {
			if passVec[i] {
				probePass++
			}
		}
		// Wilson score 99% upper bound (z = 2.576) prevents premature elimination from sampling noise.
		upperAcc := wilsonUpperBound(probePass, probeN, 2.576)
		if upperAcc-penalty < opts.MinTargetFitness {
			earlyStopped = true
		} else {
			r.evalRange(ctx, cand, examples, probeN, n, results, passVec)
			evaluated = n
		}
	}

	passedCount := 0
	sumScore := 0.0
	sumLat := int64(0)
	var sumPromptTok, sumCompTok int64
	latencies := make([]float64, 0, evaluated)

	for i := 0; i < evaluated; i++ {
		res := results[i]
		if res.Passed {
			passedCount++
		}
		sumScore += res.Score
		sumLat += res.LatencyMs
		sumPromptTok += int64(res.PromptTokens)
		sumCompTok += int64(res.CompletionTokens)
		latencies = append(latencies, float64(res.LatencyMs))
	}

	acc := float64(passedCount) / float64(evaluated)
	meanScore := sumScore / float64(evaluated)
	avgLat := float64(sumLat) / float64(evaluated)
	p50, p95, p99 := computeLatencyPercentiles(latencies)

	fitness := acc - penalty
	if earlyStopped {
		// Penalize early-aborted candidates so they cannot outrank full evaluations.
		fitness -= 1.0
	}

	cm := BuildConfusionMatrix(examples[:evaluated], results[:evaluated])
	report := EvalReport{
		CandidateID:           cand.ID,
		Split:                 splitName,
		Total:                 n,
		EvaluatedCount:        evaluated,
		PassedCount:           passedCount,
		Accuracy:              acc,
		MeanScore:             meanScore,
		PromptTokens:          tokens,
		Fitness:               fitness,
		AvgLatencyMs:          avgLat,
		P50LatencyMs:          p50,
		P95LatencyMs:          p95,
		P99LatencyMs:          p99,
		TotalPromptTokens:     sumPromptTok,
		TotalCompletionTokens: sumCompTok,
		EstimatedCostUSD:      llm.EstimateCostUSD(r.cfg.Model, sumPromptTok, sumCompTok),
		EarlyStopped:          earlyStopped,
		InvariantsPassed:      true,
		PassVector:            passVec[:evaluated],
		Confusion:             cm,
	}
	if r.cfg.KeepResults {
		report.Results = results[:evaluated]
	}
	return report
}

func (r *Runner) evalRange(
	ctx context.Context,
	cand PromptCandidate,
	examples []Example,
	start, end int,
	results []SampleResult,
	passVec []bool,
) {
	count := end - start
	if count <= 0 {
		return
	}
	workers := r.cfg.Workers
	if workers > count {
		workers = count
	}
	if workers < 1 {
		workers = 1
	}

	jobs := make(chan int, count)
	for i := start; i < end; i++ {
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
				sysPrompt, userPrompt := cand.RenderForExample(ex)
				var hist []llm.ChatMessage
				if len(ex.History) > 0 {
					hist = make([]llm.ChatMessage, len(ex.History))
					for i, h := range ex.History {
						hist[i] = llm.ChatMessage{
							Role:    h.Role,
							Content: tokenizer.RenderTemplate(h.Content, ex.Variables),
						}
					}
				}
				resp, err := r.provider.Complete(ctx, llm.Request{
					Model:        r.cfg.Model,
					SystemPrompt: sysPrompt,
					History:      hist,
					UserPrompt:   userPrompt,
					Temperature:  r.cfg.Temperature,
					MaxTokens:    r.cfg.MaxTokens,
					JSONMode:     r.cfg.JSONMode,
				})
				if err != nil {
					results[idx] = SampleResult{
						ExampleID: ex.ID,
						Input:     userPrompt,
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
					ExampleID:        ex.ID,
					Input:            userPrompt,
					Expected:         ex.Expected,
					Actual:           resp.Content,
					Score:            score,
					Passed:           passed,
					Reason:           reason,
					LatencyMs:        resp.LatencyMs,
					PromptTokens:     resp.PromptTokens,
					CompletionTokens: resp.CompletionTokens,
				}
			}
		}()
	}
	wg.Wait()
}

func wilsonUpperBound(successes, n int, z float64) float64 {
	if n == 0 {
		return 1.0
	}
	p := float64(successes) / float64(n)
	nf := float64(n)
	z2 := z * z
	denom := 1.0 + z2/nf
	center := p + z2/(2.0*nf)
	rad := z * math.Sqrt((p*(1.0-p)+z2/(4.0*nf))/nf)
	u := (center + rad) / denom
	if u > 1.0 {
		return 1.0
	}
	return u
}

func computeLatencyPercentiles(latencies []float64) (p50, p95, p99 float64) {
	if len(latencies) == 0 {
		return 0, 0, 0
	}
	sorted := make([]float64, len(latencies))
	copy(sorted, latencies)
	sort.Float64s(sorted)
	return percentile(sorted, 0.50), percentile(sorted, 0.95), percentile(sorted, 0.99)
}

func percentile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(q*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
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
