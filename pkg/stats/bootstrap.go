package stats

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// BootstrapResult holds paired bootstrap confidence interval estimates for accuracy delta.
type BootstrapResult struct {
	Iterations      int     `json:"iterations"`
	ConfidenceLevel float64 `json:"confidence_level"`
	ObservedDelta   float64 `json:"observed_delta"`
	MeanDelta       float64 `json:"mean_delta"`
	CILower         float64 `json:"ci_lower"`
	CIUpper         float64 `json:"ci_upper"`
	OneSidedPValue  float64 `json:"one_sided_p_value"`
}

// PairedBootstrapCI estimates confidence bounds for (candidateAcc - baselineAcc) via paired resampling.
func PairedBootstrapCI(baselinePass, candidatePass []bool, iterations int, confidence float64, seed int64) (BootstrapResult, error) {
	n := len(baselinePass)
	if n == 0 {
		return BootstrapResult{}, fmt.Errorf("empty pass vector")
	}
	if len(candidatePass) != n {
		return BootstrapResult{}, fmt.Errorf("mismatched pass vector lengths: %d vs %d", n, len(candidatePass))
	}
	if iterations <= 0 {
		iterations = 2000
	}
	if confidence <= 0 || confidence >= 1 {
		confidence = 0.99
	}

	var baseHits, candHits int
	for i := 0; i < n; i++ {
		if baselinePass[i] {
			baseHits++
		}
		if candidatePass[i] {
			candHits++
		}
	}
	obsDelta := float64(candHits-baseHits) / float64(n)

	rng := rand.New(rand.NewSource(seed))
	deltas := make([]float64, iterations)
	nonPositive := 0
	sumDelta := 0.0

	for it := 0; it < iterations; it++ {
		diff := 0
		for j := 0; j < n; j++ {
			idx := rng.Intn(n)
			if candidatePass[idx] {
				diff++
			}
			if baselinePass[idx] {
				diff--
			}
		}
		d := float64(diff) / float64(n)
		deltas[it] = d
		sumDelta += d
		if d <= 0 {
			nonPositive++
		}
	}

	sort.Float64s(deltas)
	tail := (1.0 - confidence) / 2.0
	loIdx := int(math.Floor(tail * float64(iterations)))
	hiIdx := int(math.Ceil((1.0-tail)*float64(iterations))) - 1
	if loIdx < 0 {
		loIdx = 0
	}
	if hiIdx >= iterations {
		hiIdx = iterations - 1
	}

	return BootstrapResult{
		Iterations:      iterations,
		ConfidenceLevel: confidence,
		ObservedDelta:   obsDelta,
		MeanDelta:       sumDelta / float64(iterations),
		CILower:         deltas[loIdx],
		CIUpper:         deltas[hiIdx],
		OneSidedPValue:  float64(nonPositive) / float64(iterations),
	}, nil
}
