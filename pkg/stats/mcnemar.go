package stats

import (
	"fmt"
	"math"
)

// McNemarResult captures the paired contingency table and significance test between baseline and candidate.
type McNemarResult struct {
	Total        int     `json:"total"`
	N11          int     `json:"n11"` // Both baseline and candidate passed
	N01          int     `json:"n01"` // Baseline failed, candidate passed (gains)
	N10          int     `json:"n10"` // Baseline passed, candidate failed (regressions)
	N00          int     `json:"n00"` // Both baseline and candidate failed
	ChiSquared   float64 `json:"chi_squared"`
	PValue       float64 `json:"p_value"`
	Method       string  `json:"method"`
	Alpha        float64 `json:"alpha"`
	Significant  bool    `json:"significant"`
	BaselineAcc  float64 `json:"baseline_acc"`
	CandidateAcc float64 `json:"candidate_acc"`
	DeltaAcc     float64 `json:"delta_acc"`
}

// ComputeMcNemar executes McNemar's paired test on per-sample boolean pass vectors.
// Uses exact binomial probabilities when discordant count (n01+n10) < 25 and
// Edwards continuity-corrected chi-squared otherwise.
func ComputeMcNemar(baselinePass, candidatePass []bool, alpha float64) (McNemarResult, error) {
	n := len(baselinePass)
	if n == 0 {
		return McNemarResult{}, fmt.Errorf("empty pass vector")
	}
	if len(candidatePass) != n {
		return McNemarResult{}, fmt.Errorf("mismatched pass vector lengths: %d vs %d", n, len(candidatePass))
	}
	if alpha <= 0 || alpha >= 1 {
		alpha = 0.01
	}

	var n11, n01, n10, n00 int
	for i := 0; i < n; i++ {
		b, c := baselinePass[i], candidatePass[i]
		switch {
		case b && c:
			n11++
		case !b && c:
			n01++
		case b && !c:
			n10++
		default:
			n00++
		}
	}

	baseAcc := float64(n11+n10) / float64(n)
	candAcc := float64(n11+n01) / float64(n)
	delta := candAcc - baseAcc

	res := McNemarResult{
		Total:        n,
		N11:          n11,
		N01:          n01,
		N10:          n10,
		N00:          n00,
		Alpha:        alpha,
		BaselineAcc:  baseAcc,
		CandidateAcc: candAcc,
		DeltaAcc:     delta,
	}

	discordant := n01 + n10
	if discordant == 0 {
		res.ChiSquared = 0
		res.PValue = 1.0
		res.Method = "degenerate-no-discordant"
		res.Significant = false
		return res, nil
	}

	diff := math.Abs(float64(n01 - n10))
	corr := math.Max(0, diff-1.0)
	res.ChiSquared = (corr * corr) / float64(discordant)

	if discordant < 25 {
		res.Method = "exact-binomial"
		k := n01
		if n10 < k {
			k = n10
		}
		res.PValue = exactTwoSidedBinomialP(discordant, k)
	} else {
		res.Method = "continuity-corrected-chi2"
		// Survival function of chi-squared with 1 df: P(X >= x) = erfc(sqrt(x / 2)).
		res.PValue = math.Erfc(math.Sqrt(res.ChiSquared / 2.0))
	}

	res.Significant = res.PValue < alpha && delta > 0
	return res, nil
}

// exactTwoSidedBinomialP computes 2 * sum_{i=0..k} C(n, i) * 0.5^n safely via log-gamma.
func exactTwoSidedBinomialP(n, k int) float64 {
	if 2*k == n {
		return 1.0
	}
	logHalfN := float64(n) * math.Log(0.5)
	logFactN, _ := math.Lgamma(float64(n + 1))
	sum := 0.0
	for i := 0; i <= k; i++ {
		logFactI, _ := math.Lgamma(float64(i + 1))
		logFactNI, _ := math.Lgamma(float64(n - i + 1))
		logProb := logFactN - logFactI - logFactNI + logHalfN
		sum += math.Exp(logProb)
	}
	p := 2.0 * sum
	if p > 1.0 {
		return 1.0
	}
	return p
}
