package test

import (
	"testing"

	"github.com/alexandrmotologa/promptevolve/pkg/stats"
)

func TestMcNemarExactBinomialSignificant(t *testing.T) {
	// 18 gains (n01=18), 1 regression (n10=1) -> discordant = 19 < 25 -> exact binomial
	base := make([]bool, 40)
	cand := make([]bool, 40)
	for i := 0; i < 15; i++ {
		base[i] = true
		cand[i] = true
	}
	base[15] = true
	cand[15] = false // n10 = 1
	for i := 16; i < 34; i++ {
		base[i] = false
		cand[i] = true // n01 = 18
	}

	res, err := stats.ComputeMcNemar(base, cand, 0.01)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Method != "exact-binomial" {
		t.Fatalf("expected exact-binomial, got %s", res.Method)
	}
	if res.N01 != 18 || res.N10 != 1 {
		t.Fatalf("unexpected counts n01=%d n10=%d", res.N01, res.N10)
	}
	if !res.Significant || res.PValue >= 0.01 {
		t.Fatalf("expected p < 0.01 and significant=true, got p=%.6f", res.PValue)
	}
}

func TestMcNemarChiSquaredAndOverfitRejection(t *testing.T) {
	// Large discordant sample: n01=24, n10=4 -> chi2 = (20-1)^2 / 28 = 12.89 -> p < 0.001
	base := make([]bool, 60)
	cand := make([]bool, 60)
	for i := 0; i < 20; i++ {
		base[i] = true
		cand[i] = true
	}
	for i := 20; i < 24; i++ {
		base[i] = true
		cand[i] = false // n10 = 4
	}
	for i := 24; i < 48; i++ {
		base[i] = false
		cand[i] = true // n01 = 24
	}
	res, err := stats.ComputeMcNemar(base, cand, 0.01)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Method != "continuity-corrected-chi2" {
		t.Fatalf("expected continuity-corrected-chi2, got %s", res.Method)
	}
	if !res.Significant || res.PValue >= 0.01 {
		t.Fatalf("expected significant p < 0.01, got p=%.6f", res.PValue)
	}

	// Noise case: n01=5, n10=4 -> must reject promotion
	noiseBase := []bool{true, true, true, true, false, false, false, false, false, true}
	noiseCand := []bool{false, false, false, false, true, true, true, true, true, true}
	noiseRes, err := stats.ComputeMcNemar(noiseBase, noiseCand, 0.01)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if noiseRes.Significant {
		t.Fatalf("expected noise case to be rejected, got p=%.6f", noiseRes.PValue)
	}
}

func TestPairedBootstrapCI(t *testing.T) {
	base := make([]bool, 40)
	cand := make([]bool, 40)
	for i := 0; i < 12; i++ {
		base[i] = true
		cand[i] = true
	}
	for i := 12; i < 32; i++ {
		cand[i] = true // +50% delta
	}
	bs, err := stats.PairedBootstrapCI(base, cand, 2000, 0.99, 42)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if bs.CILower <= 0 || bs.CIUpper <= bs.CILower {
		t.Fatalf("unexpected CI bounds: [%.4f, %.4f]", bs.CILower, bs.CIUpper)
	}
}
