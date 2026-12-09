package evolve

import (
	"crypto/sha256"
	"encoding/hex"
	"math/rand"
	"sort"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
)

// Individual pairs a PromptCandidate with its train and validation evaluation reports.
type Individual struct {
	Candidate   evaluator.PromptCandidate `json:"candidate"`
	TrainReport evaluator.EvalReport      `json:"train_report"`
	ValReport   evaluator.EvalReport      `json:"val_report"`
}

// PrimaryReport returns ValReport when populated, falling back to TrainReport.
func (ind Individual) PrimaryReport() evaluator.EvalReport {
	if ind.ValReport.Total > 0 {
		return ind.ValReport
	}
	return ind.TrainReport
}

// PromptDigest computes a normalized SHA-256 hash of the rendered prompt for deduplication.
func PromptDigest(cand evaluator.PromptCandidate) string {
	norm := strings.Join(strings.Fields(strings.ToLower(cand.Render())), " ")
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:8])
}

// RankPopulation sorts individuals descending by primary fitness, then accuracy, then fewer tokens.
func RankPopulation(pop []Individual) []Individual {
	ranked := make([]Individual, len(pop))
	copy(ranked, pop)
	sort.SliceStable(ranked, func(i, j int) bool {
		ri := ranked[i].PrimaryReport()
		rj := ranked[j].PrimaryReport()
		if ri.Fitness != rj.Fitness {
			return ri.Fitness > rj.Fitness
		}
		if ri.Accuracy != rj.Accuracy {
			return ri.Accuracy > rj.Accuracy
		}
		return ri.PromptTokens < rj.PromptTokens
	})
	return ranked
}

// SelectElites returns unique top-performing individuals up to ceil(len * ratio).
func SelectElites(pop []Individual, eliteRatio float64) []Individual {
	if len(pop) == 0 {
		return nil
	}
	if eliteRatio <= 0 || eliteRatio > 1 {
		eliteRatio = 0.25
	}
	k := int(float64(len(pop))*eliteRatio + 0.999)
	if k < 1 {
		k = 1
	}
	ranked := RankPopulation(pop)
	seen := make(map[string]struct{}, k)
	var elites []Individual
	for _, ind := range ranked {
		dig := PromptDigest(ind.Candidate)
		if _, ok := seen[dig]; ok {
			continue
		}
		seen[dig] = struct{}{}
		elites = append(elites, ind)
		if len(elites) >= k {
			break
		}
	}
	return elites
}

// TournamentSelect picks the fittest candidate out of k random draws.
func TournamentSelect(pop []Individual, rng *rand.Rand, k int) Individual {
	if k <= 0 || k > len(pop) {
		k = len(pop)
	}
	best := pop[rng.Intn(len(pop))]
	for i := 1; i < k; i++ {
		cand := pop[rng.Intn(len(pop))]
		if cand.PrimaryReport().Fitness > best.PrimaryReport().Fitness {
			best = cand
		}
	}
	return best
}

// ParetoFrontier computes non-dominated individuals maximizing accuracy and minimizing tokens.
func ParetoFrontier(pop []Individual) []Individual {
	var frontier []Individual
	for i, a := range pop {
		ra := a.PrimaryReport()
		dominated := false
		for j, b := range pop {
			if i == j {
				continue
			}
			rb := b.PrimaryReport()
			betterOrEqAcc := rb.Accuracy >= ra.Accuracy
			betterOrEqTok := rb.PromptTokens <= ra.PromptTokens
			strictlyBetter := rb.Accuracy > ra.Accuracy || rb.PromptTokens < ra.PromptTokens
			if betterOrEqAcc && betterOrEqTok && strictlyBetter {
				dominated = true
				break
			}
		}
		if !dominated {
			frontier = append(frontier, a)
		}
	}
	return RankPopulation(frontier)
}

// SelectByStrategy chooses the winning Individual according to "balanced", "max-accuracy", or "min-cost".
func SelectByStrategy(pop []Individual, strategy string) Individual {
	if len(pop) == 0 {
		return Individual{}
	}
	switch strings.ToLower(strings.TrimSpace(strategy)) {
	case "max-accuracy":
		cp := make([]Individual, len(pop))
		copy(cp, pop)
		sort.SliceStable(cp, func(i, j int) bool {
			ri := cp[i].PrimaryReport()
			rj := cp[j].PrimaryReport()
			if ri.Accuracy != rj.Accuracy {
				return ri.Accuracy > rj.Accuracy
			}
			return ri.PromptTokens < rj.PromptTokens
		})
		return cp[0]

	case "min-cost":
		frontier := ParetoFrontier(pop)
		if len(frontier) == 0 {
			frontier = RankPopulation(pop)
		}
		maxAcc := 0.0
		for _, ind := range frontier {
			if a := ind.PrimaryReport().Accuracy; a > maxAcc {
				maxAcc = a
			}
		}
		// Pick the smallest-token Pareto candidate within 2 percentage points of peak accuracy.
		var best Individual
		bestTok := int(^uint(0) >> 1)
		for _, ind := range frontier {
			rep := ind.PrimaryReport()
			if rep.Accuracy >= maxAcc-0.02 && rep.PromptTokens < bestTok {
				bestTok = rep.PromptTokens
				best = ind
			}
		}
		if best.Candidate.ID != "" {
			return best
		}
		return frontier[0]

	default: // "balanced"
		return RankPopulation(pop)[0]
	}
}
