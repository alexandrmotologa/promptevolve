package evolve

import (
	"context"
	"fmt"
	"math/rand"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
)

// EngineConfig controls the evolutionary prompt compilation sweep.
type EngineConfig struct {
	Generations    int
	PopulationSize int
	EliteRatio     float64
	FewShotK       int
	Alpha          float64 // McNemar significance threshold (default 0.01)
	PruneFinal     bool
	PruneTolerance float64
	Seed           int64
	OptimizerModel string
	TrainRatio     float64
	ValRatio       float64
	HoldoutRatio   float64
}

// GenerationSummary records population-level telemetry for one generation.
type GenerationSummary struct {
	Generation   int          `json:"generation"`
	BestID       string       `json:"best_id"`
	BestFitness  float64      `json:"best_fitness"`
	BestAccuracy float64      `json:"best_accuracy"`
	BestTokens   int          `json:"best_tokens"`
	MeanFitness  float64      `json:"mean_fitness"`
	MeanAccuracy float64      `json:"mean_accuracy"`
	MeanTokens   float64      `json:"mean_tokens"`
	ParetoIDs    []string     `json:"pareto_ids"`
	Individuals  []Individual `json:"individuals"`
	ElapsedMs    int64        `json:"elapsed_ms"`
}

// Event carries real-time updates during optimization for CLI output and cockpit SSE streaming.
type Event struct {
	Type       string             `json:"type"` // "start", "baseline", "candidate", "generation", "prune", "stats", "complete"
	Generation int                `json:"generation,omitempty"`
	Message    string             `json:"message"`
	Candidate  *Individual        `json:"candidate,omitempty"`
	Summary    *GenerationSummary `json:"summary,omitempty"`
	Timestamp  time.Time          `json:"timestamp"`
}

// EvolutionResult contains the complete lineage, winning candidate, and holdout statistical proof.
type EvolutionResult struct {
	RunID           string                  `json:"run_id"`
	StartedAt       time.Time               `json:"started_at"`
	CompletedAt     time.Time               `json:"completed_at"`
	DurationMs      int64                   `json:"duration_ms"`
	DatasetTotal    int                     `json:"dataset_total"`
	TrainCount      int                     `json:"train_count"`
	ValCount        int                     `json:"val_count"`
	HoldoutCount    int                     `json:"holdout_count"`
	Baseline        Individual              `json:"baseline"`
	Best            Individual              `json:"best"`
	BaselineHoldout evaluator.EvalReport    `json:"baseline_holdout"`
	BestHoldout     evaluator.EvalReport    `json:"best_holdout"`
	McNemar         stats.McNemarResult     `json:"mcnemar"`
	Bootstrap       stats.BootstrapResult   `json:"bootstrap"`
	Generations     []GenerationSummary     `json:"generations"`
	AllIndividuals  []Individual            `json:"all_individuals"`
	ParetoIDs       []string                `json:"pareto_ids"`
	Prune           *PruneResult            `json:"prune,omitempty"`
	Usage           llm.UsageSnapshot       `json:"usage"`
	TokenDeltaPct   float64                 `json:"token_delta_pct"`
	AccuracyDelta   float64                 `json:"accuracy_delta"`
}

// Engine orchestrates evaluation, mutation, few-shot bootstrapping, pruning, and McNemar gating.
type Engine struct {
	runner       *evaluator.Runner
	mutator      *Mutator
	bootstrapper *bootstrapper.Synthesizer
	tracker      *llm.UsageTracker
	targetModel  string
	cfg          EngineConfig
	onEvent      func(Event)
}

// NewEngine constructs an evolutionary optimization Engine.
func NewEngine(
	runner *evaluator.Runner,
	mutator *Mutator,
	bs *bootstrapper.Synthesizer,
	tracker *llm.UsageTracker,
	targetModel string,
	cfg EngineConfig,
	onEvent func(Event),
) *Engine {
	if cfg.Generations <= 0 {
		cfg.Generations = 4
	}
	if cfg.PopulationSize < 2 {
		cfg.PopulationSize = 6
	}
	if cfg.EliteRatio <= 0 || cfg.EliteRatio > 0.8 {
		cfg.EliteRatio = 0.25
	}
	if cfg.FewShotK <= 0 {
		cfg.FewShotK = 3
	}
	if cfg.Alpha <= 0 || cfg.Alpha >= 1 {
		cfg.Alpha = 0.01
	}
	if cfg.Seed == 0 {
		cfg.Seed = 42
	}
	return &Engine{
		runner:       runner,
		mutator:      mutator,
		bootstrapper: bs,
		tracker:      tracker,
		targetModel:  targetModel,
		cfg:          cfg,
		onEvent:      onEvent,
	}
}

func (e *Engine) emit(ev Event) {
	if e.onEvent == nil {
		return
	}
	ev.Timestamp = time.Now().UTC()
	e.onEvent(ev)
}

// Run executes the complete evolutionary optimization loop and holdout statistical validation.
func (e *Engine) Run(ctx context.Context, baselinePrompt string, dataset []evaluator.Example) (EvolutionResult, error) {
	started := time.Now().UTC()
	runID := fmt.Sprintf("run-%d", started.Unix())

	train, val, holdout := evaluator.SplitDataset(
		dataset, e.cfg.TrainRatio, e.cfg.ValRatio, e.cfg.HoldoutRatio, e.cfg.Seed,
	)
	e.emit(Event{
		Type:    "start",
		Message: fmt.Sprintf("Split %d examples into train=%d, val=%d, holdout=%d", len(dataset), len(train), len(val), len(holdout)),
	})

	baseCand := evaluator.PromptCandidate{
		ID:           "gen0-base",
		Generation:   0,
		MutationOp:   "baseline",
		SystemPrompt: baselinePrompt,
	}
	baseTrain := e.runner.Evaluate(ctx, "train", baseCand, train)
	baseVal := e.runner.Evaluate(ctx, "val", baseCand, val)
	baseInd := Individual{Candidate: baseCand, TrainReport: baseTrain, ValReport: baseVal}

	e.emit(Event{
		Type:       "baseline",
		Generation: 0,
		Message:    fmt.Sprintf("Baseline: val_acc=%.1f%% fitness=%.4f tokens=%d", baseVal.Accuracy*100, baseVal.Fitness, baseCand.TokenCount()),
		Candidate:  &baseInd,
	})

	allIndividuals := []Individual{baseInd}
	seenPrompts := map[string]struct{}{PromptDigest(baseCand): {}}
	rng := rand.New(rand.NewSource(e.cfg.Seed))

	// Bootstrap generation 0 variants up to PopulationSize so generation 1 starts diverse.
	pop := []Individual{baseInd}
	gen0Start := time.Now()
	initOps := []string{"clarification", "constraint", "persona", "fewshot"}
	for idx := 1; idx < e.cfg.PopulationSize; idx++ {
		if ctx.Err() != nil {
			break
		}
		op := initOps[(idx-1)%len(initOps)]
		child, ok := e.spawnVariant(ctx, 0, idx, op, baseInd, baseInd, train, seenPrompts)
		if !ok {
			continue
		}
		ind := e.evalIndividual(ctx, child, train, val)
		pop = append(pop, ind)
		allIndividuals = append(allIndividuals, ind)
		e.emit(Event{
			Type:       "candidate",
			Generation: 0,
			Message:    fmt.Sprintf("Evaluated %s (%s): val_acc=%.1f%% tokens=%d", child.ID, child.MutationOp, ind.ValReport.Accuracy*100, child.TokenCount()),
			Candidate:  &ind,
		})
	}

	var genSummaries []GenerationSummary
	gen0Sum := summarizeGeneration(0, pop, time.Since(gen0Start).Milliseconds())
	genSummaries = append(genSummaries, gen0Sum)
	e.emit(Event{
		Type:       "generation",
		Generation: 0,
		Message:    fmt.Sprintf("Generation 0 complete: best=%s acc=%.1f%%", gen0Sum.BestID, gen0Sum.BestAccuracy*100),
		Summary:    &gen0Sum,
	})

	ops := []string{"clarification", "constraint", "fewshot", "crossover", "persona"}
	for g := 1; g <= e.cfg.Generations; g++ {
		if ctx.Err() != nil {
			break
		}
		gStart := time.Now()
		elites := SelectElites(pop, e.cfg.EliteRatio)
		nextPop := make([]Individual, 0, e.cfg.PopulationSize)
		nextPop = append(nextPop, elites...)

		attempts := 0
		maxAttempts := e.cfg.PopulationSize * 3
		childSeq := 0
		for len(nextPop) < e.cfg.PopulationSize && attempts < maxAttempts {
			if ctx.Err() != nil {
				break
			}
			attempts++
			parentA := TournamentSelect(pop, rng, 3)
			parentB := TournamentSelect(pop, rng, 3)
			op := ops[(attempts-1)%len(ops)]

			childSeq++
			child, ok := e.spawnVariant(ctx, g, childSeq, op, parentA, parentB, train, seenPrompts)
			if !ok {
				continue
			}
			ind := e.evalIndividual(ctx, child, train, val)
			nextPop = append(nextPop, ind)
			allIndividuals = append(allIndividuals, ind)
			e.emit(Event{
				Type:       "candidate",
				Generation: g,
				Message:    fmt.Sprintf("Gen %d %s (%s): val_acc=%.1f%% tokens=%d", g, child.ID, child.MutationOp, ind.ValReport.Accuracy*100, child.TokenCount()),
				Candidate:  &ind,
			})
		}

		if len(nextPop) > 0 {
			pop = nextPop
		}
		sum := summarizeGeneration(g, pop, time.Since(gStart).Milliseconds())
		genSummaries = append(genSummaries, sum)
		e.emit(Event{
			Type:       "generation",
			Generation: g,
			Message:    fmt.Sprintf("Generation %d complete: best=%s acc=%.1f%% tokens=%d", g, sum.BestID, sum.BestAccuracy*100, sum.BestTokens),
			Summary:    &sum,
		})
	}

	rankedAll := RankPopulation(allIndividuals)
	bestInd := rankedAll[0]

	var pruneRes *PruneResult
	if e.cfg.PruneFinal && ctx.Err() == nil {
		pr, err := PruneCandidate(ctx, bestInd.Candidate, val, e.runner, e.cfg.PruneTolerance)
		if err == nil && pr.PrunedTokens < pr.OriginalTokens && len(pr.RemovedClauses) > 0 {
			prunedCand := pr.Pruned
			prunedCand.ID = bestInd.Candidate.ID + "-pruned"
			prunedCand.ParentIDs = []string{bestInd.Candidate.ID}
			prunedCand.MutationOp = "prune"
			prunedCand.Generation = bestInd.Candidate.Generation
			pr.Pruned = prunedCand
			prunedInd := e.evalIndividual(ctx, prunedCand, train, val)
			if prunedInd.ValReport.Fitness >= bestInd.ValReport.Fitness {
				bestInd = prunedInd
				allIndividuals = append(allIndividuals, prunedInd)
				pruneRes = &pr
				e.emit(Event{
					Type:    "prune",
					Message: fmt.Sprintf("Ablation pruning removed %d clauses (%d -> %d tokens)", len(pr.RemovedClauses), pr.OriginalTokens, pr.PrunedTokens),
				})
			}
		}
	}

	// Untouched holdout verification for McNemar's test and paired bootstrap CI.
	baseHoldout := e.runner.Evaluate(ctx, "holdout", baseCand, holdout)
	bestHoldout := e.runner.Evaluate(ctx, "holdout", bestInd.Candidate, holdout)

	mc, err := stats.ComputeMcNemar(baseHoldout.PassVector, bestHoldout.PassVector, e.cfg.Alpha)
	if err != nil {
		return EvolutionResult{}, fmt.Errorf("mcnemar evaluation: %w", err)
	}
	bs, err := stats.PairedBootstrapCI(baseHoldout.PassVector, bestHoldout.PassVector, 2000, 1.0-e.cfg.Alpha, e.cfg.Seed)
	if err != nil {
		return EvolutionResult{}, fmt.Errorf("bootstrap ci evaluation: %w", err)
	}

	e.emit(Event{
		Type:    "stats",
		Message: fmt.Sprintf("Holdout McNemar: p=%.6f (alpha=%.2f, significant=%v, delta=%.1f%%)", mc.PValue, mc.Alpha, mc.Significant, mc.DeltaAcc*100),
	})

	pareto := ParetoFrontier(allIndividuals)
	paretoIDs := make([]string, 0, len(pareto))
	for _, p := range pareto {
		paretoIDs = append(paretoIDs, p.Candidate.ID)
	}

	tokDeltaPct := 0.0
	if baseCand.TokenCount() > 0 {
		tokDeltaPct = (float64(bestInd.Candidate.TokenCount()-baseCand.TokenCount()) / float64(baseCand.TokenCount())) * 100.0
	}

	completed := time.Now().UTC()
	var usage llm.UsageSnapshot
	if e.tracker != nil {
		usage = e.tracker.Snapshot(e.targetModel)
	}

	result := EvolutionResult{
		RunID:           runID,
		StartedAt:       started,
		CompletedAt:     completed,
		DurationMs:      completed.Sub(started).Milliseconds(),
		DatasetTotal:    len(dataset),
		TrainCount:      len(train),
		ValCount:        len(val),
		HoldoutCount:    len(holdout),
		Baseline:        baseInd,
		Best:            bestInd,
		BaselineHoldout: baseHoldout,
		BestHoldout:     bestHoldout,
		McNemar:         mc,
		Bootstrap:       bs,
		Generations:     genSummaries,
		AllIndividuals:  allIndividuals,
		ParetoIDs:       paretoIDs,
		Prune:           pruneRes,
		Usage:           usage,
		TokenDeltaPct:   tokDeltaPct,
		AccuracyDelta:   mc.DeltaAcc,
	}

	e.emit(Event{
		Type:    "complete",
		Message: fmt.Sprintf("Optimization finished in %dms. Winner=%s", result.DurationMs, bestInd.Candidate.ID),
	})
	return result, nil
}

func (e *Engine) evalIndividual(ctx context.Context, cand evaluator.PromptCandidate, train, val []evaluator.Example) Individual {
	tr := e.runner.Evaluate(ctx, "train", cand, train)
	vr := e.runner.Evaluate(ctx, "val", cand, val)
	return Individual{Candidate: cand, TrainReport: tr, ValReport: vr}
}

func (e *Engine) spawnVariant(
	ctx context.Context,
	gen int,
	seq int,
	op string,
	parentA, parentB Individual,
	train []evaluator.Example,
	seen map[string]struct{},
) (evaluator.PromptCandidate, bool) {
	failures := bootstrapper.CollectFailures(train, parentA.TrainReport)

	var cand evaluator.PromptCandidate
	var err error
	switch op {
	case "clarification":
		cand, err = e.mutator.MutateClarification(ctx, parentA.Candidate, failures)
	case "constraint":
		cand, err = e.mutator.MutateConstraint(ctx, parentA.Candidate, failures)
	case "persona":
		cand, err = e.mutator.MutatePersona(ctx, parentA.Candidate, failures)
	case "crossover":
		cand, err = e.mutator.Crossover(ctx, parentA.Candidate, parentB.Candidate)
	case "fewshot":
		if e.bootstrapper == nil || len(failures) == 0 {
			cand, err = e.mutator.MutateClarification(ctx, parentA.Candidate, failures)
		} else {
			shots, bErr := e.bootstrapper.Bootstrap(ctx, parentA.Candidate.SystemPrompt, failures, e.cfg.FewShotK)
			if bErr != nil || len(shots) == 0 {
				cand, err = e.mutator.MutateConstraint(ctx, parentA.Candidate, failures)
			} else {
				cand = evaluator.PromptCandidate{
					ParentIDs:    []string{parentA.Candidate.ID},
					MutationOp:   "fewshot",
					SystemPrompt: parentA.Candidate.SystemPrompt,
					FewShots:     mergeFewShots(parentA.Candidate.FewShots, shots, e.cfg.FewShotK),
				}
			}
		}
	default:
		cand, err = e.mutator.MutateClarification(ctx, parentA.Candidate, failures)
	}
	if err != nil {
		return evaluator.PromptCandidate{}, false
	}

	cand.Generation = gen
	cand.ID = fmt.Sprintf("gen%d-%s-%d", gen, cand.MutationOp, seq)
	dig := PromptDigest(cand)
	if _, exists := seen[dig]; exists {
		return evaluator.PromptCandidate{}, false
	}
	seen[dig] = struct{}{}
	return cand, true
}

func summarizeGeneration(gen int, pop []Individual, elapsedMs int64) GenerationSummary {
	ranked := RankPopulation(pop)
	pareto := ParetoFrontier(pop)
	pIDs := make([]string, 0, len(pareto))
	for _, p := range pareto {
		pIDs = append(pIDs, p.Candidate.ID)
	}

	var sumFit, sumAcc, sumTok float64
	for _, ind := range pop {
		rep := ind.PrimaryReport()
		sumFit += rep.Fitness
		sumAcc += rep.Accuracy
		sumTok += float64(rep.PromptTokens)
	}
	n := float64(len(pop))
	if n == 0 {
		n = 1
	}

	bestRep := ranked[0].PrimaryReport()
	return GenerationSummary{
		Generation:   gen,
		BestID:       ranked[0].Candidate.ID,
		BestFitness:  bestRep.Fitness,
		BestAccuracy: bestRep.Accuracy,
		BestTokens:   bestRep.PromptTokens,
		MeanFitness:  sumFit / n,
		MeanAccuracy: sumAcc / n,
		MeanTokens:   sumTok / n,
		ParetoIDs:    pIDs,
		Individuals:  pop,
		ElapsedMs:    elapsedMs,
	}
}
