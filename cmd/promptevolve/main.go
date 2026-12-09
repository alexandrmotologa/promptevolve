package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/cache"
	"github.com/alexandrmotologa/promptevolve/pkg/cockpit"
	"github.com/alexandrmotologa/promptevolve/pkg/config"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
	"github.com/alexandrmotologa/promptevolve/pkg/store"
)

const appVersion = "1.1.0"

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	cmd := strings.ToLower(os.Args[1])
	var err error
	switch cmd {
	case "init":
		err = runInit(os.Args[2:])
	case "optimize":
		err = runOptimize(ctx, os.Args[2:])
	case "evaluate":
		err = runEvaluate(ctx, os.Args[2:])
	case "prune":
		err = runPrune(ctx, os.Args[2:])
	case "stats":
		err = runStats(ctx, os.Args[2:])
	case "matrix":
		err = runMatrix(ctx, os.Args[2:])
	case "drift":
		err = runDrift(ctx, os.Args[2:])
	case "synth-data":
		err = runSynthData(ctx, os.Args[2:])
	case "report":
		err = runReport(os.Args[2:])
	case "cockpit":
		err = runCockpit(ctx, os.Args[2:])
	case "export-demo":
		err = runExportDemo(os.Args[2:])
	case "version", "--version", "-v":
		fmt.Printf("promptevolve v%s (%s %s/%s)\n", appVersion, runtime.Version(), runtime.GOOS, runtime.GOARCH)
		return
	case "help", "--help", "-h":
		printUsage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n\n", cmd)
		printUsage()
		os.Exit(1)
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Print(`promptevolve - Autonomous Evolutionary Prompt Compiler

Usage:
  promptevolve <command> [flags]

Commands:
  init        Scaffold promptevolve.yaml, starter prompt, dataset, invariants, and CI workflow
  optimize    Run evolutionary optimization, few-shot bootstrapping, pruning, and McNemar gating
  evaluate    Evaluate a single prompt file against a JSONL dataset
  prune       Ablate redundant clauses from a prompt within an accuracy tolerance
  stats       Compare baseline vs candidate prompts using McNemar's test and bootstrap CI
  matrix      Benchmark baseline vs candidate across multiple providers and models
  drift       Detect statistically significant regression of a deployed prompt vs a baseline run
  synth-data  Generate schema-verified, MinHash-deduplicated adversarial JSONL test cases
  report      Export a standalone HTML report or GitHub Step Summary from a run JSON
  cockpit     Start the embedded web cockpit (live launcher, playground, multi-run switcher)
  export-demo Export self-contained static web demo bundle (HTML/JS/CSS + WASM + run JSONs)
  version     Print version information
`)
}

type providerFlags struct {
	provider   string
	baseURL    string
	apiKey     string
	model      string
	rateLimit  float64
	timeoutSec int
	cachePath  string
}

func registerProviderFlags(fs *flag.FlagSet, pf *providerFlags, defaults config.Config) {
	fs.StringVar(&pf.provider, "provider", defaults.Provider, "LLM provider (openai, anthropic, gemini, groq, openrouter, ollama, custom)")
	fs.StringVar(&pf.baseURL, "base-url", defaults.BaseURL, "Custom base URL for OpenAI-compatible or local endpoints")
	fs.StringVar(&pf.apiKey, "api-key", "", "API key (defaults to provider environment variable)")
	fs.StringVar(&pf.model, "model", defaults.Model, "Target model identifier")
	fs.Float64Var(&pf.rateLimit, "rate-limit", defaults.RateLimit, "Max requests per second (0 = unlimited)")
	fs.IntVar(&pf.timeoutSec, "timeout", defaults.TimeoutSec, "Per-request HTTP timeout in seconds")
	fs.StringVar(&pf.cachePath, "cache-path", defaults.CachePath, "SHA-256 completion cache file (empty disables disk cache)")
}

func loadConfigDefaults(args []string) (config.Config, error) {
	cfgPath := ""
	for i := 0; i < len(args); i++ {
		if args[i] == "--config" && i+1 < len(args) {
			cfgPath = args[i+1]
			break
		}
		if strings.HasPrefix(args[i], "--config=") {
			cfgPath = strings.TrimPrefix(args[i], "--config=")
			break
		}
	}
	if cfgPath != "" {
		return config.Load(cfgPath)
	}
	if _, err := os.Stat("promptevolve.yaml"); err == nil {
		return config.Load("promptevolve.yaml")
	}
	return config.Default(), nil
}

func buildProviderAndMetric(pf providerFlags, metricKind, schemaPath, regexPat string, threshold float64) (llm.Provider, evaluator.Metric, *llm.UsageTracker, error) {
	var cacheStore *cache.Store
	if pf.cachePath != "" {
		cs, err := cache.New(10000, pf.cachePath)
		if err != nil {
			return nil, nil, nil, err
		}
		cacheStore = cs
	} else {
		cs, _ := cache.New(2000, "")
		cacheStore = cs
	}
	tracker := &llm.UsageTracker{}
	prov, err := llm.NewProvider(llm.ProviderConfig{
		Kind:       pf.provider,
		BaseURL:    pf.baseURL,
		APIKey:     pf.apiKey,
		Model:      pf.model,
		RateLimit:  pf.rateLimit,
		MaxRetries: 3,
		TimeoutSec: pf.timeoutSec,
	}, cacheStore, tracker)
	if err != nil {
		return nil, nil, nil, err
	}
	metric, err := evaluator.NewMetric(evaluator.MetricConfig{
		Kind:       metricKind,
		SchemaPath: schemaPath,
		Regex:      regexPat,
		Threshold:  threshold,
		Judge:      prov,
		JudgeModel: pf.model,
	})
	if err != nil {
		return nil, nil, nil, err
	}
	return prov, metric, tracker, nil
}

func runInit(args []string) error {
	fs := flag.NewFlagSet("init", flag.ExitOnError)
	var (
		dir   string
		force bool
	)
	fs.StringVar(&dir, "dir", ".", "Target directory to scaffold project files")
	fs.BoolVar(&force, "force", false, "Overwrite existing files if present")
	if err := fs.Parse(args); err != nil {
		return err
	}
	created, err := config.WriteStarterProject(dir, force)
	if err != nil {
		return err
	}
	if len(created) == 0 {
		fmt.Println("All starter files already exist (use --force to overwrite).")
		return nil
	}
	fmt.Printf("Created %d files in %s:\n", len(created), dir)
	for _, f := range created {
		fmt.Printf("  - %s\n", f)
	}
	return nil
}

func runOptimize(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}

	fs := flag.NewFlagSet("optimize", flag.ExitOnError)
	var (
		configFile     string
		promptPath     string
		datasetPath    string
		invariantsPath string
		metricKind     string
		schemaPath     string
		regexPat       string
		threshold      float64
		optModel       string
		generations    int
		population     int
		eliteRatio     float64
		fewShotK       int
		lambda         float64
		tokenBudget    int
		alpha          float64
		workers        int
		temperature    float64
		jsonMode       bool
		earlyStop      bool
		pruneFinal     bool
		pruneTol       float64
		maxP95Ms       float64
		maxCostUSD     float64
		matrixSpec     string
		dbPath         string
		outPrompt      string
		launchCockpit  bool
		port           int
		openPR         bool
		repo           string
		baseBranch     string
		dryRun         bool
		requireGate    bool
		seed           int64
		strategy       string
		memReport      bool
		pf             providerFlags
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml configuration file")
	fs.StringVar(&promptPath, "prompt", defaults.Prompt, "Path to baseline system prompt file (required)")
	fs.StringVar(&datasetPath, "dataset", defaults.Dataset, "Path to JSONL validation dataset (required)")
	fs.StringVar(&invariantsPath, "invariants", defaults.Invariants, "Optional JSONL safety/invariant assertions (must pass 100%)")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Evaluation metric (exact, regex, json-schema, semantic, llm-judge, composite:<spec>)")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", defaults.Regex, "Regex pattern (for regex metric)")
	fs.Float64Var(&threshold, "threshold", defaults.Threshold, "Pass threshold for semantic, llm-judge, or composite metrics")
	fs.StringVar(&optModel, "optimizer-model", defaults.OptimizerModel, "Model for mutation and few-shot synthesis (defaults to --model)")
	fs.IntVar(&generations, "generations", defaults.Generations, "Number of evolutionary generations")
	fs.IntVar(&population, "population", defaults.Population, "Population size per generation")
	fs.Float64Var(&eliteRatio, "elite-ratio", defaults.EliteRatio, "Fraction of top elites preserved each generation")
	fs.IntVar(&fewShotK, "few-shot-k", defaults.FewShotK, "Maximum few-shot demonstrations bootstrapped per candidate")
	fs.Float64Var(&lambda, "lambda", defaults.Lambda, "Token length penalty weight")
	fs.IntVar(&tokenBudget, "token-budget", defaults.TokenBudget, "Reference token budget for fitness normalization")
	fs.Float64Var(&alpha, "alpha", defaults.Alpha, "McNemar statistical significance threshold")
	fs.IntVar(&workers, "workers", defaults.Workers, "Concurrent evaluation workers")
	fs.Float64Var(&temperature, "temperature", defaults.Temperature, "Target inference sampling temperature")
	fs.BoolVar(&jsonMode, "json-mode", defaults.JSONMode, "Request JSON output mode from provider")
	fs.BoolVar(&earlyStop, "early-stop", defaults.EarlyStop, "Enable two-stage Wilson early-futility pruning")
	fs.BoolVar(&pruneFinal, "prune", defaults.Prune, "Run ablation pruning on the winning candidate")
	fs.Float64Var(&pruneTol, "prune-tolerance", defaults.PruneTolerance, "Allowed validation accuracy drop during pruning")
	fs.Float64Var(&maxP95Ms, "max-p95-ms", defaults.MaxP95Ms, "Optional holdout P95 latency SLA limit in ms (0 = disabled)")
	fs.Float64Var(&maxCostUSD, "max-cost-usd", defaults.MaxCostUSD, "Optional sweep cost budget SLA limit in USD (0 = disabled)")
	fs.StringVar(&matrixSpec, "matrix", "", "Optional comma-separated provider:model list for cross-model evaluation")
	fs.StringVar(&dbPath, "db", defaults.DBPath, "Path to write run JSON snapshot")
	fs.StringVar(&outPrompt, "out", defaults.OutPath, "Output path for compiled .prompt.yaml artifact")
	fs.BoolVar(&launchCockpit, "cockpit", false, "Serve live web cockpit during optimization")
	fs.IntVar(&port, "port", defaults.Port, "Embedded web cockpit port")
	fs.BoolVar(&openPR, "github-pr", defaults.GitHub.Enabled, "Create git branch, commit artifact, and open GitHub Pull Request")
	fs.StringVar(&repo, "repo", defaults.GitHub.Repo, "GitHub repository in owner/repo format")
	fs.StringVar(&baseBranch, "base-branch", defaults.GitHub.BaseBranch, "Base branch for GitHub PR (defaults to current branch)")
	fs.BoolVar(&dryRun, "dry-run", false, "Preview GitHub PR payload and artifact without pushing")
	fs.BoolVar(&requireGate, "require-gate", defaults.GitHub.RequireGate, "Require McNemar p < alpha and SLA gate before opening PR")
	fs.Int64Var(&seed, "seed", defaults.Seed, "Random seed for deterministic splits and bootstrap")
	fs.StringVar(&strategy, "strategy", defaults.Strategy, "Pareto winner selection strategy (balanced, max-accuracy, min-cost)")
	fs.BoolVar(&memReport, "mem-report", false, "Print Go memory footprint statistics at completion")
	registerProviderFlags(fs, &pf, defaults)
	if err := fs.Parse(args); err != nil {
		return err
	}

	if promptPath == "" || datasetPath == "" {
		return fmt.Errorf("--prompt and --dataset are required (or configure in promptevolve.yaml)")
	}
	baseBytes, err := os.ReadFile(promptPath)
	if err != nil {
		return fmt.Errorf("read baseline prompt: %w", err)
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
	}
	var invariants []evaluator.Example
	if invariantsPath != "" {
		invariants, err = evaluator.LoadJSONL(invariantsPath)
		if err != nil {
			return fmt.Errorf("load invariants: %w", err)
		}
	}

	prov, metric, tracker, err := buildProviderAndMetric(pf, metricKind, schemaPath, regexPat, threshold)
	if err != nil {
		return err
	}
	if optModel == "" {
		optModel = prov.DefaultModel()
	}

	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers:     workers,
		Model:       prov.DefaultModel(),
		Temperature: temperature,
		JSONMode:    jsonMode,
		Lambda:      lambda,
		TokenBudget: tokenBudget,
		KeepResults: true,
	})
	mutator := &evolve.Mutator{Optimizer: prov, Model: optModel}
	bs := &bootstrapper.Synthesizer{Teacher: prov, Model: optModel, Metric: metric}

	hub := store.NewLiveHub()
	hub.SetRunning(true, "optimizing")
	var srv *cockpit.Server
	if launchCockpit {
		srv = cockpit.NewServerWithRunsDir(hub, port, filepath.Dir(dbPath))
		go func() {
			if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
				fmt.Fprintf(os.Stderr, "cockpit server error: %v\n", err)
			}
		}()
		fmt.Printf("Cockpit streaming at http://localhost:%d\n", port)
	}

	engine := evolve.NewEngine(runner, mutator, bs, tracker, prov.DefaultModel(), evolve.EngineConfig{
		Generations:    generations,
		PopulationSize: population,
		EliteRatio:     eliteRatio,
		FewShotK:       fewShotK,
		Alpha:          alpha,
		PruneFinal:     pruneFinal,
		PruneTolerance: pruneTol,
		EarlyStop:      earlyStop,
		Invariants:     invariants,
		MaxP95Ms:       maxP95Ms,
		MaxCostUSD:     maxCostUSD,
		Seed:           seed,
		OptimizerModel: optModel,
		Strategy:       strategy,
		TrainRatio:     0.50,
		ValRatio:       0.25,
		HoldoutRatio:   0.25,
	}, func(ev evolve.Event) {
		hub.Publish(ev)
		fmt.Printf("[%s] %s\n", strings.ToUpper(ev.Type), ev.Message)
	})

	res, err := engine.Run(ctx, string(baseBytes), dataset)
	if err != nil {
		hub.SetRunning(false, "failed: "+err.Error())
		return err
	}

	// Optional cross-model transfer evaluation
	var matrixTargets []evolve.MatrixTarget
	if matrixSpec != "" {
		matrixTargets, err = evolve.ParseMatrixSpec(matrixSpec)
		if err != nil {
			return err
		}
	} else if len(defaults.Matrix) > 0 {
		for _, m := range defaults.Matrix {
			matrixTargets = append(matrixTargets, evolve.MatrixTarget{
				Provider: m.Provider,
				Model:    m.Model,
				BaseURL:  m.BaseURL,
			})
		}
	}
	if len(matrixTargets) > 0 {
		_, _, holdout := evaluator.SplitDataset(dataset, 0.50, 0.25, 0.25, seed)
		mRep, mErr := evolve.EvaluateMatrix(ctx, res.Baseline.Candidate, res.Best.Candidate, holdout, evaluator.MetricConfig{
			Kind:       metricKind,
			SchemaPath: schemaPath,
			Regex:      regexPat,
			Threshold:  threshold,
		}, matrixTargets, nil, tracker, workers, alpha)
		if mErr != nil {
			return fmt.Errorf("cross-model matrix: %w", mErr)
		}
		res.Matrix = &mRep
	}

	hub.SetResult(res)
	if err := store.SaveRun(dbPath, res); err != nil {
		return err
	}
	if err := github.WritePromptArtifact(outPrompt, res); err != nil {
		return err
	}

	fmt.Printf("\n--- Optimization Summary ---\n")
	fmt.Printf("Run ID:           %s\n", res.RunID)
	fmt.Printf("Winner ID:        %s (%s)\n", res.Best.Candidate.ID, res.Best.Candidate.MutationOp)
	fmt.Printf("Holdout Accuracy: %.2f%% -> %.2f%% (%+.2f%%)\n",
		res.BaselineHoldout.Accuracy*100, res.BestHoldout.Accuracy*100, res.McNemar.DeltaAcc*100)
	fmt.Printf("Prompt Tokens:    %d -> %d (%+.1f%%, est $%.2f saved / 1M calls)\n",
		res.Baseline.Candidate.TokenCount(), res.Best.Candidate.TokenCount(), res.TokenDeltaPct, res.EstSavingsPer1MCalls)
	fmt.Printf("Latency (P50/95): %.1fms / %.1fms\n", res.BestHoldout.P50LatencyMs, res.BestHoldout.P95LatencyMs)
	fmt.Printf("McNemar Test:     chi2=%.4f p=%.6f method=%s significant=%t (alpha=%.2f)\n",
		res.McNemar.ChiSquared, res.McNemar.PValue, res.McNemar.Method, res.McNemar.Significant, res.McNemar.Alpha)
	fmt.Printf("Bootstrap %.0f%% CI: [%+.2f%%, %+.2f%%]\n",
		res.Bootstrap.ConfidenceLevel*100, res.Bootstrap.CILower*100, res.Bootstrap.CIUpper*100)
	if res.SLAGate.InvariantsTotal > 0 {
		fmt.Printf("Invariants Gate:  %d/%d passed (ok=%t)\n",
			res.SLAGate.InvariantsPassed, res.SLAGate.InvariantsTotal, res.SLAGate.InvariantsOK)
	}
	fmt.Printf("Saved Run DB:     %s\n", dbPath)
	fmt.Printf("Saved Artifact:   %s\n", outPrompt)

	if openPR {
		prRes, prErr := github.CreatePullRequest(ctx, github.PROptions{
			Repo:         repo,
			BaseBranch:   baseBranch,
			ArtifactPath: outPrompt,
			RequireGate:  requireGate,
			DryRun:       dryRun,
		}, res)
		if prErr != nil {
			return fmt.Errorf("github pr: %w", prErr)
		}
		if prRes.DryRun {
			fmt.Printf("PR Dry-Run Ready: branch=%s base=%s title=%q\n", prRes.Branch, prRes.BaseBranch, prRes.Title)
		} else {
			fmt.Printf("Opened GitHub PR #%d: %s\n", prRes.Number, prRes.HTMLURL)
		}
	}

	if memReport {
		printMemoryStats()
	}

	if launchCockpit && srv != nil {
		fmt.Printf("Cockpit active at http://localhost:%d (press Ctrl+C to exit)\n", port)
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}
	return nil
}

func runEvaluate(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("evaluate", flag.ExitOnError)
	var (
		configFile  string
		promptPath  string
		datasetPath string
		metricKind  string
		schemaPath  string
		regexPat    string
		threshold   float64
		workers     int
		temperature float64
		jsonMode    bool
		format      string
		pf          providerFlags
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml")
	fs.StringVar(&promptPath, "prompt", defaults.Prompt, "Path to system prompt file (required)")
	fs.StringVar(&datasetPath, "dataset", defaults.Dataset, "Path to JSONL dataset (required)")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", defaults.Regex, "Regex pattern")
	fs.Float64Var(&threshold, "threshold", defaults.Threshold, "Threshold for semantic/judge")
	fs.IntVar(&workers, "workers", defaults.Workers, "Concurrent workers")
	fs.Float64Var(&temperature, "temperature", defaults.Temperature, "Sampling temperature")
	fs.BoolVar(&jsonMode, "json-mode", defaults.JSONMode, "Request JSON output mode")
	fs.StringVar(&format, "format", "text", "Output format (text, json)")
	registerProviderFlags(fs, &pf, defaults)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if promptPath == "" || datasetPath == "" {
		return fmt.Errorf("--prompt and --dataset are required")
	}
	cand, err := github.LoadPromptCandidate(promptPath)
	if err != nil {
		return err
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
	}
	prov, metric, tracker, err := buildProviderAndMetric(pf, metricKind, schemaPath, regexPat, threshold)
	if err != nil {
		return err
	}
	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers:     workers,
		Model:       prov.DefaultModel(),
		Temperature: temperature,
		JSONMode:    jsonMode,
		KeepResults: true,
	})
	rep := runner.Evaluate(ctx, "dataset", cand, dataset)
	usage := tracker.Snapshot(prov.DefaultModel())

	if strings.ToLower(format) == "json" {
		out := map[string]any{"report": rep, "usage": usage}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}
	fmt.Printf("Prompt Tokens: %d\n", rep.PromptTokens)
	fmt.Printf("Accuracy:      %.2f%% (%d/%d)\n", rep.Accuracy*100, rep.PassedCount, rep.Total)
	fmt.Printf("Mean Score:    %.4f\n", rep.MeanScore)
	fmt.Printf("Precision/Rec: %.3f / %.3f (F1=%.3f)\n", rep.Confusion.Precision, rep.Confusion.Recall, rep.Confusion.F1)
	fmt.Printf("Latency (ms):  avg=%.1f p50=%.1f p95=%.1f p99=%.1f\n",
		rep.AvgLatencyMs, rep.P50LatencyMs, rep.P95LatencyMs, rep.P99LatencyMs)
	fmt.Printf("API Usage:     reqs=%d cache_hits=%d cost=$%.4f\n", usage.Requests, usage.CacheHits, usage.EstimatedCostUSD)
	return nil
}

func runPrune(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("prune", flag.ExitOnError)
	var (
		configFile  string
		promptPath  string
		datasetPath string
		outPath     string
		metricKind  string
		schemaPath  string
		regexPat    string
		threshold   float64
		tolerance   float64
		workers     int
		pf          providerFlags
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml")
	fs.StringVar(&promptPath, "prompt", defaults.Prompt, "Path to verbose prompt file (required)")
	fs.StringVar(&datasetPath, "dataset", defaults.Dataset, "Path to JSONL dataset (required)")
	fs.StringVar(&outPath, "out", "", "Output path for pruned prompt (defaults to stdout)")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", defaults.Regex, "Regex pattern")
	fs.Float64Var(&threshold, "threshold", defaults.Threshold, "Threshold for semantic/judge")
	fs.Float64Var(&tolerance, "tolerance", 0.0, "Maximum allowed accuracy loss during ablation")
	fs.IntVar(&workers, "workers", defaults.Workers, "Concurrent workers")
	registerProviderFlags(fs, &pf, defaults)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if promptPath == "" || datasetPath == "" {
		return fmt.Errorf("--prompt and --dataset are required")
	}
	cand, err := github.LoadPromptCandidate(promptPath)
	if err != nil {
		return err
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
	}
	prov, metric, _, err := buildProviderAndMetric(pf, metricKind, schemaPath, regexPat, threshold)
	if err != nil {
		return err
	}
	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers: workers,
		Model:   prov.DefaultModel(),
	})
	res, err := evolve.PruneCandidate(ctx, cand, dataset, runner, tolerance)
	if err != nil {
		return err
	}
	fmt.Printf("Pruned %d clauses (%d -> %d tokens), accuracy %.2f%% -> %.2f%% (%d ablation passes)\n",
		len(res.RemovedClauses), res.OriginalTokens, res.PrunedTokens,
		res.OriginalAcc*100, res.PrunedAcc*100, res.Iterations)
	if outPath != "" {
		return os.WriteFile(outPath, []byte(res.Pruned.SystemPrompt+"\n"), 0o644)
	}
	fmt.Printf("\n--- Pruned Prompt ---\n%s\n", res.Pruned.SystemPrompt)
	return nil
}

func runStats(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("stats", flag.ExitOnError)
	var (
		configFile  string
		basePath    string
		candPath    string
		datasetPath string
		metricKind  string
		schemaPath  string
		regexPat    string
		threshold   float64
		alpha       float64
		workers     int
		pf          providerFlags
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml")
	fs.StringVar(&basePath, "baseline", "", "Path to baseline prompt (required)")
	fs.StringVar(&candPath, "candidate", "", "Path to candidate prompt (required)")
	fs.StringVar(&datasetPath, "dataset", defaults.Dataset, "Path to JSONL dataset (required)")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", defaults.Regex, "Regex pattern")
	fs.Float64Var(&threshold, "threshold", defaults.Threshold, "Threshold for semantic/judge")
	fs.Float64Var(&alpha, "alpha", defaults.Alpha, "Significance threshold")
	fs.IntVar(&workers, "workers", defaults.Workers, "Concurrent workers")
	registerProviderFlags(fs, &pf, defaults)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if basePath == "" || candPath == "" || datasetPath == "" {
		return fmt.Errorf("--baseline, --candidate, and --dataset are required")
	}
	baseCand, err := github.LoadPromptCandidate(basePath)
	if err != nil {
		return err
	}
	candObj, err := github.LoadPromptCandidate(candPath)
	if err != nil {
		return err
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
	}
	prov, metric, _, err := buildProviderAndMetric(pf, metricKind, schemaPath, regexPat, threshold)
	if err != nil {
		return err
	}
	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers: workers,
		Model:   prov.DefaultModel(),
	})
	bRep := runner.Evaluate(ctx, "stats", baseCand, dataset)
	cRep := runner.Evaluate(ctx, "stats", candObj, dataset)

	mc, err := stats.ComputeMcNemar(bRep.PassVector, cRep.PassVector, alpha)
	if err != nil {
		return err
	}
	bs, err := stats.PairedBootstrapCI(bRep.PassVector, cRep.PassVector, 2000, 1.0-alpha, 42)
	if err != nil {
		return err
	}
	out := map[string]any{"mcnemar": mc, "bootstrap": bs}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

func runMatrix(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("matrix", flag.ExitOnError)
	var (
		configFile  string
		basePath    string
		candPath    string
		datasetPath string
		targetsSpec string
		metricKind  string
		schemaPath  string
		regexPat    string
		threshold   float64
		alpha       float64
		workers     int
		format      string
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml")
	fs.StringVar(&basePath, "baseline", defaults.Prompt, "Path to baseline prompt (required)")
	fs.StringVar(&candPath, "candidate", "", "Path to candidate prompt (required)")
	fs.StringVar(&datasetPath, "dataset", defaults.Dataset, "Path to JSONL dataset (required)")
	fs.StringVar(&targetsSpec, "targets", "", "Comma-separated provider:model list (e.g. openai:gpt-4o-mini,anthropic:claude-3-5-haiku-latest)")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", defaults.Regex, "Regex pattern")
	fs.Float64Var(&threshold, "threshold", defaults.Threshold, "Threshold")
	fs.Float64Var(&alpha, "alpha", defaults.Alpha, "McNemar alpha threshold")
	fs.IntVar(&workers, "workers", defaults.Workers, "Concurrent workers")
	fs.StringVar(&format, "format", "text", "Output format (text, json)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if basePath == "" || candPath == "" || datasetPath == "" {
		return fmt.Errorf("--baseline, --candidate, and --dataset are required")
	}

	var targets []evolve.MatrixTarget
	if targetsSpec != "" {
		targets, err = evolve.ParseMatrixSpec(targetsSpec)
		if err != nil {
			return err
		}
	} else {
		for _, m := range defaults.Matrix {
			targets = append(targets, evolve.MatrixTarget{Provider: m.Provider, Model: m.Model, BaseURL: m.BaseURL})
		}
	}
	if len(targets) == 0 {
		return fmt.Errorf("--targets is required when promptevolve.yaml has no matrix targets")
	}

	baseCand, err := github.LoadPromptCandidate(basePath)
	if err != nil {
		return err
	}
	candObj, err := github.LoadPromptCandidate(candPath)
	if err != nil {
		return err
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
	}

	cs, _ := cache.New(5000, defaults.CachePath)
	tracker := &llm.UsageTracker{}
	rep, err := evolve.EvaluateMatrix(
		ctx,
		baseCand,
		candObj,
		dataset,
		evaluator.MetricConfig{Kind: metricKind, SchemaPath: schemaPath, Regex: regexPat, Threshold: threshold},
		targets,
		cs,
		tracker,
		workers,
		alpha,
	)
	if err != nil {
		return err
	}
	if strings.ToLower(format) == "json" {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rep)
	}
	fmt.Printf("Cross-Model Transfer Matrix (%d examples):\n", rep.DatasetCount)
	for _, r := range rep.Rows {
		if r.Error != "" {
			fmt.Printf("  %s/%s: ERROR %s\n", r.Provider, r.Model, r.Error)
			continue
		}
		fmt.Printf("  %-10s %-28s base=%5.1f%% evolved=%5.1f%% delta=%+5.1f%% p=%.4f p95=%.1fms $/1K=$%.4f\n",
			r.Provider, r.Model, r.BaselineAcc*100, r.EvolvedAcc*100, r.DeltaAcc*100,
			r.McNemarPValue, r.EvolvedP95Ms, r.EstCostPer1KCalls)
	}
	return nil
}

func runSynthData(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("synth-data", flag.ExitOnError)
	var (
		configFile string
		promptPath string
		seedPath   string
		schemaPath string
		metricKind string
		count      int
		outPath    string
		pf         providerFlags
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml")
	fs.StringVar(&promptPath, "prompt", defaults.Prompt, "Path to task prompt file (required)")
	fs.StringVar(&seedPath, "seed-dataset", defaults.Dataset, "Path to seed JSONL dataset (required)")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Optional JSON Schema path for validation")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Optional verification metric")
	fs.IntVar(&count, "count", 20, "Number of synthetic adversarial items to generate")
	fs.StringVar(&outPath, "out", "./data/synth_dataset.jsonl", "Output JSONL path")
	registerProviderFlags(fs, &pf, defaults)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if promptPath == "" || seedPath == "" {
		return fmt.Errorf("--prompt and --seed-dataset are required")
	}
	pBytes, err := os.ReadFile(promptPath)
	if err != nil {
		return err
	}
	seeds, err := evaluator.LoadJSONL(seedPath)
	if err != nil {
		return err
	}
	var schemaBytes []byte
	if schemaPath != "" {
		schemaBytes, err = os.ReadFile(schemaPath)
		if err != nil {
			return err
		}
	}
	prov, metric, _, err := buildProviderAndMetric(pf, metricKind, schemaPath, "", 0.65)
	if err != nil {
		return err
	}
	generated, err := bootstrapper.GenerateSyntheticDataset(ctx, bootstrapper.SynthConfig{
		Provider:    prov,
		Model:       prov.DefaultModel(),
		TaskPrompt:  string(pBytes),
		SchemaBytes: schemaBytes,
		Metric:      metric,
		TargetCount: count,
	}, seeds)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	f, err := os.Create(outPath)
	if err != nil {
		return err
	}
	defer f.Close()
	for _, ex := range generated {
		b, _ := json.Marshal(ex)
		_, _ = f.Write(append(b, '\n'))
	}
	fmt.Printf("Generated %d verified adversarial examples -> %s\n", len(generated), outPath)
	return nil
}

func runReport(args []string) error {
	fs := flag.NewFlagSet("report", flag.ExitOnError)
	var (
		dbPath  string
		format  string
		outPath string
	)
	fs.StringVar(&dbPath, "db", "./data/evolution_run.json", "Path to saved evolution run JSON")
	fs.StringVar(&format, "format", "html", "Report format (html, step-summary)")
	fs.StringVar(&outPath, "out", "", "Output path (defaults to stdout for step-summary or ./report.html for html)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	res, err := store.LoadRun(dbPath)
	if err != nil {
		return err
	}
	switch strings.ToLower(format) {
	case "step-summary", "markdown", "md":
		content := github.RenderStepSummary(res)
		if outPath != "" {
			return os.WriteFile(outPath, []byte(content), 0o644)
		}
		fmt.Print(content)
		return nil
	case "html":
		if outPath == "" {
			outPath = "report.html"
		}
		content := github.RenderHTMLReport(res)
		if err := os.WriteFile(outPath, []byte(content), 0o644); err != nil {
			return err
		}
		fmt.Printf("Wrote standalone HTML report -> %s\n", outPath)
		return nil
	default:
		return fmt.Errorf("unsupported report format %q (use html or step-summary)", format)
	}
}

func runCockpit(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("cockpit", flag.ExitOnError)
	var (
		dbPath  string
		runsDir string
		port    int
	)
	fs.StringVar(&dbPath, "db", "./data/evolution_run.json", "Path to saved evolution run JSON")
	fs.StringVar(&runsDir, "runs-dir", "./data", "Directory scanned for saved runs")
	fs.IntVar(&port, "port", 8282, "HTTP port to serve the cockpit UI")
	if err := fs.Parse(args); err != nil {
		return err
	}

	hub := store.NewLiveHub()
	if _, err := os.Stat(dbPath); err == nil {
		res, err := store.LoadRun(dbPath)
		if err != nil {
			return err
		}
		hub.LoadCompleted(res)
		fmt.Printf("Loaded run %s (%d candidates, %d generations)\n",
			res.RunID, len(res.AllIndividuals), len(res.Generations))
	} else {
		fmt.Printf("No run file found at %s; starting cockpit in awaiting-run state\n", dbPath)
	}

	srv := cockpit.NewServerWithRunsDir(hub, port, runsDir)
	errCh := make(chan error, 1)
	go func() {
		fmt.Printf("promptevolve cockpit listening on http://localhost:%d\n", port)
		errCh <- srv.ListenAndServe()
	}()

	select {
	case err := <-errCh:
		if err != nil && err != http.ErrServerClosed {
			return err
		}
		return nil
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		return srv.Shutdown(shutCtx)
	}
}

func runDrift(ctx context.Context, args []string) error {
	defaults, err := loadConfigDefaults(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("drift", flag.ExitOnError)
	var (
		configFile  string
		promptPath  string
		baselineRun string
		datasetPath string
		metricKind  string
		schemaPath  string
		regexPat    string
		threshold   float64
		alpha       float64
		workers     int
		seed        int64
		format      string
		openIssue   bool
		repo        string
		dryRun      bool
		pf          providerFlags
	)
	fs.StringVar(&configFile, "config", "", "Path to promptevolve.yaml")
	fs.StringVar(&promptPath, "prompt", defaults.OutPath, "Path to deployed prompt (.prompt.yaml or .txt)")
	fs.StringVar(&baselineRun, "baseline-run", defaults.DBPath, "Path to baseline evolution_run.json (required)")
	fs.StringVar(&datasetPath, "dataset", defaults.Dataset, "Path to JSONL dataset (required)")
	fs.StringVar(&metricKind, "metric", defaults.Metric, "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", defaults.Schema, "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", defaults.Regex, "Regex pattern")
	fs.Float64Var(&threshold, "threshold", defaults.Threshold, "Threshold")
	fs.Float64Var(&alpha, "alpha", 0.05, "McNemar drift alert significance threshold")
	fs.IntVar(&workers, "workers", defaults.Workers, "Concurrent workers")
	fs.Int64Var(&seed, "seed", defaults.Seed, "Split seed matching the baseline run")
	fs.StringVar(&format, "format", "text", "Output format (text, json)")
	fs.BoolVar(&openIssue, "github-issue", false, "Open a GitHub Issue if statistically significant drift is detected")
	fs.StringVar(&repo, "repo", defaults.GitHub.Repo, "GitHub repository in owner/repo format")
	fs.BoolVar(&dryRun, "dry-run", false, "Preview GitHub Issue without calling GitHub API")
	registerProviderFlags(fs, &pf, defaults)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if baselineRun == "" || datasetPath == "" {
		return fmt.Errorf("--baseline-run and --dataset are required")
	}

	prevRun, err := store.LoadRun(baselineRun)
	if err != nil {
		return err
	}
	cand, err := github.LoadPromptCandidate(promptPath)
	if err != nil {
		return err
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
	}
	evalSlice := dataset
	if len(prevRun.BestHoldout.PassVector) > 0 && len(prevRun.BestHoldout.PassVector) < len(dataset) {
		_, _, holdout := evaluator.SplitDataset(dataset, 0.50, 0.25, 0.25, seed)
		if len(holdout) == len(prevRun.BestHoldout.PassVector) {
			evalSlice = holdout
		}
	}

	prov, metric, _, err := buildProviderAndMetric(pf, metricKind, schemaPath, regexPat, threshold)
	if err != nil {
		return err
	}
	runner := evaluator.NewRunner(prov, metric, evaluator.RunnerConfig{
		Workers: workers,
		Model:   prov.DefaultModel(),
	})

	driftRep, err := evolve.CheckDrift(
		ctx, cand, evalSlice, prevRun.BestHoldout.PassVector,
		runner, prevRun.RunID, prov.DefaultModel(), alpha,
	)
	if err != nil {
		return err
	}

	if strings.ToLower(format) == "json" {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(driftRep)
	} else {
		fmt.Printf("Drift Check (%s on %s): %s\n", driftRep.CandidateID, driftRep.Model, driftRep.Summary)
		fmt.Printf("Accuracy: %.2f%% -> %.2f%% (%+.2f%%) | P95: %.1fms\n",
			driftRep.BaselineAcc*100, driftRep.CurrentAcc*100, driftRep.DeltaAcc*100, driftRep.CurrentP95Ms)
	}

	if driftRep.Regressed && openIssue {
		iss, iErr := github.CreateDriftIssue(ctx, github.IssueOptions{
			Repo:   repo,
			DryRun: dryRun,
		}, driftRep)
		if iErr != nil {
			return fmt.Errorf("create drift issue: %w", iErr)
		}
		if iss.DryRun {
			fmt.Printf("Drift Issue Dry-Run: %s\n", iss.Title)
		} else {
			fmt.Printf("Opened Drift Alert Issue #%d: %s\n", iss.Number, iss.HTMLURL)
		}
	}

	if driftRep.Regressed {
		return fmt.Errorf("prompt drift regression detected (p=%.5f < %.2f)", driftRep.McNemar.PValue, driftRep.McNemar.Alpha)
	}
	return nil
}

func printMemoryStats() {
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("Memory Footprint: HeapAlloc=%.2f MB, HeapInuse=%.2f MB, Sys=%.2f MB\n",
		float64(m.HeapAlloc)/(1024*1024),
		float64(m.HeapInuse)/(1024*1024),
		float64(m.Sys)/(1024*1024))
}
