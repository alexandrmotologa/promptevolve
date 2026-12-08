package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/bootstrapper"
	"github.com/alexandrmotologa/promptevolve/pkg/cache"
	"github.com/alexandrmotologa/promptevolve/pkg/cockpit"
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/llm"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
	"github.com/alexandrmotologa/promptevolve/pkg/store"
)

const appVersion = "1.0.0"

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
	case "optimize":
		err = runOptimize(ctx, os.Args[2:])
	case "evaluate":
		err = runEvaluate(ctx, os.Args[2:])
	case "prune":
		err = runPrune(ctx, os.Args[2:])
	case "stats":
		err = runStats(ctx, os.Args[2:])
	case "cockpit":
		err = runCockpit(ctx, os.Args[2:])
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
  optimize   Run evolutionary prompt optimization, few-shot bootstrapping, and McNemar gating
  evaluate   Evaluate a single prompt file against a JSONL dataset
  prune      Ablate redundant clauses from a prompt within an accuracy tolerance
  stats      Compare baseline vs candidate prompts using McNemar's test and bootstrap CI
  cockpit    Start the embedded web cockpit on a saved run database
  version    Print version information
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

func registerProviderFlags(fs *flag.FlagSet, pf *providerFlags) {
	fs.StringVar(&pf.provider, "provider", "openai", "LLM provider (openai, anthropic, gemini, groq, openrouter, ollama, custom)")
	fs.StringVar(&pf.baseURL, "base-url", "", "Custom base URL for OpenAI-compatible or local endpoints")
	fs.StringVar(&pf.apiKey, "api-key", "", "API key (defaults to provider environment variable)")
	fs.StringVar(&pf.model, "model", "", "Target model identifier")
	fs.Float64Var(&pf.rateLimit, "rate-limit", 0, "Max requests per second (0 = unlimited)")
	fs.IntVar(&pf.timeoutSec, "timeout", 60, "Per-request HTTP timeout in seconds")
	fs.StringVar(&pf.cachePath, "cache-path", ".promptevolve_cache.jsonl", "SHA-256 completion cache file (empty disables disk cache)")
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

func runOptimize(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("optimize", flag.ExitOnError)
	var (
		promptPath     string
		datasetPath    string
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
		pruneFinal     bool
		pruneTol       float64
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
		memReport      bool
		pf             providerFlags
	)
	fs.StringVar(&promptPath, "prompt", "", "Path to baseline system prompt file (required)")
	fs.StringVar(&datasetPath, "dataset", "", "Path to JSONL validation dataset (required)")
	fs.StringVar(&metricKind, "metric", "exact", "Evaluation metric (exact, regex, json-schema, semantic, llm-judge)")
	fs.StringVar(&schemaPath, "schema", "", "Path to JSON Schema file (for json-schema metric)")
	fs.StringVar(&regexPat, "regex", "", "Regex pattern (for regex metric)")
	fs.Float64Var(&threshold, "threshold", 0.65, "Pass threshold for semantic or llm-judge metrics")
	fs.StringVar(&optModel, "optimizer-model", "", "Model for prompt mutation and few-shot synthesis (defaults to --model)")
	fs.IntVar(&generations, "generations", 4, "Number of evolutionary generations")
	fs.IntVar(&population, "population", 6, "Population size per generation")
	fs.Float64Var(&eliteRatio, "elite-ratio", 0.25, "Fraction of top elites preserved each generation")
	fs.IntVar(&fewShotK, "few-shot-k", 3, "Maximum few-shot demonstrations bootstrapped per candidate")
	fs.Float64Var(&lambda, "lambda", 0.05, "Token length penalty weight")
	fs.IntVar(&tokenBudget, "token-budget", 512, "Reference token budget for fitness normalization")
	fs.Float64Var(&alpha, "alpha", 0.01, "McNemar statistical significance threshold")
	fs.IntVar(&workers, "workers", 8, "Concurrent evaluation workers")
	fs.Float64Var(&temperature, "temperature", 0.0, "Target inference sampling temperature")
	fs.BoolVar(&jsonMode, "json-mode", false, "Request JSON output mode from provider")
	fs.BoolVar(&pruneFinal, "prune", true, "Run ablation pruning on the winning candidate")
	fs.Float64Var(&pruneTol, "prune-tolerance", 0.01, "Allowed validation accuracy drop during pruning")
	fs.StringVar(&dbPath, "db", "./data/evolution_run.json", "Path to write run JSON snapshot")
	fs.StringVar(&outPrompt, "out", ".prompts/optimized.prompt.yaml", "Output path for compiled .prompt.yaml artifact")
	fs.BoolVar(&launchCockpit, "cockpit", false, "Serve live web cockpit during optimization")
	fs.IntVar(&port, "port", 8282, "Embedded web cockpit port")
	fs.BoolVar(&openPR, "github-pr", false, "Create git branch, commit artifact, and open GitHub Pull Request")
	fs.StringVar(&repo, "repo", "", "GitHub repository in owner/repo format")
	fs.StringVar(&baseBranch, "base-branch", "", "Base branch for GitHub PR (defaults to current branch)")
	fs.BoolVar(&dryRun, "dry-run", false, "Preview GitHub PR payload and artifact without pushing")
	fs.BoolVar(&requireGate, "require-gate", true, "Require McNemar p < alpha before opening GitHub PR")
	fs.Int64Var(&seed, "seed", 42, "Random seed for deterministic dataset splits and bootstrap")
	fs.BoolVar(&memReport, "mem-report", false, "Print Go memory footprint statistics at completion")
	registerProviderFlags(fs, &pf)
	if err := fs.Parse(args); err != nil {
		return err
	}

	if promptPath == "" || datasetPath == "" {
		return fmt.Errorf("--prompt and --dataset are required")
	}
	baseBytes, err := os.ReadFile(promptPath)
	if err != nil {
		return fmt.Errorf("read baseline prompt: %w", err)
	}
	dataset, err := evaluator.LoadJSONL(datasetPath)
	if err != nil {
		return err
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
		srv = cockpit.NewServer(hub, port)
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
		Seed:           seed,
		OptimizerModel: optModel,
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
	fmt.Printf("Prompt Tokens:    %d -> %d (%+.1f%%)\n",
		res.Baseline.Candidate.TokenCount(), res.Best.Candidate.TokenCount(), res.TokenDeltaPct)
	fmt.Printf("McNemar Test:     chi2=%.4f p=%.6f method=%s significant=%t (alpha=%.2f)\n",
		res.McNemar.ChiSquared, res.McNemar.PValue, res.McNemar.Method, res.McNemar.Significant, res.McNemar.Alpha)
	fmt.Printf("Bootstrap %.0f%% CI: [%+.2f%%, %+.2f%%]\n",
		res.Bootstrap.ConfidenceLevel*100, res.Bootstrap.CILower*100, res.Bootstrap.CIUpper*100)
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
	fs := flag.NewFlagSet("evaluate", flag.ExitOnError)
	var (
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
	fs.StringVar(&promptPath, "prompt", "", "Path to system prompt file (required)")
	fs.StringVar(&datasetPath, "dataset", "", "Path to JSONL dataset (required)")
	fs.StringVar(&metricKind, "metric", "exact", "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", "", "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", "", "Regex pattern")
	fs.Float64Var(&threshold, "threshold", 0.65, "Threshold for semantic/judge")
	fs.IntVar(&workers, "workers", 8, "Concurrent workers")
	fs.Float64Var(&temperature, "temperature", 0.0, "Sampling temperature")
	fs.BoolVar(&jsonMode, "json-mode", false, "Request JSON output mode")
	fs.StringVar(&format, "format", "text", "Output format (text, json)")
	registerProviderFlags(fs, &pf)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if promptPath == "" || datasetPath == "" {
		return fmt.Errorf("--prompt and --dataset are required")
	}
	pBytes, err := os.ReadFile(promptPath)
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
	cand := evaluator.PromptCandidate{ID: "eval", SystemPrompt: string(pBytes)}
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
	fmt.Printf("Avg Latency:   %.1f ms\n", rep.AvgLatencyMs)
	fmt.Printf("API Usage:     reqs=%d cache_hits=%d cost=$%.4f\n", usage.Requests, usage.CacheHits, usage.EstimatedCostUSD)
	return nil
}

func runPrune(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("prune", flag.ExitOnError)
	var (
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
	fs.StringVar(&promptPath, "prompt", "", "Path to verbose prompt file (required)")
	fs.StringVar(&datasetPath, "dataset", "", "Path to JSONL dataset (required)")
	fs.StringVar(&outPath, "out", "", "Output path for pruned prompt (defaults to stdout)")
	fs.StringVar(&metricKind, "metric", "exact", "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", "", "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", "", "Regex pattern")
	fs.Float64Var(&threshold, "threshold", 0.65, "Threshold for semantic/judge")
	fs.Float64Var(&tolerance, "tolerance", 0.0, "Maximum allowed accuracy loss during ablation")
	fs.IntVar(&workers, "workers", 8, "Concurrent workers")
	registerProviderFlags(fs, &pf)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if promptPath == "" || datasetPath == "" {
		return fmt.Errorf("--prompt and --dataset are required")
	}
	pBytes, err := os.ReadFile(promptPath)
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
	res, err := evolve.PruneCandidate(ctx, evaluator.PromptCandidate{
		ID:           "prune-target",
		SystemPrompt: string(pBytes),
	}, dataset, runner, tolerance)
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
	fs := flag.NewFlagSet("stats", flag.ExitOnError)
	var (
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
	fs.StringVar(&basePath, "baseline", "", "Path to baseline prompt (required)")
	fs.StringVar(&candPath, "candidate", "", "Path to candidate prompt (required)")
	fs.StringVar(&datasetPath, "dataset", "", "Path to JSONL dataset (required)")
	fs.StringVar(&metricKind, "metric", "exact", "Evaluation metric")
	fs.StringVar(&schemaPath, "schema", "", "Path to JSON Schema file")
	fs.StringVar(&regexPat, "regex", "", "Regex pattern")
	fs.Float64Var(&threshold, "threshold", 0.65, "Threshold for semantic/judge")
	fs.Float64Var(&alpha, "alpha", 0.01, "Significance threshold")
	fs.IntVar(&workers, "workers", 8, "Concurrent workers")
	registerProviderFlags(fs, &pf)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if basePath == "" || candPath == "" || datasetPath == "" {
		return fmt.Errorf("--baseline, --candidate, and --dataset are required")
	}
	baseBytes, err := os.ReadFile(basePath)
	if err != nil {
		return err
	}
	candBytes, err := os.ReadFile(candPath)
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
	bRep := runner.Evaluate(ctx, "stats", evaluator.PromptCandidate{ID: "baseline", SystemPrompt: string(baseBytes)}, dataset)
	cRep := runner.Evaluate(ctx, "stats", evaluator.PromptCandidate{ID: "candidate", SystemPrompt: string(candBytes)}, dataset)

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

func runCockpit(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("cockpit", flag.ExitOnError)
	var (
		dbPath string
		port   int
	)
	fs.StringVar(&dbPath, "db", "./data/evolution_run.json", "Path to saved evolution run JSON")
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

	srv := cockpit.NewServer(hub, port)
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

func printMemoryStats() {
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("Memory Footprint: HeapAlloc=%.2f MB, HeapInuse=%.2f MB, Sys=%.2f MB\n",
		float64(m.HeapAlloc)/(1024*1024),
		float64(m.HeapInuse)/(1024*1024),
		float64(m.Sys)/(1024*1024))
}
