package github

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
)

// PROptions configures branch creation, artifact writing, and GitHub PR opening.
type PROptions struct {
	Repo         string // "owner/repo"
	BaseBranch   string // Default: auto-detected current/main branch
	ArtifactPath string // Default: ".prompts/optimized.prompt.yaml"
	Token        string // Default: GITHUB_TOKEN, GH_TOKEN, or `gh auth token`
	RequireGate  bool   // If true, refuse opening PR when McNemar p >= alpha
	DryRun       bool   // Preview branch, artifact, and PR payload without git push or API call
	WorkDir      string
	APIBaseURL   string // Default: "https://api.github.com"
}

// PRResult describes the created or previewed Pull Request.
type PRResult struct {
	Branch       string `json:"branch"`
	BaseBranch   string `json:"base_branch"`
	ArtifactPath string `json:"artifact_path"`
	Title        string `json:"title"`
	Body         string `json:"body"`
	Number       int    `json:"number,omitempty"`
	HTMLURL      string `json:"html_url,omitempty"`
	DryRun       bool   `json:"dry_run"`
}

// CreatePullRequest writes the optimized prompt artifact, commits it on a new branch,
// pushes to origin, and opens a GitHub Pull Request with the scorecard and confusion matrix.
func CreatePullRequest(ctx context.Context, opts PROptions, res evolve.EvolutionResult) (PRResult, error) {
	if opts.ArtifactPath == "" {
		opts.ArtifactPath = ".prompts/optimized.prompt.yaml"
	}
	if opts.APIBaseURL == "" {
		opts.APIBaseURL = "https://api.github.com"
	}
	if opts.RequireGate && !res.McNemar.Significant {
		return PRResult{}, fmt.Errorf("statistical gate rejected PR: McNemar p=%.6f >= alpha=%.2f (delta=%.2f%%)",
			res.McNemar.PValue, res.McNemar.Alpha, res.McNemar.DeltaAcc*100)
	}
	if opts.RequireGate && (res.SLAGate.InvariantsTotal > 0 || res.SLAGate.MaxP95Ms > 0 || res.SLAGate.MaxCostUSD > 0) && !res.SLAGate.PassedAll {
		return PRResult{}, fmt.Errorf("SLA/invariant gate rejected PR (invariants_ok=%t latency_ok=%t cost_ok=%t)",
			res.SLAGate.InvariantsOK, res.SLAGate.LatencyOK, res.SLAGate.CostOK)
	}

	targetArtifact := opts.ArtifactPath
	if opts.WorkDir != "" && !isAbsPath(targetArtifact) {
		targetArtifact = opts.WorkDir + string(os.PathSeparator) + opts.ArtifactPath
	}
	if err := WritePromptArtifact(targetArtifact, res); err != nil {
		return PRResult{}, err
	}

	branch := fmt.Sprintf("promptevolve/%s", res.RunID)
	title := BuildPRTitle(res)
	body := BuildPRBody(res, opts.ArtifactPath)

	base := opts.BaseBranch
	if base == "" {
		base = detectBaseBranch(ctx, opts.WorkDir)
	}

	result := PRResult{
		Branch:       branch,
		BaseBranch:   base,
		ArtifactPath: opts.ArtifactPath,
		Title:        title,
		Body:         body,
		DryRun:       opts.DryRun,
	}
	if opts.DryRun {
		return result, nil
	}

	if opts.Repo == "" {
		return PRResult{}, fmt.Errorf("--repo owner/repo is required to open a GitHub PR")
	}
	token := resolveGitHubToken(ctx, opts.Token)
	if token == "" {
		return PRResult{}, fmt.Errorf("missing GitHub token (set GITHUB_TOKEN or authenticate with gh CLI)")
	}

	if err := runGit(ctx, opts.WorkDir, "checkout", "-b", branch); err != nil {
		return PRResult{}, fmt.Errorf("git checkout -b %s: %w", branch, err)
	}
	if err := runGit(ctx, opts.WorkDir, "add", opts.ArtifactPath); err != nil {
		return PRResult{}, fmt.Errorf("git add %s: %w", opts.ArtifactPath, err)
	}
	commitMsg := fmt.Sprintf("chore(prompt): optimize prompt (%+.1f%% acc, p=%.4f)",
		res.McNemar.DeltaAcc*100, res.McNemar.PValue)
	if err := runGit(ctx, opts.WorkDir, "commit", "-m", commitMsg); err != nil {
		return PRResult{}, fmt.Errorf("git commit: %w", err)
	}
	if err := runGit(ctx, opts.WorkDir, "push", "-u", "origin", branch); err != nil {
		return PRResult{}, fmt.Errorf("git push: %w", err)
	}

	prNum, prURL, err := postGitHubPR(ctx, opts.APIBaseURL, opts.Repo, token, title, body, branch, base)
	if err != nil {
		return PRResult{}, err
	}
	result.Number = prNum
	result.HTMLURL = prURL
	return result, nil
}

func postGitHubPR(ctx context.Context, apiBase, repo, token, title, body, head, base string) (int, string, error) {
	payload := map[string]string{
		"title": title,
		"body":  body,
		"head":  head,
		"base":  base,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return 0, "", err
	}
	url := fmt.Sprintf("%s/repos/%s/pulls", strings.TrimRight(apiBase, "/"), repo)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return 0, "", err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return 0, "", fmt.Errorf("github pr request: %w", err)
	}
	defer resp.Body.Close()

	respBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 1024*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return 0, "", fmt.Errorf("github pr api HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}

	var created struct {
		Number  int    `json:"number"`
		HTMLURL string `json:"html_url"`
	}
	if err := json.Unmarshal(respBytes, &created); err != nil {
		return 0, "", fmt.Errorf("decode github pr response: %w", err)
	}
	return created.Number, created.HTMLURL, nil
}

func resolveGitHubToken(ctx context.Context, explicit string) string {
	if strings.TrimSpace(explicit) != "" {
		return strings.TrimSpace(explicit)
	}
	if v := strings.TrimSpace(os.Getenv("GITHUB_TOKEN")); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv("GH_TOKEN")); v != "" {
		return v
	}
	cmd := exec.CommandContext(ctx, "gh", "auth", "token")
	out, err := cmd.Output()
	if err == nil {
		return strings.TrimSpace(string(out))
	}
	return ""
}

func detectBaseBranch(ctx context.Context, dir string) string {
	cmd := exec.CommandContext(ctx, "git", "rev-parse", "--abbrev-ref", "HEAD")
	if dir != "" {
		cmd.Dir = dir
	}
	out, err := cmd.Output()
	if err == nil {
		b := strings.TrimSpace(string(out))
		if b != "" && b != "HEAD" {
			return b
		}
	}
	return "main"
}

func runGit(ctx context.Context, dir string, args ...string) error {
	cmd := exec.CommandContext(ctx, "git", args...)
	if dir != "" {
		cmd.Dir = dir
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("%w: %s", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}

func isAbsPath(p string) bool {
	return strings.HasPrefix(p, "/") || (len(p) >= 2 && p[1] == ':')
}
