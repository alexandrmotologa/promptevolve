package github

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
)

// IssueOptions configures automated GitHub Issue alerts on detected model drift.
type IssueOptions struct {
	Repo       string
	Token      string
	DryRun     bool
	APIBaseURL string
}

// IssueResult describes a created or previewed drift alert issue.
type IssueResult struct {
	Title   string `json:"title"`
	Body    string `json:"body"`
	Number  int    `json:"number,omitempty"`
	HTMLURL string `json:"html_url,omitempty"`
	DryRun  bool   `json:"dry_run"`
}

// CreateDriftIssue opens a GitHub Issue reporting statistically significant prompt drift.
func CreateDriftIssue(ctx context.Context, opts IssueOptions, drift evolve.DriftReport) (IssueResult, error) {
	if opts.APIBaseURL == "" {
		opts.APIBaseURL = "https://api.github.com"
	}
	title := fmt.Sprintf("alert(prompt): regression detected for %s on %s (%+.1f%%, p=%.4f)",
		drift.CandidateID, drift.Model, drift.DeltaAcc*100, drift.McNemar.PValue)
	body := fmt.Sprintf(`## Prompt Drift Alert

%s

| Metric | Value |
| :--- | ---: |
| Baseline Run | %s |
| Candidate | %s |
| Model | %s |
| Baseline Accuracy | %.2f%% |
| Current Accuracy | %.2f%% |
| Delta Accuracy | %+.2f%% |
| Regressions (n10) / Gains (n01) | %d / %d |
| McNemar p-value | %.6f (alpha=%.2f) |
| Current P95 Latency | %.1f ms |
`,
		drift.Summary, drift.BaselineRunID, drift.CandidateID, drift.Model,
		drift.BaselineAcc*100, drift.CurrentAcc*100, drift.DeltaAcc*100,
		drift.McNemar.N10, drift.McNemar.N01, drift.McNemar.PValue, drift.McNemar.Alpha,
		drift.CurrentP95Ms)

	res := IssueResult{Title: title, Body: body, DryRun: opts.DryRun}
	if opts.DryRun {
		return res, nil
	}
	if opts.Repo == "" {
		return IssueResult{}, fmt.Errorf("--repo owner/repo is required to open a GitHub issue")
	}
	token := resolveGitHubToken(ctx, opts.Token)
	if token == "" {
		return IssueResult{}, fmt.Errorf("missing GitHub token (set GITHUB_TOKEN or authenticate with gh CLI)")
	}

	raw, _ := json.Marshal(map[string]any{
		"title":  title,
		"body":   body,
		"labels": []string{"prompt-drift", "ai-eval"},
	})
	url := fmt.Sprintf("%s/repos/%s/issues", strings.TrimRight(opts.APIBaseURL, "/"), opts.Repo)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return IssueResult{}, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")

	resp, err := (&http.Client{Timeout: 30 * time.Second}).Do(req)
	if err != nil {
		return IssueResult{}, fmt.Errorf("github issue request: %w", err)
	}
	defer resp.Body.Close()

	respBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 1024*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return IssueResult{}, fmt.Errorf("github issue api HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}

	var created struct {
		Number  int    `json:"number"`
		HTMLURL string `json:"html_url"`
	}
	if err := json.Unmarshal(respBytes, &created); err != nil {
		return IssueResult{}, err
	}
	res.Number = created.Number
	res.HTMLURL = created.HTMLURL
	return res, nil
}
