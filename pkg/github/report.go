package github

import (
	"fmt"
	"html"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
)

// RenderStepSummary returns concise Markdown suitable for GitHub Actions $GITHUB_STEP_SUMMARY.
func RenderStepSummary(res evolve.EvolutionResult) string {
	return BuildPRBody(res, ".prompts/optimized.prompt.yaml")
}

// RenderHTMLReport generates a self-contained single-file HTML report with inline SVG charts,
// McNemar tables, confusion matrices, and prompt diff.
func RenderHTMLReport(res evolve.EvolutionResult) string {
	baseAcc := res.BaselineHoldout.Accuracy * 100
	bestAcc := res.BestHoldout.Accuracy * 100
	deltaAcc := res.McNemar.DeltaAcc * 100
	baseTok := res.Baseline.Candidate.TokenCount()
	bestTok := res.Best.Candidate.TokenCount()
	gateBadge := `<span class="badge badge-warn">NOT SIGNIFICANT</span>`
	if res.McNemar.Significant {
		gateBadge = fmt.Sprintf(`<span class="badge badge-pass">SIGNIFICANT (p=%.5f)</span>`, res.McNemar.PValue)
	}

	var genChart strings.Builder
	if len(res.Generations) > 0 {
		w, h := 680, 210
		padL, padR, padT, padB := 44, 20, 20, 30
		plotW := w - padL - padR
		plotH := h - padT - padB
		maxG := len(res.Generations) - 1
		if maxG < 1 {
			maxG = 1
		}
		var accPts, fitPts []string
		for i, g := range res.Generations {
			x := float64(padL) + (float64(i)/float64(maxG))*float64(plotW)
			yA := float64(padT) + (1.0-clamp01(g.BestAccuracy))*float64(plotH)
			yF := float64(padT) + (1.0-clamp01(g.BestFitness))*float64(plotH)
			accPts = append(accPts, fmt.Sprintf("%.1f,%.1f", x, yA))
			fitPts = append(fitPts, fmt.Sprintf("%.1f,%.1f", x, yF))
		}
		fmt.Fprintf(&genChart, `<svg viewBox="0 0 %d %d" width="100%%" height="210">`, w, h)
		fmt.Fprintf(&genChart, `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="%s"/>`, strings.Join(fitPts, " "))
		fmt.Fprintf(&genChart, `<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="%s"/>`, strings.Join(accPts, " "))
		for i, g := range res.Generations {
			x := float64(padL) + (float64(i)/float64(maxG))*float64(plotW)
			fmt.Fprintf(&genChart, `<text x="%.1f" y="%d" fill="#93a1b8" font-size="10" font-family="monospace">G%d</text>`, x-6, h-8, g.Generation)
		}
		genChart.WriteString(`</svg>`)
	}

	var matrixHTML strings.Builder
	if res.Matrix != nil && len(res.Matrix.Rows) > 0 {
		matrixHTML.WriteString(`<section class="card"><h2>Cross-Model Transfer Matrix</h2><table><thead><tr><th>Provider</th><th>Model</th><th>Baseline</th><th>Evolved</th><th>Delta</th><th>McNemar p</th><th>P95 (ms)</th><th>Est $/1K</th></tr></thead><tbody>`)
		for _, r := range res.Matrix.Rows {
			if r.Error != "" {
				fmt.Fprintf(&matrixHTML, `<tr><td>%s</td><td>%s</td><td colspan="6">%s</td></tr>`,
					html.EscapeString(r.Provider), html.EscapeString(r.Model), html.EscapeString(r.Error))
				continue
			}
			fmt.Fprintf(&matrixHTML, `<tr><td>%s</td><td>%s</td><td>%.1f%%</td><td>%.1f%%</td><td>%+.1f%%</td><td>%.5f</td><td>%.1f</td><td>$%.4f</td></tr>`,
				html.EscapeString(r.Provider), html.EscapeString(r.Model), r.BaselineAcc*100, r.EvolvedAcc*100,
				r.DeltaAcc*100, r.McNemarPValue, r.EvolvedP95Ms, r.EstCostPer1KCalls)
		}
		matrixHTML.WriteString(`</tbody></table></section>`)
	}

	return fmt.Sprintf(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>promptevolve Report - %s</title>
<style>
  body { margin:0; padding:28px; background:#0b0e14; color:#e6edf7; font-family:Inter,system-ui,sans-serif; font-size:14px; line-height:1.5; }
  .wrap { max-width:1100px; margin:0 auto; display:flex; flex-direction:column; gap:18px; }
  .header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; background:#121722; border:1px solid #232d40; border-radius:10px; padding:16px 20px; }
  .header h1 { margin:0; font-size:18px; }
  .kpis { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }
  .card { background:#121722; border:1px solid #232d40; border-radius:10px; padding:16px 18px; }
  .card h2 { margin:0 0 10px; font-size:15px; }
  .label { color:#93a1b8; font-size:12px; }
  .val { font-family:monospace; font-size:20px; font-weight:600; margin-top:4px; }
  .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .badge-pass { background:rgba(16,185,129,0.16); color:#10b981; border:1px solid rgba(16,185,129,0.4); }
  .badge-warn { background:rgba(245,158,11,0.16); color:#f59e0b; border:1px solid rgba(245,158,11,0.4); }
  table { width:100%%; border-collapse:collapse; font-size:13px; }
  th, td { padding:8px 10px; border-bottom:1px solid #232d40; text-align:left; }
  th { color:#93a1b8; font-size:12px; }
  pre { margin:0; padding:12px; background:#0b0e14; border:1px solid #232d40; border-radius:8px; font-family:monospace; font-size:12.5px; white-space:pre-wrap; word-break:break-word; }
  .two-col { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
  @media (max-width:800px) { .kpis, .two-col { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>promptevolve Optimization Report</h1>
      <div class="label">Run %s | Winner: %s (%s) | Duration: %d ms</div>
    </div>
    %s
  </div>
  <div class="kpis">
    <div class="card"><div class="label">Holdout Accuracy</div><div class="val">%.1f%% -> %.1f%% (%+.1f%%)</div></div>
    <div class="card"><div class="label">Prompt Tokens</div><div class="val">%d -> %d (%+.1f%%)</div><div class="label">Est. $%.2f saved / 1M calls</div></div>
    <div class="card"><div class="label">P95 Latency</div><div class="val">%.1f ms</div></div>
    <div class="card"><div class="label">API Spend</div><div class="val">$%.4f</div></div>
  </div>
  <div class="two-col">
    <section class="card">
      <h2>McNemar Paired Contingency</h2>
      <table>
        <thead><tr><th></th><th>Evolved Pass</th><th>Evolved Fail</th></tr></thead>
        <tbody>
          <tr><td><strong>Baseline Pass</strong></td><td>%d</td><td>%d (regressions)</td></tr>
          <tr><td><strong>Baseline Fail</strong></td><td>%d (gains)</td><td>%d</td></tr>
        </tbody>
      </table>
      <p class="label">Method: %s | chi2=%.4f | p=%.6f | 99%% CI [%+.1f%%, %+.1f%%]</p>
    </section>
    <section class="card">
      <h2>Generation Trajectory (Accuracy &amp; Fitness)</h2>
      %s
    </section>
  </div>
  %s
  <div class="two-col">
    <section class="card"><h2>Baseline Prompt</h2><pre>%s</pre></section>
    <section class="card"><h2>Evolved Prompt</h2><pre>%s</pre></section>
  </div>
</div>
</body>
</html>`,
		html.EscapeString(res.RunID),
		html.EscapeString(res.RunID),
		html.EscapeString(res.Best.Candidate.ID),
		html.EscapeString(res.Best.Candidate.MutationOp),
		res.DurationMs,
		gateBadge,
		baseAcc, bestAcc, deltaAcc,
		baseTok, bestTok, res.TokenDeltaPct, res.EstSavingsPer1MCalls,
		res.BestHoldout.P95LatencyMs,
		res.Usage.EstimatedCostUSD,
		res.McNemar.N11, res.McNemar.N10, res.McNemar.N01, res.McNemar.N00,
		html.EscapeString(res.McNemar.Method), res.McNemar.ChiSquared, res.McNemar.PValue,
		res.Bootstrap.CILower*100, res.Bootstrap.CIUpper*100,
		genChart.String(),
		matrixHTML.String(),
		html.EscapeString(res.Baseline.Candidate.Render()),
		html.EscapeString(res.Best.Candidate.Render()),
	)
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
