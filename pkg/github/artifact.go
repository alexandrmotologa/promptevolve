package github

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
)

// RenderPromptYAML formats the winning PromptCandidate and statistical metadata as YAML.
func RenderPromptYAML(res evolve.EvolutionResult) string {
	rendered := res.Best.Candidate.Render()
	sum := sha256.Sum256([]byte(rendered))
	digest := hex.EncodeToString(sum[:])

	var sb strings.Builder
	sb.WriteString("schema_version: \"1.0\"\n")
	fmt.Fprintf(&sb, "run_id: %q\n", res.RunID)
	fmt.Fprintf(&sb, "candidate_id: %q\n", res.Best.Candidate.ID)
	fmt.Fprintf(&sb, "mutation_operator: %q\n", res.Best.Candidate.MutationOp)
	fmt.Fprintf(&sb, "generated_at: %q\n", time.Now().UTC().Format(time.RFC3339))
	fmt.Fprintf(&sb, "sha256: %q\n", digest)
	sb.WriteString("metrics:\n")
	fmt.Fprintf(&sb, "  baseline_accuracy: %.4f\n", res.BaselineHoldout.Accuracy)
	fmt.Fprintf(&sb, "  optimized_accuracy: %.4f\n", res.BestHoldout.Accuracy)
	fmt.Fprintf(&sb, "  accuracy_delta: %.4f\n", res.McNemar.DeltaAcc)
	fmt.Fprintf(&sb, "  baseline_tokens: %d\n", res.Baseline.Candidate.TokenCount())
	fmt.Fprintf(&sb, "  optimized_tokens: %d\n", res.Best.Candidate.TokenCount())
	fmt.Fprintf(&sb, "  token_delta_pct: %.2f\n", res.TokenDeltaPct)
	fmt.Fprintf(&sb, "  mcnemar_chi2: %.4f\n", res.McNemar.ChiSquared)
	fmt.Fprintf(&sb, "  mcnemar_p_value: %.8f\n", res.McNemar.PValue)
	fmt.Fprintf(&sb, "  statistically_significant: %t\n", res.McNemar.Significant)
	fmt.Fprintf(&sb, "  bootstrap_ci_lower: %.4f\n", res.Bootstrap.CILower)
	fmt.Fprintf(&sb, "  bootstrap_ci_upper: %.4f\n", res.Bootstrap.CIUpper)

	sb.WriteString("system_prompt: |\n")
	writeYAMLBlock(&sb, res.Best.Candidate.SystemPrompt, "  ")

	if len(res.Best.Candidate.FewShots) == 0 {
		sb.WriteString("few_shots: []\n")
	} else {
		sb.WriteString("few_shots:\n")
		for _, fs := range res.Best.Candidate.FewShots {
			sb.WriteString("  - input: |\n")
			writeYAMLBlock(&sb, fs.Input, "      ")
			if strings.TrimSpace(fs.Reasoning) != "" {
				sb.WriteString("    reasoning: |\n")
				writeYAMLBlock(&sb, fs.Reasoning, "      ")
			}
			sb.WriteString("    output: |\n")
			writeYAMLBlock(&sb, fs.Output, "      ")
		}
	}
	return sb.String()
}

// WritePromptArtifact writes the optimized prompt YAML file to disk.
func WritePromptArtifact(path string, res evolve.EvolutionResult) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("create artifact directory: %w", err)
	}
	return os.WriteFile(path, []byte(RenderPromptYAML(res)), 0o644)
}

func writeYAMLBlock(sb *strings.Builder, text, indent string) {
	norm := strings.ReplaceAll(strings.TrimSpace(text), "\r\n", "\n")
	if norm == "" {
		sb.WriteString(indent)
		sb.WriteByte('\n')
		return
	}
	for _, line := range strings.Split(norm, "\n") {
		sb.WriteString(indent)
		sb.WriteString(line)
		sb.WriteByte('\n')
	}
}

// LoadPromptCandidate reads either a compiled .prompt.yaml artifact or a plain text prompt file.
func LoadPromptCandidate(path string) (evaluator.PromptCandidate, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return evaluator.PromptCandidate{}, fmt.Errorf("read prompt %s: %w", path, err)
	}
	low := strings.ToLower(path)
	if !strings.HasSuffix(low, ".yaml") && !strings.HasSuffix(low, ".yml") {
		return evaluator.PromptCandidate{
			ID:           filepath.Base(path),
			SystemPrompt: string(data),
		}, nil
	}

	cand := evaluator.PromptCandidate{ID: filepath.Base(path)}
	lines := strings.Split(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n")
	var sysBuf []string
	inSys := false
	inFewShots := false
	var curShot *evaluator.FewShot
	shotField := ""
	var shotBuf []string

	flushShotField := func() {
		if curShot == nil || shotField == "" {
			return
		}
		val := strings.TrimSpace(strings.Join(shotBuf, "\n"))
		switch shotField {
		case "input":
			curShot.Input = val
		case "reasoning":
			curShot.Reasoning = val
		case "output":
			curShot.Output = val
		}
		shotField = ""
		shotBuf = nil
	}

	for _, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		indent := len(raw) - len(strings.TrimLeft(raw, " "))

		if indent == 0 {
			if inSys {
				inSys = false
			}
			if inFewShots {
				flushShotField()
				if curShot != nil {
					cand.FewShots = append(cand.FewShots, *curShot)
					curShot = nil
				}
				inFewShots = false
			}
			switch {
			case strings.HasPrefix(trimmed, "candidate_id:"):
				cand.ID = strings.Trim(strings.TrimSpace(strings.TrimPrefix(trimmed, "candidate_id:")), `"`)
			case trimmed == "system_prompt: |":
				inSys = true
			case trimmed == "few_shots:":
				inFewShots = true
			}
			continue
		}

		if inSys {
			if len(raw) >= 2 && raw[:2] == "  " {
				sysBuf = append(sysBuf, raw[2:])
			} else {
				sysBuf = append(sysBuf, trimmed)
			}
			continue
		}

		if inFewShots {
			if strings.HasPrefix(trimmed, "- input: |") {
				flushShotField()
				if curShot != nil {
					cand.FewShots = append(cand.FewShots, *curShot)
				}
				curShot = &evaluator.FewShot{}
				shotField = "input"
				continue
			}
			if indent <= 4 && (trimmed == "reasoning: |" || trimmed == "output: |") {
				flushShotField()
				shotField = strings.TrimSuffix(trimmed, ": |")
				continue
			}
			if len(raw) >= 6 && raw[:6] == "      " {
				shotBuf = append(shotBuf, raw[6:])
			} else if shotField != "" {
				shotBuf = append(shotBuf, trimmed)
			}
		}
	}
	flushShotField()
	if curShot != nil {
		cand.FewShots = append(cand.FewShots, *curShot)
	}
	cand.SystemPrompt = strings.TrimSpace(strings.Join(sysBuf, "\n"))
	return cand, nil
}
