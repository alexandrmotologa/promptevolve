package github

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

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
