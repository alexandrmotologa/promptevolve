package bootstrapper

import (
	"fmt"
	"sort"
	"strings"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
)

// FailureCase captures a validation failure paired with its original Example metadata.
type FailureCase struct {
	Example evaluator.Example
	Result  evaluator.SampleResult
}

// FailureCluster groups failures sharing a root-cause pattern for mutator guidance.
type FailureCluster struct {
	Category string        `json:"category"`
	Count    int           `json:"count"`
	Examples []FailureCase `json:"examples"`
}

// CollectFailures extracts all failed evaluation items from an EvalReport.
func CollectFailures(examples []evaluator.Example, report evaluator.EvalReport) []FailureCase {
	byID := make(map[string]evaluator.Example, len(examples))
	for _, ex := range examples {
		byID[ex.ID] = ex
	}
	var failures []FailureCase
	for i, res := range report.Results {
		if res.Passed {
			continue
		}
		ex, ok := byID[res.ExampleID]
		if !ok && i < len(examples) {
			ex = examples[i]
		}
		failures = append(failures, FailureCase{Example: ex, Result: res})
	}
	return failures
}

// ClusterFailures categorizes validation failures by root-cause pattern descending by frequency.
func ClusterFailures(failures []FailureCase) []FailureCluster {
	if len(failures) == 0 {
		return nil
	}
	buckets := make(map[string][]FailureCase)
	for _, f := range failures {
		cat := classifyFailureReason(f.Result)
		buckets[cat] = append(buckets[cat], f)
	}
	clusters := make([]FailureCluster, 0, len(buckets))
	for cat, list := range buckets {
		clusters = append(clusters, FailureCluster{
			Category: cat,
			Count:    len(list),
			Examples: list,
		})
	}
	sort.Slice(clusters, func(i, j int) bool {
		if clusters[i].Count != clusters[j].Count {
			return clusters[i].Count > clusters[j].Count
		}
		return clusters[i].Category < clusters[j].Category
	})
	return clusters
}

// FormatClusterSummary renders a concise failure-cluster report for mutation prompts.
func FormatClusterSummary(clusters []FailureCluster, maxExamples int) string {
	if len(clusters) == 0 {
		return "No validation failures observed; strip redundant tokens while preserving accuracy."
	}
	if maxExamples <= 0 {
		maxExamples = 4
	}
	var sb strings.Builder
	sb.WriteString("Failure Clusters (by frequency):\n")
	for _, cl := range clusters {
		fmt.Fprintf(&sb, "- %s: %d cases\n", cl.Category, cl.Count)
	}
	sb.WriteString("\nRepresentative Failures:\n")
	emitted := 0
	for _, cl := range clusters {
		for _, f := range cl.Examples {
			if emitted >= maxExamples {
				return sb.String()
			}
			emitted++
			fmt.Fprintf(&sb, "Failure %d [%s]:\n  Input: %s\n  Expected: %s\n  Actual: %s\n  Reason: %s\n",
				emitted, cl.Category,
				clipText(f.Example.Input, 220),
				clipText(f.Example.Expected, 160),
				clipText(f.Result.Actual, 160),
				clipText(f.Result.Reason, 140))
		}
	}
	return sb.String()
}

func classifyFailureReason(res evaluator.SampleResult) string {
	if res.Error != "" {
		return "api_or_timeout_error"
	}
	r := strings.ToLower(res.Reason)
	switch {
	case strings.Contains(r, "not valid json") || strings.Contains(r, "invalid json"):
		return "invalid_json_format"
	case strings.Contains(r, "missing required field"):
		return "missing_schema_field"
	case strings.Contains(r, "not in enum") || strings.Contains(r, "expected type"):
		return "schema_type_or_enum_error"
	case strings.Contains(r, "unexpected additional property"):
		return "extra_json_property"
	case strings.Contains(r, "regex"):
		return "regex_extraction_miss"
	case strings.Contains(r, "semantic"):
		return "semantic_drift"
	case strings.Contains(r, "hard gate"):
		return "composite_hard_gate"
	default:
		return "value_mismatch"
	}
}

func clipText(s string, maxChars int) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= maxChars {
		return s
	}
	return string(runes[:maxChars]) + "..."
}
