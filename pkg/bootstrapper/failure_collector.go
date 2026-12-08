package bootstrapper

import (
	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
)

// FailureCase captures a validation failure paired with its original Example metadata.
type FailureCase struct {
	Example evaluator.Example
	Result  evaluator.SampleResult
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
