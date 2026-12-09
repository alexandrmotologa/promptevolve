//go:build js && wasm

package main

import (
	"context"
	"encoding/json"
	"strings"
	"syscall/js"

	"github.com/alexandrmotologa/promptevolve/pkg/evaluator"
	"github.com/alexandrmotologa/promptevolve/pkg/evolve"
	"github.com/alexandrmotologa/promptevolve/pkg/github"
	"github.com/alexandrmotologa/promptevolve/pkg/stats"
	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

func main() {
	api := js.Global().Get("Object").New()
	api.Set("computeMcNemar", js.FuncOf(jsComputeMcNemar))
	api.Set("validateSchema", js.FuncOf(jsValidateSchema))
	api.Set("scoreOutput", js.FuncOf(jsScoreOutput))
	api.Set("countTokens", js.FuncOf(jsCountTokens))
	api.Set("splitClauses", js.FuncOf(jsSplitClauses))
	api.Set("lineDiff", js.FuncOf(jsLineDiff))
	api.Set("renderYAML", js.FuncOf(jsRenderYAML))
	js.Global().Set("promptevolveWasm", api)

	select {}
}

func jsComputeMcNemar(_ js.Value, args []js.Value) any {
	if len(args) < 2 {
		return marshalErr("expected baselinePassJSON, candidatePassJSON, [alpha]")
	}
	var basePass, candPass []bool
	if err := json.Unmarshal([]byte(args[0].String()), &basePass); err != nil {
		return marshalErr("invalid baseline pass vector: " + err.Error())
	}
	if err := json.Unmarshal([]byte(args[1].String()), &candPass); err != nil {
		return marshalErr("invalid candidate pass vector: " + err.Error())
	}
	alpha := 0.01
	if len(args) >= 3 && args[2].Type() == js.TypeNumber {
		alpha = args[2].Float()
	}

	mc, err := stats.ComputeMcNemar(basePass, candPass, alpha)
	if err != nil {
		return marshalErr(err.Error())
	}
	bs, err := stats.PairedBootstrapCI(basePass, candPass, 2000, 1.0-alpha, 42)
	if err != nil {
		return marshalErr(err.Error())
	}
	return marshalJSON(map[string]any{
		"mcnemar":   mc,
		"bootstrap": bs,
	})
}

func jsValidateSchema(_ js.Value, args []js.Value) any {
	if len(args) < 2 {
		return marshalErr("expected schemaJSON, candidateOutput")
	}
	ok, reason := evaluator.ValidateJSONSchema([]byte(args[0].String()), args[1].String())
	return marshalJSON(map[string]any{
		"valid":  ok,
		"reason": reason,
	})
}

func jsScoreOutput(_ js.Value, args []js.Value) any {
	if len(args) < 4 {
		return marshalErr("expected metricKind, schemaJSON, expected, actual")
	}
	kind := args[0].String()
	schemaStr := args[1].String()
	expected := args[2].String()
	actual := args[3].String()

	var m evaluator.Metric
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "json-schema", "schema":
		m = &evaluator.JSONSchemaMetric{SchemaBytes: []byte(schemaStr)}
	case "semantic":
		m = &evaluator.SemanticMetric{Threshold: 0.65}
	default:
		m = &evaluator.ExactMetric{}
	}
	score, passed, reason := m.Score(context.Background(), evaluator.Example{Expected: expected}, actual)
	return marshalJSON(map[string]any{
		"score":  score,
		"passed": passed,
		"reason": reason,
	})
}

func jsCountTokens(_ js.Value, args []js.Value) any {
	if len(args) < 1 {
		return 0
	}
	return tokenizer.CountTokens(args[0].String())
}

func jsSplitClauses(_ js.Value, args []js.Value) any {
	if len(args) < 1 {
		return "[]"
	}
	return marshalJSON(tokenizer.SplitClauses(args[0].String()))
}

func jsLineDiff(_ js.Value, args []js.Value) any {
	if len(args) < 2 {
		return "[]"
	}
	return marshalJSON(tokenizer.ComputeLineDiff(args[0].String(), args[1].String()))
}

func jsRenderYAML(_ js.Value, args []js.Value) any {
	if len(args) < 1 {
		return ""
	}
	var res evolve.EvolutionResult
	if err := json.Unmarshal([]byte(args[0].String()), &res); err != nil {
		return ""
	}
	return github.RenderPromptYAML(res)
}

func marshalJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

func marshalErr(msg string) string {
	return marshalJSON(map[string]string{"error": msg})
}
