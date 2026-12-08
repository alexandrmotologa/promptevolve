package evaluator

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strings"
)

// ExtractJSON strips optional markdown code fences and locates the outermost JSON value.
func ExtractJSON(raw string) string {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "```") {
		lines := strings.Split(s, "\n")
		if len(lines) >= 2 {
			lines = lines[1:]
			if len(lines) > 0 && strings.HasPrefix(strings.TrimSpace(lines[len(lines)-1]), "```") {
				lines = lines[:len(lines)-1]
			}
			s = strings.TrimSpace(strings.Join(lines, "\n"))
		}
	}
	if json.Valid([]byte(s)) {
		return s
	}
	// Fallback: scan for first '{' or '[' and matching closing brace.
	objIdx := strings.IndexByte(s, '{')
	arrIdx := strings.IndexByte(s, '[')
	start := -1
	var openCh, closeCh byte
	switch {
	case objIdx >= 0 && (arrIdx < 0 || objIdx < arrIdx):
		start, openCh, closeCh = objIdx, '{', '}'
	case arrIdx >= 0:
		start, openCh, closeCh = arrIdx, '[', ']'
	default:
		return s
	}
	depth := 0
	inStr := false
	escaped := false
	for i := start; i < len(s); i++ {
		ch := s[i]
		if escaped {
			escaped = false
			continue
		}
		if ch == '\\' && inStr {
			escaped = true
			continue
		}
		if ch == '"' {
			inStr = !inStr
			continue
		}
		if inStr {
			continue
		}
		if ch == openCh {
			depth++
		} else if ch == closeCh {
			depth--
			if depth == 0 {
				candidate := s[start : i+1]
				if json.Valid([]byte(candidate)) {
					return candidate
				}
				return s
			}
		}
	}
	return s
}

// ValidateJSONSchema validates a JSON string against a JSON Schema document (pure Go).
func ValidateJSONSchema(schemaBytes []byte, candidateRaw string) (bool, string) {
	var schema map[string]any
	if err := json.Unmarshal(schemaBytes, &schema); err != nil {
		return false, fmt.Sprintf("invalid schema: %v", err)
	}
	cleaned := ExtractJSON(candidateRaw)
	dec := json.NewDecoder(strings.NewReader(cleaned))
	dec.UseNumber()
	var val any
	if err := dec.Decode(&val); err != nil {
		return false, fmt.Sprintf("invalid json output: %v", err)
	}
	if dec.More() {
		return false, "trailing data after json value"
	}
	if err := validateNode("$", val, schema); err != nil {
		return false, err.Error()
	}
	return true, ""
}

func validateNode(path string, val any, schema map[string]any) error {
	if expectedType, ok := schema["type"].(string); ok {
		if !matchesType(val, expectedType) {
			return fmt.Errorf("%s: expected type %s", path, expectedType)
		}
	}
	if enumList, ok := schema["enum"].([]any); ok {
		matched := false
		for _, item := range enumList {
			if jsonValuesEqual(val, item) {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("%s: value %v not in enum", path, val)
		}
	}
	if cVal, hasConst := schema["const"]; hasConst {
		if !jsonValuesEqual(val, cVal) {
			return fmt.Errorf("%s: value %v does not match const %v", path, val, cVal)
		}
	}

	switch typed := val.(type) {
	case string:
		if minLen, ok := toFloat(schema["minLength"]); ok && float64(len([]rune(typed))) < minLen {
			return fmt.Errorf("%s: string shorter than minLength %.0f", path, minLen)
		}
		if maxLen, ok := toFloat(schema["maxLength"]); ok && float64(len([]rune(typed))) > maxLen {
			return fmt.Errorf("%s: string longer than maxLength %.0f", path, maxLen)
		}
		if pat, ok := schema["pattern"].(string); ok {
			re, err := regexp.Compile(pat)
			if err != nil {
				return fmt.Errorf("%s: invalid schema pattern %q", path, pat)
			}
			if !re.MatchString(typed) {
				return fmt.Errorf("%s: string %q does not match pattern %q", path, typed, pat)
			}
		}
	case json.Number:
		num, err := typed.Float64()
		if err != nil {
			return fmt.Errorf("%s: invalid number", path)
		}
		if minV, ok := toFloat(schema["minimum"]); ok && num < minV {
			return fmt.Errorf("%s: %v < minimum %v", path, num, minV)
		}
		if maxV, ok := toFloat(schema["maximum"]); ok && num > maxV {
			return fmt.Errorf("%s: %v > maximum %v", path, num, maxV)
		}
	case float64:
		if minV, ok := toFloat(schema["minimum"]); ok && typed < minV {
			return fmt.Errorf("%s: %v < minimum %v", path, typed, minV)
		}
		if maxV, ok := toFloat(schema["maximum"]); ok && typed > maxV {
			return fmt.Errorf("%s: %v > maximum %v", path, typed, maxV)
		}
	case map[string]any:
		if reqRaw, ok := schema["required"].([]any); ok {
			for _, r := range reqRaw {
				if reqKey, ok := r.(string); ok {
					if _, exists := typed[reqKey]; !exists {
						return fmt.Errorf("%s: missing required field %q", path, reqKey)
					}
				}
			}
		}
		props, _ := schema["properties"].(map[string]any)
		addProps, hasAdd := schema["additionalProperties"].(bool)
		for k, v := range typed {
			if props != nil {
				if subRaw, ok := props[k]; ok {
					if subSchema, ok := subRaw.(map[string]any); ok {
						if err := validateNode(path+"."+k, v, subSchema); err != nil {
							return err
						}
					}
					continue
				}
			}
			if hasAdd && !addProps {
				return fmt.Errorf("%s: unexpected additional property %q", path, k)
			}
		}
	case []any:
		if minItems, ok := toFloat(schema["minItems"]); ok && float64(len(typed)) < minItems {
			return fmt.Errorf("%s: array length %d < minItems %.0f", path, len(typed), minItems)
		}
		if maxItems, ok := toFloat(schema["maxItems"]); ok && float64(len(typed)) > maxItems {
			return fmt.Errorf("%s: array length %d > maxItems %.0f", path, len(typed), maxItems)
		}
		if itemSchema, ok := schema["items"].(map[string]any); ok {
			for i, item := range typed {
				if err := validateNode(fmt.Sprintf("%s[%d]", path, i), item, itemSchema); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func matchesType(val any, expected string) bool {
	switch expected {
	case "null":
		return val == nil
	case "boolean":
		_, ok := val.(bool)
		return ok
	case "string":
		_, ok := val.(string)
		return ok
	case "object":
		_, ok := val.(map[string]any)
		return ok
	case "array":
		_, ok := val.([]any)
		return ok
	case "number":
		switch val.(type) {
		case json.Number, float64, int, int64:
			return true
		}
		return false
	case "integer":
		switch v := val.(type) {
		case json.Number:
			if _, err := v.Int64(); err == nil {
				return true
			}
			f, err := v.Float64()
			return err == nil && math.Trunc(f) == f
		case float64:
			return math.Trunc(v) == v
		case int, int64:
			return true
		}
		return false
	default:
		return true
	}
}

func toFloat(v any) (float64, bool) {
	switch t := v.(type) {
	case float64:
		return t, true
	case int:
		return float64(t), true
	case json.Number:
		f, err := t.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func jsonValuesEqual(a, b any) bool {
	ba, _ := json.Marshal(a)
	bb, _ := json.Marshal(b)
	return string(ba) == string(bb)
}
