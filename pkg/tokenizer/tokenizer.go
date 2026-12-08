package tokenizer

import (
	"regexp"
	"strings"
	"unicode"
)

var wordChunkRe = regexp.MustCompile(`[A-Za-z0-9_]+|[^\sA-Za-z0-9_]+`)

// CountTokens estimates BPE token count without loading a multi-megabyte vocabulary table.
// Short common words count as 1 token; longer alphanumeric runs split roughly every 4 characters;
// punctuation and symbols count individually or in short runs.
func CountTokens(text string) int {
	if strings.TrimSpace(text) == "" {
		return 0
	}
	matches := wordChunkRe.FindAllString(text, -1)
	total := 0
	for _, m := range matches {
		runes := []rune(m)
		n := len(runes)
		if n == 0 {
			continue
		}
		if unicode.IsLetter(runes[0]) || unicode.IsDigit(runes[0]) {
			if n <= 4 {
				total++
			} else {
				total += (n + 3) / 4
			}
		} else {
			// Punctuation runs typically split every 1-2 characters in BPE.
			total += (n + 1) / 2
		}
	}
	return total
}

// SplitClauses breaks a system prompt into atomic logical clauses (lines, bullets, or sentences)
// while keeping fenced code blocks intact so ablation pruning does not corrupt examples.
func SplitClauses(text string) []string {
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	var clauses []string
	var codeBuf []string
	inCode := false

	for _, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if strings.HasPrefix(trimmed, "```") {
			if inCode {
				codeBuf = append(codeBuf, raw)
				clauses = append(clauses, strings.Join(codeBuf, "\n"))
				codeBuf = nil
				inCode = false
			} else {
				inCode = true
				codeBuf = []string{raw}
			}
			continue
		}
		if inCode {
			codeBuf = append(codeBuf, raw)
			continue
		}
		if trimmed == "" {
			continue
		}
		// Keep list items or headings as single clauses; split dense prose paragraphs by sentence.
		if isStructuralLine(trimmed) || len(trimmed) < 120 {
			clauses = append(clauses, trimmed)
			continue
		}
		sentences := splitSentences(trimmed)
		clauses = append(clauses, sentences...)
	}
	if len(codeBuf) > 0 {
		clauses = append(clauses, strings.Join(codeBuf, "\n"))
	}
	return clauses
}

// JoinClauses reassembles clauses into a normalized prompt string.
func JoinClauses(clauses []string) string {
	var clean []string
	for _, c := range clauses {
		t := strings.TrimSpace(c)
		if t != "" {
			clean = append(clean, t)
		}
	}
	return strings.Join(clean, "\n")
}

func isStructuralLine(s string) bool {
	if strings.HasPrefix(s, "- ") || strings.HasPrefix(s, "* ") || strings.HasPrefix(s, "#") {
		return true
	}
	if len(s) >= 2 && unicode.IsDigit(rune(s[0])) && (s[1] == '.' || s[1] == ')') {
		return true
	}
	return false
}

func splitSentences(s string) []string {
	var out []string
	start := 0
	runes := []rune(s)
	for i := 0; i < len(runes); i++ {
		ch := runes[i]
		if ch == '.' || ch == '!' || ch == '?' {
			if i+1 == len(runes) || unicode.IsSpace(runes[i+1]) {
				part := strings.TrimSpace(string(runes[start : i+1]))
				if part != "" {
					out = append(out, part)
				}
				start = i + 1
			}
		}
	}
	if start < len(runes) {
		part := strings.TrimSpace(string(runes[start:]))
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}

// NormalizeWords extracts lowercase alphanumeric tokens for TF-IDF and MinHash.
func NormalizeWords(text string) []string {
	var words []string
	var cur strings.Builder
	for _, r := range strings.ToLower(text) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			cur.WriteRune(r)
		} else if cur.Len() > 0 {
			words = append(words, cur.String())
			cur.Reset()
		}
	}
	if cur.Len() > 0 {
		words = append(words, cur.String())
	}
	return words
}

// Shingle returns k-word shingles (falling back to single words if text is shorter than k).
func Shingle(text string, k int) []string {
	words := NormalizeWords(text)
	if len(words) == 0 {
		return nil
	}
	if k <= 1 || len(words) <= k {
		return words
	}
	out := make([]string, 0, len(words)-k+1)
	for i := 0; i <= len(words)-k; i++ {
		out = append(out, strings.Join(words[i:i+k], " "))
	}
	return out
}
