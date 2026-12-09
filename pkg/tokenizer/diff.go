package tokenizer

import "strings"

// DiffLine represents one line in a computed LCS diff.
type DiffLine struct {
	Type string `json:"type"` // "same", "add", "del"
	Text string `json:"text"`
}

// ComputeLineDiff computes a line-level LCS diff between two prompt strings.
func ComputeLineDiff(a, b string) []DiffLine {
	la := strings.Split(strings.ReplaceAll(a, "\r\n", "\n"), "\n")
	lb := strings.Split(strings.ReplaceAll(b, "\r\n", "\n"), "\n")
	m, n := len(la), len(lb)
	dp := make([][]int, m+1)
	for i := range dp {
		dp[i] = make([]int, n+1)
	}
	for i := m - 1; i >= 0; i-- {
		for j := n - 1; j >= 0; j-- {
			if la[i] == lb[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	var out []DiffLine
	i, j := 0, 0
	for i < m && j < n {
		if la[i] == lb[j] {
			out = append(out, DiffLine{Type: "same", Text: la[i]})
			i++
			j++
		} else if dp[i+1][j] >= dp[i][j+1] {
			out = append(out, DiffLine{Type: "del", Text: la[i]})
			i++
		} else {
			out = append(out, DiffLine{Type: "add", Text: lb[j]})
			j++
		}
	}
	for ; i < m; i++ {
		out = append(out, DiffLine{Type: "del", Text: la[i]})
	}
	for ; j < n; j++ {
		out = append(out, DiffLine{Type: "add", Text: lb[j]})
	}
	return out
}
