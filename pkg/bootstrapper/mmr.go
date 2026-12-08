package bootstrapper

import (
	"hash/fnv"
	"math"

	"github.com/alexandrmotologa/promptevolve/pkg/tokenizer"
)

const minHashNumHashes = 64

// MinHashSignature holds a fixed-width signature for fast Jaccard deduplication.
type MinHashSignature [minHashNumHashes]uint64

// ComputeMinHash computes a 64-band MinHash signature over word shingles.
func ComputeMinHash(text string) MinHashSignature {
	var sig MinHashSignature
	for i := range sig {
		sig[i] = math.MaxUint64
	}
	shingles := tokenizer.Shingle(text, 2)
	if len(shingles) == 0 {
		return sig
	}
	for _, sh := range shingles {
		h := fnv.New64a()
		_, _ = h.Write([]byte(sh))
		base := h.Sum64()
		for i := 0; i < minHashNumHashes; i++ {
			val := splitMix64(base ^ (uint64(i+1) * 0x9e3779b97f4a7c15))
			if val < sig[i] {
				sig[i] = val
			}
		}
	}
	return sig
}

// EstimateJaccard estimates Jaccard similarity between two MinHash signatures.
func EstimateJaccard(a, b MinHashSignature) float64 {
	matches := 0
	for i := 0; i < minHashNumHashes; i++ {
		if a[i] == b[i] {
			matches++
		}
	}
	return float64(matches) / float64(minHashNumHashes)
}

func splitMix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// DeduplicateFailures removes near-duplicate failure inputs using MinHash similarity threshold.
func DeduplicateFailures(failures []FailureCase, jaccardThreshold float64) []FailureCase {
	if jaccardThreshold <= 0 {
		jaccardThreshold = 0.85
	}
	var kept []FailureCase
	var sigs []MinHashSignature
	for _, f := range failures {
		sig := ComputeMinHash(f.Example.Input)
		dup := false
		for _, existing := range sigs {
			if EstimateJaccard(sig, existing) >= jaccardThreshold {
				dup = true
				break
			}
		}
		if !dup {
			kept = append(kept, f)
			sigs = append(sigs, sig)
		}
	}
	return kept
}

// SelectMMR selects up to k maximally diverse and representative failures using TF-IDF MMR.
// Relevance is measured as cosine similarity to the failure-set centroid; redundancy penalizes
// similarity to already-selected failures.
func SelectMMR(failures []FailureCase, k int, beta float64) []FailureCase {
	if k <= 0 || len(failures) == 0 {
		return nil
	}
	deduped := DeduplicateFailures(failures, 0.85)
	if len(deduped) <= k {
		return deduped
	}
	if beta <= 0 {
		beta = 0.5
	}

	docs := make([]map[string]float64, len(deduped))
	df := make(map[string]int)
	for i, f := range deduped {
		tokens := tokenizer.Shingle(f.Example.Input, 1)
		tf := make(map[string]float64, len(tokens))
		seen := make(map[string]struct{}, len(tokens))
		for _, tok := range tokens {
			tf[tok]++
			if _, ok := seen[tok]; !ok {
				seen[tok] = struct{}{}
				df[tok]++
			}
		}
		docs[i] = tf
	}

	nDocs := float64(len(deduped))
	centroid := make(map[string]float64)
	for i := range docs {
		for term, count := range docs[i] {
			idf := math.Log(1.0 + nDocs/float64(1+df[term]))
			w := count * idf
			docs[i][term] = w
			centroid[term] += w / nDocs
		}
	}

	selectedIdx := make([]int, 0, k)
	used := make([]bool, len(deduped))

	for len(selectedIdx) < k {
		bestIdx := -1
		bestScore := -math.MaxFloat64
		for i := range deduped {
			if used[i] {
				continue
			}
			rel := sparseCosine(docs[i], centroid)
			maxSim := 0.0
			for _, s := range selectedIdx {
				sim := sparseCosine(docs[i], docs[s])
				if sim > maxSim {
					maxSim = sim
				}
			}
			mmrScore := rel - beta*maxSim
			if mmrScore > bestScore {
				bestScore = mmrScore
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		used[bestIdx] = true
		selectedIdx = append(selectedIdx, bestIdx)
	}

	out := make([]FailureCase, 0, len(selectedIdx))
	for _, idx := range selectedIdx {
		out = append(out, deduped[idx])
	}
	return out
}

func sparseCosine(a, b map[string]float64) float64 {
	var dot, na, nb float64
	for k, va := range a {
		na += va * va
		if vb, ok := b[k]; ok {
			dot += va * vb
		}
	}
	for _, vb := range b {
		nb += vb * vb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
