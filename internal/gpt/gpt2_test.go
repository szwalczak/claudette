package gpt_test

import (
	"errors"
	"fmt"
	"io/fs"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestGPT2Cache (D7 (4) of tasks/10-gpt2.md): on GPT-2's weights, whose stream
// carries a few entries of |x| ≈ 3,000 among a root mean square of 2 to 17
// (Reference values there), the logits that Generate draws from equal the last
// row of Forward over the same window, to the bit (derivation 6 of
// tasks/09-inference.md). After a prompt of the first n ids of Tiny
// Shakespeare, n = 1, 2, 64, 513 and 1024, the first id is drawn from a prefill
// of n rows, and the second from a step of one row at n + 1, or at n = T from
// the prefill of the shifted window's T/2 + 1 = 513 rows. GPT-2 loads in about
// 3 s and 1.7 GB, and a Forward of 1024 rows keeps 1.5 GB more (D8). Skips
// without GPT-2's files or the corpus, and under the race detector, where it
// takes 87 s and 7.3 GB to run the code that the cache's tests on random
// models run there (phase 9).
func TestGPT2Cache(t *testing.T) {
	if testutil.RaceDetector {
		t.Skip("the race detector: phase 9's tests of the cache run the same code")
	}
	start := time.Now()
	m, tok, err := gpt2.Load(testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	loaded := time.Since(start)
	ids, _ := tok.Encode(testutil.Corpus(t, "shakespeare")[:10_000]) // about 3,000 ids
	text := dataset.Uint16s(ids[:m.Config.T])
	start = time.Now()
	for _, n := range []int{1, 2, 64, 513, 1024} {
		prompt := text[:n]
		want, logits := gpt.ByHand(m, tensor.NewRNG(1), prompt, 2, nil, m.Config.T/2)
		gpt.DrawsAsByHand(t, fmt.Sprintf("a prompt of %d ids", n), m, m.Generate(tensor.NewRNG(1), prompt, nil), want, logits)
	}
	t.Logf("Load %v, the five prompts %v", loaded.Round(time.Millisecond), time.Since(start).Round(time.Millisecond))
}
