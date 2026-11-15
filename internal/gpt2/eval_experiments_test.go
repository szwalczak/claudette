//go:build darwin || linux

package gpt2

import (
	"math"
	"runtime"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// evalStride is the stride at which GPT-2 is scored, T/2 (D11 of
// tasks/10-gpt2.md).
const evalStride = 512

// TestGPT2EvalCost is step 6's measurement of done-when 4 of tasks/10-gpt2.md
// (D8): GPT-2 scores the val of Tiny Shakespeare by LossesAt at S = 512, in
// batches of evalWindows, one window of 1024 since step 6c. The corpus is cut
// into phase 4's chunks, each encoded alone by GPT-2's tokenizer, and val
// holds the positions of the val chunks under SegmentSplit, as D11 will read
// them through recipe.LoadTokens. It logs the ids, the positions and their
// runs, the loss in nats and in bits a byte, the time, ids a second, the
// process's peak resident size after the load and after the scoring, and the
// live heap after it, against done-when 4: 340 ids a second or more under
// 4.5 GB. A run of val shorter than S still costs a window of 1024 rows. The
// peak is the process's, so it runs alone. Skips without GPT-2's files or the
// corpus. About 100 s and 2.6 GB:
//
//	LLM_LONG=1 go test -v -run TestGPT2EvalCost ./internal/gpt2
func TestGPT2EvalCost(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok := realGPT2(t)
	segs, _, _ := testutil.Chunks(t, "shakespeare")
	start := time.Now()
	var ids []uint16
	starts := make([]int, len(segs))
	for c, s := range segs {
		starts[c] = len(ids)
		enc, err := tok.Encode(s)
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range enc {
			ids = append(ids, uint16(id))
		}
	}
	split := dataset.SegmentSplit(starts, len(ids), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(1)
	val := split.Val.List()
	runs := len(split.Val.Runs())
	t.Logf("Tiny Shakespeare: %d chunks, %d of GPT-2's ids, encoded in %v; val %d positions in %d runs, %.0f a run",
		len(segs), len(ids), time.Since(start).Round(time.Millisecond), len(val), runs, float64(len(val))/float64(runs))
	loaded := testutil.MaxRSS(t)

	start = time.Now()
	losses := m.LossesAt(ids, val, evalStride)
	took := time.Since(start)
	var sum float64
	for _, l := range losses {
		sum += l
	}
	nats := sum / float64(len(losses))
	bpb, err := tokenizer.BitsPerByte(tok, ids, val, nats)
	if err != nil {
		t.Fatal(err)
	}
	rate, peak := float64(len(val))/took.Seconds(), testutil.MaxRSS(t)
	var heap runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&heap)
	t.Logf("val at S = %d: %.4f nats an id, %.4f bits a byte, perplexity %.2f", evalStride, nats, bpb, math.Exp(nats))
	t.Logf("scored in %v: %.0f ids a second; the process's peak %.2f GB after the load, %.2f GB after the scoring; the live heap after it %.2f GB",
		took.Round(time.Millisecond), rate, float64(loaded)/1e9, float64(peak)/1e9, float64(heap.HeapAlloc)/1e9)
	if rate < 340 || peak >= 4.5e9 {
		t.Logf("done-when 4 asks for 340 ids a second or more under 4.5 GB")
	}
}
