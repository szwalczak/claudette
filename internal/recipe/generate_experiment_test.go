package recipe

import (
	"errors"
	"io/fs"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// resumed returns the run of the checkpoint file name in
// testutil.CheckpointDir, on its corpus in testutil.DataDir, or skips t if
// either is missing: phase 8's runs write the checkpoints
// (tasks/08-tinystories.md), and cmd/fetch and cmd/tokenize the corpora. Any
// other error fails t.
func resumed(t *testing.T, name string) (*Run, *Corpus) {
	t.Helper()
	x, c, err := Resume(filepath.Join(testutil.CheckpointDir, name), testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v; phase 8's run writes %s (tasks/08-tinystories.md)", err, name)
	}
	if err != nil {
		t.Fatal(err)
	}
	return x, c
}

// TestGenerateOnCheckpoints is step 5 of tasks/09-inference.md on trained
// weights: S (s27.ckpt), the wider M (mw85.ckpt) and the Polish M (plm.ckpt), on
// their evaluation prompts, as PrintPrompts draws them: ContinueIDs ids, plain,
// from ContinueSeed. For a prompt of l ids, Generate's first max(T − l, 0) + 1
// ids, of which the last is drawn from a full window, are Sample's, so wherever a
// continuation fits in T, Generate gives phase 8's continuation byte for byte.
// Sample is compared up to the end of each continuation, the <|endoftext|>
// included, or for all its ids if it did not end: the ids after the end are
// not read.
//
// It logs how many continuations pass T, which Reference values left to this
// step: those whose last draw, the <|endoftext|> or the last id, had more than
// T ids before it. Their ids after T are Generate's own (D7). It also logs the
// time of the continuations alone, the ids that Continue drew and the time of
// one (step 6 there), against the 9.9 and 12.2 ms an id of phase 8's reports
// (step 1). Each checkpoint skips without its file or its corpus. Sample
// computes its window again for every id, so the test takes about 3 minutes,
// under LLM_LONG:
//
//	LLM_LONG=1 go test -v -run TestGenerateOnCheckpoints ./internal/recipe
func TestGenerateOnCheckpoints(t *testing.T) {
	testutil.LongExperiment(t)
	for _, name := range []string{"s27.ckpt", "mw85.ckpt", "plm.ckpt"} {
		t.Run(name, func(t *testing.T) {
			x, c := resumed(t, name)
			prompts, err := Prompts(testutil.DataDir, c)
			if err != nil {
				t.Fatal(err)
			}
			m, tt := x.Model, x.Recipe.Context
			start := time.Now()
			past, compared, draws := 0, 0, 0
			var continuing time.Duration // the time of Continue alone
			for k, prompt := range prompts {
				ids, err := c.Prompt(prompt, x.Recipe.Pad())
				if err != nil {
					t.Fatal(err)
				}
				began := time.Now()
				cont, ended := c.Continue(m, tensor.NewRNG(ContinueSeed), ids, ContinueIDs, nil)
				continuing += time.Since(began)
				drawn := len(cont) // the draws that the continuation read
				if ended {
					drawn++
				}
				draws += drawn
				fit := max(tt-len(ids), 0) + 1 // the draws from windows of at most T ids
				if drawn > fit {
					past++
				}
				n := min(drawn, fit)
				want := m.Sample(tensor.NewRNG(ContinueSeed), ids, n, nil)
				if got := nn.Take(m.Generate(tensor.NewRNG(ContinueSeed), ids, nil), n); !slices.Equal(got, want) {
					t.Errorf("prompt %d, %d ids: Generate's first %d ids are %v, Sample's %v", k+1, len(ids), n, got, want)
				}
				compared += n
			}
			t.Logf("%s, T = %d: %d of %d continuations pass T; %d ids compared with Sample, in %v",
				name, tt, past, len(prompts), compared, time.Since(start).Round(time.Second))
			t.Logf("  Continue drew %d ids in %.2f s, %.3f ms an id",
				draws, continuing.Seconds(), continuing.Seconds()*1000/float64(draws))
		})
	}
}
