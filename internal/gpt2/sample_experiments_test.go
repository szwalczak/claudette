package gpt2

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"
	"testing"
	"time"

	"llm/internal/gpt"
	"llm/internal/gpt2/gpt2test"
	"llm/internal/safetensors"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// costPrompts are the lengths of the prompts after which TestGPT2SampleCost
// times the first id and the steps: 1, the post's 7, and the starts of the
// bands of TestGenerateCost in tasks/09-inference.md, whose 32 steps reach
// the windows 256, 512 and 1024. At 1024 only the first id is timed, since
// the next is a shift.
var costPrompts = []int{1, 7, 224, 480, 992, 1024}

// costSteps is how many steps TestGPT2SampleCost times after a prefill.
const costSteps = 32

// TestGPT2SampleCost is step 5's measurement (D6 of tasks/10-gpt2.md): what
// cmd/sample -gpt2 waits for before its first id, and the time of an id
// against the window's length, on GPT-2's weights and on the random ones that
// gpt.New draws at its shape, which phase 9 timed (steps 6 and 7 of
// tasks/09-inference.md). It logs:
//   - the parts of Load, run as Load runs them, each timed: opening the four
//     files, ReadConfig, ReadGPT2, safetensors.Read of the header, gpt.New and
//     ReadWeights
//   - the transpose of H, which a sample's first range makes, alone: the
//     first, which allocates Hᵀ as cmd/sample's does, and a second into it
//   - for each prompt of costPrompts' lengths, of random ids, the first id of
//     Generate, plain: the transpose, the prefill and a draw; and the mean of
//     the costSteps steps after it, at the windows n + 1 … n + 32
//
// The same model is timed twice, with gpt.New's weights and then with
// GPT-2's, so that only the numbers differ. Skips without GPT-2's files. About
// 17 s and 4.4 GB, the prefill of 1024 rows included:
//
//	go test -v -run TestGPT2SampleCost ./internal/gpt2
func TestGPT2SampleCost(t *testing.T) {
	testutil.Experiment(t)
	began := time.Now()
	files := map[string]*os.File{}
	for _, name := range sources {
		f, err := os.Open(gpt2test.Path(testutil.DataDir, name))
		if errors.Is(err, fs.ErrNotExist) {
			t.Skipf("%v (run go run ./cmd/fetch %s)", err, strings.Join(sources, " "))
		}
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		files[name] = f
	}
	part := func(name string) {
		t.Logf("  %-28s %8.1f ms", name, float64(time.Since(began).Microseconds())/1000)
		began = time.Now()
	}
	t.Log("the parts of Load:")
	part("opening the four files")
	c, err := ReadConfig(files["gpt2-config"])
	if err != nil {
		t.Fatal(err)
	}
	part("ReadConfig")
	if _, err := tokenizer.ReadGPT2(files["gpt2-vocab"], files["gpt2-merges"]); err != nil {
		t.Fatal(err)
	}
	part("tokenizer.ReadGPT2")
	st, err := files["gpt2"].Stat()
	if err != nil {
		t.Fatal(err)
	}
	f, err := safetensors.Read(files["gpt2"], st.Size())
	if err != nil {
		t.Fatal(err)
	}
	part("safetensors.Read")
	m := gpt.New(c, tensor.NewRNG(1))
	part("gpt.New")
	random := sampleCost(t, m)
	began = time.Now()
	if err := ReadWeights(f, m); err != nil {
		t.Fatal(err)
	}
	part("ReadWeights")
	trained := sampleCost(t, m)

	step := func(x float64) string { // a step of 0 is not timed
		if x == 0 {
			return "-"
		}
		return fmt.Sprintf("%.2f", x)
	}
	t.Log("the first id after a prompt of n ids, and an id, the mean of the steps after it, in ms:")
	t.Logf("%8s %18s %8s %18s %8s", "n", "random: first id", "an id", "GPT-2: first id", "an id")
	for i, n := range costPrompts {
		t.Logf("%8d %18.1f %8s %18.1f %8s", n, random[i][0], step(random[i][1]), trained[i][0], step(trained[i][1]))
	}
}

// sampleCost logs the transpose of m's head, the first alone and a second
// into the first's tensor, and returns, for each length n of costPrompts, the
// time of Generate's first id after a prompt of n random ids, and the mean
// time of the costSteps ids after it, or 0 at n + costSteps > T, both in ms.
// An id's time runs from the last one's arrival to its own.
func sampleCost(t *testing.T, m *gpt.Model) [][2]float64 {
	t.Helper()
	start := time.Now()
	hT := tensor.TransposeInto(nil, m.Head.W)
	first := time.Since(start)
	start = time.Now()
	tensor.TransposeInto(hT, m.Head.W)
	t.Logf("  the transpose of H: %.1f ms, then %.1f ms into the same tensor",
		float64(first.Microseconds())/1000, float64(time.Since(start).Microseconds())/1000)
	text := testutil.RandomText(tensor.NewRNG(2), m.Config.T, m.Config.V)
	var times [][2]float64
	for _, n := range costPrompts {
		steps := costSteps
		if n+steps > m.Config.T {
			steps = 0
		}
		var row [2]float64
		k, last := 0, time.Now()
		for range m.Generate(tensor.NewRNG(3), text[:n], nil) {
			now := time.Now()
			if k == 0 {
				row[0] = float64(now.Sub(last).Microseconds()) / 1000
			} else {
				row[1] += float64(now.Sub(last).Microseconds()) / 1000 / float64(steps)
			}
			if k++; k > steps {
				break
			}
			last = now
		}
		times = append(times, row)
	}
	return times
}
