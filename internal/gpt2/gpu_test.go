//go:build darwin || linux

package gpt2

import (
	"errors"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/gpt"
	"llm/internal/gpu"
	"llm/internal/metal"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// GPT-2 on the GPU (step 6 of tasks/10b-gpu.md), against GPT-2 on the CPU,
// within derivation 6's noise floor, which the CPU measures first.

// onGPU is the GPU's model over the package's GPT-2 (realGPT2), made once.
// NewModel moves the weights into the GPU's buffers, where the CPU's tests
// read them too, to the same bits (D8). It is never released, as the package
// keeps its GPT-2.
var onGPU struct {
	once sync.Once
	g    *gpu.Model
	err  error
}

// realGPU returns GPT-2 on the GPU and on the CPU, over the same weights, and
// its tokenizer, or skips t without the files or without Metal (D3).
func realGPU(t *testing.T) (*gpu.Model, *gpt.Model, *tokenizer.BPE) {
	t.Helper()
	m, tok := realGPT2(t)
	onGPU.once.Do(func() {
		ctx, err := gpu.New()
		if err != nil {
			onGPU.err = err
			return
		}
		onGPU.g, onGPU.err = gpu.NewModel(ctx, m)
	})
	if errors.Is(onGPU.err, metal.ErrUnsupported) {
		t.Skip(onGPU.err)
	}
	if onGPU.err != nil {
		t.Fatal(onGPU.err)
	}
	return onGPU.g, m, tok
}

// floorSeed is the seed of the directions in which the floor nudges GPT-2's
// weights.
const floorSeed = 6

// weights are pointers to the W.Data of every parameter of m, the slices
// that testutil.Floor swaps for their nudged copies.
func weights(m *gpt.Model) []*[]float32 {
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	return ws
}

// nudging is a Scorer over a CPU model that also measures derivation 6's
// floor of the logits it gives (tasks/10b-gpu.md): each LogitsAt runs twice,
// by testutil.Floor, with the weights as they are and nudged, and keeps the
// largest Δ. It returns the logits of the weights as they are, its own copy.
type nudging struct {
	m      *gpt.Model
	ws     []*[]float32
	nudged [][]float32
	delta  float64
}

func (n *nudging) Shape() gpt.Config { return n.m.Config }

func (n *nudging) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	z, d := testutil.Floor(n.ws, n.nudged, func() []float32 { return n.m.LogitsAt(ids, t, rows).Data })
	if testutil.Larger(d, n.delta) {
		n.delta = d
	}
	return tensor.FromSlice(z, len(rows), n.m.Config.V)
}

// top2 returns the index of the largest entry of row, the first on a tie, and
// its lead over the second largest, in float64: a greedy decoding's margin.
func top2(row []float32) (best int, lead float64) {
	best = slices.Index(row, slices.Max(row))
	second := math.Inf(-1)
	for j, x := range row {
		if j != best {
			second = max(second, float64(x))
		}
	}
	return best, float64(row[best]) - second
}

// TestGPT2GreedyGPU: the post's greedy text on the GPU (step 6), byte for
// byte, by Forward over the growing window, since every margin of the CPU
// lies above 2·10·Δ (derivation 6). The CPU decodes the post's 40 ids first,
// and its floor is measured on the window of the prompt and the first 39 of
// them, whose rows after the prompt are the rows that pick each id: Δ of
// those 40 rows' logits, and each row's margin, the top logit minus the
// second, logged against 20·Δ. The GPU's last row of each window lies within
// 10·Δ of the CPU's row. Skips without the files or without Metal.
func TestGPT2GreedyGPU(t *testing.T) {
	g, m, tok := realGPU(t)
	ids, err := tok.Encode(postPrompt)
	if err != nil {
		t.Fatal(err)
	}
	prompt, greedy := dataset.Uint16s(ids), &nn.Sampler{Temp: 0, TopP: 1}
	cpu := nn.Take(m.Generate(tensor.NewRNG(1), prompt, greedy), 40)
	window := append(slices.Clone(prompt), cpu[:39]...)
	rows := testutil.Span(len(prompt)-1, len(window))
	start := time.Now()
	ws := weights(m)
	z, delta := testutil.Floor(ws, testutil.Nudged(ws, floorSeed), func() []float32 { return m.LogitsAt(window, len(window), rows).Data })
	t.Logf("the floor of the post's 40 rows: Δ = %.3g, so 10·Δ = %.3g and 20·Δ = %.3g (%v)",
		delta, 10*delta, 20*delta, time.Since(start).Round(time.Millisecond))
	v, least := m.Config.V, math.Inf(1)
	for k := range rows {
		best, lead := top2(z[k*v : (k+1)*v])
		if best != int(cpu[k]) {
			t.Fatalf("id %d: the CPU's argmax %d is not the id %d it decoded", k+1, best, cpu[k])
		}
		least = min(least, lead)
		t.Logf("id %2d: margin %8.4f, %.0f times 20·Δ", k+1, lead, lead/(20*delta))
	}
	t.Logf("the least margin %.4f is %.0f times 20·Δ", least, least/(20*delta))
	if !(least > 20*delta) {
		t.Logf("a margin within 20·Δ: the GPU may pick another id there (derivation 6)")
	}

	start = time.Now()
	text, worst := slices.Clone(prompt), 0.0
	for k := range 40 {
		z1 := g.Forward(text, len(text)).Data
		last := z1[(len(text)-1)*v:]
		if slices.Equal(text, window[:len(text)]) { // the CPU's window so far
			worst = max(worst, testutil.MaxDiff(last, z[k*v:(k+1)*v]))
		}
		best, _ := top2(last)
		text = append(text, uint16(best))
	}
	took := time.Since(start)
	got, err := tok.Decode(dataset.Ints(text))
	if err != nil || got != postText {
		t.Errorf("the GPU's greedy text: %q, %v;\nwant %q", got, err, postText)
	}
	t.Logf("the GPU: 40 ids by Forward over the growing window in %v; the largest error of a row is %.3g, %.3f of 10·Δ",
		took.Round(time.Millisecond), worst, worst/(10*delta))
	if !(worst <= 10*delta) {
		t.Errorf("a row of the GPU %.3g from the CPU's, past 10·Δ = %.3g", worst, 10*delta)
	}
}

// TestLAMBADAGPU: LAMBADA on the GPU (step 6) within derivation 6's count
// and bound. The CPU scores all 5,153 passages first, through nudging, which
// measures Δ on every target row they read and gives each passage's verdict
// and margin: the passages within 20·Δ may change their verdict, and only
// they. n̄ is the mean length of a target, in ids, so the perplexity may move
// by a factor within exp(±20·Δ·n̄). Two passes of the CPU, about 8 minutes,
// and the GPU's. Skips without GPT-2's files or LAMBADA's.
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestLAMBADAGPU$' ./internal/gpt2
func TestLAMBADAGPU(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok, ps := realLAMBADA(t)
	eot, _ := tok.Special(tokenizer.EndOfText)
	targets := 0
	for _, p := range ps {
		targets += len(p.IDs) - p.Context
	}
	mean := float64(targets) / float64(len(ps))
	ws := weights(m)
	n := &nudging{m: m, ws: ws, nudged: testutil.Nudged(ws, floorSeed)} // 0.5 GB of nudged weights
	start := time.Now()
	cpu := ScoreLAMBADA(n, ps, uint16(eot))
	correct, ppl := Metrics(cpu)
	near := 0
	for _, s := range cpu {
		if !(s.Margin > 20*n.delta) {
			near++
		}
	}
	t.Logf("the CPU: %d correct, perplexity %.4f, in %v with the nudged pass", correct, ppl, time.Since(start).Round(time.Second))
	t.Logf("the floor of %d target rows: Δ = %.3g, so 20·Δ = %.3g; %d passages within 20·Δ; n̄ = %.4f ids a target, so the perplexity within ×exp(±%.3g)",
		targets, n.delta, 20*n.delta, near, mean, 20*n.delta*mean)

	g, _, _ := realGPU(t)
	start = time.Now()
	got := ScoreLAMBADA(g, ps, uint16(eot))
	took := time.Since(start)
	gpuCorrect, gpuPPL := Metrics(got)
	turned := 0
	for k, s := range got {
		lp := 20 * n.delta * float64(len(ps[k].IDs)-ps[k].Context) // the NLL's bound: 20·Δ an id
		if !(math.Abs(s.NLL-cpu[k].NLL) <= lp) {
			t.Errorf("passage %d: the GPU's NLL %.6f, the CPU's %.6f, past 20·Δ an id = %.3g", k, s.NLL, cpu[k].NLL, lp)
		}
		if s.Correct != cpu[k].Correct {
			turned++
			t.Logf("passage %d turned: the CPU's margin %.4g, %.2f of 20·Δ", k, cpu[k].Margin, cpu[k].Margin/(20*n.delta))
			if cpu[k].Margin > 20*n.delta {
				t.Errorf("passage %d turned with a margin past 20·Δ", k)
			}
		}
	}
	bound := math.Exp(20 * n.delta * mean)
	t.Logf("the GPU: %d correct, perplexity %.4f, %d passages turned; in %v, %.0f ids a second",
		gpuCorrect, gpuPPL, turned, took.Round(time.Millisecond), float64(targets+contexts(ps))/took.Seconds())
	if !(math.Abs(float64(gpuCorrect-correct)) <= float64(near)) || !(gpuPPL <= ppl*bound && gpuPPL >= ppl/bound) {
		t.Errorf("want %d ± %d correct and a perplexity within %.4f × exp(±%.3g)", correct, near, ppl, 20*n.delta*mean)
	}
}

// contexts is the ids of the passages' contexts.
func contexts(ps []Passage) int {
	n := 0
	for _, p := range ps {
		n += p.Context
	}
	return n
}

// TestGPT2PaddedBatchGPU is TestGPT2PaddedBatch on the GPU: each passage
// scores to its own bits in any batch, whatever the pad, which needs that no
// kernel's order of sums depends on the padded length (step 6). Skips without
// the files or without Metal.
func TestGPT2PaddedBatchGPU(t *testing.T) {
	_, tok, all := realLAMBADA(t)
	g, _, _ := realGPU(t)
	paddedBatch(t, g, tok, all)
}

// TestGPT2EvalCostGPU is TestGPT2EvalCost on the GPU (step 6): GPT-2 scores
// Tiny Shakespeare's val by LossesAt at S = 512, in the same batches, against
// phase 10's 351–352 ids a second at 2.62 GB and its 4.1135 nats an id. D14's
// bar is 1,053 ids a second. The peak is the process's, so it runs alone.
// Skips without GPT-2's files, the corpus or Metal.
//
//	LLM_LONG=1 go test -v -run 'TestGPT2EvalCostGPU$' ./internal/gpt2
func TestGPT2EvalCostGPU(t *testing.T) {
	testutil.LongExperiment(t)
	_, tok := realGPT2(t)
	loaded := testutil.MaxRSS(t)
	g, _, _ := realGPU(t)
	ids, val := shakespeareVal(t, tok)
	nats, rate, _ := evalCost(t, tok, ids, val, loaded, func() []float64 { return g.LossesAt(ids, val, evalStride) })
	t.Logf("the CPU's 4.1135 nats an id at phase 10: %+.2g apart; %.1f times its 351 ids a second", nats-4.1135, rate/351)
	if rate < 1053 {
		t.Logf("D14 of tasks/10b-gpu.md asks for 1,053 ids a second or more")
	}
}
