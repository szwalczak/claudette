package symmetry

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
)

// Step 1 of tasks/12c-symmetry.md on the checkpoints of phases 8 and 12
// (D6): each head's balance at the end of a run against what decay alone,
// or gradient flow, predicts from the run's start and its schedule. The
// predictions come from the recipe, the schedule and the initialization
// alone (TestBalancePredictions), the measurement from the checkpoint's
// weights (TestBalanceCheckpoints).

// ckptCase is a checkpoint of step 1: its file under testutil.CheckpointDir
// and its name in the report.
type ckptCase struct{ name, file string }

// ckptCases are step 1's checkpoints: phase 8's three seeds of one recipe at
// 1220 steps and its run of 3300, at λ = 0.1; phase 12's full fine-tune of
// GPT-2 and its LoRA, at λ = 0.
var ckptCases = []ckptCase{
	{"base10", "base10.ckpt"},
	{"seed2", "seed2.ckpt"},
	{"seed3", "seed3.ckpt"},
	{"s27", "s27.ckpt"},
	{"final", "phase12/final.ckpt"},
	{"lora", "phase12/lora/lora-lr0.001.ckpt"},
}

// ckptHeader reads the recipe and the step of the checkpoint at path from
// its header (recipe.Run.WriteCheckpoint's format: a magic line, the
// header's length as a uint32, the header's JSON), without its weights.
func ckptHeader(path string) (r recipe.Recipe, step int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return r, 0, err
	}
	defer f.Close()
	const magic = "LLMCKPT1\n"
	head := make([]byte, len(magic)+4)
	if _, err := io.ReadFull(f, head); err != nil || !bytes.HasPrefix(head, []byte(magic)) {
		return r, 0, fmt.Errorf("%s: not a checkpoint (%v)", path, err)
	}
	js := make([]byte, binary.LittleEndian.Uint32(head[len(magic):]))
	if _, err := io.ReadFull(f, js); err != nil {
		return r, 0, fmt.Errorf("%s: the header: %w", path, err)
	}
	var h struct {
		Recipe recipe.Recipe `json:"recipe"`
		Step   int           `json:"step"`
	}
	if err := json.Unmarshal(js, &h); err != nil {
		return r, 0, fmt.Errorf("%s: the header: %w", path, err)
	}
	return h.Recipe, h.Step, nil
}

// prediction is what a checkpoint's run predicts for its pairs before its
// weights are read: the pairs at its start (D_0), their names, and from its
// schedule the rates of its steps, Shrink at its λ, and Σ η_t².
type prediction struct {
	r          recipe.Recipe
	step       int
	start      []Pair
	names      []string
	rates      []float32
	shrink     float64
	sumSquares float64
}

// predict returns c's prediction, or skips t without the checkpoint or its
// corpus, naming the command that writes them. The start is the run's
// initialization drawn again from the recipe's seed by recipe.New; for a
// fine-tune from GPT-2 its heads are GPT-2's own (FromBase copies them), and
// a LoRA's (A, B) New's draw, which FromBase keeps. It fails t for a run at
// dropout > 0, where a mask on a head's output breaks the symmetry
// (derivation 1).
func predict(t *testing.T, c ckptCase) prediction {
	t.Helper()
	path := filepath.Join(testutil.CheckpointDir, c.file)
	r, step, err := ckptHeader(path)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if r.Dropout != 0 {
		t.Fatalf("%s: dropout %v, want 0: a mask on a head's output breaks the symmetry", c.name, r.Dropout)
	}
	corpus, err := recipe.Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, corpus)
	p := prediction{r: r, step: step}
	m := x.Model.(*gpt.Model)
	switch {
	case r.LoRA > 0:
		p.start, p.names = LoRAs(m), loraNames(m)
	case r.Base == "gpt2":
		base, _, err := gpt2.Load(testutil.DataDir)
		if err != nil {
			t.Skip(err)
		}
		p.start, p.names = HeadPairs(Heads(base))
	default:
		p.start, p.names = HeadPairs(Heads(m))
	}
	for s := range step {
		p.rates = append(p.rates, x.TC.LR(s))
		p.sumSquares += float64(p.rates[s]) * float64(p.rates[s])
	}
	p.shrink = Shrink(p.rates, r.WD)
	return p
}

// loraNames names the LoRAs of m as LoRAs orders them: proj.l and out.l.
func loraNames(m *gpt.Model) []string {
	var names []string
	for l := range m.Blocks {
		names = append(names, fmt.Sprintf("proj.%d", l), fmt.Sprintf("out.%d", l))
	}
	return names
}

// kind returns the kind of a pair's name, its part before the first dot:
// values, scores, proj or out.
func kind(name string) string {
	for i, r := range name {
		if r == '.' {
			return name[:i]
		}
	}
	return name
}

// finiteBound returns derivation 5's estimate of the finite step's part of a
// pair's balance over a run, Σ_t η_t²·‖u_t‖² with ‖u_t‖² = C·(1 − β₁)/(1 +
// β₁) for the pair's C entries: ‖U_XᵀU_X − U_Y·U_Yᵀ‖ ≤ ‖U_X‖² + ‖U_Y‖² a
// step, at λ = 0.
func finiteBound(p Pair, sumSquares float64) float64 {
	return sumSquares * float64(p.N*p.K+p.K*p.M) * NoiseShare(0.9)
}

// quantiles returns the least, the median and the largest of xs.
func quantiles(xs []float64) (lo, mid, hi float64) {
	s := slices.Sorted(slices.Values(xs))
	return s[0], s[len(s)/2], s[len(s)-1]
}

// TestBalancePredictions (step 1, predicted first): for each checkpoint,
// from its recipe, its schedule and its start alone, what derivations 2 and
// 5 predict of its balance at its step: decay alone gives D_T = Shrink·D_0
// at λ > 0, and gradient flow D_T = D_0 at λ = 0, whose finite step's part
// is at most about finiteBound. Logged per kind of pair: ‖D_0‖ and the
// finite bound against it. Reads no weights of the checkpoints.
func TestBalancePredictions(t *testing.T) {
	testutil.LongExperiment(t)
	for _, c := range ckptCases {
		t.Run(c.name, func(t *testing.T) {
			p := predict(t, c)
			t.Logf("%s: step %d of %d, λ = %v, Σ η_t = %.4g, Σ η_t² = %.4g, decay alone: D_T = %.4f·D_0",
				c.name, p.step, p.r.Steps, p.r.WD, sum(p.rates), p.sumSquares, p.shrink)
			byKind := map[string][][2]float64{}
			var kinds []string
			for i, q := range p.start {
				k := kind(p.names[i])
				if _, ok := byKind[k]; !ok {
					kinds = append(kinds, k)
				}
				byKind[k] = append(byKind[k], [2]float64{norm(q.Balance()), finiteBound(q, p.sumSquares)})
			}
			for _, k := range kinds {
				var d0, rel []float64
				for _, v := range byKind[k] {
					d0, rel = append(d0, v[0]), append(rel, v[1]/v[0])
				}
				lo, mid, hi := quantiles(d0)
				rlo, rmid, rhi := quantiles(rel)
				t.Logf("  %-6s ×%3d: ‖D_0‖ %.4g / %.4g / %.4g (least / median / largest); finite bound / ‖D_0‖ %.3g / %.3g / %.3g",
					k, len(d0), lo, mid, hi, rlo, rmid, rhi)
			}
		})
	}
}

// sum returns Σ of the rates, in float64.
func sum(rates []float32) float64 {
	var s float64
	for _, r := range rates {
		s += float64(r)
	}
	return s
}

// TestBalanceCheckpoints (step 1, measured): each checkpoint's balance D_T
// at its step, read from its weights (recipe.Resume), against
// TestBalancePredictions' prediction from its start D_0: logged per kind of
// pair, the least, median and largest over its heads (or LoRAs) of
// ‖D_T‖/‖D_0‖, of ‖D_T − Shrink·D_0‖/‖D_0‖, what decay alone leaves
// unexplained, and of its trace's part tr(D_T − Shrink·D_0)/‖D_0‖; at λ = 0
// also ‖D_T − D_0‖ against finiteBound, what AdamW moved beyond the finite
// step. The numbers are a measurement: the test fails only if a checkpoint
// cannot be read.
func TestBalanceCheckpoints(t *testing.T) {
	testutil.LongExperiment(t)
	for _, c := range ckptCases {
		t.Run(c.name, func(t *testing.T) {
			p := predict(t, c)
			x, _, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, c.file), testutil.DataDir)
			if err != nil {
				t.Fatal(err)
			}
			m := x.Model.(*gpt.Model)
			var end []Pair
			if p.r.LoRA > 0 {
				end = LoRAs(m)
			} else {
				end, _ = HeadPairs(Heads(m))
			}
			t.Logf("%s: step %d, λ = %v, decay alone: D_T = %.4f·D_0", c.name, p.step, p.r.WD, p.shrink)
			type row struct{ grow, left, trace, overBound float64 }
			byKind := map[string][]row{}
			var kinds []string
			for i, q := range p.start {
				d0, dt := q.Balance(), end[i].Balance()
				n0 := norm(d0)
				left := make([]float64, len(d0))
				var tr float64
				for j := range d0 {
					left[j] = dt[j] - p.shrink*d0[j]
				}
				for j := range q.K {
					tr += left[j*q.K+j]
				}
				k := kind(p.names[i])
				if _, ok := byKind[k]; !ok {
					kinds = append(kinds, k)
				}
				byKind[k] = append(byKind[k], row{norm(dt) / n0, norm(left) / n0, tr / n0, norm(minus(dt, d0)) / finiteBound(q, p.sumSquares)})
			}
			for _, k := range kinds {
				var grow, left, trace, over []float64
				for _, r := range byKind[k] {
					grow, left, trace, over = append(grow, r.grow), append(left, r.left), append(trace, r.trace), append(over, r.overBound)
				}
				g0, g1, g2 := quantiles(grow)
				l0, l1, l2 := quantiles(left)
				r0, r1, r2 := quantiles(trace)
				t.Logf("  %-6s ×%3d: ‖D_T‖/‖D_0‖ %.3g / %.3g / %.3g; ‖D_T − pred‖/‖D_0‖ %.3g / %.3g / %.3g; its trace /‖D_0‖ %.3g / %.3g / %.3g",
					k, len(grow), g0, g1, g2, l0, l1, l2, r0, r1, r2)
				if p.r.WD == 0 {
					o0, o1, o2 := quantiles(over)
					t.Logf("  %-6s ×%3d: ‖D_T − D_0‖ / finite bound %.3g / %.3g / %.3g", k, len(over), o0, o1, o2)
				}
			}
			if math.IsNaN(p.shrink) {
				t.Fatal("Shrink is NaN")
			}
		})
	}
}
