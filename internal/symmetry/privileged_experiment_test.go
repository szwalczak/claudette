package symmetry

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// Step 4 of tasks/12c-symmetry.md on the checkpoints of phases 8, 11 and 12
// and on GPT-2: is a head's basis privileged? Each head's four Gram matrices
// are weighed by derivation 6's ratio against a basis drawn from Haar
// measure, and its value coordinates on val windows by their kurtosis against
// its exact null. The weights are read, not trained (D6).

// privRows is how many rows of val each model's kurtosis reads: whole runs of
// val, each cut to the model's T, until there are this many.
const privRows = 4096

// privDraws is how many rotations a null draws for each k (derivation 6's
// 1,000 a head, drawn once and shared by every head of that k).
const privDraws = 1000

// privCase is a model of step 4: a checkpoint under testutil.CheckpointDir,
// or GPT-2 from data/ when file is "".
type privCase struct{ name, file string }

// privCases are step 4's models: phase 8's S at its ten recipes, its M at two
// lengths, its deeper M and its Polish M and S; phase 11's M with RoPE;
// GPT-2; and phase 12's fine-tune of GPT-2. GPT-2 comes before the fine-tune,
// which is weighed against it head by head.
var privCases = []privCase{
	{"base10", "base10.ckpt"},
	{"seed2", "seed2.ckpt"},
	{"seed3", "seed3.ckpt"},
	{"wd", "wd.ckpt"},
	{"beta2", "beta2.ckpt"},
	{"lr1", "lr1.ckpt"},
	{"lr6", "lr6.ckpt"},
	{"drop", "drop.ckpt"},
	{"v2048", "v2048.ckpt"},
	{"s27", "s27.ckpt"},
	{"pls0", "pls0.ckpt"},
	{"mw20", "mw20.ckpt"},
	{"mw85", "mw85.ckpt"},
	{"md20", "md20.ckpt"},
	{"plm", "plm.ckpt"},
	{"mw85rope", "phase11/rope-m/mw85rope.ckpt"},
	{"gpt2", ""},
	{"final", "phase12/final.ckpt"},
}

// privModel is a model of step 4 as the test reads it: its heads, its val
// windows, and its run's Σ η_t over the steps it took (0 for GPT-2, whose run
// is not ours).
type privModel struct {
	m       *gpt.Model
	windows [][]uint16
	steps   int
	sumRate float64
}

// loadPriv returns c's model, or skips t without its files, naming the
// command that writes them. A checkpoint is read by recipe.Resume, and its val
// is its corpus's. A model without a val of plain text, GPT-2, which has no
// corpus of ours, and the fine-tune, whose corpus is conversations, is read on
// Tiny Shakespeare's val in GPT-2's tokens, the same windows for both.
func loadPriv(t *testing.T, c privCase) privModel {
	t.Helper()
	var p privModel
	if c.file == "" {
		m, _, err := gpt2.Load(testutil.DataDir)
		if err != nil {
			t.Skip(err)
		}
		p.m = m
	} else {
		p = resumePriv(t, c)
	}
	if p.windows == nil {
		corpus, err := recipe.LoadTokens(testutil.DataDir, "shakespeare", recipe.GPT2Tokens)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		p.windows = valWindows(corpus, p.m.Config.T, privRows)
	}
	return p
}

// resumePriv reads the checkpoint of c with its corpus's val windows, none
// for a corpus of conversations, and its schedule's Σ η_t.
func resumePriv(t *testing.T, c privCase) privModel {
	t.Helper()
	x, corpus, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, c.file), testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	p := privModel{m: x.Model.(*gpt.Model), steps: x.TC.From.Step}
	for s := range p.steps {
		p.sumRate += float64(x.TC.LR(s))
	}
	if corpus.Chat == nil {
		p.windows = valWindows(corpus, p.m.Config.T, privRows)
	}
	return p
}

// valWindows returns windows of c's val ids: the first min(len, t) ids of
// every s-th run of val, s the stride that spreads rows rows over all of
// them, until rows rows are taken or the runs end.
func valWindows(c *recipe.Corpus, t, rows int) [][]uint16 {
	runs := c.Split.Val.Runs()
	total := 0
	for _, r := range runs {
		total += min(r.Hi-r.Lo, t)
	}
	stride := max(1, total/rows)
	var ws [][]uint16
	n := 0
	for i := 0; i < len(runs) && n < rows; i += stride {
		r := runs[i]
		w := c.IDs[r.Lo : r.Lo+min(r.Hi-r.Lo, t)]
		ws, n = append(ws, w), n+len(w)
	}
	return ws
}

// privNulls holds one RatioNull for each k that step 4 meets, drawn on first
// use from seed 600 + k.
type privNulls map[int]*RatioNull

// of returns the null of k.
func (z privNulls) of(k int) *RatioNull {
	if z[k] == nil {
		z[k] = NewRatioNull(tensor.NewRNG(600+uint64(k)), k, privDraws)
	}
	return z[k]
}

// kindRow is one kind of Gram matrix of one model, measured: each head's ρ,
// the verdict of their mean, and how many heads fall below the 1% and above
// the 99% of their own nulls.
type kindRow struct {
	rhos       []float64
	v          verdict
	below, top int
}

// measureKind weighs ms by null: their ρs and verdict, and each head's
// place among its own null's draws.
func measureKind(null *RatioNull, ms [][]float64) kindRow {
	row := kindRow{v: against(null, ms)}
	for _, m := range ms {
		r := Ratio(m, null.K)
		draws := slices.Sorted(slices.Values(null.Of(m)))
		lo, hi := draws[len(draws)/100], draws[len(draws)-1-len(draws)/100]
		row.rhos = append(row.rhos, r)
		if r < lo {
			row.below++
		}
		if r > hi {
			row.top++
		}
	}
	return row
}

// privResult is what step 4 keeps of a model for the comparisons after it:
// each head's ρ by kind and the kurtosis of its value coordinates.
type privResult struct {
	rhos  [4][]float64
	kurts []float64
}

// TestPrivileged (step 4): the known answers first, then every model of
// privCases. Known: S's init at seeds 1–3, read on base10's val, gives mean
// value kurtosis KurtosisNull(32) within 4 standard errors of its 48 heads
// (TestRatioInit holds its ratios); base10 with every pair turned by its own
// Haar rotation gives each kind's mean ρ within 4 standard errors of 1, and
// its turned values on val a mean kurtosis within 4 standard errors of the
// null. Measured, per model and kind (S_V, R_O, S_Q, S_K): the mean ρ against
// 1, the least, median and largest ρ, and the heads outside their own null's
// 1% and 99%; with RoPE the scores' ρ_l over the torus's pairs, its O(d_h) ρ
// beside it; the kurtosis of each head's value coordinates and of the stream
// entering each block, against their nulls, and across the heads the
// correlation of ρ(S_V) and of ρ(R_O) with the value kurtosis (written after
// the first run). Then the fine-tune against GPT-2,
// head by head: Δρ relative to ρ, and Δκ. The measurements fail nothing.
func TestPrivileged(t *testing.T) {
	testutil.LongExperiment(t)
	nulls := privNulls{}
	t.Run("init", func(t *testing.T) {
		r, _, err := ckptHeader(filepath.Join(testutil.CheckpointDir, "base10.ckpt"))
		if err != nil {
			t.Skip(err)
		}
		corpus, err := recipe.Load(testutil.DataDir, r)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		windows := valWindows(corpus, r.Context, privRows)
		var kurts []float64
		for seed := uint64(1); seed <= 3; seed++ {
			h, _ := ValueKurtosis(sInit(seed), windows)
			kurts = append(kurts, h...)
		}
		m, se := meanSE(kurts)
		null := KurtosisNull(32)
		t.Logf("S's init, seeds 1–3, %d rows of base10's val: value κ %.4f ± %.4f over %d heads, null %.4f (%+.2f s.e.)", rowsOf(windows), m, se, len(kurts), null, (m-null)/se)
		if !(math.Abs(m-null) <= 4*se) {
			t.Errorf("S's init: mean value κ %.4f ± %.4f, want KurtosisNull %.4f within 4 standard errors", m, se, null)
		}
	})
	t.Run("rotated", func(t *testing.T) {
		p := loadPriv(t, privCases[0])
		rng := tensor.NewRNG(700)
		hs := Heads(p.m)
		for i := range hs {
			for _, q := range []*Pair{&hs[i].Values, &hs[i].Scores} {
				h := Haar(rng, q.K)
				q.Act(h, transpose(h, q.K, q.K))
			}
			hs[i].Put(p.m)
		}
		g := grams(hs)
		null := nulls.of(hs[0].Values.K)
		for i, ms := range g {
			v := against(null, ms)
			t.Logf("base10 turned: %s mean ρ %.4f ± %.4f over %d heads (z = %+.2f)", gramKinds[i], v.mean, v.se, v.n, v.z)
			if !(math.Abs(v.z) <= 4) {
				t.Errorf("base10 turned: %s mean ρ %.4f ± %.4f, want 1 within 4 standard errors", gramKinds[i], v.mean, v.se)
			}
		}
		kurts, _ := ValueKurtosis(p.m, p.windows)
		m, se := meanSE(kurts)
		null32 := KurtosisNull(hs[0].Values.K)
		t.Logf("base10 turned: value κ %.4f ± %.4f over %d heads, null %.4f (%+.2f s.e.)", m, se, len(kurts), null32, (m-null32)/se)
		if !(math.Abs(m-null32) <= 4*se) {
			t.Errorf("base10 turned: mean value κ %.4f ± %.4f, want KurtosisNull %.4f within 4 standard errors", m, se, null32)
		}
	})
	results := map[string]privResult{}
	var summary []string
	for _, c := range privCases {
		t.Run(c.name, func(t *testing.T) {
			p := loadPriv(t, c)
			hs := Heads(p.m)
			k := hs[0].Values.K
			null := nulls.of(k)
			torus := hs[0].Scores.Torus
			g := grams(hs)
			var res privResult
			steps, rate := "–", "–" // GPT-2's run is not ours
			if p.steps > 0 {
				steps, rate = fmt.Sprint(p.steps), fmt.Sprintf("%.2f", p.sumRate)
			}
			cells := []string{c.name, steps, rate}
			for i, ms := range g {
				row := measureKind(null, ms)
				res.rhos[i] = row.rhos
				lo, mid, hi := quantiles(row.rhos)
				t.Logf("%-8s %s ×%3d: mean ρ %.3f ± %.3f (z = %+.1f); %.3f / %.3f / %.3f; below its null's 1%%: %d, above its 99%%: %d",
					c.name, gramKinds[i], len(ms), row.v.mean, row.v.se, row.v.z, lo, mid, hi, row.below, row.top)
				cell := fmt.Sprintf("%.2f (%+.0f)", row.v.mean, row.v.z)
				if torus && i >= 2 {
					pv := pairsAgainst(ms, k)
					t.Logf("%-8s %s on the torus: mean ρ_l %.3f ± %.3f over %d pairs (z = %+.1f); the O(d_h) ρ above is not a symmetry's",
						c.name, gramKinds[i], pv.mean, pv.se, pv.n, pv.z)
					cell = fmt.Sprintf("%.2f (%+.0f) torus", pv.mean, pv.z)
				}
				cells = append(cells, cell)
			}
			kurts, stream := ValueKurtosis(p.m, p.windows)
			res.kurts = kurts
			km, kse := meanSE(kurts)
			klo, kmid, khi := quantiles(kurts)
			var blocks []string
			for _, s := range stream {
				blocks = append(blocks, fmt.Sprintf("%.2f", s))
			}
			t.Logf("%-8s values κ on %d rows of val: mean %.3f ± %.3f, %.3f / %.3f / %.3f, null %.3f; the stream's κ by block (null %.3f): %s",
				c.name, rowsOf(p.windows), km, kse, klo, kmid, khi, KurtosisNull(k), KurtosisNull(p.m.Config.D), strings.Join(blocks, ", "))
			t.Logf("%-8s across the heads, the correlation of ρ(S_V) with the value κ: %+.2f, of ρ(R_O) with it: %+.2f (written after the first run)",
				c.name, correlation(res.rhos[0], kurts), correlation(res.rhos[1], kurts))
			_, smid, _ := quantiles(stream)
			cells = append(cells, fmt.Sprintf("%.3f (%.3f)", kmid, KurtosisNull(k)), fmt.Sprintf("%.2f (%.3f)", smid, KurtosisNull(p.m.Config.D)))
			summary = append(summary, "| "+strings.Join(cells, " | ")+" |")
			results[c.name] = res
		})
	}
	t.Run("final-gpt2", func(t *testing.T) {
		base, ok1 := results["gpt2"]
		ft, ok2 := results["final"]
		if !ok1 || !ok2 {
			t.Skip("GPT-2 or the fine-tune was not measured")
		}
		for i := range gramKinds {
			var rel []float64
			for h := range base.rhos[i] {
				rel = append(rel, math.Abs(ft.rhos[i][h]-base.rhos[i][h])/base.rhos[i][h])
			}
			lo, mid, hi := quantiles(rel)
			t.Logf("final − gpt2, %s ×%d: |Δρ|/ρ %.2g / %.2g / %.2g", gramKinds[i], len(rel), lo, mid, hi)
		}
		var dk []float64
		for h := range base.kurts {
			dk = append(dk, ft.kurts[h]-base.kurts[h])
		}
		m, se := meanSE(dk)
		lo, mid, hi := quantiles(dk)
		t.Logf("final − gpt2, value κ ×%d: Δκ %.3g ± %.3g, %.3g / %.3g / %.3g", len(dk), m, se, lo, mid, hi)
	})
	t.Logf("| model | steps | Σ η_t | S_V | R_O | S_Q | S_K | values κ, median (null) | stream κ, median block (null) |")
	for _, s := range summary {
		t.Log(s)
	}
}

// correlation returns Pearson's r of a and b, of one length.
func correlation(a, b []float64) float64 {
	ma, _ := meanSE(a)
	mb, _ := meanSE(b)
	var ab, aa, bb float64
	for i := range a {
		da, db := a[i]-ma, b[i]-mb
		ab, aa, bb = ab+da*db, aa+da*da, bb+db*db
	}
	return ab / math.Sqrt(aa*bb)
}

// rowsOf returns the number of ids in windows.
func rowsOf(windows [][]uint16) int {
	n := 0
	for _, w := range windows {
		n += len(w)
	}
	return n
}
