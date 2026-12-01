package mlp

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/bigram"
	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 10 of tasks/04-mlp.md: overfitting on purpose and
// four cures for it (derivation 8), then the final model of each corpus and
// its test loss (derivation 7).

// overfitModel is the model of step 10 for a vocabulary of v: n = 8, d = 24,
// H = 512, tanh. On Shakespeare it has 133,721 parameters, about 5 per
// character of 3% of the train chunks.
func overfitModel(v int) Config {
	return Config{V: v, Context: 8, Emb: 24, Hidden: 512, Layers: 1, Act: "tanh", Norm: "none"}
}

// TestOverfitting is the experiment of step 10 (derivation 8). The model of
// overfitModel trains on 3% of Shakespeare's train chunks (26 of 894, whole,
// dataset.KeepChunks with the split's seed) for 30,000 steps of B = 64 at a
// constant η = 0.3 (no drop, so that the curves show overfitting and nothing
// else), from D5's start with seed 1 and the batches of seed 2, logged every
// 100 steps. Done-when item 3: it ends with val at least 0.5 nats above train,
// and val rises after a minimum. Then four cures, each from the same seeds (a
// smaller layer has another shape) and logged every 1,000 steps:
//   - early stopping: the lowest val of the log, the model that stopping there
//     would keep;
//   - L2 with λ = 10⁻⁴, 10⁻³, 3·10⁻³, 10⁻², whose time constant 1/(ηλ) is
//     33,333, 3,333, 1,111 and 333 steps;
//   - a smaller hidden layer, H = 128 and 32;
//   - more data, 1, 10, 30 and 100% of the train chunks, which hold the 3%
//     (KeepChunks keeps nested shares).
//
// Each of the first three, at its best, gives a val loss below the one that
// the overfitted run ends with, and more data the lowest of all (done-when
// item 3). For every run the log also has the mean
// entropy of the predictions on val, against the val loss (perCharacter: a
// model that is confidently wrong has an entropy far below its loss), and the
// length ‖w‖ of the weights that L2 decays. The planning simulation: the
// overfitted run ends at 4.94, worse than uniform (ln V = 4.17), after a
// minimum of 2.62 at step 900; H = 128 does not help (4.97) and H = 32 does
// (2.54); λ = 3·10⁻³ is best (2.32), below the bigram counted on all the
// train text (2.46); 100% ends at 1.85.
func TestOverfitting(t *testing.T) {
	testutil.LongExperiment(t)
	const steps, every, fine = 30000, 1000, 100
	c := loadCorpus(t, "shakespeare", 0)
	ids, v, s := c.ids, c.tok.Size(), c.split
	runs := []struct {
		name   string
		frac   float64
		l2     float32
		hidden int
	}{
		{"3%", 0.03, 0, 512}, // the overfitted run, logged every 100 steps
		{"1%", 0.01, 0, 512},
		{"10%", 0.1, 0, 512},
		{"30%", 0.3, 0, 512},
		{"100%", 1, 0, 512},
		{"3%, λ = 1e-4", 0.03, 1e-4, 512},
		{"3%, λ = 1e-3", 0.03, 1e-3, 512},
		{"3%, λ = 3e-3", 0.03, 3e-3, 512},
		{"3%, λ = 1e-2", 0.03, 1e-2, 512},
		{"3%, H = 128", 0.03, 0, 128},
		{"3%, H = 32", 0.03, 0, 32},
	}
	// The runs of each chart, and their names there.
	groups := []struct {
		name, title string
		runs        []int
		labels      []string
	}{
		{"cure-data", "More data: val loss on a share of Shakespeare's train chunks",
			[]int{1, 0, 2, 3, 4}, []string{"1%", "3%", "10%", "30%", "100%"}},
		{"cure-l2", "L2 regularization: val loss on 3% of Shakespeare's train chunks",
			[]int{0, 5, 6, 7, 8}, []string{"λ = 0", "λ = 10⁻⁴", "λ = 10⁻³", "λ = 3·10⁻³", "λ = 10⁻²"}},
		{"cure-hidden", "A smaller hidden layer: val loss on 3% of Shakespeare's train chunks",
			[]int{0, 9, 10}, []string{"H = 512", "H = 128", "H = 32"}},
	}
	type result struct {
		log           []trainer.Point
		params, train int
		entropy, norm float64
	}
	results := make([]result, len(runs))
	t.Run("runs", func(t *testing.T) {
		for i, r := range runs {
			t.Run(r.name, func(t *testing.T) {
				t.Parallel()
				train := dataset.KeepChunks(s.Train, 1000, r.frac, 1)
				cfg := overfitModel(v)
				cfg.Hidden = r.hidden
				m := New(cfg, tensor.NewRNG(1))
				tc := trainer.Config{Batch: 64, Steps: steps, Every: every, LR: optim.Constant(0.3), Seed: 2}
				if i == 0 {
					tc.Every = fine
				}
				log := trainer.Run(m, ids, train, s.Val.List(), optim.NewSGD(m.Params(), 0, r.l2), tc)
				_, entropy := perCharacter(m, ids, s.Val.List())
				h, _ := meanSD(entropy)
				results[i] = result{log, m.NumParams(), train.Len(), h, weightNorm(m)}
			})
		}
	})

	end := func(i int) trainer.Point { return last(results[i].log) }
	lowest := func(i int) trainer.Point {
		return slices.MinFunc(results[i].log, func(a, b trainer.Point) int { return cmp.Compare(a.Val, b.Val) })
	}
	for i, r := range runs {
		res, e, low := results[i], end(i), lowest(i)
		t.Logf("%-13s %6d parameters, %6d train positions (%.2f parameters per character): train %.4f  val %.4f  gap %.4f; "+
			"lowest val %.4f at step %d (train %.4f); val entropy %.4f; ‖w‖ %.1f",
			r.name, res.params, res.train, float64(res.params)/float64(res.train), e.Train, e.Val, e.Val-e.Train,
			low.Val, low.Step, low.Train, res.entropy, res.norm)
	}
	all, _ := baseline(ids, s.Train, s.Val, v)
	few, alpha := baseline(ids, dataset.KeepChunks(s.Train, 1000, 0.03, 1), s.Val, v)
	t.Logf("the counted bigram: val %.4f on all the train chunks, %.4f on 3%% of them (α = %v); uniform: ln V = %.4f",
		all, few, alpha, math.Log(float64(v)))
	t.Logf("‖w‖ at D5's start: %.1f (H = 512)", weightNorm(New(overfitModel(v), tensor.NewRNG(1))))

	over := results[0].log
	x, train, val, uniform := make([]float64, len(over)), make([]float64, len(over)), make([]float64, len(over)), make([]float64, len(over))
	for k, p := range over {
		x[k], train[k], val[k], uniform[k] = float64(p.Step), p.Train, p.Val, math.Log(float64(v))
	}
	chart(t, "overfitting", fmt.Sprintf("Overfitting: %d parameters on 3%% of Shakespeare's train chunks", results[0].params),
		"step", "loss (nats)", x, []plot.Series{
			{Name: fmt.Sprintf("train (all %d positions)", results[0].train), Y: train}, {Name: "val", Y: val}, {Name: "uniform, ln V", Y: uniform}})
	coarse := make([]float64, steps/every+1)
	for k := range coarse {
		coarse[k] = float64(k * every)
	}
	for _, g := range groups {
		var series []plot.Series
		for k, i := range g.runs {
			series = append(series, plot.Series{Name: g.labels[k], Y: valAt(results[i].log, coarse)})
		}
		chart(t, g.name, g.title, "step", "val loss (nats)", coarse, series)
	}

	// Done-when item 3.
	if e := end(0); !(e.Val >= e.Train+0.5) {
		t.Errorf("the overfitted run ends at train %.4f, val %.4f: want val at least 0.5 above train", e.Train, e.Val)
	}
	if e, low := end(0), lowest(0); !(low.Step < e.Step && e.Val > low.Val+0.1) {
		t.Errorf("the overfitted run's val is lowest at step %d (%.4f) and ends at %.4f: want it to rise after a minimum", low.Step, low.Val, e.Val)
	}
	best := func(runs []int) float64 {
		b := math.Inf(1)
		for _, i := range runs {
			b = min(b, end(i).Val)
		}
		return b
	}
	more := end(4).Val // all the train chunks
	for _, cure := range []struct {
		name string
		val  float64
	}{
		{"early stopping", lowest(0).Val},
		{"L2", best(groups[1].runs[1:])}, // the runs of a chart after the overfitted one
		{"a smaller hidden layer", best(groups[2].runs[1:])},
	} {
		if !(cure.val < end(0).Val) {
			t.Errorf("%s at its best ends at %.4f, want below the overfitted run's %.4f", cure.name, cure.val, end(0).Val)
		}
		if !(more < cure.val) {
			t.Errorf("more data ends at %.4f, %s at %.4f: want more data the lowest", more, cure.name, cure.val)
		}
	}
}

// TestFinalModels is the end of step 10 (derivation 7). The final model of
// each corpus is the configuration with the lowest val loss of steps 9 and 10,
// GELU with H = 512 (n = 8, d = 16), trained as cmd/mlp trains by default:
// 1.5481 and 1.9054 (step 10's best on all of Shakespeare is behind it). Its
// test loss is read here, after every choice was made on val, and go run
// ./cmd/mlp -act gelu -hidden 512 -test prints the same number. The val loss
// of the best of several models is optimistic, and its test loss is not; and
// test and val are different passages, so the two also differ by the noise of
// both. For each: the mean loss, its standard error with the characters taken
// as independent (s/√N) and by chunks (chunkSE), and test − val against the
// standard error of the difference, √(SE_val² + SE_test²). The counted bigram,
// barely chosen (one α of a grid of eight), shows the difference for a model
// that val did not pick. The prediction: test within ±0.01 of val.
func TestFinalModels(t *testing.T) {
	testutil.LongExperiment(t)
	corpora := bothCorpora(t)
	models := make([]*Model, len(corpora))
	ends := make([]trainer.Point, len(corpora))
	t.Run("runs", func(t *testing.T) {
		for i, c := range corpora {
			t.Run(c.name, func(t *testing.T) {
				t.Parallel()
				cfg := mainModel(c.tok.Size(), "gelu")
				cfg.Hidden = 512
				models[i], ends[i] = trainedModel(c, cfg)
			})
		}
	})
	for i, c := range corpora {
		s, v := c.split, c.tok.Size()
		_, alpha := baseline(c.ids, s.Train, s.Val, v)
		p := bigram.CountAt(dataset.Ints(c.ids), s.Train.List(), v).Probs(alpha)
		for _, model := range []struct {
			name string
			loss func(pos []int) []float64 // the loss of every position of pos
			val  float64                   // the mean val loss, as the model's own code gives it
		}{
			{"the final MLP", func(pos []int) []float64 { loss, _ := perCharacter(models[i], c.ids, pos); return loss }, ends[i].Val},
			{"the counted bigram", func(pos []int) []float64 {
				loss := make([]float64, len(pos))
				for k, t := range pos {
					loss[k] = -math.Log(float64(p.Data[int(c.ids[t-1])*v+int(c.ids[t])]))
				}
				return loss
			}, bigram.NLLAt(p, dataset.Ints(c.ids), s.Val.List())},
		} {
			val, test := model.loss(s.Val.List()), model.loss(s.Test.List())
			mv, sv := meanSD(val)
			mt, st := meanSD(test)
			if !(math.Abs(mv-model.val) <= 1e-9) {
				t.Errorf("%s, %s: the per-character val losses average %v, want %v", c.name, model.name, mv, model.val)
			}
			cv, ct := chunkSE(s.Val.List(), val, 1000), chunkSE(s.Test.List(), test, 1000)
			se := math.Hypot(cv, ct)
			t.Logf("%s, %s: val %.4f (SE %.4f per character, %.4f by chunks), test %.4f (SE %.4f, %.4f); "+
				"test − val %+.4f, %.1f SE of the difference",
				c.name, model.name, mv, sv/math.Sqrt(float64(len(val))), cv, mt, st/math.Sqrt(float64(len(test))), ct, mt-mv, (mt-mv)/se)
			if !(math.Abs(mt-mv) <= 3*se) {
				t.Errorf("%s, %s: test − val = %+.4f, want within 3 standard errors of the difference, %.4f", c.name, model.name, mt-mv, 3*se)
			}
		}
	}
}

// weightNorm returns the length ‖w‖ = √(Σ w²) of the parameters that L2
// decays (optim.Decayed): C, W₁ and W₂, not the biases (derivation 8).
func weightNorm(m *Model) float64 {
	var sum float64
	for _, p := range m.Params() {
		if !optim.Decayed(p) {
			continue
		}
		for _, w := range p.W.Data {
			sum += float64(w) * float64(w)
		}
	}
	return math.Sqrt(sum)
}

// chunkSE returns the standard error of the mean of losses, the losses of the
// positions pos, when the characters of one chunk of the text are correlated
// (derivation 7). With S_c the sum of the n_c losses of chunk c, μ their mean
// and N their number, over the K chunks that pos touches,
//
//	SE² = K/(K−1) · Σ_c (S_c − n_c·μ)² / N²
//
// the variance of a mean of K independent chunks, estimated from their
// spread. For independent characters it is about s/√N; when the characters
// of a chunk move together it is larger.
func chunkSE(pos []int, losses []float64, chunk int) float64 {
	mu, _ := meanSD(losses)
	dev := map[int]float64{} // S_c − n_c·μ, by chunk
	for k, t := range pos {
		dev[t/chunk] += losses[k] - mu
	}
	var sum float64
	for _, d := range dev {
		sum += d * d
	}
	n, k := float64(len(losses)), float64(len(dev))
	return math.Sqrt(k / (k - 1) * sum / (n * n))
}

// TestChunkSE: the losses 1, 1, 3, 3 (μ = 2, s = 1, so s/√N = 0.5 for
// independent characters) in two chunks of two have the standard error of two
// characters, twice that; in four chunks, of four characters but the
// estimate's K/(K−1); two chunks of the same mean have none. The chunks are
// told by position and chunk.
func TestChunkSE(t *testing.T) {
	tests := []struct {
		name   string
		pos    []int
		chunk  int
		losses []float64
		want   float64
	}{
		// S_c − n_c·μ = −2, 2: 2/1 · 8/16.
		{"two chunks, each of one loss", []int{0, 1, 10, 11}, 10, []float64{1, 1, 3, 3}, 1},
		{"two chunks of the same mean", []int{0, 1, 10, 11}, 10, []float64{1, 3, 1, 3}, 0},
		// −1, −1, 1, 1: 4/3 · 4/16.
		{"four chunks of 5", []int{0, 6, 10, 16}, 5, []float64{1, 1, 3, 3}, math.Sqrt(1.0 / 3)},
		// Chunks {0, 1}, {3}, {7}: −2, 1, 1: 3/2 · 6/16.
		{"three chunks of 3, of different sizes", []int{0, 1, 3, 7}, 3, []float64{1, 1, 3, 3}, 0.75},
	}
	for _, tt := range tests {
		if got := chunkSE(tt.pos, tt.losses, tt.chunk); !(math.Abs(got-tt.want) <= 1e-15) {
			t.Errorf("%s: chunkSE = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestWeightNorm: the length of C, W₁ and W₂, and not of the biases.
func TestWeightNorm(t *testing.T) {
	m := New(Config{V: 3, Context: 2, Emb: 2, Hidden: 4, Layers: 1, Act: "tanh", Norm: "none"}, tensor.NewRNG(1))
	for _, p := range m.Params() {
		for i := range p.W.Data {
			p.W.Data[i] = 7
		}
	}
	for _, p := range []*nn.Param{m.Emb.Table, m.Hidden[0].W, m.Out.W} {
		for i := range p.W.Data {
			p.W.Data[i] = 0.5
		}
	}
	// 3·2 + 4·4 + 4·3 = 34 weights.
	if got, want := weightNorm(m), 0.5*math.Sqrt(34); !(math.Abs(got-want) <= 1e-15) {
		t.Errorf("weightNorm = %v, want %v", got, want)
	}
}
