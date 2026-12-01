package studio

import (
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"testing"

	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// byHand is design note 5 done by hand: n steps of a run, the i-th of which
// (i = 0 … n−1) is step from + i + 1, cut into buckets of k = ⌈n/500⌉
// consecutive steps, the last one partial when k does not divide n, and for
// each the mean of its steps, and the mean and the largest of value(i) over
// them, summed in the order of i.
func byHand(from, n int, value func(i int) float64) (k int, steps, means, largest []float64) {
	k = max(1, int(math.Ceil(float64(n)/500)))
	for lo := 0; lo < n; lo += k {
		hi := min(lo+k, n)
		var step, sum float64
		big := math.Inf(-1)
		for i := lo; i < hi; i++ {
			step, sum, big = step+float64(from+i+1), sum+value(i), max(big, value(i))
		}
		c := float64(hi - lo)
		steps, means, largest = append(steps, step/c), append(means, sum/c), append(largest, big)
	}
	return k, steps, means, largest
}

// TestBuckets is design note 5: the buckets of n steps are at most 500, of
// bucketSize(n) steps, and byHand's to the bit, for values of either sign,
// from step 1 and from after a checkpoint's step (model.base). A loss that is
// not finite makes its bucket's mean so too, and a NaN is its largest.
func TestBuckets(t *testing.T) {
	value := func(i int) float64 { return float64((i*7919)%101-50) / 7 }
	for _, from := range []int{0, 1, 3300} {
		for _, n := range []int{0, 1, 2, 499, 500, 501, 999, 1000, 1001, 2500, 50000, 50001} {
			bs := buckets(from, n, value)
			k, steps, means, largest := byHand(from, n, value)
			if len(bs) != len(steps) || len(bs) > 500 || bucketSize(n) != k {
				t.Errorf("from %d, n = %d: %d buckets of k = %d, want %d of k = %d", from, n, len(bs), bucketSize(n), len(steps), k)
				continue
			}
			for j, b := range bs {
				if b.step != steps[j] || b.mean != means[j] || b.max != largest[j] {
					t.Errorf("from %d, n = %d, bucket %d: %+v, want step %v, mean %v, max %v", from, n, j, b, steps[j], means[j], largest[j])
				}
			}
		}
	}
	bs := buckets(0, 1000, func(i int) float64 {
		if i == 3 {
			return math.NaN()
		}
		return 1
	})
	if b := bs[1]; !math.IsNaN(b.mean) || !math.IsNaN(b.max) || bs[0].mean != 1 || bs[2].mean != 1 {
		t.Errorf("a NaN at step 4: buckets %+v", bs[:3])
	}
}

// isSVG fails t unless chart is XML whose root is svg.
func isSVG(t *testing.T, chart []byte) {
	t.Helper()
	d := xml.NewDecoder(bytes.NewReader(chart))
	root := ""
	for {
		tok, err := d.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("not XML: %v\n%s", err, chart)
		}
		if e, ok := tok.(xml.StartElement); ok && root == "" {
			root = e.Name.Local
		}
	}
	if root != "svg" {
		t.Fatalf("the root is %q, want svg", root)
	}
}

// TestCharts: each chart (D9) is XML, and plot.Lines of its series as they
// are built here from the model's ticks and log, once the model is built,
// once it has trained for 1,001 steps, in buckets of k = 3, the last of two,
// and once a checkpoint of it at step 400 is loaded and resumed, whose ticks
// start at step 401, in buckets of k = 2 (step 12 of tasks/08-tinystories.md).
// The loss chart has the mean minibatch loss of each bucket, train and val at
// every point, and the counted bigram's val loss across the planned steps;
// the norm chart the mean and the largest norm of each bucket, and the
// clipping norm only with one; the rate chart the whole schedule from Build
// on, and the rates of the steps done. Another name is ErrNoChart's, in any
// state.
func TestCharts(t *testing.T) {
	for _, clip := range []float64{0.5, 0} {
		r := small()
		r.Steps, r.Every, r.Clip = 1001, 250, clip
		s, dir := built(t, r)
		c, err := recipe.Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		lr, ends := recipe.New(r, c).TC.LR, []float64{0, 1001}
		baseline, _ := c.Baseline()
		checkpointAt(t, dir, s.ckptDir, "at400", r, 400)
		for _, when := range []string{"ready", "done", "resumed"} {
			switch when {
			case "done":
				if err := s.Train(CPU); err != nil {
					t.Fatal(err)
				}
				wait(t, s, Done)
			case "resumed":
				if err := s.Load("at400"); err != nil {
					t.Fatal(err)
				}
				if err := s.Resume(CPU); err != nil {
					t.Fatal(err)
				}
				wait(t, s, Done)
			}
			m, err := s.snapshot(chart)
			if err != nil {
				t.Fatal(err)
			}
			if from := map[string]int{"ready": 0, "done": 0, "resumed": 400}[when]; m.base != from || m.step() != len(m.ticks)+from {
				t.Fatalf("%s: ticks from step %d to %d, want from %d", when, m.base, m.step(), from)
			}
			ticks := func(f func(trainer.Tick) float64) (k int, x, means, largest []float64) {
				return byHand(m.base, len(m.ticks), func(i int) float64 { return f(m.ticks[i]) })
			}
			k, x, loss, _ := ticks(func(tk trainer.Tick) float64 { return tk.Loss })
			_, _, norm, largest := ticks(func(tk trainer.Tick) float64 { return tk.Norm })
			_, done, rates, _ := ticks(func(tk trainer.Tick) float64 { return float64(tk.LR) })
			_, plan, planned, _ := byHand(0, r.Steps, func(i int) float64 { return float64(lr(i)) })
			var steps, train, val []float64
			for _, p := range m.log {
				steps, train, val = append(steps, float64(p.Step)), append(train, p.Train), append(val, p.Val)
			}
			norms := []plot.Series{{Name: fmt.Sprintf("mean (k = %d)", k), X: x, Y: norm}, {Name: "largest", X: x, Y: largest}}
			if clip > 0 {
				norms = append(norms, plot.Series{Name: "clip", X: ends, Y: []float64{clip, clip}})
			}
			for _, tt := range []struct {
				name, title, y string
				series         []plot.Series
			}{
				{"loss", "Loss", "loss (nats)", []plot.Series{
					{Name: fmt.Sprintf("minibatch (k = %d)", k), X: x, Y: loss},
					{Name: "train", X: steps, Y: train},
					{Name: "val", X: steps, Y: val},
					{Name: "counted bigram, val", X: ends, Y: []float64{baseline, baseline}},
				}},
				{"norm", "Gradient norm, before clipping", "global norm", norms},
				{"rate", "Learning rate", "η", []plot.Series{
					{Name: "schedule", X: plan, Y: planned},
					{Name: "steps done", X: done, Y: rates},
				}},
			} {
				var got, want bytes.Buffer
				if err := s.Chart(&got, tt.name); err != nil {
					t.Fatalf("%s, %s: %v", tt.name, when, err)
				}
				if err := plot.Lines(&want, tt.title, "step", tt.y, nil, tt.series); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(got.Bytes(), want.Bytes()) {
					t.Errorf("%s, clip %v, %s (k = %d): not plot.Lines of the series built here", tt.name, clip, when, k)
				}
				isSVG(t, got.Bytes())
			}
		}
	}
	s := newSession(t, t.TempDir())
	if err := s.Chart(io.Discard, "loss"); !errors.Is(err, ErrState) {
		t.Errorf("Chart before Build = %v, want ErrState", err)
	}
	if err := s.Chart(io.Discard, "grad"); !errors.Is(err, ErrNoChart) {
		t.Errorf("Chart(grad) = %v, want ErrNoChart", err)
	}
}

// TestCompare is D15: the compare chart is plot.Lines of the val losses of
// the runs asked for, in bits per byte, at every point that each logged, one
// line each in the order asked, named by its number, under the title "Val
// loss". It draws up to 8 of the runs that have ended, while the session's
// model trains too. It refuses, with an error that is neither ErrState's nor
// ErrNoChart's (400 in D10), no runs, more than 8, a number that no run has,
// and one asked for twice; in a session where no run has ended, every number.
func TestCompare(t *testing.T) {
	err := newSession(t, t.TempDir()).Compare(io.Discard, []int{1})
	if err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), "compare run 1, want a run that has ended; the session has 0") {
		t.Errorf("Compare(1) of a new session = %v", err)
	}
	s, _ := built(t, small())
	var logs [][]trainer.Point // of each run, once it was done
	for i := range maxCompare + 1 {
		r := small()
		r.Every, r.Seed = 1+i, uint64(i+1) // logs of other lengths, and other losses
		if err := s.Build(r); err != nil {
			t.Fatal(err)
		}
		if err := s.Train(CPU); err != nil {
			t.Fatal(err)
		}
		wait(t, s, Done)
		m, err := s.snapshot(csv)
		if err != nil {
			t.Fatal(err)
		}
		logs = append(logs, m.log)
	}
	if err := s.Build(long()); err != nil {
		t.Fatal(err)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	defer hold(t, s)() // the chart is drawn while the model trains
	for _, runs := range [][]int{{1}, {9, 2}, {1, 2, 3, 4, 5, 6, 7, 8}} {
		var series []plot.Series
		for _, n := range runs {
			var steps, val []float64
			for _, p := range logs[n-1] {
				steps, val = append(steps, float64(p.Step)), append(val, p.Val*s.Status().ValBits)
			}
			series = append(series, plot.Series{Name: fmt.Sprintf("run %d", n), X: steps, Y: val})
		}
		var got, want bytes.Buffer
		if err := s.Compare(&got, runs); err != nil {
			t.Fatalf("Compare(%v) = %v", runs, err)
		}
		if err := plot.Lines(&want, "Val loss", "step", "val loss (bits per byte)", nil, series); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Bytes(), want.Bytes()) {
			t.Errorf("Compare(%v): not plot.Lines of the runs' val losses", runs)
		}
		isSVG(t, got.Bytes())
	}
	for _, tt := range []struct {
		runs []int
		want string
	}{
		{nil, "compare 0 runs, want 1 to 8"},
		{[]int{}, "compare 0 runs, want 1 to 8"},
		{[]int{1, 2, 3, 4, 5, 6, 7, 8, 9}, "compare 9 runs, want 1 to 8"},
		{[]int{10}, "compare run 10, want a run that has ended; the session has 9"},
		{[]int{0}, "compare run 0, want"},
		{[]int{2, -1}, "compare run -1, want"},
		{[]int{3, 4, 3}, "compare run 3 twice"},
	} {
		err := s.Compare(io.Discard, tt.runs)
		if err == nil || errors.Is(err, ErrState) || errors.Is(err, ErrNoChart) || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("Compare(%v) = %v, want an error with %q", tt.runs, err, tt.want)
		}
	}
}

// TestCompareTokens: a run on characters, a run on tokens and one at another V
// have a nat each of its own, so the compare chart scales each log by its run's
// ValBits, which is the status's, and leaves the log as it was (step 11 of
// tasks/07-gpt.md).
func TestCompareTokens(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	tokentest.Files(t, dir, abText, tokensV-1)
	other := smallTokens()
	other.Vocab = tokensV - 1
	s := newSession(t, dir)
	var series []plot.Series
	var bits []float64
	for i, r := range []recipe.Recipe{smallGPT(), smallTokens(), other} {
		if err := s.Build(r); err != nil {
			t.Fatal(err)
		}
		if err := s.Train(CPU); err != nil {
			t.Fatal(err)
		}
		st := wait(t, s, Done)
		if got := st.Runs[i].ValBits; got != st.ValBits {
			t.Errorf("run %d: ValBits = %v, the status's %v", i+1, got, st.ValBits)
		}
		bits = append(bits, st.ValBits)
		m, err := s.snapshot(csv)
		if err != nil {
			t.Fatal(err)
		}
		var steps, val []float64
		for _, p := range m.log {
			steps, val = append(steps, float64(p.Step)), append(val, p.Val*st.ValBits)
		}
		series = append(series, plot.Series{Name: fmt.Sprintf("run %d", i+1), X: steps, Y: val})
	}
	if bits[0] == bits[1] || bits[1] == bits[2] {
		t.Fatalf("bits per nat %v: want each run's own", bits)
	}
	var before, got, want, after bytes.Buffer
	if err := s.WriteCSV(&before); err != nil {
		t.Fatal(err)
	}
	if err := s.Compare(&got, []int{1, 2, 3}); err != nil {
		t.Fatal(err)
	}
	if err := plot.Lines(&want, "Val loss", "step", "val loss (bits per byte)", nil, series); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got.Bytes(), want.Bytes()) {
		t.Error("Compare: not plot.Lines of the runs' val losses in bits per byte")
	}
	if err := s.WriteCSV(&after); err != nil || !bytes.Equal(before.Bytes(), after.Bytes()) {
		t.Errorf("the log after Compare (%v):\n%s\nwant\n%s", err, after.Bytes(), before.Bytes())
	}
}

// BenchmarkChart draws each chart of a run of 50,000 steps, and reports its
// size: the prediction of design note 4 is 20–60 kB for 500 buckets, rendered
// in under 5 ms. The loss chart has 500 buckets, 21 points of train and of val
// and a constant line; the norm chart 500 buckets twice, and its clipping
// line; the rate chart 500 buckets of the schedule and 500 of the steps done.
func BenchmarkChart(b *testing.B) {
	r := small()
	r.Steps, r.Every, r.Clip = 50000, 2500, 0.5
	s := NewSession(testutil.CorpusDir(b, abText), b.TempDir())
	defer s.Close()
	changed, cancel := s.Subscribe()
	defer cancel()
	if err := s.Build(r); err != nil {
		b.Fatal(err)
	}
	if err := s.Train(CPU); err != nil {
		b.Fatal(err)
	}
	for s.Status().State != Done {
		<-changed
	}
	for _, name := range []string{"loss", "norm", "rate"} {
		b.Run(name, func(b *testing.B) {
			var buf bytes.Buffer
			for b.Loop() {
				buf.Reset()
				if err := s.Chart(&buf, name); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(buf.Len())/1000, "kB")
		})
	}
}
