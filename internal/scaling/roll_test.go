package scaling

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
)

// The experiment of step 12 of tasks/11-modern.md: a cache that rolls past T
// (derivation 9), on the wider M with RoPE that step 8 trained, against
// Sample's window and Generate's shift, on the same positions of val.

// valStream returns val's stories as one text, a corpus of c's tokenizer
// whose IDs are the id before val's first run, the <|endoftext|> that ends the
// story before it, then the ids of each run of val in turn, and whose Starts
// are the first ids of its stories there. Val is stories dealt whole, in runs
// of a few consecutive stories with train's and test's between them (D4 of
// tasks/08-tinystories.md), each ending with its <|endoftext|>. So the stream
// reads as the corpus does, a story after another, and a span of it past T is
// val's alone, where a window at the start of a run would read train's ids.
// MeanError and BitsPerNat read it as they read c.
//
// It returns an error unless every run of val begins a story, ends where one
// begins or the text ends, and has an id before it.
func valStream(c *recipe.Corpus) (*recipe.Corpus, error) {
	runs := c.Split.Val.Runs()
	if len(runs) == 0 || runs[0].Lo < 1 {
		return nil, fmt.Errorf("val's runs %v: want at least one, after the text's first id", runs)
	}
	v := &recipe.Corpus{Name: c.Name + "'s val", Unit: c.Unit, Tok: c.Tok, Stories: c.Stories, IDs: []uint16{c.IDs[runs[0].Lo-1]}}
	for _, r := range runs {
		lo, found := slices.BinarySearch(c.Starts, r.Lo)
		hi, ends := slices.BinarySearch(c.Starts, r.Hi)
		if !found || !ends && r.Hi != len(c.IDs) {
			return nil, fmt.Errorf("val's run [%d, %d) does not begin and end with whole stories", r.Lo, r.Hi)
		}
		for _, st := range c.Starts[lo:hi] {
			v.Starts = append(v.Starts, len(v.IDs)+st-r.Lo)
		}
		v.IDs = append(v.IDs, c.IDs[r.Lo:r.Hi]...)
	}
	return v, nil
}

// TestValStream: on a text of 6 stories, of which the 2nd, the 3rd and the
// 5th are val's, the stream is the id before the 2nd, then the three stories,
// with their starts; and no run, a run that cuts a story, or one that starts
// the text, is an error.
func TestValStream(t *testing.T) {
	ids := []uint16{10, 11, 0, 20, 0, 30, 31, 0, 40, 0, 50, 51, 52, 0, 60, 0} // 0 ends each story
	starts := []int{0, 3, 5, 8, 10, 14}
	corpus := func(runs ...dataset.Range) *recipe.Corpus {
		return &recipe.Corpus{IDs: ids, Starts: starts, Split: dataset.Positions{Val: dataset.NewRanges(runs...)}}
	}
	v, err := valStream(corpus(dataset.Range{Lo: 3, Hi: 8}, dataset.Range{Lo: 10, Hi: 14}))
	if err != nil {
		t.Fatal(err)
	}
	if want := []uint16{0, 20, 0, 30, 31, 0, 50, 51, 52, 0}; !slices.Equal(v.IDs, want) {
		t.Errorf("IDs %v, want %v", v.IDs, want)
	}
	if want := []int{1, 3, 6}; !slices.Equal(v.Starts, want) {
		t.Errorf("Starts %v, want %v", v.Starts, want)
	}
	for _, runs := range [][]dataset.Range{nil, {{Lo: 4, Hi: 8}}, {{Lo: 3, Hi: 7}}, {{Lo: 0, Hi: 3}}} {
		if _, err := valStream(corpus(runs...)); err == nil {
			t.Errorf("runs %v: no error", runs)
		}
	}
	if v, err := valStream(corpus(dataset.Range{Lo: 14, Hi: 16})); err != nil || !slices.Equal(v.IDs, []uint16{0, 60, 0}) {
		t.Errorf("the last story: %v, %v", v, err)
	}
}

// rollStarts returns the starts of k spans of t + 1 + m ids spread evenly
// over a text of n ≥ k·(t + 1 + m) ids, so that they do not overlap: span i
// starts at ⌊i·(n − t − 1 − m)/(k − 1)⌋, the first at 0 and the last at the
// end of the text, or at 0 alone at k = 1. Its last m ids, the positions
// a + t + 1 … a + t + m, are what a rolling cache scores past its first window
// of t ids, and the window and the shift score them too.
func rollStarts(n, t, m, k int) []int {
	starts := []int{0}
	for i := 1; i < k; i++ {
		starts = append(starts, i*(n-t-1-m)/(k-1))
	}
	return starts
}

func TestRollStarts(t *testing.T) {
	if got, want := rollStarts(100, 4, 10, 3), []int{0, 42, 85}; !slices.Equal(got, want) {
		t.Errorf("rollStarts(100, 4, 10, 3) = %v, want %v", got, want)
	}
	if got := rollStarts(15, 4, 10, 1); !slices.Equal(got, []int{0}) {
		t.Errorf("rollStarts(15, 4, 10, 1) = %v, want [0]", got)
	}
}

// ropeM returns the wider M with RoPE that step 8 trained (mw85rope.ckpt) and
// val's stories as one text in its tokens (valStream), the subject of step
// 12's experiments. It skips t if the checkpoint is not there, and fails it on
// any other error.
func ropeM(t *testing.T) (*gpt.Model, *recipe.Corpus) {
	t.Helper()
	x, c, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, "phase11", "rope-m", "mw85rope.ckpt"), testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v; step 8's run at M writes mw85rope.ckpt (tasks/11-modern.md)", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	v, err := valStream(c)
	if err != nil {
		t.Fatal(err)
	}
	return x.Model.(*gpt.Model), v
}

// rollWay is one way to read the positions past T: the losses of each, in the
// order of the positions, and the time it took.
type rollWay struct {
	name   string
	losses []float64
	took   time.Duration
}

// TestRolling is step 12's experiment (derivation 9 of tasks/11-modern.md):
// the wider M with RoPE (step 8's mw85rope.ckpt) scores the same positions of
// val past T in three ways, on the CPU:
//   - window: Sample's, the T ids before each position (Losses at S = 1)
//   - shift: Generate's, from a prefill of T ids, a context of T/2 + 1 to T
//     ids (LossesAt at S = T/2, whose windows are the shift's)
//   - roll: Roll's, a band of attention of width T (RollLosses), whose deeper
//     rows keep what the ids that left the window gave them
//
// on 16 spans of T + 1 + 2048 ids spread over val's stories as one text
// (valStream, rollStarts), 32,768 positions in all, each past the first window
// of its span by 1 to 2,048 ids. It logs each way's
// mean loss, each difference paired by position with its standard error by
// stories (recipe.Corpus.MeanError), the same on the positions whose story
// began more than T ids before them, where the window has lost the story's
// start and the band may still hold it, and the differences by distance past
// T, which it draws. About 5 minutes, alone on the machine, most of them
// the window's:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestRolling$' ./internal/scaling
func TestRolling(t *testing.T) {
	testutil.LongExperiment(t)
	m, v := ropeM(t)
	tt, s := m.Config.T, m.Config.LogStride()
	const spans, length = 16, 2048
	if len(v.IDs) < spans*(tt+1+length) {
		t.Fatalf("val's %d ids hold fewer than %d spans of %d", len(v.IDs), spans, tt+1+length)
	}
	starts := rollStarts(len(v.IDs), tt, length, spans)
	var pos, dist []int // the positions scored, and how far past T each is
	for _, a := range starts {
		for d := 1; d <= length; d++ {
			pos, dist = append(pos, a+tt+d), append(dist, d)
		}
	}
	t.Logf("val as one text: %d ids, %d stories; %d positions in %d spans, starting at %v", len(v.IDs), len(v.Starts), len(pos), len(starts), starts)

	ways := []rollWay{{name: "window"}, {name: "shift"}, {name: "roll"}}
	for k, stride := range []int{1, s} {
		start := time.Now()
		ways[k].losses = m.LossesAt(v.IDs, pos, stride)
		ways[k].took = time.Since(start)
	}
	start := time.Now()
	for _, a := range starts {
		losses := m.RollLosses(v.IDs[a : a+tt+1+length])
		ways[2].losses = append(ways[2].losses, losses[tt:]...) // the positions tt + 1 … of the span
	}
	ways[2].took = time.Since(start)
	rollReport(t, v, pos, dist, ways, tt)
}

// rollReport logs TestRolling's analysis of ways, the losses of pos, each
// dist past the first window of T = tt ids of its span: each way's mean, its
// time, and the differences of shift and roll from the window, and of roll
// from shift, paired by position, with their standard errors by stories; the
// same on the positions whose story began more than tt ids before them; and
// the differences from the window by distance, in bins of tt/2 ids, which it
// draws as rolling.svg.
func rollReport(t *testing.T, c *recipe.Corpus, pos, dist []int, ways []rollWay, tt int) {
	t.Helper()
	bpn := c.BitsPerNat(pos)
	for _, w := range ways {
		mean, se := c.MeanError(pos, w.losses)
		t.Logf("%-6s %.5f nats (SE %.4f), %.5f bits a byte, in %v (%.3f ms a position)",
			w.name, mean, se, mean*bpn, w.took.Round(time.Second), w.took.Seconds()*1000/float64(len(pos)))
	}
	all, long := make([]bool, len(pos)), make([]bool, len(pos)) // long: the story began more than tt ids before
	for i, p := range pos {
		story := c.Starts[sort.SearchInts(c.Starts, p+1)-1] // the first id of p's story
		all[i], long[i] = true, p-story > tt
	}
	pairs := [][2]int{{1, 0}, {2, 0}, {2, 1}} // shift − window, roll − window, roll − shift
	for _, part := range []struct {
		name string
		in   []bool
	}{{"all", all}, {fmt.Sprintf("in a story begun more than %d ids before", tt), long}} {
		var lines []string
		var count int
		for _, pr := range pairs {
			var ps []int
			var diffs []float64
			for i, in := range part.in {
				if in {
					ps, diffs = append(ps, pos[i]), append(diffs, ways[pr[0]].losses[i]-ways[pr[1]].losses[i])
				}
			}
			if count = len(ps); count == 0 {
				break
			}
			d, se := c.MeanError(ps, diffs)
			lines = append(lines, fmt.Sprintf("  %-6s − %-6s %+.5f nats, SE %.5f, %+.1f SE", ways[pr[0]].name, ways[pr[1]].name, d, se, d/se))
		}
		t.Logf("%s, %d positions:\n%s", part.name, count, strings.Join(lines, "\n"))
	}

	bin := tt / 2
	bins := (slices.Max(dist) + bin - 1) / bin
	x, sums, counts := make([]float64, bins), make([][]float64, len(ways)), make([]float64, bins)
	for k := range ways {
		sums[k] = make([]float64, bins)
	}
	for i, d := range dist {
		b := (d - 1) / bin
		counts[b]++
		for k, w := range ways {
			sums[k][b] += w.losses[i]
		}
	}
	rows := []string{"  distance past T    window     shift − window    roll − window"}
	series := []plot.Series{{Name: "shift − window"}, {Name: "roll − window"}}
	for b := range bins {
		x[b] = float64(b*bin) + float64(bin+1)/2
		window := sums[0][b] / counts[b]
		for k := range series {
			series[k].Y = append(series[k].Y, sums[k+1][b]/counts[b]-window)
		}
		rows = append(rows, fmt.Sprintf("  %5d … %5d     %.4f        %+.4f          %+.4f", b*bin+1, (b+1)*bin, window, series[0].Y[b], series[1].Y[b]))
	}
	t.Logf("by distance past T, the means of each bin:\n%s", strings.Join(rows, "\n"))
	testutil.DrawChart(t, "rolling", func(w io.Writer) error {
		return plot.Lines(w, "M with RoPE on val past T: the shift and the roll against the window", "ids past T", "loss − window's (nats)", x, series)
	})
}

// TestRollSinks asks why a band does not hurt M (step 12 of
// tasks/11-modern.md): StreamingLLM's models put much of their attention on
// the first ids of a text, its sinks, and fail once a rolling cache drops
// them (Xiao et al. 2023). It runs the wider M with RoPE over 32 windows of T
// ids spread over val's stories as one text (valStream), and logs, for each
// block, where the rows of the window's second half, T/2 … T − 1, put their
// weight, as the mean over heads, rows and windows:
//   - on the window's first position, against 1/(i + 1), a uniform row's
//   - on the <|endoftext|> ids of the window, against their share of the
//     positions that the row reads
//
// A first position far above a uniform row's is a sink that a roll would
// drop; <|endoftext|> ids far above their share are sinks that a band of T
// ids keeps, since TinyStories' stories are shorter than T. A few seconds:
//
//	LLM_LONG=1 go test -v -run 'TestRollSinks$' ./internal/scaling
func TestRollSinks(t *testing.T) {
	testutil.LongExperiment(t)
	m, v := ropeM(t)
	const windows = 32
	tt, eot := m.Config.T, v.IDs[0] // the stream starts with the <|endoftext|> before val's first story
	var ids []uint16
	for _, a := range rollStarts(len(v.IDs), tt-1, 0, windows) {
		ids = append(ids, v.IDs[a:a+tt]...)
	}
	m.Forward(ids, tt)
	rows := []string{"  block   first position   a uniform row's   <|endoftext|>   their share"}
	for l, blk := range m.Blocks {
		var first, uniform, end, share, n float64
		for b := range windows {
			win := ids[b*tt : (b+1)*tt]
			for h := range m.Config.Heads {
				a := blk.Attn.Weights(b, h)
				for i := tt / 2; i < tt; i++ {
					row := a.Data[i*tt : i*tt+i+1]
					first += float64(row[0])
					uniform += 1 / float64(i+1)
					var ends int
					for j, w := range row {
						if win[j] == eot {
							end += float64(w)
							ends++
						}
					}
					share += float64(ends) / float64(i+1)
					n++
				}
			}
		}
		rows = append(rows, fmt.Sprintf("  %5d   %14.4f   %15.4f   %13.4f   %11.4f", l+1, first/n, uniform/n, end/n, share/n))
	}
	t.Logf("where the rows T/2 … T − 1 of %d windows put their weight, the mean over heads:\n%s", windows, strings.Join(rows, "\n"))
}
