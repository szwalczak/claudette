package nn

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

var negInf = float32(math.Inf(-1))

// tieRow has ties at its largest logit (ids 1 and 3) and in its middle (ids 0,
// 5 and 8), a logit of −Inf (id 4), and one 123 below the largest (id 7),
// whose probability rounds to 0 in float32 at τ ≤ 1 and not at τ = 2.
var tieRow = []float32{1, 3, 0.5, 3, negInf, 1, 2, -120, 1}

// randomRows returns n rows of v logits, normal with standard deviation scale.
func randomRows(seed uint64, n, v int, scale float32) [][]float32 {
	rng := tensor.NewRNG(seed)
	rows := make([][]float32, n)
	for i := range rows {
		rows[i] = tensor.Randn(rng, 1, v).Scale(scale).Data
	}
	return rows
}

// TestSamplerPlainIsSoftmaxDraw: a nil Sampler, and τ = 1 with nothing cut
// (TopK 0, V or above V, TopP 1), draw Draw(Softmax(z), u)'s id for every u,
// and their probabilities are Softmax's bits (D2, item 3). This is what keeps
// phase 8's continuations. Besides random u, the u include each running sum
// cⱼ of p and the float64 below it, where a draw at u·M, with M = Σp not
// exactly 1, would give another id than the plain draw at u.
func TestSamplerPlainIsSoftmaxDraw(t *testing.T) {
	rows := [][]float32{{0}, {1, 1}, {-5, 5}, tieRow}
	for _, v := range []int{2, 7, 100, 4096} {
		for _, scale := range []float32{1, 3, 10} {
			rows = append(rows, randomRows(uint64(v), 1, v, scale)[0])
		}
	}
	rng := tensor.NewRNG(2)
	random := []float64{0, math.Nextafter(1, 0)}
	for range 200 {
		random = append(random, rng.Float64())
	}
	for _, z := range rows {
		v := len(z)
		p := Softmax(tensor.FromSlice(slices.Clone(z), 1, v)).Data
		us := slices.Clone(random)
		var c float64
		for _, x := range p[:min(v, 64)] {
			if c += float64(x); c < 1 {
				us = append(us, c, math.Nextafter(c, 0))
			}
		}
		for _, s := range []*Sampler{nil, {Temp: 1, TopP: 1}, {Temp: 1, TopK: v, TopP: 1}, {Temp: 1, TopK: v + 1, TopP: 1}} {
			for _, u := range us {
				if got, want := s.Draw(z, u), Draw(p, u); got != want {
					t.Fatalf("V = %d, %+v: Draw(z, %v) = %d, Draw(Softmax(z), u) = %d", v, s, u, got, want)
				}
			}
			if s == nil {
				continue
			}
			for j := range p {
				if math.Float32bits(s.p[j]) != math.Float32bits(p[j]) {
					t.Fatalf("V = %d, %+v: p[%d] = %v, Softmax's is %v", v, s, j, s.p[j], p[j])
				}
			}
		}
	}
}

// wantShares returns the share of u ∈ [0, 1) for which s.Draw(z, u) gives
// each id, by derivations 2 and 3 computed without a sort: an id's rank is
// the number of ids before it in the order, those of a larger p and those of
// the same p and a smaller id.
//   - Greedy gives the first largest logit for every u.
//   - With nothing cut, Draw(p, u) gives each id pⱼ, and the last positive id
//     also what the rounding of p left below 1 (Draw's contract).
//   - Otherwise each kept id has pⱼ/M, and every other id 0.
func wantShares(z []float32, s Sampler) []float64 {
	v := len(z)
	want := make([]float64, v)
	m := slices.Max(z)
	if s.Temp == 0 {
		want[slices.Index(z, m)] = 1
		return want
	}
	e, p := make([]float64, v), make([]float32, v)
	var sum float64
	for j, x := range z {
		e[j] = math.Exp((float64(x) - float64(m)) / s.Temp)
		sum += e[j]
	}
	for j := range p {
		p[j] = float32(e[j] / sum)
	}
	k := v
	if s.TopK > 0 {
		k = min(k, s.TopK)
	}
	if k == v && s.TopP == 1 {
		last, total := 0, 0.0
		for j, x := range p {
			want[j] = float64(x)
			total += float64(x)
			if x > 0 {
				last = j
			}
		}
		want[last] += 1 - total
		return want
	}
	byRank := make([]int, v)
	for j := range p {
		r := 0
		for i := range p {
			if p[i] > p[j] || p[i] == p[j] && i < j {
				r++
			}
		}
		byRank[r] = j
	}
	var top float64
	for _, j := range byRank[:k] {
		top += float64(p[j])
	}
	n, cum := 0, 0.0
	for n < k && (n == 0 || cum < s.TopP*top) { // the first m ≥ 1 whose sum reaches it
		cum += float64(p[byRank[n]])
		n++
	}
	kept := byRank[:n]
	var mass float64 // in id order
	for j, x := range p {
		if slices.Contains(kept, j) {
			mass += float64(x)
		}
	}
	for _, j := range kept {
		want[j] = float64(p[j]) / mass
	}
	return want
}

// TestSamplerDistribution: each setting draws each id with the probability of
// derivation 3, exactly. Over the grid u = (i + ½)/N, the ids form runs, and a
// run of length L holds N·L ± 1 points, so each share is within 1/N of its
// probability (plus float64 rounding). An id of share 0 must not be drawn at
// all. The rows have ties, and the settings cover τ, k, p and their
// compositions.
func TestSamplerDistribution(t *testing.T) {
	const n = 1_000_000
	rows := []struct {
		name string
		z    []float32
	}{
		{"ties", tieRow},
		{"random", randomRows(3, 1, 12, 2)[0]},
	}
	settings := []Sampler{
		{Temp: 1, TopP: 1},
		{Temp: 0.5, TopP: 1},
		{Temp: 2, TopP: 1},
		{Temp: 0.8, TopK: 100, TopP: 1},
		{Temp: 1, TopK: 100, TopP: 0.9},
		{Temp: 0, TopK: 2, TopP: 0.5},
		{Temp: 1, TopK: 1, TopP: 1},
		{Temp: 1, TopK: 2, TopP: 1},
		{Temp: 1, TopK: 4, TopP: 1},
		{Temp: 1, TopP: 0.3},
		{Temp: 1, TopP: 0.6},
		{Temp: 1, TopP: 0.95},
		{Temp: 0.7, TopK: 5, TopP: 1},
		{Temp: 1, TopK: 4, TopP: 0.8},
		{Temp: 1.5, TopK: 6, TopP: 0.5},
		{Temp: 2, TopP: 0.9},
	}
	for _, row := range rows {
		for _, s := range settings {
			t.Run(fmt.Sprintf("%s/τ=%v,k=%d,p=%v", row.name, s.Temp, s.TopK, s.TopP), func(t *testing.T) {
				t.Parallel()
				want := wantShares(row.z, s)
				counts := make([]int, len(row.z))
				for i := range n {
					counts[s.Draw(row.z, (float64(i)+0.5)/n)]++
				}
				for j, c := range counts {
					share := float64(c) / n
					if want[j] == 0 && c != 0 || !(math.Abs(share-want[j]) <= 1.0/n+1e-12) {
						t.Errorf("id %d: share %.7f of the grid, want %.7f", j, share, want[j])
					}
				}
			})
		}
	}
}

// TestSamplerEdges: the ends of each filter. want is the set of ids drawn over
// a grid of u and both ends of [0, 1), and z must come out as it went in.
func TestSamplerEdges(t *testing.T) {
	// p of (0, 2, 1) at τ = 1: e⁻², 1, e⁻¹ over 1.503, so 0.090, 0.665, 0.245.
	tests := []struct {
		name string
		z    []float32
		s    Sampler
		want []int
	}{
		{"greedy: the first largest logit", []float32{1, 3, 2, 3}, Sampler{TopP: 1}, []int{1}},
		{"greedy ignores the filters", []float32{1, 3, 2, 3}, Sampler{TopK: 3, TopP: 0.1}, []int{1}},
		{"greedy past −Inf", []float32{negInf, -1e30, negInf}, Sampler{TopP: 1}, []int{1}},
		{"greedy at a large spread", []float32{-1e30, 1e30}, Sampler{TopP: 1}, []int{1}},
		{"TopK 1: the most probable id", []float32{0, 2, 1}, Sampler{Temp: 1, TopK: 1, TopP: 1}, []int{1}},
		{"TopK 1: the smaller id of a tie", []float32{1, 3, 2, 3}, Sampler{Temp: 1, TopK: 1, TopP: 1}, []int{1}},
		{"TopK 1 at a high τ", []float32{0, 2, 1}, Sampler{Temp: 100, TopK: 1, TopP: 1}, []int{1}},
		// p of (0, 10⁻⁹) is 0.5 ∓ 2.5·10⁻¹⁰, which both round to float32 0.5.
		{"TopK 1 ties by the rounded p", []float32{0, 1e-9}, Sampler{Temp: 1, TopK: 1, TopP: 1}, []int{0}},
		{"greedy does not", []float32{0, 1e-9}, Sampler{TopP: 1}, []int{1}},
		{"TopP below the largest p keeps one id", []float32{0, 2, 1}, Sampler{Temp: 1, TopP: 0.6}, []int{1}},
		{"TopP just above it keeps two", []float32{0, 2, 1}, Sampler{Temp: 1, TopP: 0.7}, []int{1, 2}},
		// Ten equal ids: the top 4 have a mass of 0.4, and TopP·0.4 rounds to 0
		// at the smallest TopP. The first id is kept all the same.
		{"the smallest TopP keeps one id", make([]float32, 10), Sampler{Temp: 1, TopK: 4, TopP: math.SmallestNonzeroFloat64}, []int{0}},
		{"a tiny τ is greedy", []float32{0, 2, 1}, Sampler{Temp: 1e-300, TopP: 1}, []int{1}},
	}
	us := []float64{0, math.Nextafter(1, 0)}
	for i := range 1000 {
		us = append(us, (float64(i)+0.5)/1000)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			z := slices.Clone(tt.z)
			var drawn []int
			for _, u := range us {
				if id := tt.s.Draw(z, u); !slices.Contains(drawn, id) {
					drawn = append(drawn, id)
				}
			}
			if slices.Sort(drawn); !slices.Equal(drawn, tt.want) {
				t.Errorf("drew ids %v, want %v", drawn, tt.want)
			}
			if !slices.Equal(z, tt.z) {
				t.Errorf("Draw changed the logits %v to %v", tt.z, z)
			}
		})
	}
}

// TestSamplerNeverDrawsProbabilityZero: ids of logit −Inf, at the start, in
// the middle and at the end of rows whose other probabilities may sum below 1
// after rounding, are never drawn, at the largest u below 1 too, where Draw
// falls back to the last positive id.
func TestSamplerNeverDrawsProbabilityZero(t *testing.T) {
	settings := []Sampler{
		{Temp: 1, TopP: 1}, {Temp: 0.5, TopP: 1}, {Temp: 3, TopP: 1}, {TopP: 1},
		{Temp: 1, TopK: 3, TopP: 1}, {Temp: 1, TopP: 0.9}, {Temp: 2, TopK: 9, TopP: 0.99},
	}
	us := []float64{0, 0.5, 0.99999999, math.Nextafter(1, 0)}
	for _, r := range randomRows(4, 50, 7, 2) {
		z := slices.Concat([]float32{negInf}, r[:3], []float32{negInf}, r[3:], []float32{negInf})
		for _, s := range settings {
			for _, u := range us {
				if got := s.Draw(z, u); z[got] == negInf {
					t.Fatalf("%+v: Draw(%v, %v) = %d, a logit of −Inf", s, z, u, got)
				}
			}
		}
	}
}

// keptSet returns the ids that s keeps of z: after a draw on the truncated
// path, those whose entry of the scratch is still positive.
func keptSet(s *Sampler, z []float32) []int {
	s.Draw(z, 0)
	var ids []int
	for j, x := range s.p {
		if x > 0 {
			ids = append(ids, j)
		}
	}
	return ids
}

// TestSamplerTies: the order breaks a tie by the smaller id, so a cut inside a
// group of ties keeps its smallest ids. The large rows have only three
// distinct logits, so that most ids tie: an order that broke ties another
// way would keep other ids.
func TestSamplerTies(t *testing.T) {
	z := []float32{1, 3, 1, 2, 3, 1, 3}
	tests := []struct {
		s    Sampler
		want []int
	}{
		{Sampler{Temp: 1, TopK: 2, TopP: 1}, []int{1, 4}},
		{Sampler{Temp: 1, TopK: 3, TopP: 1}, []int{1, 4, 6}},
		{Sampler{Temp: 1, TopK: 5, TopP: 1}, []int{0, 1, 3, 4, 6}},
		{Sampler{Temp: 0.3, TopK: 6, TopP: 1}, []int{0, 1, 2, 3, 4, 6}},
	}
	for _, tt := range tests {
		if got := keptSet(&tt.s, z); !slices.Equal(got, tt.want) {
			t.Errorf("%+v of %v keeps %v, want %v", tt.s, z, got, tt.want)
		}
	}
	rng := tensor.NewRNG(5)
	for _, v := range []int{50, 300, 2000} {
		z := make([]float32, v)
		for j := range z {
			z[j] = float32(rng.IntN(3))
		}
		for _, s := range []Sampler{{Temp: 1, TopK: v / 2, TopP: 1}, {Temp: 1, TopK: v / 7, TopP: 1}, {Temp: 1, TopP: 0.5}} {
			want := wantShares(z, s)
			var wantIDs []int
			for j, w := range want {
				if w > 0 {
					wantIDs = append(wantIDs, j)
				}
			}
			if got := keptSet(&s, z); !slices.Equal(got, wantIDs) {
				t.Errorf("V = %d, %+v: keeps %d ids, want %d, the smallest of each tie", v, s, len(got), len(wantIDs))
			}
		}
	}
}

// wantOrder returns the ids of p in derivation 3's order by the comparison
// itself: slices.SortFunc of the ids, the sampler's sort until step 7b of
// tasks/09-inference.md, and order's reference.
func wantOrder(p []float32) []int {
	idx := make([]int, len(p))
	for i := range idx {
		idx[i] = i
	}
	slices.SortFunc(idx, func(a, b int) int {
		switch {
		case p[a] > p[b]:
			return -1
		case p[a] < p[b]:
			return 1
		}
		return a - b
	})
	return idx
}

// TestSamplerOrder: the radix sort gives wantOrder's order to the id, and
// leaves p as it was. The rows:
//   - random bits of float32s in [0, 1], subnormals and 0 among them, so
//     that every digit of every pass takes many values, up to GPT-2's V;
//   - rows of a few values, where most ids tie;
//   - softmaxes of random logits, at a spread wide enough for zeros;
//   - small rows by hand, at the ends of float32: 0, the smallest
//     subnormals, the smallest normal, 1, and neighbours that differ in the
//     lowest bit alone.
//
// One Sampler orders every row, the small ones after the large, so its
// scratch is reused with what the last row left in it.
func TestSamplerOrder(t *testing.T) {
	rng := tensor.NewRNG(9)
	randomBits := func(v, distinct int) []float32 {
		values := make([]float32, distinct)
		for i := range values {
			values[i] = math.Float32frombits(uint32(rng.IntN(0x3F800001))) // bits(1) = 0x3F800000
		}
		p := make([]float32, v)
		for j := range p {
			p[j] = values[rng.IntN(distinct)]
		}
		return p
	}
	var rows [][]float32
	for _, v := range []int{2, 3, 100, 2048, 2049, 4096, 50257} {
		rows = append(rows, randomBits(v, v), randomBits(v, 3))
	}
	for _, scale := range []float32{3, 30} {
		for _, z := range randomRows(10, 2, 4096, scale) {
			rows = append(rows, Softmax(tensor.FromSlice(z, 1, len(z))).Data)
		}
	}
	tiny, normal := math.Float32frombits(1), math.Float32frombits(0x00800000)
	rows = append(rows,
		[]float32{0},
		[]float32{0.5, 0.5},
		[]float32{0, 1, 0, 1},
		[]float32{normal, 0, 1, tiny, math.Nextafter32(0.5, 1), 2 * tiny, 0.5, 0, math.Nextafter32(0.5, 0), tiny, 1, normal},
	)
	var s Sampler
	for _, p := range rows {
		was := slices.Clone(p)
		s.order(p)
		switch want := wantOrder(p); {
		case len(s.idx) != len(want):
			t.Errorf("V = %d: %d ids, want %d", len(p), len(s.idx), len(want))
		case !slices.Equal(s.idx, want):
			i := 0
			for s.idx[i] == want[i] {
				i++
			}
			t.Errorf("V = %d: place %d holds id %d of p %v, want id %d of p %v", len(p), i, s.idx[i], p[s.idx[i]], want[i], p[want[i]])
		}
		if !slices.EqualFunc(p, was, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
			t.Errorf("V = %d: order changed p", len(p))
		}
	}
}

func TestSamplerCheck(t *testing.T) {
	nan := math.NaN()
	tests := []struct {
		s    *Sampler
		want string // the message's start; "" for a setting that passes
	}{
		{nil, ""},
		{&Sampler{TopP: 1}, ""},
		{&Sampler{Temp: 1, TopP: 1}, ""},
		{&Sampler{Temp: 0.7, TopK: 40, TopP: 0.9}, ""},
		{&Sampler{Temp: math.MaxFloat64, TopK: math.MaxInt, TopP: math.SmallestNonzeroFloat64}, ""},
		{&Sampler{}, "topp = 0,"},
		{&Sampler{Temp: -1, TopP: 1}, "temp = -1,"},
		{&Sampler{Temp: nan, TopP: 1}, "temp = NaN,"},
		{&Sampler{Temp: math.Inf(1), TopP: 1}, "temp = +Inf,"},
		{&Sampler{Temp: math.Inf(-1), TopP: 1}, "temp = -Inf,"},
		{&Sampler{Temp: 1, TopK: -1, TopP: 1}, "topk = -1,"},
		{&Sampler{Temp: 1, TopP: -0.1}, "topp = -0.1,"},
		{&Sampler{Temp: 1, TopP: math.Nextafter(1, 2)}, "topp = 1.0000000000000002,"},
		{&Sampler{Temp: 1, TopP: nan}, "topp = NaN,"},
		{&Sampler{Temp: 1, TopP: math.Inf(1)}, "topp = +Inf,"},
	}
	for _, tt := range tests {
		err := tt.s.Check()
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%+v: Check() = %v, want nil", tt.s, err)
		case tt.want != "" && (err == nil || !strings.HasPrefix(err.Error(), tt.want)):
			t.Errorf("%+v: Check() = %v, want an error starting %q", tt.s, err, tt.want)
		}
	}
}

// TestPlain: plain sampling's setting, which passes Check, and a Sampler of
// its own at each call, so that two samples share no scratch.
func TestPlain(t *testing.T) {
	a, b := Plain(), Plain()
	if a.Temp != 1 || a.TopK != 0 || a.TopP != 1 || a.Check() != nil {
		t.Errorf("Plain() = %v, want temp 1 topk 0 topp 1", a)
	}
	if a == b {
		t.Error("two calls of Plain gave one Sampler")
	}
}

// TestSamplerString: a setting by its flags, nil as plain, and nothing of the
// scratch.
func TestSamplerString(t *testing.T) {
	used := &Sampler{Temp: 0.7, TopK: 40, TopP: 0.95}
	used.Draw([]float32{1, 2, 3}, 0.5)
	for _, tt := range []struct {
		s    *Sampler
		want string
	}{
		{nil, "plain"},
		{used, "temp 0.7 topk 40 topp 0.95"},
		{&Sampler{TopP: 1}, "temp 0 topk 0 topp 1"},
	} {
		if got := fmt.Sprint(tt.s); got != tt.want {
			t.Errorf("%q, want %q", got, tt.want)
		}
	}
}

// TestSamplerDrawPanics: a setting that fails Check, and a row without a
// distribution, panic with the package's message, not Draw's dump of the row.
func TestSamplerDrawPanics(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	plain := &Sampler{Temp: 1, TopP: 1}
	tests := []struct {
		name string
		s    *Sampler
		z    []float32
		want string
	}{
		{"a setting that fails Check", &Sampler{Temp: -1, TopP: 1}, []float32{0}, "nn: Sampler.Draw: temp = -1,"},
		{"the zero Sampler", &Sampler{}, []float32{0}, "nn: Sampler.Draw: topp = 0,"},
		{"an empty row", plain, nil, "nn: Sampler.Draw: an empty row"},
		{"a NaN logit", plain, []float32{0, nan, 1}, "nn: Sampler.Draw: the largest logit is NaN"},
		{"a NaN logit, nil", nil, []float32{0, nan}, "nn: Sampler.Draw: the largest logit is NaN"},
		{"a NaN logit, greedy", &Sampler{TopP: 1}, []float32{nan, 0}, "nn: Sampler.Draw: the largest logit is NaN"},
		{"a +Inf logit", &Sampler{Temp: 1, TopK: 1, TopP: 1}, []float32{0, inf}, "nn: Sampler.Draw: the largest logit is +Inf"},
		{"a row of −Inf", plain, []float32{negInf, negInf}, "nn: Sampler.Draw: the largest logit is -Inf"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r, _ := recover().(string); !strings.HasPrefix(r, tt.want) {
					t.Errorf("panic %q, want one starting %q", r, tt.want)
				}
			}()
			tt.s.Draw(tt.z, 0.5)
		})
	}
}

// TestSamplerAllocates: after the first call at a V, a draw allocates
// nothing, on every path; the scratch grown at the larger V serves a smaller
// one. Each count is the least of three measurements (LeastAllocated): with
// another go test running beside it, one measurement of ten calls once
// counted an allocation of the runtime's own, 0.1 a call (the review of phase
// 11).
func TestSamplerAllocates(t *testing.T) {
	z := randomRows(6, 1, 4096, 3)[0]
	for _, s := range []*Sampler{
		{Temp: 1, TopP: 1}, {Temp: 0.8, TopP: 1}, {TopP: 1},
		{Temp: 1, TopK: 40, TopP: 1}, {Temp: 1, TopP: 0.9}, {Temp: 0.7, TopK: 40, TopP: 0.9},
	} {
		if allocs, bytes := testutil.LeastAllocated(3, 10, func() { s.Draw(z, 0.5); s.Draw(z[:100], 0.5) }); allocs != 0 {
			t.Errorf("%+v: %v allocations of %v bytes a call", s, allocs, bytes)
		}
	}
}

// BenchmarkSamplerDraw times one draw at the vocabularies of the stories and
// of GPT-2, for each kind of setting, on logits drawn normal with σ = 3 as the
// planning measurement drew them (D2: a sort of 188 µs and 4.1 ms, a softmax
// of 26 and 320 µs). The filters order every id, so a filtered draw less a
// plain one is the order's time, which D2's rule compares with a cached id's
// (steps 6, 7 and 7b).
//
//	go test -run '^$' -bench SamplerDraw ./internal/nn
func BenchmarkSamplerDraw(b *testing.B) {
	for _, v := range []int{4096, 50257} {
		z := randomRows(7, 1, v, 3)[0]
		for _, setting := range []struct {
			name string
			s    *Sampler
		}{
			{"plain", &Sampler{Temp: 1, TopP: 1}},
			{"temp=0.8", &Sampler{Temp: 0.8, TopP: 1}},
			{"topk=40", &Sampler{Temp: 1, TopK: 40, TopP: 1}},
			{"topp=0.9", &Sampler{Temp: 1, TopP: 0.9}},
			{"greedy", &Sampler{TopP: 1}},
		} {
			b.Run(fmt.Sprintf("V=%d/%s", v, setting.name), func(b *testing.B) {
				b.ReportAllocs()
				rng := tensor.NewRNG(8)
				for b.Loop() {
					setting.s.Draw(z, rng.Float64())
				}
			})
		}
	}
}
