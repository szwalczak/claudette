package tokenizer

import (
	"cmp"
	"io"
	"math"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"tolk/internal/plot"
	"tolk/internal/testutil"
)

// The experiments of step 7 of tasks/06-bpe.md: what the four tokenizers of D15
// do to both languages at the six sizes (derivations 6 and 7). Training and
// encoding are deterministic, and the plan's simulation implemented D2 and D3
// on its own, so its numbers are asserted to the digit it printed. Most of what
// it did not print is logged for the Results. Each chunk is encoded on its own
// (D4, D12).

// language is one corpus of the experiments.
type language struct {
	name       string   // as the charts and the logs call it
	train, val []string // its chunks
}

// languages returns both corpora, in the order of the plan's tables.
func languages(t *testing.T) []language {
	t.Helper()
	var ls []language
	for _, c := range []struct{ source, name string }{{"shakespeare", "Shakespeare"}, {"pan-tadeusz", "Pan Tadeusz"}} {
		segs, train, val := testutil.Chunks(t, c.source)
		ls = append(ls, language{c.name, chunksAt(segs, train), chunksAt(segs, val)})
	}
	return ls
}

// bytesIn returns the bytes of the chunks.
func bytesIn(chunks []string) int {
	n := 0
	for _, c := range chunks {
		n += len(c)
	}
	return n
}

// tokensOf returns the ids of the chunks under b, each encoded on its own.
func tokensOf(t *testing.T, b *BPE, chunks []string) []int {
	t.Helper()
	ids, _, err := EncodeSegments(b, chunks)
	if err != nil {
		t.Fatal(err)
	}
	return ids
}

// bytesPerToken returns b(V) of derivation 6 on the chunks.
func bytesPerToken(t *testing.T, b *BPE, chunks []string) float64 {
	t.Helper()
	return float64(bytesIn(chunks)) / float64(len(tokensOf(t, b, chunks)))
}

// near reports whether got is want, as the plan prints it to three decimals.
// A NaN is not near anything.
func near(got, want float64) bool { return math.Abs(got-want) <= 0.0005 }

// TestCompression is the table of bytes per token of the plan, and its chart:
// the four tokenizers at the six sizes, on the train and val chunks of each
// language (done-when item 5). V = 256 is the bytes themselves. The chart's
// series go in the order in which their lines end, so that the legend reads
// as the lines do, and that neighbours on the chart are neighbours in the
// palette, whose neighbours stay apart.
func TestCompression(t *testing.T) {
	testutil.Experiment(t)
	tests := []struct {
		tokenizer string
		v         int
		want      [4]float64 // Shakespeare's train and val, the poem's train and val
	}{
		{"English", 256, [4]float64{1, 1, 1, 1}},
		{"English", 512, [4]float64{1.936, 1.931, 1.257, 1.256}},
		{"English", 1024, [4]float64{2.424, 2.401, 1.333, 1.334}},
		{"English", 2048, [4]float64{2.866, 2.837, 1.385, 1.387}},
		{"English", 4096, [4]float64{3.234, 3.194, 1.430, 1.432}},
		{"English", 8192, [4]float64{3.505, 3.448, 1.493, 1.496}},
		{"Polish", 256, [4]float64{1, 1, 1, 1}},
		{"Polish", 512, [4]float64{1.297, 1.302, 1.985, 1.976}},
		{"Polish", 1024, [4]float64{1.409, 1.415, 2.447, 2.429}},
		{"Polish", 2048, [4]float64{1.490, 1.495, 2.870, 2.832}},
		{"Polish", 4096, [4]float64{1.545, 1.552, 3.316, 3.222}},
		{"Polish", 8192, [4]float64{1.608, 1.614, 3.817, 3.577}},
		{"both", 256, [4]float64{1, 1, 1, 1}},
		{"both", 512, [4]float64{1.843, 1.838, 1.679, 1.680}},
		{"both", 1024, [4]float64{2.301, 2.291, 2.029, 2.019}},
		{"both", 2048, [4]float64{2.710, 2.677, 2.361, 2.348}},
		{"both", 4096, [4]float64{3.060, 3.031, 2.768, 2.740}},
		{"both", 8192, [4]float64{3.334, 3.299, 3.245, 3.157}},
		{"both, balanced", 256, [4]float64{1, 1, 1, 1}},
		{"both, balanced", 512, [4]float64{1.766, 1.768, 1.810, 1.809}},
		{"both, balanced", 1024, [4]float64{2.196, 2.191, 2.179, 2.166}},
		{"both, balanced", 2048, [4]float64{2.574, 2.545, 2.543, 2.526}},
		{"both, balanced", 4096, [4]float64{2.938, 2.905, 2.946, 2.901}},
		{"both, balanced", 8192, [4]float64{3.197, 3.161, 3.461, 3.323}},
	}
	langs, ws := languages(t), wordsD15(t)
	onVal := map[string][]float64{} // a line of the chart, by tokenizer and language
	for _, tt := range tests {
		b, _ := trainV(t, ws[tt.tokenizer], tt.v)
		var got [4]float64
		for i, l := range langs {
			got[2*i], got[2*i+1] = bytesPerToken(t, b, l.train), bytesPerToken(t, b, l.val)
			key := tt.tokenizer + " on " + l.name
			onVal[key] = append(onVal[key], got[2*i+1])
		}
		t.Logf("%-14s V = %4d: Shakespeare %.3f %.3f, poem %.3f %.3f", tt.tokenizer, tt.v, got[0], got[1], got[2], got[3])
		for i := range got {
			if !near(got[i], tt.want[i]) {
				t.Errorf("%s, V = %d: got %.4f, want %.3f (Shakespeare's train and val, the poem's train and val)", tt.tokenizer, tt.v, got, tt.want)
				break
			}
		}
	}

	// What each language pays for a tokenizer that is not its own (derivation 7).
	for i, v := range vocabSizes {
		en, pl := onVal["English on Shakespeare"][i], onVal["Polish on Pan Tadeusz"][i]
		t.Logf("V = %4d, tokens against its own tokenizer: Shakespeare %.3f Polish, %.3f both, %.3f balanced; the poem %.3f English, %.3f both, %.3f balanced", v,
			en/onVal["Polish on Shakespeare"][i], en/onVal["both on Shakespeare"][i], en/onVal["both, balanced on Shakespeare"][i],
			pl/onVal["English on Pan Tadeusz"][i], pl/onVal["both on Pan Tadeusz"][i], pl/onVal["both, balanced on Pan Tadeusz"][i])
	}
	const at1024 = 2 // in vocabSizes
	if got := onVal["Polish on Pan Tadeusz"][at1024] / onVal["English on Pan Tadeusz"][at1024]; !(math.Abs(got-1.82) <= 0.005) {
		t.Errorf("at V = 1024 the poem's val takes %.3f times the tokens under the English tokenizer, want 1.82", got)
	}

	var x []float64
	for _, v := range vocabSizes {
		x = append(x, math.Log2(float64(v)))
	}
	var series []plot.Series
	for _, name := range tokenizersD15 {
		for _, l := range langs {
			key := name + " on " + l.name
			series = append(series, plot.Series{Name: key, Y: onVal[key]})
		}
	}
	slices.SortFunc(series, func(a, b plot.Series) int { return cmp.Compare(b.Y[len(b.Y)-1], a.Y[len(a.Y)-1]) })
	testutil.DrawChart(t, "bytes-per-token", func(w io.Writer) error {
		return plot.LinesRising(w, "Bytes per token on val", "log₂ V", "bytes per token", x, series)
	})
}

// TestTokensPerWord is the plan's table of tokens per word on val, at V = 1024
// and 4096. A word is one of strings.Fields, counted chunk by chunk.
func TestTokensPerWord(t *testing.T) {
	testutil.Experiment(t)
	tests := []struct {
		tokenizer string
		v         int
		want      [2]float64 // Shakespeare's and the poem's
	}{
		{"English", 1024, [2]float64{2.282, 5.210}},
		{"English", 4096, [2]float64{1.715, 4.854}},
		{"Polish", 1024, [2]float64{3.870, 2.862}},
		{"Polish", 4096, [2]float64{3.530, 2.158}},
		{"both", 1024, [2]float64{2.391, 3.444}},
		{"both", 4096, [2]float64{1.807, 2.537}},
		{"both, balanced", 1024, [2]float64{2.501, 3.209}},
		{"both, balanced", 4096, [2]float64{1.886, 2.396}},
	}
	langs, ws := languages(t), wordsD15(t)
	var words [2]int
	for i, l := range langs {
		for _, c := range l.val {
			words[i] += len(strings.Fields(c))
		}
	}
	if want := [2]int{20265, 6823}; words != want {
		t.Errorf("the words of val are %v, want %v", words, want)
	}
	for _, tt := range tests {
		b, _ := trainV(t, ws[tt.tokenizer], tt.v)
		var got [2]float64
		for i, l := range langs {
			got[i] = float64(len(tokensOf(t, b, l.val))) / float64(words[i])
			if !near(got[i], tt.want[i]) {
				t.Errorf("%s, V = %d, %s: %.4f tokens per word, want %.3f", tt.tokenizer, tt.v, l.name, got[i], tt.want[i])
			}
		}
		t.Logf("%-14s V = %4d: Shakespeare %.3f, poem %.3f", tt.tokenizer, tt.v, got[0], got[1])
	}
}

// TestRareTokens counts the merged tokens that are rare in the encoding of
// their own training text (derivation 6), and logs the count of the last merge
// (D2). A token with no occurrence was a step toward longer tokens, which took
// all of its occurrences, so a later merge must use it. The occurrences are
// real ones, also under the balanced tokenizer, whose counts are weighted.
func TestRareTokens(t *testing.T) {
	testutil.Experiment(t)
	type rare struct {
		never, few int   // the tokens with no occurrence, and with fewer than 10
		last       int64 // the count of the last merge
	}
	tests := []struct {
		tokenizer string
		own       []int  // the languages of its training text
		want      []rare // at each V of vocabSizes[1:]; the simulation printed only these two
	}{
		{"English", []int{0}, []rare{{0, 0, 365}, {14, 27, 98}, {86, 195, 32}, {202, 718, 10}, {629, 5543, 3}}},
		{"Polish", []int{1}, []rare{{1, 3, 146}, {7, 15, 39}, {11, 81, 14}, {45, 1668, 6}, {223, 6409, 2}}},
		{"both", []int{0, 1}, nil},
		{"both, balanced", []int{0, 1}, nil},
	}
	langs, ws := languages(t), wordsD15(t)
	for _, tt := range tests {
		for i, v := range vocabSizes[1:] {
			b, counts := trainV(t, ws[tt.tokenizer], v)
			occurrences := make([]int, b.Size())
			for _, i := range tt.own {
				for _, id := range tokensOf(t, b, langs[i].train) {
					occurrences[id]++
				}
			}
			used := make([]bool, b.Size()) // by a merge
			for _, m := range b.merges {
				used[m.a], used[m.b] = true, true
			}
			got := rare{last: counts[len(counts)-1]}
			for id, n := range occurrences[256:] {
				if n < 10 {
					got.few++
				}
				if n == 0 {
					got.never++
					if !used[256+id] {
						t.Errorf("%s, V = %d: token %d, %q, never occurs and no merge uses it", tt.tokenizer, v, 256+id, b.tokens[256+id])
					}
				}
			}
			t.Logf("%-14s V = %4d: %4d never, %4d fewer than 10 (%.0f%%), the last merge counted %d",
				tt.tokenizer, v, got.never, got.few, 100*float64(got.few)/float64(len(b.merges)), got.last)
			if tt.want != nil && got != tt.want[i] {
				t.Errorf("%s, V = %d: got %+v, want %+v", tt.tokenizer, v, got, tt.want[i])
			}
		}
	}
}

// TestLetterTokens finds when each Polish letter, "—" and "…" become tokens
// (D1: the id is 256 + the rank) at V = 8192, under the Polish and the joint
// tokenizers. The simulation printed the Polish ids but for Ś, Ó and Ź, which
// this step measured. A letter with the id 0 never becomes a Polish token: it
// occurs too rarely.
//
// When such a token is made its count is its occurrences in the poem. Shakespeare
// is ASCII, so these bytes occur only in the poem, and a joint tokenizer counts
// them the same: as they are under "both", multiplied by Shakespeare's train
// bytes under "both, balanced". What changes is the competition, so the ids come
// later (derivation 7), and less so under balancing, which gives the poem back
// its weight. "—" and "…" share their first two bytes, a token that is half a
// character: the only one of the 7,936 that is not valid UTF-8. The English
// tokenizer learns none of these.
func TestLetterTokens(t *testing.T) {
	testutil.Experiment(t)
	const v = 8192
	tests := []struct {
		tok  string
		want int // its Polish id
	}{
		{"ł", 257}, {"ę", 259}, {"ą", 262}, {"ż", 268}, {"ó", 270}, {"ś", 276}, {"ć", 288}, {"ń", 354}, {"ź", 393},
		{"Ż", 463}, {"Ś", 837}, {"Ł", 1576}, {"Ó", 2416}, {"Ź", 6308}, {"Ć", 0}, {"Ą", 0}, {"Ę", 0}, {"Ń", 0},
		{"\xe2\x80", 321}, {"—", 336}, {"…", 529},
	}
	ws := wordsD15(t)
	polish := trainChunks(t, "pan-tadeusz")
	enBytes := int64(bytesIn(trainChunks(t, "shakespeare")))
	type trained struct {
		b      *BPE
		counts []int64
	}
	var joint [3]trained // Polish, both, balanced
	for i, name := range tokenizersD15[1:] {
		joint[i].b, joint[i].counts = trainV(t, ws[name], v)
		var invalid []string
		for _, tok := range merged(joint[i].b) {
			if !utf8.ValidString(tok) {
				invalid = append(invalid, tok)
			}
		}
		t.Logf("%-14s: %d of the %d merged tokens are not valid UTF-8: %q", name, len(invalid), v-256, invalid)
		if !slices.Equal(invalid, []string{"\xe2\x80"}) {
			t.Errorf("%s: the tokens that are not valid UTF-8 are %q, want only the first two bytes of — and …", name, invalid)
		}
	}
	for _, tt := range tests {
		var ids [3]int // 0 for no token
		var counts [3]int64
		for i, j := range joint {
			if k := slices.Index(merged(j.b), tt.tok); k >= 0 {
				ids[i], counts[i] = 256+k, j.counts[k]
			}
		}
		n := 0
		for _, c := range polish {
			n += strings.Count(c, tt.tok)
		}
		t.Logf("%-10q %4d in the poem's train chunks: Polish %4d, both %4d, balanced %4d", tt.tok, n, ids[0], ids[1], ids[2])
		if ids[0] != tt.want {
			t.Errorf("%q is the Polish token %d, want %d", tt.tok, ids[0], tt.want)
		}
		if ids[0] != 0 && counts[0] != int64(n) {
			t.Errorf("%q is counted %d under the Polish tokenizer, want its %d occurrences", tt.tok, counts[0], n)
		}
		if ids[1] == 0 || ids[2] == 0 {
			continue
		}
		if !(ids[0] < ids[2] && ids[2] < ids[1]) {
			t.Errorf("%q is the token %d, want Polish < balanced < both", tt.tok, ids)
		}
		if counts[1] != counts[0] || counts[2] != counts[0]*enBytes {
			t.Errorf("%q is counted %d, want the Polish count, and that times %d balanced", tt.tok, counts, enBytes)
		}
	}
	en, _ := trainV(t, ws["English"], v)
	for _, tok := range merged(en) {
		if strings.ContainsFunc(tok, func(r rune) bool { return r >= utf8.RuneSelf }) {
			t.Errorf("the English tokenizer has the token %q, which is not ASCII", tok)
		}
	}
}

// TestLongestTokens logs the longest tokens, in bytes, at V = 4096: whole names
// where a language repeats them, and under the Polish tokenizer the verse's
// indentation. A tie goes to the token that came first.
func TestLongestTokens(t *testing.T) {
	testutil.Experiment(t)
	const v = 4096
	want := map[string][]string{
		"English": {" Northumberland", "NORTHUMBERLAND", " gentlewoman", " BOLINGBROKE", " Plantagenet"},
		"Polish":  {"\n\n" + strings.Repeat(" ", 23), " Dobrzyńskich", " niedźwiedź", " przynajmniej"},
	}
	ws := wordsD15(t)
	for _, name := range tokenizersD15 {
		b, _ := trainV(t, ws[name], v)
		longest := slices.Clone(merged(b))
		slices.SortStableFunc(longest, func(s, u string) int { return cmp.Compare(len(u), len(s)) })
		t.Logf("%-14s: %q", name, longest[:8])
		for _, tok := range want[name] {
			if !slices.Contains(longest[:8], tok) {
				t.Errorf("%s: %q is not among the longest tokens %q", name, tok, longest[:8])
			}
		}
	}
}

// TestPieceBound compares bytes per token at V = 8192 with their bound
// (derivation 6): a piece is at least one token, so no tokenizer of GPT-2's
// split can have fewer tokens than pieces, on any text.
func TestPieceBound(t *testing.T) {
	testutil.Experiment(t)
	const v = 8192
	langs, ws := languages(t), wordsD15(t)
	count := func(chunks []string) int {
		n := 0
		for _, c := range chunks {
			n += len(pieces(SplitGPT2, c))
		}
		return n
	}
	wantBound := map[string]float64{"Shakespeare": 3.730, "Pan Tadeusz": 5.033}
	for _, name := range tokenizersD15 {
		b, _ := trainV(t, ws[name], v)
		for _, l := range langs {
			for _, part := range []struct {
				name   string
				chunks []string
			}{{"train", l.train}, {"val", l.val}} {
				n, tokens := count(part.chunks), len(tokensOf(t, b, part.chunks))
				bound := float64(bytesIn(part.chunks)) / float64(n)
				bpt := float64(bytesIn(part.chunks)) / float64(tokens)
				t.Logf("%-14s on %s %-5s: %.3f bytes per token, %.3f per piece, %.0f%%", name, l.name, part.name, bpt, bound, 100*bpt/bound)
				if tokens < n {
					t.Errorf("%s on %s %s: %d tokens for %d pieces", name, l.name, part.name, tokens, n)
				}
				if part.name == "train" && !near(bound, wantBound[l.name]) {
					t.Errorf("%s: %.4f bytes per piece of the train chunks, want %.3f", l.name, bound, wantBound[l.name])
				}
			}
		}
	}
}

// TestBalancedWeights checks derivation 7: under the balanced counts, each
// language's pieces weigh B_EN·B_PL bytes, the same, so that the whole weighs
// 2·B_EN·B_PL, which is below 10¹² as the derivation says, and so is every count.
func TestBalancedWeights(t *testing.T) {
	ws := wordsD15(t)
	weight := func(w *Words) int64 {
		var n int64
		for s, c := range w.Count {
			n += c * int64(len(s))
		}
		return n
	}
	en, pl := weight(ws["English"]), weight(ws["Polish"])
	if en != 893394 || pl != 386294 {
		t.Errorf("the train bytes are %d and %d, want 893394 and 386294", en, pl)
	}
	total := weight(ws["both, balanced"])
	if want := 2 * en * pl; total != want {
		t.Errorf("the balanced pieces weigh %d, want 2·%d·%d = %d", total, en, pl, want)
	}
	if !(total < 1e12) {
		t.Errorf("the balanced pieces weigh %d, want below 10¹²", total)
	}
	t.Logf("balanced: %d bytes of weight, %d distinct pieces", total, len(ws["both, balanced"].Count))
}
