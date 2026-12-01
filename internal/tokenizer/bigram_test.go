package tokenizer

import (
	"math"
	"strings"
	"testing"

	"tolk/internal/bigram"
	"tolk/internal/dataset"
	"tolk/internal/testutil"
)

// The experiment of step 8 of tasks/06-bpe.md: what a tokenizer does to a model
// (D16, derivation 8). Phase 3's counting bigram reads one token back, so
// whatever it gains comes from what a token holds.

// tokensD16 is the tokens of D16, in the order of the plan's table: v = 0 is
// the characters of the whole text, which is phase 4's vocabulary, and every
// other row a tokenizer of v tokens trained on the train chunks.
var tokensD16 = []struct {
	name  string
	v     int
	split string
}{
	{"characters", 0, ""},
	{"bytes", 256, SplitGPT2},
	{"BPE", 512, SplitGPT2},
	{"BPE", 1024, SplitGPT2},
	{"BPE", 2048, SplitGPT2},
	{"BPE", 4096, SplitGPT2},
	{"BPE, no split", 1024, SplitNone},
}

// bigramRow is what TestBigramOnTokens measures for one kind of tokens on one
// corpus: on val at the best α, but for fit.
type bigramRow struct {
	nats   float64 // per token
	bpb    float64 // bits per byte
	alpha  float64
	fit    float64 // bits per byte of the train targets at α = 0: all that the table can fit
	unseen float64 // the share of val's pairs that train never had, in %
	pairs  int     // the train targets, which the table is counted from
	cells  int     // the cells of the table that hold a count
}

// is reports whether r is want, to half a unit of the last decimal that the
// plan prints. A NaN is nothing.
func (r bigramRow) is(want bigramRow) bool {
	return math.Abs(r.nats-want.nats) <= 5e-5 && math.Abs(r.bpb-want.bpb) <= 5e-5 && r.alpha == want.alpha &&
		math.Abs(r.fit-want.fit) <= 5e-5 && math.Abs(r.unseen-want.unseen) <= 5e-3 && r.pairs == want.pairs && r.cells == want.cells
}

// scoreBigram counts the bigram on the tokens of the chunks segs, each encoded
// on its own (D12), at the train targets of phase 4's split, and scores it at
// the val targets. The first token of the text has none before it, so it is
// nobody's target. Each target's context may lie in a chunk of another part, as
// in phase 4 (D1 of tasks/04-mlp.md). It fails t unless the val targets decode
// to exactly the val chunks, which is what lets bits per byte compare across
// tokenizers (D12).
func scoreBigram(t *testing.T, tok Tokenizer, segs []string, val []int) bigramRow {
	t.Helper()
	ids, starts, err := EncodeSegments(tok, segs)
	if err != nil {
		t.Fatal(err)
	}
	split := dataset.SegmentSplit(starts, len(ids), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(1)
	trainPos, valPos := split.Train.List(), split.Val.List()
	at := make([]int, len(valPos))
	for i, p := range valPos {
		at[i] = ids[p]
	}
	if text, err := tok.Decode(at); err != nil || text != strings.Join(chunksAt(segs, val), "") {
		t.Fatalf("the val targets decode to %d bytes (%v), not to the val chunks", len(text), err)
	}

	v := tok.Size()
	text := dataset.Uint16s(ids)
	r := bigramRow{pairs: len(trainPos)}
	r.nats, r.alpha = bigram.Baseline(ids, trainPos, valPos, v)
	if r.bpb, err = BitsPerByte(tok, text, valPos, r.nats); err != nil {
		t.Fatal(err)
	}
	c := bigram.CountAt(ids, trainPos, v)
	if r.fit, err = BitsPerByte(tok, text, trainPos, bigram.NLLAt(c.Probs(0), ids, trainPos)); err != nil {
		t.Fatal(err)
	}
	for _, count := range c.C {
		if count > 0 {
			r.cells++
		}
	}
	missing := 0
	for _, p := range valPos {
		if c.C[ids[p-1]*v+ids[p]] == 0 {
			missing++
		}
	}
	r.unseen = 100 * float64(missing) / float64(len(valPos))
	return r
}

// TestBigramOnTokens is the table of D16 and done-when item 6: the bigram on
// each kind of tokens of both corpora, at the α of phase 4's grid that suits
// val best, in nats per token and in bits per byte on phase 4's val bytes,
// with the plan's simulation's numbers to the 4 decimals that it printed; the
// rest of each row is the Results'. Next to it, phase 4's best MLP and phase
// 5's deep MLP, whose val losses in nats per character are their plans'
// Results. They are scored at the positions of the row of characters, as phase
// 4's val holds no position below 16, so they take that row's bits per byte
// per nat.
//
// It also measures derivation 8's two forces as V grows from the bytes up. All
// the table can fit falls, since a token holds more; and more of val's pairs
// fall into a cell that train never filled.
func TestBigramOnTokens(t *testing.T) {
	testutil.Experiment(t)
	type mlp struct {
		name      string
		nats, bpb float64
	}
	tests := []struct {
		source string
		want   [7]bigramRow // in the order of tokensD16
		mlps   [2]mlp
	}{
		{"shakespeare", [7]bigramRow{
			{2.4604, 3.5496, 0.01, 3.5372, 0, 893394, 1396},
			{2.4604, 3.5497, 0.003, 3.5372, 0, 893394, 1396},
			{3.5553, 2.6563, 0.03, 2.5527, 1.22, 461467, 24009},
			{3.9972, 2.4023, 0.03, 2.1429, 6.15, 368635, 51370},
			{4.5150, 2.2963, 0.03, 1.8487, 12.88, 311758, 71516},
			{5.0405, 2.2766, 0.01, 1.6295, 19.96, 276288, 85930},
			{4.3520, 2.5029, 0.03, 2.2139, 7.19, 351944, 60470},
		}, [2]mlp{{"phase 4's best MLP", 1.5481, 2.233}, {"phase 5's deep MLP", 1.4900, 2.150}}},
		{"pan-tadeusz", [7]bigramRow{
			{2.5531, 3.4172, 0.03, 3.3995, 0.04, 357641, 1578},
			{2.3945, 3.4546, 0.01, 3.4406, 0.03, 386293, 1477},
			{3.8807, 2.8337, 0.03, 2.6546, 3.47, 194643, 22022},
			{4.5049, 2.6758, 0.03, 2.2206, 13.61, 157880, 42187},
			{5.1694, 2.6338, 0.03, 1.8447, 25.20, 134615, 54935},
			{5.9327, 2.6567, 0.01, 1.5086, 36.76, 116490, 62890},
			{4.7744, 2.7933, 0.03, 2.3037, 14.50, 155502, 46204},
		}, [2]mlp{{"phase 4's best MLP", 1.9054, 2.550}, {"phase 5's deep MLP", 1.7931, 2.400}}},
	}
	for _, tt := range tests {
		t.Run(tt.source, func(t *testing.T) {
			segs, _, val := testutil.Chunks(t, tt.source)
			rows := make([]bigramRow, len(tokensD16))
			for i, kind := range tokensD16 {
				var tok Tokenizer = NewChar(strings.Join(segs, ""))
				if kind.v > 0 {
					tok, _ = trainV(t, chunkWords(t, tt.source, kind.split), kind.v)
				}
				r := scoreBigram(t, tok, segs, val)
				rows[i] = r
				v := tok.Size()
				t.Logf("%-13s V = %4d: %.4f nats/token, alpha %-5v, %.4f bpb; fit %.4f bpb, %5.2f%% of val's pairs unseen, %d pairs in %d of %d cells",
					kind.name, v, r.nats, r.alpha, r.bpb, r.fit, r.unseen, r.pairs, r.cells, v*v)
				if !r.is(tt.want[i]) {
					t.Errorf("%s, V = %d: %+v, want %+v", kind.name, kind.v, r, tt.want[i])
				}
			}

			const bytesRow, last = 1, 5 // V = 256 and V = 4096 in tokensD16
			for i := bytesRow + 1; i <= last; i++ {
				if !(rows[i].fit < rows[i-1].fit) || !(rows[i].unseen > rows[i-1].unseen) {
					t.Errorf("V = %d: fit %.4f bpb, %.2f%% unseen; V = %d: %.4f, %.2f%%: want it to fit more, and to miss more of val",
						tokensD16[i].v, rows[i].fit, rows[i].unseen, tokensD16[i-1].v, rows[i-1].fit, rows[i-1].unseen)
				}
			}

			chars := rows[0]
			for _, m := range tt.mlps {
				got := m.nats * chars.bpb / chars.nats
				t.Logf("%s: %.4f nats per character, %.4f bits per byte", m.name, m.nats, got)
				if !near(got, m.bpb) {
					t.Errorf("%s: %.4f bits per byte, want %.3f", m.name, got, m.bpb)
				}
			}
		})
	}
}
