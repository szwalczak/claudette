package studio

import (
	"errors"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// smallGPT2 is the shape of the GPT-2 that these tests write: V = 300 is the
// 256 bytes, 43 merges and <|endoftext|>, and T = 16 is passed by a text of a
// few lines, so that a score reads it at the stride T/2 (pretrained).
var smallGPT2 = gpt.Config{V: 300, T: 16, D: 32, Heads: 4, L: 2}

// withGPT2 writes a random GPT of smallGPT2's shape as GPT-2's four files into
// dir (gpt2test), beside the corpus that the session reads there, and returns
// the model and the tokenizer that gpt2.Load reads from them, which are the
// session's GPT-2 to the bit. The row of <|endoftext|> in the table, and so in
// the head, is half of LN_f's bias b, as cmd/sample's tests make it, so that
// the model writes it about once in 9 ids and some samples end.
func withGPT2(t *testing.T, dir string) (*gpt.Model, *tokenizer.BPE) {
	t.Helper()
	src := gpt2test.Random(smallGPT2, 1)
	d, eot := smallGPT2.D, smallGPT2.V-1
	for i, b := range src.Norm.(*nn.LayerNorm).Bias.W.Data {
		src.Tok.Table.W.Data[eot*d+i] = b / 2
	}
	gpt2test.Of(src).WriteTo(t, dir)
	m, tok, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	return m, tok
}

// gpt2Session returns an Empty session on abText with GPT-2's files beside it,
// and GPT-2 as withGPT2 reads it.
func gpt2Session(t *testing.T) (*Session, *gpt.Model, *tokenizer.BPE) {
	t.Helper()
	dir := testutil.CorpusDir(t, abText)
	m, tok := withGPT2(t, dir)
	return newSession(t, dir), m, tok
}

// TestGPT2Sample (step 10 of tasks/10-gpt2.md): a sample of GPT-2 is the first
// n ids of its Generate after gpt2.Prompt's ids, by the sampler and the seed,
// up to the first <|endoftext|>, without it, decoded with U+FFFD for what is
// not UTF-8, as cmd/sample -gpt2 draws it, at step 0. An empty prompt starts
// at <|endoftext|>. It needs no model of the session's: the session stays
// Empty, with no model and no error. Of the samples of "a", 10 ids at each of
// six seeds, some end and some do not, so the end is seen to be GPT-2's.
func TestGPT2Sample(t *testing.T) {
	s, m, tok := gpt2Session(t)
	eot, _ := tok.Special(tokenizer.EndOfText)
	var ended, whole int
	for _, tt := range []struct {
		prompt string
		n      int
		seed   uint64
		sp     *nn.Sampler
	}{
		{"ąb", 60, 1, nil}, {"", 60, 1, nil}, {"aaaa b", 60, 2, &nn.Sampler{Temp: 0, TopP: 1}},
		{"ąb\n", 60, 3, &nn.Sampler{Temp: 0.7, TopK: 20, TopP: 0.9}}, {"ąb", 0, 1, nil}, {"ąb", maxGPT2Sample, 4, nil},
		{"a", 10, 5, nil}, {"a", 10, 6, nil}, {"a", 10, 7, nil}, {"a", 10, 8, nil}, {"a", 10, 9, nil}, {"a", 10, 10, nil},
	} {
		text, step, err := drawText(s, GPT2, tt.prompt, tt.n, tt.seed, tt.sp)
		ids := nn.Take(m.Generate(tensor.NewRNG(tt.seed), gpt2.Prompt(tok, tt.prompt), tt.sp), tt.n)
		if i := slices.Index(ids, uint16(eot)); i >= 0 {
			ids, ended = ids[:i], ended+1
		} else if tt.n > 0 {
			whole++
		}
		want, _ := tok.Decode(dataset.Ints(ids))
		if want = strings.ToValidUTF8(want, "�"); err != nil || text != want || step != 0 {
			t.Errorf("Sample(GPT2, %q, %d, %d, %v) = %q at step %d, %v; want %q at step 0",
				tt.prompt, tt.n, tt.seed, tt.sp, text, step, err, want)
		}
	}
	if ended == 0 || whole == 0 {
		t.Errorf("%d samples ended and %d did not, want some of each", ended, whole)
	}
	if st := s.Status(); st.State != Empty || st.Built != 0 || st.Err != "" {
		t.Errorf("status %+v, want Empty with no model and no error", st)
	}
}

// TestGPT2Score (step 10 of tasks/10-gpt2.md): GPT-2's score of a text is the
// loss of each of its ids after <|endoftext|>, read by LossesAt at the stride
// T/2, cut into pieces as cut cuts them, with the mean of an id, the bits per
// byte Σ ℓ / (B · ln 2), ln V and "token", at step 0. The first text, 30 ids,
// passes T = 16, where the stride 1 gives other losses, so the stride is seen
// to be T/2; the second is one character of two tokens.
func TestGPT2Score(t *testing.T) {
	s, m, tok := gpt2Session(t)
	eot, _ := tok.Special(tokenizer.EndOfText)
	for _, text := range []string{strings.Repeat("ąb\n", 10), "ą"} {
		sc, err := s.Score(GPT2, text)
		if err != nil {
			t.Fatal(err)
		}
		ids, _ := tok.Encode(text)
		all := append([]uint16{uint16(eot)}, dataset.Uint16s(ids)...)
		pos := make([]int, len(ids))
		for i := range pos {
			pos[i] = i + 1
		}
		losses := m.LossesAt(all, pos, smallGPT2.T/2)
		var sum float64
		for _, l := range losses {
			sum += l
		}
		pieces, tokens, summed := cut(tok, text, ids, losses)
		if !slices.Equal(sc.Pieces, pieces) || !slices.Equal(sc.Tokens, tokens) || !slices.Equal(sc.Losses, summed) ||
			sc.Mean != sum/float64(len(ids)) || sc.Bits != sum/(math.Ln2*float64(len(text))) ||
			sc.Uniform != math.Log(300) || sc.Unit != "token" || sc.Step != 0 {
			t.Errorf("Score(GPT2, %q) = %+v, want pieces %q of %v tokens, losses %v, mean %v, bits %v, ln 300, tokens, step 0",
				text, sc, pieces, tokens, summed, sum/float64(len(ids)), sum/(math.Ln2*float64(len(text))))
		}
		if len(ids) > smallGPT2.T && slices.Equal(losses, m.LossesAt(all, pos, 1)) {
			t.Errorf("%q: the stride 1 gives the losses of T/2, so the test cannot tell them apart", text)
		}
	}
}

// TestGPT2Beside (step 10 of tasks/10-gpt2.md): GPT-2 changes nothing of the
// session's model. A GPT built, and then done, samples and scores what it did
// before GPT-2 sampled and scored, and the status is the same but for its
// times. GPT-2 is read once: once its files are gone, it still samples.
func TestGPT2Beside(t *testing.T) {
	s, dir := built(t, smallGPT())
	withGPT2(t, dir)
	use := func() (string, Score, Status) {
		text, _, err := drawText(s, Ours, "ąb", 30, 2, nil)
		if err != nil {
			t.Fatal(err)
		}
		sc, err := s.Score(Ours, "ąb\nąb")
		if err != nil {
			t.Fatal(err)
		}
		return text, sc, s.Status()
	}
	gpt2 := func() {
		if _, _, err := drawText(s, GPT2, "ąb", 30, 2, nil); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Score(GPT2, "ąb\nąb"); err != nil {
			t.Fatal(err)
		}
	}
	for _, train := range []bool{false, true} {
		if train {
			if err := s.Train(CPU); err != nil {
				t.Fatal(err)
			}
			wait(t, s, Done)
		}
		text, sc, st := use()
		gpt2()
		again, scAgain, stAgain := use()
		st.Elapsed, st.PerSec, stAgain.Elapsed, stAgain.PerSec = 0, 0, 0, 0
		if again != text || jsonOf(t, scAgain) != jsonOf(t, sc) || jsonOf(t, stAgain) != jsonOf(t, st) {
			t.Errorf("trained %v: after GPT-2, %q, %+v, %+v; want %q, %+v, %+v as before", train, again, scAgain, stAgain, text, sc, st)
		}
	}
	for _, name := range []string{"gpt2", "gpt2-config", "gpt2-vocab", "gpt2-merges"} {
		if err := os.Remove(gpt2test.Path(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	gpt2()
}

// TestGPT2Errors (step 10 of tasks/10-gpt2.md): a model that is neither the
// session's nor GPT-2, a sample of GPT-2 past 1,000 ids, and GPT-2's files
// missing are errors that are not ErrState's (400 in D10), which the status
// shows; a missing file's names the command that fetches the four. Once they
// are written, GPT-2 loads: a failed load is not kept. A closed session
// refuses GPT-2 with ErrState.
func TestGPT2Errors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	s := newSession(t, dir)
	_, _, model := drawText(s, "gpt3", "ąb", 1, 1, nil)
	_, scoreModel := s.Score("GPT-2", "ąb")
	_, _, long := drawText(s, GPT2, "ąb", maxGPT2Sample+1, 1, nil)
	_, missing := s.Score(GPT2, "ąb")
	for _, tt := range []struct {
		err  error
		want string
	}{
		{model, `studio: the model "gpt3", want "" for the session's or "gpt2" for GPT-2`},
		{scoreModel, `studio: the model "GPT-2"`},
		{long, "a sample of 1001 ids after a prompt of 2 characters, want 0 to 1000 ids"},
		{missing, "(run go run ./cmd/fetch gpt2-config gpt2-vocab gpt2-merges gpt2)"},
	} {
		if tt.err == nil || errors.Is(tt.err, ErrState) || !strings.Contains(tt.err.Error(), tt.want) {
			t.Errorf("%v, want an error with %q", tt.err, tt.want)
		}
	}
	if st := s.Status(); st.Err != missing.Error() || st.State != Empty {
		t.Errorf("status %+v, want Empty with the error %q", st, missing)
	}
	withGPT2(t, dir)
	if sc, err := s.Score(GPT2, "ąb"); err != nil || len(sc.Pieces) != 2 || s.Status().Err != "" {
		t.Errorf("Score(GPT2) once its files are there = %+v, %v, status error %q", sc, err, s.Status().Err)
	}
	if text, _, err := drawText(s, GPT2, "ąb", maxGPT2Sample, 1, &nn.Sampler{Temp: 1, TopP: 1}); err != nil || !utf8.ValidString(text) {
		t.Errorf("Sample(GPT2) of %d ids = %q, %v", maxGPT2Sample, text, err)
	}
	s.Close()
	if _, err := s.Score(GPT2, "ąb"); !errors.Is(err, ErrState) {
		t.Errorf("Score(GPT2) after Close = %v, want ErrState", err)
	}
}
