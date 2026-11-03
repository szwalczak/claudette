package recipe

import (
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/mlp"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
	"llm/internal/tokenizer/tokentest"
)

// TestLoad: the corpus of a recipe, cut and split as D1 and D12 of
// tasks/04-mlp.md say, with the train chunks that TrainFrac keeps and the
// counted bigram's baseline on them; and Load's errors, of which only a
// missing file has the hint to run cmd/fetch.
func TestLoad(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	for _, tt := range []struct {
		cut       int
		trainFrac float64
		name      string
		chars     int
		bytes     int
	}{
		{0, 1, "shakespeare", 12000, 16000},
		{10003, 0.5, "shakespeare, its first 10003 characters", 10003, 13338},
	} {
		r := small()
		r.Cut, r.TrainFrac = tt.cut, tt.trainFrac
		c, err := Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		tok := tokenizer.NewChar(abText)
		ids, _ := tok.Encode(string([]rune(abText)[:tt.chars]))
		split := dataset.ChunkSplit(len(ids), 1000, 0.1, 0.1, 1).From(mlp.MaxContext)
		train := dataset.KeepChunks(split.Train, 1000, tt.trainFrac, 1)
		if c.Name != tt.name || c.Bytes != tt.bytes || c.Tok.Size() != 3 || !slices.Equal(c.IDs, ids) ||
			!reflect.DeepEqual(c.Split, split) || !slices.Equal(c.Train, train) {
			t.Errorf("cut %d, train-frac %v: Load = %q, %d bytes, V = %d, %d ids, %d train positions; want %q, %d bytes, V = 3, %d ids, %d",
				tt.cut, tt.trainFrac, c.Name, c.Bytes, c.Tok.Size(), len(c.IDs), len(c.Train), tt.name, tt.bytes, len(ids), len(train))
		}
		wantVal, wantAlpha := bigram.Baseline(ids, train, split.Val, 3)
		if val, alpha := c.Baseline(); val != wantVal || alpha != wantAlpha {
			t.Errorf("cut %d: Baseline = %v, %v; want %v, %v", tt.cut, val, alpha, wantVal, wantAlpha)
		}
	}

	for _, tt := range []struct {
		dir    string
		change func(r *Recipe)
		want   string
	}{
		{filepath.Join(dir, "missing"), func(r *Recipe) {}, "(run go run ./cmd/fetch)"},
		{dir, func(r *Recipe) { r.Corpus = "hamlet" }, `"hamlet" is not a fetch source`},
		{dir, func(r *Recipe) { r.Cut = 12001 }, "cut = 12001, but shakespeare has 12000 characters"},
		{dir, func(r *Recipe) { r.Cut = 9000 }, "shakespeare, its first 9000 characters has 9000 characters, too few for a val split"},
		{dir, func(r *Recipe) { r.TrainFrac = 0.09 }, "train-frac = 0.09 keeps none of the train chunks of shakespeare"},
		{testutil.CorpusDir(t, "ab\n\xff\n"), func(r *Recipe) {}, "not valid UTF-8"},
	} {
		r := small()
		tt.change(&r)
		_, err := Load(tt.dir, r)
		hint := strings.Contains(fmtErr(err), "cmd/fetch")
		if err == nil || !strings.Contains(err.Error(), tt.want) || hint != errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load of %+v in %s = %v, want an error containing %q, the hint only for a missing file", r, tt.dir, err, tt.want)
		}
	}
}

// TestLoadTokens: a corpus on tokens is the token file on its own segments: its
// ids, the split of dataset.SegmentSplit from FirstTarget, the train segments that
// KeepSegments keeps, with the tokenizer of the file. The part of the text in val is
// the same as on characters, byte for byte, and the train bytes kept too.
func TestLoadTokens(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	toks := tokentest.Files(t, dir, abText, tokensV)
	for _, frac := range []float64{1, 0.5} {
		r := smallTokens()
		r.TrainFrac = frac
		c, err := Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		split := dataset.SegmentSplit(toks.Starts, len(toks.IDs), 0.1, 0.1, 1).From(mlp.MaxContext)
		train := dataset.KeepSegments(split.Train, toks.Starts, frac, 1)
		if c.Name != "shakespeare" || c.Unit != "token" || c.Bytes != 16000 || c.Tok.Size() != tokensV || !slices.Equal(c.IDs, toks.IDs) ||
			!reflect.DeepEqual(c.Split, split) || !slices.Equal(c.Train, train) {
			t.Errorf("train-frac %v: Load = %q, %q, %d bytes, V = %d, %d ids, %d train positions", frac, c.Name, c.Unit, c.Bytes, c.Tok.Size(), len(c.IDs), len(c.Train))
		}
		chars := small()
		chars.TrainFrac = frac
		cc, err := Load(dir, chars)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := textAt(t, c, c.Split.Val), textAt(t, cc, cc.Split.Val); got != want {
			t.Errorf("val on tokens holds %d bytes, on characters %d, or others", len(got), len(want))
		}
		if got, want := len(textAt(t, c, c.Train)), len(textAt(t, cc, cc.Train)); got > want || want-got > 2*mlp.MaxContext {
			t.Errorf("train-frac %v: %d train bytes on tokens, %d on characters: FirstTarget is all that may tell them apart", frac, got, want)
		}
	}
}

// textAt returns the text of c's ids at the positions pos.
func textAt(t *testing.T, c *Corpus, pos []int) string {
	t.Helper()
	ids := make([]int, len(pos))
	for i, p := range pos {
		ids[i] = c.IDs[p]
	}
	text, err := c.Tok.Decode(ids)
	if err != nil {
		t.Fatal(err)
	}
	return text
}

// TestLoadTokensErrors: what stands between a recipe and its token files. A missing
// file names the command that writes it, and a token file of another tokenizer or of
// another V too. A file that does not read names itself, and a corpus too small for
// a val split, a train fraction or a window are errors as they are on characters.
func TestLoadTokensErrors(t *testing.T) {
	const command = "go run ./cmd/tokenize -corpus shakespeare -vocab 258 -out data/tokens"
	remove := func(name string) func(t *testing.T, dir string) {
		return func(t *testing.T, dir string) {
			if err := os.Remove(filepath.Join(dir, "tokens", name)); err != nil {
				t.Fatal(err)
			}
		}
	}
	corrupt := func(name string) func(t *testing.T, dir string) {
		return func(t *testing.T, dir string) {
			if err := os.WriteFile(filepath.Join(dir, "tokens", name), []byte("x"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, tt := range []struct {
		name    string
		damage  func(t *testing.T, dir string)
		change  func(r *Recipe)
		want    string
		missing bool // errors.Is(err, fs.ErrNotExist)
	}{
		{"no tokenizer", remove("shakespeare-258.bpe"), nil, command, true},
		{"no tokens", remove("shakespeare-258.shakespeare.tok"), nil, command, true},
		{"a tokenizer that does not read", corrupt("shakespeare-258.bpe"), nil, "shakespeare-258.bpe: tokenizer: ReadBPE", false},
		{"tokens that do not read", corrupt("shakespeare-258.shakespeare.tok"), nil, "shakespeare-258.shakespeare.tok: dataset: ReadTokens", false},
		{"tokens of another tokenizer", func(t *testing.T, dir string) {
			tokentest.Files(t, dir, strings.Repeat("ab cd\n", 2400), tokensV)
			toks := tokentest.Files(t, dir, abText, tokensV)
			toks.Tokenizer[0] ^= 1
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
		}, nil, "the tokens of shakespeare-258 were made by the tokenizer", false},
		{"files of another V", func(t *testing.T, dir string) {
			toks := tokentest.Files(t, dir, abText, 257)
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
			data, err := os.ReadFile(filepath.Join(dir, "tokens", "shakespeare-257.bpe"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "tokens", "shakespeare-258.bpe"), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}, nil, "the files of shakespeare-258 have V = 257 and 257, want vocab = 258", false},
		{"a token file of another V", func(t *testing.T, dir string) {
			toks := tokentest.Files(t, dir, abText, tokensV)
			toks.V = 300
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
		}, nil, "the files of shakespeare-258 have V = 258 and 300, want vocab = 258", false},
		{"a tokenizer of another V", func(t *testing.T, dir string) {
			toks := tokentest.Files(t, dir, abText, 257)
			toks.V = tokensV
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
			data, err := os.ReadFile(filepath.Join(dir, "tokens", "shakespeare-257.bpe"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "tokens", "shakespeare-258.bpe"), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}, nil, "the files of shakespeare-258 have V = 257 and 258, want vocab = 258", false},
		{"no tokens at all", func(t *testing.T, dir string) {
			toks := tokentest.Files(t, dir, abText, tokensV)
			toks.Starts, toks.IDs = nil, nil
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
		}, nil, "shakespeare has 0 tokens, too few for a val split", false},
		{"an unknown corpus", nil, func(r *Recipe) { r.Corpus = "../shakespeare" }, `unknown corpus "../shakespeare": want one of [pan-tadeusz shakespeare]`, false},
		{"no train chunk", nil, func(r *Recipe) { r.TrainFrac = 0.09 }, "train-frac = 0.09 keeps none of the train chunks", false},
		{"no window", nil, func(r *Recipe) { r.Context = 100000 }, "context = 100000: no window", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := testutil.CorpusDir(t, abText)
			tokentest.Files(t, dir, abText, tokensV)
			if tt.damage != nil {
				tt.damage(t, dir)
			}
			r := smallTokens()
			if tt.change != nil {
				tt.change(&r)
			}
			_, err := Load(dir, r)
			if err == nil || !strings.Contains(err.Error(), tt.want) || errors.Is(err, fs.ErrNotExist) != tt.missing {
				t.Errorf("Load = %v, want an error containing %q", err, tt.want)
			}
		})
	}
	r := smallTokens()
	if _, err := Load("bad\x00dir", r); err == nil || strings.Contains(err.Error(), "cmd/tokenize") {
		t.Errorf("a directory that cannot be opened: Load = %v, want an error without a hint", err)
	}
}

// TestLoadGPT: a GPT on characters takes windows from the train chunks, with no
// limit of its own; at a context past the longest run of train chunks there are none,
// which is an error, while an MLP never asks.
func TestLoadGPT(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := smallGPT()
	r.Context = 12000
	if _, err := Load(dir, r); err == nil || !strings.HasPrefix(err.Error(), "context = 12000: no window of that length") {
		t.Errorf("Load of a window that does not fit = %v", err)
	}
	r.Context = 1000
	if _, err := Load(dir, r); err != nil {
		t.Errorf("Load of a window that fits: %v", err)
	}
	m := small()
	m.Context = 12000 // Load reads the context of a GPT alone
	if _, err := Load(dir, m); err != nil {
		t.Errorf("Load of an MLP: %v", err)
	}
}

// fmtErr returns err's message, or "" for nil.
func fmtErr(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// TestBitsPerNat: derivation 6 of tasks/06-bpe.md by hand, on abText, whose
// lines hold ą, of two bytes, then b and "\n", of one. 1 nat is 1/ln 2 bits per
// position, over the bytes of the positions given.
func TestBitsPerNat(t *testing.T) {
	c, err := Load(testutil.CorpusDir(t, abText), small())
	if err != nil {
		t.Fatal(err)
	}
	const perPosition = 1 / math.Ln2
	tests := []struct {
		name string
		pos  []int
		want float64
	}{
		{"a letter of two bytes", []int{0}, perPosition / 2},
		{"a letter of one byte", []int{1}, perPosition},
		{"a whole line", []int{0, 1, 2}, perPosition * 3 / 4},
		{"a position listed twice", []int{0, 0, 1}, perPosition * 3 / 5},
		{"another line", []int{1200, 1201, 1202}, perPosition * 3 / 4},
	}
	for _, tt := range tests {
		if got := c.BitsPerNat(tt.pos); !(math.Abs(got-tt.want) <= 1e-12) {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestBitsPerNatTokens: on tokens a nat counts the bytes that the tokens at the
// positions decode to, which differ by token, and half a character counts as the
// byte it is (D16 of tasks/06-bpe.md).
func TestBitsPerNatTokens(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	c, err := Load(dir, smallTokens())
	if err != nil {
		t.Fatal(err)
	}
	var sizes []int
	for _, id := range c.IDs[:40] {
		text, err := c.Tok.Decode([]int{id})
		if err != nil {
			t.Fatal(err)
		}
		sizes = append(sizes, len(text))
	}
	if slices.Min(sizes) == slices.Max(sizes) {
		t.Fatalf("every token here has %d bytes, so the test tells nothing", sizes[0])
	}
	var n int
	var pos []int
	for p, size := range sizes {
		pos, n = append(pos, p), n+size
		want := float64(len(pos)) / (math.Ln2 * float64(n))
		if got := c.BitsPerNat(pos); !(math.Abs(got-want) <= 1e-12) {
			t.Errorf("the first %d tokens: %v, want %v", len(pos), got, want)
		}
	}
}

// TestPrompt: a prompt shorter than n is padded in front with "\n" to n ids;
// one as long or longer is kept whole (Sample reads its last n). A character
// outside the vocabulary is an error, and so is a prompt to pad in a
// vocabulary without "\n", but not one that needs no padding. (cmd/mlp's
// TestRunSample barely tells front from back: 30 steps leave the small
// model's next character nearly independent of the order of its context.)
func TestPrompt(t *testing.T) {
	c := &Corpus{Tok: tokenizer.NewChar(abText)}
	tests := []struct {
		prompt string
		want   []int
	}{
		{"", []int{0, 0, 0}},
		{"b", []int{0, 0, 1}},
		{"ąb", []int{0, 2, 1}},
		{"bąb", []int{1, 2, 1}},
		{"b\nąb", []int{1, 0, 2, 1}},
	}
	for _, tt := range tests {
		if got, err := c.Prompt(tt.prompt, 3); err != nil || !slices.Equal(got, tt.want) {
			t.Errorf("Prompt(%q, 3) = %v, %v; want %v", tt.prompt, got, err, tt.want)
		}
	}
	if _, err := c.Prompt("bx", 3); err == nil || !strings.HasPrefix(err.Error(), `prompt "bx": `) {
		t.Errorf(`Prompt("bx") = %v, want an error about the prompt`, err)
	}
	noNewline := &Corpus{Tok: tokenizer.NewChar("ab")}
	if _, err := noNewline.Prompt("a", 2); err == nil || !strings.Contains(err.Error(), `padding it needs "\n"`) {
		t.Errorf(`Prompt("a", 2) without "\n" = %v, want an error about the padding`, err)
	}
	if got, err := noNewline.Prompt("ba", 2); err != nil || !slices.Equal(got, []int{1, 0}) {
		t.Errorf(`Prompt("ba", 2) without "\n" = %v, %v; want [1 0]`, got, err)
	}
}

// TestRealCorpora: phase 5's recipe on the real files (skipped if they were
// not fetched) has the shape and the split of step 1 of tasks/04-mlp.md, and
// the number of parameters of step 10 of tasks/05-deep.md.
func TestRealCorpora(t *testing.T) {
	testutil.Corpus(t, "shakespeare") // skips if the file is missing
	r := Phase5()
	c, err := Load(testutil.DataDir, r)
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Split.Train) != 893394 || len(c.Split.Val) != 111000 || len(c.Train) != 893394 || c.Tok.Size() != 65 {
		t.Errorf("split train %d, val %d, kept %d, V = %d", len(c.Split.Train), len(c.Split.Val), len(c.Train), c.Tok.Size())
	}
	if n := New(r, c).Model.NumParams(); n != 143569 {
		t.Errorf("phase 5's model on shakespeare has %d parameters, want 143,569", n)
	}
}

// TestRealTokens: phase 7's recipe on the real token files of both corpora (skipped if
// cmd/tokenize has not written them) has the split of Reference values of
// tasks/07-gpt.md, whose poem keeps 15 positions that FirstTarget takes, the windows of
// D7, and the 932,608 parameters of D12. A token holds about 2.4 bytes, so a nat is
// about 1/2.4 of what it is on characters. Val and a train fraction hold the same text
// as on characters, byte for byte, here without chunk 0, whose FirstTarget differs.
func TestRealTokens(t *testing.T) {
	for _, tt := range []struct {
		corpus                  string
		ids, train, ends, val   int
		firstVal, firstOfTrain  int
		bitsPerNat, bitsPerChar float64
	}{
		{"shakespeare", 460673, 368635, 357169, 46240, 1609, 416, 0.6010, 1.4427},
		{"pan-tadeusz", 196887, 157865, 153266, 19526, 5710, 16, 0.5940, 1.3384},
	} {
		r := Phase7()
		r.Corpus = tt.corpus
		c, err := Load(testutil.DataDir, r)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		if len(c.IDs) != tt.ids || len(c.Train) != tt.train || len(c.Split.Val) != tt.val || c.Tok.Size() != 1024 ||
			c.Split.Val[0] != tt.firstVal || c.Train[0] != tt.firstOfTrain {
			t.Errorf("%s: %d ids, train %d from %d, val %d from %d, V = %d", tt.corpus, len(c.IDs), len(c.Train), c.Train[0],
				len(c.Split.Val), c.Split.Val[0], c.Tok.Size())
		}
		x := New(r, c)
		if len(x.Train) != tt.ends || x.Model.NumParams() != 932608 {
			t.Errorf("%s: %d ends, %d parameters", tt.corpus, len(x.Train), x.Model.NumParams())
		}
		if got := c.BitsPerNat(c.Split.Val); !(math.Abs(got-tt.bitsPerNat) <= 5e-5) {
			t.Errorf("%s: a nat on val is %v bits per byte, want %v", tt.corpus, got, tt.bitsPerNat)
		}
		r.Vocab = 0
		chars, err := Load(testutil.DataDir, r)
		if err != nil {
			t.Fatal(err)
		}
		if got := chars.BitsPerNat(chars.Split.Val); !(math.Abs(got-tt.bitsPerChar) <= 5e-5) {
			t.Errorf("%s: a nat on the val of characters is %v bits per byte, want %v", tt.corpus, got, tt.bitsPerChar)
		}
		if got, want := textAt(t, c, c.Split.Val), textAt(t, chars, chars.Split.Val); got != want {
			t.Errorf("%s: val on tokens holds %d bytes, on characters %d, or others", tt.corpus, len(got), len(want))
		}
		r.TrainFrac = 0.25
		fewChars, err := Load(testutil.DataDir, r)
		if err != nil {
			t.Fatal(err)
		}
		r.Vocab = 1024
		few, err := Load(testutil.DataDir, r)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := textAt(t, few, few.Train), textAt(t, fewChars, fewChars.Train); got != want {
			t.Errorf("%s: a fourth of train on tokens holds %d bytes, on characters %d, or others", tt.corpus, len(got), len(want))
		}
	}
}
