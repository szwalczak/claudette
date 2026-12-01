package recipe

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"tolk/internal/bigram"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/mlp"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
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
		if c.Name != tt.name || c.Bytes != tt.bytes || c.Tok.Size() != 3 || !slices.Equal(c.IDs, dataset.Uint16s(ids)) ||
			!reflect.DeepEqual(c.Split, split) || !reflect.DeepEqual(c.Train, train) ||
			!slices.Equal(c.Starts, dataset.ChunkStarts(len(ids), 1000)) || c.Stories {
			t.Errorf("cut %d, train-frac %v: Load = %q, %d bytes, V = %d, %d ids, %d train positions; want %q, %d bytes, V = 3, %d ids, %d",
				tt.cut, tt.trainFrac, c.Name, c.Bytes, c.Tok.Size(), len(c.IDs), c.Train.Len(), tt.name, tt.bytes, len(ids), train.Len())
		}
		wantVal, wantAlpha := bigram.Baseline(ids, train.List(), split.Val.List(), 3)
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
		{testutil.CorpusDir(t, distinct(dataset.MaxVocab+1)), func(r *Recipe) {},
			"shakespeare has 65537 distinct characters, and a text holds at most 65536 ids"},
	} {
		r := small()
		tt.change(&r)
		_, err := Load(tt.dir, r)
		hint := strings.Contains(fmtErr(err), "cmd/fetch")
		if err == nil || !strings.Contains(err.Error(), tt.want) || hint != errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load of %+v in %s = %v, want an error containing %q, the hint only for a missing file", r, tt.dir, err, tt.want)
		}
	}
	// The largest vocabulary that a text holds is no error.
	if c, err := Load(testutil.CorpusDir(t, distinct(dataset.MaxVocab)), small()); err != nil {
		t.Errorf("a text of %d distinct characters: %v", dataset.MaxVocab, err)
	} else if c.Tok.Size() != dataset.MaxVocab || c.IDs[len(c.IDs)-1] != dataset.MaxVocab-1 {
		t.Errorf("a text of %d distinct characters: V = %d, the last id %d", dataset.MaxVocab, c.Tok.Size(), c.IDs[len(c.IDs)-1])
	}
}

// distinct returns a text of n distinct characters, from U+0100 on, with no
// surrogate, which UTF-8 cannot hold.
func distinct(n int) string {
	var b strings.Builder
	for r := rune(0x100); n > 0; r++ {
		if utf8.ValidRune(r) {
			b.WriteRune(r)
			n--
		}
	}
	return b.String()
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
			!reflect.DeepEqual(c.Split, split) || !reflect.DeepEqual(c.Train, train) || !slices.Equal(c.Starts, toks.Starts) || c.Stories {
			t.Errorf("train-frac %v: Load = %q, %q, %d bytes, V = %d, %d ids, %d train positions", frac, c.Name, c.Unit, c.Bytes, c.Tok.Size(), len(c.IDs), c.Train.Len())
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

	// LoadTokens reads the files of a tokenizer by its name, whatever made them:
	// those of V = 258 under GPT-2's name are the corpus of Load at train-frac 1,
	// and their val and test hold the bytes of the characters' (D11 of
	// tasks/10-gpt2.md).
	for _, ext := range []string{".bpe", ".shakespeare.tok"} {
		data, err := os.ReadFile(filepath.Join(dir, "tokens", "shakespeare-258"+ext))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tokens", "shakespeare-gpt2"+ext), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	c, err := LoadTokens(dir, "shakespeare", GPT2Tokens)
	if err != nil {
		t.Fatal(err)
	}
	want, err := Load(dir, smallTokens())
	if err != nil {
		t.Fatal(err)
	}
	if c.Name != "shakespeare" || c.Unit != "token" || c.Bytes != want.Bytes || tokenizer.Hash(c.Tok.(*tokenizer.BPE)) != tokenizer.Hash(want.Tok.(*tokenizer.BPE)) ||
		!slices.Equal(c.IDs, want.IDs) || !reflect.DeepEqual(c.Split, want.Split) || !reflect.DeepEqual(c.Train, c.Split.Train) ||
		!reflect.DeepEqual(c.Train, want.Train) || !slices.Equal(c.Starts, want.Starts) || c.Stories {
		t.Errorf("LoadTokens under %q = %q, %q, %d bytes, %d ids, %d train positions; want Load's", GPT2Tokens, c.Name, c.Unit, c.Bytes, len(c.IDs), c.Train.Len())
	}
	cc, err := Load(dir, small())
	if err != nil {
		t.Fatal(err)
	}
	for _, part := range []struct {
		name         string
		tokens, char dataset.Ranges
	}{{"val", c.Split.Val, cc.Split.Val}, {"test", c.Split.Test, cc.Split.Test}} {
		if got, want := textAt(t, c, part.tokens), textAt(t, cc, part.char); got != want {
			t.Errorf("LoadTokens: %s on tokens holds %d bytes, on characters %d, or others", part.name, len(got), len(want))
		}
	}
}

// TestLoadTokensNames: LoadTokens takes GPT-2's name or a V in decimal, and
// nothing else, since the name goes into a path and a command. A missing file
// of either gets the command of cmd/tokenize that writes it.
func TestLoadTokensNames(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	for _, name := range []string{"", "gpt3", "GPT2", "../258", "0", "-258", "+258", "0258", "258 ", "2.5e2"} {
		if _, err := LoadTokens(dir, "shakespeare", name); err == nil || !strings.Contains(err.Error(), fmt.Sprintf("unknown tokenizer %q: want gpt2 or a vocabulary size", name)) {
			t.Errorf("LoadTokens(%q) = %v, want the error of an unknown tokenizer", name, err)
		}
	}
	if _, err := LoadTokens(dir, "shakespeare", "258"); err != nil {
		t.Errorf("LoadTokens(\"258\") = %v", err)
	}
	for name, command := range map[string]string{
		GPT2Tokens: "go run ./cmd/tokenize -corpus shakespeare -gpt2 -out data/tokens",
		"1024":     "go run ./cmd/tokenize -corpus shakespeare -vocab 1024 -out data/tokens",
	} {
		_, err := LoadTokens(dir, "shakespeare", name)
		if !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), "(run "+command+")") {
			t.Errorf("LoadTokens(%q) without its files = %v, want a missing file and the hint %q", name, err, command)
		}
	}
}

// TestLoadTokensMapped: a token file is mapped once for the process (D5 of
// tasks/08-tinystories.md). Two loads of a corpus share its ids, and a file
// replaced since is mapped anew, while the corpus loaded before reads on from
// the old mapping.
func TestLoadTokensMapped(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	toks := tokentest.Files(t, dir, abText, tokensV)
	load := func() *Corpus {
		t.Helper()
		c, err := Load(dir, smallTokens())
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	first, again := load(), load()
	if &first.IDs[0] != &again.IDs[0] || !slices.Equal(first.IDs, toks.IDs) {
		t.Error("two loads of a token file do not share its ids")
	}
	other := tokentest.Files(t, dir, strings.Repeat("ab cd\n", 2400), tokensV)
	replaced := load()
	if &replaced.IDs[0] == &first.IDs[0] || !slices.Equal(replaced.IDs, other.IDs) {
		t.Error("a replaced token file loads its old ids")
	}
	if !slices.Equal(first.IDs, toks.IDs) {
		t.Error("the corpus loaded before the replace no longer reads its ids")
	}
}

// TestLoadTokensChanged: a token file that changed since it was mapped is
// mapped anew, whichever of the three tells: another file renamed over its name
// with the same size and time of modification, or the same file rewritten in
// place, its inode kept, with only a new size (its time set back) or only a new
// time. Each new file is refused, so the error shows that Load read it. Nothing
// reads the old mapping afterwards: an in-place write may have taken its pages.
func TestLoadTokensChanged(t *testing.T) {
	inPlace := func(path string, write func(io.Writer) error) error {
		var b bytes.Buffer
		if err := write(&b); err != nil {
			return err
		}
		return os.WriteFile(path, b.Bytes(), 0o644)
	}
	flipHash := func(b []byte) []byte { b[24] ^= 1; return b } // a byte of the tokenizer's hash
	for _, tt := range []struct {
		name    string
		replace func(string, func(io.Writer) error) error
		change  func([]byte) []byte
		later   time.Duration // added to the old time of modification
		want    string
	}{
		{"another file, the old size and time", cli.ReplaceFile, flipHash, 0, "were made by the tokenizer"},
		{"in place, a new size, the old time", inPlace, func(b []byte) []byte { return append(b, 0, 0) }, 0, "2 for each of"},
		{"in place, the old size, a new time", inPlace, flipHash, time.Second, "were made by the tokenizer"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := testutil.CorpusDir(t, abText)
			tokentest.Files(t, dir, abText, tokensV)
			if _, err := Load(dir, smallTokens()); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(dir, "tokens", "shakespeare-258.shakespeare.tok")
			info, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			file, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			err = tt.replace(path, func(w io.Writer) error {
				_, err := w.Write(tt.change(file))
				return err
			})
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Chtimes(path, time.Time{}, info.ModTime().Add(tt.later)); err != nil {
				t.Fatal(err)
			}
			if _, err := Load(dir, smallTokens()); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Load = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

// textAt returns the text of c's ids at the positions pos.
func textAt(t *testing.T, c *Corpus, pos dataset.Ranges) string {
	t.Helper()
	ids := make([]int, 0, pos.Len())
	for _, p := range pos.List() {
		ids = append(ids, int(c.IDs[p]))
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
		{"tokens that do not read", corrupt("shakespeare-258.shakespeare.tok"), nil, "shakespeare-258.shakespeare.tok: 1 bytes, too short for a header of 56", false},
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
		}, nil, "the files of shakespeare-258 have V = 257, want vocab = 258 (run " + command, false},
		{"a token file of another V", func(t *testing.T, dir string) {
			toks := tokentest.Files(t, dir, abText, tokensV)
			toks.V = 300
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
		}, nil, "the files of shakespeare-258 have V = 258 and 300 (run " + command, false},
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
		}, nil, "the files of shakespeare-258 have V = 257 and 258 (run " + command, false},
		{"no tokens at all", func(t *testing.T, dir string) {
			toks := tokentest.Files(t, dir, abText, tokensV)
			toks.Starts, toks.IDs = nil, nil
			tokentest.WriteTokens(t, dir, "shakespeare-258", toks)
		}, nil, "shakespeare has 0 tokens, too few for a val split", false},
		{"an unknown corpus", nil, func(r *Recipe) { r.Corpus = "../shakespeare" }, `unknown corpus "../shakespeare": want one of [pan-tadeusz shakespeare polishstories tinystories oasst]`, false},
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
		text, err := c.Tok.Decode([]int{int(id)})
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
		want   []uint16
	}{
		{"", []uint16{0, 0, 0}},
		{"b", []uint16{0, 0, 1}},
		{"ąb", []uint16{0, 2, 1}},
		{"bąb", []uint16{1, 2, 1}},
		{"b\nąb", []uint16{1, 0, 2, 1}},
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
	if got, err := noNewline.Prompt("ba", 2); err != nil || !slices.Equal(got, []uint16{1, 0}) {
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
	if c.Split.Train.Len() != 893394 || c.Split.Val.Len() != 111000 || c.Train.Len() != 893394 || c.Tok.Size() != 65 {
		t.Errorf("split train %d, val %d, kept %d, V = %d", c.Split.Train.Len(), c.Split.Val.Len(), c.Train.Len(), c.Tok.Size())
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
		if len(c.IDs) != tt.ids || c.Train.Len() != tt.train || c.Split.Val.Len() != tt.val || c.Tok.Size() != 1024 ||
			c.Split.Val.At(0) != tt.firstVal || c.Train.At(0) != tt.firstOfTrain {
			t.Errorf("%s: %d ids, train %d from %d, val %d from %d, V = %d", tt.corpus, len(c.IDs), c.Train.Len(), c.Train.At(0),
				c.Split.Val.Len(), c.Split.Val.At(0), c.Tok.Size())
		}
		x := New(r, c)
		if x.Train.Len() != tt.ends || x.Model.NumParams() != 932608 {
			t.Errorf("%s: %d ends, %d parameters", tt.corpus, x.Train.Len(), x.Model.NumParams())
		}
		if got := c.BitsPerNat(c.Split.Val.List()); !(math.Abs(got-tt.bitsPerNat) <= 5e-5) {
			t.Errorf("%s: a nat on val is %v bits per byte, want %v", tt.corpus, got, tt.bitsPerNat)
		}
		r.Vocab = 0
		chars, err := Load(testutil.DataDir, r)
		if err != nil {
			t.Fatal(err)
		}
		if got := chars.BitsPerNat(chars.Split.Val.List()); !(math.Abs(got-tt.bitsPerChar) <= 5e-5) {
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

// TestRealGPT2Tokens: the real corpora in GPT-2's tokens, as cmd/tokenize -gpt2
// writes them (D11 of tasks/10-gpt2.md), have the split of our own: val and
// test decode to the bytes of the characters' val and test on the two texts,
// and of the tokens of V = 4096 on the stories, and each corpus holds the same
// bytes. So GPT-2 and our models are scored on the same text, but in segment 0,
// chunk or story, whose first FirstTarget ids no part holds: 16 of GPT-2's ids
// are other bytes than 16 of ours. The test compares the parts without it, and
// logs the bytes of each part whole. The texts take a second; the stories, an
// experiment, about 3 s. Skipped without the files.
func TestRealGPT2Tokens(t *testing.T) {
	for _, corpus := range []string{"shakespeare", "pan-tadeusz", "polishstories", "tinystories"} {
		t.Run(corpus, func(t *testing.T) {
			r := Phase7()
			r.Corpus, r.Vocab = corpus, 0
			if dataset.IsStoryCorpus(corpus) {
				testutil.Experiment(t)
				r.Vocab, r.Context, r.Dropout = 4096, 256, 0
			}
			c, err := LoadTokens(testutil.DataDir, corpus, GPT2Tokens)
			if errors.Is(err, fs.ErrNotExist) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			ours, err := Load(testutil.DataDir, r)
			if errors.Is(err, fs.ErrNotExist) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			if c.Tok.Size() != 50257 || c.Bytes != ours.Bytes || len(c.Starts) != len(ours.Starts) || c.Stories != ours.Stories {
				t.Errorf("GPT-2's: V = %d, %d bytes in %d segments; ours %d bytes in %d", c.Tok.Size(), c.Bytes, len(c.Starts), ours.Bytes, len(ours.Starts))
			}
			for _, part := range []struct {
				name       string
				gpt2, ours dataset.Ranges
			}{{"val", c.Split.Val, ours.Split.Val}, {"test", c.Split.Test, ours.Split.Test}} {
				if got, want := textAt(t, c, part.gpt2.From(c.Starts[1])), textAt(t, ours, part.ours.From(ours.Starts[1])); got != want {
					t.Errorf("%s after segment 0 in GPT-2's tokens holds %d bytes, in ours %d, or others", part.name, len(got), len(want))
				}
				t.Logf("%s: %s holds %d of GPT-2's tokens, %d bytes; ours %d", corpus, part.name, part.gpt2.Len(),
					len(textAt(t, c, part.gpt2)), len(textAt(t, ours, part.ours)))
			}
		})
	}
}
