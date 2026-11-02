package recipe

import (
	"encoding/json"
	"errors"
	"fmt"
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
	"llm/internal/gpt"
	"llm/internal/mlp"
	"llm/internal/optim"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
	"llm/internal/trainer"
)

// abText is 4,000 lines "ąb", 12,000 characters in 16,000 bytes; V = 3
// ("\n" = 0, b = 1, ą = 2). Its 12 chunks of 1,000 put one in val, one in
// test and ten in train, as cmd/mlp's tests have it.
var abText = strings.Repeat("ąb\n", 4000)

// small is phase 4's recipe at a size that trains in a moment.
func small() Recipe {
	r := Phase4()
	r.Context, r.Emb, r.Hidden, r.Batch, r.Steps, r.Every = 2, 2, 4, 8, 30, 10
	return r
}

// smallGPT is phase 7's recipe on Shakespeare's characters, where p stays 0 (D11
// of tasks/07-gpt.md), at a size that trains in a moment.
func smallGPT() Recipe {
	r := Phase7()
	r.Vocab, r.Dropout, r.Context, r.Emb, r.Heads, r.Layers = 0, 0, 8, 8, 2, 2
	r.Batch, r.Steps, r.Warmup, r.Every = 4, 6, 2, 3
	return r
}

// smallTokens is smallGPT on the tokens of tokenFiles.
func smallTokens() Recipe {
	r := smallGPT()
	r.Vocab = tokensV
	return r
}

// tokensV is the V of the tokenizer of tokenFiles: the 256 bytes and 2 merges.
const tokensV = 258

// tokenFiles writes what cmd/tokenize -vocab v -out dir/tokens writes of text, a
// corpus "shakespeare": a tokenizer trained on the whole text and the tokens of its
// chunks, each encoded on its own. It returns the tokens as they were written.
func tokenFiles(t *testing.T, dir, text string, v int) dataset.Tokens {
	t.Helper()
	segs := dataset.Segments(text, dataset.Chunk)
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, seg := range segs {
		words.Add(seg, 1)
	}
	tok, _, err := tokenizer.TrainBPE(words, v-256)
	if err != nil {
		t.Fatal(err)
	}
	ids, starts, err := tokenizer.EncodeSegments(tok, segs)
	if err != nil {
		t.Fatal(err)
	}
	toks := dataset.Tokens{V: v, Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: ids}
	writeTokens(t, dir, fmt.Sprintf("shakespeare-%d", v), toks)
	var bpe strings.Builder
	if _, err := tok.WriteTo(&bpe); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens", fmt.Sprintf("shakespeare-%d.bpe", v)), []byte(bpe.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return toks
}

// writeTokens writes toks as the token file of the tokenizer base in dir/tokens.
func writeTokens(t *testing.T, dir, base string, toks dataset.Tokens) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "tokens"), 0o755); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if err := dataset.WriteTokens(&b, toks); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens", base+".shakespeare.tok"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestPresets: the presets pass Check and have the shapes of their phases;
// phase 4's flags are cmd/mlp's defaults, none, phase 7's are cmd/train's, none,
// and phase 5's are the command in CLAUDE.md, with its rate written as 0.003.
func TestPresets(t *testing.T) {
	for _, tt := range []struct {
		r     Recipe
		shape string
		args  string
	}{
		{Phase4(), "n = 8, d = 16, H = 256, tanh", ""},
		{Phase5(), "n = 8, d = 16, H = 128, L = 8, residual, LayerNorm, gelu",
			"-layers 8 -hidden 128 -norm layer -residual -act gelu -opt adamw -lr 0.003 -wd 0.01 -sched cosine -warmup 500 -clip 2"},
		{Phase7(), "T = 64, d = 128, h = 4, L = 4, V = 1024, dropout 0.1", ""},
	} {
		if err := tt.r.Check(); err != nil {
			t.Errorf("%s: Check = %v", tt.shape, err)
		}
		if got := tt.r.Shape(); got != tt.shape {
			t.Errorf("Shape = %q, want %q", got, tt.shape)
		}
		if got := strings.Join(tt.r.Args(), " "); got != tt.args {
			t.Errorf("%s: Args = %q, want %q", tt.shape, got, tt.args)
		}
	}
}

// TestPhase7: phase 7's recipe is the last row of D12 of tasks/07-gpt.md, all of it.
func TestPhase7(t *testing.T) {
	want := Recipe{Corpus: "shakespeare", TrainFrac: 1, Vocab: 1024, Model: GPT, Context: 64, Emb: 128, Layers: 4, Heads: 4, Dropout: 0.1,
		Opt: "adamw", LR: 0.003, Beta2: 0.999, WD: 0.01, Sched: "cosine", Warmup: 400, Clip: 2,
		Batch: 32, Steps: 4000, Every: 500, Seed: 1}
	if got := Phase7(); got != want {
		t.Errorf("Phase7() = %+v, want %+v", got, want)
	}
}

// TestJSON: a recipe's JSON keys are the flags' names, and it reads back as the
// same recipe.
func TestJSON(t *testing.T) {
	b, err := json.Marshal(Phase5())
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"corpus":"shakespeare","cut":0,"train-frac":1,"vocab":0,"model":"mlp","context":8,"emb":16,"layers":8,` +
		`"heads":0,"untied":false,"dropout":0,"hidden":128,"norm":"layer",` +
		`"residual":true,"gain":0,"act":"gelu","opt":"adamw","lr":0.003,"momentum":0,"beta2":0.999,"l2":0,"wd":0.01,` +
		`"sched":"cosine","drop":0,"warmup":500,"clip":2,"batch":64,"steps":50000,"every":2500,"seed":1}`
	if string(b) != want {
		t.Errorf("JSON of Phase5:\n%s\nwant\n%s", b, want)
	}
	var r Recipe
	if err := json.Unmarshal(b, &r); err != nil || r != Phase5() {
		t.Errorf("the JSON reads back as %+v (%v), want Phase5()", r, err)
	}
}

// TestCheckUnread: a setting of the optimizer or the schedule passes Check in
// its range if the choice reads it, and only as 0 if not, with an error that
// names the setting and the choice (D4 of tasks/05b-studio.md); 0 passes for
// every one of them that is read, too, except drop's share, which must be
// above 0. cmd/mlp's tests reach these errors only through its flags, and
// never those of beta2 with sgd and drop with cosine, which cmd/mlp checks
// itself.
func TestCheckUnread(t *testing.T) {
	opts, scheds := []string{"sgd", "adam", "adamw"}, []string{"drop", "cosine"}
	settings := []struct {
		name  string
		set   func(r *Recipe, v float64)
		value float64  // a value in range, not 0
		among []string // the optimizers or the schedules
		read  []string // those of them that read it
	}{
		{"momentum", func(r *Recipe, v float64) { r.Momentum = v }, 0.9, opts, []string{"sgd"}},
		{"beta2", func(r *Recipe, v float64) { r.Beta2 = v }, 0.95, opts, []string{"adam", "adamw"}},
		{"l2", func(r *Recipe, v float64) { r.L2 = v }, 0.01, opts, []string{"sgd", "adam"}},
		{"wd", func(r *Recipe, v float64) { r.WD = v }, 0.01, opts, []string{"adamw"}},
		{"drop", func(r *Recipe, v float64) { r.Drop = v }, 0.5, scheds, []string{"drop"}},
		{"warmup", func(r *Recipe, v float64) { r.Warmup = int(v) }, 5, scheds, []string{"cosine"}},
	}
	for _, s := range settings {
		for _, choice := range s.among {
			r := small() // sgd and drop, with only their own settings set
			switch choice {
			case "adam", "adamw":
				r.Opt, r.Beta2 = choice, 0
			case "cosine":
				r.Sched, r.Drop = choice, 0
			}
			read := slices.Contains(s.read, choice)
			s.set(&r, s.value)
			err := r.Check()
			switch {
			case read && err != nil:
				t.Errorf("%s = %v with %s, which reads it: Check = %v", s.name, s.value, choice, err)
			case !read && (err == nil || !strings.Contains(err.Error(), s.name+" = ") || !strings.Contains(err.Error(), " "+choice)):
				t.Errorf("%s = %v with %s, which does not read it: Check = %v, want an error naming both", s.name, s.value, choice, err)
			}
			s.set(&r, 0)
			if err := r.Check(); (err == nil) != (s.name != "drop" || !read) {
				t.Errorf("%s = 0 with %s: Check = %v", s.name, choice, err)
			}
		}
	}
}

// TestCheck: the errors of Check that cmd/mlp's TestRunErrors does not reach
// through its flags, or reaches only after them: the shape's, which are
// mlp.Config.Check's (D5), and V, which a recipe does not have and Check
// takes as 1; the rate of every step; and the first failing field named.
func TestCheck(t *testing.T) {
	tests := []struct {
		change func(r *Recipe)
		want   string // a prefix of the error; "": none
	}{
		{func(r *Recipe) {}, ""},
		{func(r *Recipe) { r.Context = 0 }, "context = 0, want 1 to 16"},
		{func(r *Recipe) { r.Norm = "" }, `unknown normalization ""`},
		{func(r *Recipe) { r.Opt = "" }, `unknown optimizer ""`},
		{func(r *Recipe) { r.Sched = "" }, `unknown schedule ""`},
		{func(r *Recipe) { r.Steps, r.Every = 0, 0 }, "every = 0, want ≥ 1"},
		{func(r *Recipe) { r.Steps = 0 }, ""},
		{func(r *Recipe) { r.Batch, r.Norm = 2, "batch" }, ""},
		{func(r *Recipe) { r.Cut = 1 }, ""},
		{func(r *Recipe) { r.Clip = math.MaxFloat64 }, ""},
		{func(r *Recipe) { r.LR = math.MaxFloat32 }, ""},
		{func(r *Recipe) { r.Sched, r.Drop, r.Warmup = "cosine", 0, 30 }, ""},
		{func(r *Recipe) { r.LR, r.Sched, r.Drop, r.Warmup = 1e-44, "cosine", 0, 20 }, "lr = 1e-44 gives step 0 the rate 0 in float32"},
		{func(r *Recipe) { r.Opt, r.Beta2, r.L2 = "adam", 0, -0.1 }, "l2 = -0.1, want"}, // cmd/mlp's tests: sgd's only
		{func(r *Recipe) { r.Emb, r.Batch = 0, 0 }, "emb = 0"},                          // the shape is checked first
	}
	for _, tt := range tests {
		r := small()
		tt.change(&r)
		err := r.Check()
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.HasPrefix(err.Error(), tt.want)) {
			t.Errorf("Check(%+v) = %v, want %q", r, err, tt.want)
		}
	}
}

// TestCheckModel: a recipe's model is mlp or gpt, each refuses the fields of the
// other, naming the field and the model, a GPT's shape is gpt.Config.Check's, and
// tokens start at the 256 bytes and take no cut. The settings of the optimizers and
// schedules hold for a GPT as they do for an MLP.
func TestCheckModel(t *testing.T) {
	tests := []struct {
		base   func() Recipe
		change func(r *Recipe)
		want   string // a prefix of the error; "": none
	}{
		{small, func(r *Recipe) {}, ""},
		{smallGPT, func(r *Recipe) {}, ""},
		{smallTokens, func(r *Recipe) {}, ""},
		{small, func(r *Recipe) { r.Model = "" }, `unknown model ""`},
		{small, func(r *Recipe) { r.Model = "rnn" }, `unknown model "rnn"`},
		{small, func(r *Recipe) { r.Vocab = 1024 }, "vocab = 1024 with model mlp"},
		{small, func(r *Recipe) { r.Heads = 4 }, "heads = 4 with model mlp"},
		{small, func(r *Recipe) { r.Untied = true }, "untied = true with model mlp"},
		{small, func(r *Recipe) { r.Dropout = 0.2 }, "dropout = 0.2 with model mlp"},
		{smallGPT, func(r *Recipe) { r.Hidden = 4 }, "hidden = 4 with model gpt"},
		{smallGPT, func(r *Recipe) { r.Norm = "none" }, `norm = "none" with model gpt`},
		{smallGPT, func(r *Recipe) { r.Residual = true }, "residual = true with model gpt"},
		{smallGPT, func(r *Recipe) { r.Gain = 1 }, "gain = 1 with model gpt"},
		{smallGPT, func(r *Recipe) { r.Act = "gelu" }, `act = "gelu" with model gpt`},
		{smallGPT, func(r *Recipe) { r.Context = 0 }, "context = 0, want ≥ 1"},
		{smallGPT, func(r *Recipe) { r.Context = 65536 }, ""},
		{smallGPT, func(r *Recipe) { r.Emb = 0 }, "emb = 0, want ≥ 1"},
		{smallGPT, func(r *Recipe) { r.Heads = 3 }, "heads = 3, want a divisor of emb = 8"},
		{smallGPT, func(r *Recipe) { r.Heads = 0 }, "heads = 0, want a divisor of emb = 8"},
		{smallGPT, func(r *Recipe) { r.Layers = 0 }, "layers = 0, want ≥ 1"},
		{smallGPT, func(r *Recipe) { r.Untied = true }, ""},
		{smallGPT, func(r *Recipe) { r.Dropout = 0.2 }, ""},
		{smallGPT, func(r *Recipe) { r.Dropout = 0.999 }, ""},
		{smallGPT, func(r *Recipe) { r.Dropout = -0.1 }, "dropout = -0.1, want 0 ≤ p < 1"},
		{smallGPT, func(r *Recipe) { r.Dropout = 1 }, "dropout = 1, want 0 ≤ p < 1"},
		{smallGPT, func(r *Recipe) { r.Dropout = 1 - 1e-12 }, "dropout = 1, want 0 ≤ p < 1"}, // 1 in float32, the model's
		{smallGPT, func(r *Recipe) { r.Dropout = math.NaN() }, "dropout = NaN, want 0 ≤ p < 1"},
		{smallGPT, func(r *Recipe) { r.Vocab = -1 }, "vocab = -1, want 0 for characters"},
		{smallGPT, func(r *Recipe) { r.Vocab = 255 }, "vocab = 255, want 0 for characters"},
		{smallGPT, func(r *Recipe) { r.Vocab = 256 }, ""},
		{smallGPT, func(r *Recipe) { r.Cut = 5 }, ""},
		{smallTokens, func(r *Recipe) { r.Cut = 5 }, "cut = 5 with vocab = 258: a cut counts characters"},
		{smallGPT, func(r *Recipe) { r.Opt = "sgd" }, "beta2 = 0.999 with -opt sgd"},
		{smallGPT, func(r *Recipe) { r.Opt, r.Beta2, r.WD = "sgd", 0, 0 }, ""},
		{smallGPT, func(r *Recipe) { r.Sched = "drop" }, "drop = 0, want a share"},
		{smallGPT, func(r *Recipe) { r.Sched, r.Drop, r.Warmup = "drop", 0.5, 0 }, ""},
		{smallGPT, func(r *Recipe) { r.Batch = 0 }, "batch = 0, want ≥ 1"},
	}
	for _, tt := range tests {
		r := tt.base()
		tt.change(&r)
		err := r.Check()
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.HasPrefix(err.Error(), tt.want)) {
			t.Errorf("Check(%+v) = %v, want %q", r, err, tt.want)
		}
	}
}

// TestArgs: Args lists the flags away from cmd/mlp's defaults in a fixed
// order, a bool without a value, a float in its shortest form; -lr always for
// adam and adamw, -beta2 only away from 0.999, and nothing for the settings
// that the choice does not read, which are 0. cmd/mlp's TestRecipeArgs
// parses them back.
func TestArgs(t *testing.T) {
	tests := []struct {
		change func(r *Recipe)
		want   string
	}{
		{func(r *Recipe) { r.Seed = 1<<64 - 1 }, "-seed 18446744073709551615"},
		{func(r *Recipe) { r.LR = math.Nextafter(0.3, 1) }, "-lr 0.30000000000000004"},
		{func(r *Recipe) { r.Steps, r.Drop = 100, 1 }, "-drop 1 -steps 100"},
		{func(r *Recipe) { r.Opt, r.Beta2 = "adam", optim.AdamBeta2 }, "-opt adam -lr 0.3"},
		{func(r *Recipe) { r.Opt, r.Beta2 = "adamw", 0 }, "-opt adamw -lr 0.3 -beta2 0"},
		{func(r *Recipe) { r.Sched, r.Drop = "cosine", 0 }, "-sched cosine"},
		{func(r *Recipe) { r.Corpus, r.Cut, r.TrainFrac = "pan-tadeusz", 10003, 0.5 }, "-corpus pan-tadeusz -cut 10003 -train-frac 0.5"},
		{func(r *Recipe) { r.Layers, r.Gain, r.Residual = 2, 1e-7, true }, "-layers 2 -residual -gain 1e-07"},
		{func(r *Recipe) { r.Corpus = "true" }, "-corpus true"}, // only a bool flag goes without a value
	}
	for _, tt := range tests {
		r := Phase4()
		tt.change(&r)
		if got := strings.Join(r.Args(), " "); got != tt.want {
			t.Errorf("Args of %+v = %q, want %q", r, got, tt.want)
		}
	}
}

// TestArgsGPT: for a GPT Args lists the flags away from cmd/train's defaults, which
// are Phase7's, whatever the optimizer and the schedule: a setting that the choice
// does not read is 0, and so is away from them. cmd/train's TestRecipeArgs parses
// them back.
func TestArgsGPT(t *testing.T) {
	tests := []struct {
		change func(r *Recipe)
		want   string
	}{
		{func(r *Recipe) { r.Vocab = 0 }, "-vocab 0"},
		{func(r *Recipe) { r.Untied = true }, "-untied"},
		{func(r *Recipe) { r.Dropout = 0.2 }, "-dropout 0.2"},
		{func(r *Recipe) { r.Vocab, r.Dropout = 0, 0 }, "-vocab 0 -dropout 0"},
		{func(r *Recipe) { r.Corpus, r.Context, r.Emb, r.Layers, r.Heads = "pan-tadeusz", 32, 64, 2, 2 },
			"-corpus pan-tadeusz -context 32 -emb 64 -layers 2 -heads 2"},
		{func(r *Recipe) { r.Opt, r.WD = "adam", 0 }, "-opt adam -wd 0"},
		{func(r *Recipe) { r.Opt, r.Beta2, r.WD, r.Momentum = "sgd", 0, 0, 0.9 }, "-opt sgd -momentum 0.9 -beta2 0 -wd 0"},
		{func(r *Recipe) { r.Sched, r.Drop, r.Warmup = "drop", 0.5, 0 }, "-sched drop -drop 0.5 -warmup 0"},
		{func(r *Recipe) { r.LR = 1e-3 }, "-lr 0.001"},
	}
	for _, tt := range tests {
		r := Phase7()
		tt.change(&r)
		if got := strings.Join(r.Args(), " "); got != tt.want {
			t.Errorf("Args of %+v = %q, want %q", r, got, tt.want)
		}
	}
}

// TestShape: the parts of Shape beyond phase 4's appear only where they are
// not its own, in a fixed order, and a GPT says T, d, h and L, and V, an untied
// head and dropout where it has them.
func TestShape(t *testing.T) {
	r := small()
	r.Layers, r.Residual, r.Gain, r.Norm = 3, true, 1, "batch"
	if got, want := r.Shape(), "n = 2, d = 2, H = 4, L = 3, residual, gain 1, BatchNorm, tanh"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g := smallGPT()
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g.Vocab, g.Untied, g.Dropout = 1024, true, 0.2
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
}

// TestPad: an MLP's prompt is padded to its context, and a GPT's to one id.
func TestPad(t *testing.T) {
	if got := small().Pad(); got != 2 {
		t.Errorf("an MLP's Pad = %d, want its context, 2", got)
	}
	if got := smallGPT().Pad(); got != 1 {
		t.Errorf("a GPT's Pad = %d, want 1", got)
	}
}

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
	toks := tokenFiles(t, dir, abText, tokensV)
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
			tokenFiles(t, dir, strings.Repeat("ab cd\n", 2400), tokensV)
			toks := tokenFiles(t, dir, abText, tokensV)
			toks.Tokenizer[0] ^= 1
			writeTokens(t, dir, "shakespeare-258", toks)
		}, nil, "the tokens of shakespeare-258 were made by the tokenizer", false},
		{"files of another V", func(t *testing.T, dir string) {
			toks := tokenFiles(t, dir, abText, 257)
			writeTokens(t, dir, "shakespeare-258", toks)
			data, err := os.ReadFile(filepath.Join(dir, "tokens", "shakespeare-257.bpe"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "tokens", "shakespeare-258.bpe"), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}, nil, "the files of shakespeare-258 have V = 257 and 257, want vocab = 258", false},
		{"a token file of another V", func(t *testing.T, dir string) {
			toks := tokenFiles(t, dir, abText, tokensV)
			toks.V = 300
			writeTokens(t, dir, "shakespeare-258", toks)
		}, nil, "the files of shakespeare-258 have V = 258 and 300, want vocab = 258", false},
		{"a tokenizer of another V", func(t *testing.T, dir string) {
			toks := tokenFiles(t, dir, abText, 257)
			toks.V = tokensV
			writeTokens(t, dir, "shakespeare-258", toks)
			data, err := os.ReadFile(filepath.Join(dir, "tokens", "shakespeare-257.bpe"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "tokens", "shakespeare-258.bpe"), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}, nil, "the files of shakespeare-258 have V = 257 and 258, want vocab = 258", false},
		{"no tokens at all", func(t *testing.T, dir string) {
			toks := tokenFiles(t, dir, abText, tokensV)
			toks.Starts, toks.IDs = nil, nil
			writeTokens(t, dir, "shakespeare-258", toks)
		}, nil, "shakespeare has 0 tokens, too few for a val split", false},
		{"an unknown corpus", nil, func(r *Recipe) { r.Corpus = "../shakespeare" }, `unknown corpus "../shakespeare": want one of [pan-tadeusz shakespeare]`, false},
		{"no train chunk", nil, func(r *Recipe) { r.TrainFrac = 0.09 }, "train-frac = 0.09 keeps none of the train chunks", false},
		{"no window", nil, func(r *Recipe) { r.Context = 100000 }, "context = 100000: no window", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := testutil.CorpusDir(t, abText)
			tokenFiles(t, dir, abText, tokensV)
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
	tokenFiles(t, dir, abText, tokensV)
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

// TestNew: a run of a recipe is its model over the corpus's vocabulary,
// drawn from its seed, its optimizer, and its training settings, with the
// batches drawn from the seed + 1 and no hooks; the same recipe gives the
// same model, and trainer.Run the same log; a recipe that fails Check panics
// with its error.
func TestNew(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := small()
	r.Opt, r.LR, r.Beta2, r.WD, r.Clip, r.Seed = "adamw", 0.01, 0.95, 0.1, 0.5, 7
	r.Sched, r.Drop, r.Warmup = "cosine", 0, 5
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	if got, want := x.Model.(*mlp.Model).Config, r.config(3); got != want {
		t.Errorf("model config %+v, want %+v", got, want)
	}
	if _, ok := x.Opt.(*optim.Adam); !ok || x.Name != "AdamW, β₂ 0.95" || x.Decay != "weight decay 0.1" {
		t.Errorf("optimizer %T, %q, %q; want AdamW, β₂ 0.95 and weight decay 0.1", x.Opt, x.Name, x.Decay)
	}
	tc := x.TC
	if tc.Batch != 8 || tc.Steps != 30 || tc.Every != 10 || tc.Clip != 0.5 || tc.Seed != 8 || tc.Report != nil ||
		x.When != ", warmup 5 steps, cosine to lr/10 at step 30" {
		t.Errorf("TC %+v, when %q", tc, x.When)
	}
	lr := float32(0.01)
	want := optim.WarmupCosine(lr, lr/10, 5, 30)
	for s := range 31 {
		if tc.LR(s) != want(s) {
			t.Errorf("step %d: rate %v, want %v", s, tc.LR(s), want(s))
		}
	}
	y := New(r, c)
	for i, p := range x.Model.Params() {
		if !slices.Equal(p.W.Data, y.Model.Params()[i].W.Data) {
			t.Errorf("two runs of one recipe differ in parameter %d", i)
		}
	}
	a := trainer.Run(x.Model, c.IDs, c.Train, c.Split.Val, x.Opt, x.TC)
	b := trainer.Run(y.Model, c.IDs, c.Train, c.Split.Val, y.Opt, y.TC)
	if fmt.Sprint(a) != fmt.Sprint(b) || len(a) != 4 { // %v writes a float64 in the digits that read back as it, and NaN as NaN
		t.Errorf("two runs of one recipe log\n%+v\n%+v", a, b)
	}

	bad := r
	bad.Momentum = 0.9
	defer func() {
		if p := recover(); p != "recipe: New: "+bad.Check().Error() {
			t.Errorf("New of a recipe that fails Check: panic %v", p)
		}
	}()
	New(bad, c)
}

// TestNewGPT: a run of a GPT recipe is the model of its shape over the corpus's
// vocabulary, drawn from its seed at the model's own init, trained on the ends of the
// windows inside the train chunks, its train column in runs from the seed of the
// batches at Loss's stride; the same recipe gives the same model and the same log, on
// tokens too; an untied recipe builds an untied head; and an MLP trains on the corpus's
// positions, with a random sample.
func TestNewGPT(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokenFiles(t, dir, abText, tokensV)
	dropped := func() Recipe {
		r := smallTokens()
		r.Dropout = 0.25
		return r
	}
	for _, base := range []func() Recipe{smallGPT, smallTokens, dropped} {
		r := base()
		r.Seed = 7
		c, err := Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		x := New(r, c)
		shape := gpt.Config{V: c.Tok.Size(), T: 8, D: 8, Heads: 2, L: 2, Dropout: float32(r.Dropout)}
		m, ok := x.Model.(*gpt.Model)
		if !ok || m.Config != shape {
			t.Fatalf("model %T, want a GPT of the shape %+v", x.Model, shape)
		}
		want := gpt.New(shape, tensor.NewRNG(7))
		for i, p := range m.Params() {
			if !slices.Equal(p.W.Data, want.Params()[i].W.Data) {
				t.Errorf("parameter %d is not what the seed draws", i)
			}
		}
		if !slices.Equal(x.Train, gpt.Windows(c.Train, 8)) {
			t.Errorf("Train holds %d ends, want the %d windows inside train", len(x.Train), len(gpt.Windows(c.Train, 8)))
		}
		if got := x.TC.TrainSample; !slices.Equal(got, gpt.Runs(x.Train, 4, len(c.Split.Val), 8)) {
			t.Errorf("a train column of %d positions, want gpt.Runs at the stride T/2 from the seed of the batches", len(got))
		}
		if x.Recipe != r || x.TC.Batch != 4 || x.TC.Steps != 6 || x.TC.Every != 3 || x.TC.Clip != 2 || x.TC.Seed != 8 || x.TC.Report != nil {
			t.Errorf("Recipe %+v, TC %+v", x.Recipe, x.TC)
		}
		y := New(r, c)
		a := trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val, x.Opt, x.TC)
		b := trainer.Run(y.Model, c.IDs, y.Train, c.Split.Val, y.Opt, y.TC)
		if fmt.Sprint(a) != fmt.Sprint(b) || len(a) != 3 {
			t.Errorf("two runs of one recipe log\n%+v\n%+v", a, b)
		}
	}

	r := smallGPT()
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	tied := New(r, c).Model
	r.Untied = true
	if m := New(r, c).Model; !m.(*gpt.Model).Config.Untied || m.NumParams() != tied.NumParams()+c.Tok.Size()*r.Emb {
		t.Errorf("an untied recipe has %d parameters, tied %d, want a table V×d more", m.NumParams(), tied.NumParams())
	}

	r = smallGPT()
	r.Context, r.Emb = 1, 2 // T/2 = 0, and Loss's stride is 1
	c, err = Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	if got := New(r, c).TC.TrainSample; len(got) != len(c.Split.Val) {
		t.Errorf("T = 1: a train column of %d positions, want %d", len(got), len(c.Split.Val))
	}

	cm, err := Load(dir, small())
	if err != nil {
		t.Fatal(err)
	}
	if x := New(small(), cm); !slices.Equal(x.Train, cm.Train) || x.TC.TrainSample != nil {
		t.Errorf("an MLP trains on %d positions with a train column of %d, want the corpus's %d and a random sample", len(x.Train), len(x.TC.TrainSample), len(cm.Train))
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
