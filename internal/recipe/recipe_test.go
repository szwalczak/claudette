package recipe

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/mlp"
	"llm/internal/optim"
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

// TestPresets: both presets pass Check and have the shapes of their phases;
// phase 4's flags are cmd/mlp's defaults, none, and phase 5's are the command
// in CLAUDE.md, with its rate written as 0.003.
func TestPresets(t *testing.T) {
	for _, tt := range []struct {
		r     Recipe
		shape string
		args  string
	}{
		{Phase4(), "n = 8, d = 16, H = 256, tanh", ""},
		{Phase5(), "n = 8, d = 16, H = 128, L = 8, residual, LayerNorm, gelu",
			"-layers 8 -hidden 128 -norm layer -residual -act gelu -opt adamw -lr 0.003 -wd 0.01 -sched cosine -warmup 500 -clip 2"},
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

// TestJSON: a recipe's JSON keys are cmd/mlp's flag names, and it reads back
// as the same recipe.
func TestJSON(t *testing.T) {
	b, err := json.Marshal(Phase5())
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"corpus":"shakespeare","cut":0,"train-frac":1,"context":8,"emb":16,"layers":8,"hidden":128,"norm":"layer",` +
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
	}
	for _, tt := range tests {
		r := Phase4()
		tt.change(&r)
		if got := strings.Join(r.Args(), " "); got != tt.want {
			t.Errorf("Args of %+v = %q, want %q", r, got, tt.want)
		}
	}
}

// TestShape: the parts of Shape beyond phase 4's appear only where they are
// not its own, in a fixed order.
func TestShape(t *testing.T) {
	r := small()
	r.Layers, r.Residual, r.Gain, r.Norm = 3, true, 1, "batch"
	if got, want := r.Shape(), "n = 2, d = 2, H = 4, L = 3, residual, gain 1, BatchNorm, tanh"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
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
	if got, want := x.Model.Config, r.config(3); got != want {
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
