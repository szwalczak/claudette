package recipe

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/mlp"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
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

// smallTokens is smallGPT on the tokens of tokentest.Files at tokensV.
func smallTokens() Recipe {
	r := smallGPT()
	r.Vocab = tokensV
	return r
}

// tokensV is the V of the tokenizer of the tests on tokens: the 256 bytes and 2
// merges.
const tokensV = 258

// TestPresets: the presets pass Check and have the shapes of their phases;
// phase 4's flags are cmd/mlp's defaults, none, phase 7's are cmd/train's, none,
// phase 5's are the command in CLAUDE.md, with its rate written as 0.003, and the
// sweep model's are what it changes in phase 7's.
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
		{Phase7Sweep(), "T = 64, d = 64, h = 4, L = 4", "-vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000"},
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
		Batch: 32, Accum: 1, Steps: 4000, Every: 500, Seed: 1}
	if got := Phase7(); got != want {
		t.Errorf("Phase7() = %+v, want %+v", got, want)
	}
}

// TestJSON: a recipe's JSON keys are the flags' names, and it reads back as the
// same recipe. The precision is left out at "" and written otherwise (D16 of
// tasks/11-modern.md); kv-heads is written at 0 too, since the studio's page
// has a field for it (step 13 there). A GPT's JSON of phases 7 to 10, which has
// neither pos nor kv-heads, reads as "" and 0 in them.
func TestJSON(t *testing.T) {
	b, err := json.Marshal(Phase5())
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"corpus":"shakespeare","cut":0,"train-frac":1,"vocab":0,"model":"mlp","context":8,"emb":16,"layers":8,` +
		`"heads":0,"untied":false,"dropout":0,"hidden":128,"norm":"layer",` +
		`"residual":true,"gain":0,"act":"gelu","pos":"","kv-heads":0,"opt":"adamw","lr":0.003,"momentum":0,"beta2":0.999,"l2":0,"wd":0.01,` +
		`"sched":"cosine","drop":0,"warmup":500,"clip":2,"batch":64,"accum":1,"steps":50000,"every":2500,"eval":0,"seed":1}`
	if string(b) != want {
		t.Errorf("JSON of Phase5:\n%s\nwant\n%s", b, want)
	}
	var r Recipe
	if err := json.Unmarshal(b, &r); err != nil || r != Phase5() {
		t.Errorf("the JSON reads back as %+v (%v), want Phase5()", r, err)
	}

	modern := Phase7()
	modern.Norm, modern.Act, modern.Pos, modern.KVHeads, modern.Precision = "rms", "swiglu", "rope", 2, "bf16-weights-sr"
	b, err = json.Marshal(modern)
	if err != nil {
		t.Fatal(err)
	}
	if s := string(b); !strings.Contains(s, `"norm":"rms",`) || !strings.Contains(s, `"act":"swiglu","pos":"rope","kv-heads":2,"precision":"bf16-weights-sr","opt":`) {
		t.Errorf("JSON of phase 7 with every option of phase 11:\n%s", b)
	}
	r = Recipe{}
	if err := json.Unmarshal(b, &r); err != nil || r != modern {
		t.Errorf("the JSON reads back as %+v (%v), want %+v", r, err, modern)
	}

	// cmd/train -save's recipe of phase 8, as phase 8's checkpoints hold it.
	const old = `{"corpus":"tinystories","cut":0,"train-frac":1,"vocab":4096,"model":"gpt","context":256,"emb":128,"layers":4,` +
		`"heads":4,"untied":false,"dropout":0,"hidden":0,"norm":"","residual":false,"gain":0,"act":"","opt":"adamw",` +
		`"lr":0.003,"momentum":0,"beta2":0.95,"l2":0,"wd":0.1,"sched":"cosine","drop":0,"warmup":330,"clip":2,` +
		`"batch":32,"accum":4,"steps":3300,"every":250,"eval":524288,"seed":1}`
	r = Recipe{}
	if err := json.Unmarshal([]byte(old), &r); err != nil || r.Pos != "" || r.KVHeads != 0 || r.Check() != nil {
		t.Errorf("phase 8's JSON reads as %+v (%v), want pos \"\" and kv-heads 0, a recipe that Check takes (%v)", r, err, r.Check())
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
		{func(r *Recipe) { r.Accum = 0 }, "accum = 0, want ≥ 1"},
		{func(r *Recipe) { r.Batch, r.Accum = 0, 0 }, "batch = 0, want ≥ 1"},
		{func(r *Recipe) { r.Accum = 3 }, "accum = 3 does not divide batch = 8"},
		{func(r *Recipe) { r.Accum = 16 }, "accum = 16 does not divide batch = 8"},
		{func(r *Recipe) { r.Accum = 8 }, ""},
		{func(r *Recipe) { r.Accum, r.Norm = 4, "batch" }, ""},
		{func(r *Recipe) { r.Accum, r.Norm = 8, "batch" }, "accum = 8 with BatchNorm leaves 1 position in a micro-batch"},
		{func(r *Recipe) { r.Batch, r.Accum, r.Norm = 1, 1, "batch" }, "batch = 1 with BatchNorm"},
		{func(r *Recipe) { r.Eval = -1 }, "eval = -1, want ≥ 0"},
		{func(r *Recipe) { r.Eval = 1 }, ""},
		{func(r *Recipe) { r.Corpus = "tinystories" }, "eval = 0 on tinystories, a corpus of stories"},
		{func(r *Recipe) { r.Corpus = "polishstories" }, "eval = 0 on polishstories, a corpus of stories"},
		{func(r *Recipe) { r.Corpus, r.Eval = "tinystories", 1 }, ""},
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
// other, naming the field and the model, a GPT's shape is gpt.Config.Check's, its
// norm, its activation and its positions among it, where the MLP's spellings are
// refused and an MLP refuses rms, swiglu and any pos, and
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
		{smallGPT, func(r *Recipe) { r.Norm = "rms" }, ""},
		{smallGPT, func(r *Recipe) { r.Norm = "none" }, `norm = "none", want "" (GPT-2's LayerNorm) or rms (RMSNorm)`},
		{smallGPT, func(r *Recipe) { r.Norm = "layer" }, `norm = "layer", want "" (GPT-2's LayerNorm) or rms (RMSNorm)`},
		{small, func(r *Recipe) { r.Norm = "rms" }, `unknown normalization "rms"`},
		{smallGPT, func(r *Recipe) { r.Residual = true }, "residual = true with model gpt"},
		{smallGPT, func(r *Recipe) { r.Gain = 1 }, "gain = 1 with model gpt"},
		{smallGPT, func(r *Recipe) { r.Act = "swiglu" }, ""},
		{smallGPT, func(r *Recipe) { r.Act = "gelu" }, `act = "gelu", want "" (GPT-2's GELU) or swiglu (SwiGLU)`},
		{smallGPT, func(r *Recipe) { r.Act = "tanh" }, `act = "tanh", want "" (GPT-2's GELU) or swiglu (SwiGLU)`},
		{small, func(r *Recipe) { r.Act = "swiglu" }, `unknown activation "swiglu"`},
		{smallGPT, func(r *Recipe) { r.Pos = "rope" }, ""},
		{smallGPT, func(r *Recipe) { r.Pos = "learned" }, `pos = "learned", want "" (GPT-2's learned table) or rope (rotary positions)`},
		{smallGPT, func(r *Recipe) { r.Pos, r.Heads = "rope", 8 }, "pos = rope with d_h = emb/heads = 8/8 = 1, want an even d_h"},
		{small, func(r *Recipe) { r.Pos = "rope" }, `pos = "rope" with model mlp`},
		{smallGPT, func(r *Recipe) { r.KVHeads = 1 }, ""},
		{smallGPT, func(r *Recipe) { r.KVHeads = 2 }, "kv-heads = 2 = heads: GPT-2's layout, a head of keys and values for each head, is kv-heads = 0"},
		{smallGPT, func(r *Recipe) { r.KVHeads = 3 }, "kv-heads = 3, want 0 (GPT-2's) or a divisor of heads = 2 below it"},
		{small, func(r *Recipe) { r.KVHeads = 1 }, "kv-heads = 1 with model mlp: heads are a GPT's"},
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
		{smallGPT, func(r *Recipe) { r.Precision = "bf16" }, ""},
		{smallGPT, func(r *Recipe) { r.Precision = "bf16-weights" }, ""},
		{smallGPT, func(r *Recipe) { r.Precision = "bf16-weights-sr" }, ""},
		{smallGPT, func(r *Recipe) { r.Precision = "fp16" }, `precision = "fp16", want "" (float32), bf16 (the products)`},
		{smallGPT, func(r *Recipe) { r.Precision = "fp32" }, `precision = "fp32", want "" (float32)`},
		{small, func(r *Recipe) { r.Precision = "bf16" }, `precision = "bf16" with model mlp`},
		{smallGPT, func(r *Recipe) { r.Precision, r.Opt, r.WD, r.L2 = "bf16", "adam", 0, 0 }, "precision = bf16 with -opt adam: training in bf16 is measured under adamw"},
		{smallGPT, func(r *Recipe) { r.Precision, r.Opt, r.Beta2, r.WD = "bf16-weights-sr", "sgd", 0, 0 }, "precision = bf16-weights-sr with -opt sgd"},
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
		{func(r *Recipe) { r.Accum, r.Eval = 4, 4096 }, "-accum 4 -eval 4096"},
		{func(r *Recipe) { r.Batch, r.Accum, r.Steps, r.Every, r.Eval, r.Seed = 8, 2, 10, 5, 100, 3 },
			"-batch 8 -accum 2 -steps 10 -every 5 -eval 100 -seed 3"},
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
		{func(r *Recipe) { r.Norm = "rms" }, "-norm rms"},
		{func(r *Recipe) { r.Act = "swiglu" }, "-act swiglu"},
		{func(r *Recipe) { r.Pos = "rope" }, "-pos rope"},
		{func(r *Recipe) { r.Norm, r.Act, r.Pos = "rms", "swiglu", "rope" }, "-norm rms -act swiglu -pos rope"},
		{func(r *Recipe) { r.Pos, r.Precision = "rope", "bf16-weights-sr" }, "-pos rope -precision bf16-weights-sr"},
		{func(r *Recipe) { r.KVHeads = 1 }, "-kv-heads 1"},
		{func(r *Recipe) { r.Pos, r.KVHeads, r.Precision = "rope", 2, "bf16" }, "-pos rope -kv-heads 2 -precision bf16"},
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
// head, dropout, RMSNorm, SwiGLU, RoPE, its heads of keys and values and bf16
// products where it has them: the precision bf16, and not the weights', which
// are the optimizer's.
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
	g.Norm = "rms"
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RMSNorm"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g.Act = "swiglu"
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RMSNorm, SwiGLU"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g.Pos = "rope"
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RMSNorm, SwiGLU, RoPE"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g.Norm, g.Act = "", ""
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RoPE"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g.KVHeads = 1
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RoPE, 1 of keys and values"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	g.KVHeads = 0
	g.Precision = "bf16"
	if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RoPE, bf16 products"; got != want {
		t.Errorf("Shape = %q, want %q", got, want)
	}
	for _, p := range []string{"bf16-weights", "bf16-weights-sr"} {
		g.Precision = p
		if got, want := g.Shape(), "T = 8, d = 8, h = 2, L = 2, V = 1024, untied, dropout 0.2, RoPE"; got != want {
			t.Errorf("precision %s: Shape = %q, want %q", p, got, want)
		}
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

// TestNew: a run of a recipe is its model over the corpus's vocabulary,
// drawn from its seed, its optimizer, and its training settings, with the
// batches drawn from the seed + 1, its micro-batches, no hooks and no clock,
// and at Eval = 0 all of val as its val column; the same recipe gives the
// same model, and trainer.Run the same log; a recipe that fails Check panics
// with its error.
func TestNew(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := small()
	r.Opt, r.LR, r.Beta2, r.WD, r.Clip, r.Seed = "adamw", 0.01, 0.95, 0.1, 0.5, 7
	r.Sched, r.Drop, r.Warmup, r.Accum = "cosine", 0, 5, 2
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
	if tc.Batch != 8 || tc.Accum != 2 || tc.Steps != 30 || tc.Every != 10 || tc.Clip != 0.5 || tc.Seed != 8 || tc.Report != nil ||
		tc.Tick != nil || x.Clock != nil || x.When != ", warmup 5 steps, cosine to lr/10 at step 30" {
		t.Errorf("TC %+v, when %q", tc, x.When)
	}
	if !slices.Equal(x.Val, c.Split.Val.List()) || tc.TrainSample != nil {
		t.Errorf("a val column of %d positions and a train column of %d, want all %d of val and a random sample",
			len(x.Val), len(tc.TrainSample), c.Split.Val.Len())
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
	a := trainer.Run(x.Model, c.IDs, c.Train, c.Split.Val.List(), x.Opt, x.TC)
	b := trainer.Run(y.Model, c.IDs, c.Train, c.Split.Val.List(), y.Opt, y.TC)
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

// TestNewPrecision (D12 of tasks/11-modern.md): the precision of a GPT's
// recipe builds its model and its optimizer.
//   - "" and bf16: an AdamW over the weights that the seed draws, with the
//     products of the model in bf16 for bf16 alone.
//   - bf16-weights and bf16-weights-sr: an optim.BF16 over that AdamW, which
//     has rounded every weight to nearest, and after each step of a run every
//     weight is still a bf16 number. Its name says how it rounds, and its
//     run is that of an optim.BF16 over a model of the recipe, to the bit:
//     to nearest, or stochastically by bits drawn from Seed + 5.
func TestNewPrecision(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	for _, tt := range []struct {
		precision, name string
		bf16, wrapped   bool
	}{
		{"", "AdamW, β₂ 0.999", false, false},
		{"bf16", "AdamW, β₂ 0.999", true, false},
		{"bf16-weights", "AdamW, β₂ 0.999, bf16 weights", false, true},
		{"bf16-weights-sr", "AdamW, β₂ 0.999, bf16 weights rounded stochastically", false, true},
	} {
		r := smallGPT()
		r.Precision, r.Seed = tt.precision, 7
		c, err := Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		x := New(r, c)
		m := x.Model.(*gpt.Model)
		_, wrapped := x.Opt.(*optim.BF16)
		if m.Config.BF16 != tt.bf16 || wrapped != tt.wrapped || x.Name != tt.name {
			t.Errorf("precision %q: BF16 %t, an optim.BF16 %t, named %q; want %t, %t, %q", tt.precision, m.Config.BF16, wrapped, x.Name, tt.bf16, tt.wrapped, tt.name)
		}
		seeds := gpt.New(m.Config, tensor.NewRNG(7))
		for i, p := range m.Params() {
			want := slices.Clone(seeds.Params()[i].W.Data)
			if tt.wrapped {
				for j, w := range want {
					want[j] = tensor.RoundBF16(w)
				}
			}
			if !testutil.SameBits(p.W.Data, want) {
				t.Errorf("precision %q: parameter %d is not the seed's, rounded to nearest for bf16 weights: %t", tt.precision, i, tt.wrapped)
			}
		}
		if !tt.wrapped {
			continue
		}
		trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
		for i, p := range m.Params() {
			for _, w := range p.W.Data {
				if w != tensor.RoundBF16(w) {
					t.Fatalf("precision %q: parameter %d holds %v after training, not a bf16 number", tt.precision, i, w)
				}
			}
		}
		sr := tt.precision == "bf16-weights-sr"
		y := New(r, c)
		y.Opt = optim.NewBF16(optim.NewAdamW(y.Model.Params(), optim.AdamBeta1, r.Beta2, r.WD), sr, r.Seed+5)
		trainer.Run(y.Model, c.IDs, y.Train, y.Val, y.Opt, y.TC)
		for i, p := range y.Model.Params() {
			if !testutil.SameBits(p.W.Data, m.Params()[i].W.Data) {
				t.Errorf("precision %q: parameter %d differs from a run of an optim.BF16, stochastic %t, of the seed %d", tt.precision, i, sr, r.Seed+5)
			}
		}
	}
}

// TestNewGPT: a run of a GPT recipe is the model of its shape over the corpus's
// vocabulary, drawn from its seed at the model's own init, trained on the ends of the
// windows inside the train chunks, its train column in runs from the seed of the
// batches at Loss's stride; the same recipe gives the same model and the same log, on
// tokens too; an untied recipe builds an untied head; a recipe of phase 11's
// options builds a model of them; and an MLP trains on the corpus's
// positions, with a random sample.
func TestNewGPT(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	dropped := func() Recipe {
		r := smallTokens()
		r.Dropout = 0.25
		return r
	}
	modern := func() Recipe {
		r := smallGPT()
		r.Norm, r.Act, r.Pos, r.KVHeads = "rms", "swiglu", "rope", 1
		return r
	}
	for _, base := range []func() Recipe{smallGPT, smallTokens, dropped, modern} {
		r := base()
		r.Seed = 7
		c, err := Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		x := New(r, c)
		shape := gpt.Config{V: c.Tok.Size(), T: 8, D: 8, Heads: 2, L: 2, Dropout: float32(r.Dropout),
			Norm: r.Norm, Act: r.Act, Pos: r.Pos, KVHeads: r.KVHeads}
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
		if !reflect.DeepEqual(x.Train, gpt.Windows(c.Train, 8)) {
			t.Errorf("Train holds %d ends, want the %d windows inside train", x.Train.Len(), gpt.Windows(c.Train, 8).Len())
		}
		if got := x.TC.TrainSample; !slices.Equal(got, gpt.Runs(x.Train, 4, c.Split.Val.Len(), 8)) || !slices.Equal(x.Val, c.Split.Val.List()) {
			t.Errorf("a train column of %d positions, want gpt.Runs at the stride T/2 from the seed of the batches, and all of val", len(got))
		}
		if x.Recipe != r || x.TC.Batch != 4 || x.TC.Steps != 6 || x.TC.Every != 3 || x.TC.Clip != 2 || x.TC.Seed != 8 || x.TC.Report != nil {
			t.Errorf("Recipe %+v, TC %+v", x.Recipe, x.TC)
		}
		y := New(r, c)
		a := trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)
		b := trainer.Run(y.Model, c.IDs, y.Train, c.Split.Val.List(), y.Opt, y.TC)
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
	if got := New(r, c).TC.TrainSample; len(got) != c.Split.Val.Len() {
		t.Errorf("T = 1: a train column of %d positions, want %d", len(got), c.Split.Val.Len())
	}

	cm, err := Load(dir, small())
	if err != nil {
		t.Fatal(err)
	}
	if x := New(small(), cm); !reflect.DeepEqual(x.Train, cm.Train) || x.TC.TrainSample != nil {
		t.Errorf("an MLP trains on %d positions with a train column of %d, want the corpus's %d and a random sample", x.Train.Len(), len(x.TC.TrainSample), cm.Train.Len())
	}
}
