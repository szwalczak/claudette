package recipe

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/nn"
	"tolk/internal/testutil"
)

// The tests of a fine-tune by LoRA (D14 and derivation 7 of
// tasks/12-finetune.md), on chatFiles' small GPT-2 and corpus.

// smallLoRA is smallChat with a LoRA of rank 4, at s = 2.
func smallLoRA() Recipe {
	r := smallChat()
	r.LoRA = 4
	return r
}

// TestCheckLoRA: what Check refuses of a recipe's LoRA, each error naming its
// field: a rank without a base, on oasst or on text; with a decay of AdamW's
// or an l2 of Adam's, which would move the rows the mask holds; and a rank
// below 0 or past d, gpt.Config.Check's. Its JSON ends with "lora" and reads
// back, Args writes -lora, and Shape names it.
func TestCheckLoRA(t *testing.T) {
	for _, tt := range []struct {
		change func(r *Recipe)
		want   string // a prefix of the error; "": none
	}{
		{func(r *Recipe) {}, ""},
		{func(r *Recipe) { r.LoRA = 16 }, ""},
		{func(r *Recipe) { r.PromptLoss = true }, ""},
		{func(r *Recipe) { r.Opt, r.Beta2 = "adam", 0.95 }, ""},
		{func(r *Recipe) { r.Base = "" }, "lora = 4 without a base: LoRA trains an update beside a base's matrices"},
		{func(r *Recipe) { r.Corpus, r.Base, r.Budget = "shakespeare", "", 0 }, "lora = 4 without a base"},
		{func(r *Recipe) { r.WD = 0.1 }, "lora = 4 with wd = 0.1 and l2 = 0: a decay would move every row of C"},
		{func(r *Recipe) { r.Opt, r.Beta2, r.L2 = "adam", 0.95, 0.01 }, "lora = 4 with wd = 0 and l2 = 0.01"},
		{func(r *Recipe) { r.LoRA = -1 }, "lora = -1, want 0 (none) or a rank from 1 to emb = 16"},
		{func(r *Recipe) { r.LoRA = 17 }, "lora = 17, want 0 (none) or a rank from 1 to emb = 16"},
	} {
		r := smallLoRA()
		tt.change(&r)
		err := r.Check()
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.HasPrefix(err.Error(), tt.want)) {
			t.Errorf("Check(%+v) = %v, want %q", r, err, tt.want)
		}
	}

	r := smallLoRA()
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(string(b), `"base":"gpt2","budget":64,"lora":4}`) {
		t.Errorf("the JSON of a fine-tune by LoRA:\n%s", b)
	}
	var back Recipe
	if err := json.Unmarshal(b, &back); err != nil || back != r {
		t.Errorf("it reads back as %+v (%v), want %+v", back, err, r)
	}
	if args := strings.Join(r.Args(), " "); !strings.Contains(args, " -budget 64 -lora 4 ") {
		t.Errorf("Args = %s, want -lora 4 after -budget", args)
	}
	if s := r.Shape(); s != "T = 32, d = 16, h = 2, L = 2, V = 303, LoRA of rank 4" {
		t.Errorf("Shape = %q", s)
	}
}

// TestLoRAFineTune (D14 and derivation 7 of tasks/12-finetune.md): a
// fine-tune by LoRA starts as the full fine-tune does, GPT-2 grown, the same
// function and the same first val; its optimizer and its passes' Params are C
// and the adapters; and 20 steps on the CPU move the adapters and the chat
// tokens' three rows of C, while every other weight of GPT-2 grown keeps its
// bits, the other rows of C among them. Val falls, and the report says what
// trains.
func TestLoRAFineTune(t *testing.T) {
	dir, tmpl := chatFiles(t)
	x, c := startChat(t, dir, smallLoRA())
	full, _ := startChat(t, dir, smallChat())
	m := x.Model.(*gpt.Model)
	ad := m.Adapters()
	if want := append([]*nn.Param{m.Tok.Table}, ad...); !slices.Equal(x.params, want) || !slices.Equal(x.passes().Params(), want) {
		t.Fatal("the run's trained parameters are not C and the adapters")
	}
	if !slices.Equal(x.rows, tmpl.Added()) {
		t.Errorf("the mask keeps the rows %v, want the chat tokens' %v", x.rows, tmpl.Added())
	}
	if !slices.Equal(full.passes().Params(), full.Model.Params()) {
		t.Error("a full fine-tune's passes do not train every parameter")
	}
	base, _, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	base.Grow(3)
	before := base.Params()
	for i, p := range before {
		if !testutil.SameBits(m.Params()[i].W.Data, p.W.Data) {
			t.Errorf("parameter %d does not start as GPT-2 grown's", i)
		}
	}
	for i, p := range ad {
		if testutil.IsZero(p.W.Data) != (i%2 == 1) {
			t.Errorf("adapter %d is 0: %v, want A drawn and B at 0", i, testutil.IsZero(p.W.Data))
		}
	}
	a0 := slices.Clone(ad[0].W.Data)

	var b strings.Builder
	log := x.TrainAndReport(cli.NewPrinter(&b), c)
	fullLog := full.TrainAndReport(cli.NewPrinter(&strings.Builder{}), c)
	if log[0].Val != fullLog[0].Val {
		t.Errorf("val at step 0: %v by LoRA, %v by the full fine-tune, want GPT-2 grown's in both", log[0].Val, fullLog[0].Val)
	}
	if last := log[len(log)-1]; !(last.Val < log[0].Val) || last.Diverged() {
		t.Errorf("val went from %v to %v, want it to fall", log[0].Val, last.Val)
	}
	d := chatShape.D
	kept := make(map[int]bool)
	for _, id := range tmpl.Added() {
		kept[int(id)] = true
	}
	for i, p := range before {
		got := m.Params()[i].W.Data
		if i > 0 {
			if !testutil.SameBits(got, p.W.Data) {
				t.Errorf("parameter %d moved, want GPT-2 grown's bits", i)
			}
			continue
		}
		for row := range len(got) / d {
			same := testutil.SameBits(got[row*d:(row+1)*d], p.W.Data[row*d:(row+1)*d])
			if same == kept[row] {
				t.Errorf("row %d of C kept its bits: %v, want only the rows of the chat tokens to move", row, same)
			}
		}
	}
	if testutil.IsZero(ad[1].W.Data) || slices.Equal(ad[0].W.Data, a0) {
		t.Error("the first block's A or B did not move")
	}
	adapters := 0
	for _, p := range ad {
		adapters += len(p.W.Data)
	}
	for _, line := range []string{
		"\nmodel: T = 32, d = 16, h = 2, L = 2, V = 303, LoRA of rank 4, from gpt2: ",
		fmt.Sprintf("\nLoRA: rank 4, s = 2, beside Proj and Out of every block: %d numbers; with the 3 rows of C of the chat tokens, %d, the optimizer trains %d\n",
			adapters, 3*d, adapters+3*d),
	} {
		if !strings.Contains(b.String(), line) {
			t.Errorf("the report\n%s\nwant %q", b.String(), line)
		}
	}
}

// TestResumeLoRA: a fine-tune by LoRA stopped after its point at step 8 and
// resumed from its checkpoint writes the log of the run straight through and
// its last checkpoint, to the byte: the checkpoint holds the adapters, and
// the optimizer's state of C and the adapters alone.
func TestResumeLoRA(t *testing.T) {
	dir, _ := chatFiles(t)
	tmp := t.TempDir()
	x, c := startChat(t, dir, smallLoRA())
	straight := filepath.Join(tmp, "straight.ckpt")
	want := chatTrained(t, x, c, straight, -1)
	y, again := startChat(t, dir, smallLoRA())
	stopped := filepath.Join(tmp, "stopped.ckpt")
	chatTrained(t, y, again, stopped, 8)
	z, back, err := Resume(stopped, dir)
	if err != nil {
		t.Fatal(err)
	}
	if z.Recipe.LoRA != 4 || len(z.Model.(*gpt.Model).Adapters()) != 4*chatShape.L {
		t.Fatalf("the resumed run has LoRA %d and %d adapters", z.Recipe.LoRA, len(z.Model.(*gpt.Model).Adapters()))
	}
	resumed := filepath.Join(tmp, "resumed.ckpt")
	if got := chatTrained(t, z, back, resumed, -1); !bytes.Equal(got, want) {
		t.Errorf("resumed at step 8, the log\n%s\nwant the run's straight through\n%s", got, want)
	}
	a, errA := os.ReadFile(resumed)
	b, errB := os.ReadFile(straight)
	if errA != nil || errB != nil || !bytes.Equal(a, b) {
		t.Error("resumed at step 8, the last checkpoint differs from the run's straight through")
	}
}
