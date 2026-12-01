package chat

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of the batches (D7 of tasks/12-finetune.md), on newTemplate's
// template of no merges, whose ids below 256 are bytes.

// spelled returns the ids spelled by s: E, U, A and N for <|endoftext|>,
// <|user|>, <|assistant|> and <|end|>, and any other byte for itself; spaces
// are skipped, so that a test can group the ids by turn.
func spelled(s string) []uint16 {
	var ids []uint16
	for _, b := range []byte(strings.ReplaceAll(s, " ", "")) {
		id := uint16(b)
		switch b {
		case 'E':
			id = eot
		case 'U':
			id = usr
		case 'A':
			id = ast
		case 'N':
			id = end
		}
		ids = append(ids, id)
	}
	return ids
}

// TestFit: D7's cut on conversations spelled by hand. Two exchanges of 14
// ids keep both in 14, the first alone in 8 to 13, and none in 7, where the
// first reply's <|end|> does not fit. A user's turn after the last reply goes,
// even where it fits; a reply opens a conversation too; and ids without a
// reply's <|end|> keep nothing. n < 0 panics.
func TestFit(t *testing.T) {
	tmpl := newTemplate(t, 0)
	two := "E Ua N Abc N Ud N Ae N"
	for _, tt := range []struct {
		ids  string
		n    int
		want int
	}{
		{two, 100, 14}, {two, 14, 14}, {two, 13, 8}, {two, 8, 8}, {two, 7, 0}, {two, 1, 0}, {two, 0, 0},
		{"E Ua N Ab N Uc N", 100, 7},
		{"E Ab N Uc N", 100, 4},
		{"E Ua N Ab", 100, 0},
		{"E Ua N", 100, 0},
		{"E", 100, 0},
		{"", 100, 0},
		{"E Ua N Ab N E Uc N Ad N", 100, 14}, {"E Ua N Ab N E Uc N Ad", 100, 7}, // a second <|endoftext|> closes nothing
	} {
		if got := tmpl.Fit(spelled(tt.ids), tt.n); got != tt.want {
			t.Errorf("Fit(%q, %d) = %d, want %d", tt.ids, tt.n, got, tt.want)
		}
	}
	testutil.MustPanicWith(t, "Fit at n = -1", "chat: Fit: n = -1, want ≥ 0", func() { tmpl.Fit(spelled(two), -1) })
}

// TestFitContract: on conversations of one to four exchanges encoded by the
// template, Fit at every n from 0 to past the end keeps a start that decodes
// to the conversation's first turns, the last a reply, never grows as n falls,
// and keeps the whole conversation once it fits.
func TestFitContract(t *testing.T) {
	tmpl := newTemplate(t, 20)
	for k := 1; k <= 4; k++ {
		var c Conversation
		for e := range k {
			c = append(c, Turn{User, prompts[e]}, Turn{Assistant, prompts[11-e]})
		}
		ids := tmpl.Encode(c)
		last := len(ids) + 1
		for n := len(ids) + 2; n >= 0; n-- {
			fit := tmpl.Fit(ids, n)
			if fit > last || fit > n {
				t.Fatalf("%d exchanges: Fit at n = %d is %d, after %d at n + 1", k, n, fit, last)
			}
			last = fit
			if n >= len(ids) && fit != len(ids) {
				t.Errorf("%d exchanges of %d ids: Fit at n = %d is %d, want them all", k, len(ids), n, fit)
			}
			if fit == 0 {
				continue
			}
			got, err := tmpl.Decode(ids[:fit])
			if err != nil || len(got) == 0 || got[len(got)-1].Role != Assistant || !slices.Equal(got, c[:len(got)]) {
				t.Errorf("%d exchanges: the %d ids that Fit keeps at n = %d decode to %v (%v), want the first turns, the last a reply", k, fit, n, got, err)
			}
		}
	}
}

// TestBatches: lengths cut by hand at a budget of 10, sorted with ties in
// their order: 1, 1, 2 (3·2 = 6; with 3, 12); 3, 4 (8; with 5, 15); 5 (with
// 6, 12); 6 (with 9, 18); 9.
func TestBatches(t *testing.T) {
	got := Batches([]int{3, 1, 4, 1, 5, 9, 2, 6}, 10)
	if want := [][]int{{1, 3, 6}, {0, 2}, {4}, {7}, {5}}; !slices.EqualFunc(got, want, slices.Equal) {
		t.Errorf("Batches = %v, want %v", got, want)
	}
	if got := Batches(nil, 10); got != nil {
		t.Errorf("Batches of no conversations = %v, want none", got)
	}
	if got := Batches([]int{4, 4, 4}, 4); !slices.EqualFunc(got, [][]int{{0}, {1}, {2}}, slices.Equal) {
		t.Errorf("Batches of windows of the budget = %v, want one a batch", got)
	}
}

// TestBatchesContract: Batches' contract on random lengths at three budgets:
// every index once, each batch within the budget and full, the lengths in
// order and ties in the order of lens (500 lengths sort past the insertion
// sort that keeps them in an unstable sort), the same batches again, and
// batches that do not share memory past their ends.
func TestBatchesContract(t *testing.T) {
	rng := tensor.NewRNG(1)
	for _, budget := range []int{1, 64, 4096} {
		lens := make([]int, 500)
		for k := range lens {
			lens[k] = 1 + rng.IntN(min(budget, 1025))
		}
		batches := Batches(lens, budget)
		seen := make([]bool, len(lens))
		prev, prevK := 0, -1 // the last index so far, and its length
		for b, batch := range batches {
			if len(batch) == 0 {
				t.Fatalf("budget %d: batch %d is empty", budget, b)
			}
			for _, k := range batch {
				if seen[k] {
					t.Fatalf("budget %d: conversation %d is in two batches", budget, k)
				}
				seen[k] = true
				if lens[k] < prev || lens[k] == prev && k < prevK {
					t.Errorf("budget %d: in batch %d conversation %d of length %d after %d of length %d", budget, b, k, lens[k], prevK, prev)
				}
				prev, prevK = lens[k], k
			}
			if n := len(batch) * prev; n > budget {
				t.Errorf("budget %d: batch %d holds %d padded ids", budget, b, n)
			}
			if b+1 < len(batches) && (len(batch)+1)*lens[batches[b+1][0]] <= budget {
				t.Errorf("budget %d: batch %d of %d rows has room for the next conversation, of %d", budget, b, len(batch)*prev, lens[batches[b+1][0]])
			}
		}
		if i := slices.Index(seen, false); i >= 0 {
			t.Errorf("budget %d: conversation %d is in no batch", budget, i)
		}
		if again := Batches(lens, budget); !slices.EqualFunc(again, batches, slices.Equal) {
			t.Errorf("budget %d: the same lengths give other batches", budget)
		}
		next := batches[1][0]
		if _ = append(batches[0], -1); batches[1][0] != next {
			t.Errorf("budget %d: appending to batch 0 wrote %d over the first index of batch 1", budget, batches[1][0])
		}
	}
}

func TestBatchesPanics(t *testing.T) {
	for _, tt := range []struct {
		lens   []int
		budget int
		want   string
	}{
		{[]int{1}, 0, "chat: Batches: a budget of 0 padded ids, want ≥ 1"},
		{[]int{2, 0}, 4, "chat: Batches: conversation 1 has a window of 0 rows, want 1 to the budget, 4"},
		{[]int{5}, 4, "chat: Batches: conversation 0 has a window of 5 rows"},
	} {
		testutil.MustPanicWith(t, fmt.Sprintf("Batches(%v, %d)", tt.lens, tt.budget), tt.want, func() { Batches(tt.lens, tt.budget) })
	}
}

// TestPad: two conversations of 8 and 7 ids padded to T = 7 rows, with the
// weights of the replies and, with all, of every row but the pads; then a
// batch of one that fits the memory of the first reuses it.
func TestPad(t *testing.T) {
	tmpl := newTemplate(t, 0)
	a, b := spelled("E Ua N Abc N"), spelled("E Ud N Ae N")
	for _, tt := range []struct {
		all  bool
		want string
	}{
		{false, "000 0111 000 0110"},
		{true, "111 1111 111 1110"},
	} {
		p := tmpl.Pad(gpt.Padded{}, [][]uint16{a, b}, tt.all)
		x, y := append(a[:7:7], b[:6]...), append(a[1:8:8], b[1:]...)
		if want := append(x, eot); p.T != 7 || !slices.Equal(p.X, want) {
			t.Errorf("all = %v: T = %d, X = %v, want 7 and %v", tt.all, p.T, p.X, want)
		}
		if want := append(y, eot); !slices.Equal(p.Y, want) {
			t.Errorf("all = %v: Y = %v, want %v", tt.all, p.Y, want)
		}
		if want := bits(tt.want); !slices.Equal(p.W, want) {
			t.Errorf("all = %v: W = %v, want %v", tt.all, p.W, want)
		}
		if want := tmpl.AppendWeights(tmpl.AppendWeights(nil, a, tt.all), b, tt.all); !slices.Equal(p.W[:13], want) {
			t.Errorf("all = %v: W = %v, want AppendWeights's %v and a pad", tt.all, p.W, want)
		}
		q := tmpl.Pad(p, [][]uint16{b}, tt.all)
		if q.T != 6 || !slices.Equal(q.X, b[:6]) || !slices.Equal(q.Y, b[1:]) || &q.X[0] != &p.X[0] || &q.W[0] != &p.W[0] {
			t.Errorf("all = %v: one conversation of 7 ids after them gives T = %d, X = %v, Y = %v, or other memory", tt.all, q.T, q.X, q.Y)
		}
	}
}

func TestPadPanics(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for _, tt := range []struct {
		convs [][]uint16
		want  string
	}{
		{nil, "chat: Pad: no conversations"},
		{[][]uint16{spelled("E Ua N Ab N"), {eot}}, "chat: Pad: conversation 1 has 1 ids, want at least 2"},
	} {
		testutil.MustPanicWith(t, fmt.Sprintf("Pad(%v)", tt.convs), tt.want, func() { tmpl.Pad(gpt.Padded{}, tt.convs, false) })
	}
}

// TestPrompt: a conversation's ids, then <|assistant|>; of no turns,
// <|endoftext|> and <|assistant|>. What follows is a reply, so the ids alone
// do not decode: their last turn has no <|end|>.
func TestPrompt(t *testing.T) {
	tmpl := newTemplate(t, 0)
	c := Conversation{{User, "a"}, {Assistant, "bc"}, {User, "d"}}
	if got, want := tmpl.Prompt(c), spelled("E Ua N Abc N Ud N A"); !slices.Equal(got, want) {
		t.Errorf("Prompt(%v) = %v, want %v", c, got, want)
	}
	if got := tmpl.Prompt(nil); !slices.Equal(got, spelled("EA")) {
		t.Errorf("Prompt(nil) = %v, want <|endoftext|><|assistant|>", got)
	}
	if _, err := tmpl.Decode(tmpl.Prompt(c)); err == nil {
		t.Error("a prompt decodes, want the error of a turn without <|end|>")
	}
}

// TestSpecial: the four tokens are the template's special ids, and the
// three after <|endoftext|> are those it adds (Added), in the order
// <|user|>, <|assistant|>, <|end|>.
func TestSpecial(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for id := range uint16(260) {
		if got, want := tmpl.Special(id), id >= eot; got != want {
			t.Errorf("Special(%d) = %v, want %v", id, got, want)
		}
	}
	if got, want := tmpl.Added(), []uint16{eot + 1, eot + 2, eot + 3}; !slices.Equal(got, want) {
		t.Errorf("Added() = %v, want %v", got, want)
	}
}
