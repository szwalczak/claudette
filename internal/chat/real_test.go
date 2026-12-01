package chat

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// gpt2T is GPT-2's window. A conversation fits it whole if it has at most
// gpt2T + 1 ids: its inputs are its ids but the last (D7 of
// tasks/12-finetune.md).
const gpt2T = 1024

// mean returns the mean of xs.
func mean(xs []float64) float64 {
	var sum float64
	for _, x := range xs {
		sum += x
	}
	return sum / float64(len(xs))
}

// relSpread returns the coefficient of variation of xs, its standard deviation
// over n (the prototype's) divided by its mean.
func relSpread(xs []float64) float64 {
	m, v := mean(xs), 0.0
	for _, x := range xs {
		v += (x - m) * (x - m)
	}
	return math.Sqrt(v/float64(len(xs))) / m
}

// percentile returns the value at the share p of xs sorted: xs[min(n−1,
// ⌊p·n⌋)], the planning prototype's rule, so that its numbers compare.
func percentile(xs []int, p float64) int {
	s := slices.Sorted(slices.Values(xs))
	return s[min(len(s)-1, int(p*float64(len(s))))]
}

// rootLangs returns the tree count of OASST1's file and the id of each tree
// whose root is English, read with a decoder of its own, apart from ReadOASST.
func rootLangs(t *testing.T) (trees int, english []string) {
	t.Helper()
	z, err := gzip.NewReader(testutil.Fetched(t, "oasst1"))
	if err != nil {
		t.Fatal(err)
	}
	r := bufio.NewReader(z)
	for {
		line, readErr := r.ReadBytes('\n')
		if readErr != nil && readErr != io.EOF {
			t.Fatal(readErr)
		}
		if len(line) > 0 {
			var tree struct {
				ID     string `json:"message_tree_id"`
				Prompt struct {
					Lang string `json:"lang"`
				} `json:"prompt"`
			}
			if err := json.Unmarshal(line, &tree); err != nil {
				t.Fatal(err)
			}
			trees++
			if tree.Prompt.Lang == "en" {
				english = append(english, tree.ID)
			}
		}
		if readErr == io.EOF {
			return trees, english
		}
	}
}

// TestOASST reads OASST1's ready trees as phase 12 trains on them, and logs the
// counts of D1 of tasks/12-finetune.md in GPT-2's ids and D4's template: the
// conversations and their exchanges, their ids and the share of reply targets,
// the first replies, the conversations longer than GPT-2's window, the split,
// and the characters that GPT-2 cuts into more than one id. The counts that
// the review's prototype measured (Second review) are checked: two programs
// written apart agree on them.
func TestOASST(t *testing.T) {
	testutil.Experiment(t)
	treesRead, english := rootLangs(t)
	trees, err := LoadOASST(testutil.DataDir)
	if err != nil {
		t.Fatal(err)
	}
	gpt2, err := tokenizer.ReadGPT2(testutil.Fetched(t, "gpt2-vocab"), testutil.Fetched(t, "gpt2-merges"))
	if err != nil {
		t.Fatal(err)
	}
	tok := tokenizer.GPT2Chat(gpt2)
	tmpl, err := NewTemplate(tok)
	if err != nil {
		t.Fatal(err)
	}

	kept := map[string]bool{}
	for _, tr := range trees {
		kept[tr.ID] = true
	}
	var dropped []string
	for _, id := range english {
		if !kept[id] {
			dropped = append(dropped, id)
		}
	}
	t.Logf("trees %d, English roots %d, conversations %d; English trees without one: %v", treesRead, len(english), len(trees), dropped)
	if treesRead != 10364 || len(english) != 3670 {
		t.Errorf("%d trees, %d English roots; D3 counted 10364 and 3670", treesRead, len(english))
	}

	// Each conversation's ids, reply targets, exchanges and first reply.
	n := len(trees)
	lens, replies, firsts := make([]int, n), make([]int, n), make([]int, n)
	exchanges := map[int]int{}
	var ids, targets, reply, replyBytes, ends, empty, identity int
	var longer, firstTooLong, cutConvs, cutIDs, cutReply int
	var cutLens, cutTargets []int // each conversation's window rows and reply targets after the cut
	for k, tr := range trees {
		c := tr.Conversation
		x := tmpl.Encode(c)
		w := tmpl.AppendWeights(nil, x, false)
		lens[k] = len(x)
		ids += len(x)
		targets += len(w)
		for _, v := range w {
			replies[k] += int(v)
		}
		reply += replies[k]
		exchanges[len(c)/2]++
		ends += len(c) / 2 // a reply's <|end|> is a target, not a byte
		named := false
		for i, turn := range c {
			if turn.Text == "" {
				empty++
			}
			if turn.Role == Assistant {
				replyBytes += len(turn.Text)
				lower := strings.ToLower(turn.Text)
				named = named || strings.Contains(lower, "open assistant") || strings.Contains(lower, "openassistant")
			}
			if i == 1 {
				ids, _ := tok.Encode(turn.Text)
				firsts[k] = len(ids)
			}
		}
		if named {
			identity++
		}
		// D7's cut (Fit): whole exchanges from the start while they fit
		// gpt2T + 1 ids; a conversation whose first does not is dropped.
		if len(x) > gpt2T+1 {
			longer++
		}
		fit := tmpl.Fit(x, gpt2T+1)
		if fit == 0 {
			firstTooLong++
			continue
		}
		cutConvs++
		cutIDs += fit
		cutLens = append(cutLens, fit-1)
		cutTargets = append(cutTargets, 0)
		for _, v := range w[:fit-1] {
			cutReply += int(v)
			cutTargets[len(cutTargets)-1] += int(v)
		}
	}
	if want := 3668; n != want {
		t.Errorf("%d conversations, the review's prototype counted %d", n, want)
	}
	if want := (map[int]int{1: 1971, 2: 1662, 3: 35}); !maps.Equal(exchanges, want) {
		t.Errorf("exchanges %v, the prototype counted %v", exchanges, want)
	}
	if want := 1480162; ids != want {
		t.Errorf("%d ids, the prototype counted %d", ids, want)
	}
	if !(math.Abs(float64(reply)/float64(ids)-0.868) < 0.0005) {
		t.Errorf("reply targets are %.4f of the ids, the prototype counted 0.868", float64(reply)/float64(ids))
	}
	// D1's and D7's counts after the cut, which step 7 makes.
	if longer != 157 || firstTooLong != 51 || cutConvs != 3617 || cutIDs != 1313590 {
		t.Errorf("%d conversations longer than T + 1, %d of them dropped, %d left with %d ids; the prototype counted 157, 51, 3617 and 1313590",
			longer, firstTooLong, cutConvs, cutIDs)
	}
	t.Logf("exchanges (count: conversations) %v; turns with an empty text %d", exchanges, empty)
	t.Logf("ids %d: mean %.0f, median %d, 90th percentile %d, 99th %d; targets %d",
		ids, float64(ids)/float64(n), percentile(lens, 0.5), percentile(lens, 0.9), percentile(lens, 0.99), targets)
	t.Logf("reply targets with their <|end|> %d: %.1f%% of the targets, %.1f%% of the ids; a reply's bytes an id %.2f",
		reply, 100*float64(reply)/float64(targets), 100*float64(reply)/float64(ids), float64(replyBytes)/float64(reply-ends))
	over := func(x int) int {
		c := 0
		for _, f := range firsts {
			if f > x {
				c++
			}
		}
		return c
	}
	t.Logf("first replies in ids: median %d, 90th percentile %d, 99th %d; past 256 %d (%.1f%%), past 512 %d (%.1f%%)",
		percentile(firsts, 0.5), percentile(firsts, 0.9), percentile(firsts, 0.99),
		over(256), 100*float64(over(256))/float64(n), over(512), 100*float64(over(512))/float64(n))
	t.Logf("longer than T + 1 = %d ids: %d (%.1f%%); first exchange too long: %d; after D7's cut %d conversations, %d ids, reply targets %.1f%% of the targets, %.1f%% of the ids",
		gpt2T+1, longer, 100*float64(longer)/float64(n), firstTooLong, cutConvs, cutIDs,
		100*float64(cutReply)/float64(cutIDs-cutConvs), 100*float64(cutReply)/float64(cutIDs))
	t.Logf("conversations whose replies name Open Assistant: %d", identity)

	// D7's batches of all the conversations as cut, at two budgets: the
	// prototype's counts (Second review) and its waste, from Batches.
	for _, b := range []struct {
		budget, batches int
		pads, cv        float64
	}{{4096, 342, 0.005, 0.08}, {2048, 730, 0.002, 0.12}} {
		batches := Batches(cutLens, b.budget)
		var padded, rows int
		var targets []float64
		for _, batch := range batches {
			n := 0
			for _, k := range batch {
				rows += cutLens[k]
				n += cutTargets[k]
			}
			padded += len(batch) * cutLens[batch[len(batch)-1]]
			targets = append(targets, float64(n))
		}
		pads, cv := float64(padded-rows)/float64(padded), relSpread(targets)
		t.Logf("budget %d: %d batches, %.2f%% of their ids pads, reply targets a batch %.0f (CV %.3f)", b.budget, len(batches), 100*pads, mean(targets), cv)
		if len(batches) != b.batches || !(math.Abs(pads-b.pads) <= 0.0005) || !(math.Abs(cv-b.cv) <= 0.005) {
			t.Errorf("budget %d: %d batches, pads %.4f, CV %.3f; the prototype counted %d, %.3f and %.2f", b.budget, len(batches), pads, cv, b.batches, b.pads, b.cv)
		}
	}

	// The split by tree.
	train, val, test := Parts(n)
	for _, part := range []struct {
		name string
		ks   []int
	}{{"train", train}, {"val", val}, {"test", test}} {
		var pIDs, pReply int
		for _, k := range part.ks {
			pIDs += lens[k]
			pReply += replies[k]
		}
		t.Logf("%s: %d conversations, %d ids, %d reply targets", part.name, len(part.ks), pIDs, pReply)
	}

	// The characters cut into more than one id, in every turn and in replies.
	length := make([]int, tok.Size())
	for id := range length {
		s, _ := tok.Decode([]int{id})
		length[id] = len(s)
	}
	cut, seen := map[rune]int{}, map[rune]int{} // the times each is cut, and seen
	var chars, nonASCII, cutAll, cutReplies int
	for _, tr := range trees {
		for _, turn := range tr.Conversation {
			ids, _ := tok.Encode(turn.Text)
			boundary := make([]bool, len(turn.Text)+1)
			at := 0
			for _, id := range ids {
				at += length[id]
				boundary[at] = true
			}
			if at != len(turn.Text) { // the ids' bytes are the text's, so the boundaries lie in it
				t.Fatalf("tree %s: the ids of a turn hold %d bytes, its text %d", tr.ID, at, len(turn.Text))
			}
			for i, r := range turn.Text {
				chars++
				size := utf8.RuneLen(r)
				if size == 1 {
					continue
				}
				nonASCII++
				seen[r]++
				if slices.Contains(boundary[i+1:i+size], true) {
					cut[r]++
					cutAll++
					if turn.Role == Assistant {
						cutReplies++
					}
				}
			}
		}
	}
	type count struct {
		r rune
		n int
	}
	var top []count
	for r, c := range cut {
		top = append(top, count{r, c})
	}
	slices.SortFunc(top, func(a, b count) int { return b.n - a.n })
	var list []string
	for _, c := range top[:min(15, len(top))] {
		list = append(list, fmt.Sprintf("%q U+%04X %d of %d", c.r, c.r, c.n, seen[c.r]))
	}
	t.Logf("characters %d, not ASCII %d; cut into more than one id %d (%.1f%% of those not ASCII, %d in replies), %d distinct",
		chars, nonASCII, cutAll, 100*float64(cutAll)/float64(nonASCII), cutReplies, len(cut))
	t.Logf("the most cut: %s", strings.Join(list, ", "))
}
