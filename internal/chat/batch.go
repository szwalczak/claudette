package chat

import (
	"cmp"
	"fmt"
	"slices"

	"tolk/internal/gpt"
)

// The batches of a fine-tune (D7 of tasks/12-finetune.md): each conversation
// cut to the model's window, the conversations sorted by length and cut into
// batches of a budget of padded ids, and a batch as the windows of a padded
// pass (gpt.Padded).

// Fit returns the length of the longest start of ids, Encode's ids of a
// conversation, that ends with a reply and holds at most n ids: the index
// after the last <|end|> of an <|assistant|>'s turn among ids[:n], or 0 if
// the first reply does not end there (D7 of tasks/12-finetune.md). A window
// of T rows reads T + 1 ids, so Fit(ids, T+1) cuts a conversation to its whole
// exchanges from the start while they fit, and 0 drops it, since its first
// exchange does not.
//
// Contract:
//   - ids[:Fit] decodes to the first turns of the conversation of ids, the
//     last of them a reply
//   - Fit(ids, n) = len(ids) for n ≥ len(ids) if ids end with a reply
//   - a user's turn after the last reply that fits goes with the rest, even
//     one that ends the conversation: it has no reply to learn (D3)
//   - Fit never grows as n falls, and is 0 for ids that hold no reply
//
// Panics if n < 0.
func (t *Template) Fit(ids []uint16, n int) int {
	if n < 0 {
		panic(fmt.Sprintf("chat: Fit: n = %d, want ≥ 0", n))
	}
	fit, reply := 0, false // reply: whether the turn at hand opened with <|assistant|>; in Encode's ids its <|end|> closes it
	for i, id := range ids[:min(n, len(ids))] {
		switch id {
		case t.assistant:
			reply = true
		case t.end:
			if reply {
				fit = i + 1
			}
			reply = false
		}
	}
	return fit
}

// Batches cuts conversations into batches of at most budget padded ids (D7
// and derivation 3 of tasks/12-finetune.md). lens[k] is the rows of
// conversation k's window, its ids but one, and a batch of B windows padded on
// the right to the longest of them, of t rows, holds B·t ids. The
// conversations are sorted by length, ties in the order of lens, and cut in
// that order, each batch taking the next conversation while B·t stays within
// budget. Batches returns each batch as indices of lens, in that order.
//
// Contract:
//   - every index of lens lies in exactly one batch, and no batch is empty
//   - a batch's B·t ≤ budget, t being the length of its last index, the longest
//   - a batch holds all it can: with the next conversation, B·t would pass
//     budget
//   - the lengths never fall along the batches, so a batch's windows differ
//     by little and its pads are few (derivation 3)
//   - no conversations give no batches; the same lens give the same batches
//   - each batch is a slice of its own: appending to one changes no other
//
// Panics unless budget ≥ 1 and every length is in [1, budget].
func Batches(lens []int, budget int) [][]int {
	if budget < 1 {
		panic(fmt.Sprintf("chat: Batches: a budget of %d padded ids, want ≥ 1", budget))
	}
	order := make([]int, len(lens))
	for k, n := range lens {
		if n < 1 || n > budget {
			panic(fmt.Sprintf("chat: Batches: conversation %d has a window of %d rows, want 1 to the budget, %d", k, n, budget))
		}
		order[k] = k
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(lens[a], lens[b]) })
	var batches [][]int
	for i := 0; i < len(order); {
		j := i + 1 // the batch is order[i:j]; order[i] alone fits, since lens[order[i]] ≤ budget
		for j < len(order) && (j-i+1)*lens[order[j]] <= budget {
			j++
		}
		batches = append(batches, order[i:j:j])
		i = j
	}
	return batches
}

// Pad returns the conversations convs, each Encode's ids or a start of them
// that Fit kept, as one batch of windows padded on the right (D7 of
// tasks/12-finetune.md). Window b reads convs[b] but its last id and predicts
// it but its first, each row weighed by AppendWeights (all as there), and its
// rows after those, up to T, the rows of the longest window, read and predict
// <|endoftext|> at weight 0, as pads. A pad changes no row before it
// (derivation 3), so the batch is its conversations alone. Pad reuses the
// slices of p, which it overwrites, as append does, so that a run's batches
// share one memory.
//
// Contract:
//   - T = max_b len(convs[b]) − 1, and X, Y and W hold B·T entries
//   - row b·T + r, r < len(convs[b]) − 1: X = convs[b][r], Y = convs[b][r+1],
//     and W = AppendWeights's w_r of convs[b]
//   - every other row: X = Y = <|endoftext|>, W = 0
//
// Panics unless there is a conversation, and each has at least 2 ids.
func (t *Template) Pad(p gpt.Padded, convs [][]uint16, all bool) gpt.Padded {
	if len(convs) == 0 {
		panic("chat: Pad: no conversations, want a batch of at least one")
	}
	p.T = 0
	for b, c := range convs {
		if len(c) < 2 {
			panic(fmt.Sprintf("chat: Pad: conversation %d has %d ids, want at least 2: a window reads all but its last", b, len(c)))
		}
		p.T = max(p.T, len(c)-1)
	}
	p.X, p.Y, p.W = p.X[:0], p.Y[:0], p.W[:0]
	for _, c := range convs {
		p.X, p.Y = append(p.X, c[:len(c)-1]...), append(p.Y, c[1:]...)
		pads := p.T - (len(c) - 1)
		for range pads {
			p.X, p.Y = append(p.X, t.eot), append(p.Y, t.eot)
		}
		p.W = append(t.AppendWeights(p.W, c, all), make([]float32, pads)...)
	}
	return p
}

// Prompt returns the ids that the model's next turn continues: Encode(c), then
// <|assistant|> (D12 and D13 of tasks/12-finetune.md). A reply drawn after them
// ends at <|end|>, which the model learned to write from the replies' targets
// (AppendWeights).
func (t *Template) Prompt(c Conversation) []uint16 {
	return append(t.Encode(c), t.assistant)
}
