package gpt2

import (
	"bufio"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"unicode"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// Passage is one passage of LAMBADA in a tokenizer's ids, as lm-eval's task
// lambada_openai encodes it (D9 of tasks/10-gpt2.md): the ids of its context,
// and then those of its target, the last word with the space before it. A
// model scores the target's ids, IDs[Context:], each from the row before it.
type Passage struct {
	IDs     []uint16
	Context int  // the context's ids are IDs[:Context]
	Prefix  bool // the context's ids are the first of the whole text's, as GPT-2's split makes them
}

// ReadLAMBADA reads the passages of LAMBADA from r, one JSON object
// {"text": …} a line, as OpenAI's lambada_test.jsonl holds them (D2 and D9 of
// tasks/10-gpt2.md), and encodes each as encodeLAMBADA does, by encode: a
// tokenizer's Encode. The passages are in the order of the lines.
//
// Errors, naming the line: a line that is not such an object, a passage that
// encodeLAMBADA refuses, r's own error, and a file of no passages. Panics as
// encodeLAMBADA does.
func ReadLAMBADA(r io.Reader, encode func(string) ([]int, error)) ([]Passage, error) {
	var ps []Passage
	sc := bufio.NewScanner(r)
	for line := 1; sc.Scan(); line++ {
		var o struct {
			Text *string `json:"text"`
		}
		if err := json.Unmarshal(sc.Bytes(), &o); err != nil {
			return nil, fmt.Errorf("gpt2: LAMBADA, line %d: %w", line, err)
		}
		if o.Text == nil {
			return nil, fmt.Errorf("gpt2: LAMBADA, line %d: no text", line)
		}
		p, err := encodeLAMBADA(encode, *o.Text)
		if err != nil {
			return nil, fmt.Errorf("gpt2: LAMBADA, line %d: %w", line, err)
		}
		ps = append(ps, p)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("gpt2: LAMBADA: %w", err)
	}
	if len(ps) == 0 {
		return nil, errors.New("gpt2: LAMBADA: no passages")
	}
	return ps, nil
}

// splitLAMBADA cuts a passage into its context and its target, as lm-eval's
// lambada_openai does: the context is the text up to its last space, and the
// target is that space and the rest, the last word. Then whitespace at the end
// of the context moves to the start of the target, as lm-eval's _encode_pair
// does for every task: "a  b" is "a" and "  b". Whitespace is Python's
// str.isspace, which rstrip reads. So context + target is the text.
//
// Errors: a text without a space, and one whose context is empty, which
// lm-eval would score from <|endoftext|> alone.
func splitLAMBADA(text string) (context, target string, err error) {
	i := strings.LastIndexByte(text, ' ')
	if i < 0 {
		return "", "", errors.New("a passage without a space")
	}
	context = strings.TrimRightFunc(text[:i], isSpace)
	if context == "" {
		return "", "", errors.New("a passage of an empty context")
	}
	return context, text[len(context):], nil
}

// isSpace is Python's str.isspace on one character: unicode.IsSpace, and the
// four separators U+001C to U+001F.
func isSpace(r rune) bool { return unicode.IsSpace(r) || '\x1c' <= r && r <= '\x1f' }

// encodeLAMBADA returns the passage text split by splitLAMBADA and encoded as
// lm-eval's _encode_pair encodes a context and its target: the ids of the
// context alone, and then the ids of the whole text, context + target, past as
// many. Prefix says whether the whole text's ids start with the context's. If
// not, the ids are not the whole text's, and the rule is lm-eval's all the
// same.
//
// Errors: splitLAMBADA's, encode's, and a target of no ids. Panics as
// dataset.Uint16s does for an id outside [0, MaxVocab).
func encodeLAMBADA(encode func(string) ([]int, error), text string) (Passage, error) {
	context, target, err := splitLAMBADA(text)
	if err != nil {
		return Passage{}, err
	}
	c, err := encode(context)
	if err != nil {
		return Passage{}, err
	}
	whole, err := encode(context + target)
	if err != nil {
		return Passage{}, err
	}
	if len(whole) <= len(c) {
		return Passage{}, fmt.Errorf("a target of no ids: %d of the context, %d of the whole text", len(c), len(whole))
	}
	ids := append(c[:len(c):len(c)], whole[len(c):]...)
	return Passage{IDs: dataset.Uint16s(ids), Context: len(c), Prefix: slices.Equal(whole[:len(c)], c)}, nil
}

// Scored is what LAMBADA's two numbers read of one passage (derivation 6 of
// tasks/10-gpt2.md): the target's NLL, Σⱼ −ln p(yⱼ | context, y₍<ⱼ₎) in nats,
// and whether every target id is the argmax of its row, the first on a tie.
// Margin says how far the verdict is from turning, in logits (derivation 6 of
// tasks/10b-gpu.md): for a correct passage, the least over its target ids of
// the target's logit minus the best other one; for a wrong one, the largest
// over the ids it misses of the best other logit minus the target's, since
// all of them must turn. It is 0 where a tie decides.
type Scored struct {
	NLL     float64
	Correct bool
	Margin  float64
}

// Scorer is what ScoreLAMBADA reads of a model: its shape, and the logits of
// chosen rows of windows, as gpt.Model.LogitsAt gives them. *gpt.Model is one,
// and so is the GPU's model, *gpu.Model (tasks/10b-gpu.md).
type Scorer interface {
	Shape() gpt.Config
	LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor
}

// ScoreLAMBADA scores the passages ps on m (D9 of tasks/10-gpt2.md) and returns
// each one's Scored, in the order of ps. The passages run in the batches of
// lambadaBatches at the model's EvalWindows, in their order, each padded on
// the right with pad up to the longest of its batch. Only the target rows go
// through the head, by LogitsAt, and through nn.CrossEntropy in one call a
// batch, on the CPU, whichever device gave the logits.
//
// Contract:
//   - each passage scores as it would alone, to the bit, whatever its batch and
//     the pad (derivation 5): the row of a target id reads the rows before it
//     alone, and no pad
//   - each ℓⱼ is nn.SoftmaxCrossEntropy of its row alone, to the bit, and NLL
//     sums them in the order of the target; a NaN in a row makes the passage
//     incorrect
//
// Panics unless pad is in [0, V) and every passage has 1 ≤ Context <
// len(IDs) ≤ T, whether a batch needs the pad or not, or as Forward does for
// an id outside [0, V).
func ScoreLAMBADA(m Scorer, ps []Passage, pad uint16) []Scored {
	c := m.Shape()
	if int(pad) >= c.V {
		panic(fmt.Sprintf("gpt2: ScoreLAMBADA: pad %d, want an id in [0, V = %d)", pad, c.V))
	}
	lens := make([]int, len(ps))
	for k, p := range ps {
		if !(1 <= p.Context && p.Context < len(p.IDs) && len(p.IDs) <= c.T) {
			panic(fmt.Sprintf("gpt2: ScoreLAMBADA: passage %d has %d ids, %d of them the context's; want 1 ≤ context < ids ≤ T = %d",
				k, len(p.IDs), p.Context, c.T))
		}
		lens[k] = len(p.IDs)
	}
	v, scored := c.V, make([]Scored, len(ps))
	var (
		ids     []uint16
		rows, y []int
		losses  []float64
		ce      nn.CrossEntropy
	)
	for _, batch := range lambadaBatches(lens, c.EvalWindows) {
		t := lens[batch[len(batch)-1]]
		ids, rows, y = ids[:0], rows[:0], y[:0]
		for b, k := range batch {
			p := ps[k]
			ids = append(ids, p.IDs...)
			for range t - len(p.IDs) {
				ids = append(ids, pad)
			}
			for j := p.Context; j < len(p.IDs); j++ {
				rows = append(rows, b*t+j-1) // the row of id j − 1 predicts id j
				y = append(y, int(p.IDs[j]))
			}
		}
		z := m.LogitsAt(ids, t, rows)
		losses = ce.AppendLosses(losses[:0], z, y)
		r := 0
		for _, k := range batch {
			s := Scored{Correct: true}
			least, most := math.Inf(1), math.Inf(-1) // the margins of the ids it gets, and of those it misses
			for range len(ps[k].IDs) - ps[k].Context {
				row := z.Data[r*v : (r+1)*v]
				s.NLL += losses[r]
				gap := margin(row, y[r])
				if slices.Index(row, slices.Max(row)) == y[r] {
					least = min(least, gap)
				} else {
					s.Correct, most = false, max(most, -gap)
				}
				r++
			}
			s.Margin = least
			if !s.Correct {
				s.Margin = most
			}
			scored[k] = s
		}
	}
	return scored
}

// margin returns row[y] minus the largest other entry of row, in float64,
// which holds the difference of two float32s exactly: +Inf if row has no
// other entry, and NaN if either is NaN.
func margin(row []float32, y int) float64 {
	other := math.Inf(-1)
	if y > 0 {
		other = float64(slices.Max(row[:y]))
	}
	if y+1 < len(row) {
		other = max(other, float64(slices.Max(row[y+1:])))
	}
	return float64(row[y]) - other
}

// lambadaBatches returns the indices of passages of the lengths lens, sorted by
// length, by index on a tie, and cut into batches (D9 of tasks/10-gpt2.md):
// each batch takes the next passages while they number at most windows(t), t
// being the longest of them, the last. A batch holds at least one passage, so
// windows need not be 1 or more.
//
// The batches come in the order ScoreLAMBADA runs them: first the batch of the
// most rows, B·t of B passages, and then the others from the longest down; of
// equal rows, the longer. So a block's buffers grow at most once past the
// first batch (tensor.Reuse). Those of the rows fit the most rows from the
// first batch on. Attention keeps its buffers apart for each window and head
// (nn.Attention): window b's grow to the longest batch of more than b windows,
// which runs before every shorter one. By length alone, each batch up to 94 ids
// would grow the rows', and each past 94 the windows' it holds that no longer
// batch did, the old ones left to the garbage collector, which lets the heap
// reach twice what it keeps (step 7 of tasks/10-gpt2.md).
func lambadaBatches(lens []int, windows func(t int) int) [][]int {
	order := make([]int, len(lens))
	for k := range order {
		order[k] = k
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(lens[a], lens[b]) })
	var batches [][]int
	for len(order) > 0 {
		n := 1
		for n < len(order) && n+1 <= windows(lens[order[n]]) {
			n++
		}
		batches = append(batches, order[:n:n])
		order = order[n:]
	}
	slices.Reverse(batches)
	if len(batches) > 0 {
		rows := func(b []int) int { return len(b) * lens[b[len(b)-1]] }
		most := 0
		for k := range batches {
			if rows(batches[k]) > rows(batches[most]) {
				most = k
			}
		}
		b := batches[most]
		copy(batches[1:most+1], batches[:most]) // the others keep their order
		batches[0] = b
	}
	return batches
}

// Metrics returns LAMBADA's two numbers of the passages scored (derivation 6
// of tasks/10-gpt2.md): how many are correct, whose share is the accuracy, and
// the perplexity, exp of their mean NLL, summed in their order. Of no passages,
// 0 and NaN.
func Metrics(scored []Scored) (correct int, perplexity float64) {
	var nll float64
	for _, s := range scored {
		nll += s.NLL
		if s.Correct {
			correct++
		}
	}
	return correct, math.Exp(nll / float64(len(scored)))
}
