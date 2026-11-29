package tokenizer

import (
	"container/heap"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// EndOfText is the name of GPT-2's special token, the end of a document (D9
// of tasks/06-bpe.md). Phase 8 puts its id between the stories of TinyStories.
const EndOfText = "<|endoftext|>"

// The names of the chat template's special tokens (D4 of tasks/12-finetune.md):
// a user's turn opens with User, the model's with Assistant, and both close
// with End. Phase 16's tokenizer reserves the same three names.
const (
	User      = "<|user|>"
	Assistant = "<|assistant|>"
	End       = "<|end|>"
)

// Words is a training text as the multiset of its pieces (D2 of
// tasks/06-bpe.md): Count[w] is the summed weight of the occurrences of the
// piece w in the texts added. Training counts no pair across two pieces, so
// the pieces do not interact, and their counts are all the trainer needs.
// Split names how a text is cut into pieces (D3); the tokenizer trained on
// the counts cuts the texts it encodes the same way. The keys of Count are
// slices of the texts added, so a Words keeps those texts in memory.
type Words struct {
	Split string
	Count map[string]int64
}

// NewWords returns Words without pieces that cut texts by split.
//
// Panics unless split is SplitGPT2 or SplitNone.
func NewWords(split string) *Words {
	if !knownSplit(split) {
		panic(fmt.Sprintf("tokenizer: NewWords: unknown split %q", split))
	}
	return &Words{Split: split, Count: map[string]int64{}}
}

// Add cuts text into pieces by w.Split and adds weight to the count of each
// piece, once per occurrence. Adding a text with weight m is adding it m
// times with weight 1, which is how one corpus is made to weigh as much as
// another (D15). An empty text adds nothing.
//
// Panics unless weight > 0.
func (w *Words) Add(text string, weight int64) {
	if weight <= 0 {
		panic(fmt.Sprintf("tokenizer: Words.Add: weight = %d, want weight > 0", weight))
	}
	for _, p := range pieces(w.Split, text) {
		w.Count[p] += weight
	}
}

// pair is two adjacent tokens, a followed by b: what a merge joins (D1).
type pair struct{ a, b int }

// before reports whether p comes before q in the order of D2's tie rule: by a,
// then by b.
func (p pair) before(q pair) bool { return p.a < q.a || p.a == q.a && p.b < q.b }

// BPE is a byte-level Byte Pair Encoding tokenizer (D1 of tasks/06-bpe.md).
// The ids 0 … 255 are the bytes, each id equal to its byte's value. Merge k,
// counted from 0, joins two tokens a and b, both below 256 + k, into the token
// 256 + k, whose bytes are those of a followed by those of b; k is the
// merge's rank. Special token i is the id 256 + K + i (D9). So Size() =
// 256 + K + S for K merges and S special tokens, and the merges fix the
// vocabulary. A text is cut into pieces by the split the tokenizer was
// trained with (D3), and no token crosses two pieces.
//
// A BPE never changes after it is made, so it is safe for concurrent use.
type BPE struct {
	split  string
	merges []pair       // merges[k] joins merges[k].a and merges[k].b into the token 256 + k
	rank   map[pair]int // rank[merges[k]] = k
	tokens []string     // tokens[id] holds the bytes of id; a special token's are its name
}

// newBPE returns the tokenizer of the given merges and special tokens, which
// cuts texts by split. The merges must satisfy D1 of tasks/06-bpe.md: merge k
// joins two tokens below 256 + k, and no pair twice. The names must pass
// checkSpecial. It derives from the merges the bytes of every token and the
// rank of every merged pair.
func newBPE(split string, merges []pair, special ...string) *BPE {
	t := &BPE{split: split, rank: make(map[pair]int, len(merges)), tokens: byteTokens()}
	for _, m := range merges {
		t.addMerge(m)
	}
	t.tokens = append(t.tokens, special...)
	return t
}

// addMerge makes m the next merge of a tokenizer that is still being made and
// has no special tokens yet. Only newBPE and bpeFile.parse call it.
func (t *BPE) addMerge(m pair) {
	t.rank[m] = len(t.merges)
	t.merges = append(t.merges, m)
	t.tokens = append(t.tokens, t.tokens[m.a]+t.tokens[m.b])
}

// checkSpecial returns an error if name cannot be a special token after the
// names before it. A name is not empty, fits on one line of the tokenizer's
// file (D11 of tasks/06-bpe.md), and is given once, since Special finds a
// token by it.
func checkSpecial(name string, before []string) error {
	switch {
	case name == "":
		return errors.New("a special token has an empty name")
	case strings.Contains(name, "\n"):
		return fmt.Errorf("the special token %q holds a newline", name)
	case slices.Contains(before, name):
		return fmt.Errorf("the special token %q is given twice", name)
	}
	return nil
}

// TrainBPE learns K = merges merges from the pieces of w by D2 of
// tasks/06-bpe.md. Each merge chooses the pair with the largest count over
// the distinct pieces, each weighted by its count,
//
//	c(a, b) = Σ_w n_w · #{i : w_i = a, w_{i+1} = b},
//
// overlapping occurrences included, so "aaaa" holds (a, a) three times, a tie
// going to the pair that comes first by a, then by b (pair.before). It merges
// every occurrence in every piece, from left to right (merge). It returns the
// tokenizer, which cuts texts by w.Split, and counts[k], the count of merge k
// when it was chosen. The special tokens take no part in training: the i-th
// name of special gets the id 256 + K + i (D9).
//
// It does not recount at each merge (D7, derivation 4). It keeps three things
// from one merge to the next:
//   - the counts c(q) of the pairs q;
//   - an index: index[q] lists every piece that holds q, and may list pieces
//     that no longer do;
//   - a heap of (c, q) entries in D2's order (pairHeap). Every pair with a
//     positive count has an entry with its current count; an entry whose c is
//     not c(q) is stale, and is dropped when it comes to the top.
//
// The merge of p into z = 256 + k visits the pieces of index[p]. For each one
// it subtracts the piece's count from every pair of the piece, merges it, and
// adds the count to every pair of the merged piece, so a piece whose runs touch
// ("aaaa") needs no case of its own. A piece that no longer holds p is merged
// into itself and changes nothing. The new pairs, those that hold z, list the
// piece in the index, p's list is dropped, and every pair whose count changed
// pushes its new count. A merge costs the lengths of the pieces it visits.
//
// Contract:
//   - Size() = 256 + merges + len(special), and merge k joins two tokens below
//     256 + k
//   - counts[k] > 0, and the counts never increase. A merge creates no
//     adjacency of two old tokens, so no old pair gains, and a pair that holds
//     the new token occurs at most as often as the new token, at most
//     counts[k] times.
//   - Encode cuts a piece of w as the trainer did after its last merge
//     (derivation 3). So w encodes to Σ_w n_w·|w| − Σ_k s_k tokens, where
//     s_k = counts[k] for a pair of two different tokens, and s_k ≤ counts[k]
//     for (a, a), whose runs of three or more save less than they count
//     (derivation 2).
//   - the merges and counts are those of recounting every pair before each
//     merge, the naive way (D6), so they depend only on the counts of w, not
//     on the order of its map
//   - training is greedy: the merges of K₁ < K₂ are the first K₁ of K₂
//   - multiplying every count by m multiplies every counts[k] by m and changes
//     no merge
//   - special tokens change no merge and no count
//   - merges = 0 gives the byte tokenizer, and w is not changed
//
// Errors, with nil results: no pair is left before the K-th merge, since every
// piece has become one token. The text is too small for K merges.
//
// Panics unless merges ≥ 0, w.Split is known (NewWords), every count of w is
// positive (as Add makes them), and each name of special passes checkSpecial.
func TrainBPE(w *Words, merges int, special ...string) (*BPE, []int64, error) {
	if merges < 0 || !knownSplit(w.Split) {
		panic(fmt.Sprintf("tokenizer: TrainBPE: merges = %d, split %q, want merges ≥ 0 and a known split", merges, w.Split))
	}
	for i, name := range special {
		if err := checkSpecial(name, special[:i]); err != nil {
			panic("tokenizer: TrainBPE: " + err.Error())
		}
	}
	type piece struct {
		ids []int // the piece's tokens so far
		n   int64 // its count
	}
	ps := make([]piece, 0, len(w.Count))
	count := map[pair]int64{} // c(q) for every pair q with c(q) > 0
	index := map[pair][]int{} // index[q]: the pieces, by their place in ps, that hold q
	list := func(q pair, i int) {
		if l := index[q]; len(l) == 0 || l[len(l)-1] != i { // pieces are listed one at a time, so a repeat is last
			index[q] = append(l, i)
		}
	}
	for s, n := range w.Count {
		if n <= 0 {
			panic(fmt.Sprintf("tokenizer: TrainBPE: the piece %q has count %d, want positive counts", s, n))
		}
		ids := byteIDs(s)
		for j := 1; j < len(ids); j++ {
			q := pair{ids[j-1], ids[j]}
			count[q] += n
			list(q, len(ps))
		}
		ps = append(ps, piece{ids, n})
	}
	h := make(pairHeap, 0, len(count))
	for q, c := range count {
		h = append(h, pairCount{q, c})
	}
	heap.Init(&h)

	chosen := make([]pair, 0, merges)
	counts := make([]int64, 0, merges)
	delta := map[pair]int64{} // what the merge changes in each count
	for k := range merges {
		var best pairCount
		for h.Len() > 0 && best.c == 0 {
			if e := heap.Pop(&h).(pairCount); e.c == count[e.q] {
				best = e
			}
		}
		if best.c == 0 {
			return nil, nil, fmt.Errorf("tokenizer: TrainBPE: no pair left after %d of %d merges, every piece is one token", k, merges)
		}
		p, z := best.q, 256+k
		clear(delta)
		for _, i := range index[p] {
			ids, n := ps[i].ids, ps[i].n
			for j := 1; j < len(ids); j++ {
				delta[pair{ids[j-1], ids[j]}] -= n
			}
			ids = merge(ids, p, z)
			for j := 1; j < len(ids); j++ {
				q := pair{ids[j-1], ids[j]}
				delta[q] += n
				if q.a == z || q.b == z {
					list(q, i)
				}
			}
			ps[i].ids = ids
		}
		delete(index, p)
		for q, d := range delta {
			if d == 0 {
				continue
			}
			if count[q] += d; count[q] == 0 {
				delete(count, q)
			} else {
				heap.Push(&h, pairCount{q, count[q]})
			}
		}
		chosen = append(chosen, p)
		counts = append(counts, best.c)
	}
	return newBPE(w.Split, chosen, special...), counts, nil
}

// pairCount is an entry of pairHeap: a pair q with a count c.
type pairCount struct {
	q pair
	c int64
}

// pairHeap orders its entries as D2 of tasks/06-bpe.md chooses a merge: the
// largest count first, a tie going to the pair that comes first
// (pair.before). It implements heap.Interface, so its first entry is the one
// TrainBPE would choose, if it is not stale.
type pairHeap []pairCount

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	return h[i].c > h[j].c || h[i].c == h[j].c && h[i].q.before(h[j].q)
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x any)   { *h = append(*h, x.(pairCount)) }
func (h *pairHeap) Pop() any {
	e := (*h)[len(*h)-1]
	*h = (*h)[:len(*h)-1]
	return e
}

// Size returns the vocabulary size V = 256 + K + S; the ids are 0 … V−1.
func (t *BPE) Size() int { return len(t.tokens) }

// Split returns the split by which the tokenizer cuts texts, the one it was
// trained with (D3 of tasks/06-bpe.md).
func (t *BPE) Split() string { return t.split }

// specials returns the names of the special tokens, in the order of their ids.
func (t *BPE) specials() []string { return t.tokens[256+len(t.merges):] }

// Special returns the id of the special token called name, 256 + K + i for the
// i-th name given to TrainBPE, and whether there is one. It is the only way to
// that id (D9 of tasks/06-bpe.md): Encode reads the name in a text as ordinary
// text, so a caller who wants the token inserts its id.
func (t *BPE) Special(name string) (id int, ok bool) {
	i := slices.Index(t.specials(), name)
	if i < 0 {
		return 0, false
	}
	return 256 + len(t.merges) + i, true
}

// IsSpecial reports whether id is a special token's, 256 + K ≤ id < V, so
// that a program that shows ids can show the token apart from text: Decode
// writes it as its name, and a text that holds the name encodes to other ids
// (D9 of tasks/06-bpe.md, D13 of tasks/12-finetune.md).
func (t *BPE) IsSpecial(id int) bool { return id >= 256+len(t.merges) && id < len(t.tokens) }

// Encode cuts s into pieces by the tokenizer's split and encodes the bytes of
// each piece lowest rank first (D8 of tasks/06-bpe.md): of the adjacent pairs
// that are merges, it takes the one of lowest rank k, turns every occurrence of
// it, from left to right, into the token 256 + k, and repeats until no adjacent
// pair is a merge. That gives the tokens of replaying every merge in rank order
// (derivation 3). Fewer merges apply than the piece has bytes, each after a
// scan of the piece, so a piece of m bytes costs O(m²), not K passes. That
// bargain is for words. On a piece of a thousand bytes nearly every merge
// applies, so there are about K scans here too, each with a map lookup per
// pair where replay compares two ints, and replay is faster (derivation 3).
// There is no cache (D8).
//
// Contract:
//   - every string encodes, valid UTF-8 or not, and the error is always nil
//     (D5): it is there for Tokenizer
//   - Decode(Encode(s)) == s, byte for byte (derivation 3)
//   - with no merges the ids are the bytes of s, and Encode("") is empty
//   - no id is a special token's, even where s holds its name (D9): a text
//     cannot inject a control token
//   - a piece of the training text encodes as the trainer cut it after its last
//     merge (derivation 3)
func (t *BPE) Encode(s string) ([]int, error) {
	var ids []int
	for _, p := range pieces(t.split, s) {
		w := byteIDs(p)
		for {
			k := len(t.merges) // the lowest rank among the pairs of w; none if K
			for i := 1; i < len(w); i++ {
				if r, ok := t.rank[pair{w[i-1], w[i]}]; ok && r < k {
					k = r
				}
			}
			if k == len(t.merges) {
				break
			}
			w = merge(w, t.merges[k], 256+k)
		}
		ids = append(ids, w...)
	}
	return ids, nil
}

// Decode returns the bytes of the tokens ids, concatenated, a special token
// written as its name (D9 of tasks/06-bpe.md). The result may be invalid
// UTF-8, since a token can be half a character (D5): a model may emit the
// first byte of "ł" and then "a". Whoever displays the text replaces what is
// invalid. Decode(nil) is "". Encode(Decode(ids)) need not be ids: [104, 101]
// decodes to "he", which encodes as one token once "he" is one (D10).
//
// Errors, with an empty result and no panic: an id outside [0, Size()).
func (t *BPE) Decode(ids []int) (string, error) {
	var b strings.Builder
	for i, id := range ids {
		if id < 0 || id >= len(t.tokens) {
			return "", fmt.Errorf("tokenizer: Decode: id %d at index %d is outside [0, %d)", id, i, len(t.tokens))
		}
		b.WriteString(t.tokens[id])
	}
	return b.String(), nil
}

// merge replaces every occurrence of the pair p in ids by the token z,
// scanning from the left without overlap (D2): with p = (a, a), [a a a]
// becomes [z a] and [a a a a] becomes [z z]. It rewrites ids in place, as
// slices.Compact does, and returns the shortened slice.
func merge(ids []int, p pair, z int) []int {
	out := ids[:0] // out never overtakes i, so writing it never overwrites a token not yet read
	for i := 0; i < len(ids); i++ {
		if i+1 < len(ids) && ids[i] == p.a && ids[i+1] == p.b {
			out = append(out, z)
			i++
		} else {
			out = append(out, ids[i])
		}
	}
	return out
}

// byteIDs returns the byte tokens of s: one id per byte, equal to its value.
func byteIDs(s string) []int {
	ids := make([]int, len(s))
	for i := range len(s) {
		ids[i] = int(s[i])
	}
	return ids
}

// byteTokens returns the 256 tokens of the bytes: tokens[b] holds the one
// byte b. (string(rune(b)) would be the UTF-8 of U+0000 … U+00FF, two bytes
// from 128 on.)
func byteTokens() []string {
	tokens := make([]string, 256)
	for b := range tokens {
		tokens[b] = string([]byte{byte(b)})
	}
	return tokens
}
