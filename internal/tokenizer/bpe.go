package tokenizer

import (
	"fmt"
	"strings"
)

// SplitNone is the split that takes each text as one piece, so that merges
// may cross spaces (D3 of tasks/06-bpe.md).
const SplitNone = "none"

// Words is a training text as the multiset of its pieces (D2 of
// tasks/06-bpe.md): Count[w] is the summed weight of the occurrences of the
// piece w in the texts added. Training counts no pair across two pieces, so
// the pieces do not interact, and their counts are all the trainer needs.
// Split names how a text is cut into pieces (D3); the tokenizer trained on
// the counts cuts the texts it encodes the same way.
type Words struct {
	Split string
	Count map[string]int64
}

// NewWords returns Words without pieces that cut texts by split.
//
// Panics unless split is SplitNone.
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

// knownSplit reports whether split names a way of this package to cut a text
// into pieces (D3 of tasks/06-bpe.md).
func knownSplit(split string) bool { return split == SplitNone }

// pieces cuts s into the pieces that training counts and encoding encodes one
// by one (D3 of tasks/06-bpe.md). Under SplitNone, s is one piece.
//
// Contract:
//   - the pieces are slices of s, none is empty, and they concatenate to s
//   - the empty string has no pieces
//
// Panics for a split that knownSplit does not know.
func pieces(split, s string) []string {
	if !knownSplit(split) {
		panic(fmt.Sprintf("tokenizer: pieces: unknown split %q", split))
	}
	if s == "" {
		return nil
	}
	return []string{s}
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
// merge's rank. So Size() = 256 + K for K merges, and the merges fix the
// vocabulary. A text is cut into pieces by the split the tokenizer was
// trained with (D3), and no token crosses two pieces.
//
// A BPE never changes after TrainBPE, so it is safe for concurrent use.
type BPE struct {
	split  string
	merges []pair   // merges[k] joins merges[k].a and merges[k].b into the token 256 + k
	tokens []string // tokens[id] holds the bytes of id
}

// TrainBPE learns K = merges merges from the pieces of w by D2 of
// tasks/06-bpe.md, the naive way (D6). Before each merge it counts every
// adjacent pair of every distinct piece, weighted by the piece's count,
//
//	c(a, b) = Σ_w n_w · #{i : w_i = a, w_{i+1} = b},
//
// overlapping occurrences included, so "aaaa" holds (a, a) three times. It
// chooses the pair with the largest count, a tie going to the pair that comes
// first by a, then by b (pair.before), and it merges every occurrence in every
// piece, from left to right (merge). It returns the tokenizer, which cuts texts
// by w.Split, and counts[k], the count of merge k when it was chosen.
//
// Contract:
//   - Size() = 256 + merges, and merge k joins two tokens below 256 + k
//   - counts[k] > 0, and the counts never increase. A merge creates no
//     adjacency of two old tokens, so no old pair gains, and a pair that holds
//     the new token occurs at most as often as the new token, at most
//     counts[k] times.
//   - Encode cuts a piece of w as the trainer did after its last merge
//     (derivation 3). So w encodes to Σ_w n_w·|w| − Σ_k s_k tokens, where
//     s_k = counts[k] for a pair of two different tokens, and s_k ≤ counts[k]
//     for (a, a), whose runs of three or more save less than they count
//     (derivation 2).
//   - the result depends only on the counts of w, not on the order of its map,
//     and multiplying every count by m multiplies every counts[k] by m and
//     changes no merge
//   - merges = 0 gives the byte tokenizer, and w is not changed
//
// Errors, with nil results: no pair is left before the K-th merge, since every
// piece has become one token. The text is too small for K merges.
//
// Panics unless merges ≥ 0, w.Split is known (NewWords) and every count of w
// is positive (as Add makes them).
func TrainBPE(w *Words, merges int) (*BPE, []int64, error) {
	if merges < 0 || !knownSplit(w.Split) {
		panic(fmt.Sprintf("tokenizer: TrainBPE: merges = %d, split %q, want merges ≥ 0 and a known split", merges, w.Split))
	}
	type piece struct {
		ids []int // the piece's tokens so far
		n   int64 // its count
	}
	ps := make([]piece, 0, len(w.Count))
	for s, n := range w.Count {
		if n <= 0 {
			panic(fmt.Sprintf("tokenizer: TrainBPE: the piece %q has count %d, want positive counts", s, n))
		}
		ps = append(ps, piece{byteIDs(s), n})
	}

	t := &BPE{split: w.Split, tokens: byteTokens()}
	counts := make([]int64, 0, merges)
	for k := range merges {
		c := map[pair]int64{}
		for _, p := range ps {
			for i := 1; i < len(p.ids); i++ {
				c[pair{p.ids[i-1], p.ids[i]}] += p.n
			}
		}
		var best pair
		var most int64
		for q, n := range c {
			if n > most || n == most && q.before(best) {
				best, most = q, n
			}
		}
		if most == 0 {
			return nil, nil, fmt.Errorf("tokenizer: TrainBPE: no pair left after %d of %d merges, every piece is one token", k, merges)
		}
		z := 256 + k
		for i := range ps {
			ps[i].ids = merge(ps[i].ids, best, z)
		}
		t.merges = append(t.merges, best)
		t.tokens = append(t.tokens, t.tokens[best.a]+t.tokens[best.b])
		counts = append(counts, most)
	}
	return t, counts, nil
}

// Size returns the vocabulary size V = 256 + K; the ids are 0 … V−1.
func (t *BPE) Size() int { return len(t.tokens) }

// Split returns the split by which the tokenizer cuts texts, the one it was
// trained with (D3 of tasks/06-bpe.md).
func (t *BPE) Split() string { return t.split }

// Encode cuts s into pieces by the tokenizer's split and replays every merge,
// in rank order, on the bytes of each piece: for k = 0 … K−1 every occurrence
// of pair k, from left to right, becomes the token 256 + k (derivation 3 of
// tasks/06-bpe.md, the naive way, D6). It costs K passes over each piece.
//
// Contract:
//   - every string encodes, valid UTF-8 or not, and the error is always nil
//     (D5): it is there for Tokenizer
//   - Decode(Encode(s)) == s, byte for byte (derivation 3)
//   - with no merges the ids are the bytes of s, and Encode("") is empty
func (t *BPE) Encode(s string) ([]int, error) {
	var ids []int
	for _, p := range pieces(t.split, s) {
		w := byteIDs(p)
		for k, m := range t.merges {
			w = merge(w, m, 256+k)
		}
		ids = append(ids, w...)
	}
	return ids, nil
}

// Decode returns the bytes of the tokens ids, concatenated. The result may be
// invalid UTF-8, since a token can be half a character (D5): a model may emit
// the first byte of "ł" and then "a". Whoever displays the text replaces what
// is invalid. Decode(nil) is "". Encode(Decode(ids)) need not be ids: [104,
// 101] decodes to "he", which encodes as one token once "he" is one (D10).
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
