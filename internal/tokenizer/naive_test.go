package tokenizer

import (
	"fmt"
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
)

// trainNaive is step 2's trainer, the reference for TrainBPE (D6 of
// tasks/06-bpe.md). It follows D2 to the letter: before each merge it counts
// every adjacent pair of every distinct piece, weighted by the piece's count,
// chooses the pair with the largest count, a tie going to the pair that comes
// first (pair.before), and merges it in every piece. It returns the tokenizer
// of the merges it made and their counts. When no pair is left it stops, with
// fewer merges than asked, where TrainBPE returns an error. Each merge costs a
// pass over every distinct piece.
func trainNaive(w *Words, merges int) (*BPE, []int64) {
	type piece struct {
		ids []int
		n   int64
	}
	var ps []piece
	for s, n := range w.Count {
		ps = append(ps, piece{byteIDs(s), n})
	}
	var chosen []pair
	var counts []int64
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
			break
		}
		for i := range ps {
			ps[i].ids = merge(ps[i].ids, best, 256+k)
		}
		chosen = append(chosen, best)
		counts = append(counts, most)
	}
	return newBPE(w.Split, chosen), counts
}

// encodeNaive is step 2's encoder, the reference for Encode (D6): it replays
// every merge, in rank order, on the bytes of each piece. For k = 0 … K−1,
// every occurrence of pair k, from left to right, becomes the token 256 + k.
// It costs K passes over each piece.
func (t *BPE) encodeNaive(s string) []int {
	var ids []int
	for _, p := range pieces(t.split, s) {
		w := byteIDs(p)
		for k, m := range t.merges {
			w = merge(w, m, 256+k)
		}
		ids = append(ids, w...)
	}
	return ids
}

// TestTrainNaive checks that TrainBPE chooses the merges, with their counts,
// that trainNaive does (D7 of tasks/06-bpe.md), and that Encode gives the ids
// of encodeNaive (D8).
//
// First on three random texts of 100 bytes over a small alphabet, where ties,
// runs and stale entries of the index and the heap are common, under each
// split, with random weights. Each set is trained until no pair is left, so
// TrainBPE must also run out of pairs exactly where trainNaive does. The texts
// and a text that was not trained on are encoded both ways.
//
// Then on the train chunks of both corpora: 768 merges with GPT-2's split, and
// 64 without, whose pieces are the chunks. Under -short, on 100 of the chunks.
func TestTrainNaive(t *testing.T) {
	for _, split := range []string{SplitNone, SplitGPT2} {
		for seed := range uint64(100) {
			rng := tensor.NewRNG(seed)
			text := func() string {
				buf := make([]byte, 100)
				for j := range buf {
					buf[j] = "aab c\n"[rng.IntN(6)]
				}
				return string(buf)
			}
			w := NewWords(split)
			texts := []string{text(), text(), text()}
			for _, s := range texts {
				w.Add(s, int64(1+rng.IntN(3)))
			}
			naive, naiveCounts := trainNaive(w, 1000)
			k := len(naive.merges)
			b, counts, err := TrainBPE(w, k)
			if err != nil {
				t.Fatalf("%s, seed %d: %v", split, seed, err)
			}
			if !slices.Equal(b.merges, naive.merges) || !slices.Equal(counts, naiveCounts) {
				t.Fatalf("%s, seed %d: merges %v counted %v, the naive ones %v counted %v", split, seed, b.merges, counts, naive.merges, naiveCounts)
			}
			if _, _, err := TrainBPE(w, k+1); err == nil {
				t.Errorf("%s, seed %d: %d merges trained, where the naive trainer ran out of pairs after %d", split, seed, k+1, k)
			}
			for _, s := range append(texts, text()) {
				if got, want := encode(t, b, s), b.encodeNaive(s); !slices.Equal(got, want) {
					t.Errorf("%s, seed %d: Encode(%q) = %v, encodeNaive %v", split, seed, s, got, want)
				}
			}
		}
	}

	tests := []struct {
		name, split string
		merges      int
	}{
		{"shakespeare", SplitGPT2, 768},
		{"pan-tadeusz", SplitGPT2, 768},
		{"shakespeare", SplitNone, 64},
		{"pan-tadeusz", SplitNone, 64},
	}
	for _, tt := range tests {
		t.Run(tt.name+"/"+tt.split, func(t *testing.T) {
			chunks := trainChunks(t, tt.name)
			if testing.Short() {
				chunks = chunks[:100]
			}
			w := NewWords(tt.split)
			addAll(w, chunks, 1)
			b, counts, err := TrainBPE(w, tt.merges)
			if err != nil {
				t.Fatal(err)
			}
			naive, naiveCounts := trainNaive(w, tt.merges)
			if !slices.Equal(b.merges, naive.merges) || !slices.Equal(counts, naiveCounts) {
				t.Errorf("merges %q counted %v, the naive ones %q counted %v", merged(b), counts, merged(naive), naiveCounts)
			}
		})
	}
}

// TestEncodeNaive encodes each whole corpus at V = 1024, under a tokenizer
// trained on its train chunks with GPT-2's split, the efficient way and the
// naive way, and checks that the ids are the same (D8 of tasks/06-bpe.md,
// derivation 3). The naive way takes about 2 s for Shakespeare, so under
// -short only the first 100,000 bytes are encoded.
func TestEncodeNaive(t *testing.T) {
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			text := testutil.Corpus(t, name)
			if testing.Short() {
				text = text[:100000]
			}
			b, _, err := TrainBPE(chunkWords(t, name, SplitGPT2), 768)
			if err != nil {
				t.Fatal(err)
			}
			ids := encode(t, b, text)
			if naive := b.encodeNaive(text); !slices.Equal(ids, naive) {
				i := 0
				for i < min(len(ids), len(naive)) && ids[i] == naive[i] {
					i++
				}
				t.Errorf("%d ids, the naive %d; the first difference at %d", len(ids), len(naive), i)
			}
		})
	}
}

// BenchmarkTrain trains on Shakespeare's train chunks, the naive way and the
// efficient way (simulation: 0.68 s against 14 ms for 768 merges with GPT-2's
// split, and 25 ms for 7,936, where done-when item 2 of tasks/06-bpe.md asks
// for under 0.2 s). Without a split the pieces are the chunks, nearly every
// early merge touches nearly all of them, and the index does not help
// (derivation 4; simulation: 2.3 s).
func BenchmarkTrain(b *testing.B) {
	tests := []struct {
		split  string
		merges int
	}{
		{SplitGPT2, 768},
		{SplitGPT2, 7936},
		{SplitNone, 768},
	}
	for _, tt := range tests {
		w := chunkWords(b, "shakespeare", tt.split)
		b.Run(fmt.Sprintf("%s/%d/naive", tt.split, tt.merges), func(b *testing.B) {
			for b.Loop() {
				trainNaive(w, tt.merges)
			}
		})
		b.Run(fmt.Sprintf("%s/%d/efficient", tt.split, tt.merges), func(b *testing.B) {
			for b.Loop() {
				if _, _, err := TrainBPE(w, tt.merges); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkEncode encodes Shakespeare at V = 1024 in its segments (D12 of
// tasks/06-bpe.md), under a tokenizer trained on its train chunks, the naive
// way and the efficient way (simulation, with GPT-2's split: 1.95 s against
// 44 ms). Without a split a segment is one piece of 1,000 bytes, and the
// efficient way is the slower one (derivation 3).
func BenchmarkEncode(b *testing.B) {
	segs, _, _ := testutil.Chunks(b, "shakespeare")
	for _, split := range []string{SplitGPT2, SplitNone} {
		tok, _, err := TrainBPE(chunkWords(b, "shakespeare", split), 768)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(split+"/naive", func(b *testing.B) {
			for b.Loop() {
				for _, s := range segs {
					tok.encodeNaive(s)
				}
			}
		})
		b.Run(split+"/efficient", func(b *testing.B) {
			for b.Loop() {
				for _, s := range segs {
					tok.Encode(s)
				}
			}
		})
	}
}
