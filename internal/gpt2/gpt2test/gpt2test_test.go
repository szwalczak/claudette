package gpt2test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/safetensors"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// floats returns the numbers of x, a tensor of F32.
func floats(x safetensors.Tensor, data []byte) []float32 {
	xs := make([]float32, (x.End-x.Begin)/4)
	for i := range xs {
		xs[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[x.Begin+4*int64(i):]))
	}
	return xs
}

// TestOf: what Of(m).Write writes reads back as GPT-2's four files.
//   - the weights: safetensors reads them with GPT-2's metadata from a header
//     that ends at its "}", unpadded as GPT-2's is, and they hold one tensor of
//     each parameter's name, shape and numbers, wte's row π(b) our row b, and
//     each block's causal mask; nothing else
//   - config.json is ConfigKeys of m's shape
//   - vocab.json and merges.txt are a tokenizer of V ids that ReadGPT2 reads,
//     whose merges join a's and whose <|endoftext|> is V − 1
func TestOf(t *testing.T) {
	c := gpt.Config{V: 260, T: 4, D: 8, Heads: 2, L: 2}
	m := Random(c, 1)
	dir := Of(m).Write(t)

	b, err := os.ReadFile(Path(dir, "gpt2"))
	if err != nil {
		t.Fatal(err)
	}
	f, err := safetensors.Read(bytes.NewReader(b), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	if !maps.Equal(f.Metadata, map[string]string{"format": "pt"}) || len(f.Tensors) != 2+12*c.L+2+c.L {
		t.Errorf("metadata %v and %d tensors, want GPT-2's and %d", f.Metadata, len(f.Tensors), 2+12*c.L+2+c.L)
	}
	n := binary.LittleEndian.Uint64(b)
	if b[8+n-1] != '}' {
		t.Errorf("the header ends with %q, want it unpadded", b[8+n-1])
	}
	data := b[8+n:]
	names := Names(m)
	for _, p := range m.Params() {
		x, ok := f.Lookup(names[p])
		want := p.W.Data
		if p == m.Tok.Table {
			want = slices.Clone(want)
			for b, id := range tokenizer.GPT2ByteIDs() {
				copy(want[id*c.D:(id+1)*c.D], p.W.Data[b*c.D:(b+1)*c.D])
			}
		}
		if !ok || x.DType != "F32" || !slices.Equal(x.Shape, p.W.Shape) || !testutil.SameBits(floats(x, data), want) {
			t.Errorf("%s: %+v, %v; want the parameter's shape %v and numbers", names[p], x, ok, p.W.Shape)
		}
	}
	for _, name := range []string{"h.0.attn.bias", "h.1.attn.bias"} {
		x, ok := f.Lookup(name)
		if !ok || !slices.Equal(x.Shape, []int{1, 1, c.T, c.T}) ||
			!slices.Equal(floats(x, data), []float32{1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1}) {
			t.Errorf("%s: %+v, %v; want the causal mask of [1, 1, 4, 4]", name, x, ok)
		}
	}

	b, err = os.ReadFile(Path(dir, "gpt2-config"))
	if err != nil {
		t.Fatal(err)
	}
	var config map[string]any
	if err := json.Unmarshal(b, &config); err != nil {
		t.Fatal(err)
	}
	for key, want := range map[string]float64{"vocab_size": 260, "n_positions": 4, "n_ctx": 4, "n_embd": 8, "n_head": 2, "n_layer": 2, "eos_token_id": 259} {
		if config[key] != want {
			t.Errorf("config.json: %s = %v, want %v", key, config[key], want)
		}
	}

	vocab, err := os.ReadFile(Path(dir, "gpt2-vocab"))
	if err != nil {
		t.Fatal(err)
	}
	merges, err := os.ReadFile(Path(dir, "gpt2-merges"))
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.ReadGPT2(bytes.NewReader(vocab), bytes.NewReader(merges))
	if err != nil {
		t.Fatal(err)
	}
	ids, _ := tok.Encode("aaa a")
	eot, _ := tok.Special(tokenizer.EndOfText)
	if tok.Size() != c.V || eot != c.V-1 || !slices.Equal(ids, []int{257, ' ', 'a'}) ||
		string(merges) != "#version: 0.2\na a\naa a\naaa a\n" || !strings.Contains(string(vocab), `"Ġ":220`) {
		t.Errorf("a tokenizer of %d ids, <|endoftext|> at %d, \"aaa a\" = %v; merges.txt\n%s",
			tok.Size(), eot, ids, merges)
	}
}

// TestNamesRefusesTheOptions (D3 of tasks/11-modern.md): GPT-2's file holds no
// model with an option of phase 11, so Names panics on one, and so does Of,
// which writes its tensors by Names, before anything is written.
func TestNamesRefusesTheOptions(t *testing.T) {
	m := Random(gpt.Config{V: 260, T: 4, D: 8, Heads: 2, L: 2, Norm: "rms"}, 1)
	const want = `gpt2test: Names of a model with norm "rms"`
	testutil.MustPanicWith(t, "Names of a model with RMSNorm", want, func() { Names(m) })
	testutil.MustPanicWith(t, "Of a model with RMSNorm", want, func() { Of(m) })
	m = Random(gpt.Config{V: 260, T: 4, D: 8, Heads: 2, L: 2, Act: "swiglu"}, 1)
	const act = `gpt2test: Names of a model with act "swiglu"`
	testutil.MustPanicWith(t, "Names of a model with SwiGLU", act, func() { Names(m) })
	testutil.MustPanicWith(t, "Of a model with SwiGLU", act, func() { Of(m) })
	m = Random(gpt.Config{V: 260, T: 4, D: 8, Heads: 2, L: 2, Pos: "rope"}, 1)
	const pos = `gpt2test: Names of a model with pos "rope"`
	testutil.MustPanicWith(t, "Names of a model with RoPE", pos, func() { Names(m) })
	testutil.MustPanicWith(t, "Of a model with RoPE", pos, func() { Of(m) })
	m = Random(gpt.Config{V: 260, T: 4, D: 8, Heads: 2, L: 2, KVHeads: 1}, 1)
	const kv = `gpt2test: Names of a model of 1 heads of keys and values`
	testutil.MustPanicWith(t, "Names of a model of grouped queries", kv, func() { Names(m) })
	testutil.MustPanicWith(t, "Of a model of grouped queries", kv, func() { Of(m) })
}

// TestChatFiles: ChatFiles writes GPT-2's four files of the model and, beside
// them, cmd/tokenize's two of the corpus: the tokenizer with the chat tokens,
// V = 303, and the token file of that tokenizer, a segment a conversation,
// each of which the template returned decodes back into its conversation.
// Conversations gives conversation k 1 + k%most exchanges, each turn one to
// three of its words, and panics at most = 0.
func TestChatFiles(t *testing.T) {
	convs, words := Conversations(7, 3), []string{"aa", "ab", "aaab", "b", "ba", "aaaa", "bab", "c"}
	dir, tmpl := ChatFiles(t, Random(gpt.Config{V: 300, T: 32, D: 16, Heads: 2, L: 2}, 3), "oasst", "gpt2-chat", convs)
	for _, name := range []string{"gpt2", "gpt2-config", "gpt2-vocab", "gpt2-merges"} {
		if _, err := os.Stat(Path(dir, name)); err != nil {
			t.Error(err)
		}
	}
	b, err := os.ReadFile(filepath.Join(dir, "tokens", "oasst-gpt2-chat.bpe"))
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.ReadBPE(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	b, err = os.ReadFile(filepath.Join(dir, "tokens", "oasst-gpt2-chat.oasst.tok"))
	if err != nil {
		t.Fatal(err)
	}
	toks, err := dataset.ReadTokens(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	if tok.Size() != 303 || toks.V != 303 || toks.Tokenizer != tokenizer.Hash(tok) || len(toks.Starts) != len(convs) {
		t.Fatalf("a tokenizer of %d ids, tokens of %d in %d segments; want 303, the tokenizer's, %d segments", tok.Size(), toks.V, len(toks.Starts), len(convs))
	}
	for k, c := range convs {
		end := len(toks.IDs)
		if k+1 < len(convs) {
			end = toks.Starts[k+1]
		}
		got, err := tmpl.Decode(toks.IDs[toks.Starts[k]:end])
		if err != nil || !slices.Equal(got, c) || len(c) != 2*(1+k%3) {
			t.Errorf("conversation %d of %d turns: %v decoded, %v; want it back, of %d turns", k, len(c), got, err, 2*(1+k%3))
		}
		for _, turn := range c {
			if ws := strings.Fields(turn.Text); len(ws) < 1 || len(ws) > 3 || slices.ContainsFunc(ws, func(w string) bool { return !slices.Contains(words, w) }) {
				t.Errorf("conversation %d: a turn %q, want one to three of %v", k, turn.Text, words)
			}
		}
	}
	testutil.MustPanicWith(t, "most 0", "gpt2test: Conversations: at most 0 exchanges", func() { Conversations(1, 0) })
}
