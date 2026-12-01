// Package gpt2test writes GPT-2's four files for the tests of the packages that
// read them, as tokenizer/tokentest writes cmd/tokenize's (step 5 of
// tasks/10-gpt2.md): a model of any shape as GPT-2's safetensors file, its
// config.json, and a vocab.json and merges.txt of its V ids, each under the name
// of its source in fetch's registry. gpt2.Load reads them back with the same
// logits, to the bit. The names are written from the model's fields by
// derivation 3's table, and not taken from package gpt2, so that the tests of
// gpt2 check its Names rather than repeat them; and gpt2test does not import
// gpt2, so that those tests can import gpt2test. For the tests of a
// fine-tune it also writes a chat corpus beside them, of conversations that it
// makes up (ChatFiles, Conversations; step 9 of tasks/12-finetune.md).
package gpt2test

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/fetch"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/safetensors/safetest"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
)

// Random returns a model of the shape c whose every number is drawn from
// N(0, 1/4) by seed, the gains and biases of LayerNorm included. So no two
// parameters hold the same numbers, and a tensor loaded into the wrong one
// changes the logits.
func Random(c gpt.Config, seed uint64) *gpt.Model {
	rng := tensor.NewRNG(seed)
	m := gpt.New(c, rng)
	for _, p := range m.Params() {
		for i := range p.W.Data {
			p.W.Data[i] = float32(rng.Normal() / 2)
		}
	}
	return m
}

// Names returns the name in GPT-2's file of each parameter of m, written from
// the model's fields by derivation 3's table of tasks/10-gpt2.md. The head is
// wte, so an untied head has no name.
//
// Panics for a model with an option of phase 11 (D3 of tasks/11-modern.md),
// such as Norm "rms", Act "swiglu", Pos "rope" or KVHeads above 0: GPT-2's
// file has no tensor of such a norm or MLP, a model with RoPE has no wpe,
// and GPT-2's c_attn has 3d columns, so no test writes one of them.
func Names(m *gpt.Model) map[*nn.Param]string {
	if n := m.Config.Norm; n != "" {
		panic(fmt.Sprintf("gpt2test: Names of a model with norm %q: GPT-2's file holds LayerNorms", n))
	}
	if a := m.Config.Act; a != "" {
		panic(fmt.Sprintf("gpt2test: Names of a model with act %q: GPT-2's file holds GELU's MLPs", a))
	}
	if g := m.Config.KVHeads; g != 0 {
		panic(fmt.Sprintf("gpt2test: Names of a model of %d heads of keys and values: GPT-2's file holds a head of them for each head", g))
	}
	if p := m.Config.Pos; p != "" {
		panic(fmt.Sprintf("gpt2test: Names of a model with pos %q: GPT-2's file holds a table of positions", p))
	}
	ln := func(n nn.Norm) *nn.LayerNorm { return n.(*nn.LayerNorm) }
	lnf, names := ln(m.Norm), map[*nn.Param]string{m.Tok.Table: "wte.weight", m.Pos.Table: "wpe.weight"}
	names[lnf.Gain], names[lnf.Bias] = "ln_f.weight", "ln_f.bias"
	for l, b := range m.Blocks {
		ln1, ln2 := ln(b.LN1), ln(b.LN2)
		for p, name := range map[*nn.Param]string{
			ln1.Gain: "ln_1.weight", ln1.Bias: "ln_1.bias",
			b.Attn.Proj.W: "attn.c_attn.weight", b.Attn.Proj.B: "attn.c_attn.bias",
			b.Attn.Out.W: "attn.c_proj.weight", b.Attn.Out.B: "attn.c_proj.bias",
			ln2.Gain: "ln_2.weight", ln2.Bias: "ln_2.bias",
			b.Fc1.W: "mlp.c_fc.weight", b.Fc1.B: "mlp.c_fc.bias",
			b.Fc2.W: "mlp.c_proj.weight", b.Fc2.B: "mlp.c_proj.bias",
		} {
			names[p] = fmt.Sprintf("h.%d.%s", l, name)
		}
	}
	return names
}

// F32 returns a tensor of F32 named name, of the shape and the numbers given,
// little-endian.
func F32(name string, shape []int, xs []float32) safetest.Tensor {
	data := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(x))
	}
	return safetest.Tensor{Name: name, DType: "F32", Shape: slices.Clone(shape), Data: data}
}

// Tensors returns the tensors of m, a tied model of V ≥ 256, as GPT-2's file
// holds them, sorted by name, an order unlike the model's: each parameter under
// its name (Names) and of its shape, wte with our row b at its row π(b)
// (tokenizer.GPT2ByteIDs, derivation 2), and each block's causal mask
// h.ℓ.attn.bias, [1, 1, T, T].
func Tensors(m *gpt.Model) []safetest.Tensor {
	c := m.Config
	var ts []safetest.Tensor
	for p, name := range Names(m) {
		w := p.W.Data
		if p == m.Tok.Table {
			w = slices.Clone(w)
			for b, id := range tokenizer.GPT2ByteIDs() {
				copy(w[id*c.D:(id+1)*c.D], p.W.Data[b*c.D:(b+1)*c.D])
			}
		}
		ts = append(ts, F32(name, p.W.Shape, w))
	}
	for l := range c.L {
		mask := make([]float32, c.T*c.T)
		for i := range c.T {
			for j := range i + 1 {
				mask[i*c.T+j] = 1
			}
		}
		ts = append(ts, F32(fmt.Sprintf("h.%d.attn.bias", l), []int{1, 1, c.T, c.T}, mask))
	}
	slices.SortFunc(ts, func(a, b safetest.Tensor) int { return strings.Compare(a.Name, b.Name) })
	return ts
}

// ConfigKeys returns the keys of config.json for the shape c: GPT-2's file,
// with c's numbers in place of its own (gpt2's TestGPT2Config holds that at
// GPT-2's shape they are the file's).
func ConfigKeys(c gpt.Config) map[string]any {
	return map[string]any{
		"activation_function":    "gelu_new",
		"architectures":          []any{"GPT2LMHeadModel"},
		"attn_pdrop":             0.1,
		"bos_token_id":           c.V - 1,
		"embd_pdrop":             0.1,
		"eos_token_id":           c.V - 1,
		"initializer_range":      0.02,
		"layer_norm_epsilon":     1e-05,
		"model_type":             "gpt2",
		"n_ctx":                  c.T,
		"n_embd":                 c.D,
		"n_head":                 c.Heads,
		"n_layer":                c.L,
		"n_positions":            c.T,
		"resid_pdrop":            0.1,
		"summary_activation":     nil,
		"summary_first_dropout":  0.1,
		"summary_proj_to_labels": true,
		"summary_type":           "cls_index",
		"summary_use_proj":       true,
		"task_specific_params": map[string]any{
			"text-generation": map[string]any{"do_sample": true, "max_length": 50},
		},
		"vocab_size": c.V,
	}
}

// Spelling returns how GPT-2's vocab.json and merges.txt spell each byte b, as
// bytes_to_unicode spells it, read off π (tokenizer.GPT2ByteIDs) rather than
// taken from the tokenizer's own table: a byte whose id is below 188, one of
// the printable ones, spells itself, and the others are U+0100 + n in the
// order of their ids (derivation 2 of tasks/10-gpt2.md).
func Spelling() [256]string {
	var spell [256]string
	for b, id := range tokenizer.GPT2ByteIDs() {
		r := rune(b)
		if id >= 188 {
			r = rune(0x100 + id - 188)
		}
		spell[b] = string(r)
	}
	return spell
}

// TokenizerFiles returns vocab.json and merges.txt of a tokenizer of v ≥ 257
// ids: v − 257 merges, merge k joining "a" k + 1 times and "a", and
// <|endoftext|> last, at v − 1. The bytes are spelled as Spelling spells them.
func TokenizerFiles(v int) (vocab, merges []byte) {
	ids, spell := map[string]int{}, Spelling()
	for b, id := range tokenizer.GPT2ByteIDs() {
		ids[spell[b]] = id
	}
	m := []byte("#version: 0.2\n")
	for k := range v - 257 {
		a := strings.Repeat("a", k+1)
		m = fmt.Appendf(m, "%s a\n", a)
		ids[a+"a"] = 256 + k
	}
	ids[tokenizer.EndOfText] = v - 1
	vocab, err := json.Marshal(ids)
	if err != nil {
		panic(err) // a map of strings to ints always marshals
	}
	return vocab, m
}

// Files are GPT-2's four files, as a test writes them; a test may edit any of
// them before Write.
type Files struct {
	Tensors       []safetest.Tensor // the weights and the masks
	Config        map[string]any    // config.json
	Vocab, Merges []byte            // vocab.json and merges.txt
}

// Of returns m as GPT-2's files: its tensors (Tensors), the config.json of its
// shape (ConfigKeys) and a tokenizer of its V ids (TokenizerFiles).
func Of(m *gpt.Model) Files {
	vocab, merges := TokenizerFiles(m.Config.V)
	return Files{Tensors(m), ConfigKeys(m.Config), vocab, merges}
}

// Path returns the path in dir of the file of fetch's source name.
func Path(dir, name string) string {
	src, _ := fetch.Lookup(name)
	return filepath.Join(dir, src.File)
}

// Write writes f into a new directory of t, as WriteTo does, and returns the
// directory.
func (f Files) Write(t testing.TB) string {
	t.Helper()
	dir := t.TempDir()
	f.WriteTo(t, dir)
	return dir
}

// WriteTo writes f into dir, which exists, each file under the name of its
// source in fetch's registry (gpt2, gpt2-config, gpt2-vocab and gpt2-merges),
// the weights unpadded with GPT-2's metadata: beside a corpus that another
// test wrote there, say, as the studio reads both from one directory.
func (f Files) WriteTo(t testing.TB, dir string) {
	t.Helper()
	config, err := json.Marshal(f.Config)
	if err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{
		"gpt2":        safetest.Encode(f.Tensors, map[string]string{"format": "pt"}, 0),
		"gpt2-config": config,
		"gpt2-vocab":  f.Vocab,
		"gpt2-merges": f.Merges,
	} {
		if err := os.WriteFile(Path(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
