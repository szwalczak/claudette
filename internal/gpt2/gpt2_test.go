package gpt2

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"llm/internal/fetch"
	"llm/internal/gpt"
	"llm/internal/nn"
	"llm/internal/safetensors"
	"llm/internal/safetensors/safetest"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// small is the shape of step 4's random model (tasks/10-gpt2.md): V = 300 is
// the 256 bytes, 43 merges and <|endoftext|>.
var small = gpt.Config{V: 300, T: 16, D: 32, Heads: 4, L: 2}

// randomModel returns a model of the shape c whose every number is drawn from
// N(0, 1/4) by seed, the gains and biases of LayerNorm included. So no two
// parameters hold the same numbers, and a tensor loaded into the wrong one
// changes the logits.
func randomModel(c gpt.Config, seed uint64) *gpt.Model {
	rng := tensor.NewRNG(seed)
	m := gpt.New(c, rng)
	for _, p := range m.Params() {
		for i := range p.W.Data {
			p.W.Data[i] = float32(rng.Normal() / 2)
		}
	}
	return m
}

// fileNames returns the name in GPT-2's file of each parameter of m, written
// from the model's fields by derivation 3's table, so that it tests Names
// rather than repeats it.
func fileNames(m *gpt.Model) map[*nn.Param]string {
	names := map[*nn.Param]string{
		m.Tok.Table: "wte.weight", m.Pos.Table: "wpe.weight",
		m.Norm.Gain: "ln_f.weight", m.Norm.Bias: "ln_f.bias",
	}
	for l, b := range m.Blocks {
		for p, name := range map[*nn.Param]string{
			b.LN1.Gain: "ln_1.weight", b.LN1.Bias: "ln_1.bias",
			b.Attn.Proj.W: "attn.c_attn.weight", b.Attn.Proj.B: "attn.c_attn.bias",
			b.Attn.Out.W: "attn.c_proj.weight", b.Attn.Out.B: "attn.c_proj.bias",
			b.LN2.Gain: "ln_2.weight", b.LN2.Bias: "ln_2.bias",
			b.Fc1.W: "mlp.c_fc.weight", b.Fc1.B: "mlp.c_fc.bias",
			b.Fc2.W: "mlp.c_proj.weight", b.Fc2.B: "mlp.c_proj.bias",
		} {
			names[p] = fmt.Sprintf("h.%d.%s", l, name)
		}
	}
	return names
}

// f32 returns a tensor of F32 named name, of the shape and the numbers given.
func f32(name string, shape []int, xs []float32) safetest.Tensor {
	data := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(x))
	}
	return safetest.Tensor{Name: name, DType: "F32", Shape: slices.Clone(shape), Data: data}
}

// gpt2Tensors returns the tensors of m as GPT-2's file holds them, sorted by
// name, an order unlike the model's: each parameter under its name
// (fileNames), wte with our row b at its row π(b), and each block's causal
// mask.
func gpt2Tensors(m *gpt.Model) []safetest.Tensor {
	c := m.Config
	var ts []safetest.Tensor
	for p, name := range fileNames(m) {
		w := p.W.Data
		if p == m.Tok.Table {
			w = slices.Clone(w)
			for b, id := range tokenizer.GPT2ByteIDs() {
				copy(w[id*c.D:(id+1)*c.D], p.W.Data[b*c.D:(b+1)*c.D])
			}
		}
		ts = append(ts, f32(name, p.W.Shape, w))
	}
	for l := range c.L {
		mask := make([]float32, c.T*c.T)
		for i := range c.T {
			for j := range i + 1 {
				mask[i*c.T+j] = 1
			}
		}
		ts = append(ts, f32(fmt.Sprintf("h.%d.attn.bias", l), []int{1, 1, c.T, c.T}, mask))
	}
	slices.SortFunc(ts, func(a, b safetest.Tensor) int { return strings.Compare(a.Name, b.Name) })
	return ts
}

// configKeys returns the keys of config.json for the shape c: GPT-2's file,
// with c's numbers in place of its own (TestGPT2Config holds that at GPT-2's
// shape they are the file's).
func configKeys(c gpt.Config) map[string]any {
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

// tokenizerFiles returns vocab.json and merges.txt of a tokenizer of v ids:
// v − 257 merges, merge k joining "a" k + 1 times and "a", and <|endoftext|>
// last. The bytes are spelled as bytes_to_unicode spells them, read off π: a
// byte whose id is below 188 spells itself, and the others are U+0100 + n in
// the order of their ids (derivation 2 of tasks/10-gpt2.md).
func tokenizerFiles(v int) (vocab, merges []byte) {
	ids := map[string]int{}
	for b, id := range tokenizer.GPT2ByteIDs() {
		r := rune(b)
		if id >= 188 {
			r = rune(0x100 + id - 188)
		}
		ids[string(r)] = id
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
		panic(err)
	}
	return vocab, m
}

// files are GPT-2's four files, as a test writes them.
type files struct {
	tensors       []safetest.Tensor
	config        map[string]any
	vocab, merges []byte
}

// gpt2Files returns m as GPT-2's files: its tensors (gpt2Tensors), the
// config.json of its shape (configKeys) and a tokenizer of its V ids
// (tokenizerFiles).
func gpt2Files(m *gpt.Model) files {
	vocab, merges := tokenizerFiles(m.Config.V)
	return files{gpt2Tensors(m), configKeys(m.Config), vocab, merges}
}

// path returns the path in dir of the file of fetch's source name.
func path(dir, name string) string {
	src, _ := fetch.Lookup(name)
	return filepath.Join(dir, src.File)
}

// write writes f into a new directory, each file under the name of its source
// in fetch's registry, unpadded with GPT-2's metadata, and returns the
// directory.
func (f files) write(t *testing.T) string {
	t.Helper()
	config, err := json.Marshal(f.config)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for name, data := range map[string][]byte{
		"gpt2":        safetest.Encode(f.tensors, map[string]string{"format": "pt"}, 0),
		"gpt2-config": config,
		"gpt2-vocab":  f.vocab,
		"gpt2-merges": f.merges,
	} {
		if err := os.WriteFile(path(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// TestNames: one name per parameter, the name of derivation 3's table at the
// parameter's place in Params, at L = 1 to 3.
func TestNames(t *testing.T) {
	for l := 1; l <= 3; l++ {
		c := small
		c.L = l
		m := gpt.New(c, tensor.NewRNG(1))
		names, params, want := Names(c), m.Params(), fileNames(m)
		if len(names) != 2+12*l+2 || len(names) != len(params) {
			t.Fatalf("L = %d: %d names for %d parameters, want 2 + 12L + 2 = %d", l, len(names), len(params), 2+12*l+2)
		}
		for i, p := range params {
			if names[i] != want[p] {
				t.Errorf("L = %d: name %d is %q, want %q", l, i, names[i], want[p])
			}
		}
	}
}

// TestLoad: a random small GPT written as GPT-2's files loads back with every
// parameter's bits, so its logits on a batch of windows are the source
// model's to the bit; its tokenizer is the files'; and no file is left open.
func TestLoad(t *testing.T) {
	src := randomModel(small, 1)
	dir := gpt2Files(src).write(t)
	files := testutil.OpenFiles()
	m, tok, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("%d files open after Load, %d before", n, files)
	}
	if m.Config != small {
		t.Errorf("Config = %+v, want %+v", m.Config, small)
	}
	names, want := Names(small), src.Params()
	for i, p := range m.Params() {
		if !testutil.SameBits(p.W.Data, want[i].W.Data) {
			t.Errorf("%s holds other numbers than the source model's", names[i])
		}
	}
	ids := testutil.RandomText(tensor.NewRNG(2), 3*small.T, small.V)
	logits := slices.Clone(src.Forward(ids, small.T).Data)
	if !testutil.SameBits(m.Forward(ids, small.T).Data, logits) {
		t.Error("the logits of 3 windows differ from the source model's")
	}

	eot, _ := tok.Special(tokenizer.EndOfText)
	enc, err := tok.Encode("aaa b")
	if tok.Size() != small.V || eot != small.V-1 || err != nil || !slices.Equal(enc, []int{257, ' ', 'b'}) {
		t.Errorf("tokenizer: Size() = %d, <|endoftext|> = %d, Encode(\"aaa b\") = %v, %v; want %d, %d, [257 32 98]",
			tok.Size(), eot, enc, err, small.V, small.V-1)
	}
}

// counter is an io.ReaderAt that counts its reads by their offset and length.
type counter struct {
	r     *bytes.Reader
	reads map[[2]int64]int
}

func (c *counter) ReadAt(p []byte, off int64) (int, error) {
	c.reads[[2]int64{off, int64(len(p))}]++
	return c.r.ReadAt(p, off)
}

// TestReadWeightsOnce: ReadWeights reads each tensor of the file once, its
// bytes and nothing else, masks included.
func TestReadWeightsOnce(t *testing.T) {
	data := safetest.Encode(gpt2Tensors(randomModel(small, 1)), nil, 0)
	c := &counter{r: bytes.NewReader(data), reads: map[[2]int64]int{}}
	f, err := safetensors.Read(c, int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	clear(c.reads)
	if err := ReadWeights(f, gpt.New(small, tensor.NewRNG(2))); err != nil {
		t.Fatal(err)
	}
	base := 8 + int64(binary.LittleEndian.Uint64(data))
	want := map[[2]int64]int{}
	for _, x := range f.Tensors {
		want[[2]int64{base + x.Begin, x.End - x.Begin}] = 1
	}
	if len(want) != 4+12*small.L+small.L || !maps.Equal(c.reads, want) {
		t.Errorf("reads by offset and length: %v, want each of the %d tensors once: %v", c.reads, len(f.Tensors), want)
	}
}

// edit returns a function that edits the tensor of a file named name.
func edit(name string, f func(*safetest.Tensor)) func([]safetest.Tensor) []safetest.Tensor {
	return func(ts []safetest.Tensor) []safetest.Tensor {
		f(&ts[slices.IndexFunc(ts, func(x safetest.Tensor) bool { return x.Name == name })])
		return ts
	}
}

// without returns a function that drops the tensor of a file named name.
func without(name string) func([]safetest.Tensor) []safetest.Tensor {
	return func(ts []safetest.Tensor) []safetest.Tensor {
		return slices.DeleteFunc(ts, func(x safetest.Tensor) bool { return x.Name == name })
	}
}

// with returns a function that adds x to a file.
func with(x safetest.Tensor) func([]safetest.Tensor) []safetest.Tensor {
	return func(ts []safetest.Tensor) []safetest.Tensor { return append(ts, x) }
}

// entry returns a function that sets entry (i, j) of a mask of small to v.
func entry(name string, i, j int, v float32) func([]safetest.Tensor) []safetest.Tensor {
	return edit(name, func(x *safetest.Tensor) {
		binary.LittleEndian.PutUint32(x.Data[4*(i*small.T+j):], math.Float32bits(v))
	})
}

// TestReadWeightsErrors: each file of step 4's list is refused with an error
// that names its tensor.
func TestReadWeightsErrors(t *testing.T) {
	d, n := small.D, small.T
	for _, tt := range []struct {
		name string
		edit func([]safetest.Tensor) []safetest.Tensor
		want string
	}{
		{"no wte", without("wte.weight"), "no wte.weight"},
		{"no bias of Fc₁", without("h.1.mlp.c_fc.bias"), "no h.1.mlp.c_fc.bias"},
		{"no LN_f bias", without("ln_f.bias"), "no ln_f.bias"},
		{"no mask", without("h.1.attn.bias"), "no h.1.attn.bias"},
		{"an untied head", with(f32("lm_head.weight", []int{small.V, d}, make([]float32, small.V*d))),
			"lm_head.weight is neither a parameter nor a mask of a model at L = 2"},
		{"an older conversion's masked_bias", with(f32("h.0.attn.masked_bias", nil, []float32{-1e4})),
			"h.0.attn.masked_bias is neither"},
		{"an older conversion's prefix", edit("wte.weight", func(x *safetest.Tensor) { x.Name = "transformer.wte.weight" }),
			"transformer.wte.weight is neither"},
		{"a third block", with(f32("h.2.ln_1.weight", []int{d}, make([]float32, d))), "h.2.ln_1.weight is neither"},
		{"c_attn as torch's Linear stores it", edit("h.0.attn.c_attn.weight", func(x *safetest.Tensor) { x.Shape = []int{3 * d, d} }),
			"h.0.attn.c_attn.weight has the shape [96 32], want [32 96]"},
		{"a bias as a row", edit("h.1.attn.c_proj.bias", func(x *safetest.Tensor) { x.Shape = []int{1, d} }),
			"h.1.attn.c_proj.bias has the shape [1 32], want [32]"},
		{"a mask of T×T", edit("h.0.attn.bias", func(x *safetest.Tensor) { x.Shape = []int{n, n} }),
			"h.0.attn.bias has the shape [16 16], want [1 1 16 16]"},
		{"a parameter of F16", edit("ln_f.weight", func(x *safetest.Tensor) { x.DType, x.Data = "F16", x.Data[:2*d] }),
			`"ln_f.weight" is F16, not F32`},
		{"a mask of F16", edit("h.1.attn.bias", func(x *safetest.Tensor) { x.DType, x.Data = "F16", x.Data[:2*n*n] }),
			`"h.1.attn.bias" is F16, not F32`},
		{"a mask that sees the next id", entry("h.0.attn.bias", 3, 4, 1), "h.0.attn.bias[0, 0, 3, 4] = 1, want 0: not the causal mask"},
		{"a mask that hides an earlier id", entry("h.1.attn.bias", 5, 2, 0), "h.1.attn.bias[0, 0, 5, 2] = 0, want 1"},
		{"a mask that hides the first id itself", entry("h.0.attn.bias", 0, 0, 0), "h.0.attn.bias[0, 0, 0, 0] = 0, want 1"},
		{"a mask that hides the last id itself", entry("h.1.attn.bias", n-1, n-1, 0), "h.1.attn.bias[0, 0, 15, 15] = 0, want 1"},
		{"a mask with a NaN", entry("h.0.attn.bias", 7, 9, float32(math.NaN())), "h.0.attn.bias[0, 0, 7, 9] = NaN, want 0"},
	} {
		data := safetest.Encode(tt.edit(gpt2Tensors(randomModel(small, 1))), nil, 0)
		f, err := safetensors.Read(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		err = ReadWeights(f, gpt.New(small, tensor.NewRNG(2)))
		if err == nil || !strings.HasPrefix(err.Error(), "gpt2: ReadWeights: ") || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: ReadWeights = %v, want an error with %q", tt.name, err, tt.want)
		}
	}
}

// TestReadWeightsPanics: a model that no Config of ReadConfig gives, untied or
// with V < 256, is a programmer's error. V = 256 is not, and is refused by
// the shape of wte.
func TestReadWeightsPanics(t *testing.T) {
	data := safetest.Encode(gpt2Tensors(randomModel(small, 1)), nil, 0)
	f, err := safetensors.Read(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	untied, bytesOnly, fewer := small, small, small
	untied.Untied = true
	bytesOnly.V, fewer.V = 256, 255
	for _, c := range []gpt.Config{untied, fewer} {
		m := gpt.New(c, tensor.NewRNG(1))
		testutil.MustPanicWith(t, fmt.Sprintf("ReadWeights of %+v", c), "gpt2: ReadWeights: a model of", func() { _ = ReadWeights(f, m) })
	}
	err = ReadWeights(f, gpt.New(bytesOnly, tensor.NewRNG(1)))
	if err == nil || !strings.Contains(err.Error(), "wte.weight has the shape [300 32], want [256 32]") {
		t.Errorf("ReadWeights of V = 256 = %v, want the shape of wte refused", err)
	}
}

// configWith returns config.json of small, after edit.
func configWith(edit func(map[string]any)) string {
	keys := configKeys(small)
	edit(keys)
	b, err := json.Marshal(keys)
	if err != nil {
		panic(err)
	}
	return string(b)
}

// TestReadConfig: config.json of small as GPT-2's file writes it, and with the
// changes that keep the forward pass: the keys of derivation 4 at their
// defaults, n_inner at 4d, the keys of training changed or gone, a key given
// twice with the right value last, and no merges at all.
func TestReadConfig(t *testing.T) {
	gpt2Keys := configWith(func(map[string]any) {})
	noMerges := small
	noMerges.V = 257
	for _, tt := range []struct {
		name, config string
		want         gpt.Config
	}{
		{"GPT-2's keys", gpt2Keys, small},
		{"the keys of derivation 4 at their defaults", configWith(func(k map[string]any) {
			k["scale_attn_weights"], k["scale_attn_by_inverse_layer_idx"] = true, false
			k["reorder_and_upcast_attn"], k["tie_word_embeddings"] = false, true
			k["add_cross_attention"], k["n_inner"] = false, nil
		}), small},
		{"n_inner at 4d", configWith(func(k map[string]any) { k["n_inner"] = 4 * small.D }), small},
		{"the keys of training changed or gone", configWith(func(k map[string]any) {
			k["attn_pdrop"], k["resid_pdrop"], k["bos_token_id"] = 0.5, "x", nil
			delete(k, "summary_type")
			delete(k, "architectures")
		}), small},
		{"n_head given twice, the right value last", `{"n_head": 5, ` + gpt2Keys[1:], small},
		{"no merges", configWith(func(k map[string]any) { k["vocab_size"], k["eos_token_id"] = 257, 256 }), noMerges},
	} {
		c, err := ReadConfig(strings.NewReader(tt.config))
		if err != nil || c != tt.want {
			t.Errorf("%s: ReadConfig = %+v, %v; want %+v", tt.name, c, err, tt.want)
		}
	}
}

// TestReadConfigErrors: each key of derivation 4 changed, each required key
// missing, values of other types, and shapes our model cannot take, each
// refused with an error that names its key.
func TestReadConfigErrors(t *testing.T) {
	set := func(key string, v any) string { return configWith(func(k map[string]any) { k[key] = v }) }
	del := func(key string) string { return configWith(func(k map[string]any) { delete(k, key) }) }
	for _, tt := range []struct{ config, want string }{
		{"", "unexpected end of JSON input"},
		{"[]", "cannot unmarshal array"},
		{"null", "no vocab_size"},
		{del("vocab_size"), "no vocab_size"},
		{del("n_positions"), "no n_positions"},
		{del("n_embd"), "no n_embd"},
		{del("n_head"), "no n_head"},
		{del("n_layer"), "no n_layer"},
		{del("model_type"), `no model_type, want "gpt2"`},
		{del("activation_function"), `no activation_function, want "gelu_new"`},
		{del("layer_norm_epsilon"), "no layer_norm_epsilon, want 1e-05"},
		{del("n_ctx"), "no n_ctx, want 16"},
		{del("eos_token_id"), "no eos_token_id, want 299"},
		{set("model_type", "gpt_neo"), `model_type = "gpt_neo", want "gpt2"`},
		{set("activation_function", "gelu"), `activation_function = "gelu", want "gelu_new"`},
		{set("layer_norm_epsilon", 1e-6), "layer_norm_epsilon = 0.000001, want 1e-05"},
		{set("n_ctx", 8), "n_ctx = 8, want 16"},
		{set("eos_token_id", 50_256), "eos_token_id = 50256, want 299"},
		{set("scale_attn_weights", false), "scale_attn_weights = false, want true"},
		{set("scale_attn_by_inverse_layer_idx", true), "scale_attn_by_inverse_layer_idx = true, want false"},
		{set("reorder_and_upcast_attn", true), "reorder_and_upcast_attn = true, want false"},
		{set("tie_word_embeddings", false), "tie_word_embeddings = false, want true"},
		{set("add_cross_attention", true), "add_cross_attention = true, want false"},
		{set("n_inner", 64), "n_inner = 64, want 128"},
		{set("vocab_size", "300"), `vocab_size = "300", of a type other than int`},
		{set("n_embd", 32.5), "n_embd = 32.5, of a type other than int"},
		{set("n_head", nil), "n_head = null, of a type other than int"},
		{set("model_type", nil), "model_type = null, of a type other than string"},
		{set("layer_norm_epsilon", "1e-05"), `layer_norm_epsilon = "1e-05", of a type other than float64`},
		{set("scale_attn_weights", nil), "scale_attn_weights = null, of a type other than bool"},
		{set("tie_word_embeddings", 1), "tie_word_embeddings = 1, of a type other than bool"},
		{set("n_inner", "128"), `n_inner = "128", of a type other than int`},
		{set("n_head", 5), "n_head and n_layer: heads = 5, want a divisor of emb = 32"},
		{set("n_layer", 0), "layers = 0"},
		{set("n_embd", 0), "emb = 0"},
		{set("vocab_size", 70_000), "V = 70000, want at most 65536"},
		{configWith(func(k map[string]any) { k["vocab_size"], k["eos_token_id"] = 256, 255 }),
			"vocab_size = 256, want at least 257: the 256 bytes and <|endoftext|>"},
	} {
		_, err := ReadConfig(strings.NewReader(tt.config))
		if err == nil || !strings.HasPrefix(err.Error(), "gpt2: ReadConfig: ") || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("ReadConfig(%.60s…) = %v, want an error with %q", tt.config, err, tt.want)
		}
	}
	boom := errors.New("boom")
	if _, err := ReadConfig(iotest.ErrReader(boom)); !errors.Is(err, boom) {
		t.Errorf("ReadConfig of a failing reader = %v, want %v", err, boom)
	}
}

// TestLoadErrors: a missing file, and a file that its reader refuses, with the
// reader's error; a tokenizer of another size than vocab_size. Every file that
// Load opened is closed, the error's too.
func TestLoadErrors(t *testing.T) {
	m := randomModel(small, 1)
	for _, name := range []string{"gpt2-config", "gpt2-vocab", "gpt2-merges", "gpt2"} {
		dir := gpt2Files(m).write(t)
		if err := os.Remove(path(dir, name)); err != nil {
			t.Fatal(err)
		}
		files := testutil.OpenFiles()
		got, tok, err := Load(dir)
		if got != nil || tok != nil || !errors.Is(err, fs.ErrNotExist) || !strings.Contains(fmt.Sprint(err), path(dir, name)) {
			t.Errorf("Load without %s = %v, %v, %v; want nil, nil and the error of opening it", name, got, tok, err)
		}
		if n := testutil.OpenFiles(); n != files {
			t.Errorf("Load without %s: %d files open after, %d before", name, n, files)
		}
	}
	for _, tt := range []struct {
		name string
		edit func(*files)
		want string
	}{
		{"config.json refused", func(f *files) { f.config["n_ctx"] = 8 }, "gpt2: ReadConfig: n_ctx = 8"},
		{"merges.txt refused", func(f *files) { f.merges = nil }, "tokenizer: ReadGPT2: merges.txt"},
		{"a tokenizer of V − 1 ids", func(f *files) { f.vocab, f.merges = tokenizerFiles(small.V - 1) },
			"gpt2: Load: a tokenizer of 299 ids, and vocab_size = 300"},
		{"weights safetensors refuses", func(f *files) { f.tensors[0].DType = "F31" }, "safetensors: "},
		{"weights of more blocks than config.json's", func(f *files) { f.config["n_layer"] = 1 },
			"gpt2: ReadWeights: h.1.attn.bias is neither a parameter nor a mask of a model at L = 1"},
	} {
		f := gpt2Files(m)
		tt.edit(&f)
		dir := f.write(t)
		files := testutil.OpenFiles()
		got, tok, err := Load(dir)
		if got != nil || tok != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Load = %v, %v, %v; want nil, nil and an error with %q", tt.name, got, tok, err, tt.want)
		}
		if n := testutil.OpenFiles(); n != files {
			t.Errorf("%s: %d files open after Load, %d before", tt.name, n, files)
		}
	}
}
