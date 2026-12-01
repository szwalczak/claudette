// Package gpt2 loads GPT-2 (124M), the model that OpenAI trained, into our GPT,
// so that its outputs can be checked against those that others have published
// (tasks/10-gpt2.md). It joins three readers, so that none of them knows
// GPT-2's files: ReadConfig checks config.json against what gpt.Model computes,
// ReadWeights fills a gpt.Model from the safetensors file of the weights, and
// tokenizer.ReadGPT2 reads vocab.json and merges.txt into a tokenizer.BPE. Load
// does all of it from the files that cmd/fetch downloads into data/, by the
// names of internal/fetch's registry (D2 and D5), and LoadTokenizer reads the
// tokenizer alone, with which cmd/tokenize -gpt2 encodes our corpora (D11).
//
// Loading is naming (derivation 3): each tensor of the file fills one parameter
// as it is stored, since GPT-2's Conv1D keeps W as in×out, as nn.Linear does.
// The one change on the way is a permutation of the 256 rows of the bytes in
// wte, since our BPE numbers the bytes by their values and GPT-2 in another
// order (derivation 2).
//
// LAMBADA, in lambada.go, scores a model as lm-eval's task lambada_openai does
// (D9): ReadLAMBADA splits and encodes the passages, ScoreLAMBADA scores them
// in batches padded on the right, which change no bit (derivation 5), and
// Metrics gives the accuracy and the perplexity (derivation 6). ScoreLAMBADA
// takes any Scorer, the GPU's model too, and gives each passage's margin
// (phase 10b, tasks/10b-gpu.md).
//
// Its tests weigh phase 12's fine-tune against GPT-2 (tasks/12-finetune.md):
// GPT-2 on val's replies, in a plain template and grown in the chat template
// (chat_experiments_test.go, step 8), and the final model's replies, its
// sampler, its stops, its replies graded blind and what it forgot
// (final_experiments_test.go, step 10).
package gpt2

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/safetensors"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
)

// blockNames are the names of a block's parameters in GPT-2's file, after
// "h.ℓ.", in the order of gpt.Block.Params: LN₁, Attn's Proj (c_attn) and Out
// (c_proj), LN₂, Fc₁ (c_fc) and Fc₂ (c_proj), each weight before its bias.
var blockNames = []string{
	"ln_1.weight", "ln_1.bias",
	"attn.c_attn.weight", "attn.c_attn.bias",
	"attn.c_proj.weight", "attn.c_proj.bias",
	"ln_2.weight", "ln_2.bias",
	"mlp.c_fc.weight", "mlp.c_fc.bias",
	"mlp.c_proj.weight", "mlp.c_proj.bias",
}

// Names returns the names of the tensors of GPT-2's file that hold the
// parameters of a model of the shape c, in the order of gpt.Model.Params
// (derivation 3 of tasks/10-gpt2.md): wte.weight (C, and the tied head),
// wpe.weight (P), each block ℓ's twelve under "h.ℓ." (blockNames), and
// ln_f.weight and ln_f.bias (LN_f). That is 2 + 12L + 2 names. Only c.L
// matters: GPT-2's head is wte, so an untied model has no name for its own.
func Names(c gpt.Config) []string {
	names := []string{"wte.weight", "wpe.weight"}
	for l := range c.L {
		for _, n := range blockNames {
			names = append(names, fmt.Sprintf("h.%d.%s", l, n))
		}
	}
	return append(names, "ln_f.weight", "ln_f.bias")
}

// maskName returns the name of block ℓ's mask in GPT-2's file.
func maskName(l int) string { return fmt.Sprintf("h.%d.attn.bias", l) }

// ReadConfig reads GPT-2's config.json: the shape of the model, and the keys
// that change its forward pass, each checked against what gpt.Model computes
// (D5 and derivation 4 of tasks/10-gpt2.md). The shapes of the tensors fix V,
// T, d and L, but not the heads, the ε of LayerNorm, the form of GELU, the
// scale of the scores or the tied head.
//
// Contract:
//   - returns Config{V: vocab_size, T: n_positions, D: n_embd, Heads: n_head,
//     L: n_layer}, tied, with Dropout and Std 0: a model loaded here only
//     evaluates, and its weights come from the file
//   - required, with these values: model_type "gpt2"; activation_function
//     "gelu_new", the tanh form that nn.GELU computes; layer_norm_epsilon
//     nn.NormEps; n_ctx = n_positions; and eos_token_id V − 1, the id that
//     tokenizer.ReadGPT2 gives <|endoftext|>, 50,256 in GPT-2's file
//   - checked where present, with their defaults, since GPT-2's file states
//     none of them: scale_attn_weights true, scale_attn_by_inverse_layer_idx
//     false, reorder_and_upcast_attn false, tie_word_embeddings true,
//     add_cross_attention false, and n_inner null or 4·n_embd
//   - every other key is ignored: the dropouts and the summary_* of a
//     classification head are training's, and the rest (architectures,
//     bos_token_id, …) do not change the forward pass
//   - a key given twice counts with its last value, as Python's json.load
//     reads it
//
// Errors: the reader's; a file that is not JSON, or not an object; and, each
// naming its key, a required key missing; a value null, of another JSON type,
// a number that is not an integer where one is read, or other than the value
// above; a shape that gpt.Config.Check refuses, or vocab_size < 257, the 256
// bytes and <|endoftext|>.
func ReadConfig(r io.Reader) (gpt.Config, error) {
	c, err := readConfig(r)
	if err != nil {
		return gpt.Config{}, fmt.Errorf("gpt2: ReadConfig: %w", err)
	}
	return c, nil
}

// readConfig is ReadConfig, with errors that do not yet name the function.
func readConfig(r io.Reader) (gpt.Config, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return gpt.Config{}, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return gpt.Config{}, err
	}
	var c gpt.Config
	for _, s := range []struct {
		key string
		dst *int
	}{{"vocab_size", &c.V}, {"n_positions", &c.T}, {"n_embd", &c.D}, {"n_head", &c.Heads}, {"n_layer", &c.L}} {
		v, ok, err := value[int](raw, s.key)
		if err != nil {
			return gpt.Config{}, err
		}
		if !ok {
			return gpt.Config{}, fmt.Errorf("no %s", s.key)
		}
		*s.dst = v
	}
	if err := c.Check(); err != nil {
		return gpt.Config{}, fmt.Errorf("vocab_size, n_positions, n_embd, n_head and n_layer: %w", err)
	}
	if c.V < 257 {
		return gpt.Config{}, fmt.Errorf("vocab_size = %d, want at least 257: the 256 bytes and %s", c.V, tokenizer.EndOfText)
	}
	const required, optional = true, false
	checks := []error{
		is(raw, "model_type", "gpt2", required),
		is(raw, "activation_function", "gelu_new", required),
		is(raw, "layer_norm_epsilon", nn.NormEps, required),
		is(raw, "n_ctx", c.T, required),
		is(raw, "eos_token_id", c.V-1, required),
		is(raw, "scale_attn_weights", true, optional),
		is(raw, "scale_attn_by_inverse_layer_idx", false, optional),
		is(raw, "reorder_and_upcast_attn", false, optional),
		is(raw, "tie_word_embeddings", true, optional),
		is(raw, "add_cross_attention", false, optional),
	}
	if b := raw["n_inner"]; b != nil && string(b) != "null" {
		checks = append(checks, is(raw, "n_inner", 4*c.D, optional))
	}
	for _, err := range checks {
		if err != nil {
			return gpt.Config{}, err
		}
	}
	return c, nil
}

// value returns the value of key in raw decoded as a T, and whether key is
// there. A null, or a value that does not decode into a T, is an error.
func value[T any](raw map[string]json.RawMessage, key string) (v T, ok bool, err error) {
	b, ok := raw[key]
	if !ok {
		return v, false, nil
	}
	var p *T
	if err := json.Unmarshal(b, &p); err != nil || p == nil {
		return v, true, fmt.Errorf("%s = %s, of a type other than %T", key, b, v)
	}
	return *p, true, nil
}

// is returns an error unless the value of key in raw is want, or key is
// absent and not required.
func is[T comparable](raw map[string]json.RawMessage, key string, want T, required bool) error {
	got, ok, err := value[T](raw, key)
	switch {
	case err != nil:
		return err
	case !ok && required:
		return fmt.Errorf("no %s, want %#v", key, want)
	case ok && got != want:
		return fmt.Errorf("%s = %s, want %#v", key, raw[key], want)
	}
	return nil
}

// ReadWeights fills every parameter of m from f, GPT-2's file of weights, and
// checks its masks (D5 and derivation 3 of tasks/10-gpt2.md).
//
// Contract:
//   - the tensor of each name of Names(m.Config) fills the parameter at its
//     place in m.Params, as it is stored: it has exactly the parameter's shape,
//     since Conv1D's W is in×out, as nn.Linear's is
//   - wte.weight is the one exception: our row b is its row π(b), for the 256
//     bytes (tokenizer.GPT2ByteIDs, derivation 2); the rows from 256 on are as
//     stored. The tied head is the same table, so it follows
//   - each block ℓ's h.ℓ.attn.bias, of shape [1, 1, T, T], is the causal mask:
//     1 on and below the diagonal and 0 above, the softmax over the prefix that
//     nn.Attention computes. So the file confirms our mask
//   - reads each tensor of f once, in the order of its data, through
//     safetensors' Float32s: the memory of one tensor and of one mask at a time
//
// Errors, naming the tensor: one whose name is neither a parameter's nor a
// mask's, which includes the masked_bias and the "transformer." of older
// conversions; a parameter or a mask missing; a shape other than the
// parameter's or the mask's; a dtype other than F32, or a failed read; a mask
// with an entry other than the causal mask's. After an error, m holds some of
// the file's numbers, and is to be discarded.
//
// Panics if m is untied or V < 256, which no Config of ReadConfig gives: GPT-2's
// head is wte, and its first 256 rows are the bytes.
func ReadWeights(f *safetensors.File, m *gpt.Model) error {
	if c := m.Config; c.Untied || c.V < 256 {
		panic(fmt.Sprintf("gpt2: ReadWeights: a model of %+v, want a tied head and V ≥ 256", c))
	}
	if err := readWeights(f, m); err != nil {
		return fmt.Errorf("gpt2: ReadWeights: %w", err)
	}
	return nil
}

// readWeights is ReadWeights, with errors that do not yet name the function.
func readWeights(f *safetensors.File, m *gpt.Model) error {
	c := m.Config
	names := Names(c)
	dst := map[string]*nn.Param{} // the parameter of each name, nil for a mask
	for i, p := range m.Params() {
		dst[names[i]] = p
	}
	for l := range c.L {
		names = append(names, maskName(l))
		dst[maskName(l)] = nil
	}
	mask := make([]float32, c.T*c.T)
	for _, t := range f.Tensors {
		p, ok := dst[t.Name]
		if !ok {
			return fmt.Errorf("%s is neither a parameter nor a mask of a model at L = %d", t.Name, c.L)
		}
		delete(dst, t.Name)
		if p != nil {
			if err := read(f, t, p.W.Shape, p.W.Data); err != nil {
				return err
			}
		} else if err := readMask(f, t, mask, c.T); err != nil {
			return err
		}
	}
	for _, name := range names {
		if _, ok := dst[name]; ok {
			return fmt.Errorf("no %s", name)
		}
	}
	ourByteRows(m.Tok.Table.W)
	return nil
}

// read copies the numbers of t, a tensor of f, into dst, if t has the shape
// want.
func read(f *safetensors.File, t safetensors.Tensor, want []int, dst []float32) error {
	if !slices.Equal(t.Shape, want) {
		return fmt.Errorf("%s has the shape %v, want %v", t.Name, t.Shape, want)
	}
	return f.Float32s(t, dst)
}

// readMask reads t, a block's mask of shape [1, 1, n, n], into mask (n×n), and
// returns an error unless it is the causal mask: 1 on and below the diagonal,
// 0 above. n is the model's T.
func readMask(f *safetensors.File, t safetensors.Tensor, mask []float32, n int) error {
	if err := read(f, t, []int{1, 1, n, n}, mask); err != nil {
		return err
	}
	for i := range n {
		for j := range n {
			want := float32(0)
			if j <= i {
				want = 1
			}
			if got := mask[i*n+j]; got != want {
				return fmt.Errorf("%s[0, 0, %d, %d] = %v, want %v: not the causal mask", t.Name, i, j, got, want)
			}
		}
	}
	return nil
}

// ourByteRows puts the 256 rows of the bytes of w, GPT-2's wte as stored, in
// our order: our row b is its row π(b) (derivation 2 of tasks/10-gpt2.md). The
// rows from 256 on, the merges' and <|endoftext|>'s, are numbered alike.
func ourByteRows(w *tensor.Tensor) {
	d := w.Shape[1]
	stored := slices.Clone(w.Data[:256*d])
	for b, id := range tokenizer.GPT2ByteIDs() {
		copy(w.Data[b*d:(b+1)*d], stored[id*d:(id+1)*d])
	}
}

// sources are the names in fetch's registry of GPT-2's four files, in the
// order in which Load opens them: config.json, vocab.json, merges.txt and the
// weights.
var sources = []string{"gpt2-config", "gpt2-vocab", "gpt2-merges", "gpt2"}

// tokenizerSources are the names of the tokenizer's two files, which
// LoadTokenizer opens.
var tokenizerSources = []string{"gpt2-vocab", "gpt2-merges"}

// open opens the files of fetch's sources names in dir, all of them before any
// is read, and returns them by name, with a function that closes them all. On
// an error it has closed those it opened. The error is os's, which names the
// path, and for a missing file it adds the command of cmd/fetch that downloads
// names, as dataset's error of a missing corpus has one.
func open(dir string, names []string) (map[string]*os.File, func(), error) {
	files := map[string]*os.File{}
	closeAll := func() {
		for _, f := range files {
			f.Close()
		}
	}
	for _, name := range names {
		src, _ := fetch.Lookup(name) // fetch's TestGPT2Sources pins the names
		f, err := os.Open(filepath.Join(dir, src.File))
		if err != nil {
			closeAll()
			if errors.Is(err, fs.ErrNotExist) {
				err = fmt.Errorf("%w (run go run ./cmd/fetch %s)", err, strings.Join(names, " "))
			}
			return nil, nil, err
		}
		files[name] = f
	}
	return files, closeAll, nil
}

// Load reads GPT-2 from its four files in dir, as cmd/fetch downloads them
// (D2 of tasks/10-gpt2.md): config.json by ReadConfig, the tokenizer by
// tokenizer.ReadGPT2, and the weights into a model that gpt.New builds (D6)
// and ReadWeights fills.
//
// Contract:
//   - the files are those of fetch's sources gpt2-config, gpt2-vocab,
//     gpt2-merges and gpt2; all four are opened before any is read, and closed
//     before Load returns
//   - the model's Config is ReadConfig's, and every parameter is the file's:
//     nothing of what gpt.New drew is left
//   - the tokenizer has Config.V ids, <|endoftext|> the last
//   - the weights are read one tensor at a time, never the whole file
//
// Errors, with a nil model and tokenizer: a file that cannot be opened, with
// os's error, which names the path, and for a missing one the command that
// fetches the four (open); a file that its reader refuses, with that reader's
// error as it is, since each names its package and function; a tokenizer
// whose Size() is not vocab_size.
func Load(dir string) (*gpt.Model, *tokenizer.BPE, error) {
	files, closeAll, err := open(dir, sources)
	if err != nil {
		return nil, nil, err
	}
	defer closeAll()
	c, err := ReadConfig(files["gpt2-config"])
	if err != nil {
		return nil, nil, err
	}
	tok, err := tokenizer.ReadGPT2(files["gpt2-vocab"], files["gpt2-merges"])
	if err != nil {
		return nil, nil, err
	}
	if tok.Size() != c.V {
		return nil, nil, fmt.Errorf("gpt2: Load: a tokenizer of %d ids, and vocab_size = %d", tok.Size(), c.V)
	}
	weights := files["gpt2"]
	st, err := weights.Stat()
	if err != nil {
		return nil, nil, err
	}
	f, err := safetensors.Read(weights, st.Size())
	if err != nil {
		return nil, nil, err
	}
	m := gpt.New(c, tensor.NewRNG(1))
	if err := ReadWeights(f, m); err != nil {
		return nil, nil, err
	}
	return m, tok, nil
}

// LoadTokenizer reads GPT-2's tokenizer alone, from its vocab.json and
// merges.txt in dir, by tokenizer.ReadGPT2 as Load reads it, without the
// weights: the tokenizer with which cmd/tokenize -gpt2 encodes our corpora (D11
// of tasks/10-gpt2.md). Both files are opened before either is read, and closed
// before it returns.
//
// Errors, with a nil tokenizer: Load's for these two files, and for a missing
// one the command that fetches the two.
func LoadTokenizer(dir string) (*tokenizer.BPE, error) {
	files, closeAll, err := open(dir, tokenizerSources)
	if err != nil {
		return nil, err
	}
	defer closeAll()
	return tokenizer.ReadGPT2(files["gpt2-vocab"], files["gpt2-merges"])
}

// Prompt returns the ids that a sample of GPT-2 continues, tok being its
// tokenizer (D10 of tasks/10-gpt2.md): text as tok encodes it, with nothing in
// front, as the prompt of Hugging Face's post on generation has nothing; and
// for a text of no id, <|endoftext|> alone, the start of a document, from
// which GPT-2's unconditional samples are drawn. cmd/sample -gpt2 and the
// studio draw from these ids (step 10).
//
// Panics if tok has no <|endoftext|>, which every tokenizer that Load and
// LoadTokenizer read has.
func Prompt(tok *tokenizer.BPE, text string) []uint16 {
	ids, _ := tok.Encode(text) // a BPE encodes every string
	if len(ids) == 0 {
		eot, ok := tok.Special(tokenizer.EndOfText)
		if !ok {
			panic("gpt2: Prompt: a tokenizer without " + tokenizer.EndOfText)
		}
		ids = []int{eot}
	}
	return dataset.Uint16s(ids)
}
