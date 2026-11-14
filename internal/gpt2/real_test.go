package gpt2

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"reflect"
	"sync"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/gpt"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// gpt2Shape is the shape of GPT-2 (124M), as ReadConfig reads it.
var gpt2Shape = gpt.Config{V: 50_257, T: 1024, D: 768, Heads: 12, L: 12}

// loaded is GPT-2 as Load reads it from DataDir, once for the package, since
// it takes about 3 s and 1.7 GB (D7 and step 4 of tasks/10-gpt2.md).
var loaded struct {
	once sync.Once
	m    *gpt.Model
	tok  *tokenizer.BPE
	err  error
	took time.Duration
}

// realGPT2 returns GPT-2 loaded from DataDir, or skips t without its files.
// The model is shared by the package's tests, which must not run in parallel.
func realGPT2(t *testing.T) (*gpt.Model, *tokenizer.BPE) {
	t.Helper()
	loaded.once.Do(func() {
		start := time.Now()
		loaded.m, loaded.tok, loaded.err = Load(testutil.DataDir)
		loaded.took = time.Since(start)
	})
	if errors.Is(loaded.err, fs.ErrNotExist) {
		t.Skipf("%v (run go run ./cmd/fetch gpt2 gpt2-vocab gpt2-merges gpt2-config)", loaded.err)
	}
	if loaded.err != nil {
		t.Fatal(loaded.err)
	}
	return loaded.m, loaded.tok
}

// TestGPT2Config: GPT-2's config.json reads as its shape, and holds exactly
// the keys and values that configKeys writes for the tests at that shape.
// Skips without the file.
func TestGPT2Config(t *testing.T) {
	b, err := os.ReadFile(path(testutil.DataDir, "gpt2-config"))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v (run go run ./cmd/fetch gpt2-config)", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if c, err := ReadConfig(bytes.NewReader(b)); err != nil || c != gpt2Shape {
		t.Errorf("ReadConfig = %+v, %v; want %+v", c, err, gpt2Shape)
	}
	keys, err := json.Marshal(configKeys(gpt2Shape))
	if err != nil {
		t.Fatal(err)
	}
	var got, want map[string]any
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(keys, &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("config.json holds %v,\nconfigKeys %v", got, want)
	}
}

// TestGPT2Load: Load builds GPT-2 of 124,439,808 parameters (derivation 3 of
// tasks/10-gpt2.md) and its tokenizer of 50,257 ids, <|endoftext|> at 50,256.
// Skips without the files.
func TestGPT2Load(t *testing.T) {
	m, tok := realGPT2(t)
	t.Logf("Load took %v", loaded.took.Round(time.Millisecond))
	if m.Config != gpt2Shape || m.NumParams() != 124_439_808 {
		t.Errorf("Config = %+v with %d parameters, want %+v with 124,439,808", m.Config, m.NumParams(), gpt2Shape)
	}
	if eot, _ := tok.Special(tokenizer.EndOfText); tok.Size() != 50_257 || eot != 50_256 {
		t.Errorf("the tokenizer has %d ids, <|endoftext|> at %d; want 50,257 and 50,256", tok.Size(), eot)
	}
}

// The prompt and the greedy text of Hugging Face's post "How to generate text"
// (D1 of tasks/10-gpt2.md): the prompt, then 40 ids decoded.
const (
	postPrompt = "I enjoy walking with my cute dog"
	postText   = postPrompt + ", but I'm not sure if I'll ever be able to walk with my dog." +
		" I'm not sure if I'll ever be able to walk with my dog.\n\nI'm not sure"
)

// TestGPT2Greedy: greedy decoding of the post's prompt gives the post's text,
// byte for byte, through Generate and through Sample (D7 (1)): the order of
// the logits at 40 positions. Skips without the files.
func TestGPT2Greedy(t *testing.T) {
	m, tok := realGPT2(t)
	ids, err := tok.Encode(postPrompt)
	if err != nil {
		t.Fatal(err)
	}
	prompt, greedy := dataset.Uint16s(ids), &nn.Sampler{Temp: 0, TopP: 1}
	start := time.Now()
	generated := nn.Take(m.Generate(tensor.NewRNG(1), prompt, greedy), 40)
	cached := time.Since(start)
	start = time.Now()
	sampled := m.Sample(tensor.NewRNG(1), prompt, 40, greedy)
	t.Logf("40 ids: %v by Generate, %v by Sample", cached.Round(time.Millisecond), time.Since(start).Round(time.Millisecond))
	for _, s := range []struct {
		by  string
		ids []uint16
	}{{"Generate", generated}, {"Sample", sampled}} {
		text, err := tok.Decode(append(ids[:len(ids):len(ids)], dataset.Ints(s.ids)...))
		if err != nil || text != postText {
			t.Errorf("by %s: %q, %v;\nwant %q", s.by, text, err, postText)
		}
	}
}
