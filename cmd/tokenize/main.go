// Command tokenize trains a byte-level BPE tokenizer on the train chunks of one
// or two corpora, reports what it learned, and can write the tokenizer's file
// and the tokens of each corpus (D14 of tasks/06-bpe.md).
//
// Usage:
//
//	go run ./cmd/tokenize [flags]
//
// The corpora (-corpus, a comma-separated list of shakespeare and pan-tadeusz)
// are read from -data, which cmd/fetch fills, cleaned and cut into phase 4's
// chunks of 1,000 characters (D12). A tokenizer of -vocab tokens, the 256 bytes
// and -vocab − 256 merges, is trained on the pieces of their train chunks (D4),
// which -split cuts: gpt2 is GPT-2's pre-tokenization, and none takes each chunk
// as one piece, so that merges cross spaces. With two corpora, -balance weighs
// each by the train bytes of the other, so that the two weigh the same (D15,
// derivation 7); the counts printed are then the weighted ones.
//
// The program trains afresh each time, since that takes tens of milliseconds.
// It prints the sizes of the corpora, the tokenizer and its training time, the
// count of the last merge, and the bytes per token on the train and val chunks
// of each corpus, each chunk encoded on its own. -show n prints the first n
// merges, each as its id, its bytes and its count; -text prints the tokens of a
// text, each as its id and its bytes. Bytes are Go-quoted, since a token can be
// half a character: half of ł is "\xc5".
//
// Without -out it writes nothing. With -out it writes, into that directory,
// which it creates if it has to, the tokenizer's file <name>.bpe (D11) and one
// token file <name>.<corpus>.tok per corpus (D13), which holds all its chunks.
// The name says what fixes the tokenizer: the corpora joined by +, then the
// size, then -balanced or -none when given. Each file is written beside its
// name and renamed to it (cli.ReplaceFile), so that a process which maps the old
// token file reads on (D5 of tasks/08-tinystories.md). A token file holds ids as
// uint16, so -out takes a -vocab of at most 65,536. For example:
//
//	go run ./cmd/tokenize -corpus shakespeare -vocab 1024 -out data/tokens
//	go run ./cmd/tokenize -corpus shakespeare,pan-tadeusz -balance -vocab 4096
//	go run ./cmd/tokenize -corpus pan-tadeusz -vocab 1024 -text 'Zażółć gęślą jaźń'
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/tokenizer"
)

// config holds the flag values.
type config struct {
	data    string // directory with the downloaded corpora
	corpus  string // comma-separated fetch source names
	balance bool   // weigh two corpora the same (D15)
	vocab   int    // the size V of the tokenizer
	split   string // tokenizer.SplitGPT2 or tokenizer.SplitNone
	out     string // directory for the files; "" for none
	show    int    // how many of the first merges to print
	text    string // a text to print the tokens of; "" for none
}

func main() {
	var cfg config
	flag.StringVar(&cfg.data, "data", "data", "directory with the corpora (go run ./cmd/fetch fills it)")
	flag.StringVar(&cfg.corpus, "corpus", "shakespeare", "comma-separated corpora: shakespeare, pan-tadeusz")
	flag.BoolVar(&cfg.balance, "balance", false, "with two corpora, weigh each by the train bytes of the other")
	flag.IntVar(&cfg.vocab, "vocab", 1024, "size V of the tokenizer: the 256 bytes and V − 256 merges")
	flag.StringVar(&cfg.split, "split", tokenizer.SplitGPT2, "pre-tokenization: gpt2 or none")
	flag.StringVar(&cfg.out, "out", "", "directory for the tokenizer's file and the token files; empty: write nothing")
	flag.IntVar(&cfg.show, "show", 0, "number of merges to print, from the first")
	flag.StringVar(&cfg.text, "text", "", "print the tokens of this text")
	flag.Parse()
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "tokenize:", err)
		os.Exit(2)
	}
}

// names returns the corpora that cfg names, in its order.
func names(cfg config) []string { return strings.Split(cfg.corpus, ",") }

// validate returns an error for flag values that cannot be run. A flag that
// could only be ignored is an error too, as in cmd/mlp.
func validate(cfg config) error {
	list := names(cfg)
	switch {
	case cfg.vocab < 256:
		return fmt.Errorf("vocab = %d, want at least the 256 bytes", cfg.vocab)
	case cfg.out != "" && cfg.vocab > dataset.MaxVocab:
		return fmt.Errorf("vocab = %d, but a token file holds at most %d ids", cfg.vocab, dataset.MaxVocab)
	case cfg.split != tokenizer.SplitGPT2 && cfg.split != tokenizer.SplitNone:
		return fmt.Errorf("unknown split %q: want %s or %s", cfg.split, tokenizer.SplitGPT2, tokenizer.SplitNone)
	case cfg.show < 0:
		return fmt.Errorf("show = %d, want ≥ 0", cfg.show)
	case len(slices.Compact(slices.Sorted(slices.Values(list)))) != len(list):
		return fmt.Errorf("corpus %q names a corpus twice", cfg.corpus)
	case cfg.balance && len(list) != 2:
		return fmt.Errorf("-balance weighs two corpora against each other, and %q names %d", cfg.corpus, len(list))
	}
	return nil
}

// fileName returns the name of cfg's files (D14): what fixes the tokenizer.
func fileName(cfg config) string {
	name := fmt.Sprintf("%s-%d", strings.Join(names(cfg), "+"), cfg.vocab)
	if cfg.balance {
		name += "-balanced"
	}
	if cfg.split == tokenizer.SplitNone {
		name += "-none"
	}
	return name
}

// corpus is a cleaned text cut into phase 4's chunks, with its parts, and, once
// encoded, its tokens.
type corpus struct {
	name       string
	segs       []string // the chunks
	train, val []int    // the indices of the train and val chunks
	bytes      int      // the bytes of the whole text
	ids        []int    // the tokens of all the chunks, each encoded on its own (D12)
	starts     []int    // the first token of each chunk
}

// load reads, cleans and cuts the corpus name in dir. A text too short for a val
// chunk is an error, since bytes per token on val would be 0/0.
func load(dir, name string) (*corpus, error) {
	text, err := dataset.Load(dir, name)
	if err != nil {
		return nil, err
	}
	segs := dataset.Segments(text, dataset.Chunk)
	train, val, _ := dataset.Parts(len(segs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	if len(val) == 0 {
		return nil, fmt.Errorf("%s has %d chunks of %d characters, too few for a val split: D1 of tasks/04-mlp.md puts a tenth of them there",
			name, len(segs), dataset.Chunk)
	}
	return &corpus{name: name, segs: segs, train: train, val: val, bytes: len(text)}, nil
}

// bytesOf returns the bytes of the chunks of part.
func (c *corpus) bytesOf(part []int) int {
	n := 0
	for _, k := range part {
		n += len(c.segs[k])
	}
	return n
}

// bytesPerToken returns the bytes per token on c's train and val chunks, from
// its tokens.
func (c *corpus) bytesPerToken() (train, val float64) {
	pos := dataset.SegmentSplit(c.starts, len(c.ids), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	return float64(c.bytesOf(c.train)) / float64(pos.Train.Len()), float64(c.bytesOf(c.val)) / float64(pos.Val.Len())
}

// words returns what a tokenizer trains on (D4): the pieces of the train chunks
// of each corpus. With balance, each of the two corpora counts as many times as
// the other has train bytes, so that both weigh the product of the two
// (derivation 7).
func words(cs []*corpus, split string, balance bool) *tokenizer.Words {
	w := tokenizer.NewWords(split)
	for i, c := range cs {
		weight := int64(1)
		if balance {
			weight = int64(cs[1-i].bytesOf(cs[1-i].train))
		}
		for _, k := range c.train {
			w.Add(c.segs[k], weight)
		}
	}
	return w
}

// run trains the tokenizer of cfg and writes the report to w; with -out it also
// writes the files. It returns an error for flags that validate refuses, a
// corpus that cannot be loaded, a vocabulary larger than the pairs of the text
// allow, or the first failed write.
func run(w io.Writer, cfg config) error {
	if err := validate(cfg); err != nil {
		return err
	}
	var cs []*corpus
	for _, name := range names(cfg) {
		c, err := load(cfg.data, name)
		if err != nil {
			return err
		}
		cs = append(cs, c)
	}
	pieces := words(cs, cfg.split, cfg.balance)
	start := time.Now()
	t, counts, err := tokenizer.TrainBPE(pieces, cfg.vocab-256)
	if err != nil {
		return err
	}
	took := time.Since(start)

	out := cli.NewPrinter(w)
	for _, c := range cs {
		out.Printf("%s: %d bytes in %d chunks of %d characters: train %d bytes, val %d bytes\n",
			c.name, c.bytes, len(c.segs), dataset.Chunk, c.bytesOf(c.train), c.bytesOf(c.val))
	}
	balanced := ""
	if cfg.balance {
		balanced = ", balanced"
	}
	out.Printf("tokenizer: V = %d, %d merges, split %s%s, %d distinct pieces, trained in %v\n",
		t.Size(), len(counts), t.Split(), balanced, len(pieces.Count), took.Round(100*time.Microsecond))
	if len(counts) > 0 {
		out.Printf("count of the last merge: %d\n", counts[len(counts)-1])
	}
	for _, c := range cs {
		if c.ids, c.starts, err = tokenizer.EncodeSegments(t, c.segs); err != nil {
			return err
		}
		train, val := c.bytesPerToken()
		out.Printf("%s: %.3f bytes per token on train, %.3f on val\n", c.name, train, val)
	}
	if n := min(cfg.show, len(counts)); n > 0 {
		out.Printf("\nthe first %d merges: id, token, count\n", n)
		for k := range n {
			token, err := t.Decode([]int{256 + k})
			if err != nil {
				return err
			}
			out.Printf("%6d %-16q %d\n", 256+k, token, counts[k])
		}
	}
	if cfg.text != "" {
		ids, err := t.Encode(cfg.text)
		if err != nil {
			return err
		}
		out.Printf("\n%q: %d bytes in %d tokens: id, token\n", cfg.text, len(cfg.text), len(ids))
		for _, id := range ids {
			token, err := t.Decode([]int{id})
			if err != nil {
				return err
			}
			out.Printf("%6d %q\n", id, token)
		}
	}
	if err := out.Err(); err != nil {
		return err
	}
	if cfg.out != "" {
		if err := writeFiles(out, cfg.out, fileName(cfg), t, cs); err != nil {
			return err
		}
	}
	return out.Err()
}

// writeFiles writes t and the tokens of each corpus of cs into dir, under name
// (D14), and reports each file to out. The tokenizer's file comes first, and
// each token file names it by its hash (D13). Each file replaces the old one by
// a rename (cli.ReplaceFile). It returns the first error of making the directory
// or writing a file; files written before it stay, and the file it failed on
// stays as it was.
func writeFiles(out *cli.Printer, dir, name string, t *tokenizer.BPE, cs []*corpus) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	path := filepath.Join(dir, name+".bpe")
	err := cli.ReplaceFile(path, func(w io.Writer) error {
		_, err := t.WriteTo(w)
		return err
	})
	if err != nil {
		return err
	}
	hash := tokenizer.Hash(t)
	out.Printf("\n%s: sha256 %x\n", path, hash)
	for _, c := range cs {
		path := filepath.Join(dir, name+"."+c.name+".tok")
		toks := dataset.Tokens{V: t.Size(), Tokenizer: hash, Starts: c.starts, IDs: dataset.Uint16s(c.ids)}
		err := cli.ReplaceFile(path, func(w io.Writer) error { return dataset.WriteTokens(w, toks) })
		if err != nil {
			return err
		}
		out.Printf("%s: %d tokens in %d segments\n", path, len(c.ids), len(c.starts))
	}
	return nil
}
