// Command tokenize trains a byte-level BPE tokenizer on the train part of one
// or two corpora, reports what it learned, and can write the tokenizer's file
// and the tokens of each corpus (D14 of tasks/06-bpe.md, D16 of
// tasks/08-tinystories.md).
//
// Usage:
//
//	go run ./cmd/tokenize [flags]
//
// The corpora (-corpus, a comma-separated list) are read from -data, which
// cmd/fetch fills. They are of two kinds, and a run takes corpora of one kind:
//   - texts, shakespeare and pan-tadeusz: each is cleaned and cut into phase 4's
//     chunks of 1,000 characters (D12), and the chunks split as phase 4 split them;
//   - stories, tinystories and polishstories: each is its stories, cleaned
//     (dataset.Stories), and the stories split as D4 of tasks/08-tinystories.md
//     splits them (dataset.StoryParts);
//   - conversations, oasst: the English best path of each of OASST1's trees
//     (chat.LoadOASST), split by tree (chat.Parts), as D3 of
//     tasks/12-finetune.md reads and splits them. They take -gpt2 alone.
//
// A tokenizer of -vocab tokens is trained on the pieces of the train chunks or
// stories (D4), which -split cuts: gpt2 is GPT-2's pre-tokenization, and none
// takes each chunk as one piece, so that merges cross spaces. A story is never
// one piece, which would hold all of TinyStories as ints, so stories take gpt2
// only. On texts the tokens are the 256 bytes and -vocab − 256 merges. On
// stories the last token is <|endoftext|>, after -vocab − 257 merges, and each
// story is encoded on its own, on every core, with that token after it
// (tokenizer.EncodeStories), so that a model learns where a story ends. With two
// corpora, -balance weighs each by the train bytes of the other, so that the two
// weigh the same (D15, derivation 7); the counts printed are then the weighted
// ones. A count of the trainer is at most the sum of the weighted train bytes,
// which must fit in an int64: two corpora of 2.1 GB would not (weights).
//
// The program trains afresh each time. That takes tens of milliseconds on the
// texts, and on TinyStories about 20 s to count the pieces of its 2.7 million
// stories. It prints the sizes of the corpora, the tokenizer and its training
// time, the count of the last merge, and the bytes per token on the train and
// val part of each corpus, each chunk or story encoded on its own, with
// <|endoftext|> in neither the bytes nor the tokens. -show n prints the first n
// merges, each as its id, its bytes and its count; -text prints the tokens of a
// text, each as its id and its bytes. Bytes are Go-quoted, since a token can be
// half a character: half of ł is "\xc5".
//
// With -gpt2 the program trains nothing: it reads GPT-2's tokenizer from -data,
// vocab.json and merges.txt as go run ./cmd/fetch gpt2-vocab gpt2-merges
// downloads them (gpt2.LoadTokenizer), and encodes the corpora with it, by the
// same segments, a story with GPT-2's <|endoftext|> after it (D11 of
// tasks/10-gpt2.md). Its 50,000 merges were counted on WebText, so -show prints
// them without counts. -gpt2 excludes -vocab, -split and -balance, which only
// training reads, and its files are named gpt2 in the place of the size.
// On oasst the tokenizer is GPT-2's with the chat tokens <|user|>,
// <|assistant|> and <|end|> after <|endoftext|> (tokenizer.GPT2Chat), each
// conversation is encoded in the chat template (chat.Template.Encode), and
// the files are named gpt2-chat. Its bytes per token count the turns' texts
// alone, without the template's tokens (D4 and D10 of tasks/12-finetune.md).
//
// Without -out it writes nothing. With -out it writes, into that directory,
// which it creates if it has to, the tokenizer's file <name>.bpe (D11) and one
// token file <name>.<corpus>.tok per corpus (D13), which holds all its chunks or
// stories, one segment each. The name says what fixes the tokenizer: the corpora
// joined by +, then the size, then -balanced or -none when given. Each file is
// written beside its name and renamed to it (cli.ReplaceFile), so that a process
// which maps the old token file reads on (D5 of tasks/08-tinystories.md). An id
// is a uint16, as a token file holds it and a model reads it (D5 there), so
// -vocab is at most 65,536. For example:
//
//	go run ./cmd/tokenize -corpus shakespeare -vocab 1024 -out data/tokens
//	go run ./cmd/tokenize -corpus shakespeare,pan-tadeusz -balance -vocab 4096
//	go run ./cmd/tokenize -corpus pan-tadeusz -vocab 1024 -text 'Zażółć gęślą jaźń'
//	go run ./cmd/tokenize -corpus tinystories -vocab 4096 -out data/tokens
//	go run ./cmd/tokenize -corpus tinystories -gpt2 -out data/tokens
//	go run ./cmd/tokenize -corpus oasst -gpt2 -out data/tokens
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt2"
	"tolk/internal/tokenizer"
)

// config holds the flag values.
type config struct {
	data    string // directory with the downloaded corpora
	corpus  string // comma-separated fetch source names
	balance bool   // weigh two corpora the same (D15)
	gpt2    bool   // encode with GPT-2's tokenizer, read from data, in place of training one
	vocab   int    // the size V of the tokenizer
	split   string // tokenizer.SplitGPT2 or tokenizer.SplitNone
	out     string // directory for the files; "" for none
	show    int    // how many of the first merges to print
	text    string // a text to print the tokens of; "" for none
}

func main() {
	cfg, err := parse(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		os.Exit(2) // parse has printed the error
	}
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "tokenize:", err)
		os.Exit(2)
	}
}

// trainingFlags are the flags that only training reads, which -gpt2 excludes.
var trainingFlags = []string{"balance", "split", "vocab"}

// parse returns the config of the command-line flags args. Its error is the
// flag package's, which it has printed to stderr with the usage, or that of a
// flag of training given with -gpt2, even at its default value, which it has
// printed alone; -h gives flag.ErrHelp. Arguments after the flags are ignored.
func parse(args []string) (config, error) {
	var cfg config
	fs := flag.NewFlagSet(os.Args[0], flag.ContinueOnError) // as flag.CommandLine, for the usage
	fs.StringVar(&cfg.data, "data", "data", "directory with the corpora and GPT-2's files (go run ./cmd/fetch fills it)")
	fs.StringVar(&cfg.corpus, "corpus", "shakespeare", "comma-separated corpora: shakespeare, pan-tadeusz; or tinystories, polishstories; or oasst, with -gpt2")
	fs.BoolVar(&cfg.balance, "balance", false, "with two corpora, weigh each by the train bytes of the other")
	fs.BoolVar(&cfg.gpt2, "gpt2", false, "encode with GPT-2's tokenizer, read from -data, in place of training one")
	fs.IntVar(&cfg.vocab, "vocab", 1024, "size V of the tokenizer: the 256 bytes and V − 256 merges; on stories V − 257 and <|endoftext|>")
	fs.StringVar(&cfg.split, "split", tokenizer.SplitGPT2, "pre-tokenization: gpt2 or none")
	fs.StringVar(&cfg.out, "out", "", "directory for the tokenizer's file and the token files; empty: write nothing")
	fs.IntVar(&cfg.show, "show", 0, "number of merges to print, from the first")
	fs.StringVar(&cfg.text, "text", "", "print the tokens of this text")
	if err := fs.Parse(args); err != nil || !cfg.gpt2 {
		return cfg, err
	}
	var err error
	fs.Visit(func(f *flag.Flag) {
		if err == nil && slices.Contains(trainingFlags, f.Name) {
			err = fmt.Errorf("-%s with -gpt2: GPT-2's tokenizer is read from -data, not trained (D11 of tasks/10-gpt2.md)", f.Name)
		}
	})
	if err != nil {
		fmt.Fprintln(fs.Output(), err)
	}
	return cfg, err
}

// names returns the corpora that cfg names, in its order.
func names(cfg config) []string { return strings.Split(cfg.corpus, ",") }

// onStories reports whether cfg names corpora of stories. validate makes the
// corpora of cfg of one kind, so the first says which.
func onStories(cfg config) bool { return dataset.IsStoryCorpus(names(cfg)[0]) }

// onChat reports whether cfg names the corpus of conversations, chat.OASST,
// which validate makes the only corpus of a run.
func onChat(cfg config) bool { return slices.Contains(names(cfg), chat.OASST) }

// special returns the special tokens of cfg's tokenizer: <|endoftext|> on
// stories (D4 of tasks/08-tinystories.md) and in GPT-2's, the chat tokens
// after it on conversations (D4 of tasks/12-finetune.md), none on texts.
func special(cfg config) []string {
	switch {
	case onChat(cfg):
		return []string{tokenizer.EndOfText, tokenizer.User, tokenizer.Assistant, tokenizer.End}
	case onStories(cfg) || cfg.gpt2:
		return []string{tokenizer.EndOfText}
	}
	return nil
}

// merges returns the merges of t, cfg's tokenizer: the ids after the 256 bytes
// and before its special tokens.
func merges(cfg config, t *tokenizer.BPE) int { return t.Size() - 256 - len(special(cfg)) }

// and returns the names of special tokens as the report and the errors write
// them after the bytes or the merges: " and <|endoftext|>", or "" for none.
func and(specials []string) string {
	if len(specials) == 0 {
		return ""
	}
	return " and " + strings.Join(specials, ", ")
}

// validate returns an error for flag values that cannot be run. A flag that
// could only be ignored is an error too, as in cmd/mlp. With -gpt2 it checks
// the corpora and -show alone: parse refuses the flags of training.
func validate(cfg config) error {
	list, stories, specials := names(cfg), onStories(cfg), special(cfg)
	switch {
	case onChat(cfg) && slices.ContainsFunc(list, func(name string) bool { return name != chat.OASST }):
		return fmt.Errorf("corpus %q mixes conversations and other corpora: %s is encoded with the chat tokens, which no other corpus has", cfg.corpus, chat.OASST)
	case onChat(cfg) && !cfg.gpt2:
		return fmt.Errorf("corpus %s without -gpt2: its conversations are encoded by GPT-2's tokenizer with the chat tokens, not by one trained here (D4 of tasks/12-finetune.md)", chat.OASST)
	case slices.ContainsFunc(list, func(name string) bool { return dataset.IsStoryCorpus(name) != stories }):
		return fmt.Errorf("corpus %q mixes texts and stories: a tokenizer of stories has %s, and one of texts has not", cfg.corpus, tokenizer.EndOfText)
	case cfg.show < 0:
		return fmt.Errorf("show = %d, want ≥ 0", cfg.show)
	case len(slices.Compact(slices.Sorted(slices.Values(list)))) != len(list):
		return fmt.Errorf("corpus %q names a corpus twice", cfg.corpus)
	case cfg.gpt2:
		return nil
	case cfg.vocab < 256+len(specials):
		return fmt.Errorf("vocab = %d, want at least the 256 bytes%s", cfg.vocab, and(specials))
	case cfg.vocab > dataset.MaxVocab:
		return fmt.Errorf("vocab = %d, but an id is a uint16, which holds at most %d", cfg.vocab, dataset.MaxVocab)
	case cfg.split != tokenizer.SplitGPT2 && cfg.split != tokenizer.SplitNone:
		return fmt.Errorf("unknown split %q: want %s or %s", cfg.split, tokenizer.SplitGPT2, tokenizer.SplitNone)
	case stories && cfg.split == tokenizer.SplitNone:
		return fmt.Errorf("split %s on stories: each story would be one piece, and training would hold every byte of them as an int", cfg.split)
	case cfg.balance && len(list) != 2:
		return fmt.Errorf("-balance weighs two corpora against each other, and %q names %d", cfg.corpus, len(list))
	}
	return nil
}

// fileName returns the name of cfg's files (D14): what fixes the tokenizer.
// GPT-2's is named gpt2, as recipe.LoadTokens reads it, and GPT-2's with the
// chat tokens gpt2-chat (D4 and D10 of tasks/12-finetune.md).
func fileName(cfg config) string {
	if cfg.gpt2 {
		name := strings.Join(names(cfg), "+") + "-gpt2"
		if onChat(cfg) {
			name += "-chat"
		}
		return name
	}
	name := fmt.Sprintf("%s-%d", strings.Join(names(cfg), "+"), cfg.vocab)
	if cfg.balance {
		name += "-balanced"
	}
	if cfg.split == tokenizer.SplitNone {
		name += "-none"
	}
	return name
}

// corpus is a corpus cut into segments, phase 4's chunks of a text, the
// stories of a corpus of stories or the conversations of oasst, with its parts
// and, once encoded, its tokens.
type corpus struct {
	name       string
	stories    bool                // the segments are stories, each encoded with <|endoftext|> after it
	segs       []string            // the chunks or the stories; nil for conversations
	convs      []chat.Conversation // the conversations, each encoded in the chat template; nil otherwise
	train, val []int               // the indices of the train and val segments
	bytes      int                 // the bytes of the whole text, of all the stories, or of all the turns' texts
	ids        []uint16            // the tokens of all the segments
	starts     []int               // the first token of each segment
}

// load reads the corpus name from dir, as a text cut into chunks, as its
// stories, or as its conversations.
func load(dir, name string) (*corpus, error) {
	switch {
	case name == chat.OASST:
		return loadChat(dir)
	case dataset.IsStoryCorpus(name):
		return loadStories(dir, name)
	}
	return loadText(dir, name)
}

// loadChat reads the conversations of OASST1 from dir (chat.LoadOASST) and
// splits them by tree (chat.Parts). Too few trees for a train and a val
// conversation are an error, as too few stories are.
func loadChat(dir string) (*corpus, error) {
	trees, err := chat.LoadOASST(dir)
	if err != nil {
		return nil, err
	}
	train, val, _ := chat.Parts(len(trees))
	if len(train) == 0 || len(val) == 0 {
		return nil, fmt.Errorf("%s has %d conversations, too few for a train and a val split (D3 of tasks/12-finetune.md)", chat.OASST, len(trees))
	}
	c := &corpus{name: chat.OASST, convs: make([]chat.Conversation, len(trees)), train: train, val: val}
	for k, tree := range trees {
		c.convs[k] = tree.Conversation
		c.bytes += c.segBytes(k)
	}
	return c, nil
}

// loadText reads, cleans and cuts the text name in dir. A text too short for a
// val chunk is an error, since bytes per token on val would be 0/0.
func loadText(dir, name string) (*corpus, error) {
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

// loadStories reads the stories of the corpus name in dir and splits them by
// dataset.StoryParts. Too few stories for a val story or a train story are an
// error: bytes per token would be 0/0, and a balanced corpus would weigh 0.
func loadStories(dir, name string) (*corpus, error) {
	stories, err := dataset.Stories(dir, name)
	if err != nil {
		return nil, err
	}
	train, val, _, err := dataset.StoryParts(name, len(stories))
	if err != nil {
		return nil, err
	}
	if len(train) == 0 || len(val) == 0 {
		return nil, fmt.Errorf("%s has %d stories, too few for a train and a val split (D4 of tasks/08-tinystories.md)", name, len(stories))
	}
	c := &corpus{name: name, stories: true, segs: stories, train: train, val: val}
	for _, s := range stories {
		c.bytes += len(s)
	}
	return c, nil
}

// describe returns the line of the report that says what c is.
func (c *corpus) describe() string {
	switch {
	case c.convs != nil:
		return fmt.Sprintf("%s: %d bytes in %d conversations: train %d bytes in %d conversations, val %d bytes in %d conversations",
			c.name, c.bytes, len(c.convs), c.bytesOf(c.train), len(c.train), c.bytesOf(c.val), len(c.val))
	case c.stories:
		return fmt.Sprintf("%s: %d bytes in %d stories: train %d bytes in %d stories, val %d bytes in %d stories",
			c.name, c.bytes, len(c.segs), c.bytesOf(c.train), len(c.train), c.bytesOf(c.val), len(c.val))
	}
	return fmt.Sprintf("%s: %d bytes in %d chunks of %d characters: train %d bytes, val %d bytes",
		c.name, c.bytes, len(c.segs), dataset.Chunk, c.bytesOf(c.train), c.bytesOf(c.val))
}

// segBytes returns the bytes of segment k: of its chunk or story, or of its
// conversation's texts, without the template's tokens.
func (c *corpus) segBytes(k int) int {
	if c.convs == nil {
		return len(c.segs[k])
	}
	n := 0
	for _, turn := range c.convs[k] {
		n += len(turn.Text)
	}
	return n
}

// bytesOf returns the bytes of the segments of part.
func (c *corpus) bytesOf(part []int) int {
	n := 0
	for _, k := range part {
		n += c.segBytes(k)
	}
	return n
}

// encode encodes c's segments with t: each chunk on its own (D12 of
// tasks/06-bpe.md), each story with <|endoftext|> after it, on every core
// (tokenizer.EncodeStories), or each conversation in the chat template of t
// (chat.Template.Encode), each turn's text on its own. validate, or readGPT2
// for GPT-2's, has made V fit a uint16, and readGPT2 has given t the chat
// tokens on conversations.
func (c *corpus) encode(t *tokenizer.BPE) (err error) {
	switch {
	case c.convs != nil:
		tmpl, err := chat.NewTemplate(t)
		if err != nil {
			return err
		}
		c.ids, c.starts = nil, make([]int, len(c.convs))
		for k, conv := range c.convs {
			c.starts[k] = len(c.ids)
			c.ids = append(c.ids, tmpl.Encode(conv)...)
		}
		return nil
	case c.stories:
		c.ids, c.starts, err = tokenizer.EncodeStories(t, c.segs)
		return err
	}
	ids, starts, err := tokenizer.EncodeSegments(t, c.segs)
	if err != nil {
		return err
	}
	c.ids, c.starts = dataset.Uint16s(ids), starts
	return nil
}

// tokensOf returns the tokens of the segments of part, from its encoding,
// with the special tokens left out: the <|endoftext|> of each story, and the
// <|endoftext|>, role tokens and <|end|>s of each conversation, 1 + 2 a turn.
// So they are the tokens of the bytes that bytesOf counts.
func (c *corpus) tokensOf(part []int) int {
	n := 0
	for _, k := range part {
		r := dataset.SegmentSpan(c.starts, len(c.ids), k)
		n += r.Hi - r.Lo
		switch {
		case c.convs != nil:
			n -= 1 + 2*len(c.convs[k])
		case c.stories:
			n--
		}
	}
	return n
}

// bytesPerToken returns the bytes per token on c's train and val segments,
// from its encoding.
func (c *corpus) bytesPerToken() (train, val float64) {
	return float64(c.bytesOf(c.train)) / float64(c.tokensOf(c.train)), float64(c.bytesOf(c.val)) / float64(c.tokensOf(c.val))
}

// weights returns the weight of each corpus in what the tokenizer trains on,
// from the train bytes of each: 1, or with balance the train bytes of the other
// of the two, so that each weighs the product of the two (D15 of
// tasks/06-bpe.md, derivation 7).
//
// Every count of the trainer, of a piece or of a pair, is at most Σ wᵢ·Bᵢ, Bᵢ
// the train bytes of corpus i: an occurrence of a piece holds at least one
// byte, and a piece of n tokens holds n − 1 pairs. So it returns an error if
// that sum does not fit in an int64, where a count could wrap around without a
// word. Balanced, the sum is 2·B₀·B₁, which passes int64's 9.2·10¹⁸ at two
// corpora of 2.1 GB (the ROADMAP's note from phase 6). It checks each term
// before it adds it, so the sum it holds never passes the limit.
func weights(train []int, balance bool) ([]int64, error) {
	w := make([]int64, len(train))
	var sum uint64 // at most math.MaxInt64
	for i, b := range train {
		w[i] = 1
		if balance {
			w[i] = int64(train[1-i])
		}
		hi, term := bits.Mul64(uint64(w[i]), uint64(b))
		if hi != 0 || term > math.MaxInt64-sum {
			return nil, fmt.Errorf("the train bytes %v, weighted by %v, sum past int64's %d, and a count of the trainer could wrap around",
				train, w[:i+1], int64(math.MaxInt64))
		}
		sum += term
	}
	return w, nil
}

// words returns what a tokenizer trains on (D4): the pieces of the train
// segments of each corpus of cs, each counted weight[i] times for corpus i.
func words(cs []*corpus, split string, weight []int64) *tokenizer.Words {
	w := tokenizer.NewWords(split)
	for i, c := range cs {
		for _, k := range c.train {
			w.Add(c.segs[k], weight[i])
		}
	}
	return w
}

// trained trains the tokenizer of cfg on the train segments of cs, and returns
// it, the count of each merge, and the line of the report that says what it
// is. It returns an error if the sum of the weighted train bytes passes int64
// (weights), or a vocabulary is larger than the pairs of the text allow.
func trained(cfg config, cs []*corpus) (*tokenizer.BPE, []int64, string, error) {
	bytes := make([]int, len(cs))
	for i, c := range cs {
		bytes[i] = c.bytesOf(c.train)
	}
	weight, err := weights(bytes, cfg.balance)
	if err != nil {
		return nil, nil, "", err
	}
	pieces := words(cs, cfg.split, weight)
	specials := special(cfg)
	start := time.Now()
	t, counts, err := tokenizer.TrainBPE(pieces, cfg.vocab-256-len(specials), specials...)
	if err != nil {
		return nil, nil, "", err
	}
	took := time.Since(start)
	balanced := ""
	if cfg.balance {
		balanced = ", balanced"
	}
	return t, counts, fmt.Sprintf("tokenizer: V = %d, %d merges%s, split %s%s, %d distinct pieces, trained in %v",
		t.Size(), len(counts), and(specials), t.Split(), balanced, len(pieces.Count), took.Round(100*time.Microsecond)), nil
}

// readGPT2 returns GPT-2's tokenizer, read from cfg.data (gpt2.LoadTokenizer),
// with the chat tokens on conversations (tokenizer.GPT2Chat), and the line of
// the report that says what it is. Its merges have no counts: they were
// counted on WebText. It returns LoadTokenizer's errors, and an error for a
// tokenizer of more ids than a token file holds.
func readGPT2(cfg config) (*tokenizer.BPE, string, error) {
	start := time.Now()
	t, err := gpt2.LoadTokenizer(cfg.data)
	if err != nil {
		return nil, "", err
	}
	if onChat(cfg) {
		t = tokenizer.GPT2Chat(t)
	}
	took := time.Since(start)
	if t.Size() > dataset.MaxVocab {
		return nil, "", fmt.Errorf("GPT-2's tokenizer has %d ids, but an id is a uint16, which holds at most %d", t.Size(), dataset.MaxVocab)
	}
	return t, fmt.Sprintf("tokenizer: GPT-2's, V = %d, %d merges%s, split %s, read in %v",
		t.Size(), merges(cfg, t), and(special(cfg)), t.Split(), took.Round(100*time.Microsecond)), nil
}

// run trains the tokenizer of cfg, or with -gpt2 reads GPT-2's, and writes the
// report to w; with -out it also writes the files. It returns an error for
// flags that validate refuses, a corpus that cannot be loaded, an error of
// trained or readGPT2, or the first failed write.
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
	var (
		t      *tokenizer.BPE
		counts []int64 // none for GPT-2's
		line   string
		err    error
	)
	if cfg.gpt2 {
		t, line, err = readGPT2(cfg)
	} else {
		t, counts, line, err = trained(cfg, cs)
	}
	if err != nil {
		return err
	}

	out := cli.NewPrinter(w)
	for _, c := range cs {
		out.Printf("%s\n", c.describe())
	}
	out.Printf("%s\n", line)
	if len(counts) > 0 {
		out.Printf("count of the last merge: %d\n", counts[len(counts)-1])
	}
	for _, c := range cs {
		if err := c.encode(t); err != nil {
			return err
		}
		train, val := c.bytesPerToken()
		out.Printf("%s: %.3f bytes per token on train, %.3f on val\n", c.name, train, val)
	}
	if n := min(cfg.show, merges(cfg, t)); n > 0 {
		columns := "id, token, count"
		if counts == nil {
			columns = "id, token"
		}
		out.Printf("\nthe first %d merges: %s\n", n, columns)
		for k := range n {
			token, err := t.Decode([]int{256 + k})
			if err != nil {
				return err
			}
			if counts == nil {
				out.Printf("%6d %q\n", 256+k, token)
			} else {
				out.Printf("%6d %-16q %d\n", 256+k, token, counts[k])
			}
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
		toks := dataset.Tokens{V: t.Size(), Tokenizer: hash, Starts: c.starts, IDs: c.ids}
		err := cli.ReplaceFile(path, func(w io.Writer) error { return dataset.WriteTokens(w, toks) })
		if err != nil {
			return err
		}
		out.Printf("%s: %d tokens in %d segments\n", path, len(c.ids), len(c.starts))
	}
	return nil
}
