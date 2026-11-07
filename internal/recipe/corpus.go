package recipe

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/gpt"
	"llm/internal/tokenizer"
)

// Corpus is a recipe's text, cleaned, cut and split: its ids, characters or
// tokens, as the uint16 that a model reads (D5 of tasks/08-tinystories.md), with
// the split of D1 of tasks/04-mlp.md and the train positions that the recipe's
// TrainFrac keeps, as runs (D6 there).
type Corpus struct {
	Name  string // the corpus, and its cut if any: "shakespeare, its first 10003 characters"
	Unit  string // what an id is: "character" or "token"
	Tok   tokenizer.Tokenizer
	IDs   []uint16
	Bytes int               // the length of the text in UTF-8 bytes
	Split dataset.Positions // train, val and test, from FirstTarget
	Train dataset.Ranges    // the positions of Split.Train in the chunks that TrainFrac keeps (step 10 of tasks/04-mlp.md)
}

// Load reads r's corpus from dir, the text of readText or at r.Vocab > 0 the
// tokens of readTokens, on the same chunks either way. Train is the whole train
// chunks that r.TrainFrac keeps, drawn with the split's seed. It reads only
// r.Corpus, r.Cut, r.Vocab, r.TrainFrac, and for a GPT r.Context, which must pass
// Check. A missing file gets a hint to run cmd/fetch or cmd/tokenize; a text too
// short for a val split, a train fraction that keeps no train chunk, a GPT with no
// window inside the train chunks and a vocabulary of more ids than a uint16 holds
// are errors, and so is what the readers refuse.
func Load(dir string, r Recipe) (*Corpus, error) {
	read := readText
	if r.Vocab > 0 {
		read = readTokens
	}
	c, err := read(dir, r)
	if err != nil {
		return nil, err
	}
	if c.Split.Val.Len() == 0 {
		return nil, fmt.Errorf("%s has %d %ss, too few for a val split: D1 puts a tenth of its chunks of %d characters there",
			c.Name, len(c.IDs), c.Unit, dataset.Chunk)
	}
	if c.Train.Len() == 0 {
		return nil, fmt.Errorf("train-frac = %v keeps none of the train chunks of %s", r.TrainFrac, c.Name)
	}
	if r.Model == GPT && gpt.Windows(c.Train, r.Context).Len() == 0 {
		return nil, fmt.Errorf("context = %d: no window of that length lies inside the train chunks of %s", r.Context, c.Name)
	}
	return c, nil
}

// readText returns r's corpus as characters: the text cleaned, cut to its first
// r.Cut characters if r.Cut > 0 (D12 of tasks/04-mlp.md), tokenized and split. The
// vocabulary is that of the text kept. A cut longer than the text is an error, and
// so is a text of more distinct characters than a uint16 holds ids.
func readText(dir string, r Recipe) (*Corpus, error) {
	name := r.Corpus
	text, err := dataset.Load(dir, name)
	if err != nil {
		return nil, err
	}
	if r.Cut > 0 {
		runes := []rune(text)
		if r.Cut > len(runes) {
			return nil, fmt.Errorf("cut = %d, but %s has %d characters", r.Cut, name, len(runes))
		}
		text = string(runes[:r.Cut])
		name = fmt.Sprintf("%s, its first %d characters", name, r.Cut)
	}
	tok := tokenizer.NewChar(text)
	if v := tok.Size(); v > dataset.MaxVocab {
		return nil, fmt.Errorf("%s has %d distinct characters, and a text holds at most %d ids", name, v, dataset.MaxVocab)
	}
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, err
	}
	split := dataset.ChunkSplit(len(ids), dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(FirstTarget)
	train := dataset.KeepChunks(split.Train, dataset.Chunk, r.TrainFrac, dataset.SplitSeed)
	return &Corpus{Name: name, Unit: "character", Tok: tok, IDs: dataset.Uint16s(ids), Bytes: len(text), Split: split, Train: train}, nil
}

// readTokens returns r's corpus as tokens (D10 of tasks/07-gpt.md), from the
// files of cmd/tokenize in dir/tokens: the tokenizer <corpus>-<V>.bpe and the
// tokens <corpus>-<V>.<corpus>.tok, split by their segments. Segment c is the
// tokens of chunk c, so each part holds the bytes of the same chunks as on
// characters, and so does Train. An unknown corpus is an error, as dataset.Load's
// is, since r.Corpus goes into a path and the command of a hint; a missing file, a
// token file of another tokenizer and files of another V than r.Vocab are errors
// that name the command which writes them.
func readTokens(dir string, r Recipe) (*Corpus, error) {
	if !slices.Contains(dataset.Corpora(), r.Corpus) {
		return nil, fmt.Errorf("unknown corpus %q: want one of %v", r.Corpus, dataset.Corpora())
	}
	base := fmt.Sprintf("%s-%d", r.Corpus, r.Vocab)
	path := filepath.Join(dir, "tokens", base)
	command := fmt.Sprintf("go run ./cmd/tokenize -corpus %s -vocab %d -out data/tokens", r.Corpus, r.Vocab)
	tok, err := readFile(path+".bpe", command, tokenizer.ReadBPE)
	if err != nil {
		return nil, err
	}
	toks, err := readFile(path+"."+r.Corpus+".tok", command, dataset.ReadTokens)
	if err != nil {
		return nil, err
	}
	if hash := tokenizer.Hash(tok); toks.Tokenizer != hash {
		return nil, fmt.Errorf("the tokens of %s were made by the tokenizer %x, not by %x, which %s.bpe holds (run %s)",
			base, toks.Tokenizer, hash, base, command)
	}
	if toks.V != r.Vocab || tok.Size() != r.Vocab {
		return nil, fmt.Errorf("the files of %s have V = %d and %d, want vocab = %d (run %s)", base, tok.Size(), toks.V, r.Vocab, command)
	}
	text, err := tok.Decode(toks.IDs)
	if err != nil {
		return nil, err
	}
	split := dataset.SegmentSplit(toks.Starts, len(toks.IDs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(FirstTarget)
	train := dataset.KeepSegments(split.Train, toks.Starts, r.TrainFrac, dataset.SplitSeed)
	return &Corpus{Name: r.Corpus, Unit: "token", Tok: tok, IDs: dataset.Uint16s(toks.IDs), Bytes: len(text), Split: split, Train: train}, nil
}

// readFile reads the file path with parse. A missing file gets a hint to run
// command, and an error of parse names the file.
func readFile[T any](path, command string, parse func(io.Reader) (T, error)) (T, error) {
	var none T
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return none, fmt.Errorf("%w (run %s)", err, command)
	}
	if err != nil {
		return none, err
	}
	defer f.Close()
	v, err := parse(f)
	if err != nil {
		return none, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

// Prompt returns the ids that a sample continues (D9 of tasks/04-mlp.md):
// text as ids of c's vocabulary, padded in front with the id of "\n" to n
// ids if it is shorter, as the uint16 of a text. It returns an error for a
// character of text outside the vocabulary, or for a text that needs padding in
// a vocabulary without "\n".
func (c *Corpus) Prompt(text string, n int) ([]uint16, error) {
	ids, err := c.Tok.Encode(text)
	if err != nil {
		return nil, fmt.Errorf("prompt %q: %w", text, err)
	}
	if len(ids) >= n {
		return dataset.Uint16s(ids), nil
	}
	newline, err := c.Tok.Encode("\n")
	if err != nil {
		return nil, fmt.Errorf("prompt %q is shorter than the context of %d, and padding it needs \"\\n\": %w", text, n, err)
	}
	return dataset.Uint16s(append(slices.Repeat(newline, n-len(ids)), ids...)), nil
}

// Baseline returns the val loss of the counted bigram on c's train positions
// at the α that suits val best, and that α (bigram.Baseline): the line that
// the model has to beat. The bigram of phase 3 takes lists of ints, so this
// copies the text and lists its train and val, which suits the corpora of phases
// 4 to 7 (D5 of tasks/08-tinystories.md).
func (c *Corpus) Baseline() (val, alpha float64) {
	return bigram.Baseline(dataset.Ints(c.IDs), c.Train.List(), c.Split.Val.List(), c.Tok.Size())
}

// BitsPerNat returns what a mean loss of 1 nat at the positions pos of c's ids
// is in bits per byte of text, so that a report multiplies a loss in nats by
// it (tokenizer.BitsPerByte, derivation 6 of tasks/06-bpe.md). It counts the
// bytes of those positions, so each set of positions has its own: the poem's
// val has 1.07789 bytes per character, and the whole poem 1.07975 (D16).
//
// Panics if pos is outside c's ids.
func (c *Corpus) BitsPerNat(pos []int) float64 {
	bits, err := tokenizer.BitsPerByte(c.Tok, c.IDs, pos, 1)
	if err != nil {
		panic("recipe: BitsPerNat: " + err.Error()) // it cannot be: c's ids are of c's vocabulary
	}
	return bits
}
