package tokenizer

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// bpeVersion is the version of the tokenizer's file, its first line.
const bpeVersion = 1

// mergeLine returns the line of a tokenizer's file for the merge p into a token
// that holds the given bytes, without its newline: the two ids and the token
// as a Go-quoted string (D11 of tasks/06-bpe.md), which writes bytes that are
// not UTF-8 as \xe2 and a newline as \n, so a merge always takes one line.
func mergeLine(p pair, token string) string { return fmt.Sprintf("%d %d %q", p.a, p.b, token) }

// file returns the bytes of the tokenizer's file (WriteTo).
func (t *BPE) file() []byte {
	var b bytes.Buffer
	fmt.Fprintf(&b, "bpe %d\nsplit %s\nmerges %d\nspecials %d\n", bpeVersion, t.split, len(t.merges), len(t.specials()))
	for k, m := range t.merges {
		fmt.Fprintln(&b, mergeLine(m, t.tokens[256+k]))
	}
	for _, name := range t.specials() {
		fmt.Fprintln(&b, "special", name)
	}
	return b.Bytes()
}

// WriteTo writes the tokenizer's file (D11 of tasks/06-bpe.md), readable with
// less:
//
//	bpe 1
//	split gpt2
//	merges 768
//	specials 1
//	32 116 " t"
//	104 101 "he"
//	…
//	special <|endoftext|>
//
// Four header lines give the version, the split, the number of merges and the
// number of special tokens. Then comes one line per merge, in rank order, and
// one per special token, in the order of their ids. Every line ends in a
// newline, the last one too. The quoted token is redundant on purpose: ReadBPE
// checks it against the concatenation of the two tokens.
//
// Contract:
//   - it returns the bytes written and the writer's error
//   - it is deterministic: a tokenizer always writes the same bytes, so their
//     SHA-256 names it (Hash)
func (t *BPE) WriteTo(w io.Writer) (int64, error) {
	n, err := w.Write(t.file())
	return int64(n), err
}

// Hash returns the SHA-256 of the tokenizer's file, which names the tokenizer
// in a token file (D13 of tasks/06-bpe.md). Whoever has a token file and a
// tokenizer compares the two.
func Hash(t *BPE) [32]byte { return sha256.Sum256(t.file()) }

// ReadBPE reads a tokenizer from its file. It accepts exactly what WriteTo
// writes, down to the spelling of a number or a quoted token.
//
// Contract:
//   - a tokenizer read back equals the one written
//   - writing a tokenizer read from f gives f again, byte for byte, so the
//     SHA-256 of a file that reads is the Hash of its tokenizer
//   - a file cut short anywhere is an error, not a different tokenizer (D11),
//     and so is a hand edit that leaves its lines disagreeing. An edit that
//     keeps them consistent is another tokenizer, with another Hash.
//
// Errors, with a nil tokenizer, each naming its line:
//   - a header line that is not as WriteTo writes it, a version other than
//     bpeVersion, or an unknown split
//   - a merge that is not two ids and the quoted bytes of their concatenation
//   - a merge that uses its own id or a later one, or a pair merged before
//   - a line of a special token that is not "special <name>", or a name that
//     checkSpecial rejects
//   - fewer lines than the header says, or more; a last line with no newline
//
// An error of the reader is wrapped, and names no line.
func ReadBPE(r io.Reader) (*BPE, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: ReadBPE: %w", err)
	}
	f := bpeFile{rest: string(data)}
	t, err := f.parse()
	if err != nil {
		return nil, fmt.Errorf("tokenizer: ReadBPE: line %d: %w", f.line, err)
	}
	return t, nil
}

// bpeFile is a tokenizer's file being read, one line at a time.
type bpeFile struct {
	rest string // what has not been read
	line int    // the number of the line read last, counted from 1
}

// parse reads the whole file. It leaves f.line at the line an error is about.
func (f *bpeFile) parse() (*BPE, error) {
	version, err := f.count("bpe")
	if err != nil {
		return nil, err
	}
	if version != bpeVersion {
		return nil, fmt.Errorf("version %d, want %d", version, bpeVersion)
	}
	split, err := f.field("split")
	if err != nil {
		return nil, err
	}
	if !knownSplit(split) {
		return nil, fmt.Errorf("unknown split %q", split)
	}
	merges, err := f.count("merges")
	if err != nil {
		return nil, err
	}
	specials, err := f.count("specials")
	if err != nil {
		return nil, err
	}

	t := newBPE(split, nil)
	for k := range merges {
		line, err := f.next()
		if err != nil {
			return nil, err
		}
		var m pair
		if _, err := fmt.Sscanf(line, "%d %d", &m.a, &m.b); err != nil {
			return nil, fmt.Errorf("%q, want merge %d of %d: two ids and a quoted token", line, k, merges)
		}
		z := 256 + k
		if m.a < 0 || m.a >= z || m.b < 0 || m.b >= z {
			return nil, fmt.Errorf("merge %d joins %d and %d, want two tokens below %d", k, m.a, m.b, z)
		}
		if r, ok := t.rank[m]; ok {
			return nil, fmt.Errorf("merge %d joins %d and %d, as merge %d does", k, m.a, m.b, r)
		}
		t.addMerge(m)
		// Each token is checked as it is made, so none outgrows what the file
		// spells out, however a file nests its merges.
		if want := mergeLine(m, t.tokens[z]); line != want {
			return nil, fmt.Errorf("%q, want %q", line, want)
		}
	}
	for range specials {
		name, err := f.field("special")
		if err != nil {
			return nil, err
		}
		if err := checkSpecial(name, t.specials()); err != nil {
			return nil, err
		}
		t.tokens = append(t.tokens, name)
	}
	if f.rest != "" {
		f.line++
		return nil, fmt.Errorf("the file goes on after %d merges and %d special tokens", merges, specials)
	}
	return t, nil
}

// next returns the next line, without its newline. A file that ends before a
// line's newline is cut short, so one cut inside its last line fails here too.
func (f *bpeFile) next() (string, error) {
	f.line++
	line, rest, ok := strings.Cut(f.rest, "\n")
	if !ok {
		return "", errors.New("the file is cut short")
	}
	f.rest = rest
	return line, nil
}

// field returns what follows "key " on the next line.
func (f *bpeFile) field(key string) (string, error) {
	line, err := f.next()
	if err != nil {
		return "", err
	}
	value, ok := strings.CutPrefix(line, key+" ")
	if !ok {
		return "", fmt.Errorf("%q, want a line %q followed by a value", line, key)
	}
	return value, nil
}

// count returns the number that follows "key " on the next line: a count ≥ 0,
// spelled as strconv.Itoa spells it.
func (f *bpeFile) count(key string) (int, error) {
	value, err := f.field(key)
	if err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(value)
	if err != nil || n < 0 || strconv.Itoa(n) != value {
		return 0, fmt.Errorf("%s %q, want a count", key, value)
	}
	return n, nil
}
