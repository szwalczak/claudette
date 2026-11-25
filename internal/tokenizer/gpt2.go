package tokenizer

import (
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"
)

// gpt2Version is the first line of GPT-2's merges.txt.
const gpt2Version = "#version: 0.2"

// GPT2ByteIDs returns π, GPT-2's id of each byte: π[b] for the byte b (D4 and
// derivation 2 of tasks/10-gpt2.md). Our BPE numbers the bytes by their values
// (D1 of tasks/06-bpe.md), GPT-2 in the order of bytes_to_unicode, and from
// 256 on the two numberings agree. So GPT-2's id of our id i is π[i] for
// i < 256 and i otherwise, and row π[b] of GPT-2's wte is our row b.
//
// Contract:
//   - π is a permutation of 0 … 255
//   - the 188 bytes that spell themselves (gpt2Bytes) take the ids 0 … 187 in
//     the order of their values, and the 68 others the ids 188 … 255 in the
//     order of theirs: '!' → 0, 'A' → 32, byte 0 → 188, '\n' → 198, ' ' → 220
func GPT2ByteIDs() [256]int {
	ids, _ := gpt2Bytes()
	return ids
}

// gpt2Bytes returns GPT-2's two tables of the bytes: ids, which is π
// (GPT2ByteIDs), and runes[b], the character that spells the byte b in
// vocab.json and merges.txt, which bytes_to_unicode of OpenAI's encoder.py
// computes. Its 188 printable bytes, '!'…'~', '¡'…'¬' and '®'…'ÿ', spell
// themselves; the n-th of the other 68, counted from 0 in the order of their
// values, is U+0100 + n. So the space is 'Ġ' (U+0120) and the newline 'Ċ'
// (U+010A), and no token's spelling holds a space or a control character.
// GPT-2 numbers the bytes in the order of their characters.
func gpt2Bytes() (ids [256]int, runes [256]rune) {
	var others []int
	n := 0
	for b := range 256 {
		if '!' <= b && b <= '~' || '¡' <= b && b <= '¬' || '®' <= b && b <= 'ÿ' {
			ids[b], runes[b] = n, rune(b)
			n++
		} else {
			others = append(others, b)
		}
	}
	for i, b := range others {
		ids[b], runes[b] = n+i, rune(0x100+i)
	}
	return ids, runes
}

// ReadGPT2 reads GPT-2's tokenizer from its vocab.json and merges.txt (D4 of
// tasks/10-gpt2.md). It is a BPE like any other, numbered as ours are: the ids
// 0 … 255 are the bytes, merge k makes the token 256 + k, as it does in
// GPT-2's numbering, and <|endoftext|> is the one special token, after the
// merges. It cuts texts by SplitGPT2.
//
// merges.txt is the line "#version: 0.2", then one line per merge in rank
// order: the two tokens it joins, spelled through bytes_to_unicode
// (gpt2Bytes), with one space between them. vocab.json is a JSON object that
// maps each token, spelled the same way, to GPT-2's id. The merges fix every
// id, so vocab.json is checked and not used: it must hold every token at
// GPT-2's id of our id (GPT2ByteIDs) and nothing else.
//
// Contract:
//   - Size() = 256 + K + 1 for the K merges of merges.txt. GPT-2's files have
//     K = 50,000, and <|endoftext|> at 50,256
//   - the tokenizer equals newBPE(SplitGPT2, merges, EndOfText) of the merges
//     read, so WriteTo writes it in our format and ReadBPE reads it back
//   - a key given twice in vocab.json counts with its last id, as Python's
//     json.load, which encoder.py calls, reads it
//
// Errors, with a nil tokenizer:
//   - merges.txt, naming its line: a first line other than "#version: 0.2"; a
//     merge that is not two tokens with one space between them, blank lines
//     included; a token that is neither a byte's character nor an earlier
//     merge's token, which includes a character outside the table and a
//     line ending in "\r"; a merge that makes a token there already, which
//     includes a pair merged twice; a last line with no newline (encoder.py
//     drops what follows the last newline, so it would lose that merge)
//   - vocab.json: a file that is not a JSON object of integers; a token of
//     the merges missing, or at another id; tokens beyond the merges'
//   - an error of either reader, wrapped
func ReadGPT2(vocab, merges io.Reader) (*BPE, error) {
	gptIDs, err := readVocab(vocab)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: ReadGPT2: vocab.json: %w", err)
	}
	data, err := io.ReadAll(merges)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: ReadGPT2: merges.txt: %w", err)
	}
	f := bpeFile{rest: string(data)}
	ms, spell, err := f.gpt2Merges()
	if err != nil {
		return nil, fmt.Errorf("tokenizer: ReadGPT2: merges.txt: line %d: %w", f.line, err)
	}
	if err := checkVocab(gptIDs, append(spell, EndOfText)); err != nil {
		return nil, fmt.Errorf("tokenizer: ReadGPT2: vocab.json: %w", err)
	}
	return newBPE(SplitGPT2, ms, EndOfText), nil
}

// GPT2Chat returns GPT-2's tokenizer with the chat template's three tokens (D4
// of tasks/12-finetune.md): the split and merges of gpt2, and the special
// tokens EndOfText, User, Assistant and End, in that order. With GPT-2's 50,000
// merges they are the ids 50,256 to 50,259, and V = 50,260. It takes GPT-2's
// tokenizer rather than its files, so that a test builds the chat tokenizer of
// a small GPT-2 (gpt2test) as the real one is built.
//
// Contract:
//   - Size() = gpt2.Size() + 3, and every id of gpt2 keeps its token
//   - every text encodes to the ids it has under gpt2, so to none of the four
//     special ids, their names included (D9 of tasks/06-bpe.md): the
//     template's code puts them in by Special
//
// Panics unless gpt2's one special token is EndOfText, as ReadGPT2 makes it.
func GPT2Chat(gpt2 *BPE) *BPE {
	if s := gpt2.specials(); !slices.Equal(s, []string{EndOfText}) {
		panic(fmt.Sprintf("tokenizer: GPT2Chat: the special tokens are %q, want %s alone", s, EndOfText))
	}
	return newBPE(gpt2.split, gpt2.merges, EndOfText, User, Assistant, End)
}

// readVocab reads vocab.json: GPT-2's id of each token, by its spelling.
func readVocab(r io.Reader) (map[string]int, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	var ids map[string]int
	if err := json.Unmarshal(data, &ids); err != nil {
		return nil, err
	}
	return ids, nil
}

// gpt2Merges reads merges.txt (ReadGPT2): its first line, then merges to the
// end. It returns the merges in our ids, and spell[i], GPT-2's spelling of our
// id i, for the bytes and the merges' tokens. It leaves f.line at the line an
// error is about.
func (f *bpeFile) gpt2Merges() ([]pair, []string, error) {
	line, err := f.next()
	if err != nil {
		return nil, nil, err
	}
	if line != gpt2Version {
		return nil, nil, fmt.Errorf("%q, want %q", line, gpt2Version)
	}
	_, runes := gpt2Bytes()
	spell := make([]string, 256)
	made := map[string]int{} // made[spell[i]] = i
	for b, r := range runes {
		spell[b] = string(r)
		made[spell[b]] = b
	}
	var ms []pair
	for k := 0; f.rest != ""; k++ {
		line, err := f.next()
		if err != nil {
			return nil, nil, err
		}
		a, b, _ := strings.Cut(line, " ") // a line with no space leaves b empty
		if a == "" || b == "" || strings.Contains(b, " ") {
			return nil, nil, fmt.Errorf("%q, want merge %d: two tokens with one space between them", line, k)
		}
		var m [2]int
		for i, s := range []string{a, b} {
			id, ok := made[s]
			if !ok {
				return nil, nil, fmt.Errorf("merge %d joins %q, which is neither a byte nor an earlier merge's token", k, s)
			}
			m[i] = id
		}
		// A pair merged before made a+b then, so this refuses it too.
		z := a + b
		if id, ok := made[z]; ok {
			return nil, nil, fmt.Errorf("merge %d makes %q, which is the token %d already", k, z, id)
		}
		ms = append(ms, pair{m[0], m[1]})
		made[z] = len(spell)
		spell = append(spell, z)
	}
	return ms, spell, nil
}

// checkVocab returns an error unless vocab holds the tokens of spell and no
// other, each spell[i] at GPT-2's id of our id i: π[i] for i < 256, and i
// from 256 on (GPT2ByteIDs).
func checkVocab(vocab map[string]int, spell []string) error {
	pi := GPT2ByteIDs()
	for i, s := range spell {
		want := i
		if i < 256 {
			want = pi[i]
		}
		id, ok := vocab[s]
		if !ok {
			return fmt.Errorf("no token %q, want one at the id %d", s, want)
		}
		if id != want {
			return fmt.Errorf("the token %q at the id %d, want %d", s, id, want)
		}
	}
	if len(vocab) != len(spell) {
		return fmt.Errorf("%d tokens, want %d: 256 bytes, %d merges and %s", len(vocab), len(spell), len(spell)-257, EndOfText)
	}
	return nil
}
