package dataset

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"tolk/internal/fetch"
	"tolk/internal/parquet"
)

// The corpora of stories (D3 and D4 of tasks/08-tinystories.md). A story is
// a segment of a token file, as a chunk was in phase 6, so a corpus is read as
// its stories, and split by them.

// storyReaders holds the reader of each corpus of stories, by its name in
// fetch. Each returns the stories cleaned, in file order.
var storyReaders = map[string]func(dir string) ([]string, error){
	"tinystories":   readTinyStories,
	"polishstories": readPolishStories,
}

// StoryCorpora returns the names that Stories knows, sorted.
func StoryCorpora() []string { return slices.Sorted(maps.Keys(storyReaders)) }

// IsStoryCorpus reports whether name is one of StoryCorpora: a corpus that is
// read as its stories, one segment a story, and split by them.
func IsStoryCorpus(name string) bool {
	_, ok := storyReaders[name]
	return ok
}

// Stories returns the stories of the corpus of stories name, read from dir
// and cleaned, in file order (D3 and D4 of tasks/08-tinystories.md):
//   - tinystories: the stories of the train file of TinyStories V2, then the
//     TinyStoriesValid stories of its valid file, each file cut at its
//     separators, "<|endoftext|>", and each story trimmed of white space;
//   - polishstories: the Story column of the Parquet file of PolishStories,
//     each story trimmed of white space, and every copy of a story after its
//     first dropped, so that a split by stories puts no story in two parts.
//
// Neither is normalized beyond that, as in phase 6: zero-width spaces, C1 and
// bidirectional controls, and line separators stay as the files have them.
// An empty story is dropped.
//
// Contract:
//   - every story is valid UTF-8, non-empty, and has no white space at either
//     end
//   - the stories of tinystories are slices of the files' text, which is not
//     copied
//   - errors: name is not a corpus of stories; a file cannot be read
//     (errors.Is(err, fs.ErrNotExist) if cmd/fetch has not run, and the error
//     then says to run it); a file that is not Parquet; a story that is not
//     valid UTF-8, checked here for both corpora; a valid file of TinyStories
//     that does not hold TinyStoriesValid stories
//   - no network access and no checksum check: that is fetch.Ensure's job
func Stories(dir, name string) ([]string, error) {
	read, ok := storyReaders[name]
	if !ok {
		return nil, fmt.Errorf("dataset: %q is not a corpus of stories: want one of %v", name, StoryCorpora())
	}
	stories, err := read(dir)
	if err != nil {
		return nil, fmt.Errorf("dataset: %s: %w", name, err)
	}
	for i, s := range stories {
		if !utf8.ValidString(s) {
			return nil, fmt.Errorf("dataset: %s: story %d is not valid UTF-8: %.40q", name, i, s)
		}
	}
	return stories, nil
}

// readTinyStories is the reader of tinystories: the stories of the train
// file, then those of the valid file, which must be TinyStoriesValid, since the
// split counts them from the end (StoryParts).
func readTinyStories(dir string) ([]string, error) {
	var stories []string
	for _, name := range []string{"tinystories", "tinystories-valid"} {
		text, err := readText(dir, name)
		if err != nil {
			return nil, err
		}
		part := cutStories(text)
		if name == "tinystories-valid" && len(part) != TinyStoriesValid {
			return nil, fmt.Errorf("the valid file holds %d stories, want the %d of the pinned file, which the split counts from the end", len(part), TinyStoriesValid)
		}
		stories = append(stories, part...)
	}
	return stories, nil
}

// storySeparator separates two stories in the files of TinyStories, on a line
// of its own.
const storySeparator = "<|endoftext|>"

// cutStories cuts text at every storySeparator and returns the pieces trimmed
// of white space, those left empty dropped: slices of text, in order. Bytes
// that are not UTF-8 are neither white space nor part of the separator, so
// they stay in a story, where Stories finds them.
func cutStories(text string) []string {
	var stories []string
	for s := range strings.SplitSeq(text, storySeparator) {
		if s = strings.TrimSpace(s); s != "" {
			stories = append(stories, s)
		}
	}
	return stories
}

// readText returns the file of the fetch source name in dir as one string. It
// reads into a strings.Builder of the file's size, so the 2.2 GB of
// TinyStories' train file are in memory once, not twice as
// string(os.ReadFile(…)) would have them.
func readText(dir, name string) (string, error) {
	f, size, err := open(dir, name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var b strings.Builder
	b.Grow(int(size))
	if _, err := io.Copy(&b, f); err != nil {
		return "", err
	}
	return b.String(), nil
}

// open opens the file of the fetch source name in dir and returns it with its
// size; if it does not exist, the error says to fetch it.
func open(dir, name string) (*os.File, int64, error) {
	src, _ := fetch.Lookup(name) // TestStorySources in fetch pins the names
	f, err := os.Open(filepath.Join(dir, src.File))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, 0, fmt.Errorf("%w (run go run ./cmd/fetch %s)", err, name)
	}
	if err != nil {
		return nil, 0, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, 0, err
	}
	return f, st.Size(), nil
}

// readPolishStories is the reader of polishstories: its Story column, cleaned
// by cleanPolishStories.
func readPolishStories(dir string) ([]string, error) {
	f, size, err := open(dir, "polishstories")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := parquet.ReadStrings(f, size, "Story")
	if err != nil {
		return nil, err
	}
	return cleanPolishStories(raw), nil
}

// cleanPolishStories trims every story of white space, and drops those left
// empty and every copy of a story after its first. The file holds 8 such
// copies: the same prompt answered twice with the same story, in rows close
// together (Results, step 6).
func cleanPolishStories(raw []string) []string {
	seen := make(map[string]bool, len(raw))
	var stories []string
	for _, s := range raw {
		if s = strings.TrimSpace(s); s != "" && !seen[s] {
			seen[s] = true
			stories = append(stories, s)
		}
	}
	return stories
}

// The splits of the corpora of stories (D4 of tasks/08-tinystories.md).
const (
	// TinyStoriesValid is the number of stories in the valid file of
	// TinyStories V2: a constant of the pinned file, so a split of its token
	// file needs nothing but the starts of its segments.
	TinyStoriesValid = 27_630

	// StoryValFrac and StoryTestFrac are the shares of PolishStories'
	// stories in val and in test.
	StoryValFrac, StoryTestFrac = 0.05, 0.05
)

// StoryParts deals the n stories of the corpus of stories name, numbered in
// the order of Stories, into a train, a val and a test part (D4 of
// tasks/08-tinystories.md), each ascending:
//   - tinystories: train is every story of the train file, the first
//     n − TinyStoriesValid; the last TinyStoriesValid, the valid file's, are
//     dealt by Parts into val and test halves, with SplitSeed;
//   - polishstories: Parts with StoryValFrac, StoryTestFrac and SplitSeed.
//
// cmd/tokenize trains a tokenizer on the train stories and measures it on val
// before any token exists; StorySplit is the same parts as positions.
//
// Contract:
//   - every story of [0, n) is in exactly one part
//   - the same arguments give the same parts
//
// Errors, with nil parts: tinystories with fewer than TinyStoriesValid
// stories, which cannot end in the stories of its valid file. It is an error
// and not a panic since n comes from a file: cmd/tokenize reads the corpus, and
// recipe a token file.
//
// Panics if name is not a corpus of stories, or n < 0.
func StoryParts(name string, n int) (train, val, test []int, err error) {
	if !IsStoryCorpus(name) || n < 0 {
		panic(fmt.Sprintf("dataset: StoryParts: %q, n = %d: want a corpus of stories and n ≥ 0", name, n))
	}
	if name == "polishstories" {
		train, val, test = Parts(n, StoryValFrac, StoryTestFrac, SplitSeed)
		return train, val, test, nil
	}
	k := n - TinyStoriesValid // the stories of tinystories' train file
	if k < 0 {
		return nil, nil, nil, fmt.Errorf("dataset: %d stories of tinystories, want at least the %d of its valid file", n, TinyStoriesValid)
	}
	train = make([]int, k)
	for c := range train {
		train[c] = c
	}
	_, val, test = Parts(TinyStoriesValid, 0.5, 0.5, SplitSeed)
	for _, part := range [][]int{val, test} {
		for i := range part {
			part[i] += k
		}
	}
	return train, val, test, nil
}

// StorySplit splits the positions [0, total) of a token file of the corpus of
// stories name, whose segments are its stories in the order of Stories,
// segment c holding [starts[c], starts[c+1]): each part holds the positions of
// the stories that StoryParts deals to it (D4 of tasks/08-tinystories.md).
// TinyStories' train is then one run, and PolishStories' split is
// SegmentSplit's with StoryValFrac, StoryTestFrac and SplitSeed.
//
// Contract:
//   - every position of [0, total) is in exactly one part, and every story
//     lies whole in one part
//   - the same arguments give the same split
//   - a part is built from its stories, never from a list of its positions
//
// Errors are StoryParts's, for a token file of tinystories with too few
// segments. Panics if name is not a corpus of stories (StoryParts), and unless
// starts begins at 0, never decreases and ends at most at total, and is empty
// only if total = 0.
func StorySplit(name string, starts []int, total int) (Positions, error) {
	if err := checkStarts(starts, total); err != nil {
		panic("dataset: StorySplit: " + err.Error())
	}
	train, val, test, err := StoryParts(name, len(starts))
	if err != nil {
		return Positions{}, err
	}
	return Positions{
		Train: segmentRanges(starts, total, train),
		Val:   segmentRanges(starts, total, val),
		Test:  segmentRanges(starts, total, test),
	}, nil
}

// TinyStoriesPrompts returns the 44 evaluation prompts of the TinyStories paper,
// read from the file of the fetch source tinystories-prompts in dir (D15 of
// tasks/08-tinystories.md): story openings that stop mid-sentence, such as
// "…She was so weak she could", for a model to continue.
//
// Contract:
//   - the prompts in file order, each as its block holds it: the lines of the
//     block without their indentation of two spaces, joined by "\n", with the
//     line breaks at its end stripped and every other white space kept
//   - errors: a file that cannot be read (errors.Is(err, fs.ErrNotExist) if
//     cmd/fetch has not run, and the error then says to run it), and what
//     prompts refuses
func TinyStoriesPrompts(dir string) ([]string, error) {
	text, err := readText(dir, "tinystories-prompts")
	if err != nil {
		return nil, fmt.Errorf("dataset: tinystories-prompts: %w", err)
	}
	list, err := prompts(text)
	if err != nil {
		return nil, fmt.Errorf("dataset: tinystories-prompts: %w", err)
	}
	return list, nil
}

// prompts reads the YAML of the prompts' file, the part of YAML that it uses
// and no more: an optional "---" on the first line, empty lines, then a list
// whose every item is "- |-", a literal block with the strip indicator, on a
// line of its own and maybe with spaces after it. A block's lines are indented
// by two spaces, which are not part of the text, and a shorter line of spaces
// only is an empty line of the block. "|" keeps every other character of the
// lines as it is, spaces at either end included, and "-" strips the line
// breaks at the block's end.
//
// Errors: any other line, such as a block's line indented by fewer than two
// spaces, a scalar that is not "|-", or a line before the first item; more
// than two spaces before a block's first text, on its line or on an empty line
// above it, since YAML takes a block's indentation from that line, so they
// would not be text there; and a prompt that is not valid UTF-8.
func prompts(text string) ([]string, error) {
	var list []string
	var block []string // the lines of the item being read; nil before the first
	end := func() {
		if block != nil {
			list = append(list, strings.TrimRight(strings.Join(block, "\n"), "\n"))
		}
	}
	for i, line := range strings.Split(text, "\n") {
		switch {
		case i == 0 && line == "---": // the start of the document
		case block == nil && strings.TrimLeft(line, " ") == "":
		case strings.TrimRight(line, " ") == "- |-":
			end()
			block = []string{}
		case block != nil && strings.HasPrefix(line, "   ") && strings.Join(block, "") == "": // no text yet
			return nil, fmt.Errorf("line %d, %.40q: more than two spaces before a block's first text, which YAML would read as its indentation", i+1, line)
		case block != nil && strings.HasPrefix(line, "  "):
			block = append(block, line[2:])
		case block != nil && strings.TrimLeft(line, " ") == "":
			block = append(block, "")
		default:
			return nil, fmt.Errorf("line %d, %.40q: want \"- |-\" or a line of its block, indented by two spaces", i+1, line)
		}
	}
	end()
	for i, p := range list {
		if !utf8.ValidString(p) {
			return nil, fmt.Errorf("prompt %d is not valid UTF-8: %.40q", i, p)
		}
	}
	return list, nil
}
