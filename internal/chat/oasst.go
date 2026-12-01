package chat

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
)

// OASST1's conversations (D3 of tasks/12-finetune.md): the English best path
// of each of its ready trees, and their split by tree.

// OASST is the name of the corpus of OASST1's conversations, as cmd/tokenize
// and the recipe name it (D10 of tasks/12-finetune.md). Its file is the fetch
// source oasst1.
const OASST = "oasst"

// ValFrac and TestFrac are the shares of OASST1's trees in val and in test
// (D3 of tasks/12-finetune.md).
const ValFrac, TestFrac = 0.05, 0.05

// Tree is one of OASST1's message trees, read as a conversation (D3 of
// tasks/12-finetune.md).
type Tree struct {
	ID           string       // its message_tree_id
	Conversation Conversation // its English best path
}

// message is a message of OASST1's ready trees, with only the fields read
// (D3). Every other field of the file, its labels and emojis among them, is
// skipped by encoding/json.
type message struct {
	Role    string    `json:"role"` // "prompter" or "assistant"
	Text    string    `json:"text"`
	Lang    string    `json:"lang"`
	Rank    *int      `json:"rank"` // 0 the best of its siblings; null if unranked
	Deleted bool      `json:"deleted"`
	Review  *bool     `json:"review_result"` // false if its review rejected it; null if none
	Replies []message `json:"replies"`
}

// tree is a line of the ready trees' file: a tree's id and its first message,
// the prompt, whose replies hold the rest. Its tree_state is not read, since
// the file holds ready trees alone.
type tree struct {
	ID     string  `json:"message_tree_id"`
	Prompt message `json:"prompt"`
}

// The roles of the file.
const (
	prompter  = "prompter"
	assistant = "assistant"
)

// ReadOASST reads OASST1's ready trees from r, decompressed, one JSON object
// a line, and returns the English best path of each tree that has one, in the
// order of the file (D3 of tasks/12-finetune.md):
//   - a message is a candidate unless it is deleted or its review rejected it
//     (review_result false; null passes): the ready trees still hold such
//     messages;
//   - the best path starts at the prompt, if it is a candidate, and takes at
//     each message its best reply: of the candidates, the one of the lowest
//     rank, a ranked one before an unranked one, and of equals the first in
//     the file. It ends at a message with no candidate reply;
//   - a path that ends on the user's turn drops it, since it has no reply to
//     learn;
//   - a tree gives no conversation if its path then holds no reply, or if a
//     message on it is not English (lang "en"). A message in another language
//     drops the whole path, not only the turns after it.
//
// One conversation a tree: the other branches would repeat the tree's opening
// question. The texts are verbatim: no normalization (D3).
//
// Contract:
//   - every conversation opens with the user's turn, alternates and ends on a
//     reply, so it has an even number of turns, at least two
//   - each Tree is a line of the file, with its message_tree_id; no id twice
//   - the same file gives the same trees
//
// Errors, with nil trees, name the line, counted from 1: a line that is not
// one JSON object of a tree (an empty line included); a tree without an id,
// or with the id of an earlier line; a message of any tree, English or not,
// whose role is neither "prompter" nor "assistant", or is not the other role
// than its parent's, or a prompt that is not the prompter's; and an error of r.
func ReadOASST(r io.Reader) ([]Tree, error) {
	br := bufio.NewReader(r) // a line can be far longer than a bufio.Scanner's limit
	var trees []Tree
	first := map[string]int{} // the line of each tree's id
	for n := 1; ; n++ {
		line, err := br.ReadBytes('\n')
		if err != nil && err != io.EOF { // a line cut by the error is not the file's
			return nil, fmt.Errorf("chat: ReadOASST: line %d: %w", n, err)
		}
		if len(line) > 0 {
			var t tree
			switch err := json.Unmarshal(line, &t); {
			case err != nil:
				return nil, fmt.Errorf("chat: ReadOASST: line %d: %w", n, err)
			case t.ID == "":
				return nil, fmt.Errorf("chat: ReadOASST: line %d: a tree without message_tree_id", n)
			case first[t.ID] != 0:
				return nil, fmt.Errorf("chat: ReadOASST: line %d: the tree %s, already on line %d", n, t.ID, first[t.ID])
			}
			first[t.ID] = n
			if err := checkRoles(&t.Prompt, 0); err != nil {
				return nil, fmt.Errorf("chat: ReadOASST: line %d: the tree %s: %w", n, t.ID, err)
			}
			if c := bestPath(&t.Prompt); c != nil {
				trees = append(trees, Tree{t.ID, c})
			}
		}
		if err == io.EOF {
			return trees, nil
		}
	}
}

// checkRoles returns an error if m, a message at depth d of its tree (0 for
// the prompt), or any message under it, has a role other than the one its
// depth wants: the prompter's at even depths, the assistant's at odd ones.
func checkRoles(m *message, d int) error {
	want := prompter
	if d%2 == 1 {
		want = assistant
	}
	if m.Role != want {
		return fmt.Errorf("a message of role %q at depth %d, want %q", m.Role, d, want)
	}
	for i := range m.Replies {
		if err := checkRoles(&m.Replies[i], d+1); err != nil {
			return err
		}
	}
	return nil
}

// candidate reports whether m may lie on a best path: it is not deleted, and
// its review did not reject it.
func candidate(m *message) bool {
	return !m.Deleted && (m.Review == nil || *m.Review)
}

// best returns the reply of rs that a best path takes, or nil if none is a
// candidate: of the candidates, the one of the lowest rank, a ranked one
// before an unranked one, and of equals the first in rs.
func best(rs []message) *message {
	var b *message
	for i := range rs {
		r := &rs[i]
		if candidate(r) && (b == nil || r.Rank != nil && (b.Rank == nil || *r.Rank < *b.Rank)) {
			b = r
		}
	}
	return b
}

// bestPath returns the English best path from the prompt p as a conversation,
// or nil if it has none, by ReadOASST's rules. checkRoles has passed, so the
// roles alternate from the prompter's.
func bestPath(p *message) Conversation {
	if !candidate(p) {
		return nil
	}
	var path []*message
	for m := p; m != nil; m = best(m.Replies) {
		path = append(path, m)
	}
	if len(path)%2 == 1 { // it ends on the user's turn
		path = path[:len(path)-1]
	}
	if len(path) == 0 {
		return nil
	}
	c := make(Conversation, len(path))
	for i, m := range path {
		if m.Lang != "en" {
			return nil
		}
		c[i] = Turn{Role(i % 2), m.Text} // User at even i, Assistant at odd
	}
	return c
}

// LoadOASST reads OASST1's ready trees from dir, where cmd/fetch stores the
// fetch source oasst1, gzipped, and returns ReadOASST's trees.
//
// Errors: the file cannot be read (errors.Is(err, fs.ErrNotExist) if cmd/fetch
// has not run, and the error then says to run it); it is not gzip, or its
// stream is cut or fails its checksum; and ReadOASST's. No checksum of the
// file itself: that is fetch.Ensure's job.
func LoadOASST(dir string) ([]Tree, error) {
	src, _ := fetch.Lookup("oasst1") // TestLoadOASST pins the name
	f, err := os.Open(filepath.Join(dir, src.File))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("chat: LoadOASST: %w (run go run ./cmd/fetch oasst1)", err)
	}
	if err != nil {
		return nil, fmt.Errorf("chat: LoadOASST: %w", err)
	}
	defer f.Close()
	z, err := gzip.NewReader(f)
	if err != nil {
		return nil, fmt.Errorf("chat: LoadOASST: %s: %w", src.File, err)
	}
	return ReadOASST(z)
}

// Parts deals n trees, numbered in the order of ReadOASST, into a train, a val
// and a test part (D3 of tasks/12-finetune.md): dataset.Parts with ValFrac,
// TestFrac and dataset.SplitSeed, a permutation of the trees by a fixed seed,
// drawn before any model sees them. A tree is one conversation, so the split
// is by tree, and no tree's question is in two parts.
//
// Contract: dataset.Parts's. Panics unless n ≥ 0.
func Parts(n int) (train, val, test []int) {
	return dataset.Parts(n, ValFrac, TestFrac, dataset.SplitSeed)
}
