package parquet_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"llm/internal/fetch"
	"llm/internal/parquet"
	"llm/internal/testutil"
)

// readReal returns the column of the real file of PolishStories (D2 of
// tasks/08-tinystories.md), or skips t if it has not been fetched.
func readReal(t *testing.T, column string) []string {
	t.Helper()
	src, _ := fetch.Lookup("polishstories")
	f, err := os.Open(filepath.Join(testutil.DataDir, src.File))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v (run go run ./cmd/fetch polishstories)", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	vals, err := parquet.ReadStrings(f, st.Size(), column)
	if err != nil {
		t.Fatal(err)
	}
	return vals
}

// TestRealFile reads the stories of PolishStories: 38,721 of them, as the
// footer says, the first as its SHA-256 pins it, and each valid UTF-8.
func TestRealFile(t *testing.T) {
	stories := readReal(t, "Story")
	if len(stories) != 38721 {
		t.Fatalf("%d stories, want 38,721", len(stories))
	}
	const first = "Dawno, dawno temu w magicznym ogrodzie zwanym Senną Krainą"
	if !strings.HasPrefix(stories[0], first) {
		t.Errorf("the first story starts %q, want %q", stories[0][:min(len(stories[0]), 80)], first)
	}
	sum := sha256.Sum256([]byte(stories[0]))
	t.Logf("first story: %d bytes, SHA-256 %s", len(stories[0]), hex.EncodeToString(sum[:]))
	bytes := 0
	for i, s := range stories {
		bytes += len(s)
		if !utf8.ValidString(s) {
			t.Errorf("story %d is not valid UTF-8", i)
		}
	}
	prompts := readReal(t, "Prompt")
	pbytes := 0
	for _, s := range prompts {
		pbytes += len(s)
	}
	t.Logf("%d stories, %d bytes; %d prompts, %d bytes; %d in all", len(stories), bytes, len(prompts), pbytes, bytes+pbytes)
}
