package fetch

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
)

func TestEnsure(t *testing.T) {
	good := bytes.Repeat([]byte("hello, corpus\n"), 5000) // 70 KB: more than one write of io.Copy's 32 KB
	sum := sha256.Sum256(good)
	goodSum := hex.EncodeToString(sum[:])

	tests := []struct {
		name         string
		existing     []byte // nil: no file before the call
		status       int
		body         []byte
		chunked      bool // the server announces no length
		wantErr      bool
		wantDownload bool
		wantRequests int32
		wantContent  []byte // nil: file must not exist after the call
		wantProgress bool   // progress is told of the whole body
	}{
		{name: "fresh download", status: 200, body: good, wantDownload: true, wantRequests: 1, wantContent: good, wantProgress: true},
		{name: "no length announced", status: 200, body: good, chunked: true, wantDownload: true, wantRequests: 1, wantContent: good, wantProgress: true},
		{name: "up to date skips network", existing: good, status: 200, body: good, wantContent: good},
		{name: "corrupt file is replaced", existing: []byte("garbage"), status: 200, body: good, wantDownload: true, wantRequests: 1, wantContent: good, wantProgress: true},
		{name: "checksum mismatch leaves nothing", status: 200, body: []byte("tampered"), wantErr: true, wantRequests: 1, wantProgress: true},
		{name: "http error", status: 404, wantErr: true, wantRequests: 1},
		{name: "failed download keeps old file", existing: []byte("garbage"), status: 500, wantErr: true, wantRequests: 1, wantContent: []byte("garbage")},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				if !tt.chunked {
					w.Header().Set("Content-Length", strconv.Itoa(len(tt.body)))
				}
				w.WriteHeader(tt.status)
				if tt.chunked {
					w.(http.Flusher).Flush() // the header goes out before the body's length is known
				}
				w.Write(tt.body)
			}))
			defer srv.Close()

			dir := t.TempDir()
			src := Source{Name: "test", URL: srv.URL, File: "corpus.txt", SHA256: goodSum}
			dest := filepath.Join(dir, src.File)
			if tt.existing != nil {
				if err := os.WriteFile(dest, tt.existing, 0o644); err != nil {
					t.Fatal(err)
				}
			}

			type call struct{ done, total int64 }
			var calls []call
			downloaded, err := Ensure(context.Background(), srv.Client(), dir, src, func(done, total int64) {
				calls = append(calls, call{done, total})
			})

			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, wantErr %v", err, tt.wantErr)
			}
			if downloaded != tt.wantDownload {
				t.Errorf("downloaded = %v, want %v", downloaded, tt.wantDownload)
			}
			if got := requests.Load(); got != tt.wantRequests {
				t.Errorf("requests = %d, want %d", got, tt.wantRequests)
			}
			content, err := os.ReadFile(dest)
			switch {
			case tt.wantContent == nil && !errors.Is(err, fs.ErrNotExist):
				t.Errorf("file should not exist, got err = %v", err)
			case tt.wantContent != nil && !bytes.Equal(content, tt.wantContent):
				t.Errorf("content = %q, want %q", content, tt.wantContent)
			}
			if _, err := os.Stat(dest + ".part"); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf(".part file left behind")
			}

			if !tt.wantProgress {
				if len(calls) > 0 {
					t.Errorf("progress called %d times, want never", len(calls))
				}
				return
			}
			total := int64(len(tt.body))
			if tt.chunked {
				total = -1
			}
			for i, c := range calls {
				if c.total != total || c.done <= 0 || i > 0 && c.done < calls[i-1].done {
					t.Errorf("progress call %d of %v: want the bytes so far, never decreasing, of a total of %d", i, calls, total)
				}
			}
			if len(calls) == 0 || calls[len(calls)-1].done != int64(len(tt.body)) {
				t.Errorf("progress calls %v, want the last at %d bytes", calls, len(tt.body))
			}
		})
	}
}

// TestSources catches typos in the registry: duplicate names or files, and
// checksums that are not 64 hex characters.
func TestSources(t *testing.T) {
	names := map[string]bool{}
	files := map[string]bool{}
	for _, s := range Sources {
		if names[s.Name] || files[s.File] {
			t.Errorf("%s: duplicate name or file", s.Name)
		}
		names[s.Name], files[s.File] = true, true
		if b, err := hex.DecodeString(s.SHA256); err != nil || len(b) != sha256.Size {
			t.Errorf("%s: malformed SHA256 %q", s.Name, s.SHA256)
		}
		if got, ok := Lookup(s.Name); !ok || got != s {
			t.Errorf("Lookup(%q) = %v, %v", s.Name, got, ok)
		}
	}
	if got, ok := Lookup("no such source"); ok {
		t.Errorf("Lookup of an unknown name = %v, true; want false", got)
	}
}

// TestStorySources: the four files of D3 of tasks/08-tinystories.md, under
// the names and files that dataset and the plan's later steps read.
func TestStorySources(t *testing.T) {
	for name, file := range map[string]string{
		"tinystories":         "tinystories-v2-train.txt",
		"tinystories-valid":   "tinystories-v2-valid.txt",
		"tinystories-prompts": "tinystories-prompts.yaml",
		"polishstories":       "polishstories.parquet",
	} {
		s, ok := Lookup(name)
		if !ok || s.File != file || !strings.HasPrefix(s.URL, huggingFace) || strings.Contains(s.URL, " ") {
			t.Errorf("Lookup(%q) = %+v, %v; want the file %s, from Hugging Face, with no space in its URL", name, s, ok, file)
		}
	}
}

// TestGPT2Sources: D2's table of tasks/10-gpt2.md, each name's file and URL,
// written out in full: GPT-2's four files at the one revision D2 names, a
// commit and not a branch, and LAMBADA from OpenAI.
func TestGPT2Sources(t *testing.T) {
	const repo = "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/"
	for _, tt := range []struct{ name, file, url string }{
		{"gpt2", "gpt2-124m.safetensors", repo + "model.safetensors"},
		{"gpt2-vocab", "gpt2-vocab.json", repo + "vocab.json"},
		{"gpt2-merges", "gpt2-merges.txt", repo + "merges.txt"},
		{"gpt2-config", "gpt2-config.json", repo + "config.json"},
		{"lambada", "lambada-test.jsonl", "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl"},
	} {
		if s, ok := Lookup(tt.name); !ok || s.File != tt.file || s.URL != tt.url {
			t.Errorf("Lookup(%q) = %+v, %v; want the file %s from %s", tt.name, s, ok, tt.file, tt.url)
		}
	}
}

// TestOASSTSource: D3 of tasks/12-finetune.md, written out in full: OASST1's
// ready trees at the revision the plan names, a commit and not a branch,
// stored under the name the review gave the file, with the checksum it
// checked.
func TestOASSTSource(t *testing.T) {
	want := Source{
		Name:   "oasst1",
		URL:    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/2023-04-12_oasst_ready.trees.jsonl.gz",
		File:   "oasst1-ready-trees.jsonl.gz",
		SHA256: "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7",
	}
	if s, ok := Lookup("oasst1"); !ok || s != want {
		t.Errorf("Lookup(%q) = %+v, %v; want %+v", "oasst1", s, ok, want)
	}
}
