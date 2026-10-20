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
	"sync/atomic"
	"testing"
)

func TestEnsure(t *testing.T) {
	good := []byte("hello, corpus\n")
	sum := sha256.Sum256(good)
	goodSum := hex.EncodeToString(sum[:])

	tests := []struct {
		name         string
		existing     []byte // nil: no file before the call
		status       int
		body         []byte
		wantErr      bool
		wantDownload bool
		wantRequests int32
		wantContent  []byte // nil: file must not exist after the call
	}{
		{name: "fresh download", status: 200, body: good, wantDownload: true, wantRequests: 1, wantContent: good},
		{name: "up to date skips network", existing: good, status: 200, body: good, wantContent: good},
		{name: "corrupt file is replaced", existing: []byte("garbage"), status: 200, body: good, wantDownload: true, wantRequests: 1, wantContent: good},
		{name: "checksum mismatch leaves nothing", status: 200, body: []byte("tampered"), wantErr: true, wantRequests: 1},
		{name: "http error", status: 404, wantErr: true, wantRequests: 1},
		{name: "failed download keeps old file", existing: []byte("garbage"), status: 500, wantErr: true, wantRequests: 1, wantContent: []byte("garbage")},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				w.WriteHeader(tt.status)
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

			downloaded, err := Ensure(context.Background(), srv.Client(), dir, src)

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
}
