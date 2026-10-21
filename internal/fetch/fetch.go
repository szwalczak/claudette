// Package fetch downloads datasets into a local directory and verifies every
// file against a pinned SHA-256 checksum, so all experiments run on
// byte-identical data. The plan is in tasks/00-foundation.md.
package fetch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
)

// Source is a single downloadable file.
type Source struct {
	Name   string // short identifier used on the command line
	URL    string
	File   string // file name inside the data directory
	SHA256 string // hex-encoded checksum of the exact bytes we expect
}

// Sources lists every dataset the project uses. Files are stored verbatim;
// cleaning (license headers, CRLF line endings) happens when a corpus is loaded.
var Sources = []Source{
	{
		Name:   "shakespeare",
		URL:    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
		File:   "tinyshakespeare.txt",
		SHA256: "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
	},
	{
		Name:   "pan-tadeusz",
		URL:    "https://wolnelektury.pl/media/book/txt/pan-tadeusz.txt",
		File:   "pan-tadeusz.txt",
		SHA256: "32832b6e224a3a7429346aeab13033075d95e416bf7d7191461d9184cb15bd82",
	},
}

// Lookup returns the source registered under name.
func Lookup(name string) (Source, bool) {
	for _, s := range Sources {
		if s.Name == name {
			return s, true
		}
	}
	return Source{}, false
}

// Ensure makes dir/src.File exist with exactly the bytes src.SHA256 describes.
//
// Contract:
//   - file present with a matching checksum: no network access, returns false
//   - otherwise the file is downloaded to "<file>.part", checked, and renamed
//     into place only if the checksum matches; returns true
//   - on any error (non-200 status, checksum mismatch, I/O) the destination is
//     left as it was and no ".part" file remains
func Ensure(ctx context.Context, client *http.Client, dir string, src Source) (downloaded bool, err error) {
	dest := filepath.Join(dir, src.File)
	sum, err := fileSHA256(dest)
	switch {
	case err == nil && sum == src.SHA256:
		return false, nil
	case err != nil && !errors.Is(err, fs.ErrNotExist):
		return false, err
	}

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return false, err
	}
	if err := download(ctx, client, src, dest); err != nil {
		return false, fmt.Errorf("%s: %w", src.Name, err)
	}
	return true, nil
}

// download streams src.URL into dest+".part" while hashing it, then renames
// the part file to dest if the checksum matches. The part file is removed on
// every failure path.
func download(ctx context.Context, client *http.Client, src Source, dest string) (err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, src.URL, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", src.URL, resp.Status)
	}

	part := dest + ".part"
	f, err := os.Create(part)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(part)
		}
	}()

	h := sha256.New()
	if _, err = io.Copy(io.MultiWriter(f, h), resp.Body); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != src.SHA256 {
		return fmt.Errorf("checksum mismatch: got %s, want %s", got, src.SHA256)
	}
	return os.Rename(part, dest)
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
