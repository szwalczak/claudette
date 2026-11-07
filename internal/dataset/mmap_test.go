//go:build darwin || linux

package dataset_test

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/testutil"
)

// sink keeps the compiler from dropping a read whose value nothing uses.
var sink int

// fault runs f with a fault turned into a panic (debug.SetPanicOnFault), and
// returns the address that faulted, if one did. Any other panic goes on.
func fault(f func()) (addr uintptr, faulted bool) {
	defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
	defer func() {
		if r := recover(); r != nil {
			e, ok := r.(interface{ Addr() uintptr })
			if !ok {
				panic(r)
			}
			addr, faulted = e.Addr(), true
		}
	}()
	f()
	return 0, false
}

// TestMappedIDsAreTheFile: the ids of a mapped file are its mapping, not a
// copy. A write to one faults at that id's address, since the mapping is read
// only, and after Close a read faults too, since Close unmapped them.
func TestMappedIDsAreTheFile(t *testing.T) {
	f, err := dataset.MapTokens(writeFile(t, smallFile()))
	if err != nil {
		t.Fatal(err)
	}
	ids := f.IDs
	if addr, ok := fault(func() { ids[1] = 7 }); !ok || addr != uintptr(unsafe.Pointer(&ids[1])) {
		t.Errorf("a write to id 1 faulted %v at %#x, want at %p", ok, addr, &ids[1])
	}
	if ids[1] != 299 {
		t.Errorf("id 1 is %d after the write, want the file's 299", ids[1])
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, ok := fault(func() { sink += int(ids[0]) }); !ok {
		t.Error("a read after Close did not fault")
	}
}

// TestReplacedUnderTheMapping: why a token file that may be mapped is replaced
// by a rename (D5 of tasks/08-tinystories.md). When cli.ReplaceFile writes a
// shorter file under its name, the old mapping keeps its file whole, and every
// id reads as before. When the file is truncated and rewritten in place, as
// cli.WriteFile and os.WriteFile do, the pages past its new end leave the
// mapping, and reading one faults.
func TestReplacedUnderTheMapping(t *testing.T) {
	big := dataset.Tokens{V: 1024, Starts: []int{0}, IDs: make([]uint16, 1<<16)} // 128 kB: 8 pages of 16 kB, 32 of 4 kB
	want := 0
	for i := range big.IDs {
		big.IDs[i] = uint16(i % 1024)
		want += i % 1024
	}
	writeTokens := func(tok dataset.Tokens) func(io.Writer) error {
		return func(w io.Writer) error { return dataset.WriteTokens(w, tok) }
	}
	for _, tt := range []struct {
		name    string
		replace func(string, func(io.Writer) error) error
		faults  bool
	}{{"renamed", cli.ReplaceFile, false}, {"in place", cli.WriteFile, true}} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "f.tok")
			if err := cli.ReplaceFile(path, writeTokens(big)); err != nil {
				t.Fatal(err)
			}
			f, err := dataset.MapTokens(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if err := tt.replace(path, writeTokens(smallTokens)); err != nil {
				t.Fatal(err)
			}
			sum := 0
			_, faulted := fault(func() {
				for _, id := range f.IDs {
					sum += int(id)
				}
			})
			if faulted != tt.faults || !faulted && sum != want {
				t.Errorf("reading the old ids faulted %v, want %v; their sum %d, want %d", faulted, tt.faults, sum, want)
			}
			if now := mapAsRead(t, path); !same(now, smallTokens) {
				t.Errorf("the new file maps as %+v, want %+v", now, smallTokens)
			}
		})
	}
}

// memoryChild names the environment variable that makes TestMappedMemory a
// child process: "<how>:<path>".
const memoryChild = "LLM_MEMORY_CHILD"

// maxRSS returns the peak resident size of the process so far, in bytes:
// getrusage(2)'s ru_maxrss, which darwin gives in bytes and linux in KiB.
func maxRSS(t *testing.T) int64 {
	t.Helper()
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS == "linux" {
		return ru.Maxrss << 10
	}
	return int64(ru.Maxrss)
}

// TestMappedMemory is the experiment of step 5 of tasks/08-tinystories.md: what
// a token file of 10⁸ ids (200 MB) costs in memory, read whole. Each way runs in
// a process of its own, since ru_maxrss is a peak and never comes down. A child
// measures its peak before it opens the file and after it has read every id.
//
//   - mapped: MapTokens, whose check of the ids touches every page
//   - read: ReadTokens, whose ids are the bytes that io.ReadAll read
//   - as before: the way of phases 6 and 7, the file read, its ids as []int,
//     and the []uint16 that a corpus holds
//
// The mapped file grows the peak by its size (derivation 8), and the way before
// by about six times it.
func TestMappedMemory(t *testing.T) {
	if how, path, ok := strings.Cut(os.Getenv(memoryChild), ":"); ok {
		memoryOf(t, how, path)
		return
	}
	testutil.Experiment(t)
	const n = 100_000_000
	tok := dataset.Tokens{V: 1024, Starts: []int{0}, IDs: make([]uint16, n)}
	sum := 0
	for i := range tok.IDs {
		tok.IDs[i] = uint16(i % 1024)
		sum += i % 1024
	}
	path := filepath.Join(t.TempDir(), "big.tok")
	start := time.Now()
	if err := cli.ReplaceFile(path, func(w io.Writer) error { return dataset.WriteTokens(w, tok) }); err != nil {
		t.Fatal(err)
	}
	size := int64(56 + 8 + 2*n)
	t.Logf("wrote %d ids, %d bytes, in %v", n, size, time.Since(start).Round(time.Millisecond))

	for _, how := range []string{"mapped", "read", "as before"} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestMappedMemory$")
		cmd.Env = append(os.Environ(), memoryChild+"="+how+":"+path)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s: %v\n%s", how, err, out)
		}
		var before, after, got int64
		var took time.Duration
		found := false
		for line := range strings.Lines(string(out)) {
			if _, err := fmt.Sscanf(line, "memory %d %d %d %d", &before, &after, &got, &took); err == nil {
				found = true
			}
		}
		if !found || got != int64(sum) {
			t.Fatalf("%s: no line of memory, or a sum other than %d:\n%s", how, sum, out)
		}
		grew := float64(after-before) / float64(size)
		t.Logf("%-9s peak %4d MB before, %5d MB after: grew %.2f times the file; open and read in %v",
			how, before>>20, after>>20, grew, took.Round(time.Millisecond))
		if how == "mapped" && !(grew > 0.9 && grew < 1.1) {
			t.Errorf("a mapped file grew the peak by %.2f times its size, want 1", grew)
		}
	}
}

// memoryOf is the child of TestMappedMemory: it opens the token file at path
// the way how names, reads every id, and prints its peak resident size before
// and after, the sum of the ids and the time it took.
func memoryOf(t *testing.T, how, path string) {
	before := maxRSS(t)
	start := time.Now()
	var ids []uint16
	switch how {
	case "mapped":
		f, err := dataset.MapTokens(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		ids = f.IDs
	case "read", "as before":
		file, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer file.Close()
		tok, err := dataset.ReadTokens(file)
		if err != nil {
			t.Fatal(err)
		}
		ids = tok.IDs
		if how == "as before" {
			ids = dataset.Uint16s(dataset.Ints(ids)) // ReadTokens gave []int, and recipe converted them
		}
	default:
		t.Fatalf("unknown way %q", how)
	}
	sum := 0
	for _, id := range ids {
		sum += int(id)
	}
	took := time.Since(start)
	fmt.Printf("memory %d %d %d %d\n", before, maxRSS(t), sum, took)
}
