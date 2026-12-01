// Command fetch downloads the project's datasets and verifies their checksums.
// Files that are already present and intact are not downloaded again. A large
// download prints a line of progress to stderr every 100 MB
// (tasks/08-tinystories.md).
//
// Usage:
//
//	go run ./cmd/fetch                 # all sources
//	go run ./cmd/fetch shakespeare     # selected sources
//	go run ./cmd/fetch -list           # show available sources
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"

	"tolk/internal/fetch"
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("fetch: ")
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	dir := flag.String("dir", "data", "directory to store datasets in")
	list := flag.Bool("list", false, "list available sources and exit")
	flag.Parse()

	if *list {
		for _, s := range fetch.Sources {
			fmt.Printf("%-20s %s\n", s.Name, s.URL)
		}
		return nil
	}

	sources := fetch.Sources
	if flag.NArg() > 0 {
		sources = nil
		for _, name := range flag.Args() {
			s, ok := fetch.Lookup(name)
			if !ok {
				return fmt.Errorf("unknown source %q (see -list)", name)
			}
			sources = append(sources, s)
		}
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	for _, s := range sources {
		downloaded, err := fetch.Ensure(ctx, http.DefaultClient, *dir, s, progress(os.Stderr, s.Name, progressStep))
		if err != nil {
			return err
		}
		status := "up to date"
		if downloaded {
			status = "downloaded"
		}
		fmt.Printf("%-20s %-10s %s\n", s.Name, status, filepath.Join(*dir, s.File))
	}
	return nil
}

// progressStep is how many bytes of a download pass between two lines of
// progress: TinyStories' train file of 2,124 MB prints 21 lines, and a file
// smaller than this prints none.
const progressStep = 100 << 20

// progress returns the function that fetch.Ensure tells of a download's bytes.
// It writes a line to w each time the bytes so far pass another multiple of
// step, "tinystories          1,200 of 2,124 MB (56%)", or without the total
// and its share when the server announced no length (total < 0). A write
// that fails is ignored: the line is only a sign of life.
func progress(w io.Writer, name string, step int64) func(done, total int64) {
	var printed int64 // the multiples of step printed so far
	return func(done, total int64) {
		if done/step <= printed {
			return
		}
		printed = done / step
		if total < 0 {
			fmt.Fprintf(w, "%-20s %s MB\n", name, megabytes(done))
			return
		}
		// total ≥ done ≥ step here: the transport reads no more than the length announced
		fmt.Fprintf(w, "%-20s %s of %s MB (%d%%)\n", name, megabytes(done), megabytes(total), done*100/total)
	}
}

// megabytes returns n bytes in whole MB of 2²⁰ bytes, rounded down, with a
// comma between groups of three digits.
func megabytes(n int64) string {
	s := fmt.Sprint(n >> 20)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}
