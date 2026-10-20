// Command fetch downloads the project's datasets and verifies their checksums.
// Files that are already present and intact are not downloaded again.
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
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"

	"llm/internal/fetch"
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
			fmt.Printf("%-12s %s\n", s.Name, s.URL)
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
		downloaded, err := fetch.Ensure(ctx, http.DefaultClient, *dir, s)
		if err != nil {
			return err
		}
		status := "up to date"
		if downloaded {
			status = "downloaded"
		}
		fmt.Printf("%-12s %-10s %s\n", s.Name, status, filepath.Join(*dir, s.File))
	}
	return nil
}
