// Command plot draws a CSV table of numbers as an SVG line chart: the first
// column is x, and every other column is a line, named in the legend by its
// header (D10 in tasks/04-mlp.md). NaN and ±Inf values break a line. -cols
// names the columns to draw instead, comma-separated, in the order of their
// colors (D10 in tasks/05-deep.md).
//
// Usage:
//
//	go run ./cmd/plot [flags] file.csv
//
// The chart goes to -o, by default the CSV's path with the extension .svg.
// -title is drawn above the chart, -x under the x axis (by default the header
// of the first column) and -y beside the y axis. For example, the loss curve
// of phase 3's neural bigram, and the losses and the gradient norms of a log
// of cmd/mlp:
//
//	go run ./cmd/bigram -model neural -csv loss.csv
//	go run ./cmd/plot -title 'Neural bigram' -y 'loss (nats)' loss.csv
//	go run ./cmd/mlp -csv log.csv
//	go run ./cmd/plot -cols batch,train,val -y 'loss (nats)' -o loss.svg log.csv
//	go run ./cmd/plot -cols norm,max_norm -y 'gradient norm' -o norm.svg log.csv
package main

import (
	"bytes"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"tolk/internal/plot"
)

// config holds the flag values and the argument.
type config struct {
	in, out        string // the CSV file, and the SVG file ("": in with .svg)
	title          string
	xLabel, yLabel string // "" for xLabel: the header of the first column
	cols           string // the columns to draw, comma-separated; "": all but the first
}

func main() {
	var cfg config
	flag.StringVar(&cfg.out, "o", "", "the SVG file to write (default: the CSV file with the extension .svg)")
	flag.StringVar(&cfg.title, "title", "", "title of the chart")
	flag.StringVar(&cfg.xLabel, "x", "", "label of the x axis (default: the header of the first column)")
	flag.StringVar(&cfg.yLabel, "y", "", "label of the y axis")
	flag.StringVar(&cfg.cols, "cols", "", "the columns to draw, comma-separated, in this order (default: every column but the first)")
	flag.Usage = func() {
		fmt.Fprintln(flag.CommandLine.Output(), "usage: plot [flags] file.csv")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 1 {
		flag.Usage()
		os.Exit(2)
	}
	cfg.in = flag.Arg(0)
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "plot:", err)
		os.Exit(2)
	}
}

// run draws the CSV file cfg.in as a line chart into cfg.out, and reports
// the file written and what it holds to w. The chart is drawn in memory
// first, so a CSV that cannot be drawn leaves no file behind. It returns an
// error for a CSV that cannot be read, a -cols that pick rejects, more lines
// than plot.Lines has colors, an output that is the input file under any
// name, or a failed write.
func run(w io.Writer, cfg config) error {
	out := cfg.out
	if out == "" {
		out = strings.TrimSuffix(cfg.in, filepath.Ext(cfg.in)) + ".svg"
	}
	// A missing input is left to os.Open, for its error.
	if in, err := os.Stat(cfg.in); err == nil {
		if o, err := os.Stat(out); err == nil && os.SameFile(in, o) {
			return fmt.Errorf("the chart would overwrite its CSV file %s: name another with -o", cfg.in)
		}
	}
	f, err := os.Open(cfg.in)
	if err != nil {
		return err
	}
	header, cols, err := plot.ReadCSV(f)
	f.Close() // only read: no error to lose
	if err != nil {
		return fmt.Errorf("%s: %w", cfg.in, err)
	}
	xLabel := cfg.xLabel
	if xLabel == "" {
		xLabel = header[0]
	}
	series, err := pick(header, cols, cfg.cols)
	if err != nil {
		return fmt.Errorf("%s: %w", cfg.in, err)
	}
	var svg bytes.Buffer
	if err := plot.Lines(&svg, cfg.title, xLabel, cfg.yLabel, cols[0], series); err != nil {
		return fmt.Errorf("%s: %w", cfg.in, err)
	}
	if err := os.WriteFile(out, svg.Bytes(), 0o644); err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "%s: %d lines of %d points\n", out, len(series), len(cols[0]))
	return err
}

// pick returns the lines to draw from the columns cols under header: every
// column but the first if list is "", or else those that list names,
// comma-separated, in its order (the first column of a name that the header
// repeats). It returns an error for a name that is not in the header, that of
// the first column, which is x, or a name given twice.
func pick(header []string, cols [][]float64, list string) ([]plot.Series, error) {
	if list == "" {
		series := make([]plot.Series, len(header)-1)
		for k := range series {
			series[k] = plot.Series{Name: header[k+1], Y: cols[k+1]}
		}
		return series, nil
	}
	names := strings.Split(list, ",")
	var series []plot.Series
	for k, name := range names {
		j := slices.Index(header, name)
		switch {
		case j < 0:
			return nil, fmt.Errorf("-cols: no column %q, want one of %s", name, strings.Join(header[1:], ","))
		case j == 0:
			return nil, fmt.Errorf("-cols: %q is the first column, the x axis", name)
		case slices.Contains(names[:k], name):
			return nil, fmt.Errorf("-cols: %q twice", name)
		}
		series = append(series, plot.Series{Name: name, Y: cols[j]})
	}
	return series, nil
}
