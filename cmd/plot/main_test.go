package main

import (
	"bytes"
	"encoding/xml"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// logCSV is a training log as cmd/bigram -csv writes it.
const logCSV = "step,train,val\n0,4.17,4.17\n30,2.86,2.87\n60,2.71,NaN\n"

// writeCSV returns the path of a file name in a new directory, holding text.
func writeCSV(t *testing.T, name, text string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// readSVG fails t unless the file path is well-formed XML, and returns it.
func readSVG(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for d := xml.NewDecoder(bytes.NewReader(b)); ; {
		if _, err := d.Token(); err == io.EOF {
			break
		} else if err != nil {
			t.Fatalf("%s is not XML: %v", path, err)
		}
	}
	return string(b)
}

// TestRun: the chart goes next to the CSV with the extension .svg, or to -o;
// the x label is the first header unless -x names one; the title, the y label
// and a legend entry per column after the first are in it; the report names
// the file, the lines and the points.
func TestRun(t *testing.T) {
	tests := []struct {
		name    string
		file    string // the CSV's name
		cfg     config // without in
		out     string // the SVG's name, in the CSV's directory
		want    []string
		without []string
	}{
		{"defaults", "loss.csv", config{}, "loss.svg", // 3.5: a y tick of the losses, not of the steps
			[]string{">step</text>", ">train</text>", ">val</text>", ">3.5</text>"}, []string{"font-size=\"16\""}},
		{"no extension", "loss", config{}, "loss.svg", []string{">step</text>"}, nil},
		{"every flag", "loss.csv", config{title: "Neural bigram", xLabel: "steps & more", yLabel: "loss (nats)", out: "chart.svg"}, "chart.svg",
			[]string{">Neural bigram</text>", ">steps &amp; more</text>", ">loss (nats)</text>"}, []string{">step</text>"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := tt.cfg
			cfg.in = writeCSV(t, tt.file, logCSV)
			out := filepath.Join(filepath.Dir(cfg.in), tt.out)
			if cfg.out != "" {
				cfg.out = out
			}
			var report strings.Builder
			if err := run(&report, cfg); err != nil {
				t.Fatal(err)
			}
			if want := out + ": 2 lines of 3 points\n"; report.String() != want {
				t.Errorf("run printed %q, want %q", report.String(), want)
			}
			svg := readSVG(t, out)
			for _, s := range tt.want {
				if !strings.Contains(svg, s) {
					t.Errorf("the chart lacks %q:\n%s", s, svg)
				}
			}
			for _, s := range tt.without {
				if strings.Contains(svg, s) {
					t.Errorf("the chart has %q:\n%s", s, svg)
				}
			}
		})
	}
}

// TestRunErrors: an input that cannot be read or drawn is an error that
// names it and leaves no chart behind; so is a chart that would overwrite
// its CSV, or a directory that does not exist.
func TestRunErrors(t *testing.T) {
	tests := []struct {
		name string
		file string // the CSV's name; "" for a file that does not exist
		text string
		out  string // -o, in the CSV's directory, as written (not cleaned)
		want string // a substring of the error
	}{
		{"no such file", "", "", "", "missing.csv"},
		{"a bad number", "loss.csv", "step,loss\n0,abc\n", "", `loss.csv: plot: line 2, column "loss"`},
		{"a ragged row", "loss.csv", "step,loss\n0,1\n1\n", "", "wrong number of fields"},
		{"too many lines", "loss.csv", "x,a,b,c,d,e,f,g,h,i\n" + "0,1,1,1,1,1,1,1,1,1\n", "", "9 series, at most 8"},
		{"an SVG as the input", "loss.svg", logCSV, "", "overwrite"},
		{"the input as -o", "loss.csv", logCSV, "loss.csv", "overwrite"},
		{"the input under another name", "loss.csv", logCSV, filepath.FromSlash("./loss.csv"), "overwrite"},
		{"a missing directory", "loss.csv", logCSV, filepath.Join("missing", "loss.svg"), "missing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var cfg config
			if tt.file == "" {
				cfg.in = filepath.Join(t.TempDir(), "missing.csv")
			} else {
				cfg.in = writeCSV(t, tt.file, tt.text)
			}
			if tt.out != "" {
				cfg.out = filepath.Dir(cfg.in) + string(filepath.Separator) + tt.out
			}
			var report strings.Builder
			err := run(&report, cfg)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("run = %v, want an error containing %q", err, tt.want)
			}
			if report.Len() != 0 {
				t.Errorf("run printed %q after an error", report.String())
			}
			entries, _ := os.ReadDir(filepath.Dir(cfg.in))
			for _, e := range entries {
				if filepath.Ext(e.Name()) == ".svg" && e.Name() != tt.file {
					t.Errorf("run left %s behind", e.Name())
				}
			}
			if tt.file != "" {
				if b, _ := os.ReadFile(cfg.in); string(b) != tt.text {
					t.Errorf("run changed its input to %q", b)
				}
			}
		})
	}
}

var errBoom = errors.New("boom")

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errBoom }

// TestRunReportError: the chart is written, and a failed report is the error.
func TestRunReportError(t *testing.T) {
	in := writeCSV(t, "loss.csv", logCSV)
	if err := run(failingWriter{}, config{in: in}); !errors.Is(err, errBoom) {
		t.Errorf("run = %v, want the write error", err)
	}
	readSVG(t, strings.TrimSuffix(in, ".csv")+".svg")
}
