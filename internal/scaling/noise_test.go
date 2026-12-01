package scaling

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/testutil"
)

// phase10bS is the log of phase 10b's run of S on the GPU (step 9 of
// tasks/10b-gpu.md), the run (1, 2) of TestNoise, and the val that its
// report ends with, all of val at S = 128 to four places.
var (
	phase10bS    = filepath.Join(testutil.CheckpointDir, "phase10b", "step9", "s27gpu.csv")
	phase10bSVal = 1.9609
)

// TestNoise is step 1 of tasks/11-modern.md (D1, derivation 5): the noise of
// S's run by its source, on the GPU. S27's recipe (s27) runs with the seeds
// of the initialization 1 to 5 at the data's seed 2, and with the data's
// seeds 2 to 6 at the initialization's 1: nine runs, as (1, 2) is in both.
// Each run's number is all of val at S = 128 (D2). The two sets give σ_init
// and σ_data (MeanSD), and their sum in quadrature, the σ of a run whose two
// seeds both change if the two sources are independent, which phase 8
// measured at 0.039 at 10M tokens with seeds 1 to 3.
//
// The run (1, 2) is phase 10b's s27gpu again, and two runs on the GPU give
// the same bits (D6 of tasks/10b-gpu.md). So its log must be that run's CSV
// to the byte, if checkpoints/phase10b/step9/ has it, and its val 1.9609 to
// the four places of that report. It runs first, so that a run that does not
// repeat shows within minutes.
//
// It logs each run's val, its speed and times, and the statistics. A run
// takes about 6.5 minutes, so the test takes about an hour, under LLM_LONG,
// alone on the machine for its speeds; an interrupted test resumes at its
// first run without a result (D15):
//
//	LLM_LONG=1 go test -v -timeout 0 -run TestNoise ./internal/scaling
func TestNoise(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarness(t, "noise", s27())
	run := func(init, data uint64) result {
		res := h.must(t, noiseJob(init, data))
		if res.Diverged {
			t.Fatalf("the run (%d, %d) diverged at step %d", init, data, res.Taken)
		}
		return res
	}

	first := run(1, 2)
	if !(math.Abs(first.Val-phase10bSVal) <= 5e-5) {
		t.Errorf("the run (1, 2): val %.6f, want phase 10b's %.4f", first.Val, phase10bSVal)
	}
	if diff, err := sameFile(filepath.Join(h.dir, "init1-data2.csv"), phase10bS); errors.Is(err, fs.ErrNotExist) {
		t.Logf("%v: the run (1, 2) is not compared with phase 10b's log", err)
	} else if err != nil {
		t.Fatal(err)
	} else if diff != "" {
		t.Errorf("the run (1, 2)'s log is not phase 10b's %s: %s", phase10bS, diff)
	} else {
		t.Logf("the run (1, 2)'s log is phase 10b's %s, to the byte", phase10bS)
	}

	var byInit, byData []float64
	rows := []string{"init  data  val (nats)  tokens/s  steps (s)  evaluations (s)  positions/s"}
	row := func(res result) {
		rows = append(rows, fmt.Sprintf("%4d  %4d  %10.6f  %8.0f  %9.1f  %15.1f  %11.0f", res.Job.Recipe.Seed, res.Job.Data,
			res.Val, res.speed(), res.Steps, res.Evals, float64(res.Evaluated)/res.Evals))
	}
	for s := uint64(1); s <= 5; s++ {
		res := run(s, 2) // (1, 2) read back
		byInit = append(byInit, res.Val)
		row(res)
	}
	for s := uint64(2); s <= 6; s++ {
		res := run(1, s)
		byData = append(byData, res.Val)
		if s > 2 {
			row(res)
		}
	}
	t.Logf("the runs of S27 on %s, all of val at S = 128:\n%s", first.Device, strings.Join(rows, "\n"))

	mi, si := MeanSD(byInit)
	md, sd := MeanSD(byData)
	t.Logf("the initialization's seeds 1 to 5, data 2: mean %.4f, σ_init %.4f", mi, si)
	t.Logf("the data's seeds 2 to 6, initialization 1: mean %.4f, σ_data %.4f", md, sd)
	t.Logf("√(σ_init² + σ_data²) = %.4f, against phase 8's 0.039 at 10M tokens; σ_init²/σ_data² = %.2f",
		math.Hypot(si, sd), si*si/(sd*sd))
}

// noiseJob returns TestNoise's run of S27 with the initialization's seed
// init and the data's seed data, named init<init>-data<data>.
func noiseJob(init, data uint64) job {
	r := s27()
	r.Seed = init
	return job{Name: fmt.Sprintf("init%d-data%d", init, data), Recipe: r, Data: data}
}

// sameFile returns "" if the files a and b hold the same bytes, and
// otherwise where they part: the first line that differs, quoted, where a
// file that has ended reads as "the end". An error is that of reading
// either.
func sameFile(a, b string) (string, error) {
	x, err := os.ReadFile(a)
	if err != nil {
		return "", err
	}
	y, err := os.ReadFile(b)
	if err != nil {
		return "", err
	}
	if bytes.Equal(x, y) {
		return "", nil
	}
	xs, ys := strings.Split(string(x), "\n"), strings.Split(string(y), "\n")
	line := func(ls []string, i int) string {
		if i < len(ls) {
			return strconv.Quote(ls[i])
		}
		return "the end"
	}
	i := 0 // the first line that differs, which bytes that differ have
	for i < len(xs) && i < len(ys) && xs[i] == ys[i] {
		i++
	}
	return fmt.Sprintf("line %d is %s, against %s", i+1, line(xs, i), line(ys, i)), nil
}

// TestSameFile: sameFile on files of the same bytes, of a line that differs,
// and of one that ends first, without its last newline; a missing file is
// fs.ErrNotExist.
func TestSameFile(t *testing.T) {
	dir := t.TempDir()
	write := func(name, text string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	a := write("a", "step,val\n0,8.3\n250,4.1\n")
	for _, tt := range []struct{ b, want string }{
		{write("same", "step,val\n0,8.3\n250,4.1\n"), ""},
		{write("other", "step,val\n0,8.3\n250,4.2\n"), `line 3 is "250,4.1", against "250,4.2"`},
		{write("short", "step,val\n0,8.3"), `line 3 is "250,4.1", against the end`},
	} {
		if got, err := sameFile(a, tt.b); got != tt.want || err != nil {
			t.Errorf("sameFile(a, %s) = %q, %v, want %q", filepath.Base(tt.b), got, err, tt.want)
		}
	}
	for _, pair := range [][2]string{{a, filepath.Join(dir, "none")}, {filepath.Join(dir, "none"), a}} {
		if _, err := sameFile(pair[0], pair[1]); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("sameFile(%s, %s): error %v, want fs.ErrNotExist", filepath.Base(pair[0]), filepath.Base(pair[1]), err)
		}
	}
}
