//go:build darwin || linux

package gpt

import (
	"bytes"
	"fmt"
	"runtime"
	"runtime/pprof"
	"strings"
	"syscall"
	"testing"
	"time"

	"llm/internal/testutil"
)

// The experiment of step 1 of tasks/08-tinystories.md (D1, derivation 1): where
// the time of a training step goes, on one core and on more. It reads the
// process's CPU time with getrusage(2), which Windows does not have, hence the
// build tag. Other tests take cores from it, so its numbers are run alone:
//
//	go test -v -run TestStepCost ./internal/gpt

// matmulScaling is F of derivation 1: how much faster MatMul alone runs on the
// M3's 8 cores than on one (phase 1's BenchmarkWorkers, 3.6–4.3 by shape).
const matmulScaling = 3.7

// waits are the runtime's functions in which a thread parks until there is
// work, wakes a parked one, or sleeps while it spins for work (derivation 1):
// pthread's on darwin, futex on linux.
var waits = []string{
	"runtime.pthread_cond_wait", "runtime.pthread_cond_timedwait_relative_np", "runtime.pthread_cond_signal",
	"runtime.usleep", "runtime.futex", "runtime.osyield",
}

// stepCost is what measure measured: the steps it took, and per step their wall
// time, the process's CPU time in user and in system mode, and the bytes,
// allocations and collections of the heap; and the CPU profile of all of them.
type stepCost struct {
	steps              int
	wall, user, sys    time.Duration
	bytes, allocs, gcs float64
	prof               testutil.Profile
}

// cpuTime returns the CPU time that every thread of the process has used so
// far, in user and in system mode: getrusage(2) of RUSAGE_SELF.
func cpuTime(t *testing.T) (user, sys time.Duration) {
	t.Helper()
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		t.Fatal(err)
	}
	return time.Duration(ru.Utime.Nano()), time.Duration(ru.Stime.Nano())
}

// measure takes one step, whose first allocations are not a step's, and then
// at least two more, until d has passed. The profiler, getrusage and the heap's
// counters see the same steps. It skips t if the profiler is taken, as go test
// -cpuprofile takes it.
func measure(t *testing.T, step func(), d time.Duration) stepCost {
	t.Helper()
	step()
	runtime.GC()
	var b bytes.Buffer
	if err := pprof.StartCPUProfile(&b); err != nil {
		t.Skip(err)
	}
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	u0, s0 := cpuTime(t)
	start := time.Now()
	var c stepCost
	for c.steps < 2 || time.Since(start) < d {
		step()
		c.steps++
	}
	wall := time.Since(start)
	u1, s1 := cpuTime(t)
	runtime.ReadMemStats(&m1)
	pprof.StopCPUProfile()
	prof, err := testutil.ReadProfile(&b)
	if err != nil {
		t.Fatal(err)
	}
	n := time.Duration(c.steps)
	c.wall, c.user, c.sys, c.prof = wall/n, (u1-u0)/n, (s1-s0)/n, prof
	c.bytes = float64(m1.TotalAlloc-m0.TotalAlloc) / float64(n)
	c.allocs = float64(m1.Mallocs-m0.Mallocs) / float64(n)
	c.gcs = float64(m1.NumGC-m0.NumGC) / float64(n)
	return c
}

// cpu returns the process's CPU time per step, in both modes.
func (c stepCost) cpu() time.Duration { return c.user + c.sys }

// share returns the share of the profile's samples whose innermost frame was
// one of fs, from 0 to 1.
func (c stepCost) share(fs ...string) float64 {
	var d time.Duration
	for _, f := range fs {
		d += c.prof.Flat[f]
	}
	return float64(d) / float64(c.prof.Total)
}

// amdahl returns the serial share s of derivation 1, the part of the one-core
// time that runs on one core when the rest scales by f, from the ratio r =
// T₈/T₁ of the times on all cores and on one: s = (r − 1/f)/(1 − 1/f).
func amdahl(r, f float64) float64 { return (r - 1/f) / (1 - 1/f) }

// TestStepCost: step 1 of tasks/08-tinystories.md. Each model of stepShapes takes
// steps for at least 3 s on 1, 2, 4 … cores and on all of them, under the CPU
// profiler. Over the same steps it logs:
//   - ms per step, tokens per second, and the MB, allocations and garbage
//     collections of a step;
//   - D1's check: the profile's samples against the process's CPU time, the
//     share of that time in system mode, the CPU time against the wall time,
//     and the share of the samples in the waits;
//   - the profile's top lines, by flat time.
//
// Per model and number of cores p > 1 it logs the speedup, and on all cores
// Amdahl's serial share s at F = 3.7 (derivation 1). It also logs a check of
// the waits that needs no sample to be right in seconds: the CPU time that p
// cores spend beyond what one core spends on the same step, against the waits'
// share of the CPU time on p cores. If the samples in the waits were CPU spent
// waiting, the two would agree at every p. It takes about 40 s.
func TestStepCost(t *testing.T) {
	testutil.Experiment(t)
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	cores := runtime.NumCPU()
	procs := []int{1}
	for p := 2; p < cores; p *= 2 {
		procs = append(procs, p)
	}
	if cores > 1 {
		procs = append(procs, cores)
	}
	for _, s := range stepShapes {
		c := s.c
		var costs []stepCost
		for _, p := range procs {
			runtime.GOMAXPROCS(p)
			m := measure(t, newStep(c, s.b), 3*time.Second)
			costs = append(costs, m)
			samples := m.prof.Total / time.Duration(m.steps)
			t.Logf("%s (V=%d T=%d d=%d h=%d L=%d, B=%d), GOMAXPROCS %d, %d steps:", s.name, c.V, c.T, c.D, c.Heads, c.L, s.b, p, m.steps)
			t.Logf("  %.0f ms/step, %.0f tokens/s; per step %.1f MB, %.0f allocations, %.2f collections",
				m.wall.Seconds()*1000, float64(s.b*c.T)/m.wall.Seconds(), m.bytes/1e6, m.allocs, m.gcs)
			t.Logf("  samples %.3f s, getrusage %.3f s (user %.3f, system %.3f): samples/CPU %.3f, system %.1f%%, CPU/wall %.0f%%, waits %.1f%% of the samples",
				samples.Seconds(), m.cpu().Seconds(), m.user.Seconds(), m.sys.Seconds(), float64(samples)/float64(m.cpu()),
				100*float64(m.sys)/float64(m.cpu()), 100*float64(m.cpu())/float64(m.wall), 100*m.share(waits...))
			var top []string
			for _, f := range m.prof.Top(8) {
				top = append(top, fmt.Sprintf("%.1f%% %s", 100*m.share(f), f))
			}
			t.Logf("  top: %s", strings.Join(top, ", "))
		}
		one := costs[0]
		for i, m := range costs[1:] {
			p := procs[i+1]
			r := float64(m.wall) / float64(one.wall)
			line := fmt.Sprintf("%s on %d cores: speedup %.2f; CPU beyond 1 core's %.3f s per step, the waits' share of the CPU %.3f s",
				s.name, p, 1/r, (m.cpu() - one.cpu()).Seconds(), m.share(waits...)*m.cpu().Seconds())
			if p == cores {
				line += fmt.Sprintf("; serial share s = %.2f at F = %.1f", amdahl(r, matmulScaling), matmulScaling)
			}
			t.Log(line)
		}
	}
}

// TestAmdahl: derivation 1's numbers. Today's step of M, 2.31 s on one core and
// 1.06 s on eight, has s = 0.26; a step that scales as MatMul does has s = 0, and
// one that does not scale at all s = 1.
func TestAmdahl(t *testing.T) {
	for _, tt := range []struct{ r, want float64 }{
		{1.06 / 2.31, 0.258},
		{1 / matmulScaling, 0},
		{1, 1},
	} {
		if got := amdahl(tt.r, matmulScaling); !(got > tt.want-1e-3 && got < tt.want+1e-3) {
			t.Errorf("amdahl(%.4f, %v) = %.4f, want %.3f", tt.r, matmulScaling, got, tt.want)
		}
	}
}
