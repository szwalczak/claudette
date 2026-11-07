package main

import (
	"strings"
	"testing"
)

// TestProgress: a line each time the bytes pass another multiple of the step,
// however the writes fall, with the total and its share when it is known.
func TestProgress(t *testing.T) {
	const mb = 1 << 20
	tests := []struct {
		name  string
		step  int64
		calls [][2]int64 // done, total
		want  string
	}{
		{name: "below a step", step: 100 * mb, calls: [][2]int64{{50 * mb, 99 * mb}, {99 * mb, 99 * mb}}},
		{
			name: "every step once", step: 100 * mb,
			calls: [][2]int64{{99 * mb, 250 * mb}, {100 * mb, 250 * mb}, {150 * mb, 250 * mb}, {200*mb + 1, 250 * mb}, {250 * mb, 250 * mb}},
			want: "big                  100 of 250 MB (40%)\n" +
				"big                  200 of 250 MB (80%)\n",
		},
		{
			name: "a write past two steps", step: 100 * mb,
			calls: [][2]int64{{10 * mb, 2124 * mb}, {1200 * mb, 2124 * mb}, {1250 * mb, 2124 * mb}},
			want:  "big                  1,200 of 2,124 MB (56%)\n",
		},
		{
			name: "no total", step: mb,
			calls: [][2]int64{{mb, -1}, {3 * mb, -1}},
			want: "big                  1 MB\n" +
				"big                  3 MB\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var b strings.Builder
			p := progress(&b, "big", tt.step)
			for _, c := range tt.calls {
				p(c[0], c[1])
			}
			if b.String() != tt.want {
				t.Errorf("printed\n%s\nwant\n%s", b.String(), tt.want)
			}
		})
	}
}

func TestMegabytes(t *testing.T) {
	for n, want := range map[int64]string{
		0: "0", 1<<20 - 1: "0", 999 << 20: "999", 1000 << 20: "1,000",
		2_227_753_162: "2,124", 1_234_567 << 20: "1,234,567",
	} {
		if got := megabytes(n); got != want {
			t.Errorf("megabytes(%d) = %q, want %q", n, got, want)
		}
	}
}
