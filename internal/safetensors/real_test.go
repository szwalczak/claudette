package safetensors

import (
	"errors"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"llm/internal/fetch"
	"llm/internal/testutil"
)

// TestGPT2File: the header of GPT-2's file as the Reference values of
// tasks/10-gpt2.md describe it, and every number of it read by Float32s, all
// finite, though its data starts at 3 mod 4. Skips without the file.
func TestGPT2File(t *testing.T) {
	src, _ := fetch.Lookup("gpt2")
	file, err := os.Open(filepath.Join(testutil.DataDir, src.File))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v (run go run ./cmd/fetch gpt2)", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	st, err := file.Stat()
	if err != nil {
		t.Fatal(err)
	}

	f, err := Read(file, st.Size())
	if err != nil {
		t.Fatal(err)
	}
	if f.base != 14_291 {
		t.Errorf("the header is %d bytes and the data starts at %d, want 14,283 and 14,291", f.base-8, f.base)
	}
	if want := map[string]string{"format": "pt"}; !maps.Equal(f.Metadata, want) {
		t.Errorf("Metadata = %v, want %v", f.Metadata, want)
	}

	start := time.Now()
	numbers, largest := 0, 0
	var buf []float32
	var most float64
	for _, x := range f.Tensors {
		if x.DType != "F32" {
			t.Errorf("%s is %s, want F32", x.Name, x.DType)
			continue
		}
		n := 1
		for _, d := range x.Shape {
			n *= d
		}
		numbers += n
		largest = max(largest, n)
		if cap(buf) < n {
			buf = make([]float32, n)
		}
		if err := f.Float32s(x, buf[:n]); err != nil {
			t.Fatal(err)
		}
		for i, v := range buf[:n] {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s[%d] = %v", x.Name, i, v)
			}
			most = max(most, math.Abs(float64(v)))
		}
	}
	if len(f.Tensors) != 160 || numbers != 137_022_720 {
		t.Errorf("%d tensors of %d numbers, want 160 of 137,022,720", len(f.Tensors), numbers)
	}
	t.Logf("%d tensors, %d numbers, the largest tensor %d, the largest |w| %.4g; read in %v",
		len(f.Tensors), numbers, largest, most, time.Since(start).Round(time.Millisecond))
}
