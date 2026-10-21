package micrograd

import (
	"bytes"
	"errors"
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite the golden files in testdata")

// TestGolden compares Dump and WriteDOT, after Backward, with the files in
// testdata: for derivation 1's example, and for the diamond, whose shared
// nodes u and c Dump must print once and then refer to. To change the format,
// run go test ./internal/micrograd -run TestGolden -update and check the diff
// by hand. Render a .dot file with dot -Tsvg.
func TestGolden(t *testing.T) {
	_, example := exampleGraph()
	a, b, c := New(2), New(3), New(-1)
	a.Label, b.Label, c.Label = "a", "b", "c"
	dia := diamond(a, b, c)
	dia.Label = "L"
	example.Backward()
	dia.Backward()
	tests := []struct {
		file  string
		v     *Value
		write func(*Value, io.Writer) error
	}{
		{"example.txt", example, (*Value).Dump},
		{"example.dot", example, (*Value).WriteDOT},
		{"diamond.txt", dia, (*Value).Dump},
		{"diamond.dot", dia, (*Value).WriteDOT},
	}
	for _, tt := range tests {
		var got bytes.Buffer
		if err := tt.write(tt.v, &got); err != nil {
			t.Fatalf("%s: %v", tt.file, err)
		}
		path := filepath.Join("testdata", tt.file)
		if *update {
			if err := os.WriteFile(path, got.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		want, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Bytes(), want) {
			t.Errorf("%s: got\n%s\nwant\n%s", tt.file, got.Bytes(), want)
		}
	}
}

// TestWriteDOTEscapes checks that a label with characters special in a DOT
// record is escaped, so it neither ends the quoted string nor splits the box.
func TestWriteDOTEscapes(t *testing.T) {
	v := New(1)
	v.Label = `a<b>{c}|"d"\`
	var got strings.Builder
	if err := v.WriteDOT(&got); err != nil {
		t.Fatal(err)
	}
	want := `n0 [label="{a\<b\>\{c\}\|\"d\"\\ | data 1 | grad 0}"]`
	if !strings.Contains(got.String(), want) {
		t.Errorf("got\n%s\nwant a line\n%s", got.String(), want)
	}
}

// failWriter is an io.Writer whose every write fails.
type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errWrite }

var errWrite = errors.New("write failed")

// TestWriteError checks that Dump and WriteDOT return the writer's error.
func TestWriteError(t *testing.T) {
	for _, write := range []func(*Value, io.Writer) error{(*Value).Dump, (*Value).WriteDOT} {
		if err := write(New(1), failWriter{}); !errors.Is(err, errWrite) {
			t.Errorf("got error %v, want %v", err, errWrite)
		}
	}
}

// TestNeuronNodes is the experiment of step 5 (decision D4): the op nodes of
// one neuron tanh(w₁x₁ + … + wₙxₙ + b), built with a chain of Add nodes and
// with one Sum. Both take n Mul nodes and a Tanh; the chain adds the n terms
// after the first one with n Add nodes, Sum with one node: 2n + 1 against
// n + 2. Leaves (2n + 1 of them, the weights, inputs and bias) are not
// counted. Run with -v for the counts.
func TestNeuronNodes(t *testing.T) {
	ops := func(v *Value) int {
		n := 0
		for _, x := range v.topoSort() {
			if x.op != "" {
				n++
			}
		}
		return n
	}
	for _, n := range []int{1, 2, 3, 10, 100} {
		var terms []*Value
		for range n {
			terms = append(terms, New(1).Mul(New(1))) // wᵢ·xᵢ
		}
		terms = append(terms, New(0)) // b
		chain := terms[0]
		for _, term := range terms[1:] {
			chain = chain.Add(term)
		}
		gotChain, gotSum := ops(chain.Tanh()), ops(Sum(terms...).Tanh())
		t.Logf("n = %3d: chained Add %3d op nodes, Sum %3d", n, gotChain, gotSum)
		if gotChain != 2*n+1 || gotSum != n+2 {
			t.Errorf("n = %d: chained Add %d op nodes, Sum %d; want %d, %d", n, gotChain, gotSum, 2*n+1, n+2)
		}
	}
}
