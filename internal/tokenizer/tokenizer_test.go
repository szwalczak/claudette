package tokenizer

import (
	"fmt"
	"strings"
	"testing"
)

// TestTokenizers checks the contract of Tokenizer (D10 of tasks/06-bpe.md) on
// Char and BPE, used through the interface: Decode(Encode(s)) == s; Decode
// accepts every id of [0, Size()); an id outside it, negative ones too, is an
// error that names the id and its index, with an empty result.
func TestTokenizers(t *testing.T) {
	const s = "zażółć gęślą jaźń"
	b, _ := trainOn(t, 10, s)
	for _, tok := range []Tokenizer{NewChar(s), b} {
		t.Run(fmt.Sprintf("%T", tok), func(t *testing.T) {
			ids, err := tok.Encode(s)
			if err != nil {
				t.Fatal(err)
			}
			if back, err := tok.Decode(ids); err != nil || back != s {
				t.Errorf("Decode(Encode(%q)) = %q, %v", s, back, err)
			}
			v := tok.Size()
			all := make([]int, v)
			for id := range all {
				all[id] = id
			}
			if _, err := tok.Decode(all); err != nil {
				t.Errorf("Decode of every id: %v", err)
			}

			tests := []struct {
				name    string
				ids     []int
				wantErr string // a substring of the error message
			}{
				{"id equal to Size", []int{0, v}, fmt.Sprintf("id %d at index 1 is outside [0, %d)", v, v)},
				{"far outside", []int{99999}, "id 99999 at index 0"},
				{"negative", []int{v - 1, 0, -1}, "id -1 at index 2"},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					back, err := tok.Decode(tt.ids)
					if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
						t.Fatalf("Decode(%v) error = %v, want one containing %q", tt.ids, err, tt.wantErr)
					}
					if back != "" {
						t.Errorf("Decode returned %q together with an error", back)
					}
				})
			}
		})
	}
}
