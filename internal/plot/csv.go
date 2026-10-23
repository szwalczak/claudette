package plot

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"strconv"
)

// ReadCSV reads a CSV table of numbers with a header, such as a training log:
// the names of the header, and the values of each column, cols[j][i] in row
// i + 1 of column j. Every field must parse with strconv.ParseFloat, which
// takes NaN, Inf, +Inf and -Inf (as WriteCSV of a training log writes them).
// The header has at least one name, since encoding/csv skips empty lines;
// a header alone gives empty columns. It returns an error for an empty
// input, a field that is not a number, or a row with another number of
// fields than the header (encoding/csv's ErrFieldCount); a field's error
// names its line and its column.
func ReadCSV(r io.Reader) (header []string, cols [][]float64, err error) {
	cr := csv.NewReader(r)
	header, err = cr.Read()
	if err == io.EOF {
		return nil, nil, errors.New("plot: empty CSV, want a header")
	}
	if err != nil {
		return nil, nil, err
	}
	cols = make([][]float64, len(header))
	for {
		record, err := cr.Read()
		if err == io.EOF {
			return header, cols, nil
		}
		if err != nil {
			return nil, nil, err
		}
		for j, field := range record {
			v, err := strconv.ParseFloat(field, 64)
			if err != nil {
				line, _ := cr.FieldPos(j)
				return nil, nil, fmt.Errorf("plot: line %d, column %q: %w", line, header[j], err)
			}
			cols[j] = append(cols[j], v)
		}
	}
}
