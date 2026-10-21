package micrograd

import (
	"fmt"
	"io"
	"strings"
)

// Dump writes v's graph to w as a tree, one node per line in its String
// form, v first and each node's inputs indented below it. The edge to an
// input carries the local derivative ∂(node)/∂(input) in brackets, so the
// chain rule can be checked on the printout: after Backward, an input's grad
// is the sum, over its edges, of the bracket times the grad of the node above.
// For derivation 1's example (testdata/example.txt):
//
//	L = -8 (*, grad 1)
//	├─[-2]─ d = 4 (+, grad -2)
//	│  ├─[1]─ e = -6 (*, grad -2)
//	│  │  ├─[-3]─ a = 2 (grad 6)
//	│  │  └─[2]─ b = -3 (grad -4)
//	│  └─[1]─ c = 10 (grad -2)
//	└─[4]─ f = -2 (grad 4)
//
// e.g. ∂L/∂a = −3 · (−2) = 6.
//
// A node reached a second time (a shared node, or a in a·a) is printed again
// with "(see above)" and without its inputs, so the output grows with the
// number of edges, not paths. Dump returns the error of writing to w.
func (v *Value) Dump(w io.Writer) error {
	var b strings.Builder
	shown := make(map[*Value]bool)
	// node writes n after head (the branch and edge label leading to it) and,
	// the first time n is seen, its inputs below it, each line after indent.
	var node func(n *Value, head, indent string)
	node = func(n *Value, head, indent string) {
		if shown[n] {
			fmt.Fprintf(&b, "%s%v (see above)\n", head, n)
			return
		}
		shown[n] = true
		fmt.Fprintf(&b, "%s%v\n", head, n)
		for i, in := range n.inputs {
			branch, next := "├─", "│  "
			if i == len(n.inputs)-1 {
				branch, next = "└─", "   "
			}
			node(in, fmt.Sprintf("%s%s[%v]─ ", indent, branch, n.local[i]), indent+next)
		}
	}
	node(v, "", "")
	_, err := io.WriteString(w, b.String())
	return err
}

// WriteDOT writes v's graph to w in Graphviz's DOT language (decision D9),
// laid out left to right like micrograd's draw_dot: every node is a box
// {label | data | grad}, without the label field if the label is empty, and
// a node computed by an op gets a circle with the op between it and its
// inputs. Each edge from an input to the circle is labelled with the local
// derivative ∂(node)/∂(input); an input used twice (a·a) gets two edges.
// Numbers are rounded to 4 significant digits to keep the boxes small; Dump
// shows them exactly. Nodes are named n0, n1, … in topological order, so the
// output is deterministic. Render it with
//
//	dot -Tsvg graph.dot -o graph.svg
//
// WriteDOT returns the error of writing to w.
func (v *Value) WriteDOT(w io.Writer) error {
	order := v.topoSort()
	id := make(map[*Value]int, len(order))
	for i, n := range order {
		id[n] = i
	}
	var b strings.Builder
	b.WriteString("digraph {\n\trankdir=LR\n\tnode [shape=record]\n")
	for i, n := range order {
		box := fmt.Sprintf("data %.4g | grad %.4g", n.Data, n.Grad)
		if n.Label != "" {
			box = recordEscaper.Replace(n.Label) + " | " + box
		}
		fmt.Fprintf(&b, "\tn%d [label=\"{%s}\"]\n", i, box)
		if n.op == "" {
			continue
		}
		fmt.Fprintf(&b, "\tn%dop [label=\"%s\" shape=circle]\n\tn%dop -> n%d\n", i, n.op, i, i)
		for j, in := range n.inputs {
			fmt.Fprintf(&b, "\tn%d -> n%dop [label=\"%.4g\"]\n", id[in], i, n.local[j])
		}
	}
	b.WriteString("}\n")
	_, err := io.WriteString(w, b.String())
	return err
}

// recordEscaper escapes a label for a DOT record: a backslash before the
// characters that would end the quoted string (" and \) or split the box
// into fields ({ } | < >).
var recordEscaper = strings.NewReplacer(
	`\`, `\\`, `"`, `\"`, `{`, `\{`, `}`, `\}`, `|`, `\|`, `<`, `\<`, `>`, `\>`)
