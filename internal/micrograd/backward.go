package micrograd

import "slices"

// Backward sets the Grad of every node x in v's graph to ∂v/∂x by reverse-mode
// differentiation (decision D5, derivations 1, 3 and 4):
//
//	v.Grad += 1   (∂v/∂v)
//	for each node n, from v back to the leaves (reverse topological order),
//	for each input i of n:   n.inputs[i].Grad += n.local[i] · n.Grad
//
// Interior nodes are reset to 0 first, so afterwards their Grad is exactly
// ∂v/∂(node). Leaves are not reset: Backward adds ∂v/∂(leaf) to whatever they
// held, so a second call doubles every leaf gradient and leaves the interior
// ones unchanged. Zeroing the leaves between graphs is the caller's job.
// Called on a leaf, Backward adds 1 to its Grad. Cost O(V + E) for V nodes
// and E edges.
func (v *Value) Backward() {
	order := v.topoSort()
	for _, n := range order {
		if n.op != "" {
			n.Grad = 0
		}
	}
	v.Grad++
	for _, n := range slices.Backward(order) {
		for i, in := range n.inputs {
			in.Grad += n.local[i] * n.Grad
		}
	}
}

// topoSort returns every node of v's graph once, each after all its inputs,
// so v comes last (derivation 3). It is a depth-first search that appends a
// node after visiting its inputs; the visited set keeps a shared node, and
// everything below it, from being listed twice.
func (v *Value) topoSort() []*Value {
	var order []*Value
	visited := make(map[*Value]bool)
	var visit func(n *Value)
	visit = func(n *Value) {
		if visited[n] {
			return
		}
		visited[n] = true
		for _, in := range n.inputs {
			visit(in)
		}
		order = append(order, n)
	}
	visit(v)
	return order
}
