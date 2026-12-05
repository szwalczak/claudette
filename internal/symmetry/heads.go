package symmetry

import (
	"fmt"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
)

// Head is one head h of block Layer's attention, as its two pairs (D4 of
// tasks/12c-symmetry.md). With d the model's width, d_h = d/H, and the
// columns of nn.Attention's contract, Q, K and V in Proj's columns from
// h·d_h, d + h·d_h and 2d + h·d_h, and the head's output in Out's rows from
// h·d_h:
//
//	Values: X = [W_V; b_V]   (d+1)×d_h   Y = W_O, the head's d_h rows of Out   d_h×d
//	Scores: X = [W_Q; b_Q]   (d+1)×d_h   Y = [W_K; b_K]ᵀ                       d_h×(d+1)
//
// The head adds A·(x·W_V + b_V)·W_O to the stream, A the attention weights,
// which (W_V·M, b_V·M, M⁻¹·W_O) keeps; its scores are (x·W_Q + b_Q)·(x′·W_K +
// b_K)ᵀ/√d_h = [x 1]·X·Y·[x′ 1]ᵀ/√d_h, which (X·M, M⁻¹·Y) keeps. With RoPE the
// queries and keys are turned between, and only an M that commutes with
// every turn keeps them: the scores are Torus. The values never are. The key
// bias b_K is part of Y; it adds one number to a query's every score, which
// the softmax does not see, so its gradient is 0.
type Head struct {
	Layer, Index   int
	Values, Scores Pair
}

// Heads returns the pairs of every head of m, block by block and head by head
// within a block, copied from the weights of each block's Proj and Out into
// float64. HeadGrads returns the same pairs of the gradients, in the same
// places: X holds ∂L/∂X and Y ∂L/∂Y, with X's and Y's shapes and flags. A
// model's own parameters are read, so the copies are those of the moment of
// the call.
//
// Panics for a model with KVHeads, whose groups share keys and values (out of
// scope, D4), or with LoRA, whose function's heads are W + ΔW, not W (LoRAs
// reads its pairs).
func Heads(m *gpt.Model) []Head { return heads(m, weights) }

// HeadGrads is Heads of the gradients; see Heads.
func HeadGrads(m *gpt.Model) []Head { return heads(m, grads) }

// weights and grads pick the numbers of a parameter that Heads and LoRAs read.
func weights(p *nn.Param) []float32 { return p.W.Data }
func grads(p *nn.Param) []float32   { return p.Grad.Data }

// number is what a parameter's numbers can be read as: its float32 weights
// and gradients, or an optimizer's float64 direction (Watch).
type number interface{ float32 | float64 }

// layout is where a model's heads live: d, d_h and Proj's 3d columns, and
// whether the scores are Torus.
type layout struct {
	d, dh, cols int
	torus       bool
}

// layoutOf returns m's layout; what names the caller for a panic, which
// layoutOf raises for a model with KVHeads or LoRA.
func layoutOf(what string, m *gpt.Model) layout {
	c := m.Config
	if c.KVHeads != 0 || c.LoRA != 0 {
		panic(fmt.Sprintf("symmetry: %s: a model with KVHeads %d and LoRA %d, want 0 and 0: GQA's shared groups are out of scope, and a LoRA's heads are W + ΔW", what, c.KVHeads, c.LoRA))
	}
	return layout{d: c.D, dh: c.D / c.Heads, cols: 3 * c.D, torus: c.Pos == gpt.PosRoPE}
}

// heads is Heads of the numbers that of picks from each parameter.
func heads[F number](m *gpt.Model, of func(*nn.Param) []F) []Head {
	l := layoutOf("Heads", m)
	d, dh := l.d, l.dh
	var hs []Head
	for layer, b := range m.Blocks {
		proj, out := b.Attn.Proj, b.Attn.Out
		cols := func(col int) []float64 { return columns(of(proj.W), of(proj.B), l, col) }
		for h := range m.Config.Heads {
			hs = append(hs, Head{
				Layer: layer, Index: h,
				Values: Pair{
					X: cols(2*d + h*dh), Y: float64s(of(out.W)[h*dh*d : (h+1)*dh*d]),
					N: d + 1, K: dh, M: d,
					DecX: decayed(proj, d), DecY: repeat(optim.Decayed(out.W), d),
				},
				Scores: Pair{
					X: cols(h * dh), Y: transpose(cols(d+h*dh), d+1, dh),
					N: d + 1, K: dh, M: d + 1,
					DecX: decayed(proj, d), DecY: decayed(proj, d), Torus: l.torus,
				},
			})
		}
	}
	return hs
}

// Put writes h's pairs into the weights of block h.Layer of m, each number
// rounded to float32: the inverse of Heads, so Put of a head as Heads read it
// leaves every weight to the bit. Moving a head along its orbit (Pair.Act)
// and putting it changes the model's function by rounding only (D4).
//
// Panics as Heads does, unless h is a head of m and its pairs have the shapes
// that Heads gives.
func (h *Head) Put(m *gpt.Model) { put(m, h, weights, "Put") }

// put writes h's pairs into the numbers that of picks from block h.Layer's
// Proj and Out, the inverse of heads: Put's into the weights, rounded to
// float32, and Horizontal's and Rotated's into a direction of float64, to
// the bit, or into the gradients. what names the caller for a panic, which
// put raises as Put does.
func put[F number](m *gpt.Model, h *Head, of func(*nn.Param) []F, what string) {
	l := layoutOf(what, m)
	d, dh := l.d, l.dh
	if h.Layer < 0 || h.Layer >= len(m.Blocks) || h.Index < 0 || h.Index >= m.Config.Heads {
		panic(fmt.Sprintf("symmetry: %s: head %d of block %d, want one of %d heads of %d blocks", what, h.Index, h.Layer, m.Config.Heads, len(m.Blocks)))
	}
	v, s := &h.Values, &h.Scores
	v.check(what, nil, nil)
	s.check(what, nil, nil)
	if v.N != d+1 || v.K != dh || v.M != d || s.N != d+1 || s.K != dh || s.M != d+1 {
		panic(fmt.Sprintf("symmetry: %s: values %d×%d·%d×%d and scores %d×%d·%d×%d, want %d×%d·%d×%d and %d×%d·%d×%d", what, v.N, v.K, v.K, v.M, s.N, s.K, s.K, s.M, d+1, dh, dh, d, d+1, dh, dh, d+1))
	}
	b := m.Blocks[h.Layer]
	proj, out, bias := of(b.Attn.Proj.W), of(b.Attn.Out.W), of(b.Attn.Proj.B)
	putColumns(v.X, proj, bias, l, 2*d+h.Index*dh)
	for i, x := range v.Y {
		out[h.Index*dh*d+i] = F(x)
	}
	putColumns(s.X, proj, bias, l, h.Index*dh)
	putColumns(transpose(s.Y, dh, d+1), proj, bias, l, d+h.Index*dh)
}

// columns returns [W[:, col : col+d_h]; b[col : col+d_h]], (d+1)×d_h, from a
// Proj of d rows and l.cols columns.
func columns[F number](w, b []F, l layout, col int) []float64 {
	x := make([]float64, (l.d+1)*l.dh)
	for i := range l.d {
		for j := range l.dh {
			x[i*l.dh+j] = float64(w[i*l.cols+col+j])
		}
	}
	for j := range l.dh {
		x[l.d*l.dh+j] = float64(b[col+j])
	}
	return x
}

// putColumns is the inverse of columns: it writes x ((d+1)×d_h) into those
// columns of w and entries of b, rounded to F.
func putColumns[F number](x []float64, w, b []F, l layout, col int) {
	for i := range l.d {
		for j := range l.dh {
			w[i*l.cols+col+j] = F(x[i*l.dh+j])
		}
	}
	for j := range l.dh {
		b[col+j] = F(x[l.d*l.dh+j])
	}
}

// decayed returns DecX of [W; b] for a Linear of d inputs: d times whether
// AdamW decays its W, and then whether it decays its b.
func decayed(lin *nn.Linear, d int) []bool {
	return append(repeat(optim.Decayed(lin.W), d), optim.Decayed(lin.B))
}

// repeat returns n copies of v.
func repeat(v bool, n int) []bool {
	s := make([]bool, n)
	for i := range s {
		s[i] = v
	}
	return s
}

// LoRAs returns the pair (A, B) of every LoRA of m, X = A (in×r) and Y = B
// (r×out), on which GL(r) acts by (A·M, M⁻¹·B) and keeps ΔW = s·A·B: each
// block's Proj and then its Out, in the order of the blocks, the order of
// gpt's Adapters. LoRAGrads returns the same pairs of the gradients. nil for a
// model without LoRA.
func LoRAs(m *gpt.Model) []Pair { return loras(m, weights) }

// LoRAGrads is LoRAs of the gradients; see LoRAs.
func LoRAGrads(m *gpt.Model) []Pair { return loras(m, grads) }

// loras is LoRAs of the numbers that of picks from each parameter.
func loras[F number](m *gpt.Model, of func(*nn.Param) []F) []Pair {
	var ps []Pair
	for _, b := range m.Blocks {
		for _, lin := range []*nn.Linear{b.Attn.Proj, b.Attn.Out} {
			if lin.LoRA == nil {
				continue
			}
			a, bb := lin.LoRA.A, lin.LoRA.B
			in, r, out := a.W.Shape[0], a.W.Shape[1], bb.W.Shape[1]
			ps = append(ps, Pair{
				X: float64s(of(a)), Y: float64s(of(bb)),
				N: in, K: r, M: out,
				DecX: repeat(optim.Decayed(a), in), DecY: repeat(optim.Decayed(bb), out),
			})
		}
	}
	return ps
}

// float64s returns a float64 copy of x.
func float64s[F number](x []F) []float64 {
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = float64(v)
	}
	return y
}
