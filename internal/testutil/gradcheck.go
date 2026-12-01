package testutil

import (
	"math"

	"tolk/internal/tensor"
)

// GradStep and GradTol are the step and the tolerance of GradCheck for a
// function f that is computed in float64 from float32 parameters (derivation 9
// of tasks/03-bigram.md; TestGradCheckStep in internal/nn measures the error
// against the step). A forward pass that rounds to float32 has a higher error
// floor and needs a step and a tolerance of its own (D8 and derivation 11 of
// tasks/04-mlp.md).
const (
	GradStep = 1e-3
	GradTol  = 1e-5
)

// GradStep32 and GradTol32 are the step and the tolerance of GradCheck for a
// smooth, nonlinear f whose forward pass rounds to float32: Tanh, GELU and the
// MLP of tasks/04-mlp.md (D8 and derivation 11), and LayerNorm and BatchNorm
// alone (steps 5 and 6 of tasks/05-deep.md). TestActivationGradCheckStep in
// internal/nn measures the error against the step, which has its floor near
// h = 5·10⁻³: up to 2·10⁻⁵ for an activation alone and up to 10⁻⁴ for a chain
// through two matrix products that sum in float32; the tolerance is ten times
// that. TestNormGradCheckStep finds LayerNorm and BatchNorm alone below 6·10⁻⁵
// there. A real bug is of the order of the gradient, 10⁻¹–1.
const (
	GradStep32 = 5e-3
	GradTol32  = 1e-3
)

// GradStepDeep and GradTolDeep are the step and the tolerance of GradCheck for
// a deep float32 network: the MLP of tasks/05-deep.md with L ≥ 2 hidden layers,
// with or without LayerNorm, plain or residual (D12 and derivation 14); with
// BatchNorm the step is GradStepBatch. A deeper chain is more curved, so the
// truncation error c₃·h² grows with depth, and the best step moves below
// GradStep32: TestDeepGradCheckStep in internal/mlp measures the error
// against the step at L = 2, 4 and 8. At h = 10⁻³, the step whose worst error
// over those models is the least, it is up to 2.1·10⁻⁴ (GELU, L = 4,
// rounding), and the tolerance is ten times that, rounded up, as GradTol32's
// is. With LayerNorm it is up to 1.9·10⁻⁴ at L = 2 and 4, and 6.2·10⁻⁴ at
// L = 8, where no check runs. With skips TestResidualGradCheckStep finds up
// to 5.5·10⁻⁴ at L ≤ 4 (GELU without a norm, whose stream doubles per block,
// so its rounding is larger), five times below the tolerance. A bug that
// leaves a term of the gradient out fails by the size of that term: 0.31 to
// 1.20 for the planted bugs of TestModelGradCheckCatchesBugs at L = 3.
// One head of attention uses the pair too (tasks/07-gpt.md): it is little
// curved, and TestAttendGradCheckStep in internal/nn finds up to 2.4·10⁻⁴ at the
// size of its check, all of it rounding. So does nn.Attention, where
// TestAttentionGradCheck finds up to 6.0·10⁻⁴.
const (
	GradStepDeep = 1e-3
	GradTolDeep  = 3e-3
)

// GradStepBatch is the step of GradCheck, with GradTolDeep, for the MLP of
// tasks/05-deep.md with BatchNorm in training, at any depth (step 6). A
// BatchNorm divides by the σ of a column of B = 5 numbers, which moves with
// every entry of the column, so the model is more curved than with LayerNorm:
// at GradStepDeep the worst error over 8 models at L = 3 and 4 is 2.7·10⁻³, by
// truncation, and at L = 1 at GradStep32 it is 3·10⁻³.
// TestBatchNormGradCheckStep in internal/mlp measures it against the step:
// the least worst error over L ≤ 4 is at h = 4·10⁻⁴ to 5·10⁻⁴, up to 7·10⁻⁴,
// a fourth of the tolerance, not a tenth; with skips (step 7) up to 5.8·10⁻⁴
// at L ≤ 4. The planted bugs of TestModelGradCheckCatchesBugs fail it by more
// than 100 times the tolerance.
const GradStepBatch = 5e-4

// GradStepGPT is the step of GradCheck, with GradTolDeep, for a whole GPT
// (derivation 11 of tasks/07-gpt.md). Its tables stay at σ = 0.02 under matrices
// at 1/√d, so GradStepDeep is 5% of a table's entry, and the matrices turn that
// into curvature: over 4 seeds at L ≤ 4 it finds up to 1.4·10⁻³ on C and P, and
// under 10⁻⁵ on the rest. Here it finds up to 3.5·10⁻⁴, and 3.8·10⁻⁴ with every
// weight at 1/√d, where a smaller step meets rounding. A Block has no table, and
// stays at GradStepDeep: at this step its rounding doubles.
const GradStepGPT = 5e-4

// GradStepSwiGLU is the step of GradCheck, with GradTolDeep, for a whole GPT
// whose MLP is SwiGLU (step 5 of tasks/11-modern.md), at its own init, with
// tables at σ = 0.02. The branch multiplies a gate by a value, both linear in
// LN₂'s output, and the loss is far more curved on the tables: at GradStepGPT
// the error on C is about 17 times that of GELU's model at L = 2 with
// dropout, and falls 4 times with each halving of h, as truncation does. Over
// 4 seeds at L ≤ 4, with and without dropout, the worst error is 4.8·10⁻² at
// GradStepGPT, 2.0·10⁻³ at 10⁻⁴, 4.7·10⁻⁴ at this step and 4.6·10⁻⁴ at
// 4·10⁻⁵, the least, and grows again below it, 6.4·10⁻⁴ at 3·10⁻⁵ and 10⁻³ at
// 2·10⁻⁵, where rounding wins: a sixth of the tolerance. With every weight at
// σ = 0.3 such a model keeps GradStepGPT, where this step meets rounding,
// 2.1·10⁻³. A Block alone stays at GradStepDeep, up to 10⁻³.
const GradStepSwiGLU = 5e-5

// Probe is the probe loss of D8 of tasks/04-mlp.md, f = Σᵢⱼ rᵢⱼ yᵢⱼ, summed in
// float64: its gradient with respect to y is r exactly, so a layer's Backward(r)
// is the gradient of f through the layer, and the only rounding in f is the
// layer's own. r and y have the same shape and are contiguous.
func Probe(r, y *tensor.Tensor) float64 {
	var f float64
	for i, ri := range r.Data {
		f += float64(ri) * float64(y.Data[i])
	}
	return f
}

// CentralDiff32 is the central difference of f in the float32 parameter x[i]
// (derivation 9 of tasks/03-bigram.md). x[i] is set to float32(x[i] ± h), so
// the steps taken are h₊ = float32(xᵢ+h) − xᵢ and h₋ = xᵢ − float32(xᵢ−h),
// not h:
//
//	realized = (f(x+h₊) − f(x−h₋)) / (h₊ + h₋)
//	nominal  = (f(x+h₊) − f(x−h₋)) / 2h
//
// nominal is the naive recipe, kept to measure what it costs. f must read x;
// x[i] is put back to its saved value.
func CentralDiff32(f func() float64, x []float32, i int, h float64) (realized, nominal float64) {
	xi := x[i]
	x[i] = float32(float64(xi) + h)
	hPlus := float64(x[i]) - float64(xi)
	fPlus := f()
	x[i] = float32(float64(xi) - h)
	hMinus := float64(xi) - float64(x[i])
	fMinus := f()
	x[i] = xi
	return (fPlus - fMinus) / (hPlus + hMinus), (fPlus - fMinus) / (2 * h)
}

// GradCheck compares the analytic gradient g of f with the realized central
// difference (CentralDiff32) in every element of x, and returns the largest
// error
//
//	err = |gᵢ − numericᵢ| / max(1, ‖g‖∞)
//
// which is absolute for gradients smaller than 1 and relative to the largest
// one otherwise. A NaN anywhere makes the error NaN, so callers compare with
// !(err <= tol). x is left as it was.
func GradCheck(f func() float64, x, g []float32, h float64) float64 {
	realized, _ := GradCheckSteps(f, x, g, h)
	return realized
}

// GradCheckSteps is GradCheck with both of CentralDiff32's differences: it
// returns the largest error against the realized step, which is GradCheck's,
// and against the nominal 2h, with the same normalization. The experiments
// that choose a step and a tolerance measure with it what GradCheck checks.
func GradCheckSteps(f func() float64, x, g []float32, h float64) (realized, nominal float64) {
	scale := 1.0
	for _, gi := range g {
		scale = max(scale, math.Abs(float64(gi)))
	}
	for i := range x {
		r, n := CentralDiff32(f, x, i, h)
		realized = max(realized, math.Abs(float64(g[i])-r)/scale)
		nominal = max(nominal, math.Abs(float64(g[i])-n)/scale)
	}
	return realized, nominal
}
