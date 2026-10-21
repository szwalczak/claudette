// Package micrograd is a scalar automatic differentiation engine: a graph of
// float64 values that computes the derivative of its output with respect to
// every input in one backward pass, with a small MLP built on top of it. It is
// a tool for understanding backpropagation, far too slow for a real model: a
// training step runs at about 50 MFLOPS-equivalent, thousands of times slower
// than package tensor's matmul.
// The plan and derivations are in tasks/02-micrograd.md.
//
// Conventions:
//   - float64 throughout, so finite differences can check every gradient
//     with a tight tolerance.
//   - Domain errors follow the math package (Log(0) = −Inf, Log(−1) = NaN);
//     nothing panics on them.
package micrograd
