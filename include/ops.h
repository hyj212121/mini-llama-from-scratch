#pragma once

#include "tensor.h"
#include <cstddef>

/**
 * CPU operators for the transformer.
 * Callers preallocate output tensors; shape and storage are checked in all builds.
 */

// C = A * B; [M,K] * [K,N] -> [M,N]. Zero inner dimension gives a zero matrix.
void matmul(const Tensor& a, const Tensor& b, Tensor& c);

// Transpose (supports in-place transposition of square matrices).
void transpose(const Tensor& k, Tensor& k_T);

// Stable row-wise softmax. Allows -Inf masks; each nonempty row must contain a
// finite value. NaN, +Inf, and rows with no finite value are outside the domain.
void softmax(Tensor& x);

// Legacy interface: a single query corresponds to the last key; multiple queries start at position 0.
void attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& output);

// Explicit causal attention: query row i corresponds to absolute key position query_offset + i.
// Requires query_offset + q.rows <= k.rows; future keys/values do not enter dot products or weights.
void attention(const Tensor& q, const Tensor& k, const Tensor& v,
               Tensor& output, std::size_t query_offset);

// RMSNorm: output = x / sqrt(mean(x^2) + eps) * w。
// w has shape [1,x.cols]; eps is finite and nonnegative, the denominator must be nonzero,
// and output may be the same tensor as x.
void rmsnorm(const Tensor& x, const Tensor& w, Tensor& output, float eps = 1e-5f);

// SiLU (Swish-1), with an equivalent formula avoiding exponential overflow for negative inputs.
void silu(Tensor& x);

// SwiGLU: (SiLU(x * W_gate) * (x * W_up)) * W_down (element-wise gating).
void swiglu(const Tensor& x, const Tensor& w_gate, const Tensor& w_up,
            const Tensor& w_down, Tensor& output);

// RoPE: adjacent pairs (0,1), (2,3), ...; the feature width must be even.
// Preserves the original weight layout. theta_base must be finite and positive; pos + row overflow is checked.
void rope(Tensor& x, std::size_t pos, float theta_base = 10000.0f);

// In-place residual addition a += b.
void add(Tensor& a, const Tensor& b);
