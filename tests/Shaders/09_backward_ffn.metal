/**
 * 08_backward_ffn.metal
 * Step 8: FFN Backward — GELU Derivative Integration
 *
 * Backward pass for FFN linear1 + GELU:
 *   Forward:  pre_gelu = X @ W1,  hidden = GELU(pre_gelu)
 *   Backward: grad_pre_gelu = grad_hidden ⊙ GELU'(pre_gelu)
 *
 * The GELU derivative is applied element-wise BEFORE the backward GEMM
 * for linear1. This kernel fuses the element-wise GELU derivative
 * multiplication with the pre_gelu saved activation.
 *
 * Buffer Convention (ffn_gelu_backward):
 *   [0] grad_hidden  — [seq_len × dFF] float (input: upstream gradient)
 *   [1] pre_gelu     — [seq_len × dFF] half  (saved from forward)
 *   [2] grad_pre_gelu — [seq_len × dFF] float (output: grad * GELU'(pre_gelu))
 *   [29] ModelConfig  [30] TrainConfig
 *
 *   Dispatch: (dFF, seq_len, 1) threads — element-per-thread, 2D grid
 */

#include "00_engine_config.metal"

// ────────────────────────────────────────────────────────
// GELU derivative — exact tanh version
// d/dx [0.5 * x * (1 + tanh(inner))]
// where inner = sqrt(2/π) * (x + 0.044715 * x³)
//
// = 0.5 * (1 + tanh(inner)) + 0.5 * x * sech²(inner) * dinnerx
// where dinnerx = sqrt(2/π) * (1 + 3 * 0.044715 * x²)
// ────────────────────────────────────────────────────────

inline float gelu_derivative(float x) {
    x = clamp(x, -100.0f, 100.0f);
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x2 = x * x;
    float x3 = x2 * x;
    float inner = sqrt_2_over_pi * (x + coeff * x3);
    float tanh_inner = tanh(inner);
    float sech2 = 1.0f - tanh_inner * tanh_inner;
    float d_inner = sqrt_2_over_pi * (1.0f + 3.0f * coeff * x2);
    return 0.5f * (1.0f + tanh_inner) + 0.5f * x * sech2 * d_inner;
}

// ────────────────────────────────────────────────────────
// FFN GELU Backward — Element-wise derivative application
//
// grad_pre_gelu[i] = grad_hidden[i] * GELU'(pre_gelu[i])
//
// This is an element-wise kernel — no GEMM needed.
// Output is then used as input to linear_backward_weight/input
// for the W1 gradient computation.
// ────────────────────────────────────────────────────────

kernel void ffn_gelu_backward(
    device const float* grad_hidden  [[buffer(0)]],
    device const half*  pre_gelu     [[buffer(1)]],
    device float*       grad_pre_gelu [[buffer(2)]],
    constant ModelConfig& config     [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train      [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint d_ff = config.d_ff;
    uint seq_len = train.seq_len;

    if (col >= d_ff || row >= seq_len) return;

    uint idx = row * d_ff + col;
    float pg = float(pre_gelu[idx]);
    float gh = grad_hidden[idx];

    // Apply GELU derivative
    float gd = gelu_derivative(pg);
    float result = gh * gd;

    // NaN guard
    grad_pre_gelu[idx] = select(result, 0.0f, isnan(result) || isinf(result));
}

inline float swiglu_sigmoid(float x) {
    x = clamp(x, -100.0f, 100.0f);
    return 1.0f / (1.0f + exp(-x));
}

inline float swiglu_silu(float x) {
    return x * swiglu_sigmoid(x);
}

inline float swiglu_silu_derivative(float x) {
    float sig = swiglu_sigmoid(x);
    return sig * (1.0f + x * (1.0f - sig));
}

kernel void ffn_swiglu_backward(
    device const float* grad_hidden       [[buffer(0)]],
    device const float* gate_values       [[buffer(1)]],
    device const float* up_values         [[buffer(2)]],
    device float*       grad_gate_values  [[buffer(3)]],
    device float*       grad_up_values    [[buffer(4)]],
    constant ModelConfig& config          [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train           [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint d_ff = config.d_ff;
    uint seq_len = train.seq_len;

    if (col >= d_ff || row >= seq_len) return;

    uint idx = row * d_ff + col;
    float grad = grad_hidden[idx];
    float gate = gate_values[idx];
    float up = up_values[idx];

    float silu_gate = swiglu_silu(gate);
    float grad_gate = grad * up * swiglu_silu_derivative(gate);
    float grad_up = grad * silu_gate;

    grad_gate_values[idx] = select(grad_gate, 0.0f, isnan(grad_gate) || isinf(grad_gate));
    grad_up_values[idx] = select(grad_up, 0.0f, isnan(grad_up) || isinf(grad_up));
}
