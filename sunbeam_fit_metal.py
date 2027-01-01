"""Fused affine-4 fitting for Sunbeam BF16 projections on Apple GPUs."""

from functools import cache

import mlx.core as mx


@cache
def _fit32():
    """Fuse _fit_block for Metal's 32-value groups, keeping each group's FP32 work in one thread."""
    return mx.fast.metal_kernel(
        name="sunbeam_fit32",
        input_names=["weight"],
        output_names=["packed", "scales", "biases"],
        source="""
            // Match MLX's short-row reduction order and separate multiply/subtract rounding.
            #pragma clang fp contract(off) reassociate(off)
            uint i = thread_position_in_grid.x;
            float x[32], codes[32];
            float lo = INFINITY, hi = -INFINITY, mean = 0;
            for (uint j = 0; j < 32; ++j) {
                x[j] = float(weight[32 * i + j]);
                lo = min(lo, x[j]);
                hi = max(hi, x[j]);
                mean += x[j];
            }
            mean /= 32;
            float scale = max((hi - lo) / 15, 1e-9f), bias = lo;
            #pragma clang loop unroll(disable)
            for (uint step = 0; step < 4; ++step) {
                float center = 0, variance = 0, covariance = 0;
                for (uint j = 0; j < 32; ++j) {
                    codes[j] = clamp(rint((x[j] - bias) / scale), 0.f, 15.f);
                    center += codes[j];
                }
                center /= 32;
                for (uint j = 0; j < 32; ++j) {
                    float residual = codes[j] - center;
                    variance += residual * residual;
                    covariance += residual * x[j];
                }
                scale = max(covariance / max(variance, 1.f), 1e-9f);
                bias = mean - scale * center;
            }
            scales[i] = bfloat16_t(scale);
            biases[i] = bfloat16_t(bias);
            for (uint k = 0; k < 4; ++k) {
                uint word = 0;
                for (uint j = 0; j < 8; ++j) {
                    float code = clamp(rint((x[8 * k + j] - bias) / scale), 0.f, 15.f);
                    word |= uint(code) << (4 * j);
                }
                packed[4 * i + k] = word;
            }
        """,
    )


def fit32(weight: mx.array) -> tuple[mx.array, ...]:
    rows, width = weight.shape
    params = (rows, width // 32)
    return tuple(_fit32()(
        inputs=[weight], grid=(weight.size // 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, width // 8), params, params],
        output_dtypes=[mx.uint32, weight.dtype, weight.dtype],
    ))
