"""
FuzzyTok — Triton GPU Kernels for Channel-Tiled Causal Dilated 1D Convolution
============================================================================

Custom kernels written in OpenAI Triton (@triton.jit) implementing 2D channel
tiling and register occupancy optimization for CUDA execution.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd import Function


# ============================================================================
# FORWARD KERNEL — Causal Conv1D with Channel Tiling
# ============================================================================

@triton.jit
def _causal_dilated_conv1d_fwd_kernel(
    input_ptr,          # [B, C_in, T]
    weight_ptr,         # [C_out, C_in, K]
    bias_ptr,           # [C_out]
    output_ptr,         # [B, C_out, T]
    in_channels,        # C_in
    out_channels,       # C_out
    seq_len,            # T
    dilation,           # d
    stride_ib, stride_ic, stride_it,
    stride_woc, stride_wic, stride_wk,
    stride_ob, stride_oo, stride_ot,
    HAS_BIAS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C_OUT: tl.constexpr,
    BLOCK_C_IN: tl.constexpr,
):
    pid_b = tl.program_id(0)      # Batch index
    pid_co = tl.program_id(1)     # Output channel block index
    pid_t = tl.program_id(2)      # Time block index

    co_start = pid_co * BLOCK_C_OUT
    t_start = pid_t * BLOCK_T

    co_offsets = co_start + tl.arange(0, BLOCK_C_OUT)
    t_offsets = t_start + tl.arange(0, BLOCK_T)

    co_mask = co_offsets < out_channels
    t_mask = t_offsets < seq_len

    # Accumulator tile: [BLOCK_C_OUT, BLOCK_T]
    acc = tl.zeros([BLOCK_C_OUT, BLOCK_T], dtype=tl.float32)

    # Base pointer for the current batch
    input_base = input_ptr + pid_b * stride_ib

    # Loop over input channels in blocks
    for c_start in range(0, in_channels, BLOCK_C_IN):
        c_offsets = c_start + tl.arange(0, BLOCK_C_IN)
        c_mask = c_offsets < in_channels
        w_mask = co_mask[:, None] & c_mask[None, :]

        # Iterate over filter spatial positions (fully unrolled at compile time)
        for k in tl.static_range(KERNEL_SIZE):
            src_t = t_offsets - k * dilation
            causal_mask = src_t >= 0
            valid_mask = c_mask[:, None] & (causal_mask & t_mask)[None, :]
            clamped_t = tl.where(causal_mask, src_t, 0)

            # Load input block: [BLOCK_C_IN, BLOCK_T]
            x_addrs = input_base + c_offsets[:, None] * stride_ic + clamped_t[None, :] * stride_it
            x_vals = tl.load(x_addrs, mask=valid_mask, other=0.0)

            # Load weights block: [BLOCK_C_OUT, BLOCK_C_IN]
            w_addrs = (
                weight_ptr 
                + co_offsets[:, None] * stride_woc 
                + c_offsets[None, :] * stride_wic 
                + k * stride_wk
            )
            w_vals = tl.load(w_addrs, mask=w_mask, other=0.0)

            # Accumulate via Tensor Core MMA arithmetic
            acc += tl.dot(w_vals, x_vals)

    # Add optional bias vector
    if HAS_BIAS:
        bias_addrs = bias_ptr + co_offsets
        bias_vals = tl.load(bias_addrs, mask=co_mask, other=0.0)
        acc += bias_vals[:, None]

    # Write output tile to global VRAM memory
    out_base = output_ptr + pid_b * stride_ob
    out_addrs = out_base + co_offsets[:, None] * stride_oo + t_offsets[None, :] * stride_ot
    out_mask = co_mask[:, None] & t_mask[None, :]
    tl.store(out_addrs, acc, mask=out_mask)


# ============================================================================
# BACKWARD KERNEL — Gradient with respect to Input
# ============================================================================

@triton.jit
def _causal_dilated_conv1d_bwd_input_kernel(
    grad_output_ptr,    # [B, C_out, T]
    weight_ptr,         # [C_out, C_in, K]
    grad_input_ptr,     # [B, C_in, T]
    in_channels,        # C_in
    out_channels,       # C_out
    seq_len,            # T
    dilation,           # d
    stride_gob, stride_goo, stride_got,
    stride_woc, stride_wic, stride_wk,
    stride_gib, stride_gic, stride_git,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C_OUT: tl.constexpr,
    BLOCK_C_IN: tl.constexpr,
):
    pid_b = tl.program_id(0)      # Batch index
    pid_ci = tl.program_id(1)     # Input channel block index
    pid_t = tl.program_id(2)      # Time block index

    ci_start = pid_ci * BLOCK_C_IN
    t_start = pid_t * BLOCK_T

    ci_offsets = ci_start + tl.arange(0, BLOCK_C_IN)
    t_offsets = t_start + tl.arange(0, BLOCK_T)

    ci_mask = ci_offsets < in_channels
    t_mask = t_offsets < seq_len

    # Accumulator tile: [BLOCK_C_IN, BLOCK_T]
    acc = tl.zeros([BLOCK_C_IN, BLOCK_T], dtype=tl.float32)

    go_base = grad_output_ptr + pid_b * stride_gob

    # Loop over output channels in blocks
    for co_start in range(0, out_channels, BLOCK_C_OUT):
        co_offsets = co_start + tl.arange(0, BLOCK_C_OUT)
        co_mask = co_offsets < out_channels
        w_mask = ci_mask[:, None] & co_mask[None, :]

        # Iterate over filter spatial positions (fully unrolled)
        for k in tl.static_range(KERNEL_SIZE):
            # For input gradient, we project forward: t + k * d
            dst_t = t_offsets + k * dilation
            valid_mask = co_mask[:, None] & ((dst_t < seq_len) & t_mask)[None, :]
            clamped_t = tl.where(dst_t < seq_len, dst_t, 0)

            # Load grad_output: [BLOCK_C_OUT, BLOCK_T]
            go_addrs = go_base + co_offsets[:, None] * stride_goo + clamped_t[None, :] * stride_got
            go_vals = tl.load(go_addrs, mask=valid_mask, other=0.0)

            # Load transposed weights block: [BLOCK_C_IN, BLOCK_C_OUT]
            w_addrs = (
                weight_ptr 
                + co_offsets[None, :] * stride_woc 
                + ci_offsets[:, None] * stride_wic 
                + k * stride_wk
            )
            w_vals = tl.load(w_addrs, mask=w_mask, other=0.0)

            # Accumulate via Tensor Core MMA arithmetic
            acc += tl.dot(w_vals, go_vals)

    # Write grad_input tile to global VRAM
    gi_base = grad_input_ptr + pid_b * stride_gib
    gi_addrs = gi_base + ci_offsets[:, None] * stride_gic + t_offsets[None, :] * stride_git
    gi_mask = ci_mask[:, None] & t_mask[None, :]
    tl.store(gi_addrs, acc, mask=gi_mask)


# ============================================================================
# BACKWARD KERNEL — Gradient with respect to Weight
# ============================================================================

@triton.jit
def _causal_dilated_conv1d_bwd_weight_kernel(
    grad_output_ptr,    # [B, C_out, T]
    input_ptr,          # [B, C_in, T]
    grad_weight_ptr,    # [C_out, C_in, K]  (output)
    in_channels,        # C_in
    out_channels,       # C_out
    batch_size,
    seq_len,
    dilation,
    stride_gob, stride_goo, stride_got,
    stride_ib, stride_ic, stride_it,
    stride_gwoc, stride_gwic, stride_gwk,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C_OUT: tl.constexpr,
    BLOCK_C_IN: tl.constexpr,
):
    pid_co = tl.program_id(0)     # Output channel block index
    pid_ci = tl.program_id(1)     # Input channel block index
    pid_k = tl.program_id(2)      # Filter index k

    co_start = pid_co * BLOCK_C_OUT
    ci_start = pid_ci * BLOCK_C_IN

    co_offsets = co_start + tl.arange(0, BLOCK_C_OUT)
    ci_offsets = ci_start + tl.arange(0, BLOCK_C_IN)

    co_mask = co_offsets < out_channels
    ci_mask = ci_offsets < in_channels

    # Accumulator tile: [BLOCK_C_OUT, BLOCK_C_IN]
    acc = tl.zeros([BLOCK_C_OUT, BLOCK_C_IN], dtype=tl.float32)

    for b in range(batch_size):
        go_base = grad_output_ptr + b * stride_gob
        in_base = input_ptr + b * stride_ib

        for t_start in range(0, seq_len, BLOCK_T):
            t_offsets = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < seq_len

            src_t = t_offsets - pid_k * dilation
            causal_mask = src_t >= 0
            
            # Load grad_output block: [BLOCK_C_OUT, BLOCK_T]
            go_addrs = go_base + co_offsets[:, None] * stride_goo + t_offsets[None, :] * stride_got
            go_mask = co_mask[:, None] & t_mask[None, :]
            go_vals = tl.load(go_addrs, mask=go_mask, other=0.0)

            # Load transposed input block: [BLOCK_T, BLOCK_C_IN]
            clamped_t = tl.where(causal_mask, src_t, 0)
            in_addrs = in_base + ci_offsets[None, :] * stride_ic + clamped_t[:, None] * stride_it
            in_mask = ci_mask[None, :] & (causal_mask & t_mask)[:, None]
            in_vals = tl.load(in_addrs, mask=in_mask, other=0.0)

            # Accumulate via Tensor Core MMA arithmetic
            acc += tl.dot(go_vals, in_vals)

    # Write grad_weight tile to global VRAM
    gw_addrs = (
        grad_weight_ptr 
        + co_offsets[:, None] * stride_gwoc 
        + ci_offsets[None, :] * stride_gwic 
        + pid_k * stride_gwk
    )
    gw_mask = co_mask[:, None] & ci_mask[None, :]
    tl.store(gw_addrs, acc, mask=gw_mask)


def _select_block_t(seq_len: int) -> int:
    """Selects optimal BLOCK_T based on the sequence length."""
    if seq_len <= 128:
        return 32
    elif seq_len <= 512:
        return 64
    elif seq_len <= 2048:
        return 128
    else:
        return 256


def _select_block_c(channels: int) -> int:
    """Selects optimal BLOCK_C to prevent GPU register spilling on Turing SMs."""
    return 32


class CausalDilatedConv1dTriton(Function):
    """
    PyTorch Autograd Function connecting custom Triton kernels to the backpropagation graph.
    """

    @staticmethod
    def forward(
        ctx,
        input: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        dilation: int,
    ) -> Tensor:
        assert input.is_cuda and weight.is_cuda, "Tensors must be on CUDA device"
        assert input.is_contiguous() and weight.is_contiguous(), "Tensors must be contiguous"

        B, C_in, T = input.shape
        C_out, C_in_w, K = weight.shape
        assert C_in == C_in_w, f"Channel mismatch: input={C_in}, weight={C_in_w}"

        has_bias = bias is not None
        if has_bias:
            assert bias.is_cuda and bias.is_contiguous()

        output = torch.empty(B, C_out, T, device=input.device, dtype=input.dtype)

        BLOCK_T = _select_block_t(T)
        BLOCK_C_OUT = _select_block_c(C_out)
        BLOCK_C_IN = _select_block_c(C_in)

        grid = (B, triton.cdiv(C_out, BLOCK_C_OUT), triton.cdiv(T, BLOCK_T))

        _causal_dilated_conv1d_fwd_kernel[grid](
            input, weight, bias if has_bias else input,
            output,
            C_in, C_out, T, dilation,
            input.stride(0), input.stride(1), input.stride(2),
            weight.stride(0), weight.stride(1), weight.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            HAS_BIAS=has_bias,
            KERNEL_SIZE=K,
            BLOCK_T=BLOCK_T,
            BLOCK_C_OUT=BLOCK_C_OUT,
            BLOCK_C_IN=BLOCK_C_IN,
        )

        ctx.save_for_backward(input, weight, bias)
        ctx.dilation = dilation
        ctx.kernel_size = K

        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tuple[Optional[Tensor], ...]:
        input, weight, bias = ctx.saved_tensors
        dilation = ctx.dilation
        K = ctx.kernel_size

        B, C_in, T = input.shape
        C_out = weight.shape[0]
        has_bias = bias is not None

        grad_output = grad_output.contiguous()
        BLOCK_T = _select_block_t(T)
        BLOCK_C_OUT = _select_block_c(C_out)
        BLOCK_C_IN = _select_block_c(C_in)

        # Gradient with respect to input
        grad_input = torch.empty_like(input)
        grid_gi = (B, triton.cdiv(C_in, BLOCK_C_IN), triton.cdiv(T, BLOCK_T))

        _causal_dilated_conv1d_bwd_input_kernel[grid_gi](
            grad_output, weight, grad_input,
            C_in, C_out, T, dilation,
            grad_output.stride(0), grad_output.stride(1), grad_output.stride(2),
            weight.stride(0), weight.stride(1), weight.stride(2),
            grad_input.stride(0), grad_input.stride(1), grad_input.stride(2),
            KERNEL_SIZE=K,
            BLOCK_T=BLOCK_T,
            BLOCK_C_OUT=BLOCK_C_OUT,
            BLOCK_C_IN=BLOCK_C_IN,
        )

        # Gradient with respect to weight
        grad_weight = torch.empty_like(weight)
        grid_gw = (triton.cdiv(C_out, BLOCK_C_OUT), triton.cdiv(C_in, BLOCK_C_IN), K)

        _causal_dilated_conv1d_bwd_weight_kernel[grid_gw](
            grad_output, input, grad_weight,
            C_in, C_out, B, T, dilation,
            grad_output.stride(0), grad_output.stride(1), grad_output.stride(2),
            input.stride(0), input.stride(1), input.stride(2),
            grad_weight.stride(0), grad_weight.stride(1), grad_weight.stride(2),
            KERNEL_SIZE=K,
            BLOCK_T=BLOCK_T,
            BLOCK_C_OUT=BLOCK_C_OUT,
            BLOCK_C_IN=BLOCK_C_IN,
        )

        # Gradient with respect to bias
        grad_bias: Optional[Tensor] = None
        if has_bias:
            grad_bias = grad_output.sum(dim=(0, 2))

        return grad_input, grad_weight, grad_bias, None


# ============================================================================
# HIGH LEVEL PYTHON API
# ============================================================================

def causal_dilated_conv1d(
    input: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    dilation: int = 1,
) -> Tensor:
    """
    Executes a causal dilated 1D convolution using custom channel-tiled Triton kernels.

    Args:
        input:    [B, C_in, T] Input activation tensor.
        weight:   [C_out, C_in, K] Filter weights tensor.
        bias:     [C_out] optional bias vector tensor.
        dilation: Dilator factor (default: 1).

    Returns:
        output:   [B, C_out, T] Output activation tensor.
    """
    return CausalDilatedConv1dTriton.apply(input, weight, bias, dilation)
