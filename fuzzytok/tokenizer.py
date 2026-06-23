"""
FuzzyTok — Continuous and Dynamic Tokenizer nn.Module
=====================================================

PyTorch wrapper exposing the tokenizer API, encapsulating Triton kernel calls.

Architecture:
    Input: [B, T] (Raw byte IDs, uint8/int)
    ↓ CharEmbedding → [B, channels, T]
    ↓ ResidualCausalBlock (Conv1D dilations=[1,2,4] + GELU)
    ↓ OutputProjection → [B, T, latent_dim]
    Output: Continuous context-aware latent embeddings

Global Receptive Field with kernel_size=3 and dilations=[1,2,4]:
    RF = 1 + 2·(1+2+4) = 15 characters (per block)
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .fuzzy_triton import causal_dilated_conv1d


class CausalDilatedConv1d(nn.Module):
    """
    Triton-accelerated Causal Dilated 1D Convolution.

    Implements strict causal masking: at temporal step 't', only
    positions {t, t-d, t-2d, ..., t-(K-1)·d} are accessed, where
    d is the dilation factor and K is the kernel size.

    Args:
        in_channels:  Number of input feature channels.
        out_channels: Number of output feature channels.
        kernel_size:  Size of the convolutional filter (default: 3).
        dilation:     Temporal dilation rate (default: 1).
        bias:         If True, adds a learnable bias (default: True).

    Shape:
        Input:  [B, in_channels, T]
        Output: [B, out_channels, T]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation

        # Kaiming uniform initialization for GELU activations
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if bias:
            fan_in = in_channels * kernel_size
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
            self.bias = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass using custom Triton kernel.

        Args:
            x: [B, C_in, T] Contiguous input tensor on GPU.

        Returns:
            [B, C_out, T] Causal convolution result tensor.
        """
        return causal_dilated_conv1d(
            x.contiguous(),
            self.weight,
            self.bias,
            self.dilation,
        )

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, "
            f"dilation={self.dilation}, "
            f"bias={self.bias is not None}"
        )


class ResidualCausalBlock(nn.Module):
    """
    Residual Causal Block with progressively increasing dilations.

    Internal Architecture:
        x_in = x
        for d in dilations:
            x = CausalDilatedConv1d(dilation=d)(x)
            x = LayerNorm(x)
            x = GELU(x)
        x = x + x_in  # Residual skip connection

    The dilation sequence (e.g., [1, 2, 4]) yields an exponentially
    growing receptive field without temporal resolution loss.

    Args:
        channels:    Number of channels (in == out for residual shortcut).
        kernel_size: Convolution filter size.
        dilations:   Sequence of dilation factors.
        dropout:     Dropout rate (default: 0.1).
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.dilations = list(dilations)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for d in dilations:
            self.convs.append(
                CausalDilatedConv1d(
                    in_channels=channels,
                    out_channels=channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    bias=True,
                )
            )
            # Normalization over channel dimension
            self.norms.append(nn.LayerNorm(channels))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with residual skip connection.

        Args:
            x: [B, channels, T]

        Returns:
            [B, channels, T] with sum residual connection.
        """
        residual = x

        for conv, norm in zip(self.convs, self.norms):
            # Triton Causal Dilated Conv1D
            x = conv(x)

            # LayerNorm: Transpose [B, C, T] -> [B, T, C] -> Norm -> [B, C, T]
            x = x.transpose(1, 2)
            x = norm(x)
            x = x.transpose(1, 2)

            # PyTorch GELU activation
            x = F.gelu(x)

            # Dropout
            x = self.dropout(x)

        # Residual add
        x = x + residual

        return x


class FuzzyTokenizer(nn.Module):
    """
    FuzzyTok: Continuous and Dynamic Tokenizer.

    Bypasses discrete BPE by reading raw characters/bytes and mapping
    them directly into a continuous latent space. Each sequence position
    is projected to a dense vector encoding multi-scale causal contexts.

    Args:
        vocab_size:  Size of character vocabulary (default: 256 for bytes).
        channels:    Internal hidden dimension (default: 256).
        latent_dim:  Output latent dimension (default: 512).
        kernel_size: Convolutional filter size (default: 3).
        num_blocks:  Number of stacked residual blocks (default: 2).
        dilations:   Dilations sequence per block (default: [1, 2, 4]).
        dropout:     Dropout rate (default: 0.1).

    Shape:
        Input:  [B, T] (int64 - Raw character/byte IDs)
        Output: [B, T, latent_dim] (float32 - Continuous latent embeddings)

    Example:
        >>> tokenizer = FuzzyTokenizer(vocab_size=256, channels=128, latent_dim=256)
        >>> tokenizer = tokenizer.cuda()
        >>> char_ids = torch.randint(0, 256, (4, 512), device='cuda')
        >>> embeddings = tokenizer(char_ids)
        >>> print(embeddings.shape)  # [4, 512, 256]
    """

    def __init__(
        self,
        vocab_size: int = 256,
        channels: int = 256,
        latent_dim: int = 512,
        kernel_size: int = 3,
        num_blocks: int = 2,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.channels = channels
        self.latent_dim = latent_dim
        self.kernel_size = kernel_size
        self.num_blocks = num_blocks

        # Character embedding projection
        self.char_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=channels,
        )

        self.embed_norm = nn.LayerNorm(channels)

        # Causal convolution residual block stack
        self.causal_blocks = nn.ModuleList([
            ResidualCausalBlock(
                channels=channels,
                kernel_size=kernel_size,
                dilations=dilations,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        ])

        self.final_norm = nn.LayerNorm(channels)

        # Output projection to continuous space
        self.output_proj = nn.Linear(channels, latent_dim)

        # Weights initialization
        nn.init.normal_(self.char_embedding.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, char_ids: Tensor) -> Tensor:
        """
        Maps raw character/byte IDs into continuous context embeddings.

        Args:
            char_ids: [B, T] Raw character ID tensor (int64) in [0, vocab_size).

        Returns:
            [B, T, latent_dim] Continuous context-aware representations.
        """
        # Embedding projection: [B, T] -> [B, T, channels]
        x = self.char_embedding(char_ids)

        x = self.embed_norm(x)

        # Transpose for convolutional channels: [B, T, C] -> [B, C, T]
        x = x.transpose(1, 2).contiguous()

        # Pass through residual stack
        for block in self.causal_blocks:
            x = block(x)

        # Transpose back: [B, C, T] -> [B, T, C]
        x = x.transpose(1, 2).contiguous()

        x = self.final_norm(x)

        # Project to target latent dimension
        x = self.output_proj(x)

        return x

    def encode_text(self, text: str, device: Optional[torch.device] = None) -> Tensor:
        """
        Helper method to encode raw string text to latent embeddings.

        Args:
            text:   Input text string.
            device: Target device (default: matches parameter device).

        Returns:
            [1, T, latent_dim] Continuous text representation tensor.
        """
        if device is None:
            device = next(self.parameters()).device

        # Encode text to UTF-8 byte ids
        byte_ids = list(text.encode("utf-8"))
        char_tensor = torch.tensor([byte_ids], dtype=torch.long, device=device)

        return self.forward(char_tensor)

    def get_receptive_field(self) -> int:
        """Calculates global temporal receptive field in character steps."""
        rf = 1
        for block in self.causal_blocks:
            for d in block.dilations:
                rf += (self.kernel_size - 1) * d
        return rf

    @torch.no_grad()
    def cosine_similarity_matrix(self, embeddings: Tensor) -> Tensor:
        """
        Calculates cosine similarity matrix between representations.

        Args:
            embeddings: [B, T, latent_dim]

        Returns:
            [B, T, T] Similarity matrix.
        """
        normed = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
        return torch.bmm(normed, normed.transpose(1, 2))

    def count_parameters(self) -> int:
        """Returns total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        rf = self.get_receptive_field()
        params = self.count_parameters()
        return (
            f"vocab_size={self.vocab_size}, "
            f"channels={self.channels}, "
            f"latent_dim={self.latent_dim}, "
            f"num_blocks={self.num_blocks}, "
            f"receptive_field={rf} chars, "
            f"total_params={params:,}"
        )
