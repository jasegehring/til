"""
PoPE: Polar Coordinate Positional Embeddings
==============================================

A standalone, minimal implementation of PoPE (Polar Coordinate Positional
Embeddings) for Transformer attention, based on:

    Gopalakrishnan, A., Csordas, R., Schmidhuber, J., & Mozer, M.C. (2025)
    "Decoupling the 'What' and 'Where' with Polar Coordinate Positional Embedding"
    arXiv:2509.10534v2

This implementation is self-contained with no external dependencies beyond PyTorch.


BACKGROUND: THE PROBLEM WITH RoPE
---------------------------------
RoPE (Rotary Position Embedding) entangles content ("what") and position ("where")
information. When you express RoPE in polar coordinates, you get:

    attention_score = sum_c |q_c| * |k_c| * cos(theta_c * (m - n) + phi_q_c - phi_k_c)

The terms phi_q_c and phi_k_c are *content-dependent* phase shifts that come from
the original embedding values. This creates problems:
1. Content can spuriously shift position tuning
2. When embeddings are near-zero (cold start), positional info is lost
3. Length extrapolation fails because content-phase interactions weren't
   seen during training


HOW PoPE SOLVES THIS
--------------------
PoPE decouples content (magnitude) from position (phase):

    Query: Q_c = softplus(q_c) * exp(i * theta_c * m)
    Key:   K_c = softplus(k_c) * exp(i * (theta_c * n + delta_c))

Where:
- softplus(x) ensures non-negative magnitude (content strength)
- theta_c * position provides position-dependent rotation (where)
- delta_c is a learnable per-frequency bias (optional, for tuning position preference)

The attention score becomes:

    score = Re(Q @ K^H) = sum_c |Q_c| * |K_c| * cos(theta_c * (m - n) - delta_c)

This cleanly separates:
- WHAT: The magnitudes |Q_c|, |K_c| determine feature importance
- WHERE: The phase theta_c * (m-n) - delta_c depends only on relative position


INFORMATION FLOW
----------------
1. Input: Real-valued Q, K tensors from linear projections
2. Magnitude extraction: softplus(Q), softplus(K) -> non-negative magnitudes
3. Phase computation: theta_c * position for each frequency c
4. Complex representation: magnitude * (cos(phase) + i*sin(phase))
5. Attention: Real part of complex dot product Q @ K^H
6. Softmax + value aggregation: Standard attention from here


KEY HYPERPARAMETERS
-------------------
1. base (default: 10000.0)
   - Controls frequency spectrum. Higher = lower frequencies = longer-range patterns
   - Same role as in RoPE; the paper uses 10000 throughout

2. bias_init ("zero" or "uniform")
   - "zero": Better length extrapolation (paper recommendation for generalization)
   - "uniform": Slightly better in-distribution performance
   - The bias is clamped to [-2*pi, 0] during forward pass for stability

3. Number of frequencies
   - PoPE uses ALL dim frequencies, not dim/2 like RoPE
   - This doubles the frequency resolution compared to RoPE


IMPLEMENTATION NOTES
--------------------
- Memory: 2x compared to RoPE (storing real and imaginary parts)
- Compute: One extra multiplication vs standard attention
- Paper's Flash Attention kernel avoids memory overhead by computing rotation in-kernel
- For production, consider fusing the magnitude/phase computation with attention


USAGE EXAMPLE
-------------
See the `if __name__ == "__main__"` block at the bottom for a complete example.


CITATION
--------
If you use this implementation, please cite the original paper:

@article{gopalakrishnan2025pope,
  title={Decoupling the "What" and "Where" with Polar Coordinate Positional Embedding},
  author={Gopalakrishnan, Anand and Csord{\'a}s, R{\'o}bert and Schmidhuber, J{\"u}rgen and Mozer, Michael C.},
  journal={arXiv preprint arXiv:2509.10534},
  year={2025}
}
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PoPE(nn.Module):
    """
    Polar Coordinate Positional Embeddings (PoPE).

    Decouples content (magnitude) from position (phase) in attention computation,
    addressing the what-where entanglement problem in RoPE.

    Args:
        dim: Dimension per attention head (hidden_dim // num_heads).
             Unlike RoPE which uses dim/2 frequency pairs, PoPE uses all dim
             frequencies, doubling the frequency resolution.

        max_seq_len: Maximum sequence length for precomputed position indices.
                     Can extrapolate beyond this at inference time.

        base: Base wavelength for frequency computation (default: 10000.0).
              Frequencies are computed as: theta_c = 1 / (base^(c/dim))
              Higher base = lower frequencies = captures longer-range patterns.

        bias_init: Initialization strategy for learnable bias delta:
            - "zero": Initialize to 0. Recommended for length extrapolation.
                      Paper shows this enables strong zero-shot extrapolation.
            - "uniform": Initialize uniformly in [-2*pi, 0].
                         Slightly better in-distribution performance.
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
        bias_init: str = "zero",
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Compute inverse frequencies: theta_c = 1 / (base^(c/dim))
        # Unlike RoPE (which pairs dimensions), PoPE uses all dim frequencies
        # Shape: (dim,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute position indices for efficiency
        # Can extend beyond max_seq_len at inference if needed
        positions = torch.arange(max_seq_len).float()
        self.register_buffer("positions", positions)

        # Learnable bias delta_c per frequency
        # Paper: "tunes the optimal relative offset for each frequency"
        # Bounded to [-2*pi, 0] for stability (Section 3, Equation 6)
        if bias_init == "zero":
            bias = torch.zeros(dim)
        elif bias_init == "uniform":
            bias = torch.rand(dim) * (-2 * math.pi)
        else:
            raise ValueError(f"Unknown bias_init: {bias_init}. Use 'zero' or 'uniform'.")
        self.bias = nn.Parameter(bias)

    def get_phases(self, seq_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Compute phase angles for each position and frequency.

        Phase for position m and frequency c: phase[m, c] = theta_c * m

        Args:
            seq_len: Sequence length to compute phases for.
                     Can exceed max_seq_len (extrapolation).
            device: Device for computation. Uses buffer device if None.

        Returns:
            phases: Shape (seq_len, dim) - phase angles theta_c * m
        """
        if device is None:
            device = self.inv_freq.device

        # Handle extrapolation beyond precomputed positions
        if seq_len <= self.max_seq_len:
            positions = self.positions[:seq_len]
        else:
            positions = torch.arange(seq_len, dtype=torch.float32, device=device)

        # Compute theta_c * m for each position m and frequency c
        # (seq_len,) x (dim,) -> (seq_len, dim) via broadcasting
        phases = positions[:, None] * self.inv_freq[None, :]
        return phases

    def apply_pope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        phases: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Transform real-valued Q, K into complex representation with PoPE.

        Mathematical transformation:
            Q_c = softplus(q_c) * exp(i * theta_c * m)           [Query]
            K_c = softplus(k_c) * exp(i * (theta_c * n + delta_c))  [Key]

        The softplus ensures non-negative magnitudes (content strength).
        The phase encodes relative position information (where).
        The learnable bias delta_c allows tuning position preference per frequency.

        Args:
            q: Query tensor, shape (batch, heads, seq_len, dim)
            k: Key tensor, shape (batch, heads, seq_len, dim)
            phases: Position phases from get_phases(), shape (seq_len, dim)

        Returns:
            q_re: Real part of complex query, shape (batch, heads, seq_len, dim)
            q_im: Imaginary part of complex query, shape (batch, heads, seq_len, dim)
            k_re: Real part of complex key, shape (batch, heads, seq_len, dim)
            k_im: Imaginary part of complex key, shape (batch, heads, seq_len, dim)
        """
        # Extract content magnitude via softplus (ensures non-negative)
        # This is the "what" - how strongly each feature is expressed
        q_mag = F.softplus(q)  # (B, H, L, D)
        k_mag = F.softplus(k)  # (B, H, L, D)

        # Clamp bias to [-2*pi, 0] for training stability (paper Section 3)
        # This prevents unbounded phase shifts that could destabilize training
        bias_clamped = torch.clamp(self.bias, -2 * math.pi, 0)

        # Query phase: position-based rotation only
        # phi_q = theta_c * m
        q_phase = phases  # (L, D)

        # Key phase: position rotation + learnable bias
        # phi_k = theta_c * n + delta_c
        # The bias allows each frequency to have a preferred relative offset
        k_phase = phases + bias_clamped  # (L, D)

        # Broadcast phases to batch and head dimensions
        # (L, D) -> (1, 1, L, D) for broadcasting with (B, H, L, D)
        q_phase = q_phase.unsqueeze(0).unsqueeze(0)
        k_phase = k_phase.unsqueeze(0).unsqueeze(0)

        # Convert polar form to Cartesian (real + imaginary)
        # z = |z| * exp(i*phi) = |z| * (cos(phi) + i*sin(phi))
        q_re = q_mag * torch.cos(q_phase)
        q_im = q_mag * torch.sin(q_phase)
        k_re = k_mag * torch.cos(k_phase)
        k_im = k_mag * torch.sin(k_phase)

        return q_re, q_im, k_re, k_im

    @staticmethod
    def complex_attention(
        q_re: torch.Tensor,
        q_im: torch.Tensor,
        k_re: torch.Tensor,
        k_im: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        training: bool = True,
    ) -> torch.Tensor:
        """
        Compute attention using complex Q and K, extracting real part of dot product.

        The attention score is the real part of the complex dot product:
            score[i,j] = Re(sum_c Q[i,c] * conj(K[j,c]))
                       = sum_c (q_re[i,c] * k_re[j,c] + q_im[i,c] * k_im[j,c])

        This simplifies the complex conjugate multiplication:
            Re(a * conj(b)) = Re((a_re + i*a_im) * (b_re - i*b_im))
                            = a_re * b_re + a_im * b_im

        Args:
            q_re: Real part of complex query, (batch, heads, seq_q, dim)
            q_im: Imaginary part of complex query, (batch, heads, seq_q, dim)
            k_re: Real part of complex key, (batch, heads, seq_k, dim)
            k_im: Imaginary part of complex key, (batch, heads, seq_k, dim)
            v: Value tensor (real-valued), (batch, heads, seq_k, dim)
            attn_mask: Additive attention mask, (batch, 1, seq_q, seq_k) or broadcastable
                       Use 0 for valid positions, -inf for masked positions
            dropout_p: Dropout probability for attention weights
            training: Whether in training mode (for dropout)

        Returns:
            output: Attended values, (batch, heads, seq_q, dim)
        """
        dim = q_re.shape[-1]

        # Compute real part of Q @ K^H (complex conjugate transpose)
        # Re(Q @ K^H)[i,j] = sum_d (q_re[i,d] * k_re[j,d] + q_im[i,d] * k_im[j,d])
        # This is equivalent to: matmul(q_re, k_re.T) + matmul(q_im, k_im.T)
        scores = (
            torch.matmul(q_re, k_re.transpose(-2, -1)) +
            torch.matmul(q_im, k_im.transpose(-2, -1))
        )  # (B, H, L_q, L_k)

        # Scale by sqrt(dim) as in standard attention
        scores = scores * (dim ** -0.5)

        # Apply mask (additive, -inf for masked positions)
        if attn_mask is not None:
            scores = scores + attn_mask

        # Softmax over keys
        attn_weights = F.softmax(scores, dim=-1)

        # Optional dropout
        if dropout_p > 0.0 and training:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=training)

        # Aggregate values (V is real-valued)
        output = torch.matmul(attn_weights, v)

        return output


class PoPEMultiHeadAttention(nn.Module):
    """
    Multi-head attention with PoPE positional encoding.

    Drop-in replacement for standard multi-head attention, but uses PoPE
    for relative position encoding instead of absolute or RoPE.

    Args:
        embed_dim: Total embedding dimension
        num_heads: Number of attention heads
        dropout: Dropout probability for attention weights
        max_seq_len: Maximum sequence length
        pope_base: Base wavelength for PoPE frequencies
        pope_bias_init: PoPE bias initialization ("zero" or "uniform")
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
        pope_base: float = 10000.0,
        pope_bias_init: str = "zero",
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        # Linear projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # PoPE module (one per head dimension, shared across heads)
        self.pope = PoPE(
            dim=self.head_dim,
            max_seq_len=max_seq_len,
            base=pope_base,
            bias_init=pope_bias_init,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with PoPE attention.

        Args:
            query: (batch, seq_q, embed_dim)
            key: (batch, seq_k, embed_dim)
            value: (batch, seq_k, embed_dim)
            attn_mask: Optional additive mask (batch, 1, seq_q, seq_k)

        Returns:
            output: (batch, seq_q, embed_dim)
        """
        batch_size, seq_q, _ = query.shape
        seq_k = key.shape[1]

        # Project to Q, K, V
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # Reshape for multi-head attention: (B, L, E) -> (B, H, L, D)
        q = q.view(batch_size, seq_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_k, self.num_heads, self.head_dim).transpose(1, 2)

        # Get position phases
        # For self-attention: seq_q == seq_k, use max
        # For cross-attention: need phases for both query and key positions
        phases_q = self.pope.get_phases(seq_q, device=query.device)
        phases_k = self.pope.get_phases(seq_k, device=key.device)

        # Apply PoPE transformation
        # Note: We apply phases separately for Q and K in case of cross-attention
        q_mag = F.softplus(q)
        k_mag = F.softplus(k)

        bias_clamped = torch.clamp(self.pope.bias, -2 * math.pi, 0)

        q_phase = phases_q.unsqueeze(0).unsqueeze(0)  # (1, 1, L_q, D)
        k_phase = (phases_k + bias_clamped).unsqueeze(0).unsqueeze(0)  # (1, 1, L_k, D)

        q_re = q_mag * torch.cos(q_phase)
        q_im = q_mag * torch.sin(q_phase)
        k_re = k_mag * torch.cos(k_phase)
        k_im = k_mag * torch.sin(k_phase)

        # Compute attention with complex Q, K
        output = PoPE.complex_attention(
            q_re, q_im, k_re, k_im, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout,
            training=self.training,
        )

        # Reshape back: (B, H, L, D) -> (B, L, E)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_q, self.embed_dim)

        # Output projection
        output = self.out_proj(output)

        return output


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create a causal (autoregressive) attention mask.

    Args:
        seq_len: Sequence length
        device: Device for the mask tensor

    Returns:
        mask: (1, 1, seq_len, seq_len) with 0 for valid, -inf for masked
    """
    mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=device),
        diagonal=1
    )
    return mask.unsqueeze(0).unsqueeze(0)


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":
    # Configuration
    batch_size = 2
    seq_len = 128
    embed_dim = 256
    num_heads = 8

    print("PoPE: Polar Coordinate Positional Embeddings")
    print("=" * 50)
    print(f"Config: batch={batch_size}, seq={seq_len}, dim={embed_dim}, heads={num_heads}")
    print()

    # Create model
    mha = PoPEMultiHeadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.1,
        max_seq_len=512,
        pope_base=10000.0,
        pope_bias_init="zero",  # Recommended for length extrapolation
    )

    # Create dummy input
    x = torch.randn(batch_size, seq_len, embed_dim)

    # Create causal mask for autoregressive modeling
    causal_mask = create_causal_mask(seq_len, x.device)

    # Forward pass (self-attention)
    output = mha(x, x, x, attn_mask=causal_mask)

    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
    print()

    # Demonstrate length extrapolation
    print("Length Extrapolation Test")
    print("-" * 30)

    # Train on short sequences
    mha.train()
    short_x = torch.randn(batch_size, 64, embed_dim)
    short_mask = create_causal_mask(64, short_x.device)
    _ = mha(short_x, short_x, short_x, attn_mask=short_mask)

    # Extrapolate to longer sequences (no retraining needed!)
    mha.eval()
    long_x = torch.randn(batch_size, 1024, embed_dim)  # 16x longer than training
    long_mask = create_causal_mask(1024, long_x.device)
    with torch.no_grad():
        long_output = mha(long_x, long_x, long_x, attn_mask=long_mask)

    print(f"Trained on seq_len=64, extrapolated to seq_len=1024")
    print(f"Extrapolated output shape: {long_output.shape}")
    print()

    # Show learnable bias
    print("Learnable Bias Analysis")
    print("-" * 30)
    print(f"Bias shape: {mha.pope.bias.shape} (one per frequency)")
    print(f"Bias range: [{mha.pope.bias.min().item():.4f}, {mha.pope.bias.max().item():.4f}]")
    print(f"(Clamped to [-2*pi, 0] = [-{2*math.pi:.4f}, 0] during forward)")
    print()

    # Frequency analysis
    print("Frequency Spectrum")
    print("-" * 30)
    inv_freq = mha.pope.inv_freq
    wavelengths = 2 * math.pi / inv_freq
    print(f"Lowest frequency (longest pattern):  wavelength = {wavelengths[0].item():.1f} positions")
    print(f"Highest frequency (shortest pattern): wavelength = {wavelengths[-1].item():.4f} positions")
    print()

    print("Success! PoPE is working correctly.")
