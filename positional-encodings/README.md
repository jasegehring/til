# PoPE: Polar Coordinate Positional Embeddings

Standalone PyTorch implementation of PoPE from:

> **Gopalakrishnan, A., Csordas, R., Schmidhuber, J., & Mozer, M.C. (2025)**
> *"Decoupling the 'What' and 'Where' with Polar Coordinate Positional Embedding"*
> arXiv:2509.10534v2

## The Problem with RoPE

RoPE (Rotary Position Embedding) entangles content and position. In polar form:

```
score = |q| * |k| * cos(theta * (m-n) + phi_q - phi_k)
                                        ^^^^^^^^^^^^^
                                        content-dependent phase shifts
```

This causes:
1. **Content-position interference**: Feature values spuriously shift position tuning
2. **Cold start problem**: Near-zero embeddings lose positional information
3. **Length extrapolation failure**: Unseen content-phase interactions at longer contexts

## How PoPE Fixes This

PoPE cleanly separates magnitude (what) from phase (where):

```
Query: Q_c = softplus(q_c) * exp(i * theta_c * m)
Key:   K_c = softplus(k_c) * exp(i * (theta_c * n + delta_c))
```

- **Magnitude** = `softplus(x)` - content strength (always non-negative)
- **Phase** = `theta * position` - purely positional (no content influence)
- **Bias** = `delta_c` - learnable per-frequency offset

## Key Results from Paper

| Metric | RoPE | PoPE |
|--------|------|------|
| Indirect Indexing Task | 11% | **95%** |
| OpenWebText PPL (774M) | 15.85 | **15.45** |
| Length Extrapolation (10x) | Fails | **Stable** |

## Usage

```python
from pope import PoPEMultiHeadAttention, create_causal_mask

# Create attention layer
attn = PoPEMultiHeadAttention(
    embed_dim=512,
    num_heads=8,
    pope_base=10000.0,      # Standard base wavelength
    pope_bias_init="zero",  # "zero" for extrapolation, "uniform" for in-dist
)

# Self-attention with causal mask
x = torch.randn(batch, seq_len, 512)
mask = create_causal_mask(seq_len, x.device)
output = attn(x, x, x, attn_mask=mask)
```

## Important Hyperparameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `pope_base` | 10000.0 | Same as RoPE. Higher = lower frequencies |
| `pope_bias_init` | "zero" | Use "zero" for length extrapolation, "uniform" for best in-distribution |
| Frequencies | `dim` | PoPE uses ALL dim frequencies (RoPE uses dim/2 pairs) |

## Implementation Notes

- **Memory**: 2x vs RoPE (storing real + imaginary parts)
- **Compute**: One extra matmul vs standard attention
- **Bias clamping**: `[-2*pi, 0]` for training stability
- The paper's Triton kernel avoids memory overhead by fusing operations

## Citation

```bibtex
@article{gopalakrishnan2025pope,
  title={Decoupling the "What" and "Where" with Polar Coordinate Positional Embedding},
  author={Gopalakrishnan, Anand and Csord{\'a}s, R{\'o}bert and Schmidhuber, J{\"u}rgen and Mozer, Michael C.},
  journal={arXiv preprint arXiv:2509.10534},
  year={2025}
}
```
