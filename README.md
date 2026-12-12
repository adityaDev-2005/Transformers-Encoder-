# Transformer Encoder from Scratch (PyTorch)

A clean, modular PyTorch implementation of the Post-LN Transformer Encoder from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), built and verified step-by-step in Google Colab.

---

## Architecture Overview

The notebook implements all six core components from scratch without relying on `nn.Transformer`:

* **`ScaledDotProductAttention`**: Computes scaled query-key similarity scores ($\frac{QK^T}{\sqrt{d_k}}$), optional masking, and softmax attention weights.
* **`MultiHeadAttention`**: Splits representations across parallel attention heads, applies scaled dot-product attention, and projects concatenated outputs back to `d_model`.
* **`PositionWiseFeedForward`**: Applies a two-layer position-wise MLP (`d_model -> d_ff -> d_model`) with ReLU activation independently to each token.
* **`EncoderLayer`**: Wraps self-attention and feed-forward sub-layers with dropout, residual connections, and Post-LN `LayerNorm`.
* **`PositionalEncoding`**: Generates fixed sine and cosine positional signals and registers them as a non-trainable PyTorch buffer (`register_buffer`).
* **`TransformerEncoder`**: Combines $\sqrt{d_{\text{model}}}$-scaled token embeddings, positional encoding, and a stack of $N$ `EncoderLayer` blocks via `nn.ModuleList`.

---

## Verification & Tests Included

1. **Module Shape & Softmax Checkpoints (Modules 1–4):** Verifies output dimensions `(B, L, d_model)`, attention map shapes `(B, num_heads, L, L)`, and row-wise softmax normalization across every block.
2. **Test 1 — Parameter, Buffer & Gradient Audit:** Confirms exact trainable parameter counts (`101,248` for the 2-layer test setup), verifies `pos_encoding.pe` stays excluded from trainable parameters, and checks non-zero backward gradients down to `nn.Embedding`.
3. **Test 2 — Sequence-Reversal & Attention Heatmap:** Trains the encoder on a synthetic 5-token sequence-reversal task (`~98%` token accuracy) to confirm positional routing and plots Layer 2 head-averaged self-attention weights.

---

## Quick Usage

```python
import torch

encoder = TransformerEncoder(
    vocab_size=100,
    d_model=64,
    num_heads=8,
    d_ff=256,
    num_layers=3,
    dropout=0.1,
)

tokens = torch.randint(0, 100, (2, 5))       # (batch_size, seq_len)
enc_out, all_attn = encoder(tokens)          # (2, 5, 64), list of 3 tensors of (2, 8, 5, 5)
```

---

## Requirements & Running

* **Dependencies:** `torch`, `matplotlib` (pre-installed in Google Colab)
* **How to Run:** Open the `.ipynb` notebook in Google Colab and select **Runtime -> Run all** to execute all modules, shape checkpoints, and validation plots sequentially.
