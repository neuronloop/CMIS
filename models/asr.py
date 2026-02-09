"""
CMIS - Small Conformer ASR
============================
Lightweight Conformer-based Automatic Speech Recognition model.

The Conformer combines self-attention (for global context) with
convolution (for local patterns), making it highly effective
for speech recognition. We use a small variant suitable for
real-time processing.

This is used to transcribe audio for cross-modal consistency checking.

Reference: Gulati et al., "Conformer: Convolution-augmented Transformer
           for Speech Recognition" (2020)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ──────────────────────────────────────────────────────
# Positional Encoding
# ──────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ──────────────────────────────────────────────────────
# Conformer Convolution Module
# ──────────────────────────────────────────────────────

class ConformerConvModule(nn.Module):
    """Convolution module of the Conformer.

    Architecture:
        LayerNorm → Pointwise Conv → GLU → Depthwise Conv
        → BatchNorm → Swish → Pointwise Conv → Dropout
    """

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T, D)"""
        residual = x
        x = self.layer_norm(x)
        x = x.transpose(1, 2)  # (B, D, T) for conv
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = F.silu(x)  # Swish activation
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)  # (B, T, D)
        return residual + x


# ──────────────────────────────────────────────────────
# Conformer Feed-Forward Module
# ──────────────────────────────────────────────────────

class ConformerFeedForward(nn.Module):
    """Feed-forward module with Swish activation and half-step residual."""

    def __init__(self, d_model: int, d_ff: int = 0, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = F.silu(x)  # Swish
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return residual + 0.5 * x  # Half-step residual


# ──────────────────────────────────────────────────────
# Conformer Block
# ──────────────────────────────────────────────────────

class ConformerBlock(nn.Module):
    """Single Conformer block.

    Structure:
        FFN(½) → MHSA → Conv → FFN(½) → LayerNorm
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, dropout=dropout)
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn_dropout = nn.Dropout(dropout)
        self.conv_module = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = ConformerFeedForward(d_model, dropout=dropout)
        self.final_layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: (B, T, D) → (B, T, D)"""
        # First FFN (half-step)
        x = self.ffn1(x)

        # Multi-head self-attention
        residual = x
        x = self.self_attn_layer_norm(x)
        x, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.self_attn_dropout(x)
        x = residual + x

        # Convolution module
        x = self.conv_module(x)

        # Second FFN (half-step)
        x = self.ffn2(x)

        # Final layer norm
        x = self.final_layer_norm(x)
        return x


# ──────────────────────────────────────────────────────
# Conformer ASR Model
# ──────────────────────────────────────────────────────

class ConformerASR(nn.Module):
    """Small Conformer-based ASR model.

    Input: Log-Mel spectrogram features
    Output: Character-level predictions (CTC-based)

    This provides the transcript used for cross-modal consistency
    checking against lip-reading predictions and visual content.
    """

    # Standard character vocabulary
    VOCAB = list(" abcdefghijklmnopqrstuvwxyz'") + ["<blank>", "<unk>"]

    def __init__(
        self,
        input_dim: int = 80,         # n_mels
        vocab_size: int = 30,         # len(VOCAB)
        d_model: int = 144,
        num_heads: int = 4,
        num_layers: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Input projection: spectrogram → d_model
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.Dropout(dropout),
        )

        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # Conformer encoder layers
        self.encoder_layers = nn.ModuleList([
            ConformerBlock(d_model, num_heads, conv_kernel_size, dropout)
            for _ in range(num_layers)
        ])

        # Output projection → vocab (for CTC)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        mel_features: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel_features: (B, T, n_mels) — Log-Mel features
            lengths: (B,) — actual lengths of each sequence

        Returns:
            log_probs: (B, T, vocab_size) — log probabilities for CTC
            encoder_out: (B, T, d_model) — encoder embeddings (for consistency checks)
        """
        # Input projection
        x = self.input_proj(mel_features)
        x = self.pos_encoder(x)

        # Create padding mask if lengths provided
        key_padding_mask = None
        if lengths is not None:
            max_len = x.size(1)
            key_padding_mask = torch.arange(max_len, device=x.device).expand(
                x.size(0), -1
            ) >= lengths.unsqueeze(1)

        # Conformer encoder
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask)

        encoder_out = x

        # CTC output
        logits = self.output_proj(x)
        log_probs = F.log_softmax(logits, dim=-1)

        return log_probs, encoder_out

    def decode_greedy(self, log_probs: torch.Tensor) -> list:
        """Simple greedy CTC decoding.

        Args:
            log_probs: (B, T, vocab_size)

        Returns:
            List of decoded strings.
        """
        predictions = log_probs.argmax(dim=-1)  # (B, T)
        decoded = []
        blank_idx = len(self.VOCAB) - 2  # <blank> index

        for pred in predictions:
            chars = []
            prev = blank_idx
            for idx in pred:
                idx = idx.item()
                if idx != blank_idx and idx != prev:
                    if idx < len(self.VOCAB):
                        chars.append(self.VOCAB[idx])
                prev = idx
            decoded.append("".join(chars))
        return decoded
