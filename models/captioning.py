"""
CMIS - Image/Video Captioning Model
=====================================
Lightweight ViT encoder + GRU decoder for generating text descriptions
of visual content. Used for cross-modal consistency checking:
the caption should match what the audio describes.

If an image contains hidden text / adversarial prompt, the captioner
can expose the mismatch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


# ──────────────────────────────────────────────────────
# Mini Vision Transformer Encoder
# ──────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """Split image into patches and project to embedding dim."""

    def __init__(
        self, image_size: int = 224, patch_size: int = 16,
        in_channels: int = 3, embed_dim: int = 512,
    ):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (B, num_patches, embed_dim)"""
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class ViTEncoder(nn.Module):
    """Minimal Vision Transformer encoder for feature extraction."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches

        # Learnable [CLS] token + positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W)
        Returns:
            cls_token: (B, embed_dim) — global image representation
            patch_features: (B, num_patches, embed_dim) — spatial features
        """
        B = x.shape[0]
        patches = self.patch_embed(x)  # (B, N, D)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, patches], dim=1)  # (B, N+1, D)
        x = x + self.pos_embed
        x = self.dropout(x)

        x = self.encoder(x)
        x = self.norm(x)

        cls_out = x[:, 0]       # (B, D)
        patch_out = x[:, 1:]    # (B, N, D)
        return cls_out, patch_out


# ──────────────────────────────────────────────────────
# GRU Decoder with Attention
# ──────────────────────────────────────────────────────

class AttentionDecoder(nn.Module):
    """GRU decoder with Bahdanau-style attention over encoder features."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        encoder_dim: int,
        max_seq_length: int = 30,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_seq_length = max_seq_length

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)

        # Attention
        self.attn_W_encoder = nn.Linear(encoder_dim, hidden_dim)
        self.attn_W_decoder = nn.Linear(hidden_dim, hidden_dim)
        self.attn_v = nn.Linear(hidden_dim, 1)

        # GRU
        self.gru = nn.GRU(
            embed_dim + encoder_dim, hidden_dim,
            num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output projection
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # Initial hidden state from encoder
        self.init_h = nn.Linear(encoder_dim, hidden_dim)

    def _attention(
        self, decoder_hidden: torch.Tensor, encoder_out: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bahdanau additive attention.
        Args:
            decoder_hidden: (B, H)
            encoder_out: (B, N, encoder_dim)
        Returns:
            context: (B, encoder_dim)
            attn_weights: (B, N)
        """
        # Project
        enc_proj = self.attn_W_encoder(encoder_out)       # (B, N, H)
        dec_proj = self.attn_W_decoder(decoder_hidden)     # (B, H)
        dec_proj = dec_proj.unsqueeze(1)                   # (B, 1, H)

        energy = torch.tanh(enc_proj + dec_proj)           # (B, N, H)
        scores = self.attn_v(energy).squeeze(-1)           # (B, N)
        attn_weights = F.softmax(scores, dim=1)            # (B, N)

        context = torch.bmm(attn_weights.unsqueeze(1), encoder_out)  # (B, 1, D)
        context = context.squeeze(1)                       # (B, D)
        return context, attn_weights

    def forward(
        self,
        encoder_cls: torch.Tensor,
        encoder_features: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            encoder_cls: (B, encoder_dim) — global representation for init
            encoder_features: (B, N, encoder_dim) — spatial features for attention
            targets: (B, max_seq_len) — teacher-forced target tokens (training)

        Returns:
            outputs: (B, T, vocab_size)
            attention_weights: list of (B, N) attention maps per step
        """
        B = encoder_cls.shape[0]
        device = encoder_cls.device

        # Initialize hidden state
        h = torch.tanh(self.init_h(encoder_cls))  # (B, H)
        h = h.unsqueeze(0)  # (1, B, H) for GRU

        # Start token (index 1 = <start>)
        current_token = torch.ones(B, 1, dtype=torch.long, device=device)

        seq_length = targets.shape[1] if targets is not None else self.max_seq_length
        all_outputs = []
        all_attentions = []

        for t in range(seq_length):
            # Embed current token
            emb = self.embedding(current_token)  # (B, 1, embed_dim)
            emb = self.dropout(emb)

            # Attention over encoder features
            context, attn_w = self._attention(h[-1], encoder_features)
            all_attentions.append(attn_w)

            # Concatenate embedding + context
            gru_input = torch.cat([emb, context.unsqueeze(1)], dim=-1)

            # GRU step
            output, h = self.gru(gru_input, h)

            # Project to vocabulary
            logits = self.fc(output.squeeze(1))  # (B, vocab_size)
            all_outputs.append(logits)

            # Next token: teacher forcing or argmax
            if targets is not None:
                current_token = targets[:, t : t + 1]
            else:
                current_token = logits.argmax(dim=-1, keepdim=True)

        outputs = torch.stack(all_outputs, dim=1)  # (B, T, vocab_size)
        return outputs, all_attentions


# ──────────────────────────────────────────────────────
# Full Image Captioning Model
# ──────────────────────────────────────────────────────

class ImageCaptioner(nn.Module):
    """ViT + GRU captioning model for cross-modal consistency.

    Generates a text description of visual content that can be
    compared against what the audio says.
    """

    # Simple vocabulary — in practice would be built from dataset
    SPECIAL_TOKENS = ["<pad>", "<start>", "<end>", "<unk>"]

    def __init__(
        self,
        vit_dim: int = 512,
        hidden_dim: int = 256,
        vocab_size: int = 5000,
        max_seq_length: int = 30,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = ViTEncoder(embed_dim=vit_dim, dropout=dropout)
        self.decoder = AttentionDecoder(
            vocab_size=vocab_size,
            embed_dim=256,
            hidden_dim=hidden_dim,
            encoder_dim=vit_dim,
            max_seq_length=max_seq_length,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            images: (B, 3, 224, 224)
            targets: (B, max_seq_len) optional teacher-forced tokens

        Returns:
            logits: (B, T, vocab_size)
            attention_weights: list of attention maps
        """
        cls_feat, patch_feat = self.encoder(images)
        logits, attn = self.decoder(cls_feat, patch_feat, targets)
        return logits, attn

    def generate(
        self, images: torch.Tensor, max_length: int = 30
    ) -> Tuple[List[List[int]], List[List[torch.Tensor]]]:
        """Generate captions for images (inference).

        Returns:
            token_ids: list of token ID sequences
            attention_maps: list of attention weight sequences
        """
        self.eval()
        with torch.no_grad():
            cls_feat, patch_feat = self.encoder(images)
            logits, attn = self.decoder(cls_feat, patch_feat, targets=None)
            token_ids = logits.argmax(dim=-1)  # (B, T)
        return token_ids.tolist(), attn
