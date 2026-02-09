"""
CMIS - Lip Reading Model
==========================
Visual speech recognition: predicts phoneme sequences from mouth ROIs.

This is used for cross-modal consistency checking — comparing
what the lips say vs. what the audio says. A mismatch is a
strong signal of deepfake manipulation.

Architecture:
    3D-CNN frontend → Temporal Conv → BiLSTM → CTC output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LipReadingFrontend(nn.Module):
    """3D-CNN frontend for spatiotemporal feature extraction from mouth ROIs.

    Processes sequences of mouth region images and extracts
    frame-level visual speech features.
    """

    def __init__(self, out_channels: int = 64):
        super().__init__()
        # 3D convolution to capture lip movement dynamics
        self.conv3d = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        # 2D ResNet-style blocks (applied per-frame after 3D conv)
        self.res_blocks = nn.Sequential(
            self._make_res_block(32, 64),
            nn.MaxPool2d(2, 2),
            self._make_res_block(64, out_channels),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    @staticmethod
    def _make_res_block(in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Mouth ROI sequence (B, C=3, T, H=64, W=128)
        Returns:
            Frame-level features (B, T, D)
        """
        B, C, T, H, W = x.shape

        # 3D convolution for temporal dynamics
        x = self.conv3d(x)  # (B, 32, T, H', W')

        # Reshape to process each frame with 2D convs
        _, C2, T2, H2, W2 = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (B, T, C, H, W)
        x = x.view(B * T2, C2, H2, W2)

        x = self.res_blocks(x)  # (B*T, D, 1, 1)
        x = x.view(B, T2, -1)  # (B, T, D)
        return x


class LipReadingModel(nn.Module):
    """Full lip reading model: mouth ROIs → phoneme sequences.

    Architecture:
        LipReadingFrontend (3D-CNN) → Temporal Conv → BiLSTM → CTC output

    The model outputs phoneme-level predictions that can be
    aligned with ASR output using DTW for consistency checking.
    """

    # Standard phoneme vocabulary (ARPAbet subset)
    PHONEMES = [
        "SIL", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D",
        "DH", "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH",
        "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S",
        "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    ]

    def __init__(
        self,
        num_phonemes: int = 40,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_phonemes = num_phonemes

        # Visual frontend
        self.frontend = LipReadingFrontend(out_channels=d_model)

        # Temporal convolution for local context
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Bidirectional LSTM for sequence modeling
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output: phoneme probabilities (CTC)
        self.output_proj = nn.Linear(d_model, num_phonemes + 1)  # +1 for CTC blank

    def forward(
        self,
        mouth_video: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mouth_video: (B, 3, T, 64, 128) mouth ROI video
            lengths: (B,) actual frame counts

        Returns:
            log_probs: (B, T', num_phonemes+1) for CTC
            features: (B, T', d_model) temporal features for consistency checks
        """
        # Frontend: extract per-frame features
        frame_features = self.frontend(mouth_video)  # (B, T', D)

        # Temporal convolution
        x = frame_features.transpose(1, 2)  # (B, D, T')
        x = self.temporal_conv(x)
        x = x.transpose(1, 2)  # (B, T', D)

        # BiLSTM
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        x, _ = self.lstm(x)
        if lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        features = x  # (B, T', D)

        # CTC output
        logits = self.output_proj(x)
        log_probs = F.log_softmax(logits, dim=-1)

        return log_probs, features

    def decode_greedy(self, log_probs: torch.Tensor) -> list:
        """Greedy CTC decoding for phoneme sequences."""
        predictions = log_probs.argmax(dim=-1)
        blank_idx = self.num_phonemes  # Last index is blank
        decoded = []

        for pred in predictions:
            phonemes = []
            prev = blank_idx
            for idx in pred:
                idx = idx.item()
                if idx != blank_idx and idx != prev:
                    if idx < len(self.PHONEMES):
                        phonemes.append(self.PHONEMES[idx])
                prev = idx
            decoded.append(phonemes)
        return decoded
