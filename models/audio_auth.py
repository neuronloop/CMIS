"""
CMIS - Audio Authenticity Detector
====================================
Dual-path architecture for audio deepfake / voice cloning / replay detection.

Path 1: Spectrogram-based LCNN (Light CNN with Max Feature Maps)
Path 2: Raw waveform SincNet (Parameterised sinc band-pass filters)

Features are fused and classified as genuine (0) or spoofed (1).

References:
    - LCNN: Wu et al., "Light CNN for Deep Face Recognition" (adapted for audio)
    - SincNet: Ravanelli & Bengio, "Speaker Recognition from Raw Waveform with SincNet"
    - ASVspoof baselines: nii-yamagishilab/project-NN-Pytorch-scripts
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


# ──────────────────────────────────────────────────────
# Building Blocks
# ──────────────────────────────────────────────────────

class MaxFeatureMap2D(nn.Module):
    """Max Feature Map activation (channel-halving).

    Splits the channel dimension in half and takes element-wise maximum.
    This is the key activation used in LCNN — it acts as a form of
    competitive learning and produces more discriminative features
    than ReLU for spoofing detection.

    Input:  (B, 2C, H, W)
    Output: (B, C, H, W)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split along channel dim and take element-wise max
        x1, x2 = x.chunk(2, dim=1)
        return torch.max(x1, x2)


class MaxFeatureMap1D(nn.Module):
    """Max Feature Map for 1D feature vectors.
    Input:  (B, 2D)
    Output: (B, D)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return torch.max(x1, x2)


# ──────────────────────────────────────────────────────
# Path 1: Spectrogram LCNN
# ──────────────────────────────────────────────────────

class SpectrogramLCNN(nn.Module):
    """Light CNN operating on log-Mel spectrograms.

    Architecture:
        Conv2d(5×5) → MFM → MaxPool
        Conv2d(1×1) → MFM → BN → Conv2d(3×3) → MFM → MaxPool
        Conv2d(1×1) → MFM → BN → Conv2d(3×3) → MFM → MaxPool
        Conv2d(1×1) → MFM → BN → Conv2d(3×3) → MFM → MaxPool
        Conv2d(1×1) → MFM → BN → Conv2d(3×3) → MFM → MaxPool
        Dropout → FC → MFM → FC → embedding
    """

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2),
            MaxFeatureMap2D(),  # → 32 channels
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0),
            MaxFeatureMap2D(),  # → 32
            nn.BatchNorm2d(32, affine=False),
            nn.Conv2d(32, 96, kernel_size=3, stride=1, padding=1),
            MaxFeatureMap2D(),  # → 48
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(48, 96, kernel_size=1, stride=1, padding=0),
            MaxFeatureMap2D(),  # → 48
            nn.BatchNorm2d(48, affine=False),
            nn.Conv2d(48, 128, kernel_size=3, stride=1, padding=1),
            MaxFeatureMap2D(),  # → 64
            nn.MaxPool2d(2, 2),
            # Block 4
            nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0),
            MaxFeatureMap2D(),  # → 64
            nn.BatchNorm2d(64, affine=False),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            MaxFeatureMap2D(),  # → 32
            nn.BatchNorm2d(32, affine=False),
            # Block 5
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0),
            MaxFeatureMap2D(),  # → 32
            nn.BatchNorm2d(32, affine=False),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            MaxFeatureMap2D(),  # → 32
            nn.MaxPool2d(2, 2),
        )

        self.dropout = nn.Dropout(dropout)
        # We'll compute the FC input dim dynamically
        self._fc_input_dim = None
        self.fc1 = None
        self.mfm_fc = MaxFeatureMap1D()
        self.fc2 = None

    def _build_fc(self, x: torch.Tensor):
        """Lazily build FC layers once we know the feature map size."""
        flat_dim = x.shape[1] * x.shape[2] * x.shape[3]
        self._fc_input_dim = flat_dim
        device = x.device
        self.fc1 = nn.Linear(flat_dim, 512).to(device)
        self.fc2 = nn.Linear(256, self.embedding_dim).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Log-Mel spectrogram (B, 1, n_mels, T)
        Returns:
            Embedding (B, embedding_dim)
        """
        x = self.features(x)

        if self.fc1 is None:
            self._build_fc(x)

        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.mfm_fc(x)  # 512 → 256
        x = self.fc2(x)
        return x


# ──────────────────────────────────────────────────────
# Path 2: SincNet (Raw Waveform)
# ──────────────────────────────────────────────────────

class SincConvLayer(nn.Module):
    """Parameterised sinc-based convolutional layer.

    Instead of learning all filter coefficients, this layer only learns
    two parameters per filter: low cutoff frequency and bandwidth.
    The filter shape is constrained to be a band-pass filter via the
    sinc function, which provides strong inductive bias.

    Reference: Ravanelli & Bengio, arXiv:1808.00158
    """

    def __init__(
        self,
        out_channels: int,
        kernel_size: int,
        sample_rate: int = 16000,
        min_low_hz: float = 50.0,
        min_band_hz: float = 50.0,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        # Initialise filters equally spaced in mel scale
        low_hz = 30.0
        high_hz = sample_rate / 2.0 - (min_low_hz + min_band_hz)

        mel_low = 2595.0 * np.log10(1.0 + low_hz / 700.0)
        mel_high = 2595.0 * np.log10(1.0 + high_hz / 700.0)
        mel_points = np.linspace(mel_low, mel_high, out_channels + 1)
        hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)

        # Learnable parameters: lower frequency and bandwidth
        self.low_hz_ = nn.Parameter(
            torch.tensor(hz_points[:-1], dtype=torch.float32).view(-1, 1)
        )
        self.band_hz_ = nn.Parameter(
            torch.tensor(np.diff(hz_points), dtype=torch.float32).view(-1, 1)
        )

        # Hamming window (fixed)
        n_half = (self.kernel_size - 1) // 2
        n_lin = torch.linspace(0, n_half - 1, steps=n_half)
        self.register_buffer(
            "window_",
            (0.54 - 0.46 * torch.cos(2.0 * math.pi * n_lin / self.kernel_size)),
        )

        # Time axis for sinc computation (fixed)
        n = (self.kernel_size - 1) / 2.0
        self.register_buffer(
            "n_",
            2.0 * math.pi * torch.arange(-n, 0).view(1, -1) / self.sample_rate,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, 1, T) raw audio
        Returns:
            (B, out_channels, T') filtered output
        """
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(
            low + self.min_band_hz + torch.abs(self.band_hz_),
            self.min_low_hz,
            self.sample_rate / 2.0,
        )
        band = (high - low)[:, 0]

        f_times_t_low = torch.matmul(low, self.n_)
        f_times_t_high = torch.matmul(high, self.n_)

        # Band-pass filter construction via sinc functions
        band_pass_left = (
            (torch.sin(f_times_t_high) - torch.sin(f_times_t_low))
            / (self.n_ / 2.0)
        ) * self.window_

        band_pass_center = 2.0 * band.view(-1, 1)
        band_pass_right = torch.flip(band_pass_left, dims=[1])

        band_pass = torch.cat(
            [band_pass_left, band_pass_center, band_pass_right], dim=1
        )

        # Normalize energy
        band_pass = band_pass / (2.0 * band[:, None])

        filters = band_pass.view(self.out_channels, 1, self.kernel_size)

        return F.conv1d(
            waveform,
            filters,
            stride=1,
            padding=self.kernel_size // 2,
        )


class SincNetEncoder(nn.Module):
    """SincNet-based raw waveform encoder.

    Architecture:
        SincConv → |abs| → MaxPool → LayerNorm → LeakyReLU
        Conv1d → MaxPool → BatchNorm → LeakyReLU
        Conv1d → MaxPool → BatchNorm → LeakyReLU
        AdaptiveAvgPool → FC → embedding
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        num_filters: list = None,
        filter_lengths: list = None,
        max_pool_lengths: list = None,
        embedding_dim: int = 128,
        dropout: float = 0.5,
    ):
        super().__init__()
        num_filters = num_filters or [80, 60, 60]
        filter_lengths = filter_lengths or [251, 5, 5]
        max_pool_lengths = max_pool_lengths or [3, 3, 3]

        self.embedding_dim = embedding_dim

        # First layer: SincConv (parameterised sinc filters)
        self.sinc_conv = SincConvLayer(
            out_channels=num_filters[0],
            kernel_size=filter_lengths[0],
            sample_rate=sample_rate,
        )
        self.pool0 = nn.MaxPool1d(max_pool_lengths[0])
        self.ln0 = nn.LayerNorm(num_filters[0])

        # Subsequent standard conv layers
        self.conv_layers = nn.ModuleList()
        self.pool_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()

        in_ch = num_filters[0]
        for i in range(1, len(num_filters)):
            self.conv_layers.append(
                nn.Conv1d(in_ch, num_filters[i], filter_lengths[i], padding=filter_lengths[i] // 2)
            )
            self.pool_layers.append(nn.MaxPool1d(max_pool_lengths[i]))
            self.bn_layers.append(nn.BatchNorm1d(num_filters[i]))
            in_ch = num_filters[i]

        self.dropout = nn.Dropout(dropout)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_filters[-1], embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw waveform (B, 1, T)
        Returns:
            Embedding (B, embedding_dim)
        """
        # SincConv layer with absolute value activation
        x = self.sinc_conv(x)
        x = torch.abs(x)
        x = self.pool0(x)
        # LayerNorm expects (B, C, T) but normalises over C
        x = x.transpose(1, 2)  # (B, T, C)
        x = self.ln0(x)
        x = x.transpose(1, 2)  # (B, C, T)
        x = F.leaky_relu(x, 0.2)

        # Standard conv layers
        for conv, pool, bn in zip(
            self.conv_layers, self.pool_layers, self.bn_layers
        ):
            x = conv(x)
            x = pool(x)
            x = bn(x)
            x = F.leaky_relu(x, 0.2)

        x = self.dropout(x)
        x = self.adaptive_pool(x).squeeze(-1)  # (B, C)
        x = self.fc(x)
        return x


# ──────────────────────────────────────────────────────
# Dual-Path Audio Authenticity Detector
# ──────────────────────────────────────────────────────

class AudioAuthenticityDetector(nn.Module):
    """Dual-path audio deepfake detector combining LCNN + SincNet.

    This architecture processes the same audio through two complementary paths:
    1. Spectrogram LCNN: captures frequency-domain artefacts (spectral gaps, etc.)
    2. SincNet: captures raw waveform artefacts (phase discontinuities, etc.)

    The embeddings are fused and classified.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        lcnn_embedding_dim: int = 128,
        sincnet_embedding_dim: int = 128,
        fusion_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.5,
        sincnet_filters: list = None,
        sincnet_filter_lengths: list = None,
        sincnet_pool_lengths: list = None,
    ):
        super().__init__()

        # Path 1: Spectrogram LCNN
        self.lcnn = SpectrogramLCNN(
            embedding_dim=lcnn_embedding_dim, dropout=dropout
        )

        # Path 2: SincNet raw waveform
        self.sincnet = SincNetEncoder(
            sample_rate=sample_rate,
            num_filters=sincnet_filters,
            filter_lengths=sincnet_filter_lengths,
            max_pool_lengths=sincnet_pool_lengths,
            embedding_dim=sincnet_embedding_dim,
            dropout=dropout,
        )

        # Fusion layers
        combined_dim = lcnn_embedding_dim + sincnet_embedding_dim
        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, fusion_dim * 2),
            MaxFeatureMap1D(),  # → fusion_dim
            nn.BatchNorm1d(fusion_dim),
            nn.Dropout(dropout * 0.5),
        )

        # Classification head
        self.classifier = nn.Linear(fusion_dim, num_classes)

    def forward(
        self,
        log_mel: torch.Tensor,
        raw_waveform: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            log_mel: (B, 1, n_mels, T_spec) log-Mel spectrogram
            raw_waveform: (B, 1, T_wav) raw audio waveform

        Returns:
            Dict with:
                - 'logits': (B, num_classes)
                - 'embedding': (B, fusion_dim)
                - 'lcnn_embedding': (B, lcnn_dim)
                - 'sincnet_embedding': (B, sincnet_dim)
        """
        # Extract embeddings from both paths
        lcnn_emb = self.lcnn(log_mel)
        sincnet_emb = self.sincnet(raw_waveform)

        # Fuse
        combined = torch.cat([lcnn_emb, sincnet_emb], dim=1)
        fused = self.fusion(combined)

        # Classify
        logits = self.classifier(fused)

        return {
            "logits": logits,
            "embedding": fused,
            "lcnn_embedding": lcnn_emb,
            "sincnet_embedding": sincnet_emb,
        }

    def get_authenticity_scores(
        self,
        log_mel: torch.Tensor,
        raw_waveform: torch.Tensor,
    ) -> Dict[str, float]:
        """Get interpretable authenticity scores.

        Returns dict with scores between 0 (genuine) and 1 (spoofed).
        """
        self.eval()
        with torch.no_grad():
            out = self.forward(log_mel, raw_waveform)
            probs = F.softmax(out["logits"], dim=1)

            # Score = probability of being spoofed
            spoof_prob = probs[:, 1].mean().item()

            return {
                "audio_spoof_score": spoof_prob,
                "audio_genuine_score": 1.0 - spoof_prob,
                "lcnn_confidence": float(probs[:, 1].mean().item()),
                "sincnet_confidence": float(probs[:, 1].mean().item()),
            }
