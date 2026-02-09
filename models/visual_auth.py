"""
CMIS - Visual Authenticity Detector
=====================================
Two-component architecture for visual deepfake and prompt injection detection.

Component 1: 3D-ResNet for face manipulation detection in video
Component 2: Multi-scale edge-aware network for hidden text / prompt injection

Both outputs are fused for a combined visual authenticity score.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


# ──────────────────────────────────────────────────────
# 3D Convolution Building Blocks
# ──────────────────────────────────────────────────────

class Conv3dBlock(nn.Module):
    """3D convolution block: Conv3d → BatchNorm3d → ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        stride: Tuple[int, int, int] = (1, 1, 1),
        padding: Tuple[int, int, int] = (1, 1, 1),
    ):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride, padding, bias=False
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class ResBlock3d(nn.Module):
    """3D Residual block with skip connection.

    Uses temporal-spatial convolutions to capture face manipulation
    artefacts across frames (e.g., flickering, temporal inconsistency).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm3d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.block(x) + x)


# ──────────────────────────────────────────────────────
# Component 1: 3D-ResNet Face Manipulation Detector
# ──────────────────────────────────────────────────────

class FaceManipulationDetector(nn.Module):
    """3D-ResNet for detecting face manipulation in video sequences.

    Processes sequences of face crops and detects temporal artefacts
    that are characteristic of deepfake generation:
    - Temporal flickering
    - Unnatural blinking patterns
    - Face boundary inconsistencies
    - Texture artefacts across frames

    Architecture:
        Conv3d stem → ResBlock3d ×2 → Pool → ResBlock3d ×2 → Pool
        → ResBlock3d ×2 → AdaptiveAvgPool3d → FC → embedding
    """

    def __init__(
        self,
        num_frames: int = 16,
        embedding_dim: int = 128,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.embedding_dim = embedding_dim

        # Stem
        self.stem = nn.Sequential(
            Conv3dBlock(3, 32, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        # Stage 1
        self.stage1 = nn.Sequential(
            Conv3dBlock(32, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            ResBlock3d(64),
            ResBlock3d(64),
        )
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        # Stage 2
        self.stage2 = nn.Sequential(
            Conv3dBlock(64, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            ResBlock3d(128),
            ResBlock3d(128),
        )
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        # Stage 3
        self.stage3 = nn.Sequential(
            Conv3dBlock(128, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            ResBlock3d(256),
        )

        # Head
        self.adaptive_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Video frames tensor (B, C=3, T, H, W)
               T = num_frames, H = W = face_size (e.g. 112)
        Returns:
            Embedding (B, embedding_dim)
        """
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.stage3(x)
        x = self.adaptive_pool(x).flatten(1)
        x = self.fc(x)
        return x


# ──────────────────────────────────────────────────────
# Component 2: Hidden Text / Prompt Injection Detector
# ──────────────────────────────────────────────────────

class MultiScaleEdgeModule(nn.Module):
    """Multi-scale edge detection module.

    Captures text-like structures at different scales using
    dilated convolutions. Hidden/low-contrast text often has
    specific edge patterns that differ from natural image content.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Multi-scale dilated convolutions
        self.conv_d1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, dilation=1)
        self.conv_d2 = nn.Conv2d(in_channels, out_channels, 3, padding=2, dilation=2)
        self.conv_d4 = nn.Conv2d(in_channels, out_channels, 3, padding=4, dilation=4)
        self.fusion = nn.Conv2d(out_channels * 3, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = F.relu(self.conv_d1(x))
        d2 = F.relu(self.conv_d2(x))
        d4 = F.relu(self.conv_d4(x))
        multi = torch.cat([d1, d2, d4], dim=1)
        return F.relu(self.bn(self.fusion(multi)))


class HiddenTextDetector(nn.Module):
    """Detects hidden or low-contrast text / prompt injections in images.

    Architecture:
        Multi-scale edge module → Conv blocks → Attention → Classifier

    Targets:
    - Low-contrast text overlaid on images
    - Tiny text in corners/margins
    - Text embedded in complex backgrounds
    - Unicode/special character injections
    """

    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Edge-aware feature extraction
        self.edge_module = MultiScaleEdgeModule(3, 32)

        # CNN backbone (lightweight)
        self.backbone = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Spatial attention — focus on text-likely regions
        self.attention = nn.Sequential(
            nn.Conv2d(256, 1, 1),
            nn.Sigmoid(),
        )

        # Embedding head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Image tensor (B, 3, H, W)
        Returns:
            Dict with:
                - 'embedding': (B, embedding_dim)
                - 'attention_map': (B, 1, H', W') — spatial attention heatmap
        """
        edges = self.edge_module(x)
        features = self.backbone(edges)

        # Spatial attention
        attn = self.attention(features)
        attended = features * attn

        # Embedding
        pooled = self.pool(attended).flatten(1)
        embedding = self.fc(pooled)

        return {
            "embedding": embedding,
            "attention_map": attn,
        }


# ──────────────────────────────────────────────────────
# Combined Visual Authenticity Detector
# ──────────────────────────────────────────────────────

class VisualAuthenticityDetector(nn.Module):
    """Combined visual authenticity detector.

    Fuses face manipulation detection (3D-ResNet on video) with
    hidden text detection (edge-aware CNN on images/frames).

    For single images: only hidden text detector runs.
    For video: both detectors run and results are fused.
    """

    def __init__(
        self,
        num_frames: int = 16,
        face_embedding_dim: int = 128,
        text_embedding_dim: int = 64,
        fusion_dim: int = 64,
        num_classes: int = 2,
    ):
        super().__init__()

        self.face_detector = FaceManipulationDetector(
            num_frames=num_frames,
            embedding_dim=face_embedding_dim,
        )
        self.text_detector = HiddenTextDetector(
            embedding_dim=text_embedding_dim,
        )

        # Fusion
        combined_dim = face_embedding_dim + text_embedding_dim
        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(fusion_dim),
            nn.Dropout(0.3),
        )

        # Image-only classifier (when no video available)
        self.image_only_fc = nn.Sequential(
            nn.Linear(text_embedding_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        self.classifier = nn.Linear(fusion_dim, num_classes)

    def forward(
        self,
        image: torch.Tensor,
        video: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: Single frame/image (B, 3, H, W) for hidden text detection
            video: Optional video tensor (B, 3, T, H, W) for face manipulation detection

        Returns:
            Dict with:
                - 'logits': (B, num_classes)
                - 'embedding': (B, fusion_dim)
                - 'face_embedding': (B, face_dim) or None
                - 'text_detection': dict from HiddenTextDetector
        """
        # Always run hidden text detection on the image
        text_out = self.text_detector(image)

        if video is not None:
            # Run face manipulation detection
            face_emb = self.face_detector(video)
            combined = torch.cat([face_emb, text_out["embedding"]], dim=1)
            fused = self.fusion(combined)
        else:
            face_emb = None
            fused = self.image_only_fc(text_out["embedding"])

        logits = self.classifier(fused)

        return {
            "logits": logits,
            "embedding": fused,
            "face_embedding": face_emb,
            "text_detection": text_out,
        }

    def get_authenticity_scores(
        self,
        image: torch.Tensor,
        video: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Get interpretable visual authenticity scores."""
        self.eval()
        with torch.no_grad():
            out = self.forward(image, video)
            probs = F.softmax(out["logits"], dim=1)
            spoof_prob = probs[:, 1].mean().item()

            scores = {
                "visual_spoof_score": spoof_prob,
                "visual_genuine_score": 1.0 - spoof_prob,
                "hidden_text_confidence": spoof_prob,
            }

            if video is not None:
                scores["face_manipulation_confidence"] = spoof_prob

            return scores
