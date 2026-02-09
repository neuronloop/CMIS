"""
CMIS - Risk Scoring Fusion MLP
================================
Fuses all signals (6 authenticity + 6 inconsistency features) into a
single risk score using a MLP trained with focal loss.

Focal loss emphasizes hard-to-classify samples, which is critical
for detecting sophisticated attacks that produce borderline scores.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


# ──────────────────────────────────────────────────────
# Focal Loss
# ──────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017) for imbalanced classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    This helps the model focus on hard examples rather than easy negatives,
    which is important because most inputs will be benign.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, 2) raw model output
            targets: (B,) ground-truth labels {0=benign, 1=attack}
        """
        probs = F.softmax(logits, dim=-1)
        targets_one_hot = F.one_hot(targets.long(), num_classes=2).float()

        # Per-class alpha weighting
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        # Focal term
        p_t = (probs * targets_one_hot).sum(dim=-1)
        focal_weight = (1 - p_t) ** self.gamma

        # CE loss
        ce_loss = F.cross_entropy(logits, targets.long(), reduction="none")

        # Combined
        loss = alpha_t * focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ──────────────────────────────────────────────────────
# Feature Gating Module
# ──────────────────────────────────────────────────────

class FeatureGating(nn.Module):
    """Soft attention gate for feature selection.

    Learns which features are most important for the current input,
    allowing the model to dynamically weight features based on
    which modalities are available and informative.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            gated_features: (B, D) element-wise gated input
            gate_values: (B, D) gate activations (for interpretability)
        """
        gates = self.gate(x)
        return x * gates, gates


# ──────────────────────────────────────────────────────
# Risk Scoring MLP
# ──────────────────────────────────────────────────────

class RiskScoringMLP(nn.Module):
    """Final fusion model that combines all feature signals into
    a calibrated risk score.

    Input features (12-dim vector):
        Authenticity features (6):
            [0] audio_lcnn_score    — LCNN spoofing probability
            [1] audio_sincnet_score — SincNet spoofing probability
            [2] audio_combined      — Dual-path combined score
            [3] face_manipulation   — 3D-ResNet manipulation probability
            [4] hidden_text         — Hidden text detection score
            [5] visual_combined     — Combined visual score

        Inconsistency features (6):
            [6] phoneme_alignment   — DTW mismatch (lip vs audio)
            [7] semantic_similarity — Cross-modal semantic gap
            [8] contradiction       — Explicit contradiction probability
            [9] temporal_alignment  — Audio-visual sync quality
            [10] auth_consistency   — Auth embedding agreement
            [11] overall_anomaly    — Composite inconsistency
    """

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dims: list = None,
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [64, 32]

        # Feature gating
        self.feature_gate = FeatureGating(input_dim)

        # Build MLP layers
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        self.mlp = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)

        # Risk calibration — maps logits to a 0-100 risk score
        self.risk_calibrator = nn.Sequential(
            nn.Linear(num_classes, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: (B, 12) concatenated [auth_features, inconsistency_features]

        Returns:
            Dict with:
                - logits: (B, 2) raw classification output
                - risk_score: (B,) calibrated score in [0, 100]
                - gate_values: (B, 12) feature importance weights
                - prediction: (B,) binary {0=benign, 1=attack}
        """
        # Feature gating
        gated, gate_values = self.feature_gate(features)

        # MLP classification
        hidden = self.mlp(gated)
        logits = self.classifier(hidden)

        # Calibrated risk score
        risk = self.risk_calibrator(logits).squeeze(-1) * 100.0  # Scale to 0-100

        # Prediction
        prediction = logits.argmax(dim=-1)

        return {
            "logits": logits,
            "risk_score": risk,
            "gate_values": gate_values,
            "prediction": prediction,
        }

    def get_feature_importance(self, features: torch.Tensor) -> Dict[str, float]:
        """Get interpretable feature importance for a single sample.

        Returns a dict mapping feature names to importance scores.
        """
        feature_names = [
            "audio_lcnn", "audio_sincnet", "audio_combined",
            "face_manipulation", "hidden_text", "visual_combined",
            "phoneme_alignment", "semantic_similarity", "contradiction",
            "temporal_alignment", "auth_consistency", "overall_anomaly",
        ]

        self.eval()
        with torch.no_grad():
            _, gate_values = self.feature_gate(features)

        importance = {}
        for i, name in enumerate(feature_names):
            importance[name] = gate_values[0, i].item()
        return importance
