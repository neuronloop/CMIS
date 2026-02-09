"""
CMIS - Cross-Modal Consistency Verifier
=========================================
THE CORE NOVELTY: Treats cross-modal mismatch as a primary
detection signal for deepfakes and prompt injection.

Three consistency dimensions:
1. Phoneme Alignment (DTW) — lip movements vs. audio speech
2. Semantic Similarity — visual content vs. audio/text content
3. Contradiction Detection — explicit semantic conflicts

Reference: Feng et al., "Self-Supervised Video Forensics by
           Audio-Visual Anomaly Detection" (CVPR 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple, List


# ──────────────────────────────────────────────────────
# DTW-based Phoneme Alignment
# ──────────────────────────────────────────────────────

class DTWPhonemeAligner:
    """Dynamic Time Warping for aligning ASR phonemes with lip-reading phonemes.

    A deepfake with mismatched audio-visual will show poor DTW alignment,
    giving a high mismatch score.
    """

    def __init__(self, mismatch_threshold: float = 0.5):
        self.mismatch_threshold = mismatch_threshold

    @staticmethod
    def compute_dtw_distance(
        seq1: torch.Tensor, seq2: torch.Tensor
    ) -> Tuple[float, np.ndarray]:
        """Compute DTW distance between two feature sequences.

        Args:
            seq1: (T1, D) first sequence
            seq2: (T2, D) second sequence

        Returns:
            normalized_distance: DTW distance / alignment length
            cost_matrix: (T1, T2) accumulated cost matrix
        """
        T1, T2 = seq1.shape[0], seq2.shape[0]

        # Pairwise cosine distance
        seq1_norm = F.normalize(seq1, dim=-1)
        seq2_norm = F.normalize(seq2, dim=-1)
        dist_matrix = 1.0 - torch.mm(seq1_norm, seq2_norm.T)  # (T1, T2)
        dist_matrix = dist_matrix.detach().cpu().numpy()

        # DP for DTW
        cost = np.full((T1 + 1, T2 + 1), np.inf)
        cost[0, 0] = 0.0

        for i in range(1, T1 + 1):
            for j in range(1, T2 + 1):
                c = dist_matrix[i - 1, j - 1]
                cost[i, j] = c + min(
                    cost[i - 1, j],      # insertion
                    cost[i, j - 1],      # deletion
                    cost[i - 1, j - 1],  # match
                )

        # Backtrack to get alignment path length
        path_length = 0
        i, j = T1, T2
        while i > 0 and j > 0:
            path_length += 1
            candidates = [
                (cost[i - 1, j - 1], i - 1, j - 1),
                (cost[i - 1, j], i - 1, j),
                (cost[i, j - 1], i, j - 1),
            ]
            _, i, j = min(candidates, key=lambda x: x[0])

        normalized_distance = cost[T1, T2] / max(path_length, 1)
        return float(normalized_distance), cost[1:, 1:]

    def compute_alignment_score(
        self,
        asr_features: torch.Tensor,
        lip_features: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute phoneme alignment score.

        Returns dict with:
            - dtw_distance: raw normalized DTW distance
            - alignment_score: 1 - distance (higher = better alignment)
            - is_mismatched: bool flag based on threshold
        """
        dtw_dist, _ = self.compute_dtw_distance(asr_features, lip_features)
        alignment_score = max(0.0, 1.0 - dtw_dist)
        return {
            "dtw_distance": dtw_dist,
            "alignment_score": alignment_score,
            "is_mismatched": dtw_dist > self.mismatch_threshold,
        }


# ──────────────────────────────────────────────────────
# Semantic Similarity Module
# ──────────────────────────────────────────────────────

class SemanticSimilarityModule(nn.Module):
    """Learns to compare embeddings from different modalities.

    Projects embeddings into a shared semantic space and computes
    similarity. Trained with contrastive loss on matched/mismatched pairs.
    """

    def __init__(self, audio_dim: int = 144, visual_dim: int = 512, shared_dim: int = 256):
        super().__init__()
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(),
            nn.Linear(shared_dim, shared_dim),
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(),
            nn.Linear(shared_dim, shared_dim),
        )
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(
        self, audio_emb: torch.Tensor, visual_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            audio_emb: (B, audio_dim)
            visual_emb: (B, visual_dim)

        Returns:
            similarity: (B,) cosine similarity scores
            shared_features: (B, shared_dim*2) concatenated shared features
        """
        a_proj = F.normalize(self.audio_proj(audio_emb), dim=-1)
        v_proj = F.normalize(self.visual_proj(visual_emb), dim=-1)

        # Cosine similarity scaled by learnable temperature
        similarity = torch.sum(a_proj * v_proj, dim=-1) / self.temperature.exp()

        shared_features = torch.cat([a_proj, v_proj], dim=-1)
        return similarity, shared_features

    def contrastive_loss(
        self, audio_emb: torch.Tensor, visual_emb: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """InfoNCE-style contrastive loss.

        Args:
            audio_emb: (B, audio_dim)
            visual_emb: (B, visual_dim)
            labels: (B,) 1=matched, 0=mismatched
        """
        a_proj = F.normalize(self.audio_proj(audio_emb), dim=-1)
        v_proj = F.normalize(self.visual_proj(visual_emb), dim=-1)

        # Cross-modal similarity matrix
        logits = torch.mm(a_proj, v_proj.T) / self.temperature.exp()  # (B, B)

        # Positive pairs on diagonal for matched samples
        B = logits.shape[0]
        targets = torch.arange(B, device=logits.device)

        # Mask mismatched pairs (label=0) from being positives
        mask = labels.float().unsqueeze(1) * labels.float().unsqueeze(0)
        logits = logits * mask + logits * (1 - mask) * 0.5

        loss = F.cross_entropy(logits, targets)
        return loss


# ──────────────────────────────────────────────────────
# Contradiction Detection Module
# ──────────────────────────────────────────────────────

class ContradictionDetector(nn.Module):
    """Detects explicit semantic contradictions between modalities.

    Uses a learned classifier on the element-wise difference and product
    of projected embeddings (inspired by NLI models).

    Example contradictions:
    - Audio says "transfer $1000" but visual shows "$100"
    - Lip movements say "hello" but audio says "goodbye"
    - Image shows a cat but audio describes a dog
    """

    def __init__(self, audio_dim: int = 144, visual_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)

        # NLI-inspired: [a; v; |a-v|; a*v]
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 3),  # entailment, neutral, contradiction
        )

    def forward(
        self, audio_emb: torch.Tensor, visual_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            audio_emb: (B, audio_dim)
            visual_emb: (B, visual_dim)

        Returns:
            logits: (B, 3) — entailment / neutral / contradiction
            contradiction_score: (B,) — probability of contradiction
        """
        a = self.audio_proj(audio_emb)
        v = self.visual_proj(visual_emb)

        # NLI-style features
        diff = torch.abs(a - v)
        prod = a * v
        combined = torch.cat([a, v, diff, prod], dim=-1)  # (B, 4*H)

        logits = self.classifier(combined)
        probs = F.softmax(logits, dim=-1)
        contradiction_score = probs[:, 2]  # P(contradiction)

        return logits, contradiction_score


# ──────────────────────────────────────────────────────
# Temporal Consistency Analyzer
# ──────────────────────────────────────────────────────

class TemporalConsistencyAnalyzer(nn.Module):
    """Analyzes temporal alignment between audio and visual streams.

    Deepfakes often have subtle temporal misalignment:
    - Audio/video offset
    - Lip sync delay
    - Unnatural blink-speech coordination
    """

    def __init__(self, audio_dim: int = 144, visual_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)

        # Cross-attention for temporal alignment
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=4, batch_first=True, dropout=0.1,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        # Temporal offset predictor
        self.offset_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),  # predicted offset in frames
        )

        # Alignment quality classifier
        self.quality_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        audio_seq: torch.Tensor,
        visual_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            audio_seq: (B, T_a, audio_dim) — temporal audio features
            visual_seq: (B, T_v, visual_dim) — temporal visual features

        Returns:
            dict with temporal_alignment_score, predicted_offset, cross_attention
        """
        a = self.audio_proj(audio_seq)  # (B, T_a, H)
        v = self.visual_proj(visual_seq)  # (B, T_v, H)

        # Cross-attention: audio queries visual
        attn_out, attn_weights = self.cross_attn(a, v, v)
        attn_out = self.norm(attn_out + a)

        # Pool over time
        pooled = attn_out.mean(dim=1)  # (B, H)

        return {
            "temporal_alignment_score": self.quality_head(pooled).squeeze(-1),
            "predicted_offset": self.offset_head(pooled).squeeze(-1),
            "cross_attention": attn_weights,
        }


# ──────────────────────────────────────────────────────
# Main Cross-Modal Consistency Verifier
# ──────────────────────────────────────────────────────

class CrossModalConsistencyVerifier(nn.Module):
    """Master module: combines all consistency checks into a unified
    inconsistency feature vector for the risk scoring MLP.

    Inputs from upstream models:
        - ASR encoder features + transcript
        - Lip reading features + phonemes
        - Image captioner features + caption
        - Audio authenticity embedding
        - Visual authenticity embedding

    Outputs:
        - 6-dim inconsistency feature vector
        - Individual consistency scores
        - Detailed analysis dict
    """

    def __init__(
        self,
        asr_dim: int = 144,
        lip_dim: int = 128,
        caption_dim: int = 512,
        audio_auth_dim: int = 64,
        visual_auth_dim: int = 64,
        dtw_weight: float = 0.35,
        semantic_weight: float = 0.35,
        contradiction_weight: float = 0.30,
        phoneme_mismatch_threshold: float = 0.5,
        semantic_similarity_threshold: float = 0.4,
    ):
        super().__init__()

        self.dtw_weight = dtw_weight
        self.semantic_weight = semantic_weight
        self.contradiction_weight = contradiction_weight

        # Projections to shared dim for DTW alignment
        shared_dtw_dim = 128
        self.asr_dtw_proj = nn.Linear(asr_dim, shared_dtw_dim)
        self.lip_dtw_proj = nn.Linear(lip_dim, shared_dtw_dim)

        # Sub-modules
        self.dtw_aligner = DTWPhonemeAligner(phoneme_mismatch_threshold)
        self.semantic_sim = SemanticSimilarityModule(
            audio_dim=asr_dim, visual_dim=caption_dim,
        )
        self.contradiction_detector = ContradictionDetector(
            audio_dim=asr_dim, visual_dim=caption_dim,
        )
        self.temporal_analyzer = TemporalConsistencyAnalyzer(
            audio_dim=asr_dim, visual_dim=lip_dim,
        )

        # Cross-modal embedding comparison (audio auth vs visual auth)
        self.auth_comparator = nn.Sequential(
            nn.Linear(audio_auth_dim + visual_auth_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # Inconsistency feature aggregator
        # Takes 6 raw inconsistency signals → 6 calibrated features
        self.feature_calibrator = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 6),
            nn.Sigmoid(),  # Normalize to [0, 1]
        )

    def forward(
        self,
        asr_encoder_out: Optional[torch.Tensor] = None,   # (B, T_a, asr_dim)
        asr_global: Optional[torch.Tensor] = None,        # (B, asr_dim) pooled
        lip_features: Optional[torch.Tensor] = None,      # (B, T_l, lip_dim)
        caption_features: Optional[torch.Tensor] = None,  # (B, caption_dim)
        audio_auth_emb: Optional[torch.Tensor] = None,    # (B, audio_auth_dim)
        visual_auth_emb: Optional[torch.Tensor] = None,   # (B, visual_auth_dim)
    ) -> Dict[str, torch.Tensor]:
        """Compute all cross-modal consistency features.

        Returns:
            Dict with:
                - inconsistency_features: (B, 6) feature vector for risk MLP
                - phoneme_alignment: float or None
                - semantic_similarity: (B,) or None
                - contradiction_score: (B,) or None
                - temporal_alignment: (B,) or None
                - auth_consistency: (B,) or None
                - overall_inconsistency: (B,) weighted combination
        """
        B = None
        device = None

        # Determine batch size and device from available inputs
        for t in [asr_global, caption_features, audio_auth_emb, visual_auth_emb]:
            if t is not None:
                B = t.shape[0]
                device = t.device
                break

        if B is None:
            raise ValueError("At least one input must be provided")

        results = {}
        raw_scores = []

        # ── 1. Phoneme Alignment (DTW) ──
        if asr_encoder_out is not None and lip_features is not None:
            # Project both to shared dimension for DTW comparison
            asr_proj = self.asr_dtw_proj(asr_encoder_out)  # (B, T_a, shared_dim)
            lip_proj = self.lip_dtw_proj(lip_features)      # (B, T_l, shared_dim)
            # Process each sample in batch
            dtw_scores = []
            for i in range(B):
                dtw_result = self.dtw_aligner.compute_alignment_score(
                    asr_proj[i], lip_proj[i]
                )
                dtw_scores.append(1.0 - dtw_result["alignment_score"])  # Inconsistency
            phoneme_incon = torch.tensor(dtw_scores, device=device)
            results["phoneme_alignment"] = 1.0 - phoneme_incon
        else:
            phoneme_incon = torch.zeros(B, device=device)
        raw_scores.append(phoneme_incon)

        # ── 2. Semantic Similarity ──
        if asr_global is not None and caption_features is not None:
            similarity, _ = self.semantic_sim(asr_global, caption_features)
            semantic_incon = 1.0 - torch.sigmoid(similarity)  # Low sim = high incon
            results["semantic_similarity"] = torch.sigmoid(similarity)
        else:
            semantic_incon = torch.zeros(B, device=device)
        raw_scores.append(semantic_incon)

        # ── 3. Contradiction Score ──
        if asr_global is not None and caption_features is not None:
            _, contradiction_score = self.contradiction_detector(
                asr_global, caption_features
            )
            results["contradiction_score"] = contradiction_score
        else:
            contradiction_score = torch.zeros(B, device=device)
        raw_scores.append(contradiction_score)

        # ── 4. Temporal Alignment ──
        if asr_encoder_out is not None and lip_features is not None:
            temporal_result = self.temporal_analyzer(asr_encoder_out, lip_features)
            temporal_incon = 1.0 - temporal_result["temporal_alignment_score"]
            results["temporal_alignment"] = temporal_result["temporal_alignment_score"]
            results["predicted_av_offset"] = temporal_result["predicted_offset"]
        else:
            temporal_incon = torch.zeros(B, device=device)
        raw_scores.append(temporal_incon)

        # ── 5. Auth Embedding Consistency ──
        if audio_auth_emb is not None and visual_auth_emb is not None:
            combined = torch.cat([audio_auth_emb, visual_auth_emb], dim=-1)
            auth_consistency = self.auth_comparator(combined).squeeze(-1)
            auth_incon = 1.0 - auth_consistency
            results["auth_consistency"] = auth_consistency
        else:
            auth_incon = torch.zeros(B, device=device)
        raw_scores.append(auth_incon)

        # ── 6. Overall Cross-Modal Anomaly (learned) ──
        # Composite of the above signals
        overall_raw = (
            self.dtw_weight * phoneme_incon
            + self.semantic_weight * semantic_incon
            + self.contradiction_weight * contradiction_score
        )
        raw_scores.append(overall_raw)

        # Stack and calibrate
        raw_features = torch.stack(raw_scores, dim=-1)  # (B, 6)
        inconsistency_features = self.feature_calibrator(raw_features)

        results["inconsistency_features"] = inconsistency_features
        results["overall_inconsistency"] = inconsistency_features.mean(dim=-1)

        return results
