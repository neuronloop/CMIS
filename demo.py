"""
CMIS - Quick Demo
===================
Demonstrates the CMIS pipeline with synthetic data.
Run this to verify the full pipeline works end-to-end.
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.audio_auth import AudioAuthenticityDetector
from models.visual_auth import VisualAuthenticityDetector
from models.asr import ConformerASR
from models.lip_reading import LipReadingModel
from models.captioning import ImageCaptioner
from models.fusion import RiskScoringMLP, FocalLoss
from utils.consistency import CrossModalConsistencyVerifier


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    print("═" * 60)
    print("   CMIS - Cross-Modal Inconsistency Shield")
    print("   End-to-End Architecture Verification Demo")
    print("═" * 60)

    device = torch.device("cpu")
    B = 2  # Batch size

    # ── 1. Audio Authenticity Detector ──
    print("\n🔊 Audio Authenticity Detector (LCNN + SincNet)")
    audio_auth = AudioAuthenticityDetector(
        sample_rate=16000,
        lcnn_embedding_dim=128,
        sincnet_embedding_dim=128,
        fusion_dim=64,
        sincnet_filters=[80, 60, 60],
        sincnet_filter_lengths=[251, 5, 5],
    ).to(device)

    mel_spec = torch.randn(B, 1, 80, 200)   # (B, 1, n_mels, T)
    raw_wav = torch.randn(B, 1, 32000)       # (B, 1, T) ~2s at 16kHz

    audio_out = audio_auth(mel_spec, raw_wav)
    print(f"  Parameters: {count_parameters(audio_auth):,}")
    print(f"  Logits shape: {audio_out['logits'].shape}")
    print(f"  Embedding shape: {audio_out['embedding'].shape}")

    scores = audio_auth.get_authenticity_scores(mel_spec, raw_wav)
    print(f"  Spoof probability: {scores['audio_spoof_score']:.4f}")

    # ── 2. Visual Authenticity Detector ──
    print("\n👁️  Visual Authenticity Detector (3D-ResNet + HiddenTextDetector)")
    visual_auth = VisualAuthenticityDetector(
        face_embedding_dim=128, text_embedding_dim=64,
        num_frames=16, fusion_dim=64,
    ).to(device)

    face_video = torch.randn(B, 3, 16, 112, 112)  # (B, C, T, H, W)
    image = torch.randn(B, 3, 224, 224)

    visual_out = visual_auth(image=image, video=face_video)
    print(f"  Parameters: {count_parameters(visual_auth):,}")
    print(f"  Logits shape: {visual_out['logits'].shape}")
    print(f"  Embedding shape: {visual_out['embedding'].shape}")

    # ── 3. Conformer ASR ──
    print("\n🎤 Conformer ASR")
    asr = ConformerASR(
        input_dim=80, vocab_size=30,
        d_model=144, num_heads=4, num_layers=4,
        conv_kernel_size=31,
    ).to(device)

    mel_features = torch.randn(B, 200, 80)  # (B, T, n_mels)
    asr_probs, asr_enc = asr(mel_features)
    transcript = asr.decode_greedy(asr_probs)
    print(f"  Parameters: {count_parameters(asr):,}")
    print(f"  Log probs shape: {asr_probs.shape}")
    print(f"  Encoder out shape: {asr_enc.shape}")
    print(f"  Sample transcript: \"{transcript[0][:50]}\"")

    # ── 4. Lip Reading ──
    print("\n👄 Lip Reading Model")
    lip_reader = LipReadingModel(
        num_phonemes=40, d_model=128,
        num_heads=4, num_layers=2,
    ).to(device)

    mouth_video = torch.randn(B, 3, 25, 64, 128)  # 1 second of mouth ROIs
    lip_probs, lip_feat = lip_reader(mouth_video)
    phonemes = lip_reader.decode_greedy(lip_probs)
    print(f"  Parameters: {count_parameters(lip_reader):,}")
    print(f"  Log probs shape: {lip_probs.shape}")
    print(f"  Features shape: {lip_feat.shape}")
    print(f"  Phonemes: {phonemes[0][:10]}")

    # ── 5. Image Captioner ──
    print("\n🖼️  Image Captioner (ViT + GRU)")
    captioner = ImageCaptioner(
        vit_dim=512, hidden_dim=256,
        vocab_size=5000, max_seq_length=30,
    ).to(device)

    images = torch.randn(B, 3, 224, 224)
    cap_logits, cap_attn = captioner(images)
    cls_feat, patch_feat = captioner.encoder(images)
    print(f"  Parameters: {count_parameters(captioner):,}")
    print(f"  Caption logits shape: {cap_logits.shape}")
    print(f"  CLS feature shape: {cls_feat.shape}")
    print(f"  Attention maps: {len(cap_attn)} steps")

    # ── 6. Cross-Modal Consistency Verifier ──
    print("\n🔗 Cross-Modal Consistency Verifier")
    consistency = CrossModalConsistencyVerifier(
        asr_dim=144, lip_dim=128, caption_dim=512,
        dtw_weight=0.35, semantic_weight=0.35, contradiction_weight=0.30,
    ).to(device)

    asr_global = asr_enc.mean(dim=1)  # Pool to (B, 144)
    con_result = consistency(
        asr_encoder_out=asr_enc,
        asr_global=asr_global,
        lip_features=lip_feat,
        caption_features=cls_feat,
        audio_auth_emb=audio_out["embedding"],
        visual_auth_emb=visual_out["embedding"],
    )
    print(f"  Parameters: {count_parameters(consistency):,}")
    print(f"  Inconsistency features shape: {con_result['inconsistency_features'].shape}")
    print(f"  Overall inconsistency: {con_result['overall_inconsistency'][0]:.4f}")
    for key in ["semantic_similarity", "contradiction_score", "temporal_alignment", "auth_consistency"]:
        if key in con_result:
            val = con_result[key]
            if isinstance(val, torch.Tensor):
                print(f"  {key}: {val[0].item():.4f}")

    # ── 7. Risk Scoring MLP ──
    print("\n⚠️  Risk Scoring MLP")
    risk_scorer = RiskScoringMLP(
        input_dim=12, hidden_dims=[64, 32], dropout=0.3,
    ).to(device)

    # Construct 12-dim feature vector
    auth_features = torch.tensor([[
        scores["audio_spoof_score"],  # lcnn
        0.3,  # sincnet
        scores["audio_spoof_score"],  # combined audio
        0.2,  # face manipulation
        0.1,  # hidden text
        0.25, # visual combined
    ]]).to(device)

    fusion_input = torch.cat([
        auth_features.expand(B, -1),
        con_result["inconsistency_features"],
    ], dim=-1)

    risk_result = risk_scorer(fusion_input)
    print(f"  Parameters: {count_parameters(risk_scorer):,}")
    print(f"  Risk score: {risk_result['risk_score'][0]:.1f}/100")
    print(f"  Prediction: {'ATTACK' if risk_result['prediction'][0] == 1 else 'BENIGN'}")
    print(f"  Gate values: {risk_result['gate_values'][0].detach().numpy().round(3)}")

    # Feature importance
    importance = risk_scorer.get_feature_importance(fusion_input)
    print(f"\n📋 Feature Importance:")
    for name, imp in sorted(importance.items(), key=lambda x: -x[1])[:5]:
        bar = "█" * int(imp * 20) + "░" * (20 - int(imp * 20))
        print(f"  {name:25s} [{bar}] {imp:.3f}")

    # ── Summary ──
    total_params = sum([
        count_parameters(m) for m in
        [audio_auth, visual_auth, asr, lip_reader, captioner, consistency, risk_scorer]
    ])
    print(f"\n{'═' * 60}")
    print(f"✅ All 7 components verified successfully!")
    print(f"📊 Total trainable parameters: {total_params:,}")
    print(f"{'═' * 60}")


if __name__ == "__main__":
    main()
