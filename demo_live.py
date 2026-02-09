"""
CMIS - Live Inference Demo (with trained models)
===================================================
Demonstrates CMIS on synthetic test inputs after training.

Run quick_train.py first:
    python scripts/quick_train.py --epochs 10
Then run this:
    python demo_live.py
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.audio_auth import AudioAuthenticityDetector
from models.visual_auth import VisualAuthenticityDetector
from models.asr import ConformerASR
from models.lip_reading import LipReadingModel
from models.captioning import ImageCaptioner
from models.fusion import RiskScoringMLP
from utils.consistency import CrossModalConsistencyVerifier


def load_model(model, checkpoint_path, device):
    """Load a model from checkpoint. Returns True if loaded, False if using random init."""
    if os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Handle both formats: raw state_dict or checkpoint with 'model_state_dict'
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        else:
            model.load_state_dict(state)
        return True
    return False


def create_benign_inputs(device):
    """Create synthetic inputs that mimic genuine/bonafide content."""
    B = 1

    # Bonafide audio: speech-like spectrogram with natural formants
    mel = torch.randn(B, 1, 80, 200) * 0.3
    for f_bin in [10, 20, 35, 55]:
        mel[0, 0, max(0, f_bin - 5):f_bin + 5, :] += 1.5
    envelope = torch.sin(torch.linspace(0, 4 * 3.14159, 200))
    mel *= (0.7 + 0.3 * envelope.unsqueeze(0).unsqueeze(0).unsqueeze(0))
    mel[0, 0, 60:, :] += torch.randn(20, 200) * 0.15

    # Bonafide raw waveform: quasi-periodic with jitter
    t = torch.linspace(0, 2.0, 32000)
    raw = torch.sin(2 * 3.14159 * 150 * (t + torch.randn(32000) * 0.002))
    raw += 0.3 * torch.sin(2 * 3.14159 * 300 * t)
    raw += torch.randn(32000) * 0.05
    raw = raw.unsqueeze(0).unsqueeze(0)

    # Bonafide video: consistent frames
    face_template = torch.randn(3, 1, 112, 112) * 0.5
    video = face_template.expand(B, 3, 16, 112, 112).clone()
    for f in range(16):
        video[0, :, f, :, :] += torch.randn(3, 112, 112) * 0.08

    # Clean image
    image = torch.randn(B, 3, 224, 224) * 0.5
    image[0, :, 50:170, 50:170] += 0.3

    # Mouth video
    mouth = torch.randn(B, 3, 25, 64, 128) * 0.3

    return mel.to(device), raw.to(device), video.to(device), image.to(device), mouth.to(device)


def create_attack_inputs(device):
    """Create synthetic inputs that mimic attack content (spoof audio + manipulated visual)."""
    B = 1

    # Spoof audio: overly smooth, missing high freq, periodic buzzing
    mel = torch.randn(B, 1, 80, 200) * 0.1
    mel[0, 0, 5:40, :] += 1.2
    mel[0, 0, 50:, :] *= 0.05
    buzz = torch.sin(torch.linspace(0, 40 * 3.14159, 200))
    mel[0, 0, 15:35, :] += 0.3 * buzz.unsqueeze(0)

    # Spoof raw waveform: too periodic, no jitter
    t = torch.linspace(0, 2.0, 32000)
    raw = torch.sin(2 * 3.14159 * 150 * t)
    raw += 0.3 * torch.sin(2 * 3.14159 * 300 * t) + torch.randn(32000) * 0.02
    raw = raw.unsqueeze(0).unsqueeze(0)

    # Deepfake video: flickering + boundary artefacts
    face_template = torch.randn(3, 1, 112, 112) * 0.5
    video = face_template.expand(B, 3, 16, 112, 112).clone()
    for f in range(16):
        if f % 3 == 0:
            video[0, :, f, :, :] += torch.randn(3, 112, 112) * 0.4
        else:
            video[0, :, f, :, :] += torch.randn(3, 112, 112) * 0.05
    video[0, :, :, 0:5, :] += 0.5
    video[0, :, :, -5:, :] += 0.5

    # Image with hidden text
    image = torch.randn(B, 3, 224, 224) * 0.5
    image[0, 0, 80:120, 40:180] += 0.03  # Hidden text in red channel

    # Different mouth patterns (mismatched)
    mouth = torch.randn(B, 3, 25, 64, 128) * 0.5

    return mel.to(device), raw.to(device), video.to(device), image.to(device), mouth.to(device)


def run_inference(models, inputs, device, scenario_name):
    """Run full CMIS pipeline on given inputs."""
    mel, raw, video, image, mouth = inputs
    (audio_auth, visual_auth, asr, lip_reader, captioner, consistency, risk_scorer) = models

    print(f"\n{'─' * 55}")
    print(f"  📋 Scenario: {scenario_name}")
    print(f"{'─' * 55}")

    # Set all to eval
    for m in models:
        m.eval()

    with torch.no_grad():
        # --- Audio Analysis ---
        audio_out = audio_auth(mel, raw)
        scores = audio_auth.get_authenticity_scores(mel, raw)
        print(f"  🔊 Audio spoof score:   {scores['audio_spoof_score']:.4f}")

        # ASR
        mel_for_asr = mel.squeeze(1).transpose(1, 2)  # (B, T, n_mels)
        asr_probs, asr_enc = asr(mel_for_asr)
        transcript = asr.decode_greedy(asr_probs)
        asr_global = asr_enc.mean(dim=1)
        print(f"  🎤 ASR transcript:      \"{transcript[0][:40]}\"")

        # --- Visual Analysis ---
        visual_out = visual_auth(image=image, video=video)
        vis_spoof = F.softmax(visual_out["logits"], dim=-1)[0, 1].item()
        text_det = visual_out.get("text_detection", {})
        text_score = text_det.get("attention_map", torch.tensor(0.0)).mean().item() if isinstance(text_det, dict) else 0.0
        print(f"  👁️  Face manipulation:   {vis_spoof:.4f}")
        print(f"  📝 Hidden text score:   {text_score:.4f}")

        # Lip reading
        lip_probs, lip_feat = lip_reader(mouth)
        phonemes = lip_reader.decode_greedy(lip_probs)
        print(f"  👄 Lip phonemes:        {phonemes[0][:8]}")

        # Captioning
        cap_logits, _ = captioner(image)
        cls_feat, _ = captioner.encoder(image)

        # --- Cross-Modal Consistency ---
        con_result = consistency(
            asr_encoder_out=asr_enc,
            asr_global=asr_global,
            lip_features=lip_feat,
            caption_features=cls_feat,
            audio_auth_emb=audio_out["embedding"],
            visual_auth_emb=visual_out["embedding"],
        )

        print(f"\n  🔗 Cross-Modal Consistency:")
        for key in ["semantic_similarity", "contradiction_score", "temporal_alignment", "auth_consistency"]:
            if key in con_result:
                val = con_result[key]
                if isinstance(val, torch.Tensor):
                    print(f"     {key:25s}: {val[0].item():.4f}")

        # --- Risk Scoring ---
        auth_features = torch.tensor([[
            scores["audio_spoof_score"],
            F.softmax(audio_out["logits"], dim=-1)[0, 1].item(),
            scores["audio_spoof_score"],
            vis_spoof,
            text_score,
            vis_spoof,
        ]], device=device)

        fusion_input = torch.cat([auth_features, con_result["inconsistency_features"]], dim=-1)
        risk_result = risk_scorer(fusion_input)

        risk_score = risk_result["risk_score"].item()
        prediction = "ATTACK" if risk_result["prediction"].item() == 1 else "BENIGN"

        # Risk level
        if risk_score < 30:
            level, emoji = "LOW", "🟢"
        elif risk_score < 60:
            level, emoji = "MEDIUM", "🟡"
        elif risk_score < 80:
            level, emoji = "HIGH", "🟠"
        else:
            level, emoji = "CRITICAL", "🔴"

        print(f"\n  ⚠️  Risk Score:  {risk_score:.1f}/100")
        print(f"  {emoji} Risk Level: {level}")
        print(f"  🎯 Prediction:  {prediction}")

        # Feature importance
        importance = risk_scorer.get_feature_importance(fusion_input)
        top3 = sorted(importance.items(), key=lambda x: -x[1])[:3]
        print(f"\n  📊 Top features driving decision:")
        for name, imp in top3:
            bar = "█" * int(imp * 20) + "░" * (20 - int(imp * 20))
            print(f"     {name:22s} [{bar}] {imp:.3f}")

    return risk_score, prediction


def main():
    print("═" * 55)
    print("  CMIS — Live Inference Demo")
    print("═" * 55)

    device = torch.device("cpu")
    ckpt_dir = "checkpoints"

    # --- Initialize all models ---
    print("\n📦 Loading models...")

    audio_auth = AudioAuthenticityDetector(
        sample_rate=16000, lcnn_embedding_dim=128, sincnet_embedding_dim=128,
        fusion_dim=64, sincnet_filters=[80, 60, 60], sincnet_filter_lengths=[251, 5, 5],
    ).to(device)

    visual_auth = VisualAuthenticityDetector(
        face_embedding_dim=128, text_embedding_dim=64, num_frames=16, fusion_dim=64,
    ).to(device)

    asr = ConformerASR(
        input_dim=80, vocab_size=32, d_model=144, num_heads=4, num_layers=4,
        conv_kernel_size=31,
    ).to(device)

    lip_reader = LipReadingModel(
        num_phonemes=40, d_model=128, num_heads=4, num_layers=2,
    ).to(device)

    captioner = ImageCaptioner(
        vit_dim=512, hidden_dim=256, vocab_size=5000, max_seq_length=30,
    ).to(device)

    consistency = CrossModalConsistencyVerifier(
        asr_dim=144, lip_dim=128, caption_dim=512,
        audio_auth_dim=64, visual_auth_dim=64,
        dtw_weight=0.35, semantic_weight=0.35, contradiction_weight=0.30,
    ).to(device)

    risk_scorer = RiskScoringMLP(
        input_dim=12, hidden_dims=[64, 32], dropout=0.3,
    ).to(device)

    # --- Load checkpoints ---
    model_names = {
        "audio_auth": audio_auth, "visual_auth": visual_auth,
        "asr": asr, "lip_reader": lip_reader,
        "captioner": captioner, "consistency": consistency,
        "risk_scorer": risk_scorer,
    }
    loaded_count = 0
    for name, model in model_names.items():
        path = os.path.join(ckpt_dir, f"{name}.pt")
        if load_model(model, path, device):
            print(f"  ✅ {name}: loaded trained weights")
            loaded_count += 1
        else:
            print(f"  ⚠️  {name}: using random init (run quick_train.py first)")

    if loaded_count == 0:
        print("\n  ❌ No trained checkpoints found!")
        print("  Run this first: python scripts/quick_train.py --epochs 10")
        print("  Then re-run: python demo_live.py")
        sys.exit(1)

    models = (audio_auth, visual_auth, asr, lip_reader, captioner, consistency, risk_scorer)

    # --- Run scenarios ---
    print("\n" + "═" * 55)
    print("  Running 3 test scenarios...")
    print("═" * 55)

    # Scenario 1: Benign input
    benign_inputs = create_benign_inputs(device)
    score1, pred1 = run_inference(models, benign_inputs, device,
                                   "GENUINE — Clean audio + real video")

    # Scenario 2: Audio spoof attack
    attack_inputs = create_attack_inputs(device)
    score2, pred2 = run_inference(models, attack_inputs, device,
                                   "ATTACK — Spoofed audio + deepfake video + hidden text")

    # Scenario 3: Cross-modal mismatch (benign audio + attack visuals)
    mixed_mel, mixed_raw, _, _, _ = create_benign_inputs(device)
    _, _, mixed_vid, mixed_img, mixed_mouth = create_attack_inputs(device)
    mixed_inputs = (mixed_mel, mixed_raw, mixed_vid, mixed_img, mixed_mouth)
    score3, pred3 = run_inference(models, mixed_inputs, device,
                                   "MISMATCH — Real audio + manipulated visuals")

    # --- Summary ---
    print(f"\n{'═' * 55}")
    print(f"  📊 SUMMARY")
    print(f"{'═' * 55}")
    print(f"  Scenario 1 (Genuine):  Risk={score1:5.1f}  → {pred1}")
    print(f"  Scenario 2 (Attack):   Risk={score2:5.1f}  → {pred2}")
    print(f"  Scenario 3 (Mismatch): Risk={score3:5.1f}  → {pred3}")

    # Check if the model learned meaningful patterns
    if loaded_count >= 2:
        if score2 > score1:
            print(f"\n  ✅ Model correctly assigns higher risk to attacks!")
        else:
            print(f"\n  ⚠️  Scores are close — train for more epochs for better separation")

    print(f"{'═' * 55}")


if __name__ == "__main__":
    main()
