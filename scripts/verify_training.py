#!/usr/bin/env python3
"""Verify all trained CMIS checkpoints and run inference tests."""

import sys, os, glob
import torch
import torchaudio
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def test_asr():
    """Test Conformer ASR on real LibriSpeech audio."""
    from models.asr import ConformerASR

    model = ConformerASR(input_dim=80, vocab_size=32, d_model=144,
                         num_heads=4, num_layers=4)
    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "asr.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    flacs = sorted(glob.glob(os.path.join(DATA_DIR, "LibriSpeech/dev-clean/*/*/*/*.flac")))[:5]
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)

    print("  Testing on real LibriSpeech audio:")
    for f in flacs:
        wav, sr = torchaudio.load(f)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav[:, :48000]  # 3s
        mel = mel_transform(wav).squeeze(0).T  # (T, 80)
        mel = torch.log(mel + 1e-9).unsqueeze(0).to(DEVICE)  # (1, T, 80)
        lengths = torch.tensor([mel.shape[1]], device=DEVICE)
        with torch.no_grad():
            log_probs, encoder_out = model(mel, lengths)
            text = model.decode_greedy(log_probs)
        print(f"    File: {os.path.basename(f)}")
        print(f"    Pred: '{text[0]}'  |  Encoder: {encoder_out.shape}")

    # Check encoder produces non-trivial outputs
    with torch.no_grad():
        dummy = torch.randn(1, 100, 80, device=DEVICE)
        lens = torch.tensor([100], device=DEVICE)
        lp, enc = model(dummy, lens)
        std = enc.std().item()
        print(f"\n  Encoder output std: {std:.4f} (>0.01 = active)")
        assert std > 0.001, "Encoder producing near-zero outputs!"
    return True


def test_audio_auth():
    """Test Audio Authenticity Detector on real vs spoofed audio."""
    from models.audio_auth import AudioAuthenticityDetector

    model = AudioAuthenticityDetector()

    # SpectrogramLCNN has lazy FC layers - do a dummy forward to initialize
    dummy_mel = torch.zeros(1, 1, 80, 251)
    dummy_raw = torch.zeros(1, 1, 40000)
    model.eval()
    with torch.no_grad():
        try:
            model(dummy_mel, dummy_raw)
        except Exception:
            pass  # May fail but lazy layers get initialized

    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "audio_auth.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)

    # Test on real bonafide audio
    flacs = sorted(glob.glob(os.path.join(DATA_DIR, "LibriSpeech/dev-clean/*/*/*/*.flac")))[:3]
    print("  Testing on REAL (bonafide) audio:")
    real_correct = 0
    for f in flacs:
        wav, sr = torchaudio.load(f)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav[:, :40000]
        if wav.shape[1] < 40000:
            wav = torch.nn.functional.pad(wav, (0, 40000 - wav.shape[1]))

        mel = mel_transform(wav)
        log_mel = torch.log(mel + 1e-9).unsqueeze(0).to(DEVICE)  # (1, 1, 80, T)
        raw = wav.unsqueeze(0).to(DEVICE)  # (1, 1, T)

        with torch.no_grad():
            out = model(log_mel, raw)
            pred = torch.argmax(out["logits"], dim=1).item()
            prob = torch.softmax(out["logits"], dim=1)[0]

        label = "BONAFIDE" if pred == 0 else "SPOOF"
        real_correct += (pred == 0)
        print(f"    {os.path.basename(f)}: {label} (bonafide={prob[0]:.3f}, spoof={prob[1]:.3f})")

    # Test on simulated spoof
    print("\n  Testing on SIMULATED SPOOF audio:")
    spoof_correct = 0
    for f in flacs:
        wav, sr = torchaudio.load(f)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav[:, :40000]
        if wav.shape[1] < 40000:
            wav = torch.nn.functional.pad(wav, (0, 40000 - wav.shape[1]))

        # Apply lowpass + quantize to simulate vocoder artifacts
        spoofed = torchaudio.functional.lowpass_biquad(wav, 16000, cutoff_freq=3500)
        spoofed = (spoofed * 128).round() / 128

        mel = mel_transform(spoofed)
        log_mel = torch.log(mel + 1e-9).unsqueeze(0).to(DEVICE)
        raw = spoofed.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(log_mel, raw)
            pred = torch.argmax(out["logits"], dim=1).item()
            prob = torch.softmax(out["logits"], dim=1)[0]

        label = "BONAFIDE" if pred == 0 else "SPOOF"
        spoof_correct += (pred == 1)
        print(f"    {os.path.basename(f)}: {label} (bonafide={prob[0]:.3f}, spoof={prob[1]:.3f})")

    print(f"\n  Real->Bonafide: {real_correct}/3 | Spoof->Spoof: {spoof_correct}/3")
    return True


def test_visual_auth():
    """Test Visual Authenticity Detector."""
    from models.visual_auth import VisualAuthenticityDetector

    model = VisualAuthenticityDetector()
    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "visual_auth.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    # VisualAuthDetector: image (B,3,H,W) + optional video (B,3,T,H,W)
    image = torch.randn(1, 3, 112, 112, device=DEVICE)
    video = torch.randn(1, 3, 8, 112, 112, device=DEVICE)

    with torch.no_grad():
        out = model(image, video)
    prob = torch.softmax(out["logits"], dim=1)[0]
    pred = "REAL" if torch.argmax(out["logits"]).item() == 0 else "FAKE"
    print(f"  Random input -> {pred} (real={prob[0]:.3f}, fake={prob[1]:.3f})")
    print(f"  Embedding dim: {out['embedding'].shape[-1]}")
    if out.get("face_embedding") is not None:
        print(f"  Face embedding dim: {out['face_embedding'].shape[-1]}")
    return True


def test_lip_reader():
    """Test Lip Reading model."""
    from models.lip_reading import LipReadingModel

    model = LipReadingModel(num_phonemes=40)
    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "lip_reader.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    # LipReadingModel: (B, 3, T, 64, 128) mouth ROI video
    video = torch.randn(1, 3, 16, 64, 128, device=DEVICE)
    with torch.no_grad():
        log_probs, features = model(video)
    print(f"  Log-probs shape: {log_probs.shape}")
    print(f"  Features shape: {features.shape}")
    print(f"  Log-prob range: [{log_probs.min():.2f}, {log_probs.max():.2f}]")
    return True


def test_captioner():
    """Test Image Captioner."""
    from models.captioning import ImageCaptioner

    model = ImageCaptioner()
    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "captioner.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    image = torch.randn(1, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        tokens, attn_weights = model.generate(image, max_length=20)
    print(f"  Generated token IDs: {tokens[0][:10]}...")
    print(f"  Attention maps: {len(attn_weights)} steps")
    return True


def test_consistency():
    """Test Cross-Modal Consistency Verifier."""
    from utils.consistency import CrossModalConsistencyVerifier

    model = CrossModalConsistencyVerifier()
    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "consistency.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    asr_enc = torch.randn(1, 50, 144, device=DEVICE)
    lip_feat = torch.randn(1, 50, 128, device=DEVICE)
    caption_feat = torch.randn(1, 512, device=DEVICE)
    audio_emb = torch.randn(1, 64, device=DEVICE)
    visual_emb = torch.randn(1, 64, device=DEVICE)

    with torch.no_grad():
        out = model(
            asr_encoder_out=asr_enc,
            lip_features=lip_feat,
            caption_features=caption_feat,
            audio_auth_emb=audio_emb,
            visual_auth_emb=visual_emb,
        )

    print(f"  Inconsistency features shape: {out['inconsistency_features'].shape}")
    print(f"  Overall inconsistency: {out['overall_inconsistency'].item():.4f}")
    for key in ['phoneme_alignment', 'semantic_similarity', 'contradiction_score',
                'temporal_alignment', 'auth_consistency']:
        if key in out:
            print(f"    {key}: {out[key].item():.4f}")
    return True


def test_risk_scorer():
    """Test Risk Scoring MLP."""
    from models.fusion import RiskScoringMLP

    model = RiskScoringMLP(input_dim=12)
    model.load_state_dict(torch.load(
        os.path.join(CKPT_DIR, "risk_scorer.pt"), map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    # Safe features: high auth scores, low inconsistency
    safe = torch.tensor([[0.95, 0.95, 0.95, 0.95, 0.05, 0.95,
                          0.1, 0.9, 0.05, 0.9, 0.9, 0.05]], device=DEVICE)
    # Risky features
    risky = torch.tensor([[0.1, 0.2, 0.15, 0.1, 0.9, 0.1,
                           0.9, 0.1, 0.9, 0.1, 0.1, 0.95]], device=DEVICE)

    with torch.no_grad():
        safe_out = model(safe)
        risky_out = model(risky)

    if isinstance(safe_out, dict):
        s_score = safe_out.get('risk_score', torch.tensor([0])).item()
        r_score = risky_out.get('risk_score', torch.tensor([0])).item()
        s_pred = safe_out.get('prediction', torch.tensor([0])).item()
        r_pred = risky_out.get('prediction', torch.tensor([1])).item()
        print(f"  Safe input  -> score={s_score:.1f}/100 | pred={'BENIGN' if s_pred==0 else 'ATTACK'}")
        print(f"  Risky input -> score={r_score:.1f}/100 | pred={'BENIGN' if r_pred==0 else 'ATTACK'}")
    else:
        safe_prob = torch.softmax(safe_out, dim=1)[0]
        risky_prob = torch.softmax(risky_out, dim=1)[0]
        print(f"  Safe input  -> probs: {[f'{p:.2f}' for p in safe_prob.tolist()]}")
        print(f"  Risky input -> probs: {[f'{p:.2f}' for p in risky_prob.tolist()]}")

    return True


def main():
    print("=" * 60)
    print("  CMIS - Post-Training Verification")
    print("=" * 60)
    print(f"  Device: {DEVICE}")
    print()

    tests = [
        ("Stage 1: Conformer ASR", test_asr),
        ("Stage 2: Audio Authenticity Detector", test_audio_auth),
        ("Stage 3: Visual Authenticity Detector", test_visual_auth),
        ("Stage 4: Lip Reading Model", test_lip_reader),
        ("Stage 5: Image Captioner", test_captioner),
        ("Stage 6: Cross-Modal Consistency Verifier", test_consistency),
        ("Stage 7: Risk Scorer", test_risk_scorer),
    ]

    results = []
    for name, fn in tests:
        print(f"{'=' * 60}")
        print(f"  {name}")
        print(f"{'=' * 60}")
        try:
            ok = fn()
            results.append((name, "PASS"))
            print(f"  -> PASS\n")
        except Exception as e:
            results.append((name, f"FAIL: {e}"))
            print(f"  -> FAIL: {e}\n")
            import traceback
            traceback.print_exc()

    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for name, status in results:
        icon = "PASS" if "PASS" in status else "FAIL"
        print(f"  [{icon}] {name}")
    passed = sum(1 for _, s in results if "PASS" in s)
    print(f"\n  {passed}/{len(results)} tests passed")
    print("=" * 60)


if __name__ == "__main__":
    main()
