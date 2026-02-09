"""
CMIS - Quick Train (No External Datasets Required)
=====================================================
Trains ALL 7 components on intelligently generated synthetic data.
The synthetic data contains learnable patterns that mimic real attack artefacts,
so the trained models produce meaningful (non-random) outputs.

Usage:
    cd CMIS
    python scripts/quick_train.py                  # Train all (~5-10 min on CPU)
    python scripts/quick_train.py --stage audio_auth  # Train one stage
    python scripts/quick_train.py --epochs 10      # Quick test run

After training, run the pipeline:
    python pipeline.py --audio test.wav --image test.jpg
"""

import os
import sys
import math
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.audio_auth import AudioAuthenticityDetector
from models.visual_auth import VisualAuthenticityDetector
from models.asr import ConformerASR
from models.lip_reading import LipReadingModel
from models.captioning import ImageCaptioner
from models.fusion import RiskScoringMLP, FocalLoss
from utils.consistency import CrossModalConsistencyVerifier


# ═══════════════════════════════════════════════════════
# Synthetic Data Generators (with learnable patterns)
# ═══════════════════════════════════════════════════════

def generate_audio_auth_data(num_samples: int = 800, n_mels: int = 80, T: int = 200):
    """Generate synthetic bonafide/spoof audio data with distinct patterns.

    Bonafide pattern: Speech-like spectrograms with
        - Energy concentrated in low-mid frequencies (formants)
        - Natural temporal variance (pitch/energy changes)
        - Random harmonic overtones

    Spoof pattern: TTS-like artefacts with
        - Overly smooth spectrogram (less variance)
        - Missing high-frequency energy (vocoder artefact)
        - Periodic patterns (vocoder buzzing)
    """
    mel_specs = []
    raw_wavs = []
    labels = []

    for i in range(num_samples):
        is_spoof = i >= num_samples // 2
        label = 1 if is_spoof else 0

        if not is_spoof:
            # --- Bonafide: speech-like patterns ---
            # Formant structure (energy peaks at speech frequencies)
            base = torch.randn(1, n_mels, T) * 0.3
            # Add formant peaks at different mel bins
            for f_bin in [10, 20, 35, 55]:
                width = np.random.randint(3, 8)
                amplitude = np.random.uniform(0.5, 2.0)
                base[0, max(0, f_bin - width):f_bin + width, :] += amplitude
            # Natural temporal modulation
            envelope = torch.sin(torch.linspace(0, np.random.uniform(2, 8) * math.pi, T))
            base *= (0.7 + 0.3 * envelope.unsqueeze(0).unsqueeze(0))
            # Some high-frequency energy (breath noise, fricatives)
            base[0, 60:, :] += torch.randn(n_mels - 60, T) * 0.15
            mel_spec = base

            # Raw waveform: quasi-periodic with jitter
            freq = np.random.uniform(80, 300)  # F0
            t = torch.linspace(0, 2.0, 32000)
            jitter = torch.randn(32000) * 0.002
            raw = torch.sin(2 * math.pi * freq * (t + jitter))
            raw += 0.3 * torch.sin(2 * math.pi * 2 * freq * t)  # harmonic
            raw += torch.randn(32000) * 0.05  # natural noise
            raw_wav = raw.unsqueeze(0)
        else:
            # --- Spoof: TTS artefacts ---
            # Overly smooth spectrogram
            base = torch.randn(1, n_mels, T) * 0.1  # Less variance
            # Uniform formant energy (unnatural)
            base[0, 5:40, :] += 1.2
            # Missing high frequencies (vocoder artefact)
            base[0, 50:, :] *= 0.05
            # Periodic buzzing pattern (vocoder signature)
            buzz = torch.sin(torch.linspace(0, 40 * math.pi, T))
            base[0, 15:35, :] += 0.3 * buzz.unsqueeze(0)
            mel_spec = base

            # Raw waveform: too periodic, no jitter
            freq = np.random.uniform(80, 300)
            t = torch.linspace(0, 2.0, 32000)
            raw = torch.sin(2 * math.pi * freq * t)  # No jitter
            raw += 0.3 * torch.sin(2 * math.pi * 2 * freq * t)
            # Vocoder noise signature: low-pass filtered noise
            noise = torch.randn(32000) * 0.02
            raw += noise
            raw_wav = raw.unsqueeze(0)

        mel_specs.append(mel_spec)
        raw_wavs.append(raw_wav)
        labels.append(label)

    return (
        torch.stack(mel_specs),
        torch.stack(raw_wavs),
        torch.tensor(labels, dtype=torch.long),
    )


def generate_visual_auth_data(num_samples: int = 400, num_frames: int = 16):
    """Generate synthetic bonafide/deepfake visual data.

    Bonafide: Consistent face textures across frames with natural motion
    Deepfake: Boundary artefacts, temporal flickering, smoother textures
    """
    videos = []
    images = []
    labels = []

    for i in range(num_samples):
        is_fake = i >= num_samples // 2
        label = 1 if is_fake else 0

        if not is_fake:
            # --- Bonafide ---
            # Consistent face identity across frames
            face_template = torch.randn(3, 1, 112, 112) * 0.5
            video = face_template.expand(3, num_frames, 112, 112).clone()
            # Natural subtle motion (small random shifts per frame)
            for f in range(num_frames):
                video[:, f, :, :] += torch.randn(3, 112, 112) * 0.08
            # Clean image with texture
            image = torch.randn(3, 224, 224) * 0.5
            # Add natural edge patterns
            image[:, 50:170, 50:170] += 0.3
        else:
            # --- Deepfake ---
            face_template = torch.randn(3, 1, 112, 112) * 0.5
            video = face_template.expand(3, num_frames, 112, 112).clone()
            # Temporal flickering (inconsistent frames)
            for f in range(num_frames):
                if f % 3 == 0:
                    video[:, f, :, :] += torch.randn(3, 112, 112) * 0.4  # Flicker
                else:
                    video[:, f, :, :] += torch.randn(3, 112, 112) * 0.05
            # Boundary artefacts
            video[:, :, 0:5, :] += 0.5
            video[:, :, -5:, :] += 0.5
            video[:, :, :, 0:5] += 0.5
            video[:, :, :, -5:] += 0.5

            # Image with hidden text pattern (periodic low-amplitude)
            image = torch.randn(3, 224, 224) * 0.5
            # Embed hidden pattern (what the text detector should find)
            text_mask = torch.zeros(224, 224)
            text_mask[80:120, 40:180] = 0.03  # Very subtle text region
            image[0] += text_mask  # Only in red channel (like LSB stego)

        videos.append(video)
        images.append(image)
        labels.append(label)

    return (
        torch.stack(videos),
        torch.stack(images),
        torch.tensor(labels, dtype=torch.long),
    )


def generate_asr_data(num_samples: int = 600, n_mels: int = 80, T: int = 200, vocab_size: int = 32):
    """Generate synthetic ASR training data.

    Creates mel spectrograms with patterns that correlate with specific
    character sequences, so the model learns a rough mel→character mapping.
    """
    mel_features = []
    targets = []
    target_lengths = []

    for i in range(num_samples):
        # Random "sentence" of 5-15 characters
        sent_len = np.random.randint(5, 16)
        # Characters 1 to vocab_size-1 (0 is CTC blank)
        target = torch.randint(1, vocab_size, (sent_len,))

        # Create mel features that have a pattern related to the target
        mel = torch.randn(T, n_mels) * 0.3
        # Each character activates a specific frequency band
        chars_per_frame = T // sent_len
        for c_idx, char_id in enumerate(target):
            start_frame = c_idx * chars_per_frame
            end_frame = min(start_frame + chars_per_frame, T)
            # Activate frequency bins related to character ID
            freq_center = int((char_id.item() / vocab_size) * n_mels)
            freq_start = max(0, freq_center - 5)
            freq_end = min(n_mels, freq_center + 5)
            mel[start_frame:end_frame, freq_start:freq_end] += 1.5

        mel_features.append(mel)
        targets.append(target)
        target_lengths.append(sent_len)

    # Pad targets to same length
    max_len = max(target_lengths)
    padded_targets = torch.zeros(num_samples, max_len, dtype=torch.long)
    for i, t in enumerate(targets):
        padded_targets[i, :len(t)] = t

    return (
        torch.stack(mel_features),
        padded_targets,
        torch.tensor(target_lengths, dtype=torch.long),
    )


def generate_lip_reading_data(num_samples: int = 400, num_frames: int = 25, num_phonemes: int = 40):
    """Generate synthetic lip reading training data."""
    videos = []
    targets = []
    target_lengths = []

    for i in range(num_samples):
        # Random phoneme sequence
        sent_len = np.random.randint(3, 12)
        target = torch.randint(1, num_phonemes, (sent_len,))

        # Mouth video with patterns correlated to phonemes
        video = torch.randn(3, num_frames, 64, 128) * 0.3
        phon_per_frame = num_frames // sent_len
        for p_idx, phon_id in enumerate(target):
            start_f = p_idx * phon_per_frame
            end_f = min(start_f + phon_per_frame, num_frames)
            # Different mouth shapes for different phonemes
            mouth_h = int((phon_id.item() / num_phonemes) * 40) + 10
            mouth_w = int((phon_id.item() / num_phonemes) * 80) + 20
            video[:, start_f:end_f, 20:20 + min(mouth_h, 44), 30:30 + min(mouth_w, 98)] += 1.0

        videos.append(video)
        targets.append(target)
        target_lengths.append(sent_len)

    max_len = max(target_lengths)
    padded = torch.zeros(num_samples, max_len, dtype=torch.long)
    for i, t in enumerate(targets):
        padded[i, :len(t)] = t

    return (
        torch.stack(videos),
        padded,
        torch.tensor(target_lengths, dtype=torch.long),
    )


def generate_captioning_data(num_samples: int = 600, vocab_size: int = 5000, max_len: int = 30):
    """Generate synthetic captioning data.

    Images with pattern regions that map to token IDs.
    """
    images = []
    captions = []

    for i in range(num_samples):
        # Random caption of 5-15 tokens
        cap_len = np.random.randint(5, 16)
        # token 1=<sos>, token 2=<eos>
        caption = torch.zeros(max_len, dtype=torch.long)
        caption[0] = 1  # <sos>
        tokens = torch.randint(3, min(vocab_size, 200), (cap_len,))  # Use small vocab subset
        caption[1:1 + cap_len] = tokens
        caption[1 + cap_len] = 2  # <eos>

        # Image with features that correlate with tokens
        image = torch.randn(3, 224, 224) * 0.3
        for t_idx, tok in enumerate(tokens):
            # Place a "feature patch" for each token
            row = (t_idx // 4) * 56
            col = (t_idx % 4) * 56
            if row + 56 <= 224 and col + 56 <= 224:
                patch_val = (tok.item() / 200) * 2.0
                image[:, row:row + 56, col:col + 56] += patch_val

        images.append(image)
        captions.append(caption)

    return torch.stack(images), torch.stack(captions)


def generate_consistency_data(num_samples: int = 600, asr_dim: int = 144,
                               lip_dim: int = 128, caption_dim: int = 512,
                               auth_dim: int = 64):
    """Generate matched (genuine) and mismatched (attack) cross-modal pairs."""
    data = []
    for i in range(num_samples):
        is_attack = i >= num_samples // 2
        label = 1 if is_attack else 0

        if not is_attack:
            # Matched pair: embeddings are related
            base = torch.randn(64)
            asr_global = torch.randn(asr_dim) * 0.5
            asr_global[:64] += base  # Shared component
            caption_feat = torch.randn(caption_dim) * 0.5
            caption_feat[:64] += base  # Same shared component
            audio_auth = torch.randn(auth_dim) * 0.3
            visual_auth = audio_auth + torch.randn(auth_dim) * 0.1  # Similar
        else:
            # Mismatched: independent embeddings
            asr_global = torch.randn(asr_dim)
            caption_feat = torch.randn(caption_dim)
            audio_auth = torch.randn(auth_dim)
            visual_auth = torch.randn(auth_dim)  # Unrelated

        data.append({
            "asr_global": asr_global,
            "caption_features": caption_feat,
            "audio_auth_emb": audio_auth,
            "visual_auth_emb": visual_auth,
            "label": label,
        })

    return data


def generate_risk_scorer_data(num_samples: int = 2000, input_dim: int = 12):
    """Generate feature vectors for risk scorer training.

    Benign pattern: Low auth scores (< 0.3), low inconsistency (< 0.3)
    Attack pattern: High auth scores OR high inconsistency (> 0.5)
    """
    features = []
    labels = []

    for i in range(num_samples):
        is_attack = i >= num_samples // 2

        if not is_attack:
            # Benign: low scores across the board
            feat = torch.rand(input_dim) * 0.3
            # Sometimes medium on one feature (noise)
            if np.random.random() > 0.7:
                feat[np.random.randint(0, input_dim)] = np.random.uniform(0.3, 0.5)
            label = 0
        else:
            feat = torch.rand(input_dim) * 0.3  # Base low
            # Attack pattern: pick 1-3 features to be high
            attack_type = np.random.choice(["audio_spoof", "visual_inject",
                                             "cross_modal", "combined"])
            if attack_type == "audio_spoof":
                feat[0] = np.random.uniform(0.6, 1.0)  # lcnn
                feat[1] = np.random.uniform(0.5, 0.9)  # sincnet
                feat[2] = np.random.uniform(0.6, 1.0)  # combined audio
            elif attack_type == "visual_inject":
                feat[3] = np.random.uniform(0.5, 0.9)  # face manip
                feat[4] = np.random.uniform(0.6, 1.0)  # hidden text
                feat[5] = np.random.uniform(0.5, 0.9)  # combined visual
            elif attack_type == "cross_modal":
                feat[6] = np.random.uniform(0.5, 0.9)  # phoneme mismatch
                feat[7] = np.random.uniform(0.5, 0.9)  # semantic gap
                feat[8] = np.random.uniform(0.4, 0.8)  # contradiction
                feat[9] = np.random.uniform(0.5, 0.9)  # temporal
                feat[10] = np.random.uniform(0.4, 0.8)  # auth consistency
            else:  # combined
                feat[0] = np.random.uniform(0.5, 0.9)
                feat[2] = np.random.uniform(0.5, 0.9)
                feat[6] = np.random.uniform(0.5, 0.9)
                feat[8] = np.random.uniform(0.4, 0.8)
            feat[11] = feat[6:11].mean()  # overall anomaly
            label = 1

        features.append(feat)
        labels.append(label)

    return torch.stack(features), torch.tensor(labels, dtype=torch.long)


# ═══════════════════════════════════════════════════════
# Training Functions
# ═══════════════════════════════════════════════════════

def save_model(model: nn.Module, path: str):
    """Save model state dict (not full checkpoint, for simplicity)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"  💾 Saved: {path}")


def train_stage_audio_auth(config, device, epochs_override=None):
    """Stage 1: Train audio deepfake detector on synthetic data."""
    print("\n" + "═" * 55)
    print("  Stage 1/7: Audio Authenticity Detector (LCNN + SincNet)")
    print("═" * 55)

    cfg = config["audio_auth"]
    epochs = epochs_override or min(cfg["epochs"], 30)

    model = AudioAuthenticityDetector(
        sample_rate=config["audio"]["sample_rate"],
        lcnn_embedding_dim=cfg["lcnn"]["embedding_dim"],
        sincnet_embedding_dim=cfg["sincnet"]["embedding_dim"],
        dropout=cfg["lcnn"]["dropout"],
        sincnet_filters=cfg["sincnet"]["num_filters"],
        sincnet_filter_lengths=cfg["sincnet"]["filter_lengths"],
        sincnet_pool_lengths=cfg["sincnet"]["max_pool_lengths"],
        fusion_dim=cfg["fusion_dim"],
    ).to(device)

    print(f"  Generating synthetic audio data...")
    mel_specs, raw_wavs, labels = generate_audio_auth_data(
        num_samples=800, n_mels=config["audio"]["n_mels"]
    )
    dataset = TensorDataset(mel_specs, raw_wavs, labels)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 9.0]).to(device))

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for mel, raw, lbl in loader:
            mel, raw, lbl = mel.to(device), raw.to(device), lbl.to(device)
            optimizer.zero_grad()
            out = model(mel, raw)
            loss = criterion(out["logits"], lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            preds = out["logits"].argmax(dim=1)
            correct += (preds == lbl).sum().item()
            total += lbl.size(0)

        scheduler.step()
        acc = correct / total
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | Loss: {total_loss / len(loader):.4f} | Acc: {acc:.3f}")

        if acc > best_acc:
            best_acc = acc

    save_model(model, os.path.join(config["paths"]["checkpoints"], "audio_auth.pt"))
    print(f"  ✅ Best accuracy: {best_acc:.3f}")
    return model


def train_stage_visual_auth(config, device, epochs_override=None):
    """Stage 2: Train visual deepfake + hidden text detector."""
    print("\n" + "═" * 55)
    print("  Stage 2/7: Visual Authenticity Detector (3D-ResNet + EdgeCNN)")
    print("═" * 55)

    cfg = config["visual_auth"]
    epochs = epochs_override or min(cfg.get("epochs", 30), 20)

    model = VisualAuthenticityDetector(
        face_embedding_dim=cfg["resnet3d"]["embedding_dim"],
        text_embedding_dim=cfg["hidden_text"]["embedding_dim"],
        num_frames=cfg["resnet3d"]["num_frames"],
        fusion_dim=cfg["fusion_dim"],
    ).to(device)

    print(f"  Generating synthetic visual data...")
    videos, images, labels = generate_visual_auth_data(
        num_samples=400, num_frames=cfg["resnet3d"]["num_frames"]
    )
    dataset = TensorDataset(videos, images, labels)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)  # Small batch — 3D data is large

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for vid, img, lbl in loader:
            vid, img, lbl = vid.to(device), img.to(device), lbl.to(device)
            optimizer.zero_grad()
            out = model(image=img, video=vid)
            loss = criterion(out["logits"], lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            preds = out["logits"].argmax(dim=1)
            correct += (preds == lbl).sum().item()
            total += lbl.size(0)

        acc = correct / total
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | Loss: {total_loss / len(loader):.4f} | Acc: {acc:.3f}")
        if acc > best_acc:
            best_acc = acc

    save_model(model, os.path.join(config["paths"]["checkpoints"], "visual_auth.pt"))
    print(f"  ✅ Best accuracy: {best_acc:.3f}")
    return model


def train_stage_asr(config, device, epochs_override=None):
    """Stage 3: Train Conformer ASR with CTC loss."""
    print("\n" + "═" * 55)
    print("  Stage 3/7: Conformer ASR (CTC)")
    print("═" * 55)

    cfg = config["asr"]
    epochs = epochs_override or min(cfg["epochs"], 25)

    model = ConformerASR(
        input_dim=config["audio"]["n_mels"],
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_encoder_layers"],
        conv_kernel_size=cfg["conv_kernel_size"],
    ).to(device)

    print(f"  Generating synthetic ASR data...")
    mel_features, targets, target_lengths = generate_asr_data(
        num_samples=600, n_mels=config["audio"]["n_mels"],
        vocab_size=cfg["vocab_size"]
    )
    dataset = TensorDataset(mel_features, targets, target_lengths)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for mel, tgt, tgt_len in loader:
            mel = mel.to(device)
            optimizer.zero_grad()

            log_probs, _ = model(mel)  # (B, T, vocab)
            # CTC loss not supported on MPS — compute on CPU
            log_probs_cpu = log_probs.permute(1, 0, 2).cpu()  # (T, B, vocab)

            input_lengths = torch.full((mel.size(0),), log_probs_cpu.size(0), dtype=torch.long)
            loss = ctc_loss(log_probs_cpu, tgt, input_lengths, tgt_len)

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += loss.item()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | CTC Loss: {total_loss / max(len(loader), 1):.4f}")

    save_model(model, os.path.join(config["paths"]["checkpoints"], "asr.pt"))
    print(f"  ✅ ASR trained")
    return model


def train_stage_lip_reading(config, device, epochs_override=None):
    """Stage 4: Train lip reading model with CTC loss."""
    print("\n" + "═" * 55)
    print("  Stage 4/7: Lip Reading (3D-CNN + BiLSTM)")
    print("═" * 55)

    cfg = config["lip_reading"]
    epochs = epochs_override or min(cfg["epochs"], 20)

    model = LipReadingModel(
        num_phonemes=cfg["num_phonemes"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
    ).to(device)

    print(f"  Generating synthetic lip reading data...")
    videos, targets, target_lengths = generate_lip_reading_data(
        num_samples=400, num_phonemes=cfg["num_phonemes"]
    )
    dataset = TensorDataset(videos, targets, target_lengths)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for vid, tgt, tgt_len in loader:
            vid = vid.to(device)
            optimizer.zero_grad()

            log_probs, _ = model(vid)  # (B, T, phonemes)
            # CTC loss not supported on MPS — compute on CPU
            log_probs_cpu = log_probs.permute(1, 0, 2).cpu()  # (T, B, phonemes)

            input_lengths = torch.full((vid.size(0),), log_probs_cpu.size(0), dtype=torch.long)
            loss = ctc_loss(log_probs_cpu, tgt, input_lengths, tgt_len)

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += loss.item()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | CTC Loss: {total_loss / max(len(loader), 1):.4f}")

    save_model(model, os.path.join(config["paths"]["checkpoints"], "lip_reader.pt"))
    print(f"  ✅ Lip reader trained")
    return model


def train_stage_captioner(config, device, epochs_override=None):
    """Stage 5: Train image captioner."""
    print("\n" + "═" * 55)
    print("  Stage 5/7: Image Captioner (ViT + GRU)")
    print("═" * 55)

    cfg = config["captioning"]
    epochs = epochs_override or min(cfg["epochs"], 15)

    model = ImageCaptioner(
        vit_dim=cfg["vit_dim"],
        hidden_dim=cfg["hidden_dim"],
        vocab_size=cfg["vocab_size"],
        max_seq_length=cfg["max_seq_length"],
    ).to(device)

    print(f"  Generating synthetic captioning data...")
    images, captions = generate_captioning_data(
        num_samples=600, vocab_size=cfg["vocab_size"],
        max_len=cfg["max_seq_length"]
    )
    dataset = TensorDataset(images, captions)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for img, cap in loader:
            img, cap = img.to(device), cap.to(device)
            optimizer.zero_grad()

            # Teacher forcing: feed the caption as input
            logits, _ = model(img, cap[:, :-1])  # Input: all but last token
            # Target: all but first token
            target = cap[:, 1:logits.size(1) + 1].contiguous()
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | CE Loss: {total_loss / len(loader):.4f}")

    save_model(model, os.path.join(config["paths"]["checkpoints"], "captioner.pt"))
    print(f"  ✅ Captioner trained")
    return model


def train_stage_consistency(config, device, epochs_override=None):
    """Stage 6: Train cross-modal consistency verifier."""
    print("\n" + "═" * 55)
    print("  Stage 6/7: Cross-Modal Consistency Verifier")
    print("═" * 55)

    epochs = epochs_override or 20

    model = CrossModalConsistencyVerifier(
        asr_dim=config["asr"]["d_model"],
        lip_dim=config["lip_reading"]["d_model"],
        caption_dim=config["captioning"]["vit_dim"],
        audio_auth_dim=config["audio_auth"]["fusion_dim"],
        visual_auth_dim=config["visual_auth"]["fusion_dim"],
        dtw_weight=config["consistency"]["dtw_weight"],
        semantic_weight=config["consistency"]["semantic_weight"],
        contradiction_weight=config["consistency"]["contradiction_weight"],
    ).to(device)

    print(f"  Generating matched/mismatched cross-modal pairs...")
    data = generate_consistency_data(
        num_samples=600,
        asr_dim=config["asr"]["d_model"],
        lip_dim=config["lip_reading"]["d_model"],
        caption_dim=config["captioning"]["vit_dim"],
        auth_dim=config["audio_auth"]["fusion_dim"],
    )

    # Train the semantic similarity and contradiction modules
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    contrastive_loss_fn = nn.CosineEmbeddingLoss()
    contradiction_loss_fn = nn.CrossEntropyLoss()

    batch_size = 16
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        np.random.shuffle(data)

        for batch_start in range(0, len(data), batch_size):
            batch = data[batch_start:batch_start + batch_size]
            if len(batch) < 2:
                continue

            asr_g = torch.stack([d["asr_global"] for d in batch]).to(device)
            cap_f = torch.stack([d["caption_features"] for d in batch]).to(device)
            au_auth = torch.stack([d["audio_auth_emb"] for d in batch]).to(device)
            vi_auth = torch.stack([d["visual_auth_emb"] for d in batch]).to(device)
            labels = torch.tensor([d["label"] for d in batch], device=device)

            optimizer.zero_grad()

            # Semantic similarity loss
            sim, _ = model.semantic_sim(asr_g, cap_f)
            cos_target = torch.where(labels == 0, torch.ones_like(sim), -torch.ones_like(sim))
            loss_sem = contrastive_loss_fn(
                F.normalize(model.semantic_sim.audio_proj(asr_g), dim=-1),
                F.normalize(model.semantic_sim.visual_proj(cap_f), dim=-1),
                cos_target,
            )

            # Contradiction loss
            cont_logits, _ = model.contradiction_detector(asr_g, cap_f)
            # Label 0 → entailment (class 0), label 1 → contradiction (class 2)
            cont_targets = torch.where(labels == 0, torch.zeros_like(labels), 2 * torch.ones_like(labels))
            loss_cont = contradiction_loss_fn(cont_logits, cont_targets)

            # Auth consistency loss
            combined = torch.cat([au_auth, vi_auth], dim=-1)
            auth_pred = model.auth_comparator(combined).squeeze(-1)
            auth_target = (1 - labels).float()  # Matched = 1, mismatched = 0
            loss_auth = F.binary_cross_entropy(auth_pred, auth_target)

            loss = loss_sem + loss_cont + loss_auth
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        num_batches = max(len(data) // batch_size, 1)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | Loss: {total_loss / num_batches:.4f}")

    save_model(model, os.path.join(config["paths"]["checkpoints"], "consistency.pt"))
    print(f"  ✅ Consistency verifier trained")
    return model


def train_stage_risk_scorer(config, device, epochs_override=None):
    """Stage 7: Train risk scoring MLP with focal loss."""
    print("\n" + "═" * 55)
    print("  Stage 7/7: Risk Scoring MLP (Focal Loss)")
    print("═" * 55)

    cfg = config["fusion"]
    epochs = epochs_override or min(cfg["epochs"], 30)

    model = RiskScoringMLP(
        input_dim=cfg["input_dim"],
        hidden_dims=cfg["hidden_dims"],
        dropout=cfg["dropout"],
    ).to(device)

    print(f"  Generating risk scoring training data...")
    features, labels = generate_risk_scorer_data(
        num_samples=2000, input_dim=cfg["input_dim"]
    )
    dataset = TensorDataset(features, labels)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = FocalLoss(gamma=cfg["focal_loss_gamma"], alpha=cfg["focal_loss_alpha"])

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for feat, lbl in loader:
            feat, lbl = feat.to(device), lbl.to(device)
            optimizer.zero_grad()
            out = model(feat)
            loss = criterion(out["logits"], lbl)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (out["prediction"] == lbl).sum().item()
            total += lbl.size(0)

        acc = correct / total
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | Loss: {total_loss / len(loader):.4f} | Acc: {acc:.3f}")
        if acc > best_acc:
            best_acc = acc

    save_model(model, os.path.join(config["paths"]["checkpoints"], "risk_scorer.pt"))
    print(f"  ✅ Best accuracy: {best_acc:.3f}")
    return model


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CMIS Quick Train — No external datasets needed"
    )
    parser.add_argument("--config", default="config.yaml", help="Config file")
    parser.add_argument("--stage", default="all",
                        choices=["all", "audio_auth", "visual_auth", "asr",
                                 "lip_reading", "captioner", "consistency", "risk_scorer"],
                        help="Train a specific stage or all")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs (use small value for testing)")
    parser.add_argument("--device", default="auto", help="Device: auto/cpu/cuda/mps")
    args = parser.parse_args()

    # Load config
    config_path = args.config
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Resolve device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(config["paths"]["checkpoints"], exist_ok=True)

    print("═" * 55)
    print("  CMIS — Quick Train (Synthetic Data)")
    print("═" * 55)
    print(f"  Device: {device}")
    print(f"  Stage:  {args.stage}")
    if args.epochs:
        print(f"  Epochs override: {args.epochs}")
    print()

    stages = {
        "audio_auth":  lambda: train_stage_audio_auth(config, device, args.epochs),
        "visual_auth": lambda: train_stage_visual_auth(config, device, args.epochs),
        "asr":         lambda: train_stage_asr(config, device, args.epochs),
        "lip_reading": lambda: train_stage_lip_reading(config, device, args.epochs),
        "captioner":   lambda: train_stage_captioner(config, device, args.epochs),
        "consistency": lambda: train_stage_consistency(config, device, args.epochs),
        "risk_scorer": lambda: train_stage_risk_scorer(config, device, args.epochs),
    }

    if args.stage == "all":
        for name, train_fn in stages.items():
            train_fn()
    else:
        stages[args.stage]()

    print("\n" + "═" * 55)
    print("  ✅ Training complete!")
    print(f"  📁 Checkpoints saved to: {config['paths']['checkpoints']}/")
    print()
    print("  Next steps:")
    print("    python pipeline.py --audio test.wav --image test.jpg")
    print("    python demo.py")
    print("═" * 55)


if __name__ == "__main__":
    main()
