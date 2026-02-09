#!/usr/bin/env python3
"""
CMIS — Real Data Training Pipeline
====================================
Trains all 7 CMIS components using downloaded real datasets for audio
stages, and synthetic data for visual stages (no free video datasets).

Real Data Used (7.4 GB downloaded):
  • LibriSpeech dev-clean (2,703 utterances, 40 speakers) → ASR + bonafide
  • LJSpeech (13,100 utterances, 1 speaker) → bonafide audio baseline
  • SpeechCommands (105,829 utterances, 2000+ speakers) → diverse bonafide
  • Spoof audio: Generated from bonafide via simulated TTS/vocoder artifacts

Synthetic Data Used (stages without real datasets):
  • Visual auth, Lip reading, Image captioning
  • Consistency verifier, Risk scorer

Usage:
    cd CMIS
    python scripts/train_real.py                    # Train all 7 stages
    python scripts/train_real.py --stage asr        # Train one stage
    python scripts/train_real.py --stage audio_auth # Train one stage
    python scripts/train_real.py --fast             # Quick test (~10 min)
    python scripts/train_real.py --epochs 5         # Override epochs
"""

import os
import sys
import math
import yaml
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio
import torchaudio.transforms as T_audio
import numpy as np
from torch.utils.data import Dataset, DataLoader

# ── Path Setup ──────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

from models.audio_auth import AudioAuthenticityDetector
from models.asr import ConformerASR

# Import synthetic-data trainers for stages 3-7 (no real data for visual)
from quick_train import (
    train_stage_visual_auth,
    train_stage_lip_reading,
    train_stage_captioner,
    train_stage_consistency,
    train_stage_risk_scorer,
)


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s"


def save_checkpoint(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"  💾 Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# Stage 1: ASR — Real LibriSpeech Audio + Transcripts
# ═══════════════════════════════════════════════════════════════

class LibriSpeechASRDataset(Dataset):
    """LibriSpeech wrapper for CTC-based ASR training.

    Loads real audio, extracts log-mel spectrograms, converts
    transcripts to character indices matching ConformerASR.VOCAB.
    """

    def __init__(self, root, url='dev-clean', max_duration=3.0,
                 n_mels=80, hop_length=160, max_samples=None, augment=True):
        self.dataset = torchaudio.datasets.LIBRISPEECH(root, url)
        self.max_audio_samples = int(max_duration * 16000)
        self.augment = augment

        self.mel_transform = T_audio.MelSpectrogram(
            sample_rate=16000, n_fft=512, hop_length=hop_length,
            n_mels=n_mels, win_length=400,
        )
        # SpecAugment for regularisation
        self.freq_mask = T_audio.FrequencyMasking(freq_mask_param=15)
        self.time_mask = T_audio.TimeMasking(time_mask_param=35)

        # Build char→index from model VOCAB:
        #   [' ','a'..'z',"'",'<blank>','<unk>']  → indices 0..29
        # CTC blank = index 28 ('<blank>')
        self.char2idx = {}
        for i, c in enumerate(ConformerASR.VOCAB):
            if c not in ('<blank>', '<unk>'):
                self.char2idx[c] = i

        # Optionally subsample
        total = len(self.dataset)
        self.indices = list(range(total))
        if max_samples and max_samples < total:
            random.shuffle(self.indices)
            self.indices = self.indices[:max_samples]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        waveform, sr, transcript, _, _, _ = self.dataset[real_idx]

        # Resample to 16kHz if needed
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Truncate to max duration
        if waveform.shape[1] > self.max_audio_samples:
            waveform = waveform[:, :self.max_audio_samples]

        # Log-Mel spectrogram: (1, n_mels, T_frames)
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-9)

        # SpecAugment (training only)
        if self.augment:
            mel = self.freq_mask(mel)
            mel = self.time_mask(mel)

        # → (T_frames, n_mels) for Conformer input
        mel = mel.squeeze(0).transpose(0, 1)

        # Transcript → character indices
        text = transcript.lower()
        target = [self.char2idx[c] for c in text if c in self.char2idx]
        if len(target) == 0:
            target = [0]  # fallback to space
        target = torch.tensor(target, dtype=torch.long)

        return mel, target


def asr_collate_fn(batch):
    """Pad variable-length ASR samples for batching."""
    mels, targets = zip(*batch)

    mel_lengths = torch.tensor([m.shape[0] for m in mels], dtype=torch.long)
    target_lengths = torch.tensor([t.shape[0] for t in targets], dtype=torch.long)

    max_mel = mel_lengths.max().item()
    max_tgt = max(target_lengths.max().item(), 1)
    n_mels = mels[0].shape[1]
    B = len(mels)

    padded_mels = torch.zeros(B, max_mel, n_mels)
    padded_tgts = torch.zeros(B, max_tgt, dtype=torch.long)

    for i in range(B):
        padded_mels[i, :mels[i].shape[0]] = mels[i]
        padded_tgts[i, :targets[i].shape[0]] = targets[i]

    return padded_mels, padded_tgts, mel_lengths, target_lengths


def train_stage_asr_real(config, device, data_root,
                          max_samples=1500, epochs=15, batch_size=12):
    """Stage 1: Train Conformer ASR on real LibriSpeech with CTC loss."""
    print("\n" + "═" * 60)
    print("  Stage 1/7: Conformer ASR — Real LibriSpeech Data")
    print("═" * 60)

    cfg = config["asr"]
    t0 = time.time()

    # Model — use config vocab_size for consistency
    model = ConformerASR(
        input_dim=config["audio"]["n_mels"],
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_encoder_layers"],
        conv_kernel_size=cfg["conv_kernel_size"],
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {params:,} parameters")

    # Dataset
    print(f"  Loading LibriSpeech dev-clean...")
    train_ds = LibriSpeechASRDataset(
        root=data_root, url='dev-clean',
        max_duration=3.0,
        n_mels=config["audio"]["n_mels"],
        hop_length=config["audio"]["hop_length"],
        max_samples=max_samples, augment=True,
    )
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=asr_collate_fn, num_workers=0, drop_last=True,
    )
    print(f"  Samples: {len(train_ds)} | Batches/epoch: {len(loader)}")

    # Optimiser with OneCycleLR warmup
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["learning_rate"],
        steps_per_epoch=len(loader), epochs=epochs,
    )
    # CTC blank = index 28 (matches ConformerASR.VOCAB '<blank>' position)
    blank_idx = len(ConformerASR.VOCAB) - 2  # = 28
    # NOTE: CTC loss not implemented on MPS — always compute on CPU
    ctc_loss_fn = nn.CTCLoss(blank=blank_idx, zero_infinity=True)

    print(f"  Training {epochs} epochs on {device} (CTC blank={blank_idx})...\n")

    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        total_loss, num_batches = 0, 0

        for mel, tgt, mel_len, tgt_len in loader:
            mel = mel.to(device)
            tgt = tgt  # keep on CPU for CTC
            mel_len = mel_len
            tgt_len = tgt_len

            # Forward with padding mask (on GPU)
            log_probs, _ = model(mel, mel_len.to(device))
            T_out = log_probs.shape[1]
            input_lengths = torch.clamp(mel_len, max=T_out)

            # CTC requires input_length >= target_length; skip invalid
            valid = input_lengths >= tgt_len
            if valid.sum() < 2:
                continue
            if not valid.all():
                log_probs = log_probs[valid]
                tgt = tgt[valid]
                input_lengths = input_lengths[valid]
                tgt_len = tgt_len[valid]

            optimizer.zero_grad()
            # Move to CPU for CTC loss (not supported on MPS)
            log_probs_ctc = log_probs.permute(1, 0, 2).cpu()  # (T, B, V)
            loss = ctc_loss_fn(log_probs_ctc, tgt, input_lengths, tgt_len)

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss

        elapsed = fmt_time(time.time() - t0)
        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:2d}/{epochs} | CTC: {avg_loss:.4f} | "
              f"LR: {lr:.6f} | {elapsed}")

        # Decode sample predictions every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                for mel_b, tgt_b, ml_b, tl_b in loader:
                    mel_b = mel_b[:3].to(device)
                    tgt_b = tgt_b[:3]
                    tl_b = tl_b[:3]
                    log_probs_b, _ = model(mel_b)
                    decoded = model.decode_greedy(log_probs_b)
                    print(f"  ── Sample Predictions ──")
                    for j in range(min(3, len(decoded))):
                        gt = tgt_b[j, :tl_b[j]].tolist()
                        gt_text = ''.join(
                            ConformerASR.VOCAB[k] for k in gt
                            if k < len(ConformerASR.VOCAB)
                        )
                        print(f"    GT:   '{gt_text[:60]}'")
                        print(f"    Pred: '{decoded[j][:60]}'")
                    break
            model.train()

    save_checkpoint(model, os.path.join(config["paths"]["checkpoints"], "asr.pt"))
    total_time = fmt_time(time.time() - t0)
    print(f"\n  ✅ ASR trained | Best CTC: {best_loss:.4f} | {total_time}")
    return model


# ═══════════════════════════════════════════════════════════════
# Stage 2: Audio Auth — Real Bonafide + Simulated Spoof
# ═══════════════════════════════════════════════════════════════

def create_spoof_waveform(waveform, sr=16000):
    """Transform bonafide audio to simulate TTS/vocoder artifacts.

    Five attack types that mimic real spoofing artefacts:
      lowpass   — vocoder bandwidth limitation (missing high freqs)
      quantize  — codec/bit-depth artefacts
      smooth    — neural vocoder over-smoothing
      buzz      — periodic vocoder harmonics
      combined  — multiple stacked artefacts
    """
    attack = random.choice(['lowpass', 'quantize', 'smooth', 'buzz', 'combined'])

    if attack == 'lowpass':
        cutoff = random.uniform(2000, 4500)
        waveform = torchaudio.functional.lowpass_biquad(waveform, sr, cutoff)

    elif attack == 'quantize':
        levels = random.choice([16, 32, 64, 128])
        waveform = torch.round(waveform * levels) / levels

    elif attack == 'smooth':
        k = random.choice([5, 9, 15, 21])
        w = waveform.unsqueeze(0)  # (1, 1, T) for avg_pool1d
        w = F.avg_pool1d(w, k, stride=1, padding=k // 2)
        waveform = w.squeeze(0)    # back to (1, T)

    elif attack == 'buzz':
        T_len = waveform.shape[-1]
        t = torch.linspace(0, T_len / sr, T_len)
        freq = random.uniform(60, 250)
        amp = random.uniform(0.02, 0.08)
        buzz = torch.sin(2 * math.pi * freq * t) * amp
        waveform = waveform + buzz.unsqueeze(0)

    elif attack == 'combined':
        cutoff = random.uniform(2500, 4500)
        waveform = torchaudio.functional.lowpass_biquad(waveform, sr, cutoff)
        k = random.choice([3, 5, 7])
        w = waveform.unsqueeze(0)
        w = F.avg_pool1d(w, k, stride=1, padding=k // 2)
        waveform = w.squeeze(0)
        if random.random() > 0.5:
            levels = random.choice([32, 64])
            waveform = torch.round(waveform * levels) / levels

    return waveform


class RealAudioAuthDataset(Dataset):
    """Real bonafide + simulated spoof audio for authenticity detection.

    Loads bonafide speech from LibriSpeech, LJSpeech, and SpeechCommands.
    Generates spoof versions by applying TTS/vocoder artefact simulations.

    Returns (log_mel, raw_waveform, label) with fixed-size tensors.
    """

    def __init__(self, data_root, fixed_duration=2.5, n_mels=80,
                 hop_length=160, max_per_source=500):
        self.fixed_samples = int(fixed_duration * 16000)
        self.mel_transform = T_audio.MelSpectrogram(
            sample_rate=16000, n_fft=512, hop_length=hop_length,
            n_mels=n_mels, win_length=400,
        )

        self.audio_items = []  # List of (source_key, dataset_index)
        self._datasets = {}

        sources = [
            ('LibriSpeech',  lambda: torchaudio.datasets.LIBRISPEECH(data_root, 'dev-clean')),
            ('LJSpeech',     lambda: torchaudio.datasets.LJSPEECH(data_root)),
            ('SpeechCmds',   lambda: torchaudio.datasets.SPEECHCOMMANDS(data_root)),
        ]

        for name, loader_fn in sources:
            try:
                ds = loader_fn()
                n = min(len(ds), max_per_source)
                indices = random.sample(range(len(ds)), n)
                key = name.lower().replace(' ', '')
                self._datasets[key] = ds
                for i in indices:
                    self.audio_items.append((key, i))
                print(f"    {name:12s}: {n:5d} bonafide samples")
            except Exception as e:
                print(f"    {name:12s}: skipped ({e})")

        self.num_bonafide = len(self.audio_items)
        random.shuffle(self.audio_items)
        print(f"    {'Total':12s}: {self.num_bonafide} bonafide + "
              f"{self.num_bonafide} spoof = {2 * self.num_bonafide}")

    def _load_waveform(self, source, index):
        """Load & normalise waveform from any source to 16kHz mono."""
        ds = self._datasets[source]
        item = ds[index]
        waveform, sr = item[0], item[1]

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)

        # Fix to exact duration (random crop or zero-pad)
        if waveform.shape[1] > self.fixed_samples:
            start = random.randint(0, waveform.shape[1] - self.fixed_samples)
            waveform = waveform[:, start:start + self.fixed_samples]
        elif waveform.shape[1] < self.fixed_samples:
            waveform = F.pad(waveform, (0, self.fixed_samples - waveform.shape[1]))

        # Peak normalise
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak
        return waveform

    def __len__(self):
        return 2 * self.num_bonafide

    def __getitem__(self, idx):
        is_spoof = idx >= self.num_bonafide
        bonafide_idx = idx % self.num_bonafide

        source, real_idx = self.audio_items[bonafide_idx]
        waveform = self._load_waveform(source, real_idx)  # (1, T)

        if is_spoof:
            waveform = create_spoof_waveform(waveform)

        # Log-Mel for LCNN: (1, n_mels, T_spec)
        log_mel = torch.log(self.mel_transform(waveform) + 1e-9)

        # Raw waveform for SincNet: (1, T)
        raw = waveform

        label = 1 if is_spoof else 0
        return log_mel, raw, torch.tensor(label, dtype=torch.long)


def train_stage_audio_auth_real(config, device, data_root,
                                 max_per_source=500, epochs=20,
                                 batch_size=16):
    """Stage 2: Train audio deepfake detector on real bonafide + simulated spoof."""
    print("\n" + "═" * 60)
    print("  Stage 2/7: Audio Auth — Real Bonafide + Simulated Spoof")
    print("═" * 60)

    cfg = config["audio_auth"]
    t0 = time.time()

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

    params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {params:,} parameters")

    # Dataset
    print(f"  Loading real audio from 3 sources...")
    dataset = RealAudioAuthDataset(
        data_root=data_root,
        fixed_duration=2.5,
        n_mels=config["audio"]["n_mels"],
        hop_length=config["audio"]["hop_length"],
        max_per_source=max_per_source,
    )

    # 90/10 train/val split
    total = len(dataset)
    val_size = max(int(total * 0.1), 4)
    train_size = total - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=0)

    print(f"  Train: {train_size} | Val: {val_size} | "
          f"Batches/epoch: {len(train_loader)}")

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg.get("weight_decay", 1e-4))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 2.0]).to(device)
    )

    print(f"  Training {epochs} epochs on {device}...\n")

    best_val_acc = 0.0
    for epoch in range(epochs):
        # ── Train ──
        model.train()
        total_loss, correct, total = 0, 0, 0

        for mel, raw, lbl in train_loader:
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
        train_acc = correct / max(total, 1)

        # ── Validate ──
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for mel, raw, lbl in val_loader:
                mel, raw, lbl = mel.to(device), raw.to(device), lbl.to(device)
                out = model(mel, raw)
                preds = out["logits"].argmax(dim=1)
                val_correct += (preds == lbl).sum().item()
                val_total += lbl.size(0)
        val_acc = val_correct / max(val_total, 1)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        elapsed = fmt_time(time.time() - t0)
        print(f"  Epoch {epoch+1:2d}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | "
              f"Train: {train_acc:.3f} | Val: {val_acc:.3f} | {elapsed}")

    save_checkpoint(model, os.path.join(config["paths"]["checkpoints"], "audio_auth.pt"))
    total_time = fmt_time(time.time() - t0)
    print(f"\n  ✅ Audio Auth trained | Best Val Acc: {best_val_acc:.3f} | {total_time}")
    return model


# ═══════════════════════════════════════════════════════════════
# Main Orchestrator
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CMIS — Real Data Training Pipeline"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--stage", default="all",
                        choices=["all", "asr", "audio_auth", "visual_auth",
                                 "lip_reading", "captioner", "consistency",
                                 "risk_scorer"])
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs for all stages")
    parser.add_argument("--device", default="auto",
                        help="auto | cpu | cuda | mps")
    parser.add_argument("--fast", action="store_true",
                        help="Quick test with fewer samples + epochs (~10 min)")
    args = parser.parse_args()

    # ── Config ──
    config_path = args.config
    if not os.path.exists(config_path):
        config_path = os.path.join(PROJECT_DIR, "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # ── Device ──
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # ── Seed ──
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    # Resolve paths relative to the project directory (not CWD)
    for key in ("checkpoints", "data_root", "processed_data", "reports", "samples"):
        if key in config["paths"] and not os.path.isabs(config["paths"][key]):
            config["paths"][key] = os.path.join(PROJECT_DIR, config["paths"][key])

    os.makedirs(config["paths"]["checkpoints"], exist_ok=True)
    data_root = config["paths"]["data_root"]

    # ── Hyperparams (normal vs fast) ──
    if args.fast:
        asr_samples, asr_epochs, asr_batch = 400, 5, 16
        auth_per_src, auth_epochs, auth_batch = 150, 5, 16
        synth_epochs = 5
    else:
        asr_samples, asr_epochs, asr_batch = 1500, 15, 12
        auth_per_src, auth_epochs, auth_batch = 500, 20, 16
        synth_epochs = None  # use defaults from quick_train

    # Manual epoch override
    if args.epochs:
        asr_epochs = args.epochs
        auth_epochs = args.epochs
        synth_epochs = args.epochs

    # ── Banner ──
    print("═" * 60)
    print("  CMIS — Real Data Training Pipeline")
    print("═" * 60)
    print(f"  Device:     {device}")
    print(f"  Stage:      {args.stage}")
    print(f"  Data root:  {os.path.abspath(data_root)}")
    print(f"  Fast mode:  {'YES ⚡' if args.fast else 'No (full training)'}")
    if args.epochs:
        print(f"  Epochs:     {args.epochs} (override)")
    print()

    t_start = time.time()

    # ── Stage Routing ──
    if args.stage == "all":
        stages = ["asr", "audio_auth", "visual_auth", "lip_reading",
                  "captioner", "consistency", "risk_scorer"]
    else:
        stages = [args.stage]

    for stage in stages:
        if stage == "asr":
            train_stage_asr_real(
                config, device, data_root,
                max_samples=asr_samples, epochs=asr_epochs,
                batch_size=asr_batch,
            )
        elif stage == "audio_auth":
            train_stage_audio_auth_real(
                config, device, data_root,
                max_per_source=auth_per_src, epochs=auth_epochs,
                batch_size=auth_batch,
            )
        elif stage == "visual_auth":
            train_stage_visual_auth(config, device, synth_epochs)
        elif stage == "lip_reading":
            train_stage_lip_reading(config, device, synth_epochs)
        elif stage == "captioner":
            train_stage_captioner(config, device, synth_epochs)
        elif stage == "consistency":
            train_stage_consistency(config, device, synth_epochs)
        elif stage == "risk_scorer":
            train_stage_risk_scorer(config, device, synth_epochs)

    total_time = fmt_time(time.time() - t_start)

    print("\n" + "═" * 60)
    print(f"  ✅ All training complete! Total: {total_time}")
    print(f"  📁 Checkpoints: {os.path.abspath(config['paths']['checkpoints'])}/")
    print()
    # List saved checkpoints
    ckpt_dir = config["paths"]["checkpoints"]
    if os.path.exists(ckpt_dir):
        files = sorted(os.listdir(ckpt_dir))
        for f in files:
            size = os.path.getsize(os.path.join(ckpt_dir, f))
            print(f"    {f:25s} {size/1024/1024:.1f} MB")
    print()
    print("  Next steps:")
    print("    python demo_live.py                              # Test predictions")
    print("    python pipeline.py --audio <wav> --image <jpg>   # Full pipeline")
    print("═" * 60)


if __name__ == "__main__":
    main()
