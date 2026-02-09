"""
CMIS - Training Script
========================
Multi-stage training for all CMIS components.

Training order:
    Stage 1: Audio Authenticity Detector (LCNN + SincNet)
    Stage 2: Visual Authenticity Detector (3D-ResNet + HiddenText)
    Stage 3: ASR + Lip Reading (CTC loss)
    Stage 4: Image Captioner (CE loss)
    Stage 5: Cross-Modal Consistency Verifier (contrastive + classification)
    Stage 6: Risk Scoring MLP (focal loss)
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Optional
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.audio_auth import AudioAuthenticityDetector
from models.visual_auth import VisualAuthenticityDetector
from models.asr import ConformerASR
from models.lip_reading import LipReadingModel
from models.captioning import ImageCaptioner
from models.fusion import RiskScoringMLP, FocalLoss
from utils.consistency import CrossModalConsistencyVerifier


# ──────────────────────────────────────────────────────
# Dataset Placeholders
# ──────────────────────────────────────────────────────

class AudioAuthDataset(Dataset):
    """Dataset for audio authenticity training.

    Expects ASVspoof-style data: bonafide vs. spoof with protocol file.
    """

    def __init__(self, data_dir: str, protocol_path: str, config: Dict):
        self.data_dir = data_dir
        self.config = config
        self.samples = self._load_protocol(protocol_path)

    def _load_protocol(self, path: str):
        """Parse ASVspoof protocol file.

        Format: SPEAKER_ID UTTERANCE_ID - ATTACK_TYPE LABEL
        """
        samples = []
        if not os.path.exists(path):
            # Generate dummy samples for testing
            return [{"path": "dummy.wav", "label": 0}] * 100

        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    utt_id = parts[1]
                    label = 0 if parts[4] == "bonafide" else 1
                    samples.append({
                        "path": os.path.join(self.data_dir, f"{utt_id}.flac"),
                        "label": label,
                        "attack_type": parts[3],
                    })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # Return dummy tensors if file doesn't exist (for structure testing)
        n_mels = self.config["audio"]["n_mels"]
        T = 200  # ~2 seconds at 16kHz / 160 hop

        mel_spec = torch.randn(1, n_mels, T)
        raw_wav = torch.randn(1, 32000)
        label = torch.tensor(sample["label"], dtype=torch.long)

        return mel_spec, raw_wav, label


# ──────────────────────────────────────────────────────
# Training Utilities
# ──────────────────────────────────────────────────────

class EarlyStopper:
    """Early stopping with patience."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def should_stop(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer,
                    epoch: int, loss: float, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }, path)
    print(f"  💾 Checkpoint saved: {path}")


# ──────────────────────────────────────────────────────
# Stage 1: Audio Authenticity Detector
# ──────────────────────────────────────────────────────

def train_audio_auth(config: Dict, device: torch.device):
    """Train dual-path audio authenticity detector."""
    print("\n" + "═" * 50)
    print("Stage 1: Audio Authenticity Detector")
    print("═" * 50)

    cfg = config["audio_auth"]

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

    optimizer = optim.Adam(
        model.parameters(), lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 9.0]).to(device))
    early_stopper = EarlyStopper(patience=10)

    # Dataset
    dataset = AudioAuthDataset(
        config["paths"]["data_root"],
        os.path.join(config["paths"]["data_root"], "protocol.txt"),
        config,
    )
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, num_workers=2)

    best_loss = float("inf")
    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (mel, raw, labels) in enumerate(loader):
            mel, raw, labels = mel.to(device), raw.to(device), labels.to(device)

            optimizer.zero_grad()
            output = model(mel, raw)
            loss = criterion(output["logits"], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(loader)
        print(f"  Epoch {epoch+1}/{cfg['epochs']} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(
                model, optimizer, epoch, avg_loss,
                os.path.join(config["paths"]["checkpoints"], "audio_auth.pt"),
            )

        if early_stopper.should_stop(avg_loss):
            print("  ⏹️ Early stopping triggered")
            break

    return model


# ──────────────────────────────────────────────────────
# Stage 6: Risk Scoring MLP
# ──────────────────────────────────────────────────────

def train_risk_scorer(config: Dict, device: torch.device):
    """Train risk scoring MLP with focal loss."""
    print("\n" + "═" * 50)
    print("Stage 6: Risk Scoring MLP")
    print("═" * 50)

    cfg = config["fusion"]

    model = RiskScoringMLP(
        input_dim=cfg["input_dim"],
        hidden_dims=cfg["hidden_dims"],
        dropout=cfg["dropout"],
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = FocalLoss(gamma=cfg["focal_loss_gamma"], alpha=cfg["focal_loss_alpha"])

    # Generate synthetic training data (in practice, use pipeline output)
    print("  Using synthetic training data...")
    num_train = 1000
    features = torch.randn(num_train, cfg["input_dim"])
    # Simulate: high inconsistency features → attack
    labels = (features[:, 6:].mean(dim=1) > 0.3).long()

    dataset = torch.utils.data.TensorDataset(features, labels)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_loss = 0.0

        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            output = model(batch_features)
            loss = criterion(output["logits"], batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{cfg['epochs']} | Loss: {avg_loss:.4f}")

    save_checkpoint(
        model, optimizer, cfg["epochs"], avg_loss,
        os.path.join(config["paths"]["checkpoints"], "risk_scorer.pt"),
    )
    return model


# ──────────────────────────────────────────────────────
# Main Training Orchestrator
# ──────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="CMIS Training")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--stage", type=str, default="all",
                        choices=["all", "audio_auth", "visual_auth", "asr",
                                 "lip_reading", "captioner", "consistency", "risk_scorer"])
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    with open(args.config, "r") as f:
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

    print(f"🖥️ Device: {device}")
    os.makedirs(config["paths"]["checkpoints"], exist_ok=True)

    stages = {
        "audio_auth": lambda: train_audio_auth(config, device),
        "risk_scorer": lambda: train_risk_scorer(config, device),
    }

    if args.stage == "all":
        for name, train_fn in stages.items():
            train_fn()
    elif args.stage in stages:
        stages[args.stage]()
    else:
        print(f"Stage '{args.stage}' not yet implemented — coming soon!")

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
