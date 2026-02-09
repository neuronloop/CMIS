"""
CMIS — Prepare Test Samples for Web UI
=========================================
Copies real bonafide audio from all 3 datasets into samples/,
then generates simulated spoof versions so you can compare
REAL vs FAKE in the web UI side-by-side.

Run once:
    python scripts/prepare_test_samples.py

Then open http://localhost:7860 and drag-drop files from samples/
"""

import os
import sys
import shutil
import random
import glob
import math

import torch
import torchaudio
import torchaudio.functional as AF
import torch.nn.functional as F

CMIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(CMIS_ROOT)

SAMPLES_DIR = os.path.join(CMIS_ROOT, "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)

random.seed(42)


# ── Spoof generators (same as training) ──

def create_spoof_lowpass(waveform, sr=16000):
    """Vocoder bandwidth limitation."""
    return torchaudio.functional.lowpass_biquad(waveform, sr, 3000)


def create_spoof_quantize(waveform):
    """Codec bit-depth artifact."""
    levels = 32
    return torch.round(waveform * levels) / levels


def create_spoof_smooth(waveform):
    """Neural vocoder over-smoothing."""
    w = waveform.unsqueeze(0)
    w = F.avg_pool1d(w, 15, stride=1, padding=7)
    return w.squeeze(0)


def create_spoof_buzz(waveform, sr=16000):
    """Periodic harmonic artifact."""
    T_len = waveform.shape[-1]
    t = torch.linspace(0, T_len / sr, T_len)
    buzz = torch.sin(2 * math.pi * 120 * t) * 0.06
    return waveform + buzz.unsqueeze(0)


def create_spoof_combined(waveform, sr=16000):
    """Multiple stacked artifacts (realistic attack chain)."""
    waveform = torchaudio.functional.lowpass_biquad(waveform, sr, 3500)
    w = waveform.unsqueeze(0)
    w = F.avg_pool1d(w, 7, stride=1, padding=3)
    waveform = w.squeeze(0)
    waveform = torch.round(waveform * 64) / 64
    return waveform


SPOOF_ATTACKS = {
    "lowpass": create_spoof_lowpass,
    "quantize": create_spoof_quantize,
    "smooth": create_spoof_smooth,
    "buzz": create_spoof_buzz,
    "combined": create_spoof_combined,
}


def load_and_normalise(path, target_sr=16000, max_dur=5.0):
    """Load audio, mono, resample, truncate, normalise."""
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    max_samples = int(max_dur * target_sr)
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform


def save_wav(waveform, path, sr=16000):
    """Save as 16-bit WAV."""
    torchaudio.save(path, waveform, sr)


def main():
    print("=" * 60)
    print("  Preparing test samples for CMIS Web UI")
    print("=" * 60)

    # ── 1. Copy real bonafide samples ──
    sources = [
        ("LibriSpeech", glob.glob("data/raw/LibriSpeech/dev-clean/*/*/*.flac")),
        ("LJSpeech", glob.glob("data/raw/LJSpeech-1.1/wavs/*.wav")),
        ("SpeechCommands", glob.glob("data/raw/SpeechCommands/speech_commands_v0.02/*/*.wav")),
    ]

    bonafide_files = []

    for name, files in sources:
        if not files:
            print(f"  ⚠ {name}: no files found, skipping")
            continue
        # Pick 2 random samples from each source
        picked = random.sample(files, min(2, len(files)))
        for i, src in enumerate(picked, 1):
            ext = os.path.splitext(src)[1]
            dst_name = f"REAL_{name}_{i}{ext}"
            dst_path = os.path.join(SAMPLES_DIR, dst_name)
            shutil.copy2(src, dst_path)
            bonafide_files.append((dst_path, name))
            wf, sr = torchaudio.load(src)
            dur = wf.shape[-1] / sr
            print(f"  ✓ {dst_name}  ({dur:.1f}s)")

    # ── 2. Generate spoof versions from bonafide ──
    print()
    print("  Generating spoof (fake) versions …")
    for src_path, src_name in bonafide_files[:3]:  # 3 spoofs from first 3 bonafide
        waveform = load_and_normalise(src_path)
        for attack_name, attack_fn in list(SPOOF_ATTACKS.items())[:1]:
            # Generate one spoof variant per bonafide
            pass

    # Actually, generate all 5 attack types from one good bonafide sample
    if bonafide_files:
        base_path = bonafide_files[0][0]
        waveform = load_and_normalise(base_path)
        for attack_name, attack_fn in SPOOF_ATTACKS.items():
            if attack_name in ("lowpass", "buzz"):
                spoofed = attack_fn(waveform, sr=16000)
            else:
                spoofed = attack_fn(waveform)
            dst = os.path.join(SAMPLES_DIR, f"FAKE_{attack_name}.wav")
            save_wav(spoofed, dst)
            print(f"  ✓ FAKE_{attack_name}.wav  (spoofed from {os.path.basename(base_path)})")

    # ── 3. Also generate one clean WAV version for easy upload ──
    if bonafide_files:
        waveform = load_and_normalise(bonafide_files[0][0])
        save_wav(waveform, os.path.join(SAMPLES_DIR, "REAL_clean_reference.wav"))
        print(f"  ✓ REAL_clean_reference.wav  (normalised bonafide)")

    # ── Summary ──
    all_samples = sorted(os.listdir(SAMPLES_DIR))
    print()
    print("=" * 60)
    print(f"  {len(all_samples)} test samples ready in samples/")
    print("=" * 60)
    print()
    print("  HOW TO TEST:")
    print("  1. Start the web UI:  python web_ui.py")
    print("  2. Open http://localhost:7860")
    print("  3. Drag-drop files from samples/ into the Audio upload")
    print()
    print("  TEST PLAN:")
    print("  ┌─────────────────────────────┬──────────────┬──────────────────┐")
    print("  │ File                        │ Expected     │ What to check    │")
    print("  ├─────────────────────────────┼──────────────┼──────────────────┤")
    for f in all_samples:
        if f.startswith("REAL"):
            print(f"  │ {f:27s} │ LOW RISK     │ Spoof score ~0   │")
        elif f.startswith("FAKE"):
            print(f"  │ {f:27s} │ HIGHER RISK  │ Spoof score ↑    │")
    print("  └─────────────────────────────┴──────────────┴──────────────────┘")
    print()
    print("  Compare REAL vs FAKE files — the spoof score and risk should")
    print("  be noticeably higher for FAKE files!")


if __name__ == "__main__":
    main()
