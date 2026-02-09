"""
CMIS - Dataset Download & Preparation Helper
================================================
Downloads publicly available datasets for training CMIS models.

Datasets:
    1. ASVspoof 2019 LA — Audio spoofing (requires registration)
    2. LibriSpeech — Clean speech for ASR training
    3. FakeAVCeleb — Audio-visual deepfakes (requires request)
    4. MS-COCO Captions — Image captioning

Usage:
    python scripts/download_data.py --dataset all
    python scripts/download_data.py --dataset librispeech
    python scripts/download_data.py --dataset asvspoof --help-only
"""

import os
import sys
import argparse
import subprocess
import urllib.request
import tarfile
import zipfile
from pathlib import Path


DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def download_file(url: str, dest: str, desc: str = ""):
    """Download a file with progress bar."""
    if os.path.exists(dest):
        print(f"  ✓ Already exists: {dest}")
        return dest

    print(f"  ⬇️  Downloading {desc or url}...")
    try:
        urllib.request.urlretrieve(url, dest, _progress_hook)
        print()  # Newline after progress
        return dest
    except Exception as e:
        print(f"\n  ❌ Download failed: {e}")
        return None


def _progress_hook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        print(f"\r  [{pct:5.1f}%] {mb:.1f}/{total_mb:.1f} MB", end="", flush=True)


# ──────────────────────────────────────────────────────
# LibriSpeech (Free, no registration)
# ──────────────────────────────────────────────────────

def setup_librispeech(subset: str = "train-clean-100"):
    """Download LibriSpeech subset.

    Subsets:
        train-clean-100  — 100 hours (28 GB) ← recommended for hackathon
        train-clean-360  — 360 hours (75 GB)
        dev-clean        — ~5 hours (development)
        test-clean       — ~5 hours (testing)
    """
    print("\n📦 LibriSpeech Setup")
    print("─" * 40)

    dest_dir = ensure_dir(os.path.join(DATA_ROOT, "librispeech"))
    url = f"https://www.openslr.org/resources/12/{subset}.tar.gz"
    tar_path = os.path.join(dest_dir, f"{subset}.tar.gz")

    result = download_file(url, tar_path, f"LibriSpeech {subset}")
    if result and not os.path.exists(os.path.join(dest_dir, "LibriSpeech", subset)):
        print(f"  📂 Extracting...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(dest_dir)
        print(f"  ✅ LibriSpeech {subset} ready at {dest_dir}/LibriSpeech/{subset}/")

    # Also try to use torchaudio if available
    print("\n  💡 Alternative: use torchaudio's built-in loader:")
    print(f"     import torchaudio")
    print(f"     dataset = torchaudio.datasets.LIBRISPEECH('{dest_dir}', url='{subset}')")
    return dest_dir


# ──────────────────────────────────────────────────────
# ASVspoof 2019 (Requires registration)
# ──────────────────────────────────────────────────────

def setup_asvspoof(help_only: bool = False):
    """Instructions for ASVspoof 2019 LA.

    This dataset requires registration at https://www.asvspoof.org/
    """
    print("\n📦 ASVspoof 2019 LA Setup")
    print("─" * 40)

    dest_dir = ensure_dir(os.path.join(DATA_ROOT, "asvspoof2019"))

    print("""
  ⚠️  ASVspoof 2019 requires registration.

  Steps:
    1. Go to https://www.asvspoof.org/
    2. Register for an account
    3. Download the LA (Logical Access) partition:
       - ASVspoof2019_LA_train.zip   (~5 GB)
       - ASVspoof2019_LA_dev.zip     (~1 GB)
       - ASVspoof2019_LA_eval.zip    (~10 GB)

    4. Extract all into: {dest_dir}/
       Expected structure:
         {dest_dir}/
           ASVspoof2019_LA_train/flac/
           ASVspoof2019_LA_dev/flac/
           ASVspoof2019_LA_eval/flac/
           ASVspoof2019_LA_cm_protocols/

  Protocol file format (tab-separated):
    SPEAKER  UTTERANCE_ID  -  ATTACK_TYPE  bonafide/spoof

    Attack types:
      A01-A06: Known attacks (training/dev)
      A07-A19: Unknown attacks (eval only — tests generalization)

  Alternative: ASVspoof 2021 adds telephony/codec conditions.
    Download from: https://www.asvspoof.org/index2021.html
""".format(dest_dir=dest_dir))

    if not help_only:
        # Create a preprocessing script for when data is downloaded
        prep_script = os.path.join(dest_dir, "prepare_protocol.py")
        if not os.path.exists(prep_script):
            with open(prep_script, "w") as f:
                f.write('''"""Parse ASVspoof protocol files into JSON for CMIS."""
import json
import os

def parse_protocol(protocol_path, audio_dir):
    samples = []
    with open(protocol_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                samples.append({
                    "speaker": parts[0],
                    "utterance_id": parts[1],
                    "attack_type": parts[3],
                    "label": "bonafide" if parts[4] == "bonafide" else "spoof",
                    "audio_path": os.path.join(audio_dir, f"{parts[1]}.flac"),
                })
    return samples

if __name__ == "__main__":
    # Update these paths after downloading
    for split in ["train", "dev", "eval"]:
        proto = f"ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
        audio = f"ASVspoof2019_LA_{split}/flac"
        if os.path.exists(proto):
            samples = parse_protocol(proto, audio)
            out = f"protocol_{split}.json"
            with open(out, "w") as f:
                json.dump(samples, f, indent=2)
            print(f"  Parsed {len(samples)} samples → {out}")
''')
            print(f"  📝 Created preprocessing script: {prep_script}")

    return dest_dir


# ──────────────────────────────────────────────────────
# FakeAVCeleb (Requires request)
# ──────────────────────────────────────────────────────

def setup_fakeavceleb(help_only: bool = False):
    """Instructions for FakeAVCeleb dataset."""
    print("\n📦 FakeAVCeleb Setup")
    print("─" * 40)

    dest_dir = ensure_dir(os.path.join(DATA_ROOT, "fakeavceleb"))

    print("""
  ⚠️  FakeAVCeleb requires a request to the authors.

  Steps:
    1. Go to https://github.com/DASH-Lab/FakeAVCeleb
    2. Fill out the request form linked in their README
    3. Download and extract to: {dest_dir}/

  Dataset contents:
    - Real celebrity videos (VoxCeleb-sourced)
    - Face-swapped videos (FaceSwap, FSGAN)
    - Face-reenacted videos (Wav2Lip)
    - Each video has original and manipulated audio

  Expected structure:
    {dest_dir}/
      RealVideo-RealAudio/
      FakeVideo-RealAudio/
      RealVideo-FakeAudio/
      FakeVideo-FakeAudio/

  For hackathon: If you can't get FakeAVCeleb in time,
  use our synthetic data generator instead:
    python attacks/generate_attacks.py --output-dir data/synthetic
""".format(dest_dir=dest_dir))

    return dest_dir


# ──────────────────────────────────────────────────────
# MS-COCO Captions (Free)
# ──────────────────────────────────────────────────────

def setup_coco():
    """Download MS-COCO 2017 (images + captions)."""
    print("\n📦 MS-COCO Captions Setup")
    print("─" * 40)

    dest_dir = ensure_dir(os.path.join(DATA_ROOT, "coco"))

    # Annotations are small (~250 MB)
    ann_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    ann_path = os.path.join(dest_dir, "annotations_trainval2017.zip")

    print("  Downloading annotations (captions)...")
    result = download_file(ann_url, ann_path, "COCO annotations")
    if result and not os.path.exists(os.path.join(dest_dir, "annotations")):
        print("  📂 Extracting annotations...")
        with zipfile.ZipFile(ann_path, "r") as z:
            z.extractall(dest_dir)

    # Images are large (~18 GB for train2017)
    print("""
  📸 COCO Images:
    Training images are ~18 GB. Download if you have bandwidth:
      wget http://images.cocodataset.org/zips/train2017.zip
      wget http://images.cocodataset.org/zips/val2017.zip

    Extract to:
      {dest_dir}/train2017/
      {dest_dir}/val2017/

  💡 For hackathon: The captioner can be trained on synthetic data
     (quick_train.py) without downloading COCO images.
""".format(dest_dir=dest_dir))

    return dest_dir


# ──────────────────────────────────────────────────────
# Generate synthetic test samples
# ──────────────────────────────────────────────────────

def generate_test_samples():
    """Create small test audio/image files for pipeline testing."""
    print("\n📦 Generating Test Samples")
    print("─" * 40)

    samples_dir = ensure_dir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples"
    ))

    try:
        import numpy as np

        # Generate test WAV file
        wav_path = os.path.join(samples_dir, "test_audio.wav")
        if not os.path.exists(wav_path):
            import struct
            sr = 16000
            duration = 3  # seconds
            t = np.linspace(0, duration, sr * duration, dtype=np.float32)
            # Simple speech-like signal: sum of harmonics with envelope
            signal = np.zeros_like(t)
            f0 = 150  # Fundamental frequency
            for harmonic in range(1, 6):
                signal += (1.0 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
            # Add envelope
            envelope = np.sin(np.pi * t / duration) ** 0.3
            signal *= envelope * 0.5

            # Write WAV
            signal_int16 = (signal * 32767).astype(np.int16)
            with open(wav_path, "wb") as f:
                # WAV header
                data_size = len(signal_int16) * 2
                f.write(b"RIFF")
                f.write(struct.pack("<I", 36 + data_size))
                f.write(b"WAVE")
                f.write(b"fmt ")
                f.write(struct.pack("<I", 16))  # Chunk size
                f.write(struct.pack("<H", 1))   # PCM
                f.write(struct.pack("<H", 1))   # Mono
                f.write(struct.pack("<I", sr))   # Sample rate
                f.write(struct.pack("<I", sr * 2))  # Byte rate
                f.write(struct.pack("<H", 2))   # Block align
                f.write(struct.pack("<H", 16))  # Bits per sample
                f.write(b"data")
                f.write(struct.pack("<I", data_size))
                f.write(signal_int16.tobytes())
            print(f"  ✅ Created: {wav_path}")

        # Generate test image (PNG)
        img_path = os.path.join(samples_dir, "test_image.png")
        if not os.path.exists(img_path):
            try:
                from PIL import Image
                img = Image.fromarray(
                    (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
                )
                img.save(img_path)
                print(f"  ✅ Created: {img_path}")
            except ImportError:
                # Create a minimal BMP without PIL
                width, height = 224, 224
                pixels = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
                row_size = (width * 3 + 3) & ~3  # Row size padded to 4 bytes
                pixel_data_size = row_size * height
                file_size = 54 + pixel_data_size

                with open(img_path.replace(".png", ".bmp"), "wb") as f:
                    # BMP header
                    f.write(b"BM")
                    f.write(struct.pack("<I", file_size))
                    f.write(struct.pack("<HH", 0, 0))
                    f.write(struct.pack("<I", 54))
                    f.write(struct.pack("<I", 40))
                    f.write(struct.pack("<i", width))
                    f.write(struct.pack("<i", height))
                    f.write(struct.pack("<HH", 1, 24))
                    f.write(struct.pack("<I", 0))
                    f.write(struct.pack("<I", pixel_data_size))
                    f.write(struct.pack("<ii", 2835, 2835))
                    f.write(struct.pack("<II", 0, 0))
                    for y in range(height - 1, -1, -1):
                        row = pixels[y].tobytes()
                        f.write(row + b'\x00' * (row_size - len(row)))
                print(f"  ✅ Created: {img_path.replace('.png', '.bmp')}")

        print(f"\n  📁 Test samples in: {samples_dir}/")
        print(f"  Usage:")
        print(f"    python pipeline.py --audio {wav_path}")

    except Exception as e:
        print(f"  ⚠️  Could not generate test samples: {e}")


# ──────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CMIS Dataset Download & Preparation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/download_data.py --dataset all          # Show setup for all
  python scripts/download_data.py --dataset librispeech  # Download LibriSpeech
  python scripts/download_data.py --dataset test_samples # Create test files
  python scripts/download_data.py --dataset asvspoof     # ASVspoof instructions
        """
    )
    parser.add_argument("--dataset", default="all",
                        choices=["all", "asvspoof", "librispeech", "fakeavceleb",
                                 "coco", "test_samples"],
                        help="Which dataset to download/setup")
    parser.add_argument("--help-only", action="store_true",
                        help="Only show instructions, don't download")
    args = parser.parse_args()

    ensure_dir(DATA_ROOT)

    print("═" * 55)
    print("  CMIS — Dataset Download & Preparation")
    print("═" * 55)

    if args.dataset in ("all", "test_samples"):
        generate_test_samples()

    if args.dataset in ("all", "asvspoof"):
        setup_asvspoof(help_only=args.help_only)

    if args.dataset in ("all", "librispeech"):
        if args.help_only or args.dataset == "all":
            print("\n📦 LibriSpeech")
            print("  Free download from: https://www.openslr.org/12")
            print("  Run: python scripts/download_data.py --dataset librispeech")
        else:
            setup_librispeech()

    if args.dataset in ("all", "fakeavceleb"):
        setup_fakeavceleb(help_only=args.help_only)

    if args.dataset in ("all", "coco"):
        if args.help_only or args.dataset == "all":
            print("\n📦 MS-COCO Captions")
            print("  Free download from: https://cocodataset.org/")
            print("  Run: python scripts/download_data.py --dataset coco")
        else:
            setup_coco()

    print("\n" + "═" * 55)
    print("  💡 Quick start WITHOUT any dataset downloads:")
    print("     python scripts/quick_train.py --epochs 10")
    print("═" * 55)


if __name__ == "__main__":
    main()
