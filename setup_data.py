#!/usr/bin/env python3
"""
CMIS — Dataset Download & Setup Script
========================================
Cross-platform (macOS / Linux / Windows) script to download the
training datasets used by CMIS.

Datasets downloaded:
    1. LibriSpeech dev-clean   (~354 MB)  — ASR training + bonafide audio
    2. LibriSpeech test-clean  (~351 MB)  — Additional bonafide audio
    3. LJSpeech-1.1            (~3.6 GB)  — High-quality single-speaker bonafide
    4. Speech Commands v0.02   (~3.2 GB)  — Diverse-speaker bonafide (auto via torchaudio)

Total download: ~7.4 GB
Destination:    data/raw/

NOTE:
    You do NOT need to run this script to use CMIS for inference.
    Pre-trained checkpoints are already included in checkpoints/.
    This script is ONLY needed if you want to retrain the models.

Usage:
    python setup_data.py                  # Download all datasets
    python setup_data.py --dataset all    # Same as above
    python setup_data.py --dataset libri  # Only LibriSpeech
    python setup_data.py --dataset lj     # Only LJSpeech
    python setup_data.py --dataset sc     # Only Speech Commands
    python setup_data.py --check          # Check what's already downloaded
"""

import os
import sys
import argparse
import hashlib
import platform
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

# ──────────────────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR / "data" / "raw"

DATASETS = {
    "libri-dev": {
        "name": "LibriSpeech dev-clean",
        "url": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        "size_mb": 354,
        "extract_check": "LibriSpeech/dev-clean",
        "description": "2,703 utterances, 40 speakers — ASR training + bonafide audio",
    },
    "libri-test": {
        "name": "LibriSpeech test-clean",
        "url": "https://www.openslr.org/resources/12/test-clean.tar.gz",
        "size_mb": 351,
        "extract_check": "LibriSpeech/test-clean",
        "description": "2,620 utterances, 40 speakers — additional bonafide audio",
    },
    "ljspeech": {
        "name": "LJSpeech-1.1",
        "url": "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2",
        "size_mb": 2600,
        "extract_check": "LJSpeech-1.1/wavs",
        "description": "13,100 utterances, 1 speaker — high-quality studio bonafide",
    },
    "speechcommands": {
        "name": "Speech Commands v0.02",
        "url": None,  # Downloaded via torchaudio
        "size_mb": 3200,
        "extract_check": "SpeechCommands/speech_commands_v0.02",
        "description": "105,829 utterances, 2,000+ speakers — diverse bonafide",
    },
}

# Group aliases for CLI
ALIASES = {
    "all":   ["libri-dev", "libri-test", "ljspeech", "speechcommands"],
    "libri": ["libri-dev", "libri-test"],
    "lj":    ["ljspeech"],
    "sc":    ["speechcommands"],
}


# ──────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────

def fmt_size(mb):
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb} MB"


def is_downloaded(key):
    """Check if a dataset is already present."""
    info = DATASETS[key]
    check = DATA_ROOT / info["extract_check"]
    return check.exists()


def progress_bar(block_num, block_size, total_size):
    """urllib progress hook with cross-platform output."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded * 100.0 / total_size)
        done_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        bar_len = 30
        filled = int(bar_len * pct / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r    [{bar}] {pct:5.1f}%  {done_mb:.0f}/{total_mb:.0f} MB")
        sys.stdout.flush()
    else:
        done_mb = downloaded / (1024 * 1024)
        sys.stdout.write(f"\r    Downloaded {done_mb:.0f} MB ...")
        sys.stdout.flush()


def download_file(url, dest_path):
    """Download a file with progress bar. Returns True on success."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        print(f"    ✓ Archive already exists: {dest_path.name}")
        return True

    try:
        urllib.request.urlretrieve(url, str(dest_path), progress_bar)
        print()  # newline after progress bar
        return True
    except KeyboardInterrupt:
        print("\n    ⚠ Download cancelled.")
        if dest_path.exists():
            dest_path.unlink()
        return False
    except Exception as e:
        print(f"\n    ✗ Download failed: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def extract_tar(archive_path, dest_dir):
    """Extract .tar.gz or .tar.bz2 archive."""
    archive_path = Path(archive_path)
    print(f"    📂 Extracting {archive_path.name} ...")

    mode = "r:gz" if archive_path.suffix == ".gz" else "r:bz2"
    try:
        with tarfile.open(str(archive_path), mode) as tar:
            tar.extractall(str(dest_dir))
        print(f"    ✓ Extracted to {dest_dir}")
        return True
    except Exception as e:
        print(f"    ✗ Extraction failed: {e}")
        return False


# ──────────────────────────────────────────────────────────
#  Dataset Downloaders
# ──────────────────────────────────────────────────────────

def download_librispeech(key):
    """Download and extract a LibriSpeech subset."""
    info = DATASETS[key]
    print(f"\n  📦 {info['name']}  ({fmt_size(info['size_mb'])})")
    print(f"     {info['description']}")

    if is_downloaded(key):
        print(f"    ✓ Already downloaded at {DATA_ROOT / info['extract_check']}")
        return True

    archive_name = info["url"].split("/")[-1]
    archive_path = DATA_ROOT / archive_name

    print(f"    ⬇ Downloading from openslr.org ...")
    if not download_file(info["url"], archive_path):
        return False

    if not extract_tar(archive_path, DATA_ROOT):
        return False

    # Clean up archive to save space
    if archive_path.exists():
        archive_path.unlink()
        print(f"    🗑 Removed archive {archive_name}")

    return True


def download_ljspeech():
    """Download and extract LJSpeech-1.1."""
    info = DATASETS["ljspeech"]
    print(f"\n  📦 {info['name']}  ({fmt_size(info['size_mb'])})")
    print(f"     {info['description']}")

    if is_downloaded("ljspeech"):
        print(f"    ✓ Already downloaded at {DATA_ROOT / info['extract_check']}")
        return True

    archive_name = info["url"].split("/")[-1]
    archive_path = DATA_ROOT / archive_name

    print(f"    ⬇ Downloading from keithito.com ...")
    if not download_file(info["url"], archive_path):
        return False

    if not extract_tar(archive_path, DATA_ROOT):
        return False

    if archive_path.exists():
        archive_path.unlink()
        print(f"    🗑 Removed archive {archive_name}")

    return True


def download_speechcommands():
    """Download Speech Commands v0.02 via torchaudio."""
    info = DATASETS["speechcommands"]
    print(f"\n  📦 {info['name']}  ({fmt_size(info['size_mb'])})")
    print(f"     {info['description']}")

    if is_downloaded("speechcommands"):
        print(f"    ✓ Already downloaded at {DATA_ROOT / info['extract_check']}")
        return True

    print("    ⬇ Downloading via torchaudio.datasets.SPEECHCOMMANDS ...")
    print("      (torchaudio handles download + extraction automatically)")

    try:
        import torchaudio
        _ = torchaudio.datasets.SPEECHCOMMANDS(str(DATA_ROOT), download=True)
        print("    ✓ Speech Commands downloaded successfully")
        return True
    except ImportError:
        print("    ✗ torchaudio is not installed.")
        print("      Install it with: pip install torchaudio")
        print("      Or:              pip install -r requirements.txt")
        return False
    except Exception as e:
        print(f"    ✗ Download failed: {e}")
        return False


DOWNLOADERS = {
    "libri-dev":      lambda: download_librispeech("libri-dev"),
    "libri-test":     lambda: download_librispeech("libri-test"),
    "ljspeech":       download_ljspeech,
    "speechcommands": download_speechcommands,
}


# ──────────────────────────────────────────────────────────
#  Check / Status
# ──────────────────────────────────────────────────────────

def check_status():
    """Print download status for all datasets."""
    print("\n  CMIS Dataset Status")
    print("  " + "─" * 56)
    total_needed = 0

    for key, info in DATASETS.items():
        present = is_downloaded(key)
        icon = "✓" if present else "✗"
        status = "Downloaded" if present else "MISSING"
        print(f"  {icon}  {info['name']:28s}  {fmt_size(info['size_mb']):>8s}  {status}")
        if not present:
            total_needed += info["size_mb"]

    print("  " + "─" * 56)
    if total_needed > 0:
        print(f"  ⬇ Need to download: {fmt_size(total_needed)}")
        print(f"  Run: python setup_data.py")
    else:
        print("  ✓ All datasets present — ready to train!")
    print()


# ──────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download training datasets for CMIS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_data.py                Download all datasets (~7.4 GB)
  python setup_data.py --dataset libri   Only LibriSpeech (dev + test)
  python setup_data.py --dataset lj      Only LJSpeech
  python setup_data.py --dataset sc      Only Speech Commands
  python setup_data.py --check           Show what's downloaded

NOTE: You do NOT need the data to run inference.
      Pre-trained checkpoints are included in checkpoints/.
      This script is ONLY for retraining the models.
        """,
    )
    parser.add_argument(
        "--dataset", "-d",
        choices=list(ALIASES.keys()) + list(DATASETS.keys()),
        default="all",
        help="Which dataset(s) to download (default: all)",
    )
    parser.add_argument(
        "--check", "-c",
        action="store_true",
        help="Only check download status, don't download anything",
    )
    args = parser.parse_args()

    # Banner
    print("=" * 60)
    print("  CMIS — Dataset Setup")
    print("  Cross-Modal Inconsistency Shield")
    print("=" * 60)
    print(f"  Platform:   {platform.system()} {platform.machine()}")
    print(f"  Python:     {sys.version.split()[0]}")
    print(f"  Data dir:   {DATA_ROOT}")

    # Ensure data root exists
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    if args.check:
        check_status()
        return 0

    # Resolve which datasets to download
    targets = ALIASES.get(args.dataset, [args.dataset])
    total_mb = sum(DATASETS[k]["size_mb"] for k in targets if not is_downloaded(k))

    if total_mb == 0:
        print("\n  ✓ All requested datasets already downloaded!")
        check_status()
        return 0

    print(f"\n  Will download: {fmt_size(total_mb)}")
    print(f"  Datasets: {', '.join(DATASETS[k]['name'] for k in targets)}")
    print()

    # Download each
    results = {}
    start = time.time()

    for key in targets:
        ok = DOWNLOADERS[key]()
        results[key] = ok

    elapsed = time.time() - start

    # Summary
    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)

    for key, ok in results.items():
        icon = "✓" if ok else "✗"
        name = DATASETS[key]["name"]
        print(f"  {icon}  {name}")

    n_ok = sum(1 for v in results.values() if v)
    n_total = len(results)
    print(f"\n  {n_ok}/{n_total} datasets ready  ({elapsed:.0f}s)")

    if n_ok == n_total:
        print("  ✓ All done! You can now train with:")
        print("    cd CMIS")
        print("    python scripts/train_real.py --device mps")
    else:
        print("  ⚠ Some downloads failed. Re-run this script to retry.")

    print()
    return 0 if n_ok == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
