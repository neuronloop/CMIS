"""
CMIS - Evaluation Script
==========================
Comprehensive evaluation across all attack types.
Reports EER, AUC-ROC, min-tDCF, and per-attack-type metrics.
"""

import os
import sys
import yaml
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import compute_metrics, compute_eer, compute_min_tdcf, print_metrics_table
from pipeline import CMISPipeline


# ──────────────────────────────────────────────────────
# Attack Categories
# ──────────────────────────────────────────────────────

ATTACK_TYPES = {
    "voice_clone": "Voice Cloning / TTS",
    "voice_convert": "Voice Conversion",
    "replay": "Replay Attack",
    "face_swap": "Face Swap Deepfake",
    "face_reenact": "Face Reenactment",
    "lip_sync_fake": "Lip Sync Manipulation",
    "hidden_text": "Hidden Text / Prompt Injection",
    "cross_modal": "Cross-Modal Mismatch Attack",
    "benign": "Bonafide / Benign",
}


# ──────────────────────────────────────────────────────
# Dataset Loader
# ──────────────────────────────────────────────────────

def load_evaluation_set(data_dir: str) -> List[Dict]:
    """Load evaluation samples from directory structure.

    Expected structure:
        data_dir/
            protocol.json   ← manifest with labels
    """
    protocol_path = os.path.join(data_dir, "protocol.json")
    if os.path.exists(protocol_path):
        with open(protocol_path, "r") as f:
            return json.load(f)

    # Fallback: scan directory
    samples = []
    for attack_type in ATTACK_TYPES:
        type_dir = os.path.join(data_dir, attack_type)
        if not os.path.isdir(type_dir):
            continue
        for fname in os.listdir(type_dir):
            fpath = os.path.join(type_dir, fname)
            sample = {
                "attack_type": attack_type,
                "label": 0 if attack_type == "benign" else 1,
            }
            if fname.endswith((".wav", ".flac")):
                sample["audio_path"] = fpath
            elif fname.endswith((".mp4", ".avi")):
                sample["video_path"] = fpath
            elif fname.endswith((".jpg", ".png")):
                sample["image_path"] = fpath
            else:
                continue
            samples.append(sample)

    return samples


# ──────────────────────────────────────────────────────
# Evaluator
# ──────────────────────────────────────────────────────

class CMISEvaluator:
    """Comprehensive evaluator for CMIS pipeline."""

    def __init__(self, pipeline: CMISPipeline):
        self.pipeline = pipeline

    def evaluate(self, samples: List[Dict], verbose: bool = True) -> Dict:
        """Run evaluation on a set of samples.

        Args:
            samples: list of dicts with paths + labels + attack_type
            verbose: print progress

        Returns:
            Comprehensive evaluation results
        """
        all_scores = []
        all_labels = []
        per_type_scores = defaultdict(list)
        per_type_labels = defaultdict(list)
        errors = []

        for i, sample in enumerate(samples):
            if verbose and i % 10 == 0:
                print(f"  Evaluating {i+1}/{len(samples)}...")

            try:
                result = self.pipeline.analyze(
                    audio_path=sample.get("audio_path"),
                    video_path=sample.get("video_path"),
                    image_path=sample.get("image_path"),
                )
                score = result["risk_score"] / 100.0  # Normalize to [0,1]
                label = sample["label"]
                attack_type = sample.get("attack_type", "unknown")

                all_scores.append(score)
                all_labels.append(label)
                per_type_scores[attack_type].append(score)
                per_type_labels[attack_type].append(label)

            except Exception as e:
                errors.append({"sample": i, "error": str(e)})

        # Compute overall metrics
        scores_np = np.array(all_scores)
        labels_np = np.array(all_labels)
        preds_np = (scores_np >= 0.5).astype(int)

        overall_metrics = compute_metrics(labels_np, preds_np, scores_np)
        overall_eer = compute_eer(labels_np, scores_np)
        overall_metrics["EER"] = overall_eer

        # Per-type metrics
        per_type_metrics = {}
        for attack_type in per_type_scores:
            if len(set(per_type_labels[attack_type])) < 2:
                # Only one class — can't compute AUC
                type_scores = np.array(per_type_scores[attack_type])
                type_labels = np.array(per_type_labels[attack_type])
                type_preds = (type_scores >= 0.5).astype(int)
                accuracy = (type_preds == type_labels).mean()
                per_type_metrics[attack_type] = {
                    "accuracy": float(accuracy),
                    "num_samples": len(type_labels),
                    "display_name": ATTACK_TYPES.get(attack_type, attack_type),
                }
            else:
                type_scores = np.array(per_type_scores[attack_type])
                type_labels = np.array(per_type_labels[attack_type])
                type_preds = (type_scores >= 0.5).astype(int)
                per_type_metrics[attack_type] = compute_metrics(
                    type_labels, type_preds, type_scores
                )
                per_type_metrics[attack_type]["display_name"] = ATTACK_TYPES.get(
                    attack_type, attack_type
                )
                per_type_metrics[attack_type]["num_samples"] = len(type_labels)

        return {
            "overall": overall_metrics,
            "per_type": per_type_metrics,
            "num_samples": len(all_scores),
            "num_errors": len(errors),
            "errors": errors[:10],  # Only first 10
        }

    @staticmethod
    def print_report(results: Dict):
        """Pretty-print evaluation report."""
        print("\n" + "═" * 70)
        print("   CMIS Evaluation Report")
        print("═" * 70)

        print(f"\n📊 Overall ({results['num_samples']} samples, {results['num_errors']} errors)")
        print(print_metrics_table({"overall": results["overall"]}))

        if results["per_type"]:
            print("\n📋 Per Attack Type:")
            print("-" * 70)
            header = f"{'Attack Type':<30s} {'Acc':>7s} {'AUC':>7s} {'EER':>7s} {'N':>5s}"
            print(header)
            print("-" * 70)
            for atype, metrics in sorted(results["per_type"].items()):
                name = metrics.get("display_name", atype)[:28]
                acc = metrics.get("accuracy", 0.0)
                auc = metrics.get("auc_roc", 0.0)
                eer = metrics.get("EER", metrics.get("eer", 0.0))
                n = metrics.get("num_samples", 0)
                print(f"  {name:<28s} {acc:>6.3f} {auc:>6.3f} {eer:>6.3f} {n:>5d}")

        print("═" * 70)


# ──────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="CMIS Evaluation")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--data-dir", type=str, required=True, help="Evaluation data directory")
    parser.add_argument("--output", type=str, default=None, help="Save results JSON to file")
    args = parser.parse_args()

    print("Loading pipeline...")
    pipeline = CMISPipeline(args.config)
    pipeline.load_checkpoints(args.checkpoint_dir)

    print(f"Loading evaluation set from {args.data_dir}...")
    samples = load_evaluation_set(args.data_dir)
    print(f"Found {len(samples)} samples")

    evaluator = CMISEvaluator(pipeline)
    results = evaluator.evaluate(samples)
    evaluator.print_report(results)

    if args.output:
        # Serialize (convert numpy types)
        def convert(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=convert)
        print(f"\n💾 Results saved to {args.output}")


if __name__ == "__main__":
    main()
