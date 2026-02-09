"""
CMIS - Explainability & Visualization
========================================
Generates interpretable visual reports showing WHY the system
flagged something as suspicious.

Includes:
    - Risk gauge chart
    - Feature importance bar chart
    - Audio spectrogram with highlighted anomalies
    - Face heatmap overlays (manipulation probability)
    - Cross-modal alignment timeline
    - Summary report generation
"""

import os
import numpy as np
import torch
from typing import Dict, Optional, Any, List

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.gridspec import GridSpec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ──────────────────────────────────────────────────────
# Color Scheme
# ──────────────────────────────────────────────────────

RISK_COLORS = {
    "low": "#2ecc71",       # Green
    "medium": "#f39c12",    # Yellow/Orange
    "high": "#e67e22",      # Orange
    "critical": "#e74c3c",  # Red
}

FEATURE_COLORS = {
    "audio": "#3498db",     # Blue
    "visual": "#9b59b6",    # Purple
    "consistency": "#e74c3c",  # Red
}


class ExplainabilityVisualizer:
    """Generates visual explanations for CMIS analysis results."""

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_full_report(
        self,
        analysis_result: Dict[str, Any],
        sample_id: str = "sample",
    ) -> str:
        """Generate a complete visual report.

        Args:
            analysis_result: Output from CMISPipeline.analyze()
            sample_id: Identifier for file naming

        Returns:
            Path to saved report image
        """
        if not HAS_MATPLOTLIB:
            return self._generate_text_report(analysis_result, sample_id)

        fig = plt.figure(figsize=(20, 14))
        fig.suptitle(
            "CMIS Analysis Report",
            fontsize=18, fontweight="bold", y=0.98,
        )

        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

        # Row 1: Risk gauge, prediction summary, modalities
        self._plot_risk_gauge(fig.add_subplot(gs[0, 0]), analysis_result)
        self._plot_prediction_summary(fig.add_subplot(gs[0, 1]), analysis_result)
        self._plot_modality_status(fig.add_subplot(gs[0, 2]), analysis_result)

        # Row 2: Feature importance, authenticity scores, consistency scores
        self._plot_feature_importance(fig.add_subplot(gs[1, :2]), analysis_result)
        self._plot_consistency_radar(fig.add_subplot(gs[1, 2], polar=True), analysis_result)

        # Row 3: Detailed breakdown
        self._plot_signal_timeline(fig.add_subplot(gs[2, :]), analysis_result)

        # Save
        report_path = os.path.join(self.output_dir, f"{sample_id}_report.png")
        fig.savefig(report_path, dpi=150, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        return report_path

    def _plot_risk_gauge(self, ax, result: Dict):
        """Semi-circular risk gauge."""
        score = result.get("risk_score", 0.0)
        level = result.get("risk_level", {}).get("level", "low")
        color = RISK_COLORS.get(level, "#95a5a6")

        # Draw gauge background
        theta = np.linspace(np.pi, 0, 100)
        for i, c in enumerate(["#2ecc71", "#f39c12", "#e67e22", "#e74c3c"]):
            start = np.pi - i * np.pi / 4
            end = start - np.pi / 4
            t = np.linspace(start, end, 25)
            ax.fill_between(
                np.cos(t), np.sin(t) * 0.5 + 0.5,
                [0.5] * len(t),
                color=c, alpha=0.2,
            )

        # Needle
        angle = np.pi - (score / 100.0) * np.pi
        needle_x = [0, 0.8 * np.cos(angle)]
        needle_y = [0.5, 0.5 + 0.4 * np.sin(angle)]
        ax.plot(needle_x, needle_y, color=color, linewidth=3)
        ax.plot(0, 0.5, "o", color=color, markersize=8)

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.1, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Risk Score: {score:.1f}/100", fontsize=14, fontweight="bold")

    def _plot_prediction_summary(self, ax, result: Dict):
        """Text summary of prediction."""
        ax.axis("off")
        prediction = result.get("prediction", "N/A")
        level = result.get("risk_level", {}).get("label", "N/A")
        color = RISK_COLORS.get(result.get("risk_level", {}).get("level", "low"), "#95a5a6")

        lines = [
            ("Prediction:", prediction, color, 16),
            ("Risk Level:", level, color, 14),
        ]

        # Audio transcript
        if result.get("audio_analysis") and result["audio_analysis"].get("transcript"):
            transcript = result["audio_analysis"]["transcript"][:60]
            lines.append(("Transcript:", f'"{transcript}"', "#2c3e50", 10))

        y = 0.85
        for label, value, c, size in lines:
            ax.text(0.05, y, label, fontsize=11, fontweight="bold",
                    transform=ax.transAxes, verticalalignment="top")
            ax.text(0.05, y - 0.12, value, fontsize=size, color=c,
                    fontweight="bold", transform=ax.transAxes, verticalalignment="top")
            y -= 0.32

        ax.set_title("Summary", fontsize=14, fontweight="bold")

    def _plot_modality_status(self, ax, result: Dict):
        """Show which modalities were analyzed."""
        ax.axis("off")
        modalities = result.get("modalities_analyzed", [])
        all_mods = [
            ("🔊 Audio", "audio"),
            ("📹 Video", "visual"),
            ("🖼️ Image", "visual"),
        ]
        y = 0.8
        for display, key in all_mods:
            status = "✅ Analyzed" if key in modalities else "⬜ Not provided"
            color = "#2ecc71" if key in modalities else "#bdc3c7"
            ax.text(0.1, y, f"{display}: {status}", fontsize=12, color=color,
                    transform=ax.transAxes, verticalalignment="top")
            y -= 0.25
        ax.set_title("Modalities", fontsize=14, fontweight="bold")

    def _plot_feature_importance(self, ax, result: Dict):
        """Horizontal bar chart of feature importance."""
        importance = result.get("feature_importance", {})
        if not importance:
            ax.text(0.5, 0.5, "No feature importance data",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Feature Importance", fontsize=14, fontweight="bold")
            return

        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        names = [f[0] for f in sorted_features]
        values = [f[1] for f in sorted_features]

        colors = []
        for name in names:
            if "audio" in name or "sincnet" in name or "lcnn" in name:
                colors.append(FEATURE_COLORS["audio"])
            elif "visual" in name or "face" in name or "text" in name:
                colors.append(FEATURE_COLORS["visual"])
            else:
                colors.append(FEATURE_COLORS["consistency"])

        y_pos = np.arange(len(names))
        ax.barh(y_pos, values, color=colors, alpha=0.8, edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=10)
        ax.set_xlabel("Importance Score")
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.set_title("Feature Importance", fontsize=14, fontweight="bold")

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=FEATURE_COLORS["audio"], label="Audio"),
            Patch(facecolor=FEATURE_COLORS["visual"], label="Visual"),
            Patch(facecolor=FEATURE_COLORS["consistency"], label="Consistency"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    def _plot_consistency_radar(self, ax, result: Dict):
        """Radar/spider chart for consistency scores."""
        consistency = result.get("consistency_analysis", {})
        if not consistency:
            ax.set_title("Consistency", fontsize=14, fontweight="bold")
            return

        labels = []
        values = []
        for key, val in consistency.items():
            if isinstance(val, (int, float)) and not key.startswith("predicted"):
                labels.append(key.replace("_", "\n"))
                values.append(min(1.0, max(0.0, float(val))))

        if not labels:
            return

        N = len(labels)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        values_plot = values + [values[0]]
        angles += [angles[0]]

        ax.plot(angles, values_plot, "o-", linewidth=2, color="#e74c3c")
        ax.fill(angles, values_plot, alpha=0.2, color="#e74c3c")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title("Consistency Scores", fontsize=14, fontweight="bold", pad=20)

    def _plot_signal_timeline(self, ax, result: Dict):
        """Timeline showing all detection signals."""
        signals = []

        # Gather all scores
        if result.get("audio_analysis"):
            a = result["audio_analysis"]
            signals.append(("LCNN Spoof", a.get("lcnn_score", 0), "audio"))
            signals.append(("SincNet Spoof", a.get("sincnet_score", 0), "audio"))

        if result.get("visual_analysis"):
            v = result["visual_analysis"]
            signals.append(("Face Manip.", v.get("face_score", 0), "visual"))
            signals.append(("Hidden Text", v.get("text_score", 0), "visual"))

        if result.get("consistency_analysis"):
            c = result["consistency_analysis"]
            for key, val in c.items():
                if isinstance(val, (int, float)) and not key.startswith("predicted"):
                    signals.append((key.replace("_", " ").title(), float(val), "consistency"))

        if not signals:
            ax.text(0.5, 0.5, "No signals to display",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Detection Signals", fontsize=14, fontweight="bold")
            return

        names = [s[0] for s in signals]
        values = [s[1] for s in signals]
        categories = [s[2] for s in signals]
        colors = [FEATURE_COLORS.get(c, "#95a5a6") for c in categories]

        x_pos = np.arange(len(names))
        bars = ax.bar(x_pos, values, color=colors, alpha=0.8, edgecolor="white")

        # Add threshold line
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Threshold")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.set_title("All Detection Signals", fontsize=14, fontweight="bold")
        ax.legend()

    def _generate_text_report(self, result: Dict, sample_id: str) -> str:
        """Fallback text report when matplotlib unavailable."""
        report_path = os.path.join(self.output_dir, f"{sample_id}_report.txt")
        lines = [
            "═" * 60,
            "   CMIS Analysis Report",
            "═" * 60,
            f"Sample: {sample_id}",
            f"Prediction: {result.get('prediction', 'N/A')}",
            f"Risk Score: {result.get('risk_score', 0):.1f}/100",
            f"Risk Level: {result.get('risk_level', {}).get('label', 'N/A')}",
            f"Modalities: {', '.join(result.get('modalities_analyzed', []))}",
            "",
        ]

        if result.get("audio_analysis"):
            a = result["audio_analysis"]
            lines.extend([
                "─── Audio Analysis ───",
                f"  Combined Score: {a.get('combined_score', 0):.3f}",
                f"  Transcript: {a.get('transcript', 'N/A')}",
                "",
            ])

        if result.get("visual_analysis"):
            v = result["visual_analysis"]
            lines.extend([
                "─── Visual Analysis ───",
                f"  Face Manipulation: {v.get('face_score', 0):.3f}",
                f"  Hidden Text: {v.get('text_score', 0):.3f}",
                "",
            ])

        if result.get("consistency_analysis"):
            lines.append("─── Consistency Analysis ───")
            for k, v in result["consistency_analysis"].items():
                if isinstance(v, (int, float)):
                    lines.append(f"  {k}: {v:.3f}")
            lines.append("")

        if result.get("feature_importance"):
            lines.append("─── Feature Importance ───")
            for name, imp in sorted(
                result["feature_importance"].items(), key=lambda x: -x[1]
            ):
                bar = "█" * int(imp * 20) + "░" * (20 - int(imp * 20))
                lines.append(f"  {name:25s} [{bar}] {imp:.3f}")

        lines.append("═" * 60)

        with open(report_path, "w") as f:
            f.write("\n".join(lines))
        return report_path

    def generate_spectrogram_heatmap(
        self,
        mel_spec: np.ndarray,
        anomaly_scores: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
    ) -> Optional[str]:
        """Visualize audio spectrogram with optional anomaly overlay."""
        if not HAS_MATPLOTLIB:
            return None

        fig, axes = plt.subplots(1, 2 if anomaly_scores is not None else 1,
                                  figsize=(14, 4))
        if anomaly_scores is None:
            axes = [axes]

        # Original spectrogram
        axes[0].imshow(mel_spec, aspect="auto", origin="lower", cmap="magma")
        axes[0].set_title("Log-Mel Spectrogram")
        axes[0].set_xlabel("Time Frames")
        axes[0].set_ylabel("Mel Bands")

        # Anomaly overlay
        if anomaly_scores is not None:
            axes[1].imshow(mel_spec, aspect="auto", origin="lower", cmap="gray", alpha=0.5)
            im = axes[1].imshow(anomaly_scores, aspect="auto", origin="lower",
                               cmap="hot", alpha=0.6, vmin=0, vmax=1)
            axes[1].set_title("Anomaly Heatmap")
            plt.colorbar(im, ax=axes[1], label="Anomaly Score")

        plt.tight_layout()
        path = save_path or os.path.join(self.output_dir, "spectrogram_heatmap.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path
