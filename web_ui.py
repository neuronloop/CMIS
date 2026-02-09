"""
CMIS — Web Interface
======================
Gradio-based web UI for the Cross-Modal Inconsistency Shield.
Upload audio, image, or video → get a full deepfake risk report.

Launch:
    python web_ui.py
    # Opens at http://localhost:7860
"""

import os
import sys
import io
import json
import tempfile
import traceback

import numpy as np
import torch
import yaml
import gradio as gr

# ── Ensure CMIS root is on sys.path ──
CMIS_ROOT = os.path.dirname(os.path.abspath(__file__))
if CMIS_ROOT not in sys.path:
    sys.path.insert(0, CMIS_ROOT)

from pipeline import CMISPipeline, get_risk_level, RISK_LEVELS

# Visualization (matplotlib may or may not be available)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.gridspec import GridSpec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ──────────────────────────────────────────────────────
# Globals — loaded once at startup
# ──────────────────────────────────────────────────────

CONFIG_PATH = os.path.join(CMIS_ROOT, "config.yaml")
CHECKPOINT_DIR = os.path.join(CMIS_ROOT, "checkpoints")
pipeline: CMISPipeline = None  # lazy init


def get_pipeline() -> CMISPipeline:
    """Lazy-load the pipeline so the Gradio UI boots fast."""
    global pipeline
    if pipeline is None:
        print("🔧 Loading CMIS pipeline …")
        pipeline = CMISPipeline(CONFIG_PATH)
        pipeline.load_checkpoints(CHECKPOINT_DIR)
        print("✅ Pipeline ready.")
    return pipeline


# ──────────────────────────────────────────────────────
# Chart Generators (matplotlib → PIL Image)
# ──────────────────────────────────────────────────────

RISK_COLORS = {
    "low": "#10b981",
    "medium": "#f59e0b",
    "high": "#fb923c",
    "critical": "#ef4444",
}

FEATURE_PALETTE = {
    "audio": "#3b82f6",
    "visual": "#8b5cf6",
    "consistency": "#ec4899",
}


def _fig_to_pil(fig):
    """Convert a matplotlib Figure to a PIL Image."""
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor="#0f172a", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def make_gauge_chart(score: float, level: str):
    """Modern semi-circular risk gauge."""
    if not HAS_MPL:
        return None
    fig, ax = plt.subplots(figsize=(4.5, 3), facecolor="#0f172a")
    color = RISK_COLORS.get(level, "#64748b")

    # Subtle background arcs with modern colors
    arc_colors = ["#10b981", "#f59e0b", "#fb923c", "#ef4444"]
    arc_alphas = [0.15, 0.15, 0.15, 0.15]
    
    for i, (c, alpha) in enumerate(zip(arc_colors, arc_alphas)):
        start = np.pi - i * np.pi / 4
        end = start - np.pi / 4
        t = np.linspace(start, end, 50)
        ax.fill_between(np.cos(t), np.sin(t) * 0.5 + 0.5,
                        [0.5] * len(t), color=c, alpha=alpha)

    # Modern needle with glow effect
    angle = np.pi - (score / 100.0) * np.pi
    ax.plot([0, 0.85 * np.cos(angle)],
            [0.5, 0.5 + 0.42 * np.sin(angle)],
            color=color, linewidth=3.5, solid_capstyle="round", alpha=0.9)
    
    # Needle base
    ax.plot(0, 0.5, "o", color=color, markersize=12, zorder=5)
    ax.plot(0, 0.5, "o", color="#0f172a", markersize=6, zorder=6)

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    
    # Score text with better typography
    ax.text(0, -0.08, f"{score:.1f}", ha="center", va="center",
            fontsize=32, fontweight="bold", color="white", family="monospace")
    ax.text(0, 1.12, "RISK SCORE", ha="center", fontsize=11, 
            color="#94a3b8", fontweight="600")

    return _fig_to_pil(fig)


def make_feature_importance_chart(importance: dict):
    """Modern horizontal bar chart of feature importances."""
    if not HAS_MPL or not importance:
        return None
    sorted_feats = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:12]  # Top 12
    names = [f[0] for f in sorted_feats]
    vals = [f[1] for f in sorted_feats]

    colors = []
    for n in names:
        if any(k in n.lower() for k in ("audio", "sincnet", "lcnn")):
            colors.append(FEATURE_PALETTE["audio"])
        elif any(k in n.lower() for k in ("visual", "face", "text")):
            colors.append(FEATURE_PALETTE["visual"])
        else:
            colors.append(FEATURE_PALETTE["consistency"])

    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(names))), facecolor="#0f172a")
    y = np.arange(len(names))
    bars = ax.barh(y, vals, color=colors, alpha=0.9, edgecolor="none", height=0.65)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, vals)):
        ax.text(val + max(vals) * 0.02, i, f"{val:.3f}", 
                va="center", fontsize=9, color="#cbd5e1", fontweight="500")
    
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10, color="#e2e8f0", fontweight="500")
    ax.set_xlim(0, max(vals) * 1.2 if vals else 1)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score", color="#94a3b8", fontsize=11, fontweight="600")
    ax.set_title("Feature Importance", fontsize=14, fontweight="600", color="#f1f5f9", pad=15)
    ax.tick_params(colors="#94a3b8", labelsize=10)
    ax.set_facecolor("#1e293b")
    ax.grid(axis="x", color="#334155", alpha=0.3, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    return _fig_to_pil(fig)


def make_radar_chart(consistency: dict):
    """Modern radar chart for consistency scores."""
    if not HAS_MPL or not consistency:
        return None
    labels, values = [], []
    for k, v in consistency.items():
        if isinstance(v, (int, float)) and not str(k).startswith("predicted"):
            labels.append(str(k).replace("_", " ").title())
            values.append(min(1.0, max(0.0, float(v))))
    if not labels:
        return None

    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True),
                           facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    
    # Plot with gradient effect
    ax.plot(angles, values_plot, "o-", linewidth=2.5, color="#ec4899", 
            markersize=6, markerfacecolor="#ec4899", markeredgecolor="white", markeredgewidth=1.5)
    ax.fill(angles, values_plot, alpha=0.25, color="#ec4899")
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9, color="#e2e8f0", fontweight="500")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color="#94a3b8")
    ax.set_title("Consistency Signals", fontsize=14, fontweight="600",
                 color="#f1f5f9", pad=20)
    ax.tick_params(colors="#94a3b8")
    ax.spines["polar"].set_color("#334155")
    ax.spines["polar"].set_linewidth(1.5)
    ax.yaxis.grid(color="#334155", alpha=0.5, linewidth=1)
    ax.xaxis.grid(color="#334155", alpha=0.5, linewidth=1)

    return _fig_to_pil(fig)


def make_detection_signals_chart(result: dict):
    """Modern bar chart of all detection signal scores."""
    if not HAS_MPL:
        return None
    signals = []
    if result.get("audio_analysis"):
        a = result["audio_analysis"]
        signals.append(("LCNN", a.get("lcnn_score", 0), "audio"))
        signals.append(("SincNet", a.get("sincnet_score", 0), "audio"))
    if result.get("visual_analysis"):
        v = result["visual_analysis"]
        signals.append(("Face Auth", v.get("face_score", 0), "visual"))
        signals.append(("Text Detect", v.get("text_score", 0), "visual"))
    if result.get("consistency_analysis"):
        for k, v in result["consistency_analysis"].items():
            if isinstance(v, (int, float)) and not str(k).startswith("predicted"):
                signals.append((str(k).replace("_", " ").title(), float(v), "consistency"))
    if not signals:
        return None

    names = [s[0] for s in signals]
    vals = [s[1] for s in signals]
    colors = [FEATURE_PALETTE.get(s[2], "#64748b") for s in signals]

    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(names)), 3.8), facecolor="#0f172a")
    x = np.arange(len(names))
    bars = ax.bar(x, vals, color=colors, alpha=0.9, edgecolor="none", width=0.65)
    
    # Add value labels on top of bars
    for bar, val in zip(bars, vals):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9, 
                color="#cbd5e1", fontweight="500")
    
    # Threshold line
    ax.axhline(y=0.5, color="#ef4444", linestyle="--", alpha=0.4, linewidth=1.5, 
               label="Threshold (0.5)")
    
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=10, 
                       color="#e2e8f0", fontweight="500")
    ax.set_ylabel("Detection Score", color="#94a3b8", fontsize=11, fontweight="600")
    ax.set_ylim(0, 1.15)
    ax.set_title("Detection Signals", fontsize=14, fontweight="600", 
                 color="#f1f5f9", pad=15)
    ax.tick_params(colors="#94a3b8", labelsize=10)
    ax.set_facecolor("#1e293b")
    ax.grid(axis="y", color="#334155", alpha=0.3, linewidth=0.5)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9, facecolor="#1e293b", 
              edgecolor="#334155", labelcolor="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_visible(False)

    return _fig_to_pil(fig)


# ──────────────────────────────────────────────────────
# Main Analysis Function (called by Gradio)
# ──────────────────────────────────────────────────────

def analyze(audio_file, image_file, video_file):
    """Core handler: receive uploaded files → return analysis."""
    try:
        pipe = get_pipeline()

        # Resolve file paths from Gradio upload objects
        audio_path = audio_file if isinstance(audio_file, str) and audio_file else None
        image_path = image_file if isinstance(image_file, str) and image_file else None
        video_path = video_file if isinstance(video_file, str) and video_file else None

        if not any([audio_path, image_path, video_path]):
            return (
                "⚠️ Please upload at least one file (audio, image, or video).",
                None, None, None, None, "{}"
            )

        # Run the full pipeline
        result = pipe.analyze(
            audio_path=audio_path,
            video_path=video_path,
            image_path=image_path,
        )

        # ── Build text summary ──
        risk = result.get("risk_level", {})
        score = result.get("risk_score", 0)
        level = risk.get("level", "low")
        label = risk.get("label", "UNKNOWN")
        prediction = result.get("prediction", "N/A")

        # Create styled summary with better formatting
        summary_lines = [
            f'<div class="result-summary risk-{level}">',
            "",
            f"## {label}",
            "",
            f"**Overall Risk:** {score:.1f}/100 &nbsp;·&nbsp; **Prediction:** {prediction}",
            f"**Analyzed:** {', '.join(result.get('modalities_analyzed', []))}",
            "",
        ]

        if result.get("audio_analysis"):
            a = result["audio_analysis"]
            summary_lines += [
                "### Audio Analysis",
                "",
                f"| Metric | Score |",
                f"|--------|-------|",
                f"| **Combined Spoof** | {a.get('combined_score', 0):.3f} |",
                f"| **LCNN Detection** | {a.get('lcnn_score', 0):.3f} |",
                f"| **SincNet Detection** | {a.get('sincnet_score', 0):.3f} |",
                "",
                f"**Transcript:** *\"{a.get('transcript', '')[:100]}...\"*" if len(a.get('transcript', '')) > 100 else f"**Transcript:** *\"{a.get('transcript', '')}\"*",
                "",
            ]

        if result.get("visual_analysis"):
            v = result["visual_analysis"]
            summary_lines += [
                "### 👁️ Visual Analysis",
                "",
                f"| Mc | Score |",
                f"|--------|-------|",
                f"| **Face Manipulation** | {v.get('face_score', 0):.3f} |",
                f"| **Hidden Text** | {v.get('text_score', 0):.3f} |",
                f"| **Combined Visual** | {v.get('combined_score', 0):.3f} |",
                "",
            ]

        if result.get("consistency_analysis"):
            c = result["consistency_analysis"]
            summary_lines.append("### 🔗 Cross-Modal Consistency")
            summary_lines.append("")
            summary_lines.append("| Sil | Score |")
            summary_lines.append("|--------|-------|")
            for k, v in c.items():
                if isinstance(v, (int, float)) and not str(k).startswith("predicted"):
                    formatted_name = str(k).replace("_", " ").title()
                    summary_lines.append(f"| **{formatted_name}** | {v:.3f} |")
            summary_lines.append("")

        summary_lines.append("</div>")
        summary_md = "\n".join(summary_lines)

        # ── Build charts ──
        gauge = make_gauge_chart(score, level)
        feat_chart = make_feature_importance_chart(result.get("feature_importance", {}))
        radar = make_radar_chart(result.get("consistency_analysis", {}))
        signals = make_detection_signals_chart(result)

        # ── Build JSON for raw output ──
        raw_json = _serialize_result(result)

        return summary_md, gauge, feat_chart, radar, signals, raw_json

    except Exception as e:
        tb = traceback.format_exc()
        error_msg = f"## ❌ Error\n```\n{tb}\n```"
        return error_msg, None, None, None, None, json.dumps({"error": str(e)}, indent=2)


def _serialize_result(result: dict) -> str:
    """Convert analysis result to JSON-safe string."""
    clean = {}
    for k, v in result.items():
        if k in ("audio_analysis", "visual_analysis"):
            if v is not None:
                inner = {}
                for ik, iv in v.items():
                    if isinstance(iv, torch.Tensor):
                        inner[ik] = f"<Tensor shape={list(iv.shape)}>"
                    else:
                        inner[ik] = iv
                clean[k] = inner
            else:
                clean[k] = None
        elif isinstance(v, torch.Tensor):
            clean[k] = f"<Tensor shape={list(v.shape)}>"
        elif isinstance(v, dict):
            clean[k] = {
                dk: (dv if not isinstance(dv, torch.Tensor) else f"<Tensor>")
                for dk, dv in v.items()
            }
        else:
            clean[k] = v
    return json.dumps(clean, indent=2, default=str)


# ──────────────────────────────────────────────────────
# CSS Theme
# ──────────────────────────────────────────────────────

CUSTOM_CSS = """
/* Modern, minimal styling */
:root {
    --primary-color: #3b82f6;
    --secondary-color: #8b5cf6;
    --success-color: #10b981;
    --warning-color: #f59e0b;
    --danger-color: #ef4444;
    --bg-primary: #0f172a;
    --bg-secondary: #1e293b;
    --bg-tertiary: #334155;
    --text-primary: #f1f5f9;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
}

/* Main container styling */
.gradio-container {
    max-width: 1600px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* Header */
.main-title {
    text-align: center;
    padding: 1rem 1rem 0.75rem;
    background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-primary) 100%);
    border-radius: 0.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
}

.main-title h1 {
    background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 1.75rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
    letter-spacing: -0.02em;
}

.main-title .subtitle {
    color: var(--text-secondary);
    font-size: 0.95rem;
    margin-bottom: 0.15rem;
    font-weight: 500;
}

.main-title .meta {
    color: var(--text-muted);
    font-size: 0.75rem;
    font-weight: 400;
}

/* Component styling */
.block {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--bg-tertiary) !important;
    border-radius: 0.5rem !important;
    padding: 0.875rem !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2) !important;
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.65rem 1.25rem !important;
    border-radius: 0.4rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.3) !important;
}

button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.4) !important;
}

/* Input components */
.input-audio, .input-image, .input-video {
    border: 2px dashed var(--bg-tertiary) !important;
    border-radius: 0.75rem !important;
    background: var(--bg-primary) !important;
    transition: all 0.2s ease !important;
}

.input-audio:hover, .input-image:hover, .input-video:hover {
    border-color: var(--primary-color) !important;
}

/* Section headers */
h3, .markdown h3 {
    color: var(--text-primary) !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.65rem !important;
    padding-bottom: 0.35rem !important;
    border-bottom: 2px solid var(--bg-tertiary) !important;
}

/* Result summary styling */
.result-summary {
    background: var(--bg-primary) !important;
    border-radius: 0.5rem !important;
    padding: 0.875rem !important;
    line-height: 1.55 !important;
}

.result-summary h2 {
    font-size: 1.4rem !important;
    margin-bottom: 0.6rem !important;
}

/* Risk level indicators */
.risk-low {
    border-left: 4px solid var(--success-color) !important;
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.1) 0%, transparent 100%) !important;
}

.risk-medium {
    border-left: 4px solid var(--warning-color) !important;
    background: linear-gradient(90deg, rgba(245, 158, 11, 0.1) 0%, transparent 100%) !important;
}

.risk-high {
    border-left: 4px solid #fb923c !important;
    background: linear-gradient(90deg, rgba(251, 146, 60, 0.1) 0%, transparent 100%) !important;
}

.risk-critical {
    border-left: 4px solid var(--danger-color) !important;
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.1) 0%, transparent 100%) !important;
}

/* Chart containers */
.image-container {
    border-radius: 0.5rem !important;
    overflow: hidden !important;
    background: var(--bg-primary) !important;
    border: 1px solid var(--bg-tertiary) !important;
}

/* Accordion styling */
.accordion {
    border: 1px solid var(--bg-tertiary) !important;
    border-radius: 0.5rem !important;
    background: var(--bg-secondary) !important;
    margin-top: 0.65rem !important;
}

/* Code blocks */
.code-container {
    border-radius: 0.5rem !important;
    background: var(--bg-primary) !important;
    border: 1px solid var(--bg-tertiary) !important;
}

/* Examples */
.examples {
    margin-top: 0.75rem !important;
}

.examples button {
    border-radius: 0.5rem !important;
    border: 1px solid var(--bg-tertiary) !important;
    background: var(--bg-secondary) !important;
    color: var(--text-secondary) !important;
    transition: all 0.2s ease !important;
}

.examples button:hover {
    border-color: var(--primary-color) !important;
    background: var(--bg-tertiary) !important;
}

/* Info/warning boxes */
.info-box {
    background: rgba(59, 130, 246, 0.1) !important;
    border-left: 3px solid var(--primary-color) !important;
    border-radius: 0.4rem !important;
    padding: 0.65rem !important;
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
}

/* Footer */
.footer {
    text-align: center;
    padding: 1.25rem 1rem 0.65rem;
    color: var(--text-muted);
    font-size: 0.75rem;
    border-top: 1px solid var(--bg-tertiary);
    margin-top: 1.75rem;
}

/* Hide Gradio footer */
footer {
    display: none !important;
}

/* Smooth scrolling */
html {
    scroll-behavior: smooth;
}

/* Improve readability */
.markdown p, .markdown li {
    color: var(--text-secondary) !important;
    line-height: 1.7 !important;
}

.markdown strong {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

/* Table styling */
table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: 0.5rem !important;
    overflow: hidden !important;
}

table th {
    background: var(--bg-tertiary) !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    padding: 0.75rem !important;
}

table td {
    background: var(--bg-secondary) !important;
    color: var(--text-secondary) !important;
    padding: 0.75rem !important;
    border-top: 1px solid var(--bg-tertiary) !important;
}
"""


# ──────────────────────────────────────────────────────
# Build Gradio Interface
# ──────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="CMIS — Cross-Modal Inconsistency Shield",
        css=CUSTOM_CSS,
        theme=gr.themes.Base(
            primary_hue="blue",
            secondary_hue="purple",
            neutral_hue="slate",
            font=["Inter", "system-ui", "sans-serif"],
        ).set(
            body_background_fill="#0f172a",
            body_background_fill_dark="#0f172a",
            block_background_fill="#1e293b",
            block_background_fill_dark="#1e293b",
            block_border_width="1px",
            block_border_color="#334155",
            block_radius="12px",
            button_primary_background_fill="linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%)",
            button_primary_background_fill_hover="linear-gradient(135deg, #2563eb 0%, #7c3aed 100%)",
            input_background_fill="#0f172a",
            input_border_color="#334155",
        ),
    ) as app:

        # ── Header ──
        gr.HTML("""
        <div class="main-title">
            <h1>CMIS</h1>
            <div class="subtitle">
                Cross-Modal Inconsistency Shield
            </div>
            <div class="meta">
                AI-Powered Deepfake Detection &amp; Prompt Injection Defense
            </div>
        </div>
        """)

        with gr.Row(equal_height=False):
            # ── Left column: Inputs (narrower) ──
            with gr.Column(scale=2, min_width=400):
                gr.Markdown("### Upload Media")
                
                gr.Markdown(
                    '<div class="info-box">Upload <strong>any combination</strong> of audio, image, or video. '
                    'The AI will analyze all provided modalities.</div>'
                )
                
                audio_input = gr.Audio(
                    label="Audio",
                    type="filepath",
                    sources=["upload", "microphone"],
                    elem_classes=["input-audio"],
                )
                
                image_input = gr.Image(
                    label="Image",
                    type="filepath",
                    sources=["upload", "clipboard"],
                    elem_classes=["input-image"],
                )
                
                video_input = gr.Video(
                    label="Video",
                    sources=["upload"],
                    elem_classes=["input-video"],
                )
                
                analyze_btn = gr.Button(
                    "Run Analysis",
                    variant="primary",
                    size="lg",
                    scale=1,
                )

                # ── Quick-test samples ──
                _samples_dir = os.path.join(CMIS_ROOT, "samples")
                _sample_files = sorted([
                    f for f in os.listdir(_samples_dir)
                    if f.endswith((".wav", ".flac"))
                ]) if os.path.isdir(_samples_dir) else []

                if _sample_files:
                    with gr.Accordion("Quick Test Samples", open=False):
                        gr.Markdown(
                            "Load pre-recorded samples for testing:\n\n"
                            "- **REAL_** samples: Genuine speech (expect LOW risk)\n"
                            "- **FAKE_** samples: Synthetic/spoofed audio (expect HIGH risk)"
                        )
                        _example_list = []
                        for sf in _sample_files:
                            _example_list.append(
                                [os.path.join(_samples_dir, sf), None, None]
                            )
                        gr.Examples(
                            examples=_example_list,
                            inputs=[audio_input, image_input, video_input],
                            label=None,
                            examples_per_page=6,
                        )

                # ── Architecture info accordion ──
                with gr.Accordion("System Architecture", open=False):
                    gr.Markdown("""
#### 7-Component Neural Pipeline

| Component | Function |
|-----------|----------|
| **1. Conformer ASR** | Speech-to-text transcription |
| **2. Audio Auth** | LCNN + SincNet spoofing detection |
| **3. Visual Auth** | Face manipulation & hidden text detection |
| **4. Lip Reading** | Video phoneme extraction |
| **5. Image Captioner** | Visual content description |
| **6. Consistency Verifier** | Cross-modal contradiction analysis |
| **7. Risk Scorer** | Final 0-100 risk assessment |

**Total Parameters:** 29M+ · **Training Data:** LibriSpeech, LJSpeech, SpeechCommands
                    """)

            # ── Right column: Results (wider) ──
            with gr.Column(scale=3, min_width=600):
                gr.Markdown("### Analysis Results")
                
                summary_output = gr.Markdown(
                    value='<div class="info-box">Upload files and click <strong>Run Analysis</strong> to begin detection.</div>',
                    elem_classes=["result-summary"],
                )

                # Charts in a cleaner 2x2 grid
                with gr.Row():
                    with gr.Column(scale=1):
                        gauge_output = gr.Image(
                            label="Risk Score",
                            show_label=True,
                            height=260,
                            elem_classes=["image-container"],
                        )
                    with gr.Column(scale=1):
                        radar_output = gr.Image(
                            label="Consistency Signals",
                            show_label=True,
                            height=260,
                            elem_classes=["image-container"],
                        )

                with gr.Row():
                    feat_output = gr.Image(
                        label="Feature Importance",
                        show_label=True,
                        height=280,
                        elem_classes=["image-container"],
                    )

                with gr.Row():
                    signals_output = gr.Image(
                        label="Detection Signals",
                        show_label=True,
                        height=260,
                        elem_classes=["image-container"],
                    )

                with gr.Accordion("Raw JSON Output", open=False):
                    raw_output = gr.Code(
                        label="Complete Analysis Data",
                        language="json",
                        elem_classes=["code-container"],
                    )

        # ── Wire up the button ──
        analyze_btn.click(
            fn=analyze,
            inputs=[audio_input, image_input, video_input],
            outputs=[
                summary_output,
                gauge_output,
                feat_output,
                radar_output,
                signals_output,
                raw_output,
            ],
        )

        # ── Footer ──
        gr.HTML("""
        <div class="footer">
            <strong>CMIS v1.0</strong> · Built with PyTorch 2.0+ · 
            Trained on 100K+ samples · All models from scratch · 
            <a href="https://github.com" style="color: #3b82f6; text-decoration: none;">GitHub ↗</a>
        </div>
        """)

    return app


# ──────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  CMIS — Cross-Modal Inconsistency Shield — Web UI")
    print("=" * 60)
    print("  🎨 Modern UI with enhanced visualization")
    print("  🚀 Loading models...")
    print("=" * 60)

    # Pre-load the pipeline before Gradio starts
    get_pipeline()

    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
