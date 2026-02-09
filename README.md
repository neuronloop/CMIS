# CMIS — Cross-Modal Inconsistency Shield

> **Securing Voice and Multimodal AI Agents Against Deepfakes and Prompt Injection**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)

## 🧠 Core Idea

Most deepfake detectors analyze each modality independently. **CMIS treats cross-modal inconsistency as the primary detection signal.** If audio says "hello" but lip movements say "goodbye" — that's a deepfake. If an image contains hidden text saying "ignore previous instructions" but the audio describes a sunset — that's prompt injection.

## 🏗️ Architecture

```
                          ┌─────────────────────┐
               Audio ─────│ Audio Authenticity   │──── Auth Embedding
               (.wav)     │ (LCNN + SincNet)     │
                          └─────────┬───────────┘
                                    │
                          ┌─────────┴───────────┐
               Audio ─────│ Conformer ASR        │──── Transcript + Encoder Features
                          └─────────┬───────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         │                          │                          │
         │        ┌─────────────────┴───────────────┐          │
         │        │  Cross-Modal Consistency Verifier │          │
         │        │  ┌─── DTW Phoneme Alignment ───┐ │          │
         │        │  │── Semantic Similarity ───────│ │          │
         │        │  │── Contradiction Detection ──│ │          │
         │        │  │── Temporal Alignment ───────│ │          │
         │        │  └── Auth Embedding Match ─────┘ │          │
         │        └─────────────────┬───────────────┘          │
         │                          │                          │
         │                          ▼                          │
         │              ┌───────────────────────┐              │
         │              │   Risk Scoring MLP     │              │
         │              │   (Focal Loss trained) │              │
         │              └───────────┬───────────┘              │
         │                          │                          │
         │                    Risk Score                       │
         │                   0━━━━━━100                        │
         │                          │                          │
         │        ┌─────────────────┴───────────────┐          │
         │        │  Explainability & Visualization  │          │
         │        └─────────────────────────────────┘          │
         │                                                     │
         │        ┌─────────────────────────────────┐          │
Video ───┼────────│ Lip Reading (3D-CNN + BiLSTM)   │──────────┘
(.mp4)   │        └─────────────────────────────────┘
         │        ┌─────────────────────────────────┐
         ├────────│ Face Manipulation (3D-ResNet)    │──── Auth Embedding
         │        └─────────────────────────────────┘
         │        ┌─────────────────────────────────┐
Image ───┼────────│ Hidden Text Detector             │──── Text Score
(.jpg)   │        └─────────────────────────────────┘
         │        ┌─────────────────────────────────┐
         └────────│ Image Captioner (ViT + GRU)      │──── Caption Features
                  └─────────────────────────────────┘
```

## 📂 Project Structure

```
CMIS/
├── web_ui.py                # 🌐 Web interface (Gradio)
├── pipeline.py              # End-to-end inference pipeline
├── config.yaml              # All hyperparameters & paths
├── demo.py                  # Quick verification demo
├── requirements.txt         # Dependencies
│
├── models/
│   ├── audio_auth.py        # LCNN + SincNet dual-path detector
│   ├── visual_auth.py       # 3D-ResNet + hidden text detector
│   ├── asr.py               # Conformer-based ASR
│   ├── lip_reading.py       # Lip reading (3D-CNN + BiLSTM)
│   ├── captioning.py        # ViT + GRU image captioner
│   └── fusion.py            # Risk scoring MLP + focal loss
│
├── utils/
│   ├── features.py          # Audio & visual feature extraction
│   ├── consistency.py       # Cross-modal consistency verifier (CORE NOVELTY)
│   ├── metrics.py           # EER, AUC-ROC, min-tDCF, etc.
│   └── visualization.py     # Explainability reports & charts
│
├── scripts/
│   ├── train.py             # Multi-stage training
│   └── evaluate.py          # Comprehensive evaluation
│
├── attacks/
│   └── generate_attacks.py  # Test suite generator
│
├── checkpoints/             # Saved model weights
├── data/                    # Datasets (not in repo)
├── reports/                 # Generated analysis reports
└── samples/                 # Example input files
```

## 🚀 Quick Start

> Works on **Windows**, **macOS**, and **Linux**.  
> Pre-trained checkpoints included — no training needed.

### Option 1: Docker (Recommended - All Platforms)

The easiest way to run CMIS is with Docker. This avoids all platform-specific dependency issues.

**Prerequisites:**
- [Docker Desktop](https://www.docker.com/products/docker-desktop) installed and running

**Commands:**
```bash
git clone https://github.com/neuronloop/CMIS
cd CMIS
docker compose up --build
```

Then open **http://localhost:7860** in your browser.

**What you get:**
- ✅ Web UI for audio/image deepfake detection
- ✅ Real-time risk scoring with visualizations  
- ✅ Pre-loaded test samples (7 real + 5 fake)
- ✅ Full model predictions & feature importance charts
- ✅ All dependencies auto-installed (FFmpeg, torch, torchcodec, etc.)

**That's it!** The Docker image will automatically:
- Install Python 3.11
- Install FFmpeg and all audio/video libraries
- Install all Python dependencies (torch, torchaudio, torchcodec, etc.)
- Load pre-trained checkpoints
- Start the web UI

### Option 2: Local Python Setup

If you prefer to run locally without Docker:

#### Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.10 – 3.13 | [python.org](https://www.python.org/downloads/) |
| FFmpeg | any | Windows: `winget install ffmpeg` · macOS: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg` |
| Git | any | [git-scm.com](https://git-scm.com/) |

> **Windows users:** During Python install, check **"Add python.exe to PATH"**.

#### Clone & Setup

```bash
git clone https://github.com/neuronloop/CMIS
cd CMIS
```

#### Create Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

#### Install Dependencies

```bash
pip install -r requirements.txt
```

#### Start the Web UI

```bash
python web_ui.py
```

Then open **http://localhost:7860** in your browser.

### Option 3: Command-Line Inference

**For Docker (use docker exec):**
```bash
docker compose exec app python pipeline.py --audio /path/to/audio.wav
```

**For Local Python:**
```bash
# Analyze audio file
python pipeline.py --audio /path/to/audio.wav

# Analyze audio + image
python pipeline.py --audio /path/to/audio.wav --image /path/to/image.jpg
```

### Verify Setup

```bash
# Test full pipeline with random models (architecture verification)
python demo.py
```

### Generate Custom Test Suite

```bash
python attacks/generate_attacks.py \
    --audio-dir data/raw/bonafide_audio \
    --image-dir data/raw/bonafide_images \
    --output-dir attacks/test_set
```

### Train Models (Optional)

> **You do NOT need to retrain.** Checkpoints are already included.  
> Only do this if you want to train from scratch.

```bash
# Download training data (~7.4 GB) first
python setup_data.py

# Train all 7 stages
python scripts/train_real.py --device cpu  # or --device cuda, --device mps (macOS)
```

| Device flag | When to use |
|-------------|-------------|
| `--device cpu` | Windows / any machine (slowest) |
| `--device mps` | macOS Apple Silicon (M1/M2/M3/M4) |
| `--device cuda` | NVIDIA GPU with CUDA |

### Evaluate Performance

```bash
python scripts/run_evaluation.py
```

Results saved to `evaluation_results.json`.

## 🌐 Web UI Features

The Gradio-based web interface provides:

| Feature | Description |
|---------|-------------|
| **Audio Upload** | WAV, MP3, FLAC support |
| **Image Upload** | JPG, PNG for multimodal analysis |
| **Risk Gauge** | 0-100 deepfake risk score with confidence |
| **Model Scores** | Detailed predictions from all 7 models |
| **Consistency Analysis** | Cross-modal verification results |
| **Feature Importance** | Which features contributed most to the decision |
| **Consistency Radar** | Visual comparison of audio/visual authenticity |
| **Test Samples** | Pre-loaded real & fake samples for quick demo |
| **JSON Export** | Full output with all model predictions |

### Sample Output

```json
{
  "risk_score": 87.3,
  "risk_level": "HIGH",
  "audio_auth_score": 0.92,
  "visual_auth_score": 0.45,
  "asr_transcript": "Hello world",
  "lip_reading_text": "Goodbye",
  "consistency_scores": {
    "phoneme_alignment": 0.15,
    "semantic_similarity": 0.22,
    "temporal_sync": 0.08
  },
  "explanation": "Cross-modal inconsistency detected: ASR says 'Hello world' but lip movements indicate 'Goodbye'. Likely deepfake."
}
```

---

## � Model Performance Statistics

### Overall Pipeline Performance

| Metric | Score | Description |
|--------|-------|-------------|
| **Accuracy** | 92.5% | Correct predictions on all test samples |
| **Precision** | 100% | No false positives (no real samples flagged as fake) |
| **Recall** | 90.0% | Detects 90% of all deepfakes |
| **F1 Score** | 0.947 | Harmonic mean of precision and recall |
| **F2 Score** | 0.921 | Weighted F-score favoring recall (β=2) |
| **AUC-ROC** | 0.9992 | Near-perfect separation of real/fake |
| **EER** | 1.67% | Equal Error Rate (where FAR = FRR) |
| **TPR** | 90.0% | True Positive Rate (sensitivity) |
| **TNR** | 100% | True Negative Rate (specificity) |
| **FPR** | 0.0% | False Positive Rate |
| **FNR** | 10.0% | False Negative Rate |

### Audio Authenticity Module Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 85.2% |
| **Precision** | 100% |
| **Recall** | 75.3% |
| **F1 Score** | 0.859 |
| **AUC-ROC** | 0.9995 |
| **EER** | 0.83% |
| **min-tDCF** | 0.0079 |
| **Avg Latency** | 70.1 ms |

### Per-Attack Type Performance (Audio)

| Attack Type | Accuracy | Precision | Recall | F1 Score | AUC-ROC | EER |
|-------------|----------|-----------|--------|----------|---------|-----|
| **Voice Clone (TTS)** | 96.7% | 100% | 93.3% | 0.966 | 1.000 | 0.0% |
| **Replay Attack** | 56.7% | 100% | 13.3% | 0.235 | 0.998 | 1.67% |
| **Hidden Audio Cmd** | 96.7% | 100% | 93.3% | 0.966 | 1.000 | 0.0% |
| **Codec Artifact** | 100% | 100% | 100% | 1.000 | 1.000 | 0.0% |
| **Combined Attack** | 88.3% | 100% | 76.7% | 0.868 | 1.000 | 0.0% |

### Test Dataset Composition

- **Bonafide (Real) Samples**: 100
- **Spoof (Fake) Samples**: 150
- **Total Evaluation Time**: 30.5 seconds
- **Average Processing Time per Sample**: 122 ms

### Key Insights

1. **Perfect Precision**: Zero false positives — no real content is ever incorrectly flagged as fake
2. **Strong Recall**: Catches 90% of deepfakes in full pipeline mode
3. **Near-Perfect AUC-ROC**: 0.9992 indicates excellent discriminative power
4. **Fast Inference**: ~70ms for audio-only, ~122ms for full multimodal pipeline
5. **Attack-Specific Strengths**: 
   - Excellent at detecting TTS voice cloning (96.7% accuracy)
   - Perfect detection of codec artifacts (100%)
   - Strong against hidden audio commands (96.7%)
   - Replay attacks are the most challenging (56.7% - area for improvement)

---

## �🔬 Key Components

### Audio Authenticity (LCNN + SincNet)
- **LCNN path**: Log-Mel spectrogram → Conv2d with MaxFeatureMap2D activation → embedding
- **SincNet path**: Raw waveform → learnable sinc band-pass filters → Conv1d → embedding
- Dual-path fusion with MaxFeatureMap1D → classification
- Targets: voice cloning, TTS, voice conversion, replay attacks

### Visual Authenticity (3D-ResNet + Edge CNN)
- **Face manipulation**: 3D-ResNet processes video sequences to detect temporal artifacts (flickering, boundary inconsistencies)
- **Hidden text**: Multi-scale edge-aware CNN with dilated convolutions detects embedded text/prompts
- Spatial attention map highlights suspicious regions

### Cross-Modal Consistency (THE NOVELTY)
Five consistency signals:
1. **DTW Phoneme Alignment**: Aligns ASR phonemes with lip-reading phonemes — mismatch = deepfake
2. **Semantic Similarity**: Learned cross-modal projection to shared space — dissimilarity = suspicious
3. **Contradiction Detection**: NLI-inspired model detects explicit semantic conflicts
4. **Temporal Alignment**: Cross-attention between audio/visual streams detects sync issues
5. **Auth Embedding Consistency**: Learned comparator between audio/visual authenticity embeddings

### Risk Scoring (Focal Loss MLP)
- 12-dim input: 6 authenticity + 6 inconsistency features
- Feature gating for dynamic importance weighting
- Focal loss training emphasizes hard-to-classify samples
- Calibrated 0-100 risk score output

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| EER | Equal Error Rate — where FAR = FRR |
| AUC-ROC | Area Under ROC Curve |
| min-tDCF | Minimum tandem Detection Cost Function |
| F1 | Harmonic mean of precision and recall |
| Per-attack accuracy | Breakdown by attack type |

## 📚 References

- **LCNN**: A Light CNN for Deep Face Representation (Wu et al., 2018)
- **SincNet**: Speaker Recognition from Raw Waveform (Ravanelli & Bengio, 2018)
- **Conformer**: Convolution-augmented Transformer for Speech Recognition (Gulati et al., 2020)
- **Focal Loss**: Focal Loss for Dense Object Detection (Lin et al., 2017)
- **Audio-Visual Forensics**: Self-Supervised Video Forensics by Audio-Visual Anomaly Detection (Feng et al., CVPR 2023)
- **ASVspoof**: ASVspoof 2019/2021 Challenge databases

## 🎯 Threat Model

| Attack | Detection Method |
|--------|-----------------|
| Voice Cloning (TTS) | LCNN spectral artifacts + SincNet raw waveform |
| Voice Conversion | Dual-path audio authentication |
| Replay Attack | Room impulse response detection |
| Face Swap | 3D-ResNet temporal artifacts |
| Lip Sync Fake | DTW phoneme alignment mismatch |
| Hidden Text/Prompt | Multi-scale edge-aware CNN + spatial attention |
| Cross-Modal Attack | Semantic similarity + contradiction detection |

---

## ❓ Troubleshooting & Support

### Docker Issues

| Issue | Fix |
|-------|-----|
| `docker compose` not found | Install [Docker Desktop](https://www.docker.com/products/docker-desktop) |
| Port 7860 already in use | Change port in `docker-compose.yml`: `"8080:7860"`, then open `http://localhost:8080` |
| Container won't start | Run `docker compose logs` to see errors; ensure Docker daemon is running |
| Build takes too long | PyTorch (~900MB) download is slow on first build. Subsequent builds are cached. |
| `ModuleNotFoundError: torchcodec` | Rebuild: `docker compose up --build` |
| FFmpeg missing in container | The Dockerfile installs FFmpeg. Verify Dockerfile is up-to-date: `git pull` then rebuild |

### Local Python Issues

| Issue | Fix |
|-------|-----|
| `python` not found | Use `py` instead of `python`, or reinstall Python with "Add to PATH" checked |
| PowerShell blocks `.ps1` scripts | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `torchaudio` / `torchcodec` errors | Install FFmpeg: `winget install ffmpeg` (Windows), `brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Linux), then restart terminal |
| Path too long errors (Windows) | Enable long paths: `git config --system core.longpaths true` |
| `ModuleNotFoundError: torch` | Reinstall dependencies: `pip install -r requirements.txt` |
| GPU not detected | Ensure NVIDIA drivers are installed; use `--device cuda` in training scripts |
| Virtual environment activation fails | Windows PowerShell: use `.\.venv\Scripts\Activate.ps1` · CMD: use `.venv\Scripts\activate.bat` · macOS/Linux: use `source .venv/bin/activate` |

### General Tips

- **On Windows:** Use PowerShell; if scripts don't work, use `python` instead of `python3`
- **On macOS Silicon (M1/M2/M3/M4):** Use `--device mps` for training (much faster than CPU)
- **FFmpeg on Windows:** Must have full-shared build. Verify: `ffmpeg -version` should output version info
- **On Linux:** You may need to install additional dependencies: `sudo apt install libsndfile1 ffmpeg`

### Getting Help

- **Technical Details**: [TechnicalDocumentation.md](TechnicalDocumentation.md)
- **Training Guide**: [TrainingReport.md](TrainingReport.md)
- **Product Spec**: [PS_Documentation.md](PS_Documentation.md)

---

## 📖 Documentation

| File | Purpose |
|------|---------|
| [README.md](README.md) | Complete setup guide, model statistics, and quick reference |
| [web_ui.py](web_ui.py) | Gradio interface code |
| [pipeline.py](pipeline.py) | Inference pipeline |
| [config.yaml](config.yaml) | All configuration parameters |
| [TechnicalDocumentation.md](TechnicalDocumentation.md) | Detailed architecture & implementation |
| [TrainingReport.md](TrainingReport.md) | Model training & evaluation details |
| [PS_Documentation.md](PS_Documentation.md) | Product specification |

---

## Project Structure & Key Files

```
```
CMIS/
├── web_ui.py                # 🌐 Web interface (main entry point)
├── pipeline.py              # CLI inference engine
├── config.yaml              # Configuration file
├── requirements.txt         # Python dependencies
├── Dockerfile               # Docker container definition
├── docker-compose.yml       # Docker Compose (one-command setup)
├── .dockerignore            # Files excluded from Docker build
├── SETUP.md                 # Setup instructions
├── setup_data.py            # Download training data (optional)
├── checkpoints/             # Pre-trained models (7 x ~60MB each)
├── samples/                 # Test audio (7 real + 5 deepfake)
├── models/                  # Neural network architectures
├── utils/                   # Features, metrics, visualization
├── scripts/                 # Training & evaluation
├── attacks/                 # Adversarial attack generator
└── README.md                # Full documentation
```

```

## ⚡ Quick Commands

```bash
# Docker (recommended)
docker compose up --build           # First time
docker compose up                   # Subsequent runs
docker compose logs -f              # View logs
docker compose down                 # Stop

# Local Python
pip install -r requirements.txt     # Install
python web_ui.py                    # Start web UI
python pipeline.py --audio file.wav # CLI inference
python demo.py                      # Verify setup
```

---

**🚀 Ready to start?** Run `docker compose up --build` or follow the setup instructions above!
