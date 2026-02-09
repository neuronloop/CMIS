# CMIS — Setup Instructions

> **Note:** This file has been moved and merged into the main README.

## ⚡ Quick Start

All setup instructions, documentation, and model statistics are now in the main README file:

**📖 [View Complete Documentation](CMIS/README.md)**

### Quick Commands

From the `CMIS` directory:

```bash
# Navigate to CMIS directory
cd CMIS

# Docker (Recommended)
docker compose up --build

# Local Python
pip install -r requirements.txt
python web_ui.py
```

---

**The CMIS folder is now the project root.** All files (docker-compose.yml, Dockerfile, setup_data.py, etc.) have been moved there for easier project management.

For complete setup instructions, troubleshooting, and model performance statistics, please see [CMIS/README.md](CMIS/README.md).

### 1. Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.10 – 3.13 | [python.org](https://www.python.org/downloads/) |
| FFmpeg | any | Windows: `winget install ffmpeg` · macOS: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg` |
| Git | any | [git-scm.com](https://git-scm.com/) |

> **Windows users:** During Python install, check **"Add python.exe to PATH"**.

### 2. Clone & Setup

```bash
git clone https://github.com/neuronloop/CMIS
cd CMIS
```

### Create Virtual Environment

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

### Install Dependencies

```bash
pip install -r CMIS/requirements.txt
```

---

## 3. Run the Web UI (Local or Docker)

### Via Docker (Recommended)
```bash
docker compose up
```

### Via Local Python
```bash
cd CMIS
python web_ui.py
```

Opens at **http://localhost:7860** in your browser.

### What You Can Do:
- Upload any `.wav` / `.flac` / `.mp3` audio file
- Use **pre-loaded test samples** (7 real + 5 fake) from the dropdown
- View **risk gauge**, feature importance charts, consistency radar
- See **full JSON output** with all scores and model predictions

---

## 4. Run CLI Inference

**Local setup only** (for Docker, use `docker exec`):

```bash
# Via local Python
cd CMIS

# Analyze a single audio file
python pipeline.py --audio path/to/audio.wav

# Analyze audio + image together
python pipeline.py --audio path/to/audio.wav --image path/to/image.jpg
```

---

## 5. Run Evaluation (compute P/R/F1/AUC-ROC)

> **Requires training data.** Run `python setup_data.py` from the repo root first.

```bash
# Via local Python
cd CMIS
python scripts/run_evaluation.py
```

Results → `evaluation_results.json`

---

## 6. Retrain Models (optional)

> **You do NOT need to retrain.** Checkpoints are already in `CMIS/checkpoints/`.  
> Only do this if you want to train from scratch.

### Download training data (~7.4 GB)

From the repo root:

```bash
python setup_data.py
```

### Train all 7 stages

```bash
cd CMIS
python scripts/train_real.py --device cpu
```

| Device flag | When to use |
|-------------|-------------|
| `--device cpu` | Windows / any machine (slowest) |
| `--device mps` | macOS Apple Silicon (M1/M2/M3/M4) |
| `--device cuda` | NVIDIA GPU with CUDA |

---

## 7. Troubleshooting

### Docker Issues

| Issue | Fix |
|-------|-----|
| `docker compose` not found | Install [Docker Desktop](https://www.docker.com/products/docker-desktop) |
| Port 7860 already in use | Change port in `docker-compose.yml`: `"8080:7860"`, then open `http://localhost:8080` |
| Container won't start | Run `docker compose logs` to see errors; ensure Docker daemon is running |
| Build takes too long | PyTorch (~900MB) download is slow on first build. Subsequent builds are cached. |
| `ModuleNotFoundError: torchcodec` | This should not happen with Docker. Rebuild: `docker compose up --build` |
| FFmpeg missing in container | The Dockerfile installs FFmpeg. If missing, verify your Dockerfile is up-to-date: `git pull` |

### Local Python Issues

| Issue | Fix |
|-------|-----|
| `python` not found | Use `py` instead of `python`, or reinstall Python with "Add to PATH" checked |
| PowerShell blocks `.ps1` scripts | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `torchaudio` / `torchcodec` errors | Install FFmpeg: `winget install ffmpeg` (Windows), `brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Linux), then restart terminal |
| Path too long errors | Enable long paths: `git config --system core.longpaths true` |
| `ModuleNotFoundError: torch` | Reinstall dependencies: `pip install -r CMIS/requirements.txt` |
| GPU not detected | Ensure NVIDIA drivers are installed; use `--device cuda` in training scripts |

### General Tips

- **On Windows:** Use PowerShell; if scripts don't work, use `python` instead of `python3`
- **On macOS Silicon (M1/M2/M3/M4):** Use `--device mps` for training (much faster than CPU)
- **FFmpeg on Windows:** Must have full-shared build. Verify: `ffmpeg -version` should output version info

---



---

## 9. Quick Reference

| Task | Docker | Local Python |
|------|--------|-----|
| **Setup** | `docker compose up --build` | `pip install -r CMIS/requirements.txt` |
| **Run UI** | `docker compose up` | `python CMIS/web_ui.py` |
| **Stop** | `Ctrl+C` or `docker compose down` | `Ctrl+C` |
| **Train** | Use `docker exec` or add to Dockerfile | `python CMIS/scripts/train_real.py --device cpu` |
| **Evaluate** | Use `docker exec` or add to Dockerfile | `python CMIS/scripts/run_evaluation.py` |

---

## 10. Troubleshooting Guide

**Problem:** `ModuleNotFoundError: torchcodec`
- **Docker:** Should not happen. Try `docker compose up --build`
- **Local:** Install FFmpeg, then `pip install torchcodec`

**Problem:** Port 7860 already in use
- Edit `docker-compose.yml`: change `"7860:7860"` to `"8080:7860"`
- Then open `http://localhost:8080`

**Problem:** Build takes very long
- PyTorch is ~900MB. First build takes time, subsequent builds are fast.
- Normal: 10-30 min depending on internet speed

**Problem:** FFmpeg not found (Local Python only)
- Windows: `winget install ffmpeg`
- macOS: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg`
- Then restart your terminal

---

## 11. What's Included

✅ 7 pre-trained models (audio auth, visual auth, ASR, lip reader, image captioner, consistency checker, risk scorer)  
✅ Test samples (7 real + 5 deepfake audio files)  
✅ Complete pipeline (audio → analysis → risk score)  
✅ Web UI (Gradio) + CLI interface  
✅ Docker setup for cross-platform compatibility  
✅ Evaluation & training scripts (if you want to retrain)  

---

## 12. Need More Help?

- **First time?** Start with Docker → `docker compose up --build`
- **FFmpeg issues?** Install it system-wide, then restart terminal
- **Docker won't start?** Ensure Docker Desktop is running
- **Model not found?** Check `CMIS/checkpoints/` directory exists
- **Still stuck?** Run `docker compose logs` for detailed error output

