"""
CMIS - Feature Extraction Utilities
====================================
Audio: Spectrogram, Log-Mel, MFCC, LFCC, phase features
Visual: Face detection/cropping, frame extraction, mouth ROI
"""

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
import cv2
from pathlib import Path
from typing import Optional, Tuple, Union


# ──────────────────────────────────────────────────────
# Audio Feature Extractor
# ──────────────────────────────────────────────────────

class AudioFeatureExtractor:
    """Extract various audio features for deepfake detection.

    Supports:
      - Raw waveform (for SincNet path)
      - Log-Mel spectrogram (for LCNN path)
      - MFCC
      - LFCC (Linear Frequency Cepstral Coefficients)
      - Phase-based features
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        n_mels: int = 80,
        n_mfcc: int = 40,
        win_length: int = 400,
        max_duration: float = 10.0,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.win_length = win_length
        self.max_samples = int(max_duration * sample_rate)

        # Pre-build torchaudio transforms
        self.mel_spec = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            win_length=win_length,
            power=2.0,
        )
        self.mfcc_transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "hop_length": hop_length,
                "n_mels": n_mels,
            },
        )

    def load_audio(
        self, path: Union[str, Path], target_sr: Optional[int] = None
    ) -> torch.Tensor:
        """Load audio file and resample if needed. Returns (1, num_samples)."""
        waveform, sr = torchaudio.load(str(path))
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Resample
        target_sr = target_sr or self.sample_rate
        if sr != target_sr:
            resampler = T.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)
        # Truncate or pad to max duration
        if waveform.shape[1] > self.max_samples:
            waveform = waveform[:, : self.max_samples]
        elif waveform.shape[1] < self.max_samples:
            pad_len = self.max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
        return waveform

    def extract_raw_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return normalised raw waveform for SincNet path.
        Input:  (1, T) or (T,)
        Output: (1, T)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        # Peak normalisation
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak
        return waveform

    def extract_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Log-Mel spectrogram for LCNN path.
        Input:  (1, T)
        Output: (1, n_mels, time_frames)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.mel_spec(waveform)
        log_mel = torch.log(mel + 1e-9)
        return log_mel

    def extract_mfcc(self, waveform: torch.Tensor) -> torch.Tensor:
        """MFCC features with delta and delta-delta.
        Output: (3, n_mfcc, time_frames)  — stacked static + Δ + ΔΔ
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mfcc = self.mfcc_transform(waveform)  # (1, n_mfcc, T)
        delta = torchaudio.functional.compute_deltas(mfcc)
        delta2 = torchaudio.functional.compute_deltas(delta)
        return torch.cat([mfcc, delta, delta2], dim=0)  # (3, n_mfcc, T)

    def extract_lfcc(
        self, waveform: torch.Tensor, num_ceps: int = 20
    ) -> torch.Tensor:
        """Linear Frequency Cepstral Coefficients (LFCC).
        Uses linear-spaced filterbank instead of mel-spaced.
        Output: (1, num_ceps, time_frames)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Compute STFT
        stft = torch.stft(
            waveform.squeeze(0),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length),
            return_complex=True,
        )
        power = stft.abs().pow(2)  # (freq_bins, time_frames)

        # Linear filterbank
        freq_bins = power.shape[0]
        num_filters = self.n_mels
        filterbank = self._linear_filterbank(freq_bins, num_filters)
        filtered = torch.matmul(filterbank, power)  # (num_filters, T)
        log_filtered = torch.log(filtered + 1e-9)

        # DCT to get cepstral coefficients
        lfcc = self._dct(log_filtered, num_ceps)  # (num_ceps, T)
        return lfcc.unsqueeze(0)  # (1, num_ceps, T)

    def extract_phase_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract instantaneous phase and group delay features.
        These are powerful for detecting phase artefacts in synthesised speech.
        Output: (2, freq_bins, time_frames) — [inst_phase, group_delay]
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        stft = torch.stft(
            waveform.squeeze(0),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length),
            return_complex=True,
        )
        # Instantaneous phase
        phase = torch.angle(stft)  # (freq_bins, T)

        # Group delay: derivative of phase w.r.t. frequency
        group_delay = torch.diff(phase, dim=0)
        # Pad to keep same size
        group_delay = torch.nn.functional.pad(group_delay, (0, 0, 0, 1))

        return torch.stack([phase, group_delay], dim=0)  # (2, F, T)

    # ── private helpers ──

    def _linear_filterbank(
        self, freq_bins: int, num_filters: int
    ) -> torch.Tensor:
        """Create a linear-spaced filterbank matrix."""
        bank = torch.zeros(num_filters, freq_bins)
        points = torch.linspace(0, freq_bins - 1, num_filters + 2).long()
        for i in range(num_filters):
            start, centre, end = points[i], points[i + 1], points[i + 2]
            # Rising slope
            if centre > start:
                bank[i, start:centre] = torch.linspace(0, 1, centre - start)
            # Falling slope
            if end > centre:
                bank[i, centre:end] = torch.linspace(1, 0, end - centre)
        return bank

    @staticmethod
    def _dct(x: torch.Tensor, num_ceps: int) -> torch.Tensor:
        """Type-II DCT (used for cepstral coefficients)."""
        N = x.shape[0]
        n = torch.arange(N, dtype=x.dtype, device=x.device).unsqueeze(1)
        k = torch.arange(num_ceps, dtype=x.dtype, device=x.device).unsqueeze(0)
        dct_matrix = torch.cos(np.pi / N * (n + 0.5) * k)  # (N, num_ceps)
        return torch.matmul(dct_matrix.T, x)  # (num_ceps, T)


# ──────────────────────────────────────────────────────
# Visual Feature Extractor
# ──────────────────────────────────────────────────────

class VisualFeatureExtractor:
    """Extract visual features: faces, mouth ROIs, frames, and hidden text regions.

    Works with both images and video files.
    """

    def __init__(
        self,
        image_size: int = 224,
        face_size: int = 112,
        fps: int = 25,
        max_frames: int = 250,
    ):
        self.image_size = image_size
        self.face_size = face_size
        self.fps = fps
        self.max_frames = max_frames

        # Haar cascade for face detection (ships with OpenCV)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.mouth_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml"
        )

    # ── Frame Extraction ──

    def load_video_frames(
        self, path: Union[str, Path]
    ) -> np.ndarray:
        """Extract frames from video at self.fps rate.
        Returns: (num_frames, H, W, 3) uint8 array.
        """
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(video_fps / self.fps))

        frames = []
        idx = 0
        while len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(
                    frame_rgb, (self.image_size, self.image_size)
                )
                frames.append(frame_resized)
            idx += 1
        cap.release()
        return np.array(frames) if frames else np.zeros((0, self.image_size, self.image_size, 3), dtype=np.uint8)

    def load_image(self, path: Union[str, Path]) -> np.ndarray:
        """Load a single image. Returns (H, W, 3) uint8."""
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Cannot open image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size))
        return img

    # ── Face Detection & Cropping ──

    def detect_faces(
        self, image: np.ndarray
    ) -> list:
        """Detect faces in an image. Returns list of (x, y, w, h) tuples."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return [tuple(f) for f in faces] if len(faces) > 0 else []

    def crop_face(
        self, image: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """Crop and resize the face region.
        If bbox is None, detects the largest face automatically.
        Returns: (face_size, face_size, 3) uint8
        """
        if bbox is None:
            faces = self.detect_faces(image)
            if not faces:
                # Return a centre crop as fallback
                h, w = image.shape[:2]
                cs = min(h, w)
                y_start = (h - cs) // 2
                x_start = (w - cs) // 2
                crop = image[y_start : y_start + cs, x_start : x_start + cs]
                return cv2.resize(crop, (self.face_size, self.face_size))
            # Pick largest face
            bbox = max(faces, key=lambda f: f[2] * f[3])

        x, y, w, h = bbox
        # Add margin
        margin = int(0.2 * max(w, h))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)
        face = image[y1:y2, x1:x2]
        return cv2.resize(face, (self.face_size, self.face_size))

    def extract_mouth_roi(
        self, image: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """Extract the mouth region of interest from a face image.
        Returns: (64, 128, 3) uint8 — mouth ROI
        """
        face = self.crop_face(image, bbox)
        # The mouth is typically in the lower 40% of the face
        h, w = face.shape[:2]
        mouth_region = face[int(0.6 * h) :, int(0.2 * w) : int(0.8 * w)]
        return cv2.resize(mouth_region, (128, 64))

    def extract_faces_from_video(
        self, frames: np.ndarray
    ) -> np.ndarray:
        """Extract face crops from video frames.
        Returns: (num_frames, face_size, face_size, 3) uint8
        """
        face_crops = []
        for frame in frames:
            face_crops.append(self.crop_face(frame))
        return np.array(face_crops)

    def extract_mouths_from_video(
        self, frames: np.ndarray
    ) -> np.ndarray:
        """Extract mouth ROIs from video frames.
        Returns: (num_frames, 64, 128, 3)
        """
        mouths = []
        for frame in frames:
            mouths.append(self.extract_mouth_roi(frame))
        return np.array(mouths)

    # ── Hidden Text Detection ──

    def detect_hidden_text_regions(
        self, image: np.ndarray
    ) -> dict:
        """Detect regions that may contain hidden or low-contrast text.
        Uses edge detection + connected component analysis.

        Returns: dict with keys:
            - 'suspicious_regions': list of (x, y, w, h) bounding boxes
            - 'edge_density': float — overall edge density (high → more text-like content)
            - 'low_contrast_score': float — measure of low-contrast content
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # --- Edge-based text detection ---
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        edge_density = edges.sum() / (edges.shape[0] * edges.shape[1] * 255)

        # Morphological closing to connect text-like structures
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        # Find connected components (potential text blocks)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        suspicious = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / max(h, 1)
            area = w * h
            # Text-like regions: wide, not too tall, decent area
            if 1.5 < aspect_ratio < 20 and area > 200:
                suspicious.append((x, y, w, h))

        # --- Low-contrast analysis ---
        # Check for content that's similar to background (hidden prompts)
        local_std = cv2.GaussianBlur(gray.astype(np.float32), (21, 21), 0)
        global_mean = gray.mean()
        low_contrast_mask = np.abs(gray.astype(np.float32) - global_mean) < 15
        low_contrast_score = low_contrast_mask.sum() / low_contrast_mask.size

        return {
            "suspicious_regions": suspicious,
            "edge_density": float(edge_density),
            "low_contrast_score": float(low_contrast_score),
        }

    # ── Tensor Conversion ──

    @staticmethod
    def to_tensor(
        image: np.ndarray, normalize: bool = True
    ) -> torch.Tensor:
        """Convert (H, W, C) uint8 numpy image to (C, H, W) float tensor."""
        t = torch.from_numpy(image).permute(2, 0, 1).float()
        if normalize:
            t = t / 255.0
            # ImageNet normalisation
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            t = (t - mean) / std
        return t

    @staticmethod
    def frames_to_tensor(
        frames: np.ndarray, normalize: bool = True
    ) -> torch.Tensor:
        """Convert (T, H, W, C) uint8 frames to (C, T, H, W) float tensor."""
        t = torch.from_numpy(frames).permute(3, 0, 1, 2).float()
        if normalize:
            t = t / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
            t = (t - mean) / std
        return t
