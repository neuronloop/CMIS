"""
CMIS - End-to-End Inference Pipeline
=======================================
Orchestrates all models from raw input → risk report.

Supports three input modalities (any combination):
    - Audio only
    - Image only
    - Audio + Video (full multimodal)
"""

import os
import yaml
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Any

from utils.features import AudioFeatureExtractor, VisualFeatureExtractor
from models.audio_auth import AudioAuthenticityDetector
from models.visual_auth import VisualAuthenticityDetector
from models.asr import ConformerASR
from models.lip_reading import LipReadingModel
from models.captioning import ImageCaptioner
from models.fusion import RiskScoringMLP
from utils.consistency import CrossModalConsistencyVerifier


# ──────────────────────────────────────────────────────
# Risk Level Classification
# ──────────────────────────────────────────────────────

RISK_LEVELS = {
    "low": {"min": 0, "max": 30, "color": "green", "label": "LOW RISK"},
    "medium": {"min": 30, "max": 60, "color": "yellow", "label": "MEDIUM RISK"},
    "high": {"min": 60, "max": 80, "color": "orange", "label": "HIGH RISK"},
    "critical": {"min": 80, "max": 100, "color": "red", "label": "CRITICAL RISK"},
}


def get_risk_level(score: float) -> Dict[str, Any]:
    """Classify a 0-100 risk score into a named level."""
    for level, info in RISK_LEVELS.items():
        if info["min"] <= score < info["max"]:
            return {"level": level, **info, "score": score}
    return {"level": "critical", **RISK_LEVELS["critical"], "score": score}


# ──────────────────────────────────────────────────────
# CMIS Pipeline
# ──────────────────────────────────────────────────────

class CMISPipeline:
    """Cross-Modal Inconsistency Shield — Full Inference Pipeline.

    Usage:
        pipeline = CMISPipeline("config.yaml")
        pipeline.load_checkpoints("checkpoints/")
        result = pipeline.analyze(audio_path="test.wav", video_path="test.mp4")
        print(result["risk_level"], result["risk_score"])
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.device = self._resolve_device(self.config.get("device", "auto"))

        # Feature extractors
        self.audio_extractor = AudioFeatureExtractor(
            sample_rate=self.config["audio"]["sample_rate"],
            n_fft=self.config["audio"]["n_fft"],
            hop_length=self.config["audio"]["hop_length"],
            n_mels=self.config["audio"]["n_mels"],
            n_mfcc=self.config["audio"]["n_mfcc"],
        )
        self.visual_extractor = VisualFeatureExtractor(
            face_size=self.config["visual"]["face_size"],
            image_size=self.config["visual"]["image_size"],
            fps=self.config["visual"]["fps"],
            max_frames=self.config["visual"]["max_frames"],
        )

        # Models
        self._init_models()

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device_str)

    def _init_models(self):
        """Initialize all sub-models."""
        cfg = self.config

        # Audio Authenticity Detector
        self.audio_auth = AudioAuthenticityDetector(
            sample_rate=cfg["audio"]["sample_rate"],
            lcnn_embedding_dim=cfg["audio_auth"]["lcnn"]["embedding_dim"],
            sincnet_embedding_dim=cfg["audio_auth"]["sincnet"]["embedding_dim"],
            dropout=cfg["audio_auth"]["lcnn"]["dropout"],
            sincnet_filters=cfg["audio_auth"]["sincnet"]["num_filters"],
            sincnet_filter_lengths=cfg["audio_auth"]["sincnet"]["filter_lengths"],
            sincnet_pool_lengths=cfg["audio_auth"]["sincnet"]["max_pool_lengths"],
            fusion_dim=cfg["audio_auth"]["fusion_dim"],
        ).to(self.device)

        # Visual Authenticity Detector
        self.visual_auth = VisualAuthenticityDetector(
            face_embedding_dim=cfg["visual_auth"]["resnet3d"]["embedding_dim"],
            text_embedding_dim=cfg["visual_auth"]["hidden_text"]["embedding_dim"],
            num_frames=cfg["visual_auth"]["resnet3d"]["num_frames"],
            fusion_dim=cfg["visual_auth"]["fusion_dim"],
        ).to(self.device)

        # ASR
        self.asr = ConformerASR(
            input_dim=cfg["audio"]["n_mels"],
            vocab_size=cfg["asr"]["vocab_size"],
            d_model=cfg["asr"]["d_model"],
            num_heads=cfg["asr"]["num_heads"],
            num_layers=cfg["asr"]["num_encoder_layers"],
            conv_kernel_size=cfg["asr"]["conv_kernel_size"],
        ).to(self.device)

        # Lip Reading
        self.lip_reader = LipReadingModel(
            num_phonemes=cfg["lip_reading"]["num_phonemes"],
            d_model=cfg["lip_reading"]["d_model"],
            num_heads=cfg["lip_reading"]["num_heads"],
            num_layers=cfg["lip_reading"]["num_layers"],
        ).to(self.device)

        # Image Captioner
        self.captioner = ImageCaptioner(
            vit_dim=cfg["captioning"]["vit_dim"],
            hidden_dim=cfg["captioning"]["hidden_dim"],
            vocab_size=cfg["captioning"]["vocab_size"],
            max_seq_length=cfg["captioning"]["max_seq_length"],
        ).to(self.device)

        # Cross-Modal Consistency Verifier
        self.consistency = CrossModalConsistencyVerifier(
            asr_dim=cfg["asr"]["d_model"],
            lip_dim=cfg["lip_reading"]["d_model"],
            caption_dim=cfg["captioning"]["vit_dim"],
            audio_auth_dim=cfg["audio_auth"]["fusion_dim"],
            visual_auth_dim=cfg["visual_auth"]["fusion_dim"],
            dtw_weight=cfg["consistency"]["dtw_weight"],
            semantic_weight=cfg["consistency"]["semantic_weight"],
            contradiction_weight=cfg["consistency"]["contradiction_weight"],
            phoneme_mismatch_threshold=cfg["consistency"]["phoneme_mismatch_threshold"],
            semantic_similarity_threshold=cfg["consistency"]["semantic_similarity_threshold"],
        ).to(self.device)

        # Risk Scoring MLP
        self.risk_scorer = RiskScoringMLP(
            input_dim=cfg["fusion"]["input_dim"],
            hidden_dims=cfg["fusion"]["hidden_dims"],
            dropout=cfg["fusion"]["dropout"],
        ).to(self.device)

    def load_checkpoints(self, checkpoint_dir: str):
        """Load trained model weights from checkpoint directory."""
        # AudioAuthenticityDetector has lazy FC layers in SpectrogramLCNN —
        # run a dummy forward pass so PyTorch materializes the weight tensors
        # before we call load_state_dict.
        try:
            dummy_mel = torch.zeros(1, 1, 80, 251, device=self.device)
            dummy_raw = torch.zeros(1, 1, 40000, device=self.device)
            self.audio_auth.eval()
            with torch.no_grad():
                self.audio_auth(dummy_mel, dummy_raw)
        except Exception:
            pass  # lazy layers are initialized even if the forward fails

        model_files = {
            "audio_auth": self.audio_auth,
            "visual_auth": self.visual_auth,
            "asr": self.asr,
            "lip_reader": self.lip_reader,
            "captioner": self.captioner,
            "consistency": self.consistency,
            "risk_scorer": self.risk_scorer,
        }
        for name, model in model_files.items():
            path = os.path.join(checkpoint_dir, f"{name}.pt")
            if os.path.exists(path):
                state = torch.load(path, map_location=self.device, weights_only=True)
                model.load_state_dict(state)
                print(f"  ✓ Loaded {name} from {path}")
            else:
                print(f"  ⚠ No checkpoint for {name}, using random init")

    @torch.no_grad()
    def analyze(
        self,
        audio_path: Optional[str] = None,
        video_path: Optional[str] = None,
        image_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run full CMIS analysis on input(s).

        Args:
            audio_path: Path to audio file (.wav, .flac)
            video_path: Path to video file (.mp4, .avi)
            image_path: Path to image file (.jpg, .png)

        Returns:
            Comprehensive analysis dict with risk score, individual scores,
            and detailed explanations.
        """
        # Set all models to eval
        for model in [self.audio_auth, self.visual_auth, self.asr,
                      self.lip_reader, self.captioner, self.consistency,
                      self.risk_scorer]:
            model.eval()

        result = {
            "modalities_analyzed": [],
            "audio_analysis": None,
            "visual_analysis": None,
            "consistency_analysis": None,
        }

        auth_features = torch.zeros(1, 6, device=self.device)
        audio_auth_emb = None
        visual_auth_emb = None
        asr_encoder_out = None
        asr_global = None
        lip_features = None
        caption_features = None

        # ── Audio Analysis ──
        if audio_path is not None:
            result["modalities_analyzed"].append("audio")
            audio_result = self._analyze_audio(audio_path)
            result["audio_analysis"] = audio_result

            auth_features[0, 0] = audio_result["lcnn_score"]
            auth_features[0, 1] = audio_result["sincnet_score"]
            auth_features[0, 2] = audio_result["combined_score"]
            audio_auth_emb = audio_result["embedding"]
            asr_encoder_out = audio_result["asr_encoder_out"]
            asr_global = audio_result["asr_global"]

        # ── Visual Analysis ──
        if video_path is not None or image_path is not None:
            result["modalities_analyzed"].append("visual")
            visual_result = self._analyze_visual(video_path, image_path)
            result["visual_analysis"] = visual_result

            auth_features[0, 3] = visual_result.get("face_score", 0.0)
            auth_features[0, 4] = visual_result.get("text_score", 0.0)
            auth_features[0, 5] = visual_result.get("combined_score", 0.0)
            visual_auth_emb = visual_result.get("embedding")
            lip_features = visual_result.get("lip_features")
            caption_features = visual_result.get("caption_features")

        # ── Cross-Modal Consistency ──
        consistency_result = self.consistency(
            asr_encoder_out=asr_encoder_out,
            asr_global=asr_global,
            lip_features=lip_features,
            caption_features=caption_features,
            audio_auth_emb=audio_auth_emb,
            visual_auth_emb=visual_auth_emb,
        )
        result["consistency_analysis"] = {
            k: v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v
            for k, v in consistency_result.items()
            if k != "inconsistency_features"
        }

        inconsistency_features = consistency_result["inconsistency_features"]

        # ── Risk Scoring ──
        fusion_input = torch.cat([auth_features, inconsistency_features], dim=-1)
        risk_result = self.risk_scorer(fusion_input)

        risk_score = risk_result["risk_score"].item()
        risk_level = get_risk_level(risk_score)

        result["risk_score"] = risk_score
        result["risk_level"] = risk_level
        result["prediction"] = "ATTACK" if risk_result["prediction"].item() == 1 else "BENIGN"
        result["feature_importance"] = self.risk_scorer.get_feature_importance(fusion_input)

        return result

    def _analyze_audio(self, audio_path: str) -> Dict[str, Any]:
        """Run audio-specific analysis."""
        # Extract features
        waveform = self.audio_extractor.load_audio(audio_path)

        # ── Truncate / pad to training length (2.5 seconds) ──
        # The LCNN has a lazy FC whose shape was frozen during training
        # on 2.5-second clips (RealAudioAuthDataset.fixed_duration).
        # We must feed the exact same temporal size at inference so the
        # flattened dimension matches.
        TRAIN_SAMPLES = int(2.5 * self.config["audio"]["sample_rate"])  # 40 000
        if waveform.shape[-1] > TRAIN_SAMPLES:
            waveform = waveform[..., :TRAIN_SAMPLES]
        elif waveform.shape[-1] < TRAIN_SAMPLES:
            pad = TRAIN_SAMPLES - waveform.shape[-1]
            waveform = F.pad(waveform, (0, pad))

        mel_spec = self.audio_extractor.extract_log_mel(waveform)
        raw_wav = self.audio_extractor.extract_raw_waveform(waveform)

        # Move to device
        mel_spec = mel_spec.unsqueeze(0).to(self.device)  # (1, 1, n_mels, T)
        raw_wav = raw_wav.unsqueeze(0).to(self.device)     # (1, 1, T)

        # Audio authenticity
        auth_result = self.audio_auth(mel_spec, raw_wav)
        scores = self.audio_auth.get_authenticity_scores(mel_spec, raw_wav)

        # ASR transcription
        mel_for_asr = mel_spec.squeeze(1).transpose(1, 2)  # (1, T, n_mels)
        asr_log_probs, asr_encoder_out = self.asr(mel_for_asr)
        transcript = self.asr.decode_greedy(asr_log_probs)

        # Pool ASR encoder output for global embedding
        asr_global = asr_encoder_out.mean(dim=1)  # (1, d_model)

        return {
            "lcnn_score": scores["audio_spoof_score"],
            "sincnet_score": F.softmax(auth_result["logits"], dim=-1)[0, 1].item(),
            "combined_score": scores["audio_spoof_score"],
            "embedding": auth_result["embedding"],
            "transcript": transcript[0] if transcript else "",
            "asr_encoder_out": asr_encoder_out,
            "asr_global": asr_global,
        }

    def _analyze_visual(
        self, video_path: Optional[str], image_path: Optional[str]
    ) -> Dict[str, Any]:
        """Run visual-specific analysis."""
        result = {}

        face_video = None
        image_tensor = None

        # Process video for face manipulation + lip reading
        if video_path is not None:
            frames = self.visual_extractor.load_video_frames(video_path)
            if frames is not None and len(frames) > 0:
                face_frames = self.visual_extractor.extract_faces_from_video(frames)
                if face_frames is not None:
                    face_video = self.visual_extractor.frames_to_tensor(face_frames)
                    face_video = face_video.unsqueeze(0).to(self.device)

                # Lip reading
                mouth_frames = self.visual_extractor.extract_mouths_from_video(frames)
                if mouth_frames is not None:
                    mouth_video = self.visual_extractor.frames_to_tensor(mouth_frames)
                    mouth_video = mouth_video.unsqueeze(0).to(self.device)
                    lip_probs, lip_feat = self.lip_reader(mouth_video)
                    lip_phonemes = self.lip_reader.decode_greedy(lip_probs)
                    result["lip_phonemes"] = lip_phonemes[0] if lip_phonemes else []
                    result["lip_features"] = lip_feat

                # Use first frame for captioning
                first_frame = self.visual_extractor.to_tensor(frames[0])
                image_tensor = first_frame.unsqueeze(0).to(self.device)

        # Process standalone image
        if image_path is not None and image_tensor is None:
            image = self.visual_extractor.load_image(image_path)
            image_tensor = self.visual_extractor.to_tensor(image)
            image_tensor = image_tensor.unsqueeze(0).to(self.device)

        # Visual authenticity
        if face_video is not None or image_tensor is not None:
            visual_result = self.visual_auth(
                image=image_tensor,
                video=face_video,
            )
            spoof_prob = F.softmax(visual_result["logits"], dim=-1)[0, 1].item()
            result["face_score"] = spoof_prob if face_video is not None else 0.0
            text_det = visual_result.get("text_detection")
            if text_det is not None and isinstance(text_det, dict):
                result["text_score"] = text_det["attention_map"].mean().item()
            else:
                result["text_score"] = 0.0
            result["combined_score"] = spoof_prob
            result["embedding"] = visual_result["embedding"]

        # Image captioning
        if image_tensor is not None:
            caption_logits, _ = self.captioner(image_tensor)
            # Get encoder features for consistency checking
            cls_feat, _ = self.captioner.encoder(image_tensor)
            result["caption_features"] = cls_feat

        return result


# ──────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="CMIS - Cross-Modal Inconsistency Shield")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Model checkpoints")
    parser.add_argument("--audio", type=str, default=None, help="Audio file path")
    parser.add_argument("--video", type=str, default=None, help="Video file path")
    parser.add_argument("--image", type=str, default=None, help="Image file path")
    args = parser.parse_args()

    if not any([args.audio, args.video, args.image]):
        parser.error("At least one of --audio, --video, or --image must be provided")

    print("═" * 60)
    print("   CMIS - Cross-Modal Inconsistency Shield")
    print("═" * 60)

    pipeline = CMISPipeline(args.config)
    pipeline.load_checkpoints(args.checkpoint_dir)

    result = pipeline.analyze(
        audio_path=args.audio,
        video_path=args.video,
        image_path=args.image,
    )

    # Pretty print results
    print(f"\n📊 Modalities Analyzed: {', '.join(result['modalities_analyzed'])}")
    print(f"🎯 Prediction: {result['prediction']}")
    print(f"⚠️  Risk Score: {result['risk_score']:.1f}/100")
    print(f"🏷️  Risk Level: {result['risk_level']['label']}")

    if result["audio_analysis"]:
        a = result["audio_analysis"]
        print(f"\n🔊 Audio Analysis:")
        print(f"   Spoof Score: {a['combined_score']:.3f}")
        print(f"   Transcript: \"{a['transcript']}\"")

    if result["visual_analysis"]:
        v = result["visual_analysis"]
        print(f"\n👁️  Visual Analysis:")
        print(f"   Face Manipulation: {v.get('face_score', 0.0):.3f}")
        print(f"   Hidden Text: {v.get('text_score', 0.0):.3f}")

    if result["consistency_analysis"]:
        c = result["consistency_analysis"]
        print(f"\n🔗 Cross-Modal Consistency:")
        for key, val in c.items():
            if isinstance(val, (int, float)):
                print(f"   {key}: {val:.3f}")

    print(f"\n📋 Feature Importance:")
    if result["feature_importance"]:
        for name, imp in sorted(result["feature_importance"].items(), key=lambda x: -x[1]):
            bar = "█" * int(imp * 20) + "░" * (20 - int(imp * 20))
            print(f"   {name:25s} [{bar}] {imp:.3f}")

    print("═" * 60)


if __name__ == "__main__":
    main()
