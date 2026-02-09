"""Quick end-to-end pipeline test on a real audio file."""
import sys, os, traceback, glob
CMIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CMIS_ROOT)
os.chdir(CMIS_ROOT)
from pipeline import CMISPipeline

pipe = CMISPipeline("config.yaml")
pipe.load_checkpoints("checkpoints")

wavs = glob.glob("data/raw/LibriSpeech/dev-clean/*/*/*.flac")[:1]
if not wavs:
    print("No audio files found")
    sys.exit(1)

print(f"Testing: {wavs[0]}")

try:
    result = pipe.analyze(audio_path=wavs[0])
    print("SUCCESS")
    print(f"  Risk Score: {result['risk_score']:.1f}")
    print(f"  Risk Level: {result['risk_level']['label']}")
    print(f"  Prediction: {result['prediction']}")
    print(f"  Modalities: {result['modalities_analyzed']}")
    if result.get("audio_analysis"):
        a = result["audio_analysis"]
        print(f"  LCNN: {a['lcnn_score']:.3f}")
        print(f"  SincNet: {a['sincnet_score']:.3f}")
        print(f"  Transcript: '{a['transcript']}'")
    if result.get("consistency_analysis"):
        for k, v in result["consistency_analysis"].items():
            if isinstance(v, (int, float)):
                print(f"  {k}: {v:.3f}")
    if result.get("feature_importance"):
        print("  Feature Importance:")
        for name, imp in sorted(result["feature_importance"].items(), key=lambda x: -x[1]):
            print(f"    {name}: {imp:.3f}")
except Exception as e:
    traceback.print_exc()
