"""Batch-test all samples through the pipeline — shows expected results."""
import sys, os, glob
CMIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CMIS_ROOT)
os.chdir(CMIS_ROOT)

from pipeline import CMISPipeline

pipe = CMISPipeline("config.yaml")
pipe.load_checkpoints("checkpoints")

samples = sorted(glob.glob("samples/*.*"))
print(f"\n{'='*72}")
print(f"  Testing {len(samples)} samples through full CMIS pipeline")
print(f"{'='*72}\n")
print(f"  {'File':<30s} {'Risk':>6s}  {'Level':<14s} {'Pred':<7s} {'Spoof':>6s}")
print(f"  {'-'*30} {'-'*6}  {'-'*14} {'-'*7} {'-'*6}")

for path in samples:
    name = os.path.basename(path)
    try:
        result = pipe.analyze(audio_path=path)
        score = result["risk_score"]
        level = result["risk_level"]["label"]
        pred = result["prediction"]
        spoof = result.get("audio_analysis", {}).get("combined_score", 0)
        tag = "✅" if (name.startswith("REAL") and pred == "BENIGN") or \
                      (name.startswith("FAKE") and score > 50) else "⚠️"
        print(f"  {name:<30s} {score:>5.1f}  {level:<14s} {pred:<7s} {spoof:>5.3f}  {tag}")
    except Exception as e:
        print(f"  {name:<30s}  ERROR: {e}")

print(f"\n{'='*72}")
print(f"  ✅ = expected behaviour  |  ⚠️ = might need attention")
print(f"{'='*72}")
