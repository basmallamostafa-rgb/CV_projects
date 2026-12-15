from pathlib import Path
import argparse, json, sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.parking_counter import run_video, run_threshold_experiment


def main():
    parser = argparse.ArgumentParser(description="Fixed-camera smart parking occupancy counter")
    parser.add_argument("--experiments", action="store_true", help="compare five occupancy thresholds")
    parser.add_argument("--video", default=str(ROOT / "data" / "sample_parking.mp4"), help="input parking video")
    args = parser.parse_args()
    video = Path(args.video)
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}. Generate it with: python data/generate_sample.py")
    config = ROOT / "data" / "bays.json"
    output = ROOT / "output"
    if args.experiments:
        results = run_threshold_experiment(video, config, output / "threshold_experiment.json")
        print(json.dumps(results, indent=2))
        print("Threshold experiment saved to output/threshold_experiment.json")
    else:
        summary = run_video(video, config, output)
        print(json.dumps(summary, indent=2))
        print("Saved annotated video, occupancy log, chart, and report in output/")

if __name__ == "__main__": main()
