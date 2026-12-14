"""Egyptian Currency Coin Counter & Sorter.

Examples:
  python main.py --image data/egyptian_coins_sample.webp
  python main.py --image data/egyptian_coins_sample.webp --experiments
"""
import argparse
import json
from pathlib import Path
from src.coin_counter import CoinCounter


def main():
    parser = argparse.ArgumentParser(description="Detect and optionally classify Egyptian coins.")
    parser.add_argument("--image", default="data/egyptian_coins_sample.webp", help="Path to an overhead coin photo")
    parser.add_argument("--reference-diameter-mm", type=float, default=None, help="Known reference-object diameter in mm (optional for detection-only mode)")
    parser.add_argument("--config", default="coin_profiles.json", help="Coin diameter profile JSON")
    parser.add_argument("--experiments", action="store_true", help="Run Hough parameter sensitivity experiment")
    args = parser.parse_args()
    counter = CoinCounter(args.config)
    result = counter.process(args.image, args.reference_diameter_mm)
    Path("output").mkdir(exist_ok=True)
    Path("output/result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if args.experiments:
        report = counter.run_parameter_experiment(args.image)
        Path("output/parameter_experiment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nParameter experiment saved to output/parameter_experiment.json")


if __name__ == "__main__":
    main()
