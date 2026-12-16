from pathlib import Path
import argparse, json, cv2
from src.fruit_sizer import run, run_experiments

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description='Calibrated fruit and produce sizer')
    parser.add_argument('--method', choices=['grabcut', 'otsu'], default='grabcut')
    parser.add_argument('--experiments', action='store_true')
    args = parser.parse_args()
    image = ROOT / 'data' / 'sample_tomato.png'
    if args.experiments:
        results = run_experiments(image, ROOT / 'data' / 'ground_truth_mask.png')
        print(json.dumps(results, indent=2))
        print('Saved comparison to output/segmentation_comparison.json')
    else:
        report, _ = run(image, method=args.method)
        print(json.dumps(report, indent=2))
        print(f"Saved annotated image to output/{args.method}_measurement.jpg")

if __name__ == '__main__':
    main()
