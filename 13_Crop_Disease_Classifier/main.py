from pathlib import Path
import argparse
from src.leaf_disease import run_demo, train_models, evaluate_models, predict_image

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Egyptian Crop Leaf-Disease Classifier')
    parser.add_argument('--demo', action='store_true', help='Run a clearly-labelled synthetic pipeline demo (not a disease diagnosis).')
    parser.add_argument('--train', action='store_true', help='Train classical kNN and transfer-learning CNN on data/train.')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate trained models on data/test.')
    parser.add_argument('--predict', type=str, help='Predict one image using the trained CNN.')
    args = parser.parse_args()
    if args.demo:
        run_demo(ROOT)
    elif args.train:
        train_models(ROOT)
    elif args.evaluate:
        evaluate_models(ROOT)
    elif args.predict:
        predict_image(ROOT, Path(args.predict))
    else:
        print('Choose one: --demo, --train, --evaluate, or --predict PATH')
        print('See README.md for dataset layout and commands.')

if __name__ == '__main__':
    main()
