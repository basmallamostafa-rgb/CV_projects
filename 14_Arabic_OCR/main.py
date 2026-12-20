"""Command-line entry point for the Arabic OCR demonstration."""

import argparse
from src.arabic_ocr import run_demo


def main():
    parser = argparse.ArgumentParser(
        description="Run the included synthetic Arabic-character template demo."
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run preprocessing, component visualization, and template matching.",
    )
    args = parser.parse_args()
    if not args.demo:
        parser.error("Please pass --demo to run the included demonstration.")
    run_demo()


if __name__ == "__main__":
    main()
