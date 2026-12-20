"""Run the synthetic frame-heuristic demonstration."""

import argparse

from src.deepfake import run_demo


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the synthetic blur/edge video demonstration. "
            "This is not a validated deepfake detector."
        )
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the included synthetic video demonstration.",
    )
    args = parser.parse_args()

    if not args.demo:
        parser.error("Please pass --demo to run the included demonstration.")

    run_demo()


if __name__ == "__main__":
    main()
