from src.hdr_fusion import run
import argparse
if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Multi-exposure HDR fusion")
    p.add_argument("--experiments",action="store_true",help="compare weighting and tone-mapping choices")
    run(p.parse_args().experiments)
