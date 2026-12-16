import argparse
from src.deepfake import run_demo
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--demo',action='store_true'); ap.parse_args(); run_demo()
