import argparse
from src.arabic_ocr import run_demo
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--demo',action='store_true'); args=ap.parse_args(); run_demo()
