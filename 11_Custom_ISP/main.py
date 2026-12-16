"""Launch the Streamlit ISP demo or run the documented WB comparison."""
from pathlib import Path
import argparse, json, subprocess, sys
import cv2
from src.isp_pipeline import black_level_correction, demosaic, compare_white_balance

ROOT=Path(__file__).parent
def experiments():
    raw=cv2.imread(str(ROOT/"data"/"samples"/"color_blocks_bayer.png"),cv2.IMREAD_GRAYSCALE)
    corrected=black_level_correction(raw,8)
    rgb=demosaic(corrected,"RGGB")
    result={"experiment":"Gray-World white balance vs no adjustment",**compare_white_balance(rgb),
            "note":"Synthetic Bayer sample; mean RGB is descriptive, not a colour-accuracy ground-truth metric."}
    out=ROOT/"output"/"white_balance_experiment.json"; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2)); print(f"Saved: {out.relative_to(ROOT)}")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--experiments",action="store_true"); args=p.parse_args()
    if args.experiments: experiments()
    else: subprocess.run([sys.executable,"-m","streamlit","run",str(ROOT/"app.py")],check=True)
