import argparse, json
from pathlib import Path
import cv2
from src.panorama_stitcher import PanoramaStitcher,get_images

def run_experiments(paths,outdir):
    # Execute a 3x3 sweep; save measured matches and inlier ratios, not assumed claims.
    results=[]
    for ratio in (0.70,0.75,0.85):
        for threshold in (3.0,5.0,8.0):
            model=PanoramaStitcher("ORB",ratio,threshold); pair_data=[]
            try:
                for i in range(1,len(paths)):
                    a=cv2.imread(str(paths[i-1])); b=cv2.imread(str(paths[i])); _,m=model.estimate_pair(a,b); pair_data.append(m)
                results.append({"ratio":ratio,"ransac_px":threshold,"pairs":pair_data})
            except Exception as e: results.append({"ratio":ratio,"ransac_px":threshold,"error":str(e)})
    outdir.mkdir(parents=True,exist_ok=True); (outdir/"parameter_experiment.json").write_text(json.dumps(results,indent=2))

def main():
    p=argparse.ArgumentParser(description="Multi-image feature-based panorama stitcher")
    p.add_argument("--input",default="data"); p.add_argument("--output",default="output/panorama.jpg")
    p.add_argument("--method",choices=("ORB","SIFT"),default="ORB"); p.add_argument("--ratio",type=float,default=.75); p.add_argument("--ransac",type=float,default=5.0); p.add_argument("--experiments",action="store_true")
    a=p.parse_args(); paths=get_images(a.input)
    if len(paths)<2: p.error("Put at least two overlapping images in the input folder")
    model=PanoramaStitcher(a.method,a.ratio,a.ransac)
    try: pano,report=model.stitch(paths)
    except (RuntimeError,ValueError,FileNotFoundError) as e: print("Stitching failed:",e); return 1
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(out),pano): print("Could not save",out); return 1
    (out.parent/"matching_report.json").write_text(json.dumps(report,indent=2))
    print(f"Saved {out}; dimensions={pano.shape[1]}x{pano.shape[0]}"); print(json.dumps(report,indent=2))
    if a.experiments: run_experiments(paths,out.parent); print("Parameter experiment saved.")
    return 0
if __name__=="__main__": raise SystemExit(main())
