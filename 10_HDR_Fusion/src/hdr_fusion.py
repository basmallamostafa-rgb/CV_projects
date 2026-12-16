"""Multi-exposure HDR fusion and tone mapping."""
from pathlib import Path
import cv2, numpy as np, json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bracket"
OUT = ROOT / "output"
EXPOSURES = [-2, -1, 0, 1, 2]

def srgb_to_linear(img):
    """Undo sRGB gamma so exposure samples can be combined in linear light."""
    x = img.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

def load_bracket():
    images=[]
    for ev in EXPOSURES:
        p=DATA / f"exposure_{ev:+d}EV.jpg"
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)
        if im is None: raise FileNotFoundError(p)
        images.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    return images

def merge_hdr(images, mode="gaussian"):
    linear=[srgb_to_linear(im) for im in images]
    stack=np.stack(linear,axis=0)
    # My Improvements: compare three exposure-weighting strategies. Mid-tone pixels
    # contribute more than clipped blacks/whites; this reduces artifacts from unusable exposures.
    if mode == "uniform":
        weights=np.ones(stack.shape[:3],np.float32)
    elif mode == "triangular":
        lum=stack.mean(axis=3)
        weights=np.maximum(0.02,1.0-np.abs(2*lum-1))
    elif mode == "gaussian":
        lum=stack.mean(axis=3)
        weights=np.exp(-0.5*((lum-0.5)/0.22)**2)
    else: raise ValueError("mode must be uniform, triangular, or gaussian")
    weights=weights[...,None]
    hdr=(stack*weights).sum(axis=0)/(weights.sum(axis=0)+1e-8)
    return hdr

def tone_map(hdr, method="reinhard"):
    # My Improvements: expose two tone-mapping choices instead of hard-coding one.
    if method == "reinhard": mapped=hdr/(1.0+hdr)
    elif method == "gamma": mapped=np.clip(hdr,0,1)**(1/2.2)
    else: raise ValueError("method must be reinhard or gamma")
    return np.uint8(np.clip(mapped*255,0,255))

def quality_metrics(hdr, ldr):
    lum=hdr.mean(axis=2)
    return {"hdr_dynamic_range_ratio":float((np.percentile(lum,99)+1e-8)/(np.percentile(lum,1)+1e-8)),
            "output_clipped_fraction":float(np.mean((ldr<=1)|(ldr>=254))),
            "output_mean_luminance":float(ldr.mean())}

def run(experiments=False):
    OUT.mkdir(exist_ok=True)
    images=load_bracket()
    hdr=merge_hdr(images,"gaussian")
    ldr=tone_map(hdr,"reinhard")
    cv2.imwrite(str(OUT/"hdr_reinhard.jpg"),cv2.cvtColor(ldr,cv2.COLOR_RGB2BGR))
    # Save the middle exposure and a contact sheet for a clear before/after demo.
    cv2.imwrite(str(OUT/"middle_exposure.jpg"),cv2.cvtColor(images[2],cv2.COLOR_RGB2BGR))
    report={"exposure_bracket_ev":EXPOSURES,"weighting":"gaussian","tone_mapping":"reinhard","metrics":quality_metrics(hdr,ldr)}
    (OUT/"run_report.json").write_text(json.dumps(report,indent=2))
    if experiments:
        rows=[]
        for mode in ["uniform","triangular","gaussian"]:
            merged=merge_hdr(images,mode)
            for tm in ["reinhard","gamma"]:
                out=tone_map(merged,tm)
                m=quality_metrics(merged,out); m.update({"weighting":mode,"tone_mapping":tm})
                rows.append(m)
        (OUT/"fusion_experiments.json").write_text(json.dumps(rows,indent=2))
        print(json.dumps(rows,indent=2))
    print("Saved HDR output:",OUT/"hdr_reinhard.jpg")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--experiments",action="store_true")
    run(ap.parse_args().experiments)
