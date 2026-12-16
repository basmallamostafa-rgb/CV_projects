"""Small, inspectable ISP pipeline for simulated Bayer images."""
from pathlib import Path
import cv2
import numpy as np

def black_level_correction(raw, black_level=8):
    # Sensor black level is subtracted before interpolation so the offset is not spread to neighbours.
    return np.clip(raw.astype(np.float32) - float(black_level), 0, 255).astype(np.uint8)

def demosaic(raw, pattern="RGGB"):
    # OpenCV's Bayer conversion codes reconstruct the missing colour samples at each pixel.
    codes = {"RGGB": cv2.COLOR_BayerRG2RGB, "BGGR": cv2.COLOR_BayerBG2RGB,
             "GRBG": cv2.COLOR_BayerGR2RGB, "GBRG": cv2.COLOR_BayerGB2RGB}
    if pattern not in codes: raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    return cv2.cvtColor(raw, codes[pattern])

def white_balance(rgb, method="gray_world"):
    f=rgb.astype(np.float32)
    if method == "gray_world":
        means=f.reshape(-1,3).mean(axis=0)
        target=float(means.mean())
        gains=target/(means+1e-6)
    elif method == "no_adjustment":
        gains=np.ones(3,dtype=np.float32)
    else: raise ValueError("method must be gray_world or no_adjustment")
    balanced=np.clip(f*gains.reshape(1,1,3),0,255).astype(np.uint8)
    return balanced, gains.tolist()

def gamma_correction(rgb, gamma=2.2):
    # The inverse display transfer makes the linearized image viewable on a normal monitor.
    x=np.arange(256,dtype=np.float32)/255.0
    lut=np.clip((x**(1.0/float(gamma)))*255.0,0,255).astype(np.uint8)
    return cv2.LUT(rgb,lut)

def run_pipeline(raw, black_level=8, pattern="RGGB", wb_method="gray_world", gamma=2.2):
    black=black_level_correction(raw,black_level)
    rgb=demosaic(black,pattern)
    wb,gains=white_balance(rgb,wb_method)
    final=gamma_correction(wb,gamma)
    return {"raw":raw,"black_level":black,"demosaic":rgb,"white_balance":wb,"gamma":final}, {"white_balance_gains":gains,"gamma":float(gamma),"black_level":int(black_level),"bayer_pattern":pattern,"white_balance_method":wb_method}

def compare_white_balance(rgb):
    # Improvement experiment: compare neutral-preserving Gray-World with an untouched baseline.
    gray,_=white_balance(rgb,"gray_world")
    base,_=white_balance(rgb,"no_adjustment")
    return {"gray_world_mean_rgb":[round(float(x),2) for x in gray.reshape(-1,3).mean(axis=0)],
            "no_adjustment_mean_rgb":[round(float(x),2) for x in base.reshape(-1,3).mean(axis=0)]}
