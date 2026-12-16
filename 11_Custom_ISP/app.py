from pathlib import Path
import sys
import cv2
import numpy as np
import streamlit as st
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent))
from src.isp_pipeline import run_pipeline

ROOT=Path(__file__).parent
SAMPLES=ROOT/"data"/"samples"
st.set_page_config(page_title="Build Your Own ISP",layout="wide")
st.title("Build Your Own ISP — Interactive Mini Image Signal Processor")
st.write("Upload a simulated Bayer image or choose a bundled sample, then step through the ISP stages.")
with st.sidebar:
    st.header("ISP Controls")
    source=st.selectbox("Sample image",["color_blocks","fruit_scene","campus_scene"])
    uploaded=st.file_uploader("Or upload a single-channel Bayer PNG",type=["png","tif","tiff"])
    black=st.slider("Black level",0,32,8)
    pattern=st.selectbox("Bayer pattern",["RGGB","BGGR","GRBG","GBRG"])
    wb=st.selectbox("White balance",["gray_world","no_adjustment"])
    gamma=st.slider("Gamma",1.0,3.0,2.2,0.1)
    stage=st.select_slider("Step through ISP stages",options=["RAW Bayer","Black-level correction","Demosaic","White balance","Gamma output"])
if uploaded is not None:
    arr=np.array(Image.open(uploaded).convert("L"))
    raw=arr
else:
    raw=cv2.imread(str(SAMPLES/f"{source}_bayer.png"),cv2.IMREAD_GRAYSCALE)
if raw is None: st.error("Could not load the selected Bayer image."); st.stop()
try:
    stages,meta=run_pipeline(raw,black,pattern,wb,gamma)
except Exception as e: st.error(str(e)); st.stop()
keys={"RAW Bayer":"raw","Black-level correction":"black_level","Demosaic":"demosaic","White balance":"white_balance","Gamma output":"gamma"}
selected=stages[keys[stage]]
left,right=st.columns([3,2])
with left:
    st.subheader(stage)
    if selected.ndim==2: st.image(selected,clamp=True,use_container_width=True)
    else: st.image(selected,channels="RGB",clamp=True,use_container_width=True)
with right:
    st.subheader("Pipeline details")
    st.json(meta)
    st.metric("Image size",f"{raw.shape[1]} × {raw.shape[0]}")
    st.info("The bundled inputs are simulated Bayer mosaics generated from synthetic RGB scenes; they are not sensor RAW files.")
st.divider()
st.subheader("All stages side by side")
cols=st.columns(5)
for col,(label,key) in zip(cols,keys.items()):
    with col:
        col.caption(label)
        im=stages[key]
        if im.ndim==2: st.image(im,clamp=True,use_container_width=True)
        else: st.image(im,channels="RGB",clamp=True,use_container_width=True)
