# 11 — Build-Your-Own-ISP Demo

An interactive Streamlit application that exposes the stages of a small Image Signal Processor (ISP). It follows the Project Catalog pipeline: **black-level correction → demosaic → white balance → gamma**.

## Features
- Upload a single-channel Bayer PNG or select one of three bundled examples.
- Step through each ISP stage with a stage slider.
- Adjust black level, Bayer pattern, white-balance method, and gamma.
- View all intermediate stages side by side.

## My Improvements
- **Interactive stage inspection:** the stage selector makes intermediate processing visible instead of showing only a final image.
- **Configurable Bayer pattern and sensor controls:** pattern, black level, white balance, and gamma can be changed without editing code.
- **White-balance comparison experiment:** `main.py --experiments` compares Gray-World against no adjustment and saves the observed channel means to JSON.
- **Bundled sample generator outcome:** three simulated Bayer mosaics are included so the demo can be run without a camera or RAW sensor file.

These additions are implemented in `app.py`, `src/isp_pipeline.py`, and `main.py`; explanatory comments are included at the processing decisions.

## Run
Open the inner `11_Build_Your_Own_ISP` folder in VS Code, then run:

```powershell
pip install -r requirements.txt
python main.py
```

Streamlit opens the local web app in your browser. To run the white-balance experiment:

```powershell
python main.py --experiments
```

## Data and limitations
The bundled examples are **simulated Bayer mosaics** generated from synthetic RGB illustrations. They demonstrate the pipeline and UI, but are not camera RAW captures and do not establish real-camera image quality. For an uploaded file, use a single-channel Bayer mosaic (not a normal RGB JPEG). The app currently uses OpenCV demosaicing and a simple Gray-World white-balance baseline.


## Demo result
![Project demo result](assets/demo_result.png)

The examples are simulated Bayer mosaics rather than RAW files captured by a camera sensor. They are used to demonstrate the ISP stages and controls.

## Practical note
Looking at each processing stage separately makes it easier to see where color and brightness change. The simulated inputs are useful for testing the pipeline, but they cannot establish real-camera image quality.

## Sample run result
On the synthetic Bayer color-block sample, Gray-World output channel means were **101.91 / 101.90 / 101.40** (RGB), compared with **108.18 / 113.88 / 85.13** without adjustment. These descriptive means are not a color-accuracy ground-truth metric.
