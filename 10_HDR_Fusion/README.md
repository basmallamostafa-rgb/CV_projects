# 10 — Multi-Exposure HDR Fusion for Harsh Lighting

## Goal
Merge a 3–5 exposure bracket into an HDR-like radiance image, then tone-map it to a displayable 8-bit image. This sample uses five exposures (-2, -1, 0, +1, +2 EV).

## Pipeline
1. Load aligned exposure-bracket images.
2. Undo sRGB gamma (linearize).
3. Merge exposure samples using pixel-wise weights.
4. Tone-map the result to 8-bit.

## My Improvements
- **Exposure-weighting comparison:** uniform, triangular and Gaussian mid-tone weighting are implemented and compared. Mid-tone weighting reduces the influence of clipped/dark samples.
- **Tone-mapping comparison:** Reinhard and gamma mapping are both available for comparison.
- **Quantitative diagnostics:** each experiment records dynamic-range ratio, clipped-pixel fraction and mean output luminance.
- Code comments in `src/hdr_fusion.py` explain why linearization and exposure weighting are used.

## Run
```bash
pip install -r requirements.txt
python main.py
python main.py --experiments
```

Outputs are written to `output/`: `middle_exposure.jpg`, `hdr_reinhard.jpg`, `run_report.json`, and (after experiments) `fusion_experiments.json`.

## Data and limitations
The bundled exposure bracket is **synthetic**, generated from a controlled high-dynamic-range scene for reproducible pipeline testing. It is not a real camera-captured bracket. Images are assumed to be aligned; motion/ghost removal and camera response calibration are not implemented. Results should be validated on real 3–5 exposure brackets before claiming real-scene performance.


## Demo result
![Project demo result](assets/demo_result.jpg)

The five-image exposure bracket is generated for testing. The output compares weighting and tone-mapping choices; it is not a result from a real camera bracket.

## Practical note
The images need to be aligned before fusion. If objects move between exposures, the current implementation can produce ghosting because motion removal is not included.

## Sample run result
The five-exposure synthetic/sample bracket run recorded an HDR dynamic-range ratio of **9.11**, output clipped fraction **0.0%**, and mean output luminance **50.39** for Gaussian weighting + Reinhard tone mapping.
