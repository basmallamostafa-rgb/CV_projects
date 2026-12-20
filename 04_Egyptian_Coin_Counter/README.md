# Egyptian Currency Coin Counter & Sorter

A classical Computer Vision project that detects circular Egyptian coins in an overhead image using image enhancement and Hough circle detection. When a measured reference object and verified denomination profiles are supplied, the program can also estimate coin diameters and calculate a total in EGP.

## Pipeline

1. Resize large images for consistent processing.
2. Convert to grayscale and apply CLAHE to reduce uneven-lighting effects.
3. Apply bilateral filtering to suppress texture while preserving coin boundaries.
4. Detect coin candidates using `cv2.HoughCircles`.
5. Remove near-duplicate circle candidates.
6. Optionally classify by measured diameter when calibration data is supplied.
7. Save an annotated image and JSON reports.

## Setup

```bash
pip install -r requirements.txt
```

## Run the included sample

```bash
python main.py
python main.py --experiments
```

The included sample image contains four visible Egyptian coins. It is used here to test coin-circle detection. The current sample has no known-size reference object, so the program deliberately reports detections without guessing denominations or a total value.

## Calibration and denomination classification

To enable value calculation, add a reference object of known diameter in the same plane as the coins. Measure its pixel diameter in the image and set `reference_diameter_px` in `coin_profiles.json`. Enter verified physical diameters for the denominations being tested. Do not use unverified dimensions: coins with similar diameters cannot reliably be distinguished by size alone.

Run with a calibrated image like this:

```bash
python main.py --image data/coins_calibrated.jpg --reference-diameter-mm 25
```

Replace `25` with the measured reference-object diameter in millimetres.

## My Improvements

- **Illumination enhancement:** CLAHE is applied before detection to make local contrast more consistent under uneven lighting.
- **Boundary-preserving smoothing:** bilateral filtering reduces small engraved texture while retaining stronger circular edges.
- **Duplicate suppression:** near-identical Hough candidates are consolidated so one coin is less likely to be counted more than once.
- **Safe classification:** when calibration is missing or a diameter does not match a verified profile, the detection remains unclassified and is excluded from the monetary total.
- **Parameter experiment:** seven `param2` settings are tested on the same sample image and their detection counts/coordinates are saved for inspection.

## Experiment performed on the included image

The included sample was processed with the enhanced detector. A seven-value `param2` sweep was run (40, 45, 50, 55, 60, 65, 70). On this image, threshold 60 produced four outer-circle candidates, visually corresponding to the four visible coins. This is a sample-specific observation, not a general accuracy claim. See `output/parameter_experiment.json` and `output/annotated_coins.jpg`.

## Limitations

- Touching coins, strong reflections, shadows, perspective, and patterned backgrounds can affect circle detection.
- The included photo supports a detection demonstration, but not a calibrated denomination/total-value claim.
- Diameter-only classification may confuse denominations with similar sizes.

## Sample image attribution

Sample image: `عملات_مصرية_34.jpg`, obtained from Wikimedia Commons, Category: Coins of modern Egypt. The image is included for demonstration and testing; check the individual file page for its exact license and attribution requirements before redistribution.


## Demo result
![Project demo result](assets/demo_result.jpg)

The example image contains four coin candidates. Since the image has no known-size reference, the program reports circles without assigning denominations or a total value.

## Practical note
Circle detection is the reliable part of this sample. Estimating the coin value needs a scale reference and verified coin dimensions; pixel diameter by itself is not enough.

## Sample run result
The included sample produced **4 circle candidates**. No denomination or EGP total was assigned because no physical-size calibration was supplied.
