# Landmark & Campus Panorama Stitcher

**Status: Implemented — sample panorama generated and tested**

Feature-based panorama creation from overlapping images.

## Pipeline
ORB/SIFT features -> brute-force matching -> Lowe ratio test -> RANSAC homography -> perspective warping -> feather blending -> crop.

## Creative experiments implemented in code
- Switch ORB/SIFT using `--method` to compare feature detectors.
- `--experiments` executes a 3x3 sweep: ratio thresholds 0.70, 0.75, 0.85 and RANSAC thresholds 3, 5, 8 pixels.
- JSON reports record good matches, inliers and inlier ratio for each adjacent image pair.
- Distance-transform feather blending is a custom improvement over hard overwrite blending.

## Install and run
```bash
pip install -r requirements.txt
python main.py
```
SIFT comparison: `python main.py --method SIFT`
Parameter experiments: `python main.py --experiments`

## Structure
`data/` inputs; `src/panorama_stitcher.py` algorithm; `main.py` command line; `output/` results and reports.

## Data attribution
The included nature sample images were obtained from the public sample collection at `https://github.com/Avinash793/panoramic-image-stitching`. They are sample data, not MSA campus photographs.


## My Improvements
- Added a command-line switch to compare ORB and SIFT feature detectors.
- Added a 3×3 parameter experiment over Lowe ratio thresholds (0.70, 0.75, 0.85) and RANSAC thresholds (3, 5, 8 pixels).
- Recorded good-match counts, RANSAC inliers, and inlier ratios in JSON reports so parameter choices can be inspected.
- Implemented distance-transform feather blending to reduce hard seams between warped images.
- Supports stitching an ordered sequence of two or more images rather than only a single fixed pair.

## Limitations
Requires substantial overlap and mostly rotational camera movement. Parallax, motion, exposure changes, low texture and incorrect image order can reduce alignment quality. Images are processed in filename order.


## Demo result
![Project demo result](assets/demo_result.jpg)

The panorama was created from the bundled sample images. They are nature images, not photographs of the MSA campus.

## Practical note
The match and inlier counts help judge whether two images align, but a high inlier ratio alone does not guarantee that the final panorama has no visible seams or distortion.

## Sample run result
On the included three-image sample, ORB matching reported **303/311 RANSAC inliers (97.43%)** for image 1→2 and **241/255 (94.51%)** for image 2→3. These are sample-specific match inlier ratios, not panorama accuracy.
