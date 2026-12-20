# Computer Vision Portfolio — CSE381 / CSE5635

A collection of 18 standalone Computer Vision course projects. Each project is maintained in its own folder with source code, a project-specific README, and dependencies. The repository contains a mixture of classical computer-vision implementations, interactive demos, and educational baselines.

## Project index

| # | Project | Main topic |
|---:|---|---|
| 01 | [Document & ID Scanner](./01_Document_ID_Scanner/) | Document boundaries, perspective correction, image cleanup |
| 02 | [Lane / Vehicle-Edge Detector](./02_Lane_Vehicle_Detector/) | Canny, ROI masking, Hough line detection |
| 03 | [Campus Panorama](./03_Campus_Panorama/) | Feature matching, homography, image stitching |
| 04 | [Egyptian Coin Counter](./04_Egyptian_Coin_Counter/) | Circle detection and calibrated size grouping |
| 05 | [Bubble-Sheet Grader](./05_Bubble_Sheet_Grader/) | Sheet rectification, bubble detection, answer scoring |
| 06 | [Sports Court Detector](./06_Sports_Court_Detector/) | Court-line segmentation and perspective transformation |
| 07 | [Smart Parking](./07_Smart_Parking/) | Background subtraction and parking-bay occupancy |
| 08 | [Fruit Sizer](./08_Fruit_Sizer/) | Image segmentation and calibrated size estimation |
| 09 | [Pilgrim ID Rectifier](./09_Pilgrim_ID_Rectifier/) | Perspective correction, white balance, CLAHE |
| 10 | [HDR Fusion](./10_HDR_Fusion/) | Exposure fusion and tone mapping |
| 11 | [Custom ISP](./11_Custom_ISP/) | Bayer processing, demosaicing, white balance, gamma |
| 12 | [AR Campus Guide](./12_AR_Campus_Guide/) | ArUco markers, pose estimation, overlays |
| 13 | [Crop Disease Classifier](./13_Crop_Disease_Classifier/) | Classical features and transfer-learning experiment code |
| 14 | [Arabic OCR](./14_Arabic_OCR/) | Binarization, component visualization, template baseline |
| 15 | [Deepfake Detector](./15_Deepfake_Detector/) | Frame sharpness/edge heuristic demonstration |
| 16 | [Vehicle Counter](./16_Vehicle_Counter/) | MOG2 foreground detection and line-crossing counts |
| 17 | [Hajj Crowd Density](./17_Hajj_Crowd_Density/) | Blob-based density heuristic and heatmap |
| 18 | [Medical Imaging](./18_Medical_Imaging/) | Classical feature and Logistic Regression baseline |

## Reproducibility and responsible use

- Follow each project's README for its own run command and dependencies.
- Demo data may be synthetic; consult each README before interpreting outputs.
- Report only metrics produced by a documented run on the stated dataset.
- Do not treat educational demos as validated safety, forensic, or medical systems.
- Do not commit private images, credentials, API keys, or unlicensed datasets.

## License

See [LICENSE](./LICENSE). Third-party datasets and media remain subject to their own licenses and terms.

## Final handoff notes

The repository was checked for Python syntax errors. The synthetic/demo entry points for Projects 14–18 were also smoke-tested successfully in the preparation environment. This does not mean every project has been validated on real-world data or on every Windows setup. Use each project's README for its exact command and dependencies. Several advanced projects are intentionally educational baselines and are labelled as such; do not present synthetic-demo results as real-world accuracy.
