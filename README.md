# Computer Vision Portfolio — CSE381 / CSE5635

A collection of 18 standalone Computer Vision projects based on the course Capstone & Portfolio Project Catalog.

## Project tiers
- **Tier 1 — Foundational:** Projects 01–06
- **Tier 2 — Intermediate:** Projects 07–12
- **Tier 3 — Advanced:** Projects 13–18

Each project has its own folder, documentation, dependencies, implementation, and results. Large datasets and private input images should not be committed to this repository.

## Projects
01. [Automatic Document & ID Scanner](./01_Document_ID_Scanner/) — Canny edges, contour/corner detection, homography, perspective warp, adaptive threshold.
02. [Ring-Road Lane & Vehicle-Edge Detector](./02_Lane_Vehicle_Detector/) — Grayscale and blur, Canny, trapezoidal ROI, HoughLinesP, lane separation, temporal smoothing.
03. [Landmark & Campus Panorama Stitcher](./03_Campus_Panorama/) — SIFT/ORB feature matching, ratio test, RANSAC homography, inverse warping, blending.
04. [Egyptian Currency Coin Counter & Sorter](./04_Egyptian_Coin_Counter/) — Gaussian blur, HoughCircles, calibrated radius bins, denomination counts and total value.
05. [Automated Bubble-Sheet Exam Grader](./05_Bubble_Sheet_Grader/) — Sheet rectification, adaptive threshold, bubble contours, filled ratios, answer-key scoring.
06. [Sports Court Line Detector & Top-Down Tactical View](./06_Sports_Court_Detector/) — Line segmentation, Hough detection, court-template matching, homography.
07. [Smart Parking Occupancy Counter](./07_Smart_Parking/) — Camera calibration, bay ROIs, background modeling or edge density, temporal smoothing.
08. [Photogrammetric Fruit & Produce Sizer](./08_Fruit_Sizer/) — Camera calibration, reference object, segmentation, real-world size estimation.
09. [Pilgrim ID & Luggage-Tag Rectifier](./09_Pilgrim_ID_Rectifier/) — Homography rectification, white balance, CLAHE, optional OCR.
10. [Multi-Exposure HDR Fusion for Harsh Desert Lighting](./10_HDR_Fusion/) — Exposure linearization, weighted merge, tone mapping, optional ghost removal.
11. [Build-Your-Own-ISP Demo](./11_Custom_ISP/) — Black-level correction, demosaicing, white balance, gamma, Streamlit/Gradio interface.
12. [AR Museum & Campus Exhibit Guide](./12_AR_Campus_Guide/) — Camera calibration, ArUco/custom marker detection, solvePnP, anchored overlay.
13. [Egyptian Crop Leaf-Disease Classifier](./13_Crop_Disease_Classifier/) — Classical feature baseline, transfer-learned CNN, accuracy comparison.
14. [Arabic OCR Character/Word Classifier](./14_Arabic_OCR/) — Binarization, connected components, segmented-character CNN classification.
15. [Deepfake / Face-Swap Frame Detector](./15_Deepfake_Detector/) — Face detection/cropping, transfer-learned real/fake classifier, frame/video prediction.
16. [Cairo Junction Vehicle Counter & Classifier](./16_Vehicle_Counter/) — MOG2 detection, morphology, CNN crop classification, line-crossing counts.
17. [Hajj/Umrah Crowd Density Estimator](./17_Hajj_Crowd_Density/) — Classical density baseline, segmentation or CNN density estimation, heatmap.
18. [Medical Imaging Screening Classifier](./18_Medical_Imaging/) — Transfer-learned CNN, confusion matrix, precision/recall, optional interpretability.

## Development policy
- Implement and test projects incrementally.
- Add screenshots, sample outputs, and measured evaluation results only after running the code.
- Respect dataset licenses and protect personal or sensitive data.
- Keep project-specific dependencies inside each project folder.
