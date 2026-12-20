# Portfolio Execution Test Report

Each project folder was copied to a fresh source-checkout directory without .git, __pycache__, or .pyc files, then the command was executed using the already available Python runtime and installed packages. This is a fresh source-checkout smoke test, not a fully isolated dependency-install test: requirements.txt packages were not reinstalled in new virtual environments. GUI/browser-only flows for Projects 01 and 11 were not launched.

| Project | Command | Result | Notes |
|---|---|---|---|
| 01_Document_ID_Scanner | `python -c "import cv2; import sys; sys.path.insert(0, 'src'); from scanner import scan_document; scan_document(cv2.imread('data/synthetic_document.jpg'))"` | **PASS** | Processing function tested programmatically; Tk desktop GUI not launched in headless environment. |
| 02_Lane_Vehicle_Detector | `python main.py --input data/synthetic_lane_demo.mp4` | **PASS** | Uses bundled synthetic 24-frame road clip; not real-road evaluation. |
| 03_Campus_Panorama | `python main.py --experiments` | **PASS** |  |
| 04_Egyptian_Coin_Counter | `python main.py --experiments` | **PASS** |  |
| 05_Bubble_Sheet_Grader | `python main.py` | **PASS** |  |
| 06_Sports_Court_Detector | `python main.py --experiments` | **PASS** |  |
| 07_Smart_Parking | `python main.py --experiments` | **PASS** |  |
| 08_Fruit_Sizer | `python main.py --experiments` | **PASS** |  |
| 09_Pilgrim_ID_Rectifier | `python main.py --experiments` | **PASS** |  |
| 10_HDR_Fusion | `python main.py --experiments` | **PASS** |  |
| 11_Custom_ISP | `python main.py --experiments` | **PASS** | CLI experiment tested; Streamlit browser UI not launched in this environment. |
| 12_AR_Campus_Guide | `python main.py` | **PASS** |  |
| 13_Crop_Disease_Classifier | `python main.py --demo` | **PASS** |  |
| 14_Arabic_OCR | `python main.py --demo` | **PASS** |  |
| 15_Deepfake_Detector | `python main.py --demo` | **PASS** |  |
| 16_Vehicle_Counter | `python main.py` | **PASS** |  |
| 17_Hajj_Crowd_Density | `python main.py` | **PASS** |  |
| 18_Medical_Imaging | `python main.py` | **PASS** |  |

## Interpretation
- PASS means the command exited successfully on the included sample/demo data.
- It does not mean the project has been validated on real-world data.
- The available environment already had the necessary runtime dependencies for the tested commands; a fresh pip installation in a new virtual environment was not performed.
- Project 13 and Project 18 use synthetic sample data; their scores/outputs must not be presented as real-world or clinical performance.
