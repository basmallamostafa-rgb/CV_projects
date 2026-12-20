# Portfolio Compliance Review — CSE381 / CSE5635

This review compares the 18-project umbrella repository with the instructor’s *Student Portfolio & GitHub Strategy* guide. It records what is present and what remains outside the repository work.

## Organization

The repository contains all 18 project folders and four milestone navigation pages. The guide describes four thematic milestone collections and recommends that each collection become a coherent repository. This submission currently uses **one umbrella repository** with four navigation pages; it is not four separate GitHub repositories. The guide alone does not conclusively establish whether four separate GitHub URLs are mandatory for this student's submission. Confirm this point with the instructor before splitting or duplicating the source.

## Checklist

| Guide requirement | Status | Evidence / qualification |
|---|---|---|
| Top-level README and project navigation | Complete | Root README links all 18 projects and four milestone pages. |
| Project-specific README | Complete | README exists for all 18 projects. |
| Screenshot or short GIF | Complete as static demo images | Every project README links to `assets/demo_result.*`. These are sample or synthetic output images, not necessarily desktop screenshots or GIFs. |
| How to run | Present and smoke-tested | Commands are recorded in project READMEs and in `PORTFOLIO_EXECUTION_TEST_REPORT.md`. |
| `requirements.txt` / environment file | Present | A requirements file exists in every project; package installation was not re-run in isolated virtual environments. |
| `.gitignore` | Present | Root ignore file excludes Python caches, environments, and common tooling files. |
| Code organized in multiple files where practical | Mostly complete | Most projects use `main.py` plus `src/`; simple demos remain compact. |
| `LICENSE` | Complete | Root MIT license. |
| Key result / metric | Complete with limitations | Each README includes a sample-run result where measurable. Metrics are explicitly scoped to the included sample or synthetic data. |
| `My Improvements` | Present | All 18 project READMEs include this section. Claims should be read alongside each project's implementation and limitations. |
| `What I learned` reflection | Not personalized | The guide's minimal README example includes a short first-person reflection. A genuine reflection should be written by the student based on what they personally learned; it has not been fabricated here. |
| Secrets / private data | Review still recommended | Check all data and media for personal or restricted information before public submission. |

## Fresh-checkout smoke tests

The smoke-test commands were run from fresh source-copy checkouts without `.git` or Python cache directories, using the Python runtime and packages already available in the preparation environment. The report does **not** claim that dependencies were installed from scratch in a clean virtual environment. Project 01 was tested through the processing function, not by opening the Tk GUI. Project 11's command-line experiment was tested, not its Streamlit UI. See `PORTFOLIO_EXECUTION_TEST_REPORT.md` for exact commands and statuses.

## Important scope and limitations

- Project 02 implements lane-marking detection; vehicle detection is not implemented.
- Project 03 uses public nature sample images, not MSA campus photographs.
- Project 04 detects coin candidates but does not classify denominations without measured calibration.
- Project 05 uses generated answer sheets, not real student submissions.
- Project 06 uses a generated court scene and known corners; automatic court-boundary corner estimation is not implemented.
- Project 07 uses a synthetic fixed-camera parking clip.
- Project 08's size estimate depends on the supplied pixel calibration and same-plane assumption.
- Project 09's experiment uses grayscale standard deviation, not OCR accuracy.
- Project 10's bracket is a sample demonstration; motion/ghosting correction is not claimed.
- Project 11's sample is synthetic Bayer data.
- Project 12 uses a synthetic scene and approximate camera intrinsics.
- Project 13 includes transfer-learning code, but no real labeled agricultural dataset is bundled and no real-dataset model result is claimed.
- Project 14 is preprocessing and a nearest-template character baseline, not full Arabic word OCR.
- Project 15 is a blur/edge heuristic demonstration, not a validated deepfake detector.
- Project 16 counts line crossings from foreground blobs; its separate classifier is not integrated into the tracker.
- Project 17 uses heuristic crowd-density labels, not validated people counting.
- Project 18 uses synthetic medical-like images and a classical feature + Logistic Regression baseline; it is not a medical diagnostic model.

## Remaining external confirmation

The only important requirement that cannot be settled from the guide is whether the instructor requires **four separate GitHub repositories** or accepts one umbrella repository with four milestone indexes. Ask the instructor/TA before making four separate repositories.
