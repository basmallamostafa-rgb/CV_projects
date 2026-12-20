# 05 — Automated Bubble-Sheet Exam Grader

A classical OpenCV pipeline that rectifies a photographed MCQ answer sheet, reads 20 questions (A–D), compares responses with an answer key, and produces per-sheet scores and item analysis.

## Pipeline
1. Detect four printed corner fiducial markers.
2. Apply a perspective homography to rectify the page.
3. Use adaptive thresholding and measure ink ratio inside each bubble.
4. Classify responses as answered, blank, multiple marks, or low confidence.
5. Compare valid answers with `answer_key.json`; produce scores and item facility.

## Run
```bash
pip install -r requirements.txt
python main.py
python main.py --experiments
```
Use a custom folder/file with `python main.py --input path/to/sheets`.

## My Improvements
- **Ambiguous-answer handling:** multiple filled options are flagged for review instead of being silently graded.
- **Low-confidence handling:** a confidence-margin check prevents uncertain marks from being forced into an answer.
- **Image-quality warnings:** brightness and contrast checks warn about potentially poor scans.
- **Batch grading:** a folder of sheets can be processed in one run.
- **Item analysis:** question facility (proportion correct among valid responses) is exported.
- **Threshold experiment:** five filled-bubble ratio thresholds are compared and saved as JSON.

These are implemented in `src/grader.py` under the `My Improvements` comments.

## Included test data
Ten generated test sheets are included, including controlled blank and multiple-mark cases. They are synthetic test sheets, not scans from real students. `data/templates/answer_sheet_template.png` is the blank template.

## Outputs
`output/` contains rectified sheets, annotated sheets, threshold images, per-sheet JSON results, batch summary, and threshold experiment results.

## Limitations
This is a controlled prototype for the included 20-question template. Bubble coordinates are template-specific. Real deployment requires validating on printed sheets, varied cameras, handwriting/erasures, and a larger set of real scans. The synthetic test results should not be presented as real-student accuracy.

## Local synthetic validation run

- Sheets processed: **10**
- Mean score across generated sheets: **24.0%** (synthetic controlled data only).
- Threshold sweep: **5** ratios tested; see `output/threshold_experiment.json`.


## Demo result
![Project demo result](assets/demo_result.jpg)

The included batch contains ten generated answer sheets, including blank and multiple-mark cases. These are controlled test sheets, not real student submissions.

## Practical note
The confidence and multiple-mark checks matter because an uncertain answer should be flagged rather than silently counted as correct or incorrect.

## Sample run result
The synthetic batch processed **10 sheets**; the recorded mean score was **24.0%**. These are generated test sheets, not real student submissions.
