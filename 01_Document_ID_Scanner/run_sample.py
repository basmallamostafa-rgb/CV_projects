"""Run the scanner on the included sample image and save all intermediate results."""
from pathlib import Path
import cv2
from src.scanner import scan_document, save_results

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "math_cheat_sheet.webp"
OUTPUT = ROOT / "results" / "math_cheat_sheet"

image = cv2.imread(str(INPUT))
if image is None:
    raise SystemExit(f"Could not read input image: {INPUT}")

try:
    results = scan_document(image)
except Exception as exc:
    raise SystemExit(f"Document scanning failed: {exc}") from exc

save_results(results, str(OUTPUT))
print(f"Input: {INPUT.relative_to(ROOT)}")
print(f"Results saved in: {OUTPUT.relative_to(ROOT)}")
for name in results:
    print(f" - {name}.png")
