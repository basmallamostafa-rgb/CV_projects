"""Calibrated fruit sizing with segmentation-method comparison."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / 'config.json'):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def calibrate_pixels_per_mm(config):
    # The reference object's measured pixel width is configured once after placing it
    # in the same plane as the produce; this avoids pretending that pixels are mm.
    ref = config['reference_object']
    return float(ref['pixel_width']) / float(ref['known_width_mm'])


def segment_otsu(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return clean_mask(mask)


def segment_grabcut(image, roi):
    x, y, w, h = map(int, roi)
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, (x, y, w, h), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    result = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return clean_mask(result)


def clean_mask(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def measure(mask, pixels_per_mm):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError('No produce object detected. Adjust the ROI or lighting.')
    contour = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    area_mm2 = area_px / (pixels_per_mm ** 2)
    equivalent_diameter_mm = 2.0 * np.sqrt(area_mm2 / np.pi)
    return {'bbox_px': [int(x), int(y), int(w), int(h)],
            'width_mm': round(w / pixels_per_mm, 2),
            'height_mm': round(h / pixels_per_mm, 2),
            'area_mm2': round(area_mm2, 2),
            'equivalent_diameter_mm': round(float(equivalent_diameter_mm), 2)}


def classify_color(image, mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask > 0]
    if len(pixels) == 0:
        return 'Unknown'
    # A simple interpretable color proxy, not a biological ripeness model.
    hue = float(np.median(pixels[:, 0]))
    sat = float(np.median(pixels[:, 1]))
    if sat < 45:
        return 'Low-color / possibly unripe'
    if hue < 12 or hue > 170:
        return 'Red-dominant'
    if 12 <= hue < 28:
        return 'Orange-dominant'
    if 28 <= hue < 40:
        return 'Yellow-dominant'
    return 'Green-dominant'


def run(image_path, config_path=ROOT / 'config.json', method='grabcut', output_dir=ROOT / 'output'):
    config = load_config(config_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    ppm = calibrate_pixels_per_mm(config)
    if method == 'grabcut':
        mask = segment_grabcut(image, config['produce_roi'])
    elif method == 'otsu':
        mask = segment_otsu(image)
    else:
        raise ValueError("method must be 'grabcut' or 'otsu'")
    metrics = measure(mask, ppm)
    label = classify_color(image, mask)
    annotated = image.copy()
    x, y, w, h = metrics['bbox_px']
    cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(annotated, f"{metrics['equivalent_diameter_mm']} mm | {label}",
                (max(5, x), max(25, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f'{method}_mask.png'), mask)
    cv2.imwrite(str(output_dir / f'{method}_measurement.jpg'), annotated)
    report = {'image': Path(image_path).name, 'method': method, 'pixels_per_mm': ppm,
              'measurement': metrics, 'color_group': label,
              'note': 'Measurements assume the reference and produce lie on the same plane.'}
    (output_dir / f'{method}_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report, mask


def iou(mask_a, mask_b):
    a, b = mask_a > 0, mask_b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def run_experiments(image_path, ground_truth_path, config_path=ROOT / 'config.json'):
    # Creative comparison: Otsu and GrabCut are evaluated against a known mask
    # on the bundled synthetic sample; IoU makes the comparison measurable.
    gt = cv2.imread(str(ground_truth_path), cv2.IMREAD_GRAYSCALE)
    results = []
    for method in ('otsu', 'grabcut'):
        report, mask = run(image_path, config_path, method)
        results.append({'method': method, 'iou_vs_synthetic_ground_truth': round(iou(mask, gt), 4),
                        'equivalent_diameter_mm': report['measurement']['equivalent_diameter_mm']})
    (ROOT / 'output' / 'segmentation_comparison.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results
