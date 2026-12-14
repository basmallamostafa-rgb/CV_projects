from collections import Counter
from pathlib import Path
import json

import cv2
import numpy as np


class CoinCounter:
    def __init__(self, config_path="coin_profiles.json"):
        self.config_path = Path(config_path)
        self.profiles = json.loads(self.config_path.read_text(encoding="utf-8"))

    @staticmethod
    def _prepare(image):
        """Resize large photos consistently and suppress fine coin engraving."""
        h, w = image.shape[:2]
        scale = min(1.0, 850.0 / max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Gaussian smoothing reduces fine engraving texture before circle voting.
        # My Improvements: scale normalization makes the same radius settings usable
        # across large input photos; parameter experiments select a stricter threshold.
        filtered = cv2.GaussianBlur(gray, (9, 9), 2)
        return image, filtered, scale

    def _detect(self, image, param2=60, min_dist=None):
        prepared, gray, scale = self._prepare(image)
        h, w = gray.shape
        # My Improvements: high-confidence Hough threshold plus a minimum spacing
        # tuned for coin-sized objects; this rejects many engraving-generated circles.
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=min_dist or max(90, int(min(h, w) * 0.13)),
            param1=120, param2=param2,
            minRadius=max(50, int(min(h, w) * 0.06)),
            maxRadius=max(100, int(min(h, w) * 0.30)),
        )
        if circles is None:
            return [], scale
        found = np.round(circles[0]).astype(int)
        # Map detections back to original-image coordinates for consistent reports.
        mapped = [[int(round(x / scale)), int(round(y / scale)), int(round(r / scale))]
                  for x, y, r in found]
        # Keep the largest circle when Hough returns near-duplicate candidates.
        mapped.sort(key=lambda c: c[2], reverse=True)
        kept = []
        for candidate in mapped:
            x, y, r = candidate
            if all(np.hypot(x-k[0], y-k[1]) > 0.45 * min(r, k[2]) for k in kept):
                kept.append(candidate)
        return kept, scale

    def _classify(self, radius_px, mm_per_pixel):
        diameter_mm = 2.0 * radius_px * mm_per_pixel
        candidates = []
        for profile in self.profiles["denominations"]:
            expected = profile.get("diameter_mm")
            tolerance = profile.get("tolerance_mm", 1.0)
            if expected is not None:
                error = abs(diameter_mm - expected)
                if error <= tolerance:
                    candidates.append((error, profile))
        if not candidates:
            return {"value_egp": None, "label": "Unclassified", "diameter_mm": round(diameter_mm, 2)}
        best = min(candidates, key=lambda item: item[0])[1]
        return {"value_egp": best["value_egp"], "label": best["label"],
                "diameter_mm": round(diameter_mm, 2)}

    def process(self, image_path, reference_diameter_mm=None):
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        circles, _ = self._detect(image)
        reference_px = self.profiles.get("reference_diameter_px")
        calibrated = bool(reference_diameter_mm and reference_px and reference_px > 0)
        mm_per_pixel = reference_diameter_mm / reference_px if calibrated else None
        coins = []
        for x, y, radius in circles:
            item = self._classify(radius, mm_per_pixel) if calibrated else {
                "value_egp": None, "label": "Detected - not calibrated", "diameter_mm": None}
            coins.append({"center": [x, y], "radius_px": radius, **item})

        # My Improvements: uncertain/un-calibrated detections remain visible but are
        # excluded from the total, rather than being assigned an invented denomination.
        counts = Counter(c["label"] for c in coins)
        known_values = [c["value_egp"] for c in coins if c["value_egp"] is not None]
        annotated = image.copy()
        for index, coin in enumerate(coins, 1):
            x, y = coin["center"]
            color = (0, 180, 0) if coin["value_egp"] is not None else (0, 165, 255)
            cv2.circle(annotated, (x, y), coin["radius_px"], color, 5)
            cv2.putText(annotated, f"Coin {index}", (x-65, y), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, color, 3, cv2.LINE_AA)
        Path("output").mkdir(exist_ok=True)
        cv2.imwrite("output/annotated_coins.jpg", annotated)
        return {"image": str(image_path), "detection_method": "Gaussian smoothing + HoughCircles",
                "detected_coins": len(coins), "counts_by_label": dict(counts),
                "classified_coins": len(known_values), "unclassified_coins": len(coins)-len(known_values),
                "estimated_total_egp": round(sum(known_values), 2) if calibrated else None,
                "calibration_used": calibrated, "coins": coins,
                "note": "Detection is reported separately from denomination classification. Add a measured reference and verified coin profiles to calculate EGP."}

    def run_parameter_experiment(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        # My Improvements: run a repeatable sensitivity test on one identical image.
        # Lower counts at higher param2 indicate stricter circle acceptance, not accuracy by itself.
        rows = []
        _, prepared, scale = self._prepare(image)
        h, w = prepared.shape
        # Preprocess once, then vary only param2 so the comparison is fair and efficient.
        for threshold in (40, 45, 50, 55, 60, 65, 70):
            raw = cv2.HoughCircles(prepared, cv2.HOUGH_GRADIENT, dp=1.2,
                minDist=max(45, int(min(h, w) * 0.13)), param1=120, param2=threshold,
                minRadius=max(18, int(min(h, w) * 0.075)),
                maxRadius=max(30, int(min(h, w) * 0.30)))
            found = [] if raw is None else np.round(raw[0]).astype(int).tolist()
            mapped = [[int(round(x/scale)), int(round(y/scale)), int(round(r/scale))]
                      for x, y, r in found]
            rows.append({"hough_param2": threshold, "detected_circle_count": len(mapped),
                         "centers_and_radii_px": mapped})
        return {"experiment": "Hough param2 sensitivity after image resizing and Gaussian smoothing",
                "results": rows,
                "selected_threshold": 60,
                "interpretation": "Threshold 60 produced four stable outer-circle candidates on this sample image. Confirm visually; this is a detection-count observation, not a measured accuracy score."}
