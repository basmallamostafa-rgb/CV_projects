from __future__ import annotations
import csv, json
from collections import deque
from pathlib import Path
import cv2
import numpy as np


class SmartParkingCounter:
    """Fixed-camera parking occupancy estimation using MOG2 and temporal smoothing."""
    def __init__(self, config_path: Path, threshold: float = 0.12, history: int = 20):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.width, self.height = config["frame_width"], config["frame_height"]
        self.bays = config["bays"]
        self.threshold = threshold
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=32, detectShadows=False
        )
        self.history = {bay["id"]: deque(maxlen=history) for bay in self.bays}
        self.masks = {}
        for bay in self.bays:
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(bay["polygon"], dtype=np.int32)], 255)
            self.masks[bay["id"]] = mask

    def process_frame(self, frame: np.ndarray, warmup: bool = False):
        frame = cv2.resize(frame, (self.width, self.height))
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        foreground = self.subtractor.apply(blurred, learningRate=0.03 if warmup else 0.002)
        # Ignore tiny speckles before measuring foreground coverage inside each bay.
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN,
                                      np.ones((3, 3), np.uint8))
        results = {}
        for bay in self.bays:
            bay_id = bay["id"]
            roi = self.masks[bay_id] > 0
            ratio = float(np.count_nonzero((foreground > 200) & roi) / max(1, np.count_nonzero(roi)))
            raw_occupied = ratio >= self.threshold
            self.history[bay_id].append(raw_occupied)
            # Creative addition: majority vote across recent frames prevents flicker
            # when a moving shadow or a brief foreground-mask change crosses a bay.
            stable_occupied = sum(self.history[bay_id]) > len(self.history[bay_id]) / 2
            results[bay_id] = {"occupied": bool(stable_occupied),
                               "raw_occupied": bool(raw_occupied),
                               "foreground_ratio": round(ratio, 4)}
        return self._annotate(frame, results), results

    def _annotate(self, frame, results):
        output = frame.copy()
        for bay in self.bays:
            bay_id = bay["id"]
            occupied = results[bay_id]["occupied"]
            color = (0, 0, 255) if occupied else (0, 200, 0)
            points = np.array(bay["polygon"], dtype=np.int32)
            overlay = output.copy()
            cv2.fillPoly(overlay, [points], color)
            output = cv2.addWeighted(overlay, 0.16, output, 0.84, 0)
            cv2.polylines(output, [points], True, color, 3)
            label = f"{bay_id}: {'OCCUPIED' if occupied else 'FREE'} ({results[bay_id]['foreground_ratio']:.2f})"
            cv2.putText(output, label, (points[0][0], points[0][1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        return output


def run_video(video_path: Path, config_path: Path, output_dir: Path,
              threshold: float = 0.12, history: int = 20, warmup_frames: int = 25):
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    counter = SmartParkingCounter(config_path, threshold, history)
    writer = cv2.VideoWriter(str(output_dir / "annotated_parking.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (counter.width, counter.height))
    csv_path = output_dir / "occupancy_log.csv"
    rows, frame_index = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, results = counter.process_frame(frame, warmup=frame_index < warmup_frames)
        writer.write(annotated)
        row = {"frame": frame_index}
        for bay_id, result in results.items():
            row[f"{bay_id}_occupied"] = int(result["occupied"])
            row[f"{bay_id}_foreground_ratio"] = result["foreground_ratio"]
        row["occupied_bays"] = sum(v["occupied"] for v in results.values())
        row["occupancy_rate"] = round(row["occupied_bays"] / len(results), 4)
        rows.append(row)
        frame_index += 1
    cap.release(); writer.release()
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer_csv.writeheader(); writer_csv.writerows(rows)
        _write_occupancy_chart(rows, output_dir / "occupancy_rate.png")
        cv2.imwrite(str(output_dir / "final_frame.jpg"), annotated)
    summary = {"frames_processed": frame_index, "parking_bays": len(counter.bays),
               "threshold": threshold, "temporal_window": history,
               "mean_occupancy_rate": round(float(np.mean([r["occupancy_rate"] for r in rows])), 4) if rows else 0}
    (output_dir / "run_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _write_occupancy_chart(rows, path: Path):
    # Draw the chart with OpenCV to keep dependencies minimal.
    width, height = 1000, 420
    chart = np.full((height, width, 3), 250, dtype=np.uint8)
    left, top, right, bottom = 70, 35, 960, 350
    cv2.rectangle(chart, (left, top), (right, bottom), (70, 70, 70), 2)
    for tick in range(5):
        y = bottom - int(tick * (bottom - top) / 4)
        cv2.line(chart, (left, y), (right, y), (215, 215, 215), 1)
        cv2.putText(chart, f"{tick*25}%", (12, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    values = [r["occupancy_rate"] for r in rows]
    points = []
    for i, value in enumerate(values):
        x = left + int(i * (right - left) / max(1, len(values) - 1))
        y = bottom - int(value * (bottom - top))
        points.append((x, y))
    if len(points) > 1:
        cv2.polylines(chart, [np.array(points, dtype=np.int32)], False, (210, 90, 20), 3)
    cv2.putText(chart, "Parking Occupancy Rate Over Time", (left, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.imwrite(str(path), chart)


def run_threshold_experiment(video_path: Path, config_path: Path, output_path: Path):
    # Compare multiple foreground-ratio thresholds on the same generated clip.
    # Each run gets a fresh MOG2 model so the comparison is fair.
    results = []
    for threshold in (0.06, 0.10, 0.12, 0.16, 0.20):
        temp_dir = output_path.parent / f"_experiment_{str(threshold).replace('.', '_')}"
        summary = run_video(video_path, config_path, temp_dir, threshold=threshold, history=15)
        results.append({"threshold": threshold, **summary})
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
