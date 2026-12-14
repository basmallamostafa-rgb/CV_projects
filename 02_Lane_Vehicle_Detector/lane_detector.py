import cv2
import numpy as np
from collections import deque


class LaneDetector:
    def __init__(self, history_size=8):
        self.left_history = deque(maxlen=history_size)
        self.right_history = deque(maxlen=history_size)

    @staticmethod
    def _region_of_interest(image):
        h, w = image.shape[:2]
        polygon = np.array([[
            (int(0.02*w), int(0.96*h)),
            (int(0.43*w), int(0.49*h)),
            (int(0.57*w), int(0.49*h)),
            (int(0.98*w), int(0.96*h))
        ]], dtype=np.int32)
        mask = np.zeros_like(image)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(image, mask)

    @staticmethod
    def _normalise_lines(lines):
        if lines is None:
            return np.empty((0, 4), dtype=np.int32)
        arr = np.asarray(lines)
        if arr.size == 0 or arr.size % 4:
            return np.empty((0, 4), dtype=np.int32)
        return arr.reshape(-1, 4)

    @staticmethod
    def _fit_lane(lines, height, width, side):
        points = []
        for x1, y1, x2, y2 in LaneDetector._normalise_lines(lines):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            dx, dy = x2-x1, y2-y1
            if dx == 0:
                continue
            slope = dy / dx
            midpoint = (x1+x2) / 2.0
            if abs(slope) < 0.35 or abs(slope) > 2.5:
                continue
            if side == "left" and not (slope < 0 and midpoint < width/2):
                continue
            if side == "right" and not (slope > 0 and midpoint > width/2):
                continue
            weight = float(np.hypot(dx, dy))
            points.extend([(x1, y1, weight), (x2, y2, weight)])

        if len(points) < 2:
            return None

        pts = np.asarray(points, dtype=np.float64)
        try:
            m, b = np.polyfit(pts[:, 1], pts[:, 0], 1, w=pts[:, 2])
        except (ValueError, np.linalg.LinAlgError):
            return None

        y_bottom, y_top = int(0.94*height), int(0.52*height)
        x_bottom = int(np.clip(m*y_bottom+b, -width, 2*width))
        x_top = int(np.clip(m*y_top+b, -width, 2*width))
        return x_bottom, y_bottom, x_top, y_top

    @staticmethod
    def _smooth(line, history):
        if line is not None:
            history.append(line)
        if not history:
            return None
        return tuple(int(round(np.mean([x[i] for x in history]))) for i in range(4))

    def process_frame(self, frame):
        if frame is None or frame.size == 0:
            raise ValueError("Received an empty video frame.")

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        roi = self._region_of_interest(edges)

        lines = cv2.HoughLinesP(
            roi, 1, np.pi/180, 35,
            minLineLength=max(30, int(0.03*w)),
            maxLineGap=max(20, int(0.05*w))
        )

        left = self._smooth(self._fit_lane(lines, h, w, "left"), self.left_history)
        right = self._smooth(self._fit_lane(lines, h, w, "right"), self.right_history)

        overlay = np.zeros_like(frame)
        if left is not None:
            x1, y1, x2, y2 = left
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 8)
        if right is not None:
            x1, y1, x2, y2 = right
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 8)

        result = cv2.addWeighted(frame, 0.85, overlay, 1.0, 0)
        if left is None and right is None:
            status = "Lane markings not detected"
        elif left is None or right is None:
            status = "Partial lane detection"
        else:
            status = "Lane markings detected"

        cv2.putText(result, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)
        return result
