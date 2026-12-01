"""Detect one red shepherd and blue/green/purple sheep from a camera.

Run with: python vision/track_thymio_camera.py
Connect the red Thymio and press its forward button to start driving.
Use --preview to view the camera and wheel commands without connecting.
Press M to inspect the color masks, or Q / Esc to quit.
"""

import argparse
import sys
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from config import CAMERA_URL
from shepherd_marker import ShepherdMarker
from shepherd_action import STOP, TDM_HOST, TDM_PORT, Action, choose_action, connect_robot

if sys.platform == "win32":
    CAMERA_INDEX = 0  # Camo virtual camera.
    CAMERA_BACKEND = cv2.CAP_DSHOW
elif sys.platform == "darwin":
    CAMERA_INDEX = 1  # iPhone Continuity Camera.
    CAMERA_BACKEND = cv2.CAP_AVFOUNDATION
else:
    CAMERA_INDEX = CAMERA_URL
    CAMERA_BACKEND = cv2.CAP_ANY

# OpenCV HSV: H=0..179, S and V=0..255. Red wraps around H=0.
RED_MIN_SATURATION = 160
RED_LOW = ((0, RED_MIN_SATURATION, 70), (8, 255, 255))
RED_HIGH = ((172, RED_MIN_SATURATION, 70), (179, 255, 255))
RED_GLOW = ((169, 105, 210), (179, 255, 255))
BLUE = ((95, 90, 70), (135, 255, 255))
GREEN = ((38, 90, 70), (88, 255, 255))
YELLOW = ((16, 65, 210), (36, 255, 255))
YELLOW_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
MIN_RED_AREA = 500
MIN_BLUE_AREA = 350
MIN_YELLOW_AREA = 600
MAX_MISSED_FRAMES = 15
RED_LIGHT_MIN_AREA_RATIO = 0.45
RED_LIGHT_MAX_DISTANCE_RATIO = 1.65

GREEN_REFERENCE_SIZE = 720
GREEN_OPEN_SIZE = 13
MIN_GREEN_AREA = 320
MARKER_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

VIDEO_WINDOW = "Thymio Camera control"
MASK_WINDOW = "Color masks"
BLACK_NOSE_MAX_V = 75
MIN_NOSE_AREA = 60


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    area: float

    @property
    def center(self) -> tuple[int, int]:
        x, y, width, height = self.box
        return x + width // 2, y + height // 2


@dataclass
class FrameDetections:
    shepherd: Detection | None
    blue_sheep: list[Detection]
    green_sheep: list[Detection]
    captured_sheep: list[Detection]
    front: tuple[int, int] | None = None


def marker_mask(mask, open_kernel):
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, MARKER_KERNEL)


def marker_contours(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:
            results.append((Detection(cv2.boundingRect(contour), area), contour))
    return results


def front_from_shell(hsv, center, red_size):
    """Estimate heading from the white shell's straight rear edge."""
    bright = cv2.inRange(hsv[:, :, 2], 145, 255)
    width = min(35, max(9, 2 * round(0.16 * red_size) + 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, closing)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 0.5 * red_size ** 2:
            break
        hull = cv2.convexHull(contour)
        if cv2.pointPolygonTest(hull, center, False) < 0:
            continue
        if cv2.contourArea(contour) < 0.93 * cv2.contourArea(hull):
            continue
        body_center, sides, _ = cv2.minAreaRect(hull)
        short, long = sorted(sides)
        if short < 0.75 * red_size or long > min(4.5 * red_size, 1.35 * short):
            continue

        shell_pixels = np.zeros_like(bright)
        cv2.drawContours(shell_pixels, [contour], -1, 255, cv2.FILLED)
        neutral = cv2.inRange(hsv, (0, 0, 145), (179, 105, 255))
        if cv2.countNonZero(cv2.bitwise_and(shell_pixels, neutral)) < 0.25 * cv2.countNonZero(shell_pixels):
            continue

        outline = cv2.approxPolyDP(hull, 0.012 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        if len(outline) < 6:
            continue
        edges = [(dist(a, b), a, b) for a, b in zip(outline, np.roll(outline, -1, axis=0))]
        edges.sort(key=lambda edge: edge[0], reverse=True)
        length, start, end = edges[0]
        if length < max(0.75 * short, 1.12 * edges[1][0]):
            continue

        dx, dy = end - start
        inward = np.array([-dy, dx], dtype=float)
        if np.dot(inward, np.asarray(body_center) - (start + end) / 2) < 0:
            inward = -inward
        return tuple(round(value) for value in np.asarray(center) + inward / 2)

    return None




def find_front(frame, shepherd):
    if shepherd is None:
        return None

    center_x, center_y = shepherd.center
    size = max(shepherd.box[2:])
    radius = max(round(2.5 * size), 280)
    left = max(0, center_x - radius)
    top = max(0, center_y - radius)
    right = min(frame.shape[1], center_x + radius + 1)
    bottom = min(frame.shape[0], center_y + radius + 1)
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    roi_h, roi_w = hsv.shape[:2]

    # 1. Try dark/black nose marker first (must sit on the bright white shell).
    dark = cv2.inRange(hsv[:, :, 2], 0, BLACK_NOSE_MAX_V)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, MARKER_KERNEL)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    best = None
    best_area = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (MIN_NOSE_AREA <= area <= size * size * 0.25) or area <= best_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        # Ignore background shadows touching the edge of the search window.
        if x <= 2 or y <= 2 or x + w >= roi_w - 2 or y + h >= roi_h - 2:
            continue
        candidate = (left + x + w // 2, top + y + h // 2)
        if dist(candidate, shepherd.center) < 35:
            continue
        # Verify the dark patch is surrounded by the bright white shell (not dark floor).
        blob_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.drawContours(blob_mask, [contour], -1, 255, cv2.FILLED)
        ring = cv2.subtract(cv2.dilate(blob_mask, ring_kernel), blob_mask)
        bright_ring = cv2.inRange(hsv[:, :, 2], 140, 255)
        ring_pixels = cv2.countNonZero(ring)
        if ring_pixels == 0 or cv2.countNonZero(cv2.bitwise_and(bright_ring, ring)) / ring_pixels < 0.70:
            continue
        best = candidate
        best_area = area
    if best is not None:
        return best
    # 2. Fallback to white-shell rear edge detection.
    local_center = (center_x - left, center_y - top)
    front = front_from_shell(hsv, local_center, size)
    larger_scale = round(0.24 * min(hsv.shape[:2]))
    if front is None and larger_scale > size:
        front = front_from_shell(hsv, local_center, larger_scale)
    return (left + front[0], top + front[1]) if front is not None else None

def combine_red_lights(target, targets):
    """Enclose the selected red light and its nearby matching light, if visible."""
    x, y, width, height = target.box
    companion = None
    closest_distance = float("inf")
    for candidate in targets:
        if candidate is target:
            continue
        area_ratio = min(target.area, candidate.area) / max(target.area, candidate.area)
        if area_ratio < RED_LIGHT_MIN_AREA_RATIO:
            continue
        _, _, other_width, other_height = candidate.box
        smaller_side = min(width, height, other_width, other_height)
        distance = dist(target.center, candidate.center)
        if distance <= smaller_side * RED_LIGHT_MAX_DISTANCE_RATIO and distance < closest_distance:
            companion = candidate
            closest_distance = distance

    if companion is None:
        return target

    other_x, other_y, other_width, other_height = companion.box
    left = min(x, other_x)
    top = min(y, other_y)
    right = max(x + width, other_x + other_width)
    bottom = max(y + height, other_y + other_height)
    return Detection((left, top, right - left, bottom - top), target.area + companion.area)

def merge_nearby_detections(targets, distance_ratio=1.35):
    """Merge nearby blobs belonging to the same robot (e.g., left/right top LEDs)."""
    merged = list(targets)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                ax, ay, aw, ah = a.box
                bx, by, bw, bh = b.box
                if dist(a.center, b.center) <= max(aw, ah, bw, bh) * distance_ratio:
                    left = min(ax, bx)
                    top = min(ay, by)
                    right = max(ax + aw, bx + bw)
                    bottom = max(ay + ah, by + bh)
                    merged[i] = Detection((left, top, right - left, bottom - top), a.area + b.area)
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged
class ThymioDetector:
    """Return current-frame detections and keep the last red target for reacquisition."""

    def __init__(self):
        self.last_shepherd = None
        self.marker = ShepherdMarker()
        self.missed_frames = 0
        self.green_kernel_size = 0
        self.green_kernel = None

    def detect(self, frame, include_masks=False):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        raw_red = cv2.bitwise_or(cv2.inRange(hsv, *RED_LOW), cv2.inRange(hsv, *RED_HIGH))
        raw_red = cv2.bitwise_or(raw_red, cv2.inRange(hsv, *RED_GLOW))
        red_mask = marker_mask(raw_red, MARKER_KERNEL)
        blue_mask = marker_mask(cv2.inRange(hsv, *BLUE), MARKER_KERNEL)
        raw_yellow = cv2.inRange(hsv, *YELLOW)
        yellow_mask = cv2.morphologyEx(raw_yellow, cv2.MORPH_OPEN, MARKER_KERNEL)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, YELLOW_CLOSE_KERNEL)
        raw_green = cv2.inRange(hsv, *GREEN)

        scale = min(frame.shape[:2]) / GREEN_REFERENCE_SIZE
        kernel_size = max(3, round(GREEN_OPEN_SIZE * scale))
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size != self.green_kernel_size:
            self.green_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            self.green_kernel_size = kernel_size
        green_mask = marker_mask(raw_green, self.green_kernel)

        red_targets = [target for target, _ in marker_contours(red_mask, MIN_RED_AREA)]
        blue_targets = [target for target, _ in marker_contours(blue_mask, MIN_BLUE_AREA)]
        yellow_targets = [target for target, _ in marker_contours(yellow_mask, MIN_YELLOW_AREA)]
        green_contours = marker_contours(green_mask, MIN_GREEN_AREA * scale ** 2)
        green_targets = [target for target, _ in green_contours]

        found = self.marker.find(frame)
        shepherd, front = (Detection(found[0], found[1]), found[2]) if found else (None, None)
        if shepherd is not None:
            sx, sy = shepherd.center
            ignore_radius = max(shepherd.box[2:]) * 1.6
            yellow_targets = [
                t for t in yellow_targets
                if dist(t.center, (sx, sy)) > ignore_radius
            ]
        yellow_targets = merge_nearby_detections(yellow_targets)
        
        detections = FrameDetections(shepherd, blue_targets, green_targets, yellow_targets, front)
        masks = None
        if include_masks:
            accepted_green = np.zeros_like(green_mask)
            cv2.drawContours(
                accepted_green, [contour for _, contour in green_contours], -1, 255, cv2.FILLED
            )
            masks = {
                "Red": red_mask,
                "Blue": blue_mask,
                "Yellow (Captured)": yellow_mask,
                "Green sheep accepted": accepted_green,
            }
        return detections, masks

    def select_shepherd(self, targets, max_jump):
        if not targets:
            self.missed_frames += 1
            if self.missed_frames > MAX_MISSED_FRAMES:
                self.last_shepherd = None
            return None

        target = max(targets, key=lambda candidate: candidate.area)
        if self.last_shepherd is not None:
            old_center = self.last_shepherd.center
            nearest = min(targets, key=lambda candidate: dist(candidate.center, old_center))
            if dist(nearest.center, old_center) < max_jump:
                target = nearest
        target = combine_red_lights(target, targets)
        self.last_shepherd = target
        self.missed_frames = 0
        return target


def draw_target(frame, target, label, color):
    x, y, width, height = target.box
    cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), color, 2)
    center = target.center
    cv2.circle(frame, center, 4, color, cv2.FILLED)
    label = f"{label} {center}"
    (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    text_x = max(0, min(x, frame.shape[1] - label_width - 2))
    origin = (text_x, max(16, y - 6))
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def show_color_masks(masks):
    tiles = []
    for label, mask in masks.items():
        height, width = mask.shape
        scale = min(1, 480 / width, 300 / height)
        tile = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
        cv2.putText(tile, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        tiles.append(tile)
    cv2.imshow(MASK_WINDOW, np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:]))))


def draw_frame(frame, detections, front, action, driving, last_shepherd):
    shepherd = detections.shepherd
    if shepherd is not None:
        if action.target is not None:
            cv2.line(frame, shepherd.center, action.target.center, (255, 255, 255), 2)
        if front is not None:
            cv2.arrowedLine(frame, shepherd.center, front, (0, 255, 255), 2)
            cv2.circle(frame, front, 5, (0, 255, 255), cv2.FILLED)
        draw_target(frame, shepherd, "Red shepherd", (80, 80, 255))
    elif last_shepherd is not None:
        draw_target(frame, last_shepherd, "Red shepherd last seen", (0, 165, 255))

    for sheep in detections.blue_sheep:
        draw_target(frame, sheep, "Blue sheep", (255, 170, 60))
    for sheep in detections.green_sheep:
        draw_target(frame, sheep, "Green sheep", (80, 255, 80))
    for sheep in detections.captured_sheep:
        draw_target(frame, sheep, "Captured", (0, 230, 255))
    if action.target is not None:
        cv2.circle(frame, action.target.center, 11, (255, 255, 255), 2)

    counts = (f"Shepherd {int(shepherd is not None)}  |  "
              f"Blue {len(detections.blue_sheep)}  |  "
              f"Green {len(detections.green_sheep)}  |  "
              f"Captured {len(detections.captured_sheep)}")
    mode = "Drive" if driving else "Preview"
    left, right = action.wheels
    status = f"{mode} | {action.label} | L {left} R {right}"
    for line, y in ((counts, 26), (status, 50)):
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)


def run_camera(stop_distance, controls=None):
    cap = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    detector = ThymioDetector()
    show_masks = False
    started = False
    previous_wheels = STOP
    try:
        if not cap.isOpened():
            print(f"Cannot open camera {CAMERA_INDEX}. Check config.py and DroidCam.")
            return 1

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera frame unavailable.")
                return 1

            detections, masks = detector.detect(frame, include_masks=show_masks)
            front = detections.front
            action = choose_action(detections, front, stop_distance)
            if controls is not None:
                if controls.take_start_press():
                    started = True
                if not started:
                    action = Action(STOP, "Press S to start", action.target)
                if action.wheels != previous_wheels:
                    controls.send_wheels(action.wheels)
                    previous_wheels = action.wheels

            draw_frame(frame, detections, front, action, controls is not None,
                       detector.last_shepherd)
            cv2.imshow(VIDEO_WINDOW, frame)
            if masks is not None:
                show_color_masks(masks)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                return 0
            if key == ord("s"): # Space or Enter toggles start/pause
                started = not started
                if not started and controls is not None and previous_wheels != STOP:
                    controls.send_wheels(STOP)
                    previous_wheels = STOP
            try:
                if cv2.getWindowProperty(VIDEO_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
            except cv2.error:
                return 0
            if key == ord("m"):
                show_masks = not show_masks
                if not show_masks:
                    try:
                        cv2.destroyWindow(MASK_WINDOW)
                    except cv2.error:
                        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detect Thymio robots and control the red shepherd.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="View wheel commands without connecting.")
    mode.add_argument("--robot-id", help="ID of the red Thymio when multiple robots are connected.")
    parser.add_argument("--tdm-host", default=TDM_HOST, help=f"Thymio Suite host (default: {TDM_HOST}).")
    parser.add_argument("--tdm-port", type=int, default=TDM_PORT,
                        help=f"Thymio Suite TCP port (default: {TDM_PORT}).")
    parser.add_argument("--stop-distance", type=float, help="Stopping distance in camera pixels.")
    args = parser.parse_args()
    if not 1 <= args.tdm_port <= 65535:
        parser.error("--tdm-port must be between 1 and 65535")
    if args.stop_distance is not None and not 0 < args.stop_distance < float("inf"):
        parser.error("--stop-distance must be a positive finite number")

    try:
        if args.preview:
            return run_camera(args.stop_distance)
        with connect_robot(args.robot_id, args.tdm_host, args.tdm_port) as controls:
            return run_camera(args.stop_distance, controls)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())