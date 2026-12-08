"""Vision regressions: detect sheep over a light floor without relying on white segmentation."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vision'))
from shepherd_marker import _dictionary
from track_thymio_camera import ThymioDetector


class VisionOnWhiteFloor(unittest.TestCase):
    def make_frame(self, blue=True, green=True):
        frame = np.full((720, 1000, 3), (216, 217, 215), dtype=np.uint8)
        # Shepherd ArUco (ID 0), approximately 5.6 cm across.
        marker = cv2.aruco.generateImageMarker(_dictionary(), 0, 200)
        marker = cv2.resize(marker, (58, 58))
        frame[580:638, 90:148] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        if blue:
            cv2.ellipse(frame, (335, 285), (49, 47), 0, 0, 360, (238, 238, 238), -1)
            cv2.circle(frame, (335, 285), 32, (245, 216, 188), -1)
            cv2.circle(frame, (335, 285), 17, (248, 128, 56), -1)
        if green:
            cv2.ellipse(frame, (680, 290), (50, 49), 0, 0, 360, (240, 240, 240), -1)
            cv2.circle(frame, (680, 290), 30, (199, 246, 194), -1)
            cv2.circle(frame, (680, 290), 17, (44, 220, 35), -1)
        return frame

    def test_detects_both_sheep_on_light_floor(self):
        result, _ = ThymioDetector().detect(self.make_frame())
        self.assertIsNotNone(result.shepherd)
        self.assertEqual(len(result.blue_sheep), 1)
        self.assertEqual(len(result.green_sheep), 1)

    def test_no_false_sheep_on_light_floor(self):
        result, _ = ThymioDetector().detect(self.make_frame(blue=False, green=False))
        self.assertEqual(len(result.blue_sheep), 0)
        self.assertEqual(len(result.green_sheep), 0)

    def test_blue_only(self):
        result, _ = ThymioDetector().detect(self.make_frame(green=False))
        self.assertEqual(len(result.blue_sheep), 1)
        self.assertEqual(len(result.green_sheep), 0)

    def test_green_only(self):
        result, _ = ThymioDetector().detect(self.make_frame(blue=False))
        self.assertEqual(len(result.blue_sheep), 0)
        self.assertEqual(len(result.green_sheep), 1)


if __name__ == '__main__':
    unittest.main()
