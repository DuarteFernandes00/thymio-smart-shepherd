"""Lightweight tests for code fixes. No Thymio hardware or mobile camera required."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vision'))
import track_thymio_camera as camera
from shepherd_action import Action, ShepherdController, STOP, BEACON_CORRAL


class FixTests(unittest.TestCase):
    @staticmethod
    def sheep_hue(hue):
        hsv = np.zeros((480, 640, 3), dtype=np.uint8)
        hsv[190:278, 250:338] = (0, 0, 225)
        hsv[200:240, 268:312] = (hue, 180, 210)
        hsv = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2HSV)
        detector = camera.ThymioDetector()
        return detector.detect_white(
            hsv,
            cv2.inRange(hsv, *camera.BLUE),
            cv2.inRange(hsv, *camera.GREEN),
            None, (None, None), 8.0,
        )[:2]

    def test_green_hsv_misclassification_fixed(self):
        for hue in (50, 70, 80, 82, 84, 86):
            blues, greens = self.sheep_hue(hue)
            self.assertEqual(len(blues), 0, f'green H={hue} became blue')
            self.assertEqual(len(greens), 1, f'green H={hue} not detected')
        blues, greens = self.sheep_hue(110)
        self.assertEqual((len(blues), len(greens)), (1, 0))

    def test_carried_sheep_never_switches_class(self):
        c = ShepherdController()
        c.carrying_class = 'green'
        c.last_sheep_pos = (350, 200)
        shepherd = camera.Detection((180,180,40,40), (5.6*8)**2)
        blue = camera.Detection((287,190,20,20), 400)
        green = camera.Detection((340,190,20,20), 400)
        detections = camera.FrameDetections(shepherd, [blue], [green])
        self.assertEqual(c._carried_blob(detections, shepherd), [green])
        detections.green_sheep=[]
        self.assertEqual(c._carried_blob(detections, shepherd), [])

    def test_delivery_needs_fresh_ack(self):
        c = ShepherdController()
        c.carrying_class = 'green'
        c.first_capture = 90
        c.run_start = 85
        c._enter('dropping', 100)
        self.assertEqual(c.deliveries, 0)
        c.heard = {21: 99.0}  # Old ack cannot confirm this delivery.
        action = c._drop(108)
        self.assertIsInstance(action, Action)
        self.assertEqual(action.wheels, STOP)
        self.assertEqual(action.beacon, BEACON_CORRAL)
        self.assertEqual(c.deliveries, 0)
        self.assertEqual(c.state, 'dropping')
        c.heard = {21: 108.1}
        self.assertIsNone(c._drop(108.2))
        self.assertEqual(c.deliveries, 1)
        self.assertEqual(c.state, 'leaving')

    def test_independent_sheep_classes(self):
        blue = (ROOT / 'aseba/sheep/sheep_blue.aesl').read_text()
        green = (ROOT / 'aseba/sheep/sheep_green.aesl').read_text()
        self.assertIn('var SHEEP_CLASS = 0', blue)
        self.assertIn('var SHEEP_CLASS = 1', green)
        self.assertIn('call leds.top(0, 32, 0)', green)


if __name__ == '__main__':
    unittest.main()
