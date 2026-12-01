"""Pastor identificado por um marcador ArUco: posição + direção numa só deteção.

Colar o marcador (ID 0) em cima do Thymio pastor, com o TOPO do marcador virado
para a frente do robô (o lado dos sensores de proximidade).

Gerar o marcador para imprimir:   python shepherd_marker.py
"""
from __future__ import annotations

import cv2
import numpy as np

SHEPHERD_MARKER_ID = 0
HOLD_FRAMES = 5   # se o marcador falhar 1-2 frames, mantém a última leitura


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


class ShepherdMarker:
    def __init__(self, marker_id: int = SHEPHERD_MARKER_ID):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(_dictionary(), params)
        self.marker_id = marker_id
        self._last = None
        self._missed = 0

    def find(self, frame):
        """Devolve (box, area, front) ou None.

        box   = (x, y, w, h) à volta do marcador, em pixels
        area  = área do marcador em pixels
        front = ponto no meio do lado de cima do marcador (para onde o robô aponta)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                if int(i) != self.marker_id:
                    continue
                pts = c.reshape(4, 2)                      # TL, TR, BR, BL
                box = cv2.boundingRect(pts.astype(np.int32))
                front = (pts[0] + pts[1]) / 2
                self._last = (box, float(cv2.contourArea(pts)),
                              (round(float(front[0])), round(float(front[1]))))
                self._missed = 0
                return self._last
        self._missed += 1
        if self._missed > HOLD_FRAMES:
            self._last = None
        return self._last


if __name__ == "__main__":
    img = cv2.aruco.generateImageMarker(_dictionary(), SHEPHERD_MARKER_ID, 500)
    img = cv2.copyMakeBorder(img, 150, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, "FRENTE", (200, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
    out = f"shepherd_marker_id{SHEPHERD_MARKER_ID}.png"
    cv2.imwrite(out, img)
    print(f"Escrito {out}. Imprimir com o marcador preto a ~5-6 cm de lado.")
