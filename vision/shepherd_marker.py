"""Marcadores ArUco da arena: Pastor (ID 0), Curral Azul (ID 1) e Curral Verde (ID 2).

Gerar os 3 marcadores para imprimir:   python vision/shepherd_marker.py
"""
from __future__ import annotations

import cv2
import numpy as np

SHEPHERD_MARKER_ID = 0
BLUE_CORRAL_ID = 1
GREEN_CORRAL_ID = 2
HOLD_FRAMES = 10  # Mantem a ultima leitura do pastor durante breves falhas
# 8 Dez: os currais sao fixos. Uma leitura errada (ex.: o ArUco do pastor tremido lido como ID 1)
# mudava o curral de sitio -> o papel do curral passava a ser visto como ovelha. Agora:
CORRAL_CONFIRM_FRAMES = 3   # 1.a vez: tem de ser visto 3 frames no mesmo sitio
CORRAL_MOVE_FRAMES = 30     # mudar de sitio: 30 frames (~2 s) seguidas no sitio novo (se o mudarem a mao)


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


class ArenaMarkers:
    def __init__(
        self,
        shepherd_id: int = SHEPHERD_MARKER_ID,
        blue_corral_id: int = BLUE_CORRAL_ID,
        green_corral_id: int = GREEN_CORRAL_ID,
    ):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # Mais tolerante a imagem tremida (pastor a rodar). Testado com desfoque sintetico:
        # desfoque de 21 px passou de 2/40 para 40/40 deteccoes, sem piorar a direcao.
        params.polygonalApproxAccuracyRate = 0.06
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 6
        params.perspectiveRemovePixelPerCell = 8
        params.maxErroneousBitsInBorderRate = 0.5
        self.detector = cv2.aruco.ArucoDetector(_dictionary(), params)
        self.shepherd_id = shepherd_id
        self.blue_corral_id = blue_corral_id
        self.green_corral_id = green_corral_id
        self._last_shepherd = None
        self._missed_shepherd = 0
        # Currais sao estaticos: mantem a ultima posicao mesmo se um robo os tapar.
        self._blue_corral = None
        self._green_corral = None
        self._candidate = {"_blue_corral": None, "_green_corral": None}   # (box, area, vezes)

    @staticmethod
    def _same_place(box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        size = max(aw, ah, bw, bh)
        return abs((ax + aw / 2) - (bx + bw / 2)) < 0.5 * size and abs((ay + ah / 2) - (by + bh / 2)) < 0.5 * size

    def _update_corral(self, key, box, area, shepherd_box):
        """Curral fixo: so aceita leituras no mesmo sitio; mudar de sitio exige muitas leituras."""
        if shepherd_box is not None and self._same_place(shepherd_box, box):
            return   # e o ArUco do pastor mal lido
        stored = getattr(self, key)
        if stored is not None and self._same_place(stored[0], box):
            setattr(self, key, (box, area))
            self._candidate[key] = None
            return
        cand = self._candidate[key]
        count = cand[2] + 1 if cand is not None and self._same_place(cand[0], box) else 1
        self._candidate[key] = (box, area, count)
        if count >= (CORRAL_CONFIRM_FRAMES if stored is None else CORRAL_MOVE_FRAMES):
            setattr(self, key, (box, area))
            self._candidate[key] = None

    def find_all(self, frame):
        """Devolve (shepherd, blue_corral, green_corral).

        shepherd     = (box, area, front) ou None
        blue_corral  = (box, area) ou None
        green_corral = (box, area) ou None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        found_shepherd = None
        corral_reads = []
        if ids is not None:
            for c, raw_id in zip(corners, ids.flatten()):
                marker_id = int(raw_id)
                pts = c.reshape(4, 2)  # TL, TR, BR, BL
                box = cv2.boundingRect(pts.astype(np.int32))
                area = float(cv2.contourArea(pts))
                if marker_id == self.shepherd_id:
                    front = (pts[0] + pts[1]) / 2
                    found_shepherd = (
                        box,
                        area,
                        (round(float(front[0])), round(float(front[1]))),
                    )
                elif marker_id == self.blue_corral_id:
                    corral_reads.append(("_blue_corral", box, area))
                elif marker_id == self.green_corral_id:
                    corral_reads.append(("_green_corral", box, area))
        shepherd_box = (found_shepherd or self._last_shepherd or (None,))[0]
        for key, box, area in corral_reads:
            self._update_corral(key, box, area, shepherd_box)

        if found_shepherd is not None:
            self._last_shepherd = found_shepherd
            self._missed_shepherd = 0
        else:
            self._missed_shepherd += 1
            if self._missed_shepherd > HOLD_FRAMES:
                self._last_shepherd = None

        return self._last_shepherd, self._blue_corral, self._green_corral


def _save_marker(marker_id: int, label: str, filename: str):
    img = cv2.aruco.generateImageMarker(_dictionary(), marker_id, 500)
    img = cv2.copyMakeBorder(img, 150, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, label, (100, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 4)
    cv2.imwrite(filename, img)
    print(f"Escrito {filename} (ID {marker_id}).")


if __name__ == "__main__":
    _save_marker(SHEPHERD_MARKER_ID, "FRENTE", f"marker_id{SHEPHERD_MARKER_ID}_shepherd.png")
    _save_marker(BLUE_CORRAL_ID, "CURRAL AZUL", f"marker_id{BLUE_CORRAL_ID}_corral_blue.png")
    _save_marker(GREEN_CORRAL_ID, "CURRAL VERDE", f"marker_id{GREEN_CORRAL_ID}_corral_green.png")