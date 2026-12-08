"""Detect ArUco shepherd + corrals and blue/green/captured sheep from a camera.

Run with: python vision/track_thymio_camera.py
Use --preview to view detections and commands without connecting.
Keys: S = start/pause | R = reset shepherd state | M = color masks | Q / Esc = quit.
Calibrar cores no local: carrega B (azul), G (verde) ou P (roxo) e depois clica na ovelha.
Click on the video to print the HSV of that spot (to tune the color ranges).
"""

import argparse
import sys
import time
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from config import CAMERA_URL
from shepherd_action import (
    BEACON_OFF,
    STOP,
    TDM_HOST,
    TDM_PORT,
    Action,
    ShepherdController,
    CAPTURE_MODE,
    connect_robot,
    px_per_cm,
)
from shepherd_marker import ArenaMarkers

if sys.platform == "win32":
    CAMERA_INDEX = 0  # Camo virtual camera.
    CAMERA_BACKEND = cv2.CAP_DSHOW
elif sys.platform == "darwin":
    CAMERA_INDEX = 1  # iPhone Continuity Camera.
    CAMERA_BACKEND = cv2.CAP_AVFOUNDATION
else:
    CAMERA_INDEX = CAMERA_URL
    CAMERA_BACKEND = cv2.CAP_ANY

# OpenCV HSV: H=0..179, S and V=0..255.
RED_MIN_SATURATION = 160
RED_LOW = ((0, RED_MIN_SATURATION, 70), (8, 255, 255))
RED_HIGH = ((172, RED_MIN_SATURATION, 70), (179, 255, 255))
# Medido nas capturas de 1 Dez: a carapaca fica pouco saturada (S mediano ~60), mas o H separa bem
# (azul ~123, roxo ~141). Por isso S minimo baixo e a separacao faz-se pelo H.
BLUE = ((96, 35, 140), (130, 255, 255))
GREEN = ((38, 90, 70), (88, 255, 255))
PURPLE = ((134, 40, 140), (168, 255, 255))
LED_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

# --- 8 Dez: deteccao das ovelhas pelo CORPO (robo claro), nao so pela cor do LED -------------
# De dia (luz da janela) o LED azul nao se distingue da carapaca branca: tudo o que e branco
# (ovelhas, pastor, papel dos currais) ficava "azul" e juntava-se num blob gigante.
# Modo "white": ovelha = mancha clara do tamanho de um Thymio, tirando o pastor e o papel dos
# currais. Verde se tiver bastante verde la dentro, senao azul. (A classe certa vem do IR.)
# Tecla C alterna "white" <-> "color" (o modo antigo, so pela cor do LED).
SHEEP_DETECT = "white"
WHITE = ((0, 0, 195), (179, 120, 255))   # claro e pouco saturado (o chao de madeira e mais escuro)
THYMIO_CM = 11
SHEPHERD_BODY_CM = 10      # apaga um circulo deste raio a volta do ArUco do pastor (o ArUco nao esta
                           # no centro do robo: com 9.5 sobrava carapaca que se colava a ovelha)
CORRAL_PAPER_SCALE = 1.9   # apaga o papel do curral: caixa do ArUco aumentada
SHEEP_MIN_AREA = 0.15      # area aceite, em fracoes de um Thymio (11x11 cm) visto de cima
SHEEP_MAX_AREA = 3.5
# 8 Dez (tarde): com menos sol o LED azul fica MUITO saturado (S 110-230) e ate cor de ciano (H 88-91):
# nao era "branco" (S<=120) nem "azul" (H>=96) -> ovelha bem azul invisivel. O corpo passa a ser
# branco OU azul largo OU verde; e para dizer "verde" usa-se so verde a serio (H<=80).
BLUE_BODY = ((85, 80, 170), (130, 255, 255))   # S>=80: o chao com luz da janela fica azulado mas S~40
GREEN_CLASS = ((38, 90, 70), (80, 255, 255))
GREEN_FRACTION = 0.06      # verde se pelo menos 6% da mancha for verde (o LED da bateria e menos)
MIN_LED_FRACTION = 0.15    # pelo menos 15% da mancha com cor de LED (azul ou verde). Medido nas tuas
                           # capturas: ovelhas 0.41-0.58 (noite e dia); pastor e reflexo do candeeiro 0.00

SHEPHERD_IGNORE_CM = 6.5  # Cores a menos disto do centro do pastor sao reflexos no proprio pastor
MIN_BLUE_AREA = 250
MIN_PURPLE_AREA = 550
GREEN_REFERENCE_SIZE = 720
GREEN_OPEN_SIZE = 13
MIN_GREEN_AREA = 320
MARKER_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

RESEND_EVERY = 0.5  # Reenvia as rodas mesmo sem mudanca (se um comando se perder, o robo nao fica parado)
VIDEO_WINDOW = "Thymio Camera control"
MASK_WINDOW = "Color masks"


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
    blue_corral: Detection | None = None
    green_corral: Detection | None = None
    shepherd_fresh: bool = True   # False = posicao do pastor guardada de um frame anterior (ArUco falhou)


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


def keep_dominant_color(a_targets, b_targets, min_near=110):
    """O mesmo robo pode aparecer com duas cores (ex.: o brilho azul no chao de madeira parece roxo).
    Quando um blob de cada cor esta no mesmo sitio, fica so o maior."""
    def near(a, b):
        size = max(a.box[2], a.box[3], b.box[2], b.box[3])
        return dist(a.center, b.center) <= max(min_near, 0.8 * size)
    keep_a = [a for a in a_targets if all(not near(a, b) or a.area >= b.area for b in b_targets)]
    keep_b = [b for b in b_targets if all(not near(a, b) or b.area > a.area for a in a_targets)]
    return keep_a, keep_b


def merge_nearby_detections(targets, distance_ratio=1.35, max_size=None):
    """Merge nearby blobs belonging to the same robot (e.g., left/right top LEDs).
    max_size: nunca junta se o resultado ficar maior que isto (evita o blob gigante em cadeia)."""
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
                    if max_size is not None and max(right - left, bottom - top) > max_size:
                        continue
                    merged[i] = Detection((left, top, right - left, bottom - top), a.area + b.area)
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged


class ThymioDetector:
    """Detect ArUco shepherd/corrals and HSV sheep."""

    def __init__(self):
        self.markers = ArenaMarkers()
        self.green_kernel_size = 0
        self.green_kernel = None
        self.last_ppc = None   # px/cm da ultima vez que viu o pastor

    def detect_white(self, hsv, raw_blue, raw_green, shepherd, corrals, ppc):
        """Ovelhas = manchas claras do tamanho de um Thymio (sem o pastor nem o papel dos currais)."""
        body_color = cv2.bitwise_or(cv2.inRange(hsv, *BLUE_BODY), raw_green)
        led_mask = cv2.bitwise_or(body_color, raw_blue)          # cor de LED (para a fracao minima)
        green_class = cv2.inRange(hsv, *GREEN_CLASS)
        white = cv2.bitwise_or(cv2.inRange(hsv, *WHITE), body_color)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, MARKER_KERNEL)
        if shepherd is not None and ppc:
            cv2.circle(white, shepherd.center, round(SHEPHERD_BODY_CM * ppc), 0, cv2.FILLED)
        for corral in corrals:
            if corral is not None:
                cx, cy = corral.center
                half = round(max(corral.box[2:]) * CORRAL_PAPER_SCALE / 2)
                cv2.rectangle(white, (cx - half, cy - half), (cx + half, cy + half), 0, cv2.FILLED)
        k = max(5, round(2 * ppc)) if ppc else 9
        k += (k + 1) % 2
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        thymio_area = (THYMIO_CM * ppc) ** 2 if ppc else None
        blue, green = [], []
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            if thymio_area is not None:
                if not SHEEP_MIN_AREA * thymio_area <= area <= SHEEP_MAX_AREA * thymio_area:
                    continue
            elif area < 800:
                continue
            if max(w, h) > 2.5 * max(1, min(w, h)):   # tiras compridas (reflexo, borda) nao sao robos
                continue
            inside = np.zeros_like(white)
            cv2.drawContours(inside, [contour], -1, 255, cv2.FILLED)
            green_px = cv2.countNonZero(cv2.bitwise_and(green_class, inside))
            led = cv2.bitwise_and(led_mask, inside)
            led_px = cv2.countNonZero(led)
            if led_px < MIN_LED_FRACTION * area:      # reflexo de luz, papel, pastor sem ArUco...
                continue
            # A caixa e a da parte COLORIDA da mancha: se a ovelha encostar a um reflexo claro,
            # o centro continua a ser o da ovelha (e nao o meio dos dois)
            box = cv2.boundingRect(cv2.findNonZero(led))
            (green if green_px >= GREEN_FRACTION * area else blue).append(Detection(box, led_px))
        return blue, green, white

    def detect(self, frame, include_masks=False):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        found_shepherd, found_blue_corral, found_green_corral = self.markers.find_all(frame)
        shepherd, front = (
            (Detection(found_shepherd[0], found_shepherd[1]), found_shepherd[2])
            if found_shepherd
            else (None, None)
        )
        blue_corral = Detection(*found_blue_corral) if found_blue_corral else None
        green_corral = Detection(*found_green_corral) if found_green_corral else None
        if shepherd is not None:
            self.last_ppc = px_per_cm(shepherd)
        ppc = self.last_ppc
        max_blob = 1.6 * THYMIO_CM * ppc if ppc else None
        raw_blue = cv2.inRange(hsv, *BLUE)
        blue_mask = cv2.morphologyEx(raw_blue, cv2.MORPH_OPEN, MARKER_KERNEL)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, LED_CLOSE_KERNEL)

        raw_purple = cv2.inRange(hsv, *PURPLE)
        purple_mask = cv2.morphologyEx(raw_purple, cv2.MORPH_OPEN, MARKER_KERNEL)
        purple_mask = cv2.morphologyEx(purple_mask, cv2.MORPH_CLOSE, LED_CLOSE_KERNEL)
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

        blue_targets = merge_nearby_detections(
            [target for target, _ in marker_contours(blue_mask, 140)],
            distance_ratio=1.5, max_size=max_blob,
        )
        blue_targets = [t for t in blue_targets if t.area >= MIN_BLUE_AREA]

        purple_targets = merge_nearby_detections(
            [target for target, _ in marker_contours(purple_mask, 140)],
            distance_ratio=1.5, max_size=max_blob,
        )
        purple_targets = [t for t in purple_targets if t.area >= MIN_PURPLE_AREA]
        if CAPTURE_MODE == "ir":
            purple_targets = []  # modo IR: a ovelha nao fica roxa, o roxo nao interessa

        blue_targets, purple_targets = keep_dominant_color(blue_targets, purple_targets)

        green_contours = marker_contours(green_mask, MIN_GREEN_AREA * scale ** 2)
        green_targets = merge_nearby_detections(
            [target for target, _ in green_contours],
            distance_ratio=2.2, max_size=max_blob,
        )
        green_targets = [g for g in green_targets if g.area >= MIN_GREEN_AREA * scale ** 2]
        green_targets, purple_targets = keep_dominant_color(green_targets, purple_targets)
        # O centro muito brilhante da ovelha verde parece azul-claro: no mesmo sitio fica a maior
        blue_targets, green_targets = keep_dominant_color(blue_targets, green_targets)

        white_mask = None
        if SHEEP_DETECT == "white":
            blue_targets, green_targets, white_mask = self.detect_white(
                hsv, raw_blue, raw_green, shepherd, (blue_corral, green_corral), ppc)
            purple_targets = []

        if shepherd is not None:
            sx, sy = shepherd.center
            shepherd_ignore = SHEPHERD_IGNORE_CM * px_per_cm(shepherd)
            blue_targets = [t for t in blue_targets if dist(t.center, (sx, sy)) > shepherd_ignore]
            green_targets = [t for t in green_targets if dist(t.center, (sx, sy)) > shepherd_ignore]
            purple_targets = [t for t in purple_targets if dist(t.center, (sx, sy)) > shepherd_ignore]

        for corral in (blue_corral, green_corral):
            if corral is not None:
                cx, cy = corral.center
                corral_ignore = max(corral.box[2:]) * 0.5  # so blobs mesmo em cima do papel
                blue_targets = [t for t in blue_targets if dist(t.center, (cx, cy)) > corral_ignore]
                green_targets = [t for t in green_targets if dist(t.center, (cx, cy)) > corral_ignore]

        detections = FrameDetections(
            shepherd,
            blue_targets,
            green_targets,
            purple_targets,
            front,
            blue_corral,
            green_corral,
            shepherd_fresh=self.markers._missed_shepherd == 0,
        )
        masks = None
        if include_masks:
            raw_red = cv2.bitwise_or(cv2.inRange(hsv, *RED_LOW), cv2.inRange(hsv, *RED_HIGH))
            red_mask = marker_mask(raw_red, MARKER_KERNEL)
            accepted_green = np.zeros_like(green_mask)
            cv2.drawContours(
                accepted_green, [contour for _, contour in green_contours], -1, 255, cv2.FILLED
            )
            masks = {
                "Red" if white_mask is None else "White (sheep bodies)": red_mask if white_mask is None else white_mask,
                "Blue": blue_mask,
                "Purple (Captured)": purple_mask,
                "Green sheep accepted": accepted_green,
            }
        return detections, masks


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


def draw_frame(frame, detections, front, action, driving):
    if detections.blue_corral is not None:
        draw_target(frame, detections.blue_corral, "Blue corral [ID 1]", (255, 130, 0))
    if detections.green_corral is not None:
        draw_target(frame, detections.green_corral, "Green corral [ID 2]", (0, 200, 0))

    shepherd = detections.shepherd
    if shepherd is not None:
        if action.target is not None:
            cv2.line(frame, shepherd.center, action.target.center, (255, 255, 255), 2)
        if front is not None:
            cv2.arrowedLine(frame, shepherd.center, front, (0, 255, 255), 2)
            cv2.circle(frame, front, 5, (0, 255, 255), cv2.FILLED)
        draw_target(frame, shepherd, "Shepherd [ID 0]", (80, 80, 255))

    for sheep in detections.blue_sheep:
        draw_target(frame, sheep, "Blue sheep", (255, 170, 60))
    for sheep in detections.green_sheep:
        draw_target(frame, sheep, "Green sheep", (80, 255, 80))
    for sheep in detections.captured_sheep:
        draw_target(frame, sheep, "Captured", (0, 230, 255))
    if action.target is not None:
        cv2.circle(frame, action.target.center, 11, (255, 255, 255), 2)

    counts = (
        f"Shepherd {int(shepherd is not None)} | "
        f"Blue {len(detections.blue_sheep)} | "
        f"Green {len(detections.green_sheep)} | "
        f"Captured {len(detections.captured_sheep)}"
    )
    mode = "Drive" if driving else "Preview"
    left, right = action.wheels
    status = f"{mode} | {action.label} | L {left} R {right}"
    for line, y in ((counts, 26), (status, 50)):
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)


def calibrated_range(h, s, v, hue_margin=12):
    """Intervalo HSV a volta de uma cor medida no local (para usar com luz diferente)."""
    low = (max(0, int(h) - hue_margin), max(25, int(s * 0.5)), max(70, int(v * 0.55)))
    high = (min(179, int(h) + hue_margin), 255, 255)
    return low, high


def print_hsv_at_click(event, x, y, flags, param):
    """Clique no video: imprime o HSV mediano a volta do ponto (para afinar as cores).
    Se antes carregaste em B / G / P, usa esse ponto para recalibrar essa cor."""
    global BLUE, GREEN, PURPLE
    frame = param.get("frame")
    if event != cv2.EVENT_LBUTTONDOWN or frame is None:
        return
    patch = frame[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
    h, s, v = np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)
    target = param.pop("calibrate", None)
    if target is not None:
        new = calibrated_range(h, s, v)
        if target == "blue":
            BLUE = new
        elif target == "green":
            GREEN = new
        else:
            PURPLE = new
        print(f"*** {target.upper()} recalibrado: {new}  (H={h:.0f} S={s:.0f} V={v:.0f})", flush=True)
        print(f"    Para ficar para sempre, poe no topo do ficheiro: {target.upper()} = {new}", flush=True)
        return
    print(
        f"HSV em ({x},{y}): H={h:.0f} S={s:.0f} V={v:.0f}   "
        f"[BLUE H {BLUE[0][0]}-{BLUE[1][0]} | PURPLE H {PURPLE[0][0]}-{PURPLE[1][0]} "
        f"S>={PURPLE[0][1]} V>={PURPLE[0][2]}]",
        flush=True,
    )


def run_camera(stop_distance, controls=None):
    cap = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    detector = ThymioDetector()
    controller = ShepherdController()
    cv2.namedWindow(VIDEO_WINDOW)
    clicked = {"frame": None}
    cv2.setMouseCallback(VIDEO_WINDOW, print_hsv_at_click, clicked)
    show_masks = False
    started = False
    previous_wheels = STOP
    previous_beacon = BEACON_OFF
    last_wheels_sent = 0.0
    previous_status = None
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

            if controls is not None:
                controls.poll()
                if not started:
                    action = Action(STOP, "Press S to start", beacon=BEACON_OFF)
                else:
                    action = controller.step(detections, front, stop_distance, heard=controls.heard)
                if action.beacon != previous_beacon:
                    controls.send_beacon(action.beacon)
                    print(f"   ({action.label})", flush=True)
                    previous_beacon = action.beacon
                now_t = time.monotonic()
                if action.wheels != previous_wheels or now_t - last_wheels_sent > RESEND_EVERY:
                    controls.send_wheels(action.wheels)
                    previous_wheels = action.wheels
                    last_wheels_sent = now_t
            else:
                action = controller.step(detections, front, stop_distance)

            clicked["frame"] = frame.copy()  # copia sem desenhos, para o clique de HSV
            # Escreve no terminal sempre que o "o que o pastor esta a fazer" muda
            parts = action.label.split(" | ")
            if len(parts) > 1 and parts[-1].startswith(("Forward", "Turn", "Arc")):
                parts = parts[:-1]  # ignora so o "como" (Forward/Turn); mostra o "o que" completo
            status = " | ".join(parts)
            if status != previous_status:
                print(f"   estado: {action.label}", flush=True)
                previous_status = status
            draw_frame(frame, detections, front, action, controls is not None)
            cv2.imshow(VIDEO_WINDOW, frame)
            if masks is not None:
                show_color_masks(masks)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                return 0
            if key == ord("s"):
                started = not started
                if not started and controls is not None:
                    if previous_wheels != STOP:
                        controls.send_wheels(STOP)
                        previous_wheels = STOP
            if key == ord("c"):
                global SHEEP_DETECT
                SHEEP_DETECT = "color" if SHEEP_DETECT == "white" else "white"
                print(f"Deteccao das ovelhas: {SHEEP_DETECT}", flush=True)
            if key == ord("r"):
                controller.reset()
                print("Shepherd state reset to hunting.", flush=True)
            try:
                if cv2.getWindowProperty(VIDEO_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
            except cv2.error:
                return 0
            for letter, color in (("b", "blue"), ("g", "green"), ("p", "purple")):
                if key == ord(letter):
                    clicked["calibrate"] = color
                    print(f"Calibrar {color}: clica agora no corpo da ovelha (nao no centro branco).",
                          flush=True)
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