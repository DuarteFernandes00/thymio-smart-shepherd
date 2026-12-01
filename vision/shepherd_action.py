"""Choose wheel speeds + IR beacon codes and send them to the shepherd via Thymio Suite."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import atan2, degrees, dist, hypot, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from track_thymio_camera import Detection

try:
    from tdmclient import ClientAsync
    from tdmclient.clientasync import NodeLockError
except ModuleNotFoundError as error:
    if error.name != "tdmclient":
        raise
    ClientAsync = None

TDM_HOST = "127.0.0.1"
TDM_PORT = 8596
STOP = (0, 0)

# ---------------------------------------------------------------------------
# ESCALA: mede com uma regua o lado do quadrado PRETO do ArUco do pastor (cm).
# Todas as distancias abaixo estao em cm reais (centro a centro dos robos);
# o codigo converte para pixels com este valor. O Thymio tem ~11 cm.
SHEPHERD_MARKER_CM = 5.6
# ---------------------------------------------------------------------------
CAPTURE_RANGE_CM = 25      # Abaixo disto aproxima-se devagar (CREEP_SPEED)
CONTACT_CM = 14            # Abaixo disto para (quase a tocar)
NEAR_CAPTURE_CM = 28       # Roxo a menos disto do pastor conta como "ovelha capturada perto"
RETURN_CM = 25             # Escolta: ovelha mais longe do que isto -> pastor VOLTA atras dela (IR=1)
RESUME_CM = 18             # ...e retoma a escolta quando ela esta a menos disto
CORRAL_RADIUS_CM = 10      # Zona do curral (a volta do centro do ArUco do curral)
SHEEP_INSIDE_CM = 14       # Ovelha conta como "dentro" a menos disto do centro do curral
DETOUR_CM = 18             # Desvio lateral para contornar a ovelha

FORWARD_SPEED = 210
CREEP_SPEED = 90
ESCORT_SPEED = 120         # Bem abaixo do maximo da ovelha (190)
TURN_SPEED = 95
ESCORT_TURN_SPEED = 110    # Roda depressa q.b. para a ovelha nao ficar muito tempo sem o ver de lado
LEAVE_SPEED = 160
PIVOT_ANGLE = 50           # Graus: acima disto roda no sitio; abaixo, curva enquanto anda
STEER_GAIN = 2.0           # Diferenca entre rodas por grau de erro
PASS_ALIGN_ANGLE = 40      # So atravessa o curral se estiver virado para ele (graus)
BLOCK_ANGLE = 45           # Ovelha "no caminho" do curral se estiver dentro deste cone
CAPTURE_CONFIRM_FRAMES = 4

BEACON_OFF = 0
BEACON_CAPTURE = 1
BEACON_CORRAL = 2
BEACON_ESCORT = 3

DROP_DURATION = 1.6        # Segundos parado a emitir tx = 2
LEAVE_DURATION = 1.5       # Segundos a andar para a FRENTE depois de largar
PASS_TIMEOUT = 8.0         # Maximo a atravessar o curral (sai antes se a ovelha ficar para tras)
ESCORT_LOST_TIMEOUT = 3.0  # Segundos sem ver roxo ate desistir da escolta
REVERTED_AFTER = 1.0       # Sem roxo ha mais disto e ovelha azul/verde colada ao pastor -> voltou a perdida

SHEPHERD_BEACON_PROGRAM = """
call leds.top(0, 0, 0)
call leds.temperature(0, 0)
call leds.prox.h(0, 0, 0, 0, 0, 0, 0, 0)
call leds.prox.v(0, 0)
call prox.comm.enable(1)
prox.comm.tx = 0

onevent speed
    motor.left.target = event.args[0]
    motor.right.target = event.args[1]

onevent beacon
    prox.comm.tx = event.args[0]
"""


def px_per_cm(shepherd) -> float:
    """Pixels por cm, a partir do tamanho do ArUco do pastor (area -> lado; nao depende da rotacao)."""
    return sqrt(max(shepherd.area, 1.0)) / SHEPHERD_MARKER_CM


@dataclass(frozen=True)
class Action:
    wheels: tuple[int, int]
    label: str
    target: Detection | None = None
    beacon: int = BEACON_OFF


@dataclass(frozen=True)
class Waypoint:
    """Ponto intermedio (ex.: ao lado da ovelha) para onde o pastor navega."""
    center: tuple[int, int]


@dataclass(frozen=True)
class RobotControls:
    send_wheels: Callable[[tuple[int, int]], None]
    send_beacon: Callable[[int], None]
    poll: Callable[[], None]


def bearing(shepherd, front, point) -> float | None:
    """Angulo (graus) entre a frente do pastor e o ponto. Positivo = ponto a direita."""
    if front is None or front == shepherd.center:
        return None
    x, y = shepherd.center
    fx, fy = front[0] - x, front[1] - y
    gx, gy = point[0] - x, point[1] - y
    return degrees(atan2(fx * gy - fy * gx, fx * gx + fy * gy))


def detour_waypoint(shepherd, sheep, corral, offset_px):
    """Se a ovelha esta entre o pastor e o curral, devolve um ponto ao lado dela; senao None."""
    sx, sy = shepherd.center
    ox, oy = sheep.center
    cx, cy = corral.center
    if hypot(ox - sx, oy - sy) >= hypot(cx - sx, cy - sy):
        return None
    angle = degrees(atan2((cx - sx) * (oy - sy) - (cy - sy) * (ox - sx),
                          (cx - sx) * (ox - sx) + (cy - sy) * (oy - sy)))
    if abs(angle) > BLOCK_ANGLE:
        return None
    length = hypot(cx - ox, cy - oy) or 1.0
    dx, dy = (cx - ox) / length, (cy - oy) / length
    nx, ny = -dy, dx
    side = 1 if (dx * (sy - oy) - dy * (sx - ox)) >= 0 else -1  # passa pelo lado onde ja esta
    return Waypoint((round(ox + side * nx * offset_px), round(oy + side * ny * offset_px)))


def _steer_toward(shepherd, front, target, prefix, beacon, speed=FORWARD_SPEED, turn_speed=TURN_SPEED):
    angle = bearing(shepherd, front, target.center)
    if angle is None:
        return Action(STOP, f"{prefix} | heading unknown", target, beacon=beacon)
    if abs(angle) > PIVOT_ANGLE:
        if angle > 0:
            return Action((turn_speed, -turn_speed), f"{prefix} | Turn right", target, beacon=beacon)
        return Action((-turn_speed, turn_speed), f"{prefix} | Turn left", target, beacon=beacon)
    diff = round(STEER_GAIN * angle / 10) * 10  # arredonda a 10 para nao enviar comandos a cada frame
    diff = max(-speed, min(speed, diff))
    return Action((speed + diff, speed - diff), f"{prefix} | Forward {angle:+.0f}deg",
                  target, beacon=beacon)


class ShepherdController:
    """Hunt -> Escort -> Pass (atravessa o curral) -> Drop (tx=2) -> Leave (para a frente).

    Regra do IR: o pastor NUNCA fica calado por causa de uma falha da camara.
    A cacar emite sempre 1; a escoltar emite sempre 3. So emite 2 a largar e 0 a sair.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        if getattr(self, "state", "hunting") != "hunting":
            print(f"[{time.monotonic():8.1f}] pastor: {self.state} -> hunting (reset)", flush=True)
        self.state = "hunting"
        self.last_target_class: str | None = None
        self.carrying_class: str | None = None
        self.state_since = 0.0
        self.last_captured_time = 0.0
        self.purple_streak = 0
        self.corral_zone = 0.0
        self.returning = False

    def _enter(self, state, now):
        print(f"[{now:8.1f}] pastor: {self.state} -> {state}", flush=True)
        self.state = state
        self.state_since = now

    def _corral(self, detections):
        return detections.blue_corral if self.carrying_class == "blue" else detections.green_corral

    def _beacon(self):
        return BEACON_ESCORT if self.state in ("escorting", "passing") else BEACON_CAPTURE

    def step(self, detections, front, stop_distance=None) -> Action:
        now = time.monotonic()
        captured = detections.captured_sheep

        # --- Fases temporizadas -------------------------------------------------
        if self.state == "dropping":
            if now - self.state_since < DROP_DURATION:
                return Action(STOP, f"Dropping {self.carrying_class} [IR=2]", beacon=BEACON_CORRAL)
            self._enter("leaving", now)

        if self.state == "leaving":
            if now - self.state_since < LEAVE_DURATION:
                return Action((LEAVE_SPEED, LEAVE_SPEED), "Leaving corral [IR=0]", beacon=BEACON_OFF)
            self.reset()

        if self.state == "passing":
            corral = self._corral(detections)
            if captured:
                self.last_captured_time = now
            sheep_inside = corral is not None and any(
                dist(c.center, corral.center) <= self.corral_zone for c in captured
            )
            if sheep_inside:
                # So larga com a ovelha MESMO no curral (o IR=2 chega longe e congela-a onde estiver)
                self._enter("dropping", now)
                return Action(STOP, f"Dropping {self.carrying_class} (sheep inside) [IR=2]",
                              corral, beacon=BEACON_CORRAL)
            shepherd = detections.shepherd
            fell_behind = shepherd is not None and captured and min(
                dist(c.center, shepherd.center) for c in captured) > RETURN_CM * px_per_cm(shepherd)
            if fell_behind or now - self.state_since >= PASS_TIMEOUT:
                # A ovelha nao chegou: volta a escolta (que vai buscar a ovelha se ela ficou para tras)
                self._enter("escorting", now)
                return Action(STOP, f"Escort {self.carrying_class} | sheep did not arrive [IR=3]",
                              corral, beacon=BEACON_ESCORT)
            return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {self.carrying_class} corral [IR=3]",
                          corral, beacon=BEACON_ESCORT)

        shepherd = detections.shepherd
        if shepherd is None:
            # Para, mas continua a emitir: a ovelha nao se perde por causa da camara
            return Action(STOP, f"Shepherd missing [IR={self._beacon()}]", beacon=self._beacon())

        ppc = px_per_cm(shepherd)

        # --- Confirmar captura (roxo perto do pastor) ---------------------------
        if self.state == "hunting":
            nearby = any(dist(c.center, shepherd.center) <= NEAR_CAPTURE_CM * ppc for c in captured)
            if nearby:
                self.purple_streak += 1
            else:
                self.purple_streak = max(0, self.purple_streak - 1)
            if self.purple_streak >= CAPTURE_CONFIRM_FRAMES:
                self.carrying_class = self.last_target_class or "blue"
                self.last_captured_time = now
                self.purple_streak = 0
                self.returning = False
                self._enter("escorting", now)
            elif self.purple_streak > 0:
                return Action(STOP,
                              f"Confirming capture {self.purple_streak}/{CAPTURE_CONFIRM_FRAMES} [IR=1]",
                              beacon=BEACON_CAPTURE)

        # --- Escolta ------------------------------------------------------------
        if self.state == "escorting":
            if captured:
                self.last_captured_time = now
            elif now - self.last_captured_time > ESCORT_LOST_TIMEOUT:
                self.reset()  # volta a cacar, mas continua a emitir IR=1
            elif now - self.last_captured_time > REVERTED_AFTER and any(
                dist(s.center, shepherd.center) <= NEAR_CAPTURE_CM * ppc
                for s in detections.blue_sheep + detections.green_sheep
            ):
                self.reset()  # a ovelha voltou a azul/verde ao pe do pastor: recaptura ja

        if self.state == "escorting":
            corral = self._corral(detections)
            if corral is None:
                return Action(STOP, f"Escort {self.carrying_class} | Corral ArUco missing",
                              beacon=BEACON_ESCORT)

            sheep = min(captured, key=lambda c: dist(c.center, shepherd.center), default=None)
            if sheep is not None:
                gap = dist(sheep.center, shepherd.center)
                if gap > RETURN_CM * ppc:
                    self.returning = True
                elif gap < RESUME_CM * ppc:
                    self.returning = False
                if self.returning:
                    # Ficou para tras: vai busca-la devagar com IR=1 (recaptura se ela ja tiver desistido)
                    if gap <= CONTACT_CM * ppc:
                        return Action(STOP, f"Escort {self.carrying_class} | back to sheep [IR=1]",
                                      sheep, beacon=BEACON_CAPTURE)
                    return _steer_toward(shepherd, front, sheep,
                                         f"Escort {self.carrying_class} | back to sheep [IR=1]",
                                         BEACON_CAPTURE, CREEP_SPEED, ESCORT_TURN_SPEED)

            corral_radius = (stop_distance if stop_distance is not None
                             else max(CORRAL_RADIUS_CM * ppc, 0.75 * max(corral.box[2:])))
            angle_to_corral = bearing(shepherd, front, corral.center)
            sheep_ahead = sheep is not None and abs(bearing(shepherd, front, sheep.center) or 0) < 90
            if (dist(shepherd.center, corral.center) <= corral_radius
                    and angle_to_corral is not None and abs(angle_to_corral) <= PASS_ALIGN_ANGLE
                    and not sheep_ahead):
                # Virado para o curral e com a ovelha atras: atravessa
                self.corral_zone = max(SHEEP_INSIDE_CM * ppc, 0.75 * max(corral.box[2:]))
                self._enter("passing", now)
                return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {self.carrying_class} corral [IR=3]",
                              corral, beacon=BEACON_ESCORT)

            if sheep is not None:
                waypoint = detour_waypoint(shepherd, sheep, corral, DETOUR_CM * ppc)
                if waypoint is not None:
                    return _steer_toward(shepherd, front, waypoint,
                                         f"Escort {self.carrying_class} | around sheep",
                                         BEACON_ESCORT, ESCORT_SPEED, ESCORT_TURN_SPEED)

            return _steer_toward(shepherd, front, corral, f"Escort {self.carrying_class}",
                                 BEACON_ESCORT, ESCORT_SPEED, ESCORT_TURN_SPEED)

        # --- Cacar: emite sempre IR=1 -------------------------------------------
        candidates = ([("blue", s) for s in detections.blue_sheep]
                      + [("green", s) for s in detections.green_sheep])
        if not candidates:
            return Action(STOP, "No sheep visible [IR=1]", beacon=BEACON_CAPTURE)

        target_class, target = min(candidates, key=lambda item: dist(shepherd.center, item[1].center))
        self.last_target_class = target_class

        distance = dist(shepherd.center, target.center)
        if distance <= CONTACT_CM * ppc:
            return Action(STOP, f"In range ({target_class}) [IR=1]", target, beacon=BEACON_CAPTURE)
        if distance <= (stop_distance if stop_distance is not None else CAPTURE_RANGE_CM * ppc):
            return _steer_toward(shepherd, front, target, f"Approach {target_class} [IR=1]",
                                 BEACON_CAPTURE, CREEP_SPEED)
        return _steer_toward(shepherd, front, target, f"Hunt {target_class} [IR=1]", BEACON_CAPTURE)


def select_robot(client, robot_id, endpoint):
    if robot_id is not None:
        node = client.aw(client.wait_for_node(node_id=robot_id, timeout=5))
        if node is None:
            raise RuntimeError(
                f"Connected to Thymio Device Manager at {endpoint}, but Thymio {robot_id} "
                "is missing. Connect it in Thymio Suite and check its ID."
            )
        return node

    def connected_robots():
        return [
            node
            for node in client.nodes
            if node.status not in (client.NODE_STATUS_UNKNOWN, client.NODE_STATUS_DISCONNECTED)
            and node.props.get("type") != client.NODE_TYPE_DUMMY_NODE
        ]

    client.aw(client.sleep(5, wake=connected_robots))
    robots = connected_robots()
    if not robots:
        raise RuntimeError(f"No Thymio found at {endpoint}. Connect the red Thymio in Thymio Suite.")
    if len(robots) > 1:
        ids = ", ".join(node.id_str for node in robots)
        raise RuntimeError(f"Multiple Thymios found ({ids}). Select the red one with --robot-id.")
    return robots[0]


@contextmanager
def connect_robot(robot_id=None, host=TDM_HOST, port=TDM_PORT):
    """Start the shepherd's red light + IR beacon and provide motor and beacon controls."""
    if ClientAsync is None:
        raise RuntimeError("Install the robot interface with python -m pip install tdmclient.")

    endpoint = f"{host}:{port}"
    try:
        connection = ClientAsync(tdm_addr=host, tdm_port=port)
    except OSError as error:
        raise RuntimeError(
            f"Cannot connect to Thymio Device Manager at {endpoint}. "
            f"Check that Thymio Suite is running and that the address is correct. ({error})"
        ) from error

    with connection as client:
        node = select_robot(client, robot_id, endpoint)
        robot_id = node.id_str
        node_ok = True

        def send_wheels(wheels):
            nonlocal node_ok
            left, right = wheels
            error = client.aw(node.send_events({"speed": [left, right]}))
            if error is not None:
                node_ok = False
                raise RuntimeError(f"Thymio rejected wheel speeds {wheels}: {error}")

        def send_beacon(code):
            nonlocal node_ok
            print(f"-> IR beacon = {code}", flush=True)
            error = client.aw(node.send_events({"beacon": [code]}))
            if error is not None:
                node_ok = False
                raise RuntimeError(f"Thymio rejected beacon code {code}: {error}")

        def poll():
            client.process_waiting_messages()

        try:
            lock = client.aw(node.lock())
        except NodeLockError as error:
            raise RuntimeError(f"Cannot take control of Thymio {robot_id}: {error}.") from error
        with lock:
            error = client.aw(node.stop())
            if error is not None:
                raise RuntimeError(f"Cannot stop the onboard program on Thymio {robot_id}: {error}")
            try:
                error = client.aw(node.register_events([("speed", 2), ("beacon", 1)]))
                if error is not None:
                    raise RuntimeError(f"Cannot register events on Thymio {robot_id}: {error}")
                error = client.aw(node.compile(SHEPHERD_BEACON_PROGRAM))
                if error is not None:
                    raise RuntimeError(
                        f"Cannot compile Shepherd IR beacon on Thymio {robot_id}: {error}"
                    )
                error = client.aw(node.run())
                if error is not None:
                    raise RuntimeError(
                        f"Cannot start Shepherd IR beacon on Thymio {robot_id}: {error}"
                    )
                send_wheels(STOP)
                send_beacon(BEACON_OFF)
                print(
                    f"Thymio {robot_id} connected through {endpoint}. "
                    "Shepherd IR beacon active. Press S in the video window to start.",
                    flush=True,
                )
                yield RobotControls(send_wheels, send_beacon, poll)
            finally:
                if node_ok:
                    try:
                        send_wheels(STOP)
                    except RuntimeError:
                        pass
                    client.aw(node.stop())


if __name__ == "__main__":
    raise SystemExit("Start the project with python vision/track_thymio_camera.py.")