"""Pastor: escolhe as velocidades das rodas e o codigo IR, e envia-os ao Thymio pelo Thymio Suite.

Como funciona (o pastor fala com a ovelha por IR; a ovelha responde):
  1. CACAR      vai ter com a ovelha mais proxima; perto dela emite 1 ("estas capturada").
                Ela responde 10+classe (10 azul, 11 verde) e fica PARADA enquanto ouvir 1.
  2. ESCOLTAR   com ela parada, da-lhe a volta ate ficar entre ela e o curral, chega-se a ela e
                vira-lhe a traseira. So entao emite 3 ("procura-me"): ela roda no sitio ate o ver e
                responde 30 ("vejo-te"). So arranca para o curral depois desse 30. Se ela o perder,
                ela diz 10 e ele espera; se ficar longe, volta atras dela e repete.
  3. ATRAVESSAR passa pelo curral com ela atras ate ela estar la dentro.
  4. LARGAR     emite 12 ("entregue"); ela responde 20+classe e fica no curral.
  5. SAIR       anda para a frente e volta a cacar.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import atan2, cos, degrees, dist, pi, radians, sin, sqrt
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

# --- Codigos IR -------------------------------------------------------------------------------
BEACON_OFF = 0
BEACON_CAPTURE = 1         # "estas capturada / fica parada"
BEACON_ESCORT = 3          # "procura-me e segue-me"
BEACON_CORRAL = 12         # "entregue" (nao 2: um 3 mal recebido virava 2)
CLASS_CODE = {"blue": 0, "green": 1}
ACK_CAPTURED = 10          # ovelha: capturada, mas nao o ve          (+ classe: 10 azul, 11 verde)
ACK_SEEING = 30            # ovelha: ve-lhe a traseira, vai segui-lo
ACK_DELIVERED = 20         # ovelha: entregue
ACK_LOST = 40              # ovelha: desistiu, voltou a passear
ACK_FRESH = 1.5            # captura confirmada se ouviu 10/30 ha menos disto (s)

# --- Escala: lado do quadrado PRETO do ArUco do pastor, medido com uma regua (cm) ------------
# Todas as distancias abaixo sao em cm reais, centro a centro (o Thymio tem ~11 cm).
SHEPHERD_MARKER_CM = 5.6

# --- Cacar ------------------------------------------------------------------------------------
CAPTURE_IR_CM = 35         # so emite 1 com a ovelha a menos disto
CAPTURE_RANGE_CM = 25      # abaixo disto aproxima-se devagar
CONTACT_CM = 20            # abaixo disto para
ORBIT_AFTER = 4.0          # encostado sem captura: espera isto (ela costuma passar-lhe a frente);
ORBIT_STEP_DEG = 40        # se ela nao se mexer, da-lhe a volta aos poucos
MIN_SHEEP_GAP_CM = 11      # mancha a menos disto do pastor e o proprio pastor, nunca uma ovelha
DELIVERED_IGNORE_CM = 20   # ignora ovelhas a menos disto de um curral (ja entregues)

# --- Escoltar ---------------------------------------------------------------------------------
CARRIED_MAX_CM = 45        # a ovelha levada e a mancha mais perto do pastor, ate esta distancia
RETURN_CM = 30             # ovelha mais longe do que isto -> volta atras dela (IR=1)
RESUME_CM = 19             # ...e volta a escoltar quando esta a menos disto
STAGE_ANGLE = 20           # "entre ela e o curral": dentro deste cone, visto da ovelha (graus)
STAGE_RADIUS_CM = 22       # da-lhe a volta a esta distancia
STAGE_STEP_DEG = 50
STAGE_SPEED = 130
ALIGN_AWAY_ANGLE = 15      # virar-lhe a traseira com esta tolerancia (graus)
ALIGN_BIAS_DEG = 30        # ...ja ate 30 graus virado para o curral (depois curva menos)
ALIGN_MIN_TURN = 45        # abranda ao chegar ao angulo (a camara tem atraso)
ALIGN_MAX_TURN = 80        # devagar: a rodar depressa o ArUco fica tremido
ALIGN_SETTLE = 0.6         # so da a viragem por feita depois de parado e confirmado na camara
FREEZE_MIN = 1.0           # emite 1 pelo menos isto antes de passar a 3
SEE_WAIT_MAX = 10.0        # espera ate isto pelo "vejo-te"; depois repete (para, vira, pede)
SETTLE_AFTER_TURN = 1.5    # depois de rodar no sitio, espera um bocado antes de andar
STEP_TURN_ANGLE = 40       # curral a mais disto: roda em passos (no sitio, max STEP_TURN_DEG, e
STEP_TURN_DEG = 30         # depois STEP_SEGMENT_CM a direito para ela voltar a ficar atras);
STEP_SEGMENT_CM = 8        # abaixo disto, curvas suaves
ESCORT_MAX_DIFF = 25       # curva suave: diferenca maxima entre rodas (~23 cm de raio)
ESCORT_LOST_TIMEOUT = 3.0  # sem ver a ovelha ha mais disto: volta a cacar

# --- Curral -----------------------------------------------------------------------------------
CORRAL_RADIUS_CM = 10      # zona do curral a volta do ArUco
SHEEP_INSIDE_CM = 14       # ovelha "dentro" a menos disto do centro do curral
PASS_INSIDE_CM = 10        # ao atravessar, so larga com ela a menos disto
PASS_ALIGN_ANGLE = 40      # so atravessa virado para o curral (graus)
PASS_TIMEOUT = 8.0
DROP_DURATION = 2.5        # parado a emitir 12
DROP_MAX = 7.0             # sem resposta: roda devagar a emitir 12 ate isto
LEAVE_DURATION = 1.5

# --- Velocidades ------------------------------------------------------------------------------
FORWARD_SPEED = 210
CREEP_SPEED = 70
ESCORT_SPEED = 100
TURN_SPEED = 95
ESCORT_TURN_SPEED = 110
LEAVE_SPEED = 160
DROP_SWEEP_SPEED = 70
PIVOT_ANGLE = 50           # acima disto roda no sitio; abaixo, curva enquanto anda
STEER_GAIN = 2.0           # diferenca entre rodas por grau de erro

SHEPHERD_BEACON_PROGRAM = """
var ack = 0
var ack_count = 0

call leds.top(0, 0, 0)
call leds.temperature(0, 0)
call leds.prox.h(0, 0, 0, 0, 0, 0, 0, 0)
call leds.prox.v(0, 0)
call prox.comm.enable(1)
prox.comm.tx = 0

onevent prox.comm
    ack = prox.comm.rx
    ack_count = (ack_count + 1) % 1000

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
    """Ponto intermedio para onde o pastor navega."""
    center: tuple[int, int]


@dataclass(frozen=True)
class RobotControls:
    send_wheels: Callable[[tuple[int, int]], None]
    send_beacon: Callable[[int], None]
    poll: Callable[[], None]
    heard: dict | None = None   # codigo IR ouvido pelo pastor -> instante (time.monotonic)


def bearing(shepherd, front, point) -> float | None:
    """Angulo (graus) entre a frente do pastor e o ponto. Positivo = ponto a direita."""
    if front is None or front == shepherd.center:
        return None
    x, y = shepherd.center
    fx, fy = front[0] - x, front[1] - y
    gx, gy = point[0] - x, point[1] - y
    return degrees(atan2(fx * gy - fy * gx, fx * gx + fy * gy))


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
    """hunting -> escorting -> passing -> dropping -> leaving -> hunting.
    O pastor nunca fica calado por causa de uma falha da camara (continua a emitir)."""

    def __init__(self):
        self.run_start: float | None = None      # 1.a chamada (depois de carregar em S)
        self.first_capture: float | None = None  # 1.a captura da ovelha que esta a ser levada
        self.deliveries = 0
        self.heard: dict = {}
        self.reset()

    def reset(self):
        if getattr(self, "state", "hunting") != "hunting":
            print(f"[{time.monotonic():8.1f}] pastor: {self.state} -> hunting (reset)", flush=True)
        self.state = "hunting"
        self.state_since = 0.0
        self.last_target_class: str | None = None
        self.carrying_class: str | None = None
        self.last_captured_time = 0.0       # ultima vez que a camara viu a ovelha levada
        self.last_sheep_pos = None          # ...e onde (em cima do papel do curral deixa de se ver)
        self.corral_zone = 0.0
        self.in_range_since: float | None = None
        self.orbiting = False
        # escolta
        self.returning = False              # a ir ter com ela (IR=1)
        self.staged = False                 # ja esta entre ela e o curral
        self.align_pending = False          # falta virar-lhe a traseira
        self.align_since: float | None = None
        self.align_ok_since: float | None = None
        self.follow_since = -1e9            # quando passou a emitir 3, ja de costas para ela
        self.see_wait_start: float | None = None
        self.escort_pivoting = False
        self.pivot_started = -1e9
        self.settle_until = 0.0
        self.arc_sign = 0
        self.step_heading0 = None           # rumo no inicio de um passo de rotacao
        self.segment_from = None            # posicao no inicio do troco a direito
        self._gap_cm = 0.0                  # distancia pastor-ovelha no ultimo frame (cm)

    # --- O que a ovelha disse por IR ----------------------------------------------------------
    def _k(self):
        return CLASS_CODE.get(self.carrying_class, 0)

    def _heard_recently(self, code, now, within):
        return now - self.heard.get(code, -1e9) <= within

    def _heard_class(self, base, now, prefer=None):
        """Classe ('blue'/'green') de uma ovelha que enviou base+classe ha pouco, ou None."""
        classes = [c for c, k in CLASS_CODE.items() if self._heard_recently(base + k, now, ACK_FRESH)]
        if prefer in classes:
            return prefer
        return classes[0] if classes else None

    def _handshake_done(self):
        """Ja ouviu um 'vejo-te' (30) depois de lhe pedir para o procurar (3)?"""
        return self.heard.get(ACK_SEEING + self._k(), -1e9) > self.follow_since

    def _sheep_sees_me(self):
        """O ultimo que ela disse foi 'vejo-te' (30), depois do ultimo 'nao te vejo' (10), da ultima
        rotacao e do pedido 'procura-me'? (um 30 antigo podia ser de ela lhe ver a frente)"""
        k = self._k()
        return self.heard.get(ACK_SEEING + k, -1e9) > max(self.heard.get(ACK_CAPTURED + k, -1e9),
                                                         self.pivot_started, self.follow_since)

    # --- Geometria ----------------------------------------------------------------------------
    @staticmethod
    def _corral_side_offset(shepherd, sheep, corral):
        """Angulo (graus) entre ovelha->pastor e ovelha->curral. 0 = pastor entre a ovelha e o curral."""
        ox, oy = sheep.center
        a = atan2(shepherd.center[1] - oy, shepherd.center[0] - ox)
        b = atan2(corral.center[1] - oy, corral.center[0] - ox)
        return degrees((b - a + pi) % (2 * pi) - pi)

    @staticmethod
    def _stage_waypoint(shepherd, sheep, offset, ppc):
        """Proximo ponto da volta a ovelha, a STAGE_RADIUS_CM, a caminho do lado do curral."""
        ox, oy = sheep.center
        a = atan2(shepherd.center[1] - oy, shepherd.center[0] - ox)
        step = radians(max(-STAGE_STEP_DEG, min(STAGE_STEP_DEG, offset)))
        r = STAGE_RADIUS_CM * ppc
        return Waypoint((round(ox + r * cos(a + step)), round(oy + r * sin(a + step))))

    def _corral(self, detections):
        return detections.blue_corral if self.carrying_class == "blue" else detections.green_corral

    def _carried_blob(self, detections, shepherd):
        """A ovelha levada e a mancha (de qualquer cor) mais perto do pastor."""
        if shepherd is None or self.carrying_class is None:
            return []
        blobs = detections.blue_sheep + detections.green_sheep
        ppc = px_per_cm(shepherd)
        near = [b for b in blobs
                if MIN_SHEEP_GAP_CM * ppc <= dist(b.center, shepherd.center) <= CARRIED_MAX_CM * ppc]
        return [min(near, key=lambda b: dist(b.center, shepherd.center))] if near else []

    def _beacon(self):
        if self.state == "escorting" and (self.returning or self.align_pending):
            return BEACON_CAPTURE   # a meio de se posicionar: ela fica parada
        return BEACON_ESCORT if self.state in ("escorting", "passing") else BEACON_CAPTURE

    def _enter(self, state, now):
        print(f"[{now:8.1f}] pastor: {self.state} -> {state}", flush=True)
        if state == "escorting" and self.state == "hunting" and self.first_capture is None:
            self.first_capture = now
        if state == "dropping":
            self.deliveries += 1
            since_capture = now - (self.first_capture if self.first_capture is not None else now)
            since_start = now - (self.run_start if self.run_start is not None else now)
            print(f"*** ENTREGA #{self.deliveries}: {since_capture:.1f} s desde a 1.a captura | "
                  f"{since_start:.1f} s desde o inicio ***", flush=True)
            self.first_capture = None
        self.state = state
        self.state_since = now

    # --- Movimentos da escolta ----------------------------------------------------------------
    def _escort_arc(self, shepherd, front, target):
        """Curva suave para o alvo: nunca roda no sitio (ela vem atras como um atrelado)."""
        angle = bearing(shepherd, front, target.center)
        if angle is None:
            return Action(STOP, f"Escort {self.carrying_class} | heading unknown", target, beacon=BEACON_ESCORT)
        if abs(angle) > 150 and self.arc_sign:
            angle = self.arc_sign * abs(angle)   # alvo mesmo atras: mantem o lado da curva
        self.arc_sign = 1 if angle > 0 else -1
        diff = max(-ESCORT_MAX_DIFF, min(ESCORT_MAX_DIFF, round(STEER_GAIN * angle / 10) * 10))
        return Action((ESCORT_SPEED + diff, ESCORT_SPEED - diff),
                      f"Escort {self.carrying_class} | Forward {angle:+.0f}deg", target, beacon=BEACON_ESCORT)

    def _escort_step(self, shepherd, front, target, ppc):
        """Curva grande = passos (rodar <= STEP_TURN_DEG, depois STEP_SEGMENT_CM a direito)."""
        cls = self.carrying_class
        straight = Action((ESCORT_SPEED, ESCORT_SPEED), f"Escort {cls} | step: straight [IR=3]",
                          target, beacon=BEACON_ESCORT)
        if self.segment_from is not None:
            if dist(shepherd.center, self.segment_from) < STEP_SEGMENT_CM * ppc:
                return straight
            self.segment_from = None
        angle = bearing(shepherd, front, target.center)
        if angle is None or abs(angle) <= STEP_TURN_ANGLE:
            self.step_heading0 = None
            return self._escort_arc(shepherd, front, target)
        if abs(angle) > 150 and self.arc_sign:
            angle = self.arc_sign * abs(angle)
        self.arc_sign = 1 if angle > 0 else -1
        heading = atan2(front[1] - shepherd.center[1], front[0] - shepherd.center[0])
        if self.step_heading0 is None:
            self.step_heading0 = heading
        turned = abs(degrees((heading - self.step_heading0 + pi) % (2 * pi) - pi))
        if turned < STEP_TURN_DEG:
            t = ESCORT_TURN_SPEED
            return Action((t, -t) if angle > 0 else (-t, t),
                          f"Escort {cls} | step | Turn {'right' if angle > 0 else 'left'}",
                          target, beacon=BEACON_ESCORT)
        self.step_heading0 = None
        self.segment_from = shepherd.center
        return straight

    def _escort_move(self, action, now):
        """So deixa andar com a ovelha a ve-lo; senao espera (ou volta para junto dela)."""
        left, right = action.wheels
        if left == -right and left != 0 and self._handshake_done():   # rodar no sitio (nunca antes do 30)
            if not self.escort_pivoting:
                self.pivot_started = now
            self.escort_pivoting = True
            return action
        if self.escort_pivoting:                  # acabou de rodar: pausa antes de andar
            self.escort_pivoting = False
            self.settle_until = now + SETTLE_AFTER_TURN
            return Action(STOP, f"Escort {self.carrying_class} | letting sheep catch up [IR=3]",
                          action.target, beacon=BEACON_ESCORT)
        if self._sheep_sees_me():
            self.see_wait_start = None
            return action
        if self.see_wait_start is None:
            self.see_wait_start = now
        if self._gap_cm > RESUME_CM + 4 and not self._handshake_done():
            # Ela so roda no sitio: se esta longe demais para o ver, e ele que volta para junto dela
            self.see_wait_start = None
            self.returning = True
            return Action(STOP, f"Escort {self.carrying_class} | too far for her, going back [IR=1]",
                          action.target, beacon=BEACON_CAPTURE)
        if now - self.see_wait_start < SEE_WAIT_MAX:
            return Action(STOP, f"Escort {self.carrying_class} | waiting: sheep must see me [IR=3]",
                          action.target, beacon=BEACON_ESCORT)
        # Nao respondeu: NAO arranca sem ela. Repete: manda-a parar (1), vira-se, volta a pedir (3)
        self.see_wait_start = None
        self.align_pending = True
        return Action(STOP, f"Escort {self.carrying_class} | no answer, retrying [IR=1]",
                      action.target, beacon=BEACON_CAPTURE)

    def _align_back(self, detections, shepherd, front, sheep, corral, now):
        """Vira-lhe a traseira (IR=1, ela parada). Devolve uma Action enquanto nao acabar, ou None."""
        sx, sy = shepherd.center
        a = atan2(sy - sheep.center[1], sx - sheep.center[0])            # direcao "fugir dela"
        to_corral = atan2(corral.center[1] - sy, corral.center[0] - sx)
        d = (to_corral - a + pi) % (2 * pi) - pi
        a += max(-radians(ALIGN_BIAS_DEG), min(radians(ALIGN_BIAS_DEG), d))
        away = Waypoint((round(sx + 100 * cos(a)), round(sy + 100 * sin(a))))
        if self.align_since is None:
            self.align_since = now
        label = f"Escort {self.carrying_class} | turning back to sheep [IR=1]"
        if not getattr(detections, "shepherd_fresh", True):
            return Action(STOP, label, away, beacon=BEACON_CAPTURE)   # ArUco de um frame antigo: espera
        angle = bearing(shepherd, front, away.center)
        if angle is not None and abs(angle) > ALIGN_AWAY_ANGLE:
            self.align_ok_since = None
            turn = max(ALIGN_MIN_TURN, min(ALIGN_MAX_TURN, round(3 * abs(angle))))
            return Action((turn, -turn) if angle > 0 else (-turn, turn), label, away, beacon=BEACON_CAPTURE)
        if self.align_ok_since is None:
            self.align_ok_since = now
        if now - self.align_ok_since < ALIGN_SETTLE or now - self.align_since < FREEZE_MIN:
            return Action(STOP, label, away, beacon=BEACON_CAPTURE)
        # De costas para ela: agora sim, "procura-me" (3). So arranca com um "vejo-te" novo.
        self.align_ok_since = None
        self.align_pending = False
        self.align_since = None
        self.step_heading0 = None
        self.segment_from = None
        self.follow_since = now
        self.see_wait_start = None
        self.escort_pivoting = False
        return None

    # --- Um passo de controlo (chamado a cada frame) ------------------------------------------
    def step(self, detections, front, stop_distance=None, heard=None) -> Action:
        now = time.monotonic()
        if self.run_start is None:
            self.run_start = now
        self.heard = heard if heard is not None else {}
        captured = self._carried_blob(detections, detections.shepherd)

        if self.state == "dropping":
            action = self._drop(now)
            if action is not None:
                return action
        if self.state == "leaving":
            if now - self.state_since < LEAVE_DURATION:
                return Action((LEAVE_SPEED, LEAVE_SPEED), "Leaving corral [IR=0]", beacon=BEACON_OFF)
            self.reset()
        if self.state == "passing":
            return self._pass(detections, captured, now)

        shepherd = detections.shepherd
        if shepherd is None:
            return Action(STOP, f"Shepherd missing [IR={self._beacon()}]", beacon=self._beacon())
        ppc = px_per_cm(shepherd)

        if self.state == "hunting":
            cls = (self._heard_class(ACK_CAPTURED, now, prefer=self.last_target_class)
                   or self._heard_class(ACK_SEEING, now, prefer=self.last_target_class))
            if cls is not None:
                print(f"   ovelha {cls} confirmou por IR: capturada", flush=True)
                self.carrying_class = cls
                self.last_captured_time = now
                self.returning = True   # primeiro chega-se a ela
                self.staged = False
                self._enter("escorting", now)
                captured = self._carried_blob(detections, shepherd)

        if self.state == "escorting":
            if captured:
                self.last_captured_time = now
            lost_code = ACK_LOST + self._k()
            if self._heard_recently(lost_code, now, 1.0) and self.heard[lost_code] > self.state_since:
                print(f"   ovelha {self.carrying_class} avisou que se perdeu", flush=True)
                self.reset()  # volta a cacar (com IR=1) e recaptura-a
            elif now - self.last_captured_time > ESCORT_LOST_TIMEOUT:
                self.reset()  # a camara deixou de a ver
        if self.state == "escorting":
            return self._escort(detections, shepherd, front, captured, ppc, stop_distance, now)
        return self._hunt(detections, shepherd, front, captured, ppc, stop_distance, now)

    def _drop(self, now):
        elapsed = now - self.state_since
        delivered = self._heard_recently(ACK_DELIVERED + self._k(), now, 1.0)
        if delivered and elapsed >= 1.0:
            print(f"   ovelha {self.carrying_class} confirmou: entregue", flush=True)
        elif elapsed < DROP_DURATION:
            return Action(STOP, f"Dropping {self.carrying_class} [IR=12]", beacon=BEACON_CORRAL)
        elif elapsed < DROP_MAX:
            return Action((DROP_SWEEP_SPEED, -DROP_SWEEP_SPEED),
                          f"Dropping {self.carrying_class} | sweeping IR=12", beacon=BEACON_CORRAL)
        self._enter("leaving", now)
        return None

    def _pass(self, detections, captured, now):
        corral = self._corral(detections)
        if captured:
            self.last_captured_time = now
            self.last_sheep_pos = min(captured, key=lambda c: dist(c.center, corral.center) if corral else 0).center
        sheep_inside = corral is not None and any(dist(c.center, corral.center) <= self.corral_zone
                                                  for c in captured)
        if not captured and corral is not None and self.last_sheep_pos is not None:
            # em cima do papel do curral a camara deixa de a ver: se desapareceu mesmo ao pe, esta la
            sheep_inside = dist(self.last_sheep_pos, corral.center) <= 1.8 * self.corral_zone
        if sheep_inside:
            self._enter("dropping", now)
            return Action(STOP, f"Dropping {self.carrying_class} (sheep inside) [IR=12]",
                          corral, beacon=BEACON_CORRAL)
        shepherd = detections.shepherd
        fell_behind = shepherd is not None and captured and min(
            dist(c.center, shepherd.center) for c in captured) > RETURN_CM * px_per_cm(shepherd)
        if fell_behind or now - self.state_since >= PASS_TIMEOUT:
            self._enter("escorting", now)   # a escolta vai busca-la
            return Action(STOP, f"Escort {self.carrying_class} | sheep did not arrive [IR=3]",
                          corral, beacon=BEACON_ESCORT)
        return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {self.carrying_class} corral [IR=3]",
                      corral, beacon=BEACON_ESCORT)

    def _escort(self, detections, shepherd, front, captured, ppc, stop_distance, now):
        cls = self.carrying_class
        corral = self._corral(detections)
        if corral is None:
            return Action(STOP, f"Escort {cls} | Corral ArUco missing", beacon=BEACON_ESCORT)
        inside_zone = max(SHEEP_INSIDE_CM * ppc, 0.75 * max(corral.box[2:]))

        sheep = min(captured, key=lambda c: dist(c.center, shepherd.center), default=None)
        if sheep is None:
            if (self.last_sheep_pos is not None and not self.returning and not self.align_pending
                    and dist(self.last_sheep_pos, corral.center) <= 1.3 * inside_zone):
                # desapareceu em cima do papel do curral (a camara apaga o papel): ja esta la dentro
                self.corral_zone = inside_zone
                self._enter("dropping", now)
                return Action(STOP, f"Dropping {cls} (on corral paper) [IR=12]", corral, beacon=BEACON_CORRAL)
            # nunca vai para o curral as cegas: espera
            return Action(STOP, f"Escort {cls} | can't see sheep [IR={self._beacon()}]", beacon=self._beacon())
        self.last_sheep_pos = sheep.center

        # 1) Chegar-se a ela pelo lado do curral (IR=1, ela parada)
        gap = dist(sheep.center, shepherd.center)
        self._gap_cm = gap / ppc
        offset = self._corral_side_offset(shepherd, sheep, corral)
        if abs(offset) <= STAGE_ANGLE:
            self.staged = True
        elif abs(offset) > STAGE_ANGLE + 20:
            self.staged = False
        if gap > RETURN_CM * ppc:
            self.returning = True
        elif gap < RESUME_CM * ppc and self.returning and self.staged:
            self.returning = False
            self.align_pending = True
        if not self.returning and now < self.settle_until:
            return Action(STOP, f"Escort {cls} | letting sheep catch up [IR=3]", sheep, beacon=BEACON_ESCORT)
        if self.returning and not self.staged:
            return _steer_toward(shepherd, front, self._stage_waypoint(shepherd, sheep, offset, ppc),
                                 f"Escort {cls} | to corral side of sheep [IR=1]",
                                 BEACON_CAPTURE, STAGE_SPEED, ESCORT_TURN_SPEED)
        if self.returning:
            return _steer_toward(shepherd, front, sheep, f"Escort {cls} | back to sheep [IR=1]",
                                 BEACON_CAPTURE, CREEP_SPEED, ESCORT_TURN_SPEED)

        # 2) Virar-lhe a traseira
        if self.align_pending:
            action = self._align_back(detections, shepherd, front, sheep, corral, now)
            if action is not None:
                return action

        # 3) Ja no curral? larga. Perto e virado para ele? atravessa.
        if dist(sheep.center, corral.center) <= inside_zone:
            self.corral_zone = inside_zone
            self._enter("dropping", now)
            return Action(STOP, f"Dropping {cls} (already inside) [IR=12]", corral, beacon=BEACON_CORRAL)
        corral_radius = (stop_distance if stop_distance is not None
                         else max(CORRAL_RADIUS_CM * ppc, 0.75 * max(corral.box[2:])))
        angle_to_corral = bearing(shepherd, front, corral.center)
        sheep_behind = abs(bearing(shepherd, front, sheep.center) or 0) >= 90
        if (dist(shepherd.center, corral.center) <= corral_radius and angle_to_corral is not None
                and abs(angle_to_corral) <= PASS_ALIGN_ANGLE and sheep_behind):
            self.corral_zone = PASS_INSIDE_CM * ppc
            self._enter("passing", now)
            return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {cls} corral [IR=3]", corral, beacon=BEACON_ESCORT)

        # 4) Para o curral (so com ela a ve-lo)
        return self._escort_move(self._escort_step(shepherd, front, corral, ppc), now)

    def _hunt(self, detections, shepherd, front, captured, ppc, stop_distance, now):
        candidates = ([("blue", s) for s in detections.blue_sheep]
                      + [("green", s) for s in detections.green_sheep])
        corrals = [c for c in (detections.blue_corral, detections.green_corral) if c is not None]
        candidates = [(k, s) for k, s in candidates
                      if all(dist(s.center, c.center) > DELIVERED_IGNORE_CM * ppc for c in corrals)
                      and dist(s.center, shepherd.center) >= MIN_SHEEP_GAP_CM * ppc]
        if not candidates:
            return Action(STOP, "No sheep visible [IR=1]", beacon=BEACON_CAPTURE)

        target_class, target = min(candidates, key=lambda item: dist(shepherd.center, item[1].center))
        self.last_target_class = target_class
        distance = dist(shepherd.center, target.center)
        capture_range = stop_distance if stop_distance is not None else CAPTURE_RANGE_CM * ppc
        far_beacon = BEACON_CAPTURE if captured or distance <= CAPTURE_IR_CM * ppc else BEACON_OFF

        # Encostado sem captura (de lado, onde ela nao tem sensores): espera; se nao resultar, orbita
        # (o relogio so recomeca quando ela se afasta a serio: a 20 cm a distancia oscila e antes
        #  recomecava sempre, por isso nunca chegava a dar a volta)
        if distance <= CONTACT_CM * ppc:
            if self.in_range_since is None:
                self.in_range_since = now
            if now - self.in_range_since > ORBIT_AFTER:
                self.orbiting = True
        if distance > capture_range:
            self.in_range_since = None
            self.orbiting = False
        if self.orbiting:
            ox, oy = target.center
            phi = atan2(shepherd.center[1] - oy, shepherd.center[0] - ox) + radians(ORBIT_STEP_DEG)
            r = CONTACT_CM * ppc * 1.1
            point = Waypoint((round(ox + r * cos(phi)), round(oy + r * sin(phi))))
            return _steer_toward(shepherd, front, point, f"Orbit {target_class} [IR=1]",
                                 BEACON_CAPTURE, CREEP_SPEED)
        if distance <= CONTACT_CM * ppc:
            return Action(STOP, f"In range ({target_class}) [IR=1]", target, beacon=BEACON_CAPTURE)
        if distance <= capture_range:
            return _steer_toward(shepherd, front, target, f"Approach {target_class} [IR=1]",
                                 BEACON_CAPTURE, CREEP_SPEED)
        return _steer_toward(shepherd, front, target, f"Hunt {target_class} [IR={far_beacon}]", far_beacon)


def make_ack_listener(heard):
    """Listener de variaveis do tdmclient: o programa do pastor guarda em "ack" o ultimo codigo IR
    que ouviu e incrementa "ack_count" a cada mensagem. Regista em heard[codigo] quando foi ouvido."""
    state = {"code": None, "printed": None}

    def on_variables_changed(_node, variables):
        if "ack" in variables:
            value = variables["ack"]
            state["code"] = value[0] if isinstance(value, (list, tuple)) else value
        if state["code"] is None or ("ack" not in variables and "ack_count" not in variables):
            return
        code = state["code"]
        heard[code] = time.monotonic()
        if code >= ACK_CAPTURED and code != state["printed"]:
            print(f"   <- pastor ouviu a ovelha: codigo {code}", flush=True)
            state["printed"] = code

    return on_variables_changed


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
    """Start the shepherd's IR beacon program and provide motor and beacon controls."""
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
                    raise RuntimeError(f"Cannot compile Shepherd IR beacon on Thymio {robot_id}: {error}")
                error = client.aw(node.run())
                if error is not None:
                    raise RuntimeError(f"Cannot start Shepherd IR beacon on Thymio {robot_id}: {error}")
                heard = {}
                node.add_variables_changed_listener(make_ack_listener(heard))
                error = client.aw(node.watch(variables=True))
                if error is not None:
                    raise RuntimeError(f"Cannot listen to the sheep (IR) on Thymio {robot_id}: {error}")
                send_wheels(STOP)
                send_beacon(BEACON_OFF)
                print(
                    f"Thymio {robot_id} connected through {endpoint}. "
                    "Shepherd IR beacon active. Press S in the video window to start.",
                    flush=True,
                )
                yield RobotControls(send_wheels, send_beacon, poll, heard)
            finally:
                if node_ok:
                    try:
                        send_wheels(STOP)
                    except RuntimeError:
                        pass
                    client.aw(node.stop())


if __name__ == "__main__":
    raise SystemExit("Start the project with python vision/track_thymio_camera.py.")