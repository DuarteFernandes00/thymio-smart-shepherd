"""Choose wheel speeds + IR beacon codes and send them to the shepherd via Thymio Suite."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import atan2, cos, degrees, dist, hypot, pi, radians, sin, sqrt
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

# ---------------------------------------------------------------------------
# COMO SE SABE QUE A OVELHA FOI CAPTURADA
#   "ir"    -> a ovelha responde por IR (10 + classe) e MANTEM a sua cor. Nao depende da luz.
#   "color" -> versao antiga: a ovelha fica roxa e a camara confirma (plano B).
# Na ovelha (sheep_fsm.aesl) muda tambem CAPTURE_COLOR para condizer (0 = ir, 1 = color).
CAPTURE_MODE = "ir"
# ---------------------------------------------------------------------------
CLASS_CODE = {"blue": 0, "green": 1}
# A ovelha (v13) so fala quando algo muda, durante ~1-4 s (para nao encher o ar de IR):
ACK_CAPTURED = 10          # capturada, mas ainda NAO ve o pastor a frente  (10 azul, 11 verde)
ACK_SEEING = 30            # capturada e JA ve o pastor a frente (vai segui-lo)
ACK_DELIVERED = 20         # entregue no curral
ACK_LOST = 40              # desistiu: voltou a ser perdida
ACK_FRESH = 1.5            # captura confirmada se ouviu 10/30 ha menos disto (s)
SEE_WAIT_MAX = 10.0        # escolta: espera ate isto que a ovelha diga "vejo-te" antes de arrancar
# v15: antes de levar a ovelha, o pastor poe-se do lado do CURRAL dela (entre ela e o curral).
#      Assim, ao rodar 180 graus, fica virado para o curral com ela mesmo atras -> nao ha
#      rodagens grandes com ela a reboque (era isso que a deixava de lado).
STAGE_ON_CORRAL_SIDE = True  # v24: com ela PARADA (IR=1), da-lhe a volta ate ficar entre ela e o curral,
                             # vira-lhe a traseira, ela procura-o e depois e quase a direito ate ao curral.
                             # False = vira-lhe logo a traseira onde estiver (v19-v23)
STAGE_ANGLE = 20           # "do lado do curral": dentro deste cone (visto da ovelha, em graus)
STAGE_RADIUS_CM = 22       # contorna a ovelha a esta distancia (centro a centro)
STAGE_STEP_DEG = 50        # quanto avanca a volta de cada vez
STAGE_SPEED = 130
# v19: captura de qualquer lado, roda no sitio para lhe dar a traseira, combina (1 -> 3 -> 30) e
#      depois vai para o curral so em CURVAS SUAVES (nunca roda no sitio com ela a reboque).
ESCORT_SMOOTH_TURNS = True
# v23: curvas grandes em PASSOS: roda no maximo STEP_TURN_DEG no sitio, espera o "vejo-te" (30) e anda
#      STEP_SEGMENT_CM a direito (ela volta a ficar atras dele) antes do passo seguinte. Ela so tem de
#      seguir a direito, que e o que corre bem. Curvas pequenas (< STEP_TURN_ANGLE) continuam suaves.
STEP_TURNS = True
STEP_TURN_ANGLE = 40
STEP_TURN_DEG = 30
STEP_SEGMENT_CM = 8
ESCORT_MAX_DIFF = 25       # diferenca maxima entre rodas na escolta (curva de ~23 cm de raio a 120; era 40 ~14 cm)
ALIGN_AWAY_ANGLE = 15      # depois de chegar a ela: roda ate ela ficar mesmo atras (+-20 graus)
# v16: combinacao com a ovelha (v15). IR=1 -> "fica parada". IR=3 -> "procura-me e segue-me".
#      O pastor emite 1 enquanto se posiciona e lhe vira a traseira; so depois passa a 3 e
#      NUNCA arranca sem ouvir um "vejo-te" (30) novo. Se ela nao responder, repete o processo.
ALIGN_BIAS_DEG = 30        # v21: ao dar-lhe a traseira, ja fica ate 30 graus virado para o curral
ALIGN_MAX_TURN = 80        # 8 Dez: mais devagar (a rodar depressa o ArUco fica tremido)
ALIGN_SETTLE = 0.6         # 8 Dez: so da o alinhamento por feito depois de PARADO e confirmado na camara
ALIGN_MIN_TURN = 45        # v20: abranda ao chegar ao angulo certo (a camara tem atraso e ele passava do ponto)
FREEZE_MIN = 1.0           # emite 1 pelo menos isto antes de passar a 3 (ela tem de o receber)
CARRIED_MAX_CM = 45        # a ovelha levada e o blob da cor dela mais perto do pastor, ate esta distancia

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
CAPTURE_IR_CM = 35        # A cacar, so emite IR=1 com a ovelha alvo a menos disto (evita capturas de muito longe)
CONTACT_CM = 20            # Abaixo disto para (quase a tocar)
NEAR_CAPTURE_CM = 28       # Roxo a menos disto do pastor conta como "ovelha capturada perto"
RETURN_CM = 30             # Escolta: ovelha mais longe do que isto -> pastor VOLTA atras dela (IR=1)
RESUME_CM = 19             # ...e so (re)comeca a escolta quando ela esta a menos disto (ela ja o ve)
CORRAL_RADIUS_CM = 10      # Zona do curral (a volta do centro do ArUco do curral)
PASS_INSIDE_CM = 10        # Ao atravessar: so larga quando a ovelha chega a menos disto (mais fundo)
MIN_SHEEP_GAP_CM = 11      # 8 Dez: dois Thymios nao tem os centros a menos disto: mancha mais perto e o
                           # proprio pastor (carapaca azulada de dia), nunca uma ovelha
DELIVERED_IGNORE_CM = 20   # a cacar, ignora ovelhas a menos disto de um curral (ja entregues)
SHEEP_INSIDE_CM = 14       # Ovelha conta como "dentro" a menos disto do centro do curral
DETOUR_CM = 13             # Desvio lateral para contornar a ovelha

FORWARD_SPEED = 210
CREEP_SPEED = 70
ESCORT_SPEED = 100         # v24: era 120; mais devagar para ela ir mais colada
TURN_SPEED = 95
ESCORT_TURN_SPEED = 110    # Roda depressa q.b. para a ovelha nao ficar muito tempo sem o ver de lado
LEAVE_SPEED = 160
PIVOT_ANGLE = 50           # Graus: acima disto roda no sitio; abaixo, curva enquanto anda
ESCORT_PIVOT_ANGLE = 50    # Na escolta: so roda no sitio acima disto; ajustes menores sao curvas a andar
                           # (era 35: depois de se alinhar ainda rodava no sitio e baralhava a ovelha)
STEER_GAIN = 2.0           # Diferenca entre rodas por grau de erro
PASS_ALIGN_ANGLE = 40      # So atravessa o curral se estiver virado para ele (graus)
ORBIT_AFTER = 4.0          # v21: encostado sem captura, ESPERA parado (ela passa-lhe a frente e ele
                           # volta a ir atras dela, ja por tras). So da a volta se ao fim disto ela nao se mexeu
ORBIT_STEP_DEG = 40        # Quanto avanca a volta de cada vez
BLOCK_ANGLE = 45           # Ovelha "no caminho" do curral se estiver dentro deste cone
CAPTURE_CONFIRM_FRAMES = 3

BEACON_OFF = 0
BEACON_CAPTURE = 1
BEACON_CORRAL = 12         # 'entregue'. Era 2: um 3 mal recebido (1 bit) virava 2 e congelava a ovelha
BEACON_ESCORT = 3

DROP_DURATION = 2.5        # Segundos parado a emitir tx = 2
DROP_MAX = 7.0             # Se a ovelha continuar roxa, roda no sitio a emitir 2 ate este limite
DROP_SWEEP_SPEED = 70      # Rotacao lenta para "varrer" o IR de entrega sobre a ovelha
SETTLE_AFTER_TURN = 1.5    # Depois de rodar no sitio para o curral, espera que a ovelha veja a traseira
LEAVE_DURATION = 1.5       # Segundos a andar para a FRENTE depois de largar
PASS_TIMEOUT = 8.0         # Maximo a atravessar o curral (sai antes se a ovelha ficar para tras)
ESCORT_LOST_TIMEOUT = 3.0  # Segundos sem ver roxo ate desistir da escolta
REVERTED_AFTER = 1.0       # Sem roxo ha mais disto e ovelha azul/verde colada ao pastor -> voltou a perdida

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
    """Ponto intermedio (ex.: ao lado da ovelha) para onde o pastor navega."""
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


def _steer_toward(shepherd, front, target, prefix, beacon, speed=FORWARD_SPEED, turn_speed=TURN_SPEED,
                  pivot_angle=PIVOT_ANGLE):
    angle = bearing(shepherd, front, target.center)
    if angle is None:
        return Action(STOP, f"{prefix} | heading unknown", target, beacon=beacon)
    if abs(angle) > pivot_angle:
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
        self.run_start: float | None = None      # 1.a chamada (depois de carregar em S)
        self.first_capture: float | None = None  # 1.a captura da ovelha que esta a ser levada
        self.deliveries = 0
        self.heard = None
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
        self.in_range_since: float | None = None
        self.orbiting = False
        self.drop_purple_seen = 0.0
        self.escort_pivoting = False
        self.settle_until = 0.0
        self.last_ack_time = 0.0
        self.see_wait_start: float | None = None
        self.pivot_started = -1e9
        self.staged = False
        self.last_sheep_pos = None   # ultima posicao vista da ovelha levada (em cima do papel deixa de se ver)
        self.arc_sign = 0
        self.step_heading0 = None   # rumo no inicio do passo de rotacao
        self.segment_from = None    # posicao no inicio do troco a direito
        self.align_pending = False
        self.align_since: float | None = None
        self.align_ok_since: float | None = None
        self._gap_cm = 0.0          # distancia pastor-ovelha no ultimo frame (cm)
        self.follow_since = -1e9   # quando passou a emitir 3 ("procura-me"), ja de costas para ela

    def _sheep_sees_me(self):
        """Modo IR: a ultima coisa que a ovelha disse foi 'vejo-te' (30) e nao 'nao te vejo' (10)?"""
        if self.heard is None or self.carrying_class is None:
            return True  # sem IR nao ha esta informacao: nao bloqueia
        k = CLASS_CODE.get(self.carrying_class, 0)
        last_seen_msg = self.heard.get(ACK_SEEING + k, -1e9)
        # Um "vejo-te" de ANTES de ele rodar nao conta: podia estar a ver-lhe a frente.
        # A ovelha (v14) repete o "vejo-te" de 2 em 2 s enquanto o ve.
        return last_seen_msg > max(self.heard.get(ACK_CAPTURED + k, -1e9), self.pivot_started,
                                   self.follow_since)

    @staticmethod
    def _corral_side_offset(shepherd, sheep, corral):
        """Angulo (graus) entre ovelha->pastor e ovelha->curral. 0 = pastor entre a ovelha e o curral."""
        ox, oy = sheep.center
        a = atan2(shepherd.center[1] - oy, shepherd.center[0] - ox)
        b = atan2(corral.center[1] - oy, corral.center[0] - ox)
        return degrees((b - a + pi) % (2 * pi) - pi)

    def _stage_waypoint(self, shepherd, sheep, offset, ppc):
        """Proximo ponto da volta a ovelha, a STAGE_RADIUS_CM, a caminho do lado do curral."""
        ox, oy = sheep.center
        a = atan2(shepherd.center[1] - oy, shepherd.center[0] - ox)
        step = radians(max(-STAGE_STEP_DEG, min(STAGE_STEP_DEG, offset)))
        r = STAGE_RADIUS_CM * ppc
        return Waypoint((round(ox + r * cos(a + step)), round(oy + r * sin(a + step))))

    def _escort_arc(self, shepherd, front, target):
        """Escolta em curva suave para o alvo: nunca roda no sitio (ela vem atras como um atrelado)."""
        angle = bearing(shepherd, front, target.center)
        if angle is None:
            return Action(STOP, f"Escort {self.carrying_class} | heading unknown", target, beacon=BEACON_ESCORT)
        if abs(angle) > 150 and self.arc_sign:
            angle = self.arc_sign * abs(angle)   # alvo mesmo atras: mantem o lado da curva (nao hesita)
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
            angle = self.arc_sign * abs(angle)       # curral mesmo atras: nao muda de lado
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

    def _handshake_done(self):
        """Ja ouviu um 'vejo-te' (30) depois de lhe pedir para o procurar (3)?"""
        if self.heard is None or self.carrying_class is None:
            return True
        return self.heard.get(ACK_SEEING + CLASS_CODE.get(self.carrying_class, 0), -1e9) > self.follow_since

    def _escort_move(self, action, now):
        """Antes de arrancar para o curral, garante que a ovelha ja o ve (ou espera um bocado)."""
        left, right = action.wheels
        if left == -right and left != 0 and self._handshake_done():   # a rodar no sitio (nunca antes do 30)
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
            # 8 Dez: a ovelha (v20) so roda no sitio, ja nao anda: se esta longe demais para o ver,
            # e ele que volta para junto dela (IR=1) e se vira outra vez
            self.see_wait_start = None
            self.returning = True
            return Action(STOP, f"Escort {self.carrying_class} | too far for her, going back [IR=1]",
                          action.target, beacon=BEACON_CAPTURE)
        if now - self.see_wait_start < SEE_WAIT_MAX:
            # Parado de costas: e ELA que roda e se chega a ele (v16). Recuar tapava-lhe a rotacao.
            return Action(STOP, f"Escort {self.carrying_class} | waiting: sheep must see me [IR=3]",
                          action.target, beacon=BEACON_ESCORT)
        # Ela nao respondeu: NAO arranca sem ela. Repete: manda-a parar (1), alinha, e volta a pedir (3)
        self.see_wait_start = None
        self.align_pending = True
        return Action(STOP, f"Escort {self.carrying_class} | no answer, retrying [IR=1]",
                      action.target, beacon=BEACON_CAPTURE)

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

    def _corral(self, detections):
        return detections.blue_corral if self.carrying_class == "blue" else detections.green_corral

    @staticmethod
    def _heard_recently(heard, code, now, within):
        return heard is not None and now - heard.get(code, -1e9) <= within

    def _heard_class(self, heard, base, now, within, prefer=None):
        """Classe ('blue'/'green') de uma ovelha que enviou base+classe ha pouco, ou None."""
        classes = [c for c, k in CLASS_CODE.items() if self._heard_recently(heard, base + k, now, within)]
        if prefer in classes:
            return prefer
        return classes[0] if classes else None

    def _carried_blob(self, detections, shepherd):
        """Modo IR: a ovelha levada e o blob da cor dela mais perto do pastor."""
        if shepherd is None or self.carrying_class is None:
            return []
        # 8 Dez: qualquer cor (de dia a cor nao e fiavel; a classe ja veio do IR)
        blobs = detections.blue_sheep + detections.green_sheep
        limit = CARRIED_MAX_CM * px_per_cm(shepherd)
        too_close = MIN_SHEEP_GAP_CM * px_per_cm(shepherd)
        near = [b for b in blobs if too_close <= dist(b.center, shepherd.center) <= limit]
        return [min(near, key=lambda b: dist(b.center, shepherd.center))] if near else []

    def _beacon(self):
        if self.state == "escorting" and (self.returning or self.align_pending):
            return BEACON_CAPTURE   # a meio de se posicionar: ela fica parada
        return BEACON_ESCORT if self.state in ("escorting", "passing") else BEACON_CAPTURE

    def step(self, detections, front, stop_distance=None, heard=None) -> Action:
        now = time.monotonic()
        if self.run_start is None:
            self.run_start = now
        ir = CAPTURE_MODE == "ir" and heard is not None
        self.heard = heard if ir else None
        if ir:
            # A ovelha nao muda de cor: a "capturada" e o blob da cor dela junto ao pastor
            captured = self._carried_blob(detections, detections.shepherd)
            k = CLASS_CODE.get(self.carrying_class, 0)
            if self.carrying_class and (self._heard_recently(heard, ACK_CAPTURED + k, now, ACK_FRESH)
                                        or self._heard_recently(heard, ACK_SEEING + k, now, ACK_FRESH)):
                self.last_ack_time = now
        else:
            captured = detections.captured_sheep

        # --- Fases temporizadas -------------------------------------------------
        if self.state == "dropping":
            corral = self._corral(detections)
            if corral is not None and any(
                dist(c.center, corral.center) <= 1.5 * self.corral_zone for c in captured
            ):
                self.drop_purple_seen = now
            elapsed = now - self.state_since
            if ir:
                delivered = self._heard_recently(
                    heard, ACK_DELIVERED + CLASS_CODE.get(self.carrying_class, 0), now, 1.0)
                if delivered and elapsed >= 1.0:
                    print(f"   ovelha {self.carrying_class} confirmou: entregue", flush=True)
                    self._enter("leaving", now)
                elif elapsed < DROP_DURATION:
                    return Action(STOP, f"Dropping {self.carrying_class} [IR=12]", beacon=BEACON_CORRAL)
                elif elapsed < DROP_MAX:
                    return Action((DROP_SWEEP_SPEED, -DROP_SWEEP_SPEED),
                                  f"Dropping {self.carrying_class} | sweeping IR=12", beacon=BEACON_CORRAL)
                else:
                    self._enter("leaving", now)
            elif elapsed < DROP_DURATION:
                return Action(STOP, f"Dropping {self.carrying_class} [IR=12]", beacon=BEACON_CORRAL)
            elif now - self.drop_purple_seen < 0.5 and elapsed < DROP_MAX:
                # Continua roxa: nao recebeu o 2 (pastor de lado?). Roda devagar a emitir 2.
                return Action((DROP_SWEEP_SPEED, -DROP_SWEEP_SPEED),
                              f"Dropping {self.carrying_class} | sweeping IR=12", beacon=BEACON_CORRAL)
            elif self.state == "dropping":
                self._enter("leaving", now)

        if self.state == "leaving":
            if now - self.state_since < LEAVE_DURATION:
                return Action((LEAVE_SPEED, LEAVE_SPEED), "Leaving corral [IR=0]", beacon=BEACON_OFF)
            self.reset()

        if self.state == "passing":
            corral = self._corral(detections)
            if captured:
                self.last_captured_time = now
            if captured:
                self.last_sheep_pos = min(captured, key=lambda c: dist(c.center, corral.center) if corral else 0).center
            sheep_inside = corral is not None and any(
                dist(c.center, corral.center) <= self.corral_zone for c in captured
            )
            # Em cima do papel do curral a camara deixa de a ver: se desapareceu MESMO ao pe do curral, esta la
            if not captured and corral is not None and self.last_sheep_pos is not None:
                sheep_inside = dist(self.last_sheep_pos, corral.center) <= 1.8 * self.corral_zone
            if sheep_inside:
                # So larga com a ovelha MESMO no curral (o IR de entrega chega longe e congela-a onde estiver)
                self._enter("dropping", now)
                return Action(STOP, f"Dropping {self.carrying_class} (sheep inside) [IR=12]",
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
        if self.state == "hunting" and ir:
            cls = (self._heard_class(heard, ACK_CAPTURED, now, ACK_FRESH, prefer=self.last_target_class)
                   or self._heard_class(heard, ACK_SEEING, now, ACK_FRESH, prefer=self.last_target_class))
            if cls is not None:
                print(f"   ovelha {cls} confirmou por IR: capturada", flush=True)
                self.carrying_class = cls
                self.last_captured_time = now
                self.last_ack_time = now
                self.returning = True   # primeiro chega-se a ela
                self.staged = False
                self._enter("escorting", now)
                captured = self._carried_blob(detections, shepherd)
        elif self.state == "hunting":
            nearby = any(dist(c.center, shepherd.center) <= NEAR_CAPTURE_CM * ppc for c in captured)
            if nearby:
                self.purple_streak += 1
            else:
                self.purple_streak = max(0, self.purple_streak - 1)
            if self.purple_streak >= CAPTURE_CONFIRM_FRAMES:
                self.carrying_class = self.last_target_class or "blue"
                self.last_captured_time = now
                self.purple_streak = 0
                self.returning = True   # primeiro chega-se a ela (o IR chega mais longe do que ela ve)
                self._enter("escorting", now)
            elif self.purple_streak > 0:
                return Action(STOP,
                              f"Confirming capture {self.purple_streak}/{CAPTURE_CONFIRM_FRAMES} [IR=1]",
                              beacon=BEACON_CAPTURE)

        # --- Escolta ------------------------------------------------------------
        if self.state == "escorting" and ir:
            if captured:
                self.last_captured_time = now
            lost_code = ACK_LOST + CLASS_CODE.get(self.carrying_class, 0)
            if self._heard_recently(heard, lost_code, now, 1.0) and heard[lost_code] > self.state_since:
                print(f"   ovelha {self.carrying_class} avisou que se perdeu", flush=True)
                self.reset()  # volta a cacar (com IR=1) e recaptura-a
            elif now - self.last_captured_time > ESCORT_LOST_TIMEOUT:
                self.reset()  # a camara deixou de a ver
        elif self.state == "escorting":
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
                self.last_sheep_pos = sheep.center
            elif (self.last_sheep_pos is not None and not self.returning and not self.align_pending
                  and dist(self.last_sheep_pos, corral.center) <= 1.3 * max(SHEEP_INSIDE_CM * ppc, 0.75 * max(corral.box[2:]))):
                # Desapareceu em cima do papel do curral (a camara apaga o papel): ja esta la dentro
                self.corral_zone = max(SHEEP_INSIDE_CM * ppc, 0.75 * max(corral.box[2:]))
                self._enter("dropping", now)
                return Action(STOP, f"Dropping {self.carrying_class} (on corral paper) [IR=12]",
                              corral, beacon=BEACON_CORRAL)
            if sheep is None:
                # Nao ve a ovelha: NUNCA vai para o curral as cegas, espera. (Antes, logo a seguir a
                # captura, arrancava com IR=3 sem a ver.) Emite 1 se ainda se esta a posicionar.
                return Action(STOP, f"Escort {self.carrying_class} | can't see sheep [IR={self._beacon()}]",
                              beacon=self._beacon())
            if sheep is not None:
                gap = dist(sheep.center, shepherd.center)
                self._gap_cm = gap / ppc
                side_ok = True
                if STAGE_ON_CORRAL_SIDE:
                    offset = self._corral_side_offset(shepherd, sheep, corral)
                    if abs(offset) <= STAGE_ANGLE:
                        self.staged = True
                    elif abs(offset) > STAGE_ANGLE + 20:
                        self.staged = False
                    side_ok = self.staged
                if gap > RETURN_CM * ppc:
                    self.returning = True
                elif gap < RESUME_CM * ppc and self.returning and side_ok:
                    self.returning = False
                    self.align_pending = True
                if not self.returning and now < self.settle_until:
                    return Action(STOP, f"Escort {self.carrying_class} | letting sheep catch up [IR=3]",
                                  sheep, beacon=BEACON_ESCORT)
                if self.returning and not side_ok:
                    # Ainda nao esta entre a ovelha e o curral: da a volta a ela (IR=1, ela roda para ele)
                    return _steer_toward(shepherd, front, self._stage_waypoint(shepherd, sheep, offset, ppc),
                                         f"Escort {self.carrying_class} | to corral side of sheep [IR=1]",
                                         BEACON_CAPTURE, STAGE_SPEED, ESCORT_TURN_SPEED)
                if self.returning:
                    # Longe demais para ela o ver: vai ter com ela devagar com IR=1
                    return _steer_toward(shepherd, front, sheep,
                                         f"Escort {self.carrying_class} | back to sheep [IR=1]",
                                         BEACON_CAPTURE, CREEP_SPEED, ESCORT_TURN_SPEED)

            if self.align_pending and sheep is not None:
                # 1.o passo depois de chegar a ela: virar-lhe a TRASEIRA (ela fica mesmo atras).
                # Como ele esta do lado do curral, fica tambem virado (quase) para o curral.
                sx, sy = shepherd.center
                a = atan2(sy - sheep.center[1], sx - sheep.center[0])        # direcao "fugir dela"
                # v21: em vez de ficar exatamente de costas, vira-se ja ate ALIGN_BIAS_DEG para o curral
                # (ela ve-o na mesma: procura-o a rodar) -> depois tem de curvar menos com ela atras
                to_corral = atan2(corral.center[1] - sy, corral.center[0] - sx)
                d = (to_corral - a + pi) % (2 * pi) - pi
                a += max(-radians(ALIGN_BIAS_DEG), min(radians(ALIGN_BIAS_DEG), d))
                away = Waypoint((round(sx + 100 * cos(a)), round(sy + 100 * sin(a))))
                # Emite 1 ("fica parada") enquanto roda, para ela nao andar atras da frente dele.
                if self.align_since is None:
                    self.align_since = now
                angle = bearing(shepherd, front, away.center)
                label = f"Escort {self.carrying_class} | turning back to sheep [IR=1]"
                if not getattr(detections, "shepherd_fresh", True):
                    # Posicao do pastor de um frame antigo (ArUco tremido): nao roda as cegas, espera
                    return Action(STOP, label, away, beacon=BEACON_CAPTURE)
                if angle is not None and abs(angle) > ALIGN_AWAY_ANGLE:
                    self.align_ok_since = None
                    turn = max(ALIGN_MIN_TURN, min(ALIGN_MAX_TURN, round(3 * abs(angle))))
                    wheels = (turn, -turn) if angle > 0 else (-turn, turn)
                    return Action(wheels, label, away, beacon=BEACON_CAPTURE)
                if self.align_ok_since is None:
                    self.align_ok_since = now
                # Parado e alinhado: confirma durante ALIGN_SETTLE (a camara tem atraso; se passou do
                # ponto, o frame seguinte mostra-o e ele volta a corrigir)
                if now - self.align_ok_since < ALIGN_SETTLE or now - self.align_since < FREEZE_MIN:
                    return Action(STOP, label, away, beacon=BEACON_CAPTURE)
                self.align_ok_since = None
                # De costas para ela: agora sim, "procura-me" (3). So arranca com um "vejo-te" novo.
                self.align_pending = False
                self.align_since = None
                self.step_heading0 = None
                self.segment_from = None
                self.follow_since = now
                self.see_wait_start = None
                self.escort_pivoting = False

            inside_zone = max(SHEEP_INSIDE_CM * ppc, 0.75 * max(corral.box[2:]))
            if sheep is not None and dist(sheep.center, corral.center) <= inside_zone:
                # A ovelha ja esta no curral: larga logo (atravessar so faria o pastor bater nela)
                self.corral_zone = inside_zone
                self._enter("dropping", now)
                return Action(STOP, f"Dropping {self.carrying_class} (already inside) [IR=12]",
                              corral, beacon=BEACON_CORRAL)

            corral_radius = (stop_distance if stop_distance is not None
                             else max(CORRAL_RADIUS_CM * ppc, 0.75 * max(corral.box[2:])))
            angle_to_corral = bearing(shepherd, front, corral.center)
            sheep_behind = sheep is not None and abs(bearing(shepherd, front, sheep.center) or 0) >= 90
            if (dist(shepherd.center, corral.center) <= corral_radius
                    and angle_to_corral is not None and abs(angle_to_corral) <= PASS_ALIGN_ANGLE
                    and sheep_behind):
                # Virado para o curral e com a ovelha atras: atravessa e puxa-a ate mais ao centro
                self.corral_zone = PASS_INSIDE_CM * ppc
                self._enter("passing", now)
                return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {self.carrying_class} corral [IR=3]",
                              corral, beacon=BEACON_ESCORT)

            if ESCORT_SMOOTH_TURNS:
                if STEP_TURNS:
                    return self._escort_move(self._escort_step(shepherd, front, corral, ppc), now)
                return self._escort_move(self._escort_arc(shepherd, front, corral), now)

            if sheep is not None:
                waypoint = detour_waypoint(shepherd, sheep, corral, DETOUR_CM * ppc)
                if waypoint is not None:
                    return self._escort_move(_steer_toward(
                        shepherd, front, waypoint, f"Escort {self.carrying_class} | around sheep",
                        BEACON_ESCORT, ESCORT_SPEED, ESCORT_TURN_SPEED, ESCORT_PIVOT_ANGLE), now)

            return self._escort_move(_steer_toward(
                shepherd, front, corral, f"Escort {self.carrying_class}",
                BEACON_ESCORT, ESCORT_SPEED, ESCORT_TURN_SPEED, ESCORT_PIVOT_ANGLE), now)

        # --- Cacar: emite sempre IR=1 -------------------------------------------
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
        ir = "1" if far_beacon == BEACON_CAPTURE else "0"

        # Ficou encostado sem capturar (provavelmente de lado, onde ela nao tem sensores): da a volta
        if distance <= CONTACT_CM * ppc:
            if self.in_range_since is None:
                self.in_range_since = now
            if now - self.in_range_since > ORBIT_AFTER:
                self.orbiting = True
        else:
            self.in_range_since = None
        if distance > capture_range:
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
        return _steer_toward(shepherd, front, target, f"Hunt {target_class} [IR={ir}]", far_beacon)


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
                heard = None
                if CAPTURE_MODE == "ir":
                    heard = {}
                    on_variables_changed = make_ack_listener(heard)

                    try:
                        node.add_variables_changed_listener(on_variables_changed)
                        error = client.aw(node.watch(variables=True))
                        if error is not None:
                            raise RuntimeError(error)
                    except Exception as error:  # noqa: BLE001 - mostrar e seguir em modo cor
                        print(f"AVISO: nao consigo ouvir as ovelhas ({error}). "
                              "Muda CAPTURE_MODE para 'color'.", flush=True)
                        heard = None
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