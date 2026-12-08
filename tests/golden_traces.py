"""Rasto de referencia: corre varios cenarios simulados (modo IR, configuracao atual) e grava TODAS as
acoes do pastor (estado, texto, rodas, IR) frame a frame. Serve para provar que a limpeza do codigo
nao muda o comportamento:  python3 golden.py antes.json  ...  python3 golden.py depois.json"""
import json, math, random, sys
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "vision"))
import shepherd_action as sa
from track_thymio_camera import Detection, FrameDetections
PPC = 30 / sa.SHEPHERD_MARKER_CM
def box(x, y, s): return Detection((round(x - s / 2), round(y - s / 2), s, s), s * s)
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

def scenario(corral_xy, sheep_xy, sheep_th, shep_xy, shep_th, drop=0.0, seed=0, walk=False, secs=120):
    rnd = random.Random(seed)
    T = [0.0]; sa.time.monotonic = lambda: T[0]
    CORRAL = box(*corral_xy, 70)
    ox, oy, oth = sheep_xy[0], sheep_xy[1], math.radians(sheep_th)
    x, y, th = shep_xy[0], shep_xy[1], math.radians(shep_th)
    heard = {}; c = sa.ShepherdController()
    state = 0; follow = False; see_t = 0; unsee_t = 0; seeing = False; refresh = 0; search_t = 0
    trace = []; dt = 1 / 15
    for i in range(15 * secs):
        front = (round(x + 30 * math.cos(th)), round(y + 30 * math.sin(th)))
        shep_det = None if rnd.random() < drop else box(x, y, 30)
        sheep_list = [] if rnd.random() < drop else [box(ox, oy, 60)]
        if state == 2: sheep_list = []                    # entregue: LEDs desligados
        d = FrameDetections(shepherd=shep_det, blue_sheep=sheep_list, green_sheep=[], front=front if shep_det else None, blue_corral=CORRAL, green_corral=CORRAL)
        a = c.step(d, d.front, heard=heard)
        trace.append([c.state, a.label, list(a.wheels), a.beacon])
        l, r = a.wheels
        x += (l + r) / 2 * 0.04 * PPC * math.cos(th) * dt; y += (l + r) / 2 * 0.04 * PPC * math.sin(th) * dt
        th += (l - r) * 0.04 / 9.4 * dt
        rel_sh = wrap(math.atan2(y - oy, x - ox) - oth); dcm = math.hypot(x - ox, y - oy) / PPC
        hears = dcm < 30 and (abs(rel_sh) < math.radians(50) or abs(rel_sh) > math.radians(150))
        if state == 0:
            if walk:
                ox += 2.4 * PPC * math.cos(oth) * dt; oy += 2.4 * PPC * math.sin(oth) * dt
            if hears and a.beacon == 1:
                state = 1; follow = False; heard[10] = T[0]
        elif state == 1:
            if a.beacon == 12 and hears:
                state = 2; heard[20] = T[0]
            elif a.beacon == 1:
                follow = False; seeing = False; search_t = 0
                if int(T[0] * 10) % 20 == 0: heard[10] = T[0]
            elif a.beacon == 3:
                follow = True
            if follow:
                rx = x - 5.5 * PPC * math.cos(th); ry = y - 5.5 * PPC * math.sin(th)
                rel = wrap(math.atan2(ry - oy, rx - ox) - oth)
                gap = math.hypot(rx - ox, ry - oy) / PPC - 5.5
                sees = abs(rel) < math.radians(35) and gap < 10
                see_t = see_t + 1 if sees else 0; unsee_t = 0 if sees else unsee_t + 1
                if not seeing and see_t >= 7: seeing = True; heard[30] = T[0]; refresh = 0
                elif seeing and sees:
                    refresh += 1
                    if refresh >= 30: refresh = 0; heard[30] = T[0]
                elif seeing and unsee_t >= 22: seeing = False; heard[10] = T[0]
                if sees:
                    search_t = 0
                    w = max(-0.6, min(0.6, 2.0 * rel)); v = max(0.0, min(6.0, (gap - 2) * 1.2))
                else:
                    search_t += 1; v = 0.0
                    w = 0.68 * (1 if rel_sh > 0 else -1) if search_t > 15 else 0.0
                ox += v * PPC * math.cos(oth) * dt; oy += v * PPC * math.sin(oth) * dt; oth += w * dt
        T[0] += dt
        if c.state == "hunting" and state == 2 and c.deliveries: break
    return trace

CASES = []
for k, (cxy, ang) in enumerate((((150, 400), 0), ((600, 50), 0), ((1100, 400), 0), ((250, 650), 0))):
    sx, sy = 600, 400
    CASES.append(dict(corral_xy=cxy, sheep_xy=(sx, sy), sheep_th=180,
                      shep_xy=(sx + 15 * PPC * math.cos(math.radians(ang)), sy), shep_th=180))
CASES.append(dict(corral_xy=(100, 100), sheep_xy=(600, 400), sheep_th=0, shep_xy=(600, 400 + 21 * PPC),
                  shep_th=-90, walk=True, secs=60))                       # encostado de lado, ela a andar
CASES.append(dict(corral_xy=(150, 150), sheep_xy=(700, 500), sheep_th=90, shep_xy=(200, 600), shep_th=0,
                  walk=True))                                              # caca de longe
for seed in range(6):                                                      # com falhas de camara
    CASES.append(dict(corral_xy=(150, 400), sheep_xy=(600, 400), sheep_th=0, shep_xy=(800, 300),
                      shep_th=180, drop=0.15, seed=seed, walk=True))
if __name__ == "__main__":
    import io, contextlib
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for n, case in enumerate(CASES):
            out[n] = scenario(**case)
    json.dump(out, open(sys.argv[1], "w"))
    print(sys.argv[1], "frames:", sum(len(t) for t in out.values()),
          "| entregas:", sum(any(s == "dropping" for s, *_ in t) for t in out.values()), "de", len(out))
