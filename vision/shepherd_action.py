"""Shepherd: choose wheel speeds and IR codes, then send them to the Thymio through Thymio Suite.

How it works (the shepherd communicates with the sheep by IR; the sheep replies):
  1. HUNT      approach the nearest sheep; near it, transmit 1 ("you are captured").
               It replies 10+class (10 blue, 11 green) and rotates in place without moving.
  2. ESCORT    while the sheep remains stationary, move around it to place it between the
               shepherd and corral, approach it, and turn the shepherd rear toward it. Only then
               transmit 3 ("READY"); the sheep follows only after alignment and replies 30.
               The shepherd moves toward the corral only after that 30 acknowledgment.
  3. PASS      cross the corral with the sheep behind until it is inside.
  4. DROP      transmit 12 ("delivered"); the sheep replies 20+class and stays in the corral.
  5. LEAVE     drive forward and return to hunting.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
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

# --- IR codes --------------------------------------------------------------------------------
BEACON_OFF = 0
BEACON_CAPTURE = 1         # "Captured / rotate without moving forward"
BEACON_ESCORT = 3          # "READY / follow me when aligned"
BEACON_CORRAL = 12         # "Delivered" (never 2: a misread 3 used to change state)
CLASS_CODE = {"blue": 0, "green": 1}
# Class-separated command codes; acknowledgments remain 10/11, 30/31, and 20/21.
# Blue: 1/3/12; green: 101/103/112.
GREEN_BEACON_OFFSET = 100
ACK_CAPTURED = 10          # Sheep: captured but cannot see the shepherd (+ class: 10 blue, 11 green)
ACK_SEEING = 30            # Sheep: sees its rear and is following
ACK_DELIVERED = 20         # Sheep: delivered
ACK_LOST = 40              # Sheep: gave up and returned to wandering
ACK_SEARCHING = 50         # Sheep: received READY (50/51)
ACK_TOO_FAR = 60           # Aligned by IR, but front reflection is insufficient (60/61)
ACK_FRESH = 3.2            # ACK 10/30 confirms capture only if received within this many seconds

# --- Scale: side of the black square on the shepherd ArUco marker, measured with a ruler (cm) ---
# Distances below are real centimeters, center to center (Thymio size is about 11 cm).
SHEPHERD_MARKER_CM = 5.6

# --- Cacar ------------------------------------------------------------------------------------
CAPTURE_IR_CM = 35         # Transmit 1 only while the sheep is this close
CAPTURE_RANGE_CM = 25      # Below this distance, approach slowly
CONTACT_CM = 17            # Stop below this distance
ORBIT_AFTER = 4.0          # When stopped without capture, wait this long (sheep usually moves ahead)
ORBIT_STEP_DEG = 40        # If the sheep remains still, orbit by small steps
MIN_SHEEP_GAP_CM = 11      # A detection this close to the shepherd is the shepherd, not a sheep
DELIVERED_IGNORE_CM = 20   # Ignore sheep this close to a corral as already delivered

# --- Escoltar ---------------------------------------------------------------------------------
CARRIED_MAX_CM = 45        # Search for the carried sheep near the shepherd within this distance
RETURN_CM = 24             # If the sheep is farther away, return behind it (IR=1)
RESUME_CM = 15.5           # Final approach distance before requesting following (center to center)
STAGE_ANGLE = 35           # Angular tolerance for being on the corral side
STAGE_LATERAL_CM = 7.0      # Lateral tolerance based on the LED/center perspective
STAGE_GAP_DEADBAND_CM = 1.0 # Prevent repeated approach/arc switches every frame
STAGE_RADIUS_CM = 18       # Orbit around the sheep at this radius
STAGE_STEP_DEG = 30
STAGE_SPEED = 75
STAGE_PIVOT_SPEED = 65
STAGE_REACHED_CM = 2.0
HANDOFF_APPROACH_TOL_CM = 0.6
HANDOFF_APPROACH_SPEED = 55
STAGE_ANCHOR_DEADBAND_CM = 3.5
ALIGN_AWAY_ANGLE = 15      # Point the rear toward the sheep within this angular tolerance
ALIGN_BIAS_DEG = 10        # Bias by up to 30 degrees toward the corral while turning
ALIGN_MIN_TURN = 45        # Minimum turn speed near the target angle (camera latency)
ALIGN_MAX_TURN = 80        # Limit speed; fast rotation makes ArUco readings blurry
ALIGN_SETTLE = 0.3         # Confirm the turn only after stopping and seeing it with the camera
FREEZE_MIN = 0.4           # Emit 1 for at least this long before switching to 3
HANDOFF_RECEIPT_TIMEOUT = 10.0  # no ACK 50/51 or 30/31: retry closer
HANDOFF_SEARCH_TIMEOUT = 18.0  # ACK 50/51: let the sheep finish its search
SEE_WAIT_MAX = 12.0        # Wait this long for "I see you"; then stop, turn, and repeat
SETTLE_AFTER_TURN = 1.1    # Wait after rotating in place before moving forward
STEP_TURN_ANGLE = 40       # Beyond this corral angle, use stepped turns (max STEP_TURN_DEG,
STEP_TURN_DEG = 30         # then drive STEP_SEGMENT_CM straight to keep the sheep behind)
STEP_SEGMENT_CM = 8        # Below this segment length, use smooth arcs
ESCORT_MAX_DIFF = 22       # Smooth curve: maximum wheel speed difference (~23 cm radius)
ESCORT_LOST_TIMEOUT = 3.0  # If the sheep is unseen this long, return to hunting

# --- Corral ----------------------------------------------------------------------------------
CORRAL_RADIUS_CM = 10      # Corral zone around the ArUco marker
SHEEP_INSIDE_CM = 14       # Sheep is considered inside within this distance of the corral center
PASS_INSIDE_CM = 10        # When passing, deliver only when it is within this distance
PASS_ALIGN_ANGLE = 40      # Pass only while facing the corral within this angle
PASS_TIMEOUT = 8.0
DROP_DURATION = 2.5        # Stop and transmit 12 for this duration
DROP_MAX = 7.0             # Without a reply, rotate slowly while transmitting 12
LEAVE_DURATION = 1.5
HANDOFF_MAX_CM = 18.5
HANDOFF_MIN_CM = 14.5
MAX_HANDOFF_RETRIES = 3
HANDOFF_LOST_GAP_CM = 19.5
FOLLOW_WAIT_CM = 20.0
FOLLOW_RESUME_CM = 18.0
STAGE_SAFE_GAP_CM = 14.0
POSE_GRACE = 0.6
AVOID_CLEARANCE_CM = 16.0
AVOID_WAYPOINT_CM = 24.0
AVOID_SPEED = 100
MOVING_SHEEP_AHEAD_CM = 26.0
MOVING_SHEEP_WIDTH_CM = 15.0
MOVING_SHEEP_CLOSE_CM = 14.0
MOVING_SHEEP_CLEAR_TIME = 0.7

# --- Speeds ----------------------------------------------------------------------------------
FORWARD_SPEED = 210
CREEP_SPEED = 90
ESCORT_SPEED = 110
TURN_SPEED = 95
ESCORT_TURN_SPEED = 110
DROP_SWEEP_SPEED = 70
PIVOT_ANGLE = 50           # Above this angle, rotate in place; below it, curve while moving
STEER_GAIN = 2.0           # Wheel difference for each degree of heading error

SHEPHERD_BEACON_PROGRAM = """
var ack = 0
var ack_count = 0
var speed_age = 0
var requested_left = 0
var requested_right = 0
var front_max = 0
var rear_max = 0
var stop_prox = 3200

timer.period[0] = 200

call leds.top(0, 0, 0)
call leds.temperature(0, 0)
call leds.prox.h(0, 0, 0, 0, 0, 0, 0, 0)
call leds.prox.v(0, 0)
call prox.comm.enable(1)
prox.comm.tx = 0
motor.left.target = 0
motor.right.target = 0

onevent prox.comm
    ack = prox.comm.rx
    ack_count = (ack_count + 1) % 1000

sub apply_speed
    front_max = prox.horizontal[2]
    if prox.horizontal[0] > front_max then front_max = prox.horizontal[0] end
    if prox.horizontal[1] > front_max then front_max = prox.horizontal[1] end
    if prox.horizontal[3] > front_max then front_max = prox.horizontal[3] end
    if prox.horizontal[4] > front_max then front_max = prox.horizontal[4] end
    rear_max = prox.horizontal[5]
    if prox.horizontal[6] > rear_max then rear_max = prox.horizontal[6] end
    if speed_age >= 6 then
        motor.left.target = 0
        motor.right.target = 0
    elseif requested_left + requested_right > 0 and front_max >= stop_prox then
        motor.left.target = 0
        motor.right.target = 0
    elseif requested_left + requested_right < 0 and rear_max >= stop_prox then
        motor.left.target = 0
        motor.right.target = 0
    else
        motor.left.target = requested_left
        motor.right.target = requested_right
    end

onevent speed
    speed_age = 0
    requested_left = event.args[0]
    requested_right = event.args[1]
    callsub apply_speed

onevent prox
    callsub apply_speed

onevent timer0
    if speed_age < 10 then
        speed_age = speed_age + 1
    end
    if speed_age >= 6 then
        motor.left.target = 0
        motor.right.target = 0
        prox.comm.tx = 0
    end

onevent beacon
    prox.comm.tx = event.args[0]
"""


def px_per_cm(shepherd) -> float:
    """Convert pixels to centimeters from the shepherd ArUco size
    (area to side length, independent of marker rotation)."""
    return sqrt(max(shepherd.area, 1.0)) / SHEPHERD_MARKER_CM


@dataclass(frozen=True)
class Action:
    wheels: tuple[int, int]
    label: str
    target: Detection | None = None
    beacon: int = BEACON_OFF


@dataclass(frozen=True)
class Waypoint:
    """Intermediate point used for shepherd navigation."""
    center: tuple[int, int]


@dataclass(frozen=True)
class RobotControls:
    send_wheels: Callable[[tuple[int, int]], None]
    send_beacon: Callable[[int], None]
    poll: Callable[[], None]
    heard: dict | None = None   # IR code heard by the shepherd -> monotonic timestamp


def bearing(shepherd, front, point) -> float | None:
    """Angle in degrees between the shepherd front and a point. Positive means right."""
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
    diff = round(STEER_GAIN * angle / 10) * 10  # Round to 10 to avoid sending a new command each frame
    diff = max(-speed, min(speed, diff))
    return Action((speed + diff, speed - diff), f"{prefix} | Forward {angle:+.0f}deg",
                  target, beacon=beacon)


class ShepherdController:
    """hunting -> escorting -> passing -> dropping -> leaving -> hunting.
    Stops on stale pose data and preserves communication during brief camera failures."""

    def __init__(self):
        self.run_start: float | None = None      # First control call after pressing S
        self.first_capture: float | None = None  # First capture of the sheep currently being carried
        self.deliveries = 0
        self.delivered_positions = {}
        self.avoid_side = {}
        self.heard: dict = {}
        self.reset()

    def reset(self):
        if getattr(self, "state", "hunting") != "hunting":
            print(f"[{time.monotonic():8.1f}] pastor: {self.state} -> hunting (reset)", flush=True)
        self.state = "hunting"
        self.state_since = 0.0
        self.last_target_class: str | None = None
        self.capture_requested_at: float | None = None
        self.first_capture = None
        self.carrying_class: str | None = None
        self.last_captured_time = 0.0       # Last time the camera saw the carried sheep
        self.last_sheep_pos = None          # Last position (it can disappear on the corral paper)
        self.corral_zone = 0.0
        self.in_range_since: float | None = None
        self.orbiting = False
        # Escort state
        self.returning = False              # Approaching the sheep (IR=1)
        self.staged = False                 # Already between the sheep and corral
        self.align_pending = False          # Still needs to turn its rear toward the sheep
        self.align_since: float | None = None
        self.align_ok_since: float | None = None
        self.handoff_pending = False
        self.follow_since = -1e9            # When IR=3 began after turning its rear toward the sheep
        self.see_wait_start: float | None = None
        self.escort_pivoting = False
        self.pivot_started = -1e9
        self.settle_until = 0.0
        self.arc_sign = 0
        self.step_heading0 = None           # Heading at the start of a rotation step
        self.segment_from = None            # Position at the start of a straight segment
        self.handshake_attempt = 0
        self.stage_side = 0
        self.stage_radius = STAGE_RADIUS_CM
        self.stage_anchor = None
        self.stage_waypoint = None
        self.stage_turn_sign = 0
        self.stage_pivoting = False
        self.catchup_wait = False
        self.pose_missing_since = None
        self.avoid_side.clear()
        self.obstacle_wait_since = None
        self.obstacle_clear_since = None
        self.obstacle_beacon = BEACON_OFF
        self._gap_cm = 0.0                  # Latest shepherd-sheep distance in centimeters

    # --- Sheep IR acknowledgments ----------------------------------------------------------
    def _k(self):
        return CLASS_CODE.get(self.carrying_class, 0)

    def _heard_recently(self, code, now, within):
        return now - self.heard.get(code, -1e9) <= within

    def _heard_class(self, base, now, prefer=None):
        """Class ('blue'/'green') of a sheep that recently sent base+class, or None."""
        classes = [c for c, k in CLASS_CODE.items() if self._heard_recently(base + k, now, ACK_FRESH)]
        if prefer in classes:
            return prefer
        return classes[0] if classes else None

    def _handshake_done(self):
        """Did it hear 'I see you' (30) after requesting READY (3)?"""
        return self.heard.get(ACK_SEEING + self._k(), -1e9) > self.follow_since

    def _sheep_sees_me(self, now):
        """Did the last sheep reply change from 'I see you' (30) after the latest 'cannot see you'
        (10), latest rotation, or 'search for me' request? An old 30 may mean it saw the front."""
        k = self._k()
        seen_at = self.heard.get(ACK_SEEING + k, -1e9)
        return (now - seen_at <= ACK_FRESH
                and seen_at > max(self.heard.get(ACK_CAPTURED + k, -1e9),
                                  self.pivot_started, self.follow_since))

    # --- Geometria ----------------------------------------------------------------------------
    @staticmethod
    def _corral_side_offset(shepherd, sheep, corral):
        """Angle in degrees from sheep->shepherd and sheep->corral.
        Zero means the shepherd is between the sheep and the corral."""
        ox, oy = sheep.center
        a = atan2(shepherd.center[1] - oy, shepherd.center[0] - ox)
        b = atan2(corral.center[1] - oy, corral.center[0] - ox)
        return degrees((b - a + pi) % (2 * pi) - pi)

    @staticmethod
    def _lead_position(shepherd, sheep, corral, ppc):
        """Check the order sheep -> shepherd -> corral, independent of heading."""
        sx, sy = sheep.center
        dx, dy = corral.center[0] - sx, corral.center[1] - sy
        length = sqrt(dx * dx + dy * dy)
        if length < 1:
            return False
        x, y = shepherd.center[0] - sx, shepherd.center[1] - sy
        along = (x * dx + y * dy) / length
        lateral = abs(x * dy - y * dx) / length
        # When the sheep is very near the corral, a safe following gap may
        # require the shepherd to stand just beyond it on the same ray.
        between = 0 < along <= length or (0 < along <= HANDOFF_MAX_CM * ppc
                                           and length < HANDOFF_MAX_CM * ppc)
        offset = ShepherdController._corral_side_offset(shepherd, sheep, corral)
        return between and (abs(offset) <= STAGE_ANGLE or lateral <= STAGE_LATERAL_CM * ppc)

    def _stage_waypoint(self, shepherd, sheep, offset, ppc, observed=None):
        """Choose a short, collision-checked arc; keep the chosen side until blocked."""
        origin, center = shepherd.center, sheep.center
        a = atan2(origin[1] - center[1], origin[0] - center[0])
        gap = dist(origin, center) / ppc
        def point(angle, radius):
            return (round(center[0] + radius * ppc * cos(angle)),
                    round(center[1] + radius * ppc * sin(angle)))
        def safe(start, end):
            if self._segment_gap(start, end, center) < min(gap, STAGE_SAFE_GAP_CM) * ppc - 1:
                return False
            if observed is not None:
                live = observed.center
                live_clearance = min(dist(start, live), STAGE_SAFE_GAP_CM * ppc)
                if self._segment_gap(start, end, live) < live_clearance - 1:
                    return False
            return self._parked_path_clear(start, end, ppc)
        # Close radially before orbiting (never run a large circle at the capture range).
        # If the radial approach is obstructed, evaluate both arc directions instead.
        options = []
        for radius in (self.stage_radius,):
            radial = point(a, radius)
            if (gap > radius + 2.0 or gap < STAGE_SAFE_GAP_CM) and safe(origin, radial):
                options.append((0, radius, radial, 0.0))
                break
        if options:
            return Waypoint(options[0][2])
        # On the corral-facing side, prefer a direct short correction over
        # an arc (only if neither the sheep nor a parked robot blocks it).
        direct = point(a + radians(offset), RESUME_CM)
        if abs(offset) < 90 and safe(origin, direct):
            self.stage_side = 0
            return Waypoint(direct)
        if abs(offset) < 0.1:
            return None
        short = 1 if offset > 0 else -1
        for side in (short, -short):
            total = abs(offset) if side == short else 360 - abs(offset)
            for radius in (STAGE_RADIUS_CM, 20.0):
                remaining = max(0.0, total - STAGE_ANGLE / 2)
                points = []
                swept = 0.0
                while swept < remaining:
                    swept += min(STAGE_STEP_DEG, remaining - swept)
                    points.append(point(a + side * radians(swept), radius))
                if not points:
                    continue
                if all(safe(p, q) for p, q in zip([origin] + points[:-1], points)):
                    # Reject a final handoff point that is blocked by a delivered sheep.
                    final = point(a + radians(offset), RESUME_CM)
                    if safe(points[-1], final):
                        options.append((side, radius, points[0], total + (radius - STAGE_RADIUS_CM)*2))
        if not options:
            return None
        same_side = [o for o in options if o[0] == self.stage_side]
        side, radius, target, _ = min(same_side or options, key=lambda o: o[3])
        self.stage_side, self.stage_radius = side, radius
        return Waypoint(target)

    def _stable_stage_target(self, sheep, ppc):
        """The LED centroid moves when a captured sheep rotates in place.
        Keep a local anchor until the observed displacement is substantial.
        Actual observations remain in use for collision and gap checks.
        """
        if self.stage_anchor is None:
            self.stage_anchor = sheep.center
        elif dist(self.stage_anchor, sheep.center) > STAGE_ANCHOR_DEADBAND_CM * ppc:
            self.stage_anchor = sheep.center
            self.stage_waypoint = None
            self.stage_turn_sign = 0
            self.stage_pivoting = False
        return Waypoint(self.stage_anchor)

    def _stage_drive(self, shepherd, front, target, ppc, label, speed):
        """Turn slowly and keep the turn direction near the +/-180 discontinuity."""
        angle = bearing(shepherd, front, target.center)
        if angle is None or dist(shepherd.center, target.center) <= STAGE_REACHED_CM * ppc:
            self.stage_turn_sign = 0
            self.stage_pivoting = False
            return Action(STOP, label + " | waypoint reached", target, BEACON_CAPTURE)
        if self.stage_pivoting and abs(angle) <= 16:
            self.stage_pivoting = False
            self.stage_turn_sign = 0
        if self.stage_pivoting or abs(angle) > 30:
            self.stage_pivoting = True
            if not self.stage_turn_sign or abs(angle) < 140:
                self.stage_turn_sign = 1 if angle > 0 else -1
            t = self.stage_turn_sign * STAGE_PIVOT_SPEED
            return Action((t, -t), label + (" | Turn right" if t > 0 else " | Turn left"),
                          target, BEACON_CAPTURE)
        return _steer_toward(shepherd, front, target, label, BEACON_CAPTURE, speed, STAGE_PIVOT_SPEED)

    def _handoff_gap_goal(self):
        # Each unsuccessful handshake must produce an actual smaller gap.
        return max(HANDOFF_MIN_CM, RESUME_CM - self.handshake_attempt * 1.0)

    def _handoff_approach(self, shepherd, front, sheep, ppc, desired_gap):
        """Move radially to the requested gap; reverse slowly if already facing away."""
        sx, sy = sheep.center
        gap = dist(shepherd.center, sheep.center) / ppc
        if gap <= 0 or abs(gap - desired_gap) <= HANDOFF_APPROACH_TOL_CM:
            return None
        a = atan2(shepherd.center[1] - sy, shepherd.center[0] - sx)
        goal = (round(sx + desired_gap * ppc * cos(a)),
                round(sy + desired_gap * ppc * sin(a)))
        target = Waypoint(goal)
        label = f"Escort {self.carrying_class} | close gap {gap:.1f}->{desired_gap:.1f} cm"
        if not self._stage_path_clear(shepherd, sheep, goal, ppc):
            return Action(STOP, label + " | blocked", target, BEACON_CAPTURE)
        angle = bearing(shepherd, front, goal)
        if angle is None:
            return Action(STOP, label + " | heading unknown", target, BEACON_CAPTURE)
        # Keep the rear towards the sheep if already aligned for the handoff.
        # The onboard rear proximity guard remains active.
        if gap > desired_gap and abs(angle) >= 160:
            error = (angle % 360) - 180
            correction = max(-15, min(15, round(error)))
            return Action((-HANDOFF_APPROACH_SPEED + correction,
                           -HANDOFF_APPROACH_SPEED - correction),
                          label + " | slow reverse", target, BEACON_CAPTURE)
        # Do not use the 2 cm arc waypoint tolerance for this short movement.
        return _steer_toward(shepherd, front, target, label, BEACON_CAPTURE,
                             HANDOFF_APPROACH_SPEED, STAGE_PIVOT_SPEED)

    def _stage_path_clear(self, shepherd, sheep, goal, ppc):
        initial = dist(shepherd.center, sheep.center)
        clearance = min(initial, STAGE_SAFE_GAP_CM * ppc)
        return (self._segment_gap(shepherd.center, goal, sheep.center) >= clearance - 1
                and self._parked_path_clear(shepherd.center, goal, ppc))

    def _corral(self, detections):
        return detections.blue_corral if self.carrying_class == "blue" else detections.green_corral

    def _carried_blob(self, detections, shepherd):
        """Follow only the captured class and avoid switching between blue and green.

        When several sheep have the same class, prefer the position seen in the previous frame.
        This is not perfect multi-ID tracking without an individual identity.
        """
        if shepherd is None or self.carrying_class is None:
            return []
        blobs = (detections.blue_sheep if self.carrying_class == "blue"
                 else detections.green_sheep)
        ppc = px_per_cm(shepherd)
        near = [b for b in blobs
                if MIN_SHEEP_GAP_CM * ppc <= dist(b.center, shepherd.center) <= CARRIED_MAX_CM * ppc]
        if not near:
            return []
        reference = self.last_sheep_pos if self.last_sheep_pos is not None else shepherd.center
        return [min(near, key=lambda b: dist(b.center, reference))]

    def _beacon(self):
        if self.state == "escorting" and (self.returning or self.align_pending):
            return BEACON_CAPTURE   # Positioning: the sheep rotates but does not advance
        return BEACON_ESCORT if self.state in ("escorting", "passing") else BEACON_CAPTURE

    def _enter(self, state, now):
        print(f"[{now:8.1f}] pastor: {self.state} -> {state}", flush=True)
        if state == "escorting" and self.state == "hunting" and self.first_capture is None:
            self.first_capture = now
        # Enter dropping once per attempt; count delivery only after receiving
        # a fresh IR 20+class acknowledgment during that attempt.
        self.state = state
        self.state_since = now

    # --- Escort movements --------------------------------------------------------------------
    def _escort_arc(self, shepherd, front, target):
        """Drive a smooth arc to the target: never pivot in place; the sheep follows behind."""
        angle = bearing(shepherd, front, target.center)
        if angle is None:
            return Action(STOP, f"Escort {self.carrying_class} | heading unknown", target, beacon=BEACON_ESCORT)
        if abs(angle) > 150 and self.arc_sign:
            angle = self.arc_sign * abs(angle)   # Target behind: preserve the selected arc side
        self.arc_sign = 1 if angle > 0 else -1
        diff = max(-ESCORT_MAX_DIFF, min(ESCORT_MAX_DIFF, round(STEER_GAIN * angle / 10) * 10))
        return Action((ESCORT_SPEED + diff, ESCORT_SPEED - diff),
                      f"Escort {self.carrying_class} | Forward {angle:+.0f}deg", target, beacon=BEACON_ESCORT)

    def _escort_step(self, shepherd, front, target, ppc):
        """Large heading error uses steps: rotate <= STEP_TURN_DEG, then drive straight."""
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

    def _start_return(self):
        """Freeze the sheep before moving; a new handoff requires a new ACK."""
        self.returning = True
        self.align_pending = False
        self.staged = False
        self.align_since = None
        self.align_ok_since = None
        self.see_wait_start = None
        self.handoff_pending = False
        self.follow_since = float("inf")
        self.escort_pivoting = False
        self.step_heading0 = None
        self.segment_from = None
        self.catchup_wait = False
        self.stage_side = 0
        self.stage_radius = STAGE_RADIUS_CM
        self.stage_anchor = None
        self.stage_waypoint = None
        self.stage_turn_sign = 0
        self.stage_pivoting = False

    def _distance_guard(self, sheep, now):
        """Don't keep driving away from a follower at the limit of IR range."""
        if self._gap_cm > RETURN_CM or (not self._sheep_sees_me(now)
                                       and self._gap_cm > HANDOFF_LOST_GAP_CM):
            self._start_return()
            return Action(STOP, f"Escort {self.carrying_class} | freeze and close gap", sheep,
                          beacon=BEACON_CAPTURE)
        if self._gap_cm > FOLLOW_WAIT_CM:
            self.catchup_wait = True
        if self.catchup_wait and self._gap_cm > FOLLOW_RESUME_CM:
            return Action(STOP, f"Escort {self.carrying_class} | waiting for sheep to catch up", sheep,
                          beacon=BEACON_ESCORT)
        self.catchup_wait = False
        return None

    def _escort_move(self, action, now):
        """Only drive while the sheep can see the shepherd; otherwise wait or return to it."""
        left, right = action.wheels
        if left == -right and left != 0 and (self._sheep_sees_me(now) or
                (self.escort_pivoting and now - self.pivot_started < 2.5)):   # rodar no sitio (nunca antes do 30)
            if not self.escort_pivoting:
                self.pivot_started = now
            self.escort_pivoting = True
            return action
        if self.escort_pivoting:                  # Rotation finished: pause before forward motion
            self.escort_pivoting = False
            self.settle_until = now + SETTLE_AFTER_TURN
            return Action(STOP, f"Escort {self.carrying_class} | letting sheep catch up [IR=3]",
                          action.target, beacon=BEACON_ESCORT)
        if self._sheep_sees_me(now):
            self.see_wait_start = None
            self.handshake_attempt = 0
            return action
        if self.see_wait_start is None:
            self.see_wait_start = now
        if self._gap_cm > RETURN_CM:
            # The sheep is rotating in place; if too far to see it, approach the sheep.
            self.see_wait_start = None
            self._start_return()
            return Action(STOP, f"Escort {self.carrying_class} | too far for her, going back [IR=1]",
                          action.target, beacon=BEACON_CAPTURE)
        if now - self.see_wait_start < SEE_WAIT_MAX:
            return Action(STOP, f"Escort {self.carrying_class} | waiting: sheep must see me [IR=3]",
                          action.target, beacon=BEACON_ESCORT)
        # No response: never move away. Repeat: stop the sheep (1), turn, and request READY (3).
        self.see_wait_start = None
        self.handshake_attempt += 1
        if self.handshake_attempt > MAX_HANDOFF_RETRIES:
            self.reset()
            return Action(STOP, "Handshake failed | recapturing [IR=0]", beacon=BEACON_OFF)
        self._start_return()
        return Action(STOP, f"Escort {self.carrying_class} | no answer, moving closer [IR=1]",
                      action.target, beacon=BEACON_CAPTURE)

    def _wait_for_handoff(self, sheep, now):
        """After READY, stay still until a fresh visual-follow acknowledgement."""
        if not self.handoff_pending:
            return None
        if self._sheep_sees_me(now):
            self.handoff_pending = False
            self.see_wait_start = None
            self.handshake_attempt = 0
            return None
        if self.see_wait_start is None:
            self.see_wait_start = now
        accepted = self.heard.get(ACK_SEARCHING + self._k(), -1e9) > self.follow_since
        timeout = HANDOFF_SEARCH_TIMEOUT if accepted else HANDOFF_RECEIPT_TIMEOUT
        elapsed = now - self.see_wait_start
        # Small camera distance variations must not cancel an ongoing search.
        far_at = self.heard.get(ACK_TOO_FAR + self._k(), -1e9)
        needs_closer = (far_at > self.follow_since and now - far_at <= ACK_FRESH
                        and far_at > self.heard.get(ACK_SEEING + self._k(), -1e9))
        # A fresh explicit request is stronger evidence than waiting for a timeout.
        # Only retry early when there is room for a genuinely closer, safe approach.
        next_gap = max(HANDOFF_MIN_CM, RESUME_CM - (self.handshake_attempt + 1) * 1.0)
        can_close = self._gap_cm > next_gap + HANDOFF_APPROACH_TOL_CM
        retry_now = needs_closer and can_close and elapsed >= 0.8
        if self._gap_cm <= RETURN_CM and elapsed < timeout and not retry_now:
            label = ("sheep requests closer (at safe gap; waiting for alignment)" if needs_closer
                     else "sheep searching (ACK received)" if accepted else "READY sent, waiting for receipt")
            return Action(STOP, f"Escort {self.carrying_class} | {label} [IR=3]", sheep, BEACON_ESCORT)
        self.handshake_attempt += 1
        if self.handshake_attempt > MAX_HANDOFF_RETRIES:
            self.reset()
            return Action(STOP, "Handoff failed | recapturing [IR=0]", beacon=BEACON_OFF)
        self._start_return()
        reason = "sheep requests closer" if retry_now else "handoff retry"
        return Action(STOP, f"Escort {self.carrying_class} | {reason}, close gap [IR=1]", sheep, BEACON_CAPTURE)

    def _align_back(self, detections, shepherd, front, sheep, corral, now):
        """Point the shepherd rear toward the sheep (IR=1, sheep stopped).
        Return an Action while aligning, or None when alignment is complete."""
        sx, sy = shepherd.center
        a = atan2(sy - sheep.center[1], sx - sheep.center[0])            # Direction pointing away from the sheep
        to_corral = atan2(corral.center[1] - sy, corral.center[0] - sx)
        d = (to_corral - a + pi) % (2 * pi) - pi
        # Aim the rear at the sheep, including retries. Avoid turning away from the IR receiver.
        a += max(-radians(ALIGN_BIAS_DEG), min(radians(ALIGN_BIAS_DEG), d))
        away = Waypoint((round(sx + 100 * cos(a)), round(sy + 100 * sin(a))))
        if self.align_since is None:
            self.align_since = now
        label = f"Escort {self.carrying_class} | turning back to sheep [IR=1]"
        if not getattr(detections, "shepherd_fresh", True):
            return Action(STOP, label, away, beacon=BEACON_CAPTURE)   # Old ArUco frame: stop
        angle = bearing(shepherd, front, away.center)
        if angle is None:
            self.align_ok_since = None
            return Action(STOP, label, away, beacon=BEACON_CAPTURE)
        if abs(angle) > ALIGN_AWAY_ANGLE:
            self.align_ok_since = None
            turn = max(ALIGN_MIN_TURN, min(STAGE_PIVOT_SPEED, round(3 * abs(angle))))
            if not self.stage_turn_sign or abs(angle) < 140:
                self.stage_turn_sign = 1 if angle > 0 else -1
            turn *= self.stage_turn_sign
            return Action((turn, -turn), label, away, beacon=BEACON_CAPTURE)
        self.stage_turn_sign = 0
        if self.align_ok_since is None:
            self.align_ok_since = now
        if now - self.align_ok_since < ALIGN_SETTLE or now - self.align_since < FREEZE_MIN:
            return Action(STOP, label, away, beacon=BEACON_CAPTURE)
        # With the rear facing it, transmit "find me" (3). Start only after a fresh "I see you."
        self.align_ok_since = None
        self.align_pending = False
        self.align_since = None
        self.step_heading0 = None
        self.segment_from = None
        self.follow_since = now
        self.handoff_pending = True
        self.see_wait_start = now
        self.escort_pivoting = False
        return None

    @staticmethod
    def _segment_gap(start, end, point):
        dx, dy = end[0] - start[0], end[1] - start[1]
        denom = dx * dx + dy * dy
        if denom == 0:
            return dist(start, point)
        t = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denom))
        return dist((start[0] + t * dx, start[1] + t * dy), point)

    def _parked_path_clear(self, start, end, ppc):
        """Allow escape from a clearance disk only in the outward direction."""
        clearance = AVOID_CLEARANCE_CM * ppc
        for point in self.delivered_positions.values():
            initial = dist(start, point)
            closest = self._segment_gap(start, end, point)
            if initial < clearance:
                if closest < initial - 0.1 or dist(end, point) <= initial:
                    return False
            elif closest < clearance:
                return False
        return True

    def _avoid_obstacles(self, detections, front, action, cls, delivered_only=False):
        shepherd = detections.shepherd
        if (shepherd is None or front is None or not getattr(detections, "shepherd_fresh", True)
                or action.target is None or action.wheels == STOP):
            return action
        # Plan before choosing the turn, otherwise the original heading and
        # the detour heading can alternate on consecutive frames.
        if sum(action.wheels) < 0:
            return action
        ppc = px_per_cm(shepherd)
        origin, goal = shepherd.center, action.target.center
        clearance = AVOID_CLEARANCE_CM * ppc
        radius = AVOID_WAYPOINT_CM * ppc
        obstacles = dict(self.delivered_positions)
        # One sheep per class; never treat the active sheep as an obstacle.
        for color, blobs in (("blue", detections.blue_sheep), ("green", detections.green_sheep)):
            if not delivered_only and color != cls and color not in obstacles:
                for i, blob in enumerate(blobs):
                    obstacles[(color, i)] = blob.center
        blocking = []
        for key, point in obstacles.items():
            if dist(origin, point) < clearance or self._segment_gap(origin, goal, point) < clearance:
                blocking.append((dist(origin, point), key, point))
            else:
                self.avoid_side.pop(key, None)
        if not blocking:
            return action
        _, key, point = min(blocking, key=lambda item: item[0])
        # If target lies inside exclusion disk, stop rather than ram a parked sheep.
        if dist(goal, point) < clearance and dist(origin, point) >= clearance:
            return Action(STOP, "Avoid obstacle | target blocked", action.target, action.beacon)
        phi = atan2(origin[1] - point[1], origin[0] - point[0])
        if dist(origin, point) < clearance:
            # Leave the exclusion disk radially; don't reverse blindly.
            waypoint = (round(point[0] + radius * cos(phi)), round(point[1] + radius * sin(phi)))
        else:
            def candidate(side):
                angle = phi + side * radians(35)
                return (round(point[0] + radius * cos(angle)), round(point[1] + radius * sin(angle)))
            if key not in self.avoid_side:
                self.avoid_side[key] = min((-1, 1), key=lambda side: dist(candidate(side), goal))
            waypoint = candidate(self.avoid_side[key])
        # Don't steer into a second obstacle on the detour.
        for other, center in obstacles.items():
            if other != key and self._segment_gap(origin, waypoint, center) < clearance:
                return Action(STOP, "Avoid obstacle | detour blocked", action.target, action.beacon)
        angle = bearing(shepherd, front, waypoint)
        target = Waypoint(waypoint)
        if angle is None:
            return Action(STOP, "Avoid obstacle | heading unknown", target, action.beacon)
        if abs(angle) > 22:
            t = TURN_SPEED
            return Action((t, -t) if angle > 0 else (-t, t), "Avoid obstacle | turn", target, action.beacon)
        return _steer_toward(shepherd, front, target, "Avoid obstacle | detour", action.beacon, AVOID_SPEED)

    def _moving_sheep_in_way(self, detections, front):
        """Stop for a different, undelivered sheep in the near forward corridor."""
        shepherd = detections.shepherd
        if shepherd is None or front is None or not getattr(detections, "shepherd_fresh", True):
            return False
        x, y = shepherd.center
        dx, dy = front[0] - x, front[1] - y
        length = sqrt(dx * dx + dy * dy)
        if length == 0:
            return False
        ppc = px_per_cm(shepherd)
        for color, blobs in (("blue", detections.blue_sheep), ("green", detections.green_sheep)):
            if color == self.carrying_class or color in self.delivered_positions:
                continue
            for blob in blobs:
                bx, by = (blob.center[0] - x) / ppc, (blob.center[1] - y) / ppc
                along = (bx * dx + by * dy) / length
                lateral = abs(bx * dy - by * dx) / length
                if (sqrt(bx * bx + by * by) <= MOVING_SHEEP_CLOSE_CM
                        or (0 <= along <= MOVING_SHEEP_AHEAD_CM and lateral <= MOVING_SHEEP_WIDTH_CM)):
                    return True
        return False

    def _wait_for_moving_sheep(self, detections, front, now):
        if self.state not in ("escorting", "passing"):
            self.obstacle_wait_since = None
            self.obstacle_clear_since = None
            return None
        fresh = (detections.shepherd is not None and front is not None
                 and getattr(detections, "shepherd_fresh", True))
        blocked = fresh and self._moving_sheep_in_way(detections, front)
        if blocked:
            if self.obstacle_wait_since is None:
                self.obstacle_wait_since = now
                self.obstacle_beacon = self._beacon()
            self.obstacle_clear_since = None
        if self.obstacle_wait_since is None:
            return None
        if not fresh or blocked:
            self.obstacle_clear_since = None
        elif self.obstacle_clear_since is None:
            self.obstacle_clear_since = now
        elif now - self.obstacle_clear_since >= MOVING_SHEEP_CLEAR_TIME:
            paused = now - self.obstacle_wait_since
            # Suspend deadlines, but never refresh a stale IR acknowledgement.
            self.state_since += paused
            for name in ("align_since", "align_ok_since", "see_wait_start"):
                value = getattr(self, name)
                if value is not None:
                    setattr(self, name, value + paused)
            if self.settle_until > self.obstacle_wait_since:
                self.settle_until += paused
            # A fresh sighting is required after the wait; don't claim vision during the pause.
            self.obstacle_wait_since = None
            self.obstacle_clear_since = None
            return None
        return Action(STOP, "Waiting for other sheep to pass", beacon=self.obstacle_beacon)

    # --- One control step (called for each camera frame) -----------------------------------
    def step(self, detections, front, stop_distance=None, heard=None) -> Action:
        now = time.monotonic()
        action = self._wait_for_moving_sheep(detections, front, now)
        if action is None:
            action = self._step(detections, front, stop_distance, heard)
        else:
            # Keep current observations, without advancing the state machine while stopped.
            self.heard = heard if heard is not None else {}
            if getattr(detections, "shepherd_fresh", True):
                carried = self._carried_blob(detections, detections.shepherd)
                if carried:
                    self.last_captured_time = now
                    self.last_sheep_pos = carried[0].center
        cls = self.carrying_class if self.state != "hunting" else self.last_target_class
        if self.state == "hunting":
            # A stationary capture sweep is not a request to travel to the
            # sheep. Do not turn it into a detour around a parked obstacle.
            stationary_capture = ("correct side, no orbit" in action.label
                                  and sum(action.wheels) == 0)
            if not stationary_capture:
                action = self._avoid_obstacles(detections, front, action, cls)
        if action.beacon != BEACON_OFF:
            if cls is None:
                return replace(action, beacon=BEACON_OFF)
            if cls == "green":
                code = action.beacon + GREEN_BEACON_OFFSET
                label = re.sub(r"IR=(?:1|3|12)\b", f"IR={code}", action.label)
                return replace(action, beacon=code, label=label)
        return action

    def _step(self, detections, front, stop_distance=None, heard=None) -> Action:
        now = time.monotonic()
        if self.run_start is None:
            self.run_start = now
        self.heard = heard if heard is not None else {}
        captured = self._carried_blob(detections, detections.shepherd)

        # Stop on stale vision, but keep the existing handshake during a brief dropout.
        if (detections.shepherd is None or front is None
                or not getattr(detections, "shepherd_fresh", True)):
            if self.pose_missing_since is None:
                self.pose_missing_since = now
            # During a stationary handoff, keep READY across a brief camera dropout.
            # The wheels still stop; the sheep can continue turning through its IR blind spot.
            grace = 3.0 if self.state == "escorting" and self.handoff_pending else POSE_GRACE
            short_loss = now - self.pose_missing_since < grace
            beacon = BEACON_CORRAL if self.state == "dropping" else BEACON_OFF
            if self.state in ("escorting", "passing"):
                beacon = self._beacon() if short_loss else BEACON_CAPTURE
                if not short_loss:
                    if self.state == "passing":
                        self._enter("escorting", now)
                    # Do not discard an in-progress arc or alignment just because
                    # the marker blurred. Only revoke an active follow handoff.
                    if not (self.returning or self.align_pending):
                        self._start_return()
            return Action(STOP, "Waiting for fresh Shepherd pose", beacon=beacon)
        if self.pose_missing_since is not None:
            paused = now - self.pose_missing_since
            self.pose_missing_since = None
            if self.state == "escorting":
                self.last_captured_time = now
                for name in ("align_since", "align_ok_since", "see_wait_start"):
                    value = getattr(self, name)
                    if value is not None:
                        setattr(self, name, value + paused)
                # Alignment must be confirmed again with current camera data.
                self.align_ok_since = None

        if self.state == "dropping":
            action = self._drop(now)
            if action is not None:
                return action
        if self.state == "leaving":
            # Do not drive blindly out of the arena after delivery.
            self.reset()
            return Action(STOP, "Delivery confirmed | ready for next sheep [IR=0]", beacon=BEACON_OFF)
        if self.state == "passing":
            return self._pass(detections, captured, now, front)

        shepherd = detections.shepherd
        if shepherd is None:
            return Action(STOP, f"Shepherd missing [IR={self._beacon()}]", beacon=self._beacon())
        ppc = px_per_cm(shepherd)

        if self.state == "hunting":
            cls = self.last_target_class
            k = CLASS_CODE.get(cls)
            nearby = (detections.blue_sheep if cls == "blue" else detections.green_sheep)
            corral = detections.blue_corral if cls == "blue" else detections.green_corral
            acknowledged = (k is not None and self.capture_requested_at is not None
                            and self.heard.get(ACK_CAPTURED + k, -1e9) >= self.capture_requested_at
                            and self._heard_recently(ACK_CAPTURED + k, now, ACK_FRESH))
            if (acknowledged and corral is not None and any(
                    MIN_SHEEP_GAP_CM * ppc <= dist(s.center, shepherd.center) <= CAPTURE_IR_CM * ppc
                    for s in nearby)):
                print(f"   sheep {cls} confirmed by IR: captured", flush=True)
                self.carrying_class = cls
                self.last_captured_time = now
                self._start_return()  # primeiro chega-se a ela
                self._enter("escorting", now)
                captured = self._carried_blob(detections, shepherd)

        if self.state == "escorting":
            if captured:
                self.last_captured_time = now
            lost_code = ACK_LOST + self._k()
            if self._heard_recently(lost_code, now, 1.0) and self.heard[lost_code] > self.state_since:
                print(f"   sheep {self.carrying_class} reported it lost the shepherd", flush=True)
                self.reset()  # Return to hunting (IR=1) and recapture
            elif now - self.last_captured_time > ESCORT_LOST_TIMEOUT:
                self.reset()  # The camera no longer sees the sheep
        if self.state == "escorting":
            return self._escort(detections, shepherd, front, captured, ppc, stop_distance, now)
        return self._hunt(detections, shepherd, front, captured, ppc, stop_distance, now)

    def _drop(self, now):
        elapsed = now - self.state_since
        reply_time = self.heard.get(ACK_DELIVERED + self._k(), -1e9)
        delivered = (reply_time > self.state_since and now - reply_time <= ACK_FRESH)
        if delivered:
            self.deliveries += 1
            if self.carrying_class is not None and self.last_sheep_pos is not None:
                self.delivered_positions[self.carrying_class] = self.last_sheep_pos
            since_capture = now - (self.first_capture if self.first_capture is not None else now)
            since_start = now - (self.run_start if self.run_start is not None else now)
            print(f"*** DELIVERY CONFIRMED #{self.deliveries} ({self.carrying_class}): "
                  f"{since_capture:.1f} s since capture | {since_start:.1f} s since start ***", flush=True)
            self.first_capture = None
            self._enter("leaving", now)
            return None
        if elapsed < DROP_DURATION:
            return Action(STOP, f"Dropping {self.carrying_class} [IR=12]", beacon=BEACON_CORRAL)
        if elapsed < DROP_MAX:
            return Action((DROP_SWEEP_SPEED, -DROP_SWEEP_SPEED),
                          f"Dropping {self.carrying_class} | sweeping IR=12", beacon=BEACON_CORRAL)
        # For safety, never declare delivery or leave the corral without an ACK.
        # The sheep may still reply with its receiver misaligned. Press R to recover.
        return Action(STOP, f"DELIVERY UNCONFIRMED {self.carrying_class} | press R to retry [IR=12]",
                      beacon=BEACON_CORRAL)

    def _passing_path_clear(self, shepherd, front, ppc):
        if front is None:
            return False
        x, y = shepherd.center
        dx, dy = front[0]-x, front[1]-y
        length = sqrt(dx*dx+dy*dy)
        if length == 0:
            return False
        goal = (x+dx/length*22*ppc, y+dy/length*22*ppc)
        return self._parked_path_clear((x,y), goal, ppc)

    def _pass(self, detections, captured, now, front=None):
        corral = self._corral(detections)
        if captured:
            self.last_captured_time = now
            self.last_sheep_pos = min(captured, key=lambda c: dist(c.center, corral.center) if corral else 0).center
        sheep_inside = corral is not None and any(dist(c.center, corral.center) <= self.corral_zone
                                                  for c in captured)
        if sheep_inside:
            self._enter("dropping", now)
            return Action(STOP, f"Dropping {self.carrying_class} (sheep inside) [IR=12]",
                          corral, beacon=BEACON_CORRAL)
        shepherd = detections.shepherd
        fell_behind = shepherd is not None and captured and min(
            dist(c.center, shepherd.center) for c in captured) > RETURN_CM * px_per_cm(shepherd)
        if fell_behind or now - self.state_since >= PASS_TIMEOUT:
            self._enter("escorting", now)
            self._start_return()
            return Action(STOP, f"Escort {self.carrying_class} | sheep did not arrive [IR=1]",
                          corral, beacon=BEACON_CAPTURE)
        if captured and shepherd is not None:
            self._gap_cm = dist(captured[0].center, shepherd.center) / px_per_cm(shepherd)
            guard = self._distance_guard(captured[0], now)
            if guard is not None:
                if self.returning:
                    self._enter("escorting", now)
                return guard
        if not captured or corral is None or not self._sheep_sees_me(now):
            return Action(STOP, f"Passing {self.carrying_class} | waiting for sheep [IR=3]",
                          corral, beacon=BEACON_ESCORT)
        if front is not None and shepherd is not None and not self._passing_path_clear(
                shepherd, front, px_per_cm(shepherd)):
            self._enter("escorting", now)
            return Action(STOP, "Passing | parked sheep blocks path; replan", corral, BEACON_ESCORT)
        return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {self.carrying_class} corral [IR=3]",
                      corral, beacon=BEACON_ESCORT)

    def _escort(self, detections, shepherd, front, captured, ppc, stop_distance, now):
        cls = self.carrying_class
        corral = self._corral(detections)
        if corral is None:
            return Action(STOP, f"Escort {cls} | Corral ArUco missing", beacon=self._beacon())
        inside_zone = max(SHEEP_INSIDE_CM * ppc, 0.75 * max(corral.box[2:]))

        sheep = min(captured, key=lambda c: dist(c.center, shepherd.center), default=None)
        if sheep is None:
            # Never approach the corral blindly; wait until the sheep is visible.
            return Action(STOP, f"Escort {cls} | can't see sheep [IR={self._beacon()}]", beacon=self._beacon())
        self.last_sheep_pos = sheep.center

        # 1) Position while sheep is translation-locked (capture beacon).
        self._gap_cm = dist(sheep.center, shepherd.center) / ppc
        offset = self._corral_side_offset(shepherd, sheep, corral)
        if self.returning:
            anchor = self._stable_stage_target(sheep, ppc)
            offset = self._corral_side_offset(shepherd, anchor, corral)
            correct_side = self._lead_position(shepherd, anchor, corral, ppc)
            if self.staged and abs(offset) <= STAGE_ANGLE + 10:
                correct_side = True
            # Finish the current short arc rather than switching goals every frame.
            if self.stage_waypoint is not None:
                goal = self.stage_waypoint.center
                if (dist(shepherd.center, goal) <= STAGE_REACHED_CM * ppc
                        or not self._stage_path_clear(shepherd, sheep, goal, ppc)
                        or correct_side):
                    self.stage_waypoint = None
                    self.stage_pivoting = False
                    self.stage_turn_sign = 0
            self.staged = correct_side
            desired_gap = self._handoff_gap_goal()
            if not self.staged:
                if self.stage_waypoint is None:
                    self.stage_waypoint = self._stage_waypoint(shepherd, anchor, offset, ppc, observed=sheep)
                if (self.stage_waypoint is None or not self._stage_path_clear(
                        shepherd, sheep, self.stage_waypoint.center, ppc)):
                    self.stage_waypoint = None
                    return Action(STOP, f"Escort {cls} | safe arc blocked", sheep, BEACON_CAPTURE)
                return self._stage_drive(shepherd, front, self.stage_waypoint, ppc,
                                         f"Escort {cls} | stable short arc [IR=1]", STAGE_SPEED)
            self.stage_side = 0
            self.stage_radius = STAGE_RADIUS_CM
            if (self._gap_cm > desired_gap + HANDOFF_APPROACH_TOL_CM
                    or self._gap_cm < STAGE_SAFE_GAP_CM):
                action = self._handoff_approach(shepherd, front, sheep, ppc, desired_gap)
                if action is not None:
                    return action
            self.returning = False
            self.align_pending = True
            self.stage_waypoint = None
            self.stage_pivoting = False
            self.stage_turn_sign = 0
        if self.align_pending:
            if self._gap_cm > HANDOFF_MAX_CM + HANDOFF_APPROACH_TOL_CM:
                self._start_return()
                return Action(STOP, f"Escort {cls} | close gap before handshake [IR=1]", sheep, BEACON_CAPTURE)
            action = self._align_back(detections, shepherd, front, sheep, corral, now)
            if action is not None:
                return action
            # Explicitly send escort request with zero motion. Wait for a new ACK.
            return Action(STOP, f"Escort {cls} | READY: follow when aligned [IR=3]", sheep, BEACON_ESCORT)
        handoff = self._wait_for_handoff(sheep, now)
        if handoff is not None:
            return handoff
        guard = self._distance_guard(sheep, now)
        if guard is not None:
            return guard
        if now < self.settle_until:
            return Action(STOP, f"Escort {cls} | letting sheep catch up [IR=3]", sheep, BEACON_ESCORT)

        # 3) Already in the corral: drop. Close and facing it: pass through.
        if (dist(sheep.center, corral.center) <= inside_zone
                and self._sheep_sees_me(now)):
            self.corral_zone = inside_zone
            self._enter("dropping", now)
            return Action(STOP, f"Dropping {cls} (already inside) [IR=12]", corral, beacon=BEACON_CORRAL)
        corral_radius = (stop_distance if stop_distance is not None
                         else max(CORRAL_RADIUS_CM * ppc, 0.75 * max(corral.box[2:])))
        angle_to_corral = bearing(shepherd, front, corral.center)
        sheep_behind = abs(bearing(shepherd, front, sheep.center) or 0) >= 90
        if (dist(shepherd.center, corral.center) <= corral_radius and angle_to_corral is not None
                and abs(angle_to_corral) <= PASS_ALIGN_ANGLE and sheep_behind
                and self._sheep_sees_me(now)
                and self._passing_path_clear(shepherd, front, ppc)):
            self.corral_zone = PASS_INSIDE_CM * ppc
            self._enter("passing", now)
            return Action((ESCORT_SPEED, ESCORT_SPEED), f"Passing {cls} corral [IR=3]", corral, beacon=BEACON_ESCORT)

        # 4) Plan around parked sheep, using the same follower-safe step controller.
        # Never use the hunting detour directly while the sheep is following.
        plan = self._avoid_obstacles(detections, front,
                Action((ESCORT_SPEED, ESCORT_SPEED), "Escort plan", corral, BEACON_ESCORT),
                cls, delivered_only=True)
        if plan.wheels == STOP:
            return self._escort_move(plan, now)
        target = plan.target
        # A committed straight segment must not run into a newly selected obstacle.
        if target is not corral:
            self.segment_from = None
        return self._escort_move(self._escort_step(shepherd, front, target, ppc), now)

    def _capture_in_place(self, shepherd, front, sheep, ppc, now):
        """Keep the correct lead position while trying to establish IR capture."""
        elapsed = now - self.in_range_since
        angle = bearing(shepherd, front, sheep.center)
        label = f"Capture {self.last_target_class} | correct side, no orbit [IR=1]"
        if angle is None:
            return Action(STOP, label, sheep, BEACON_CAPTURE)
        # If still unanswered, close the gap a little without orbiting.
        # Keep the existing collision guard and check the parked obstacles.
        gap = dist(shepherd.center, sheep.center) / ppc
        if elapsed >= 2 * ORBIT_AFTER and gap > RESUME_CM + STAGE_GAP_DEADBAND_CM:
            sx, sy = sheep.center
            a = atan2(shepherd.center[1] - sy, shepherd.center[0] - sx)
            goal = (round(sx + RESUME_CM * ppc * cos(a)),
                    round(sy + RESUME_CM * ppc * sin(a)))
            if self._parked_path_clear(shepherd.center, goal, ppc):
                return _steer_toward(shepherd, front, Waypoint(goal),
                                     label + " | close gap", BEACON_CAPTURE, 65)
        # Rotate in place to point the rear IR sensors at the sheep. If
        # needed, sweep around that bearing; do not drive a circle.
        sweep = (0, 25, -25)[int(elapsed / 2.0) % 3]
        error = (angle - (180 + sweep) + 180) % 360 - 180
        if abs(error) <= 12:
            return Action(STOP, label + " | waiting for ACK", sheep, BEACON_CAPTURE)
        turn = ALIGN_MIN_TURN
        wheels = (turn, -turn) if error > 0 else (-turn, turn)
        return Action(wheels, label + " | IR sweep", sheep, BEACON_CAPTURE)

    def _hunt(self, detections, shepherd, front, captured, ppc, stop_distance, now):
        candidates = ([("blue", s) for s in detections.blue_sheep]
                      + [("green", s) for s in detections.green_sheep])
        # A lit sheep has not been delivered; do not exclude sheep near a corral,
        # including the wrong corral. Search only classes with a known destination.
        corrals = {"blue": detections.blue_corral, "green": detections.green_corral}
        candidates = [(k, s) for k, s in candidates if corrals[k] is not None
                      and k not in self.delivered_positions
                      and dist(s.center, shepherd.center) >= MIN_SHEEP_GAP_CM * ppc]
        if not candidates:
            self.last_target_class = None
            self.capture_requested_at = None
            self.in_range_since = None
            self.orbiting = False
            return Action(STOP, "No sheep with visible destination [IR=0]", beacon=BEACON_OFF)

        locked = [item for item in candidates if item[0] == self.last_target_class]
        if self.capture_requested_at is not None and locked:
            candidates = locked
        target_class, target = min(candidates, key=lambda item: dist(shepherd.center, item[1].center))
        if target_class != self.last_target_class:
            self.capture_requested_at = None
            self.in_range_since = None
            self.orbiting = False
            self.stage_side = 0
            self.stage_radius = STAGE_RADIUS_CM
        self.last_target_class = target_class
        distance = dist(shepherd.center, target.center)
        capture_range = stop_distance if stop_distance is not None else CAPTURE_RANGE_CM * ppc
        far_beacon = BEACON_CAPTURE if distance <= CAPTURE_IR_CM * ppc else BEACON_OFF
        if far_beacon == BEACON_CAPTURE:
            if self.capture_requested_at is None:
                self.capture_requested_at = now
        else:
            self.capture_requested_at = None

        # When stopped beside an uncaptured sheep, wait; if nothing happens, orbit.
        # Restart the timer only after a real separation: near 20 cm the distance oscillates,
        # and restarting every frame previously prevented the shepherd from completing a turn.
        if distance <= CONTACT_CM * ppc:
            if self.in_range_since is None:
                self.in_range_since = now
            if now - self.in_range_since > ORBIT_AFTER:
                self.orbiting = True
        if distance > capture_range:
            self.in_range_since = None
            self.orbiting = False
        corral = corrals[target_class]
        correct_side = self._lead_position(shepherd, target, corral, ppc)
        if correct_side:
            self.orbiting = False
            self.stage_side = 0
            self.stage_radius = STAGE_RADIUS_CM
            if distance <= CONTACT_CM * ppc and self.in_range_since is not None:
                if now - self.in_range_since >= ORBIT_AFTER:
                    return self._capture_in_place(shepherd, front, target, ppc, now)
        elif self.orbiting:
            offset = self._corral_side_offset(shepherd, target, corral)
            point = self._stage_waypoint(shepherd, target, offset, ppc)
            if point is None:
                return Action(STOP, f"Capture {target_class} | safe arc blocked [IR=1]",
                              target, BEACON_CAPTURE)
            return _steer_toward(shepherd, front, point, f"Orbit {target_class} [IR=1]",
                                 BEACON_CAPTURE, CREEP_SPEED)
        if distance <= CONTACT_CM * ppc:
            return Action(STOP, f"In range ({target_class}) [IR=1]", target, beacon=BEACON_CAPTURE)
        if distance <= capture_range:
            return _steer_toward(shepherd, front, target, f"Approach {target_class} [IR={far_beacon}]",
                                 far_beacon, CREEP_SPEED)
        return _steer_toward(shepherd, front, target, f"Hunt {target_class} [IR={far_beacon}]", far_beacon)


def make_ack_listener(heard):
    """Listener for tdmclient variables: the shepherd program stores the latest IR code in "ack"
    and increments "ack_count" for every message. Record heard[code] when it arrives."""
    state = {"code": None, "printed": None}

    def on_variables_changed(_node, variables):
        if "ack" in variables:
            value = variables["ack"]
            state["code"] = value[0] if isinstance(value, (list, tuple)) else value
        if state["code"] is None or ("ack" not in variables and "ack_count" not in variables):
            return
        code = state["code"]
        if code not in {base + k for base in (ACK_CAPTURED, ACK_SEEING, ACK_DELIVERED,
                                             ACK_LOST, ACK_SEARCHING, ACK_TOO_FAR)
                        for k in CLASS_CODE.values()}:
            return
        heard[code] = time.monotonic()
        if code >= ACK_CAPTURED and code != state["printed"]:
            print(f"   <- shepherd heard sheep: code {code}", flush=True)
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

        last_beacon = None

        def send_beacon(code):
            nonlocal node_ok, last_beacon
            if code != last_beacon:
                print(f"-> IR beacon = {code}", flush=True)
                last_beacon = code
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
                        send_beacon(BEACON_OFF)
                    except RuntimeError:
                        pass
                    client.aw(node.stop())


if __name__ == "__main__":
    raise SystemExit("Start the project with python vision/track_thymio_camera.py.")