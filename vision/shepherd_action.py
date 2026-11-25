"""Choose wheel speeds and send them to the shepherd through Thymio Suite."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import atan2, degrees, dist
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
FORWARD_BUTTON = "button.forward"
STOP = (0, 0)
FORWARD_SPEED = 80
TURN_SPEED = 60
TURN_TOLERANCE = 12  # Degrees.


@dataclass(frozen=True)
class Action:
    wheels: tuple[int, int]
    label: str
    target: Detection | None = None


@dataclass(frozen=True)
class RobotControls:
    send_wheels: Callable[[tuple[int, int]], None]
    take_start_press: Callable[[], bool]


def choose_action(detections, front, stop_distance=None):
    shepherd = detections.shepherd
    if shepherd is None:
        return Action(STOP, "Shepherd missing")

    sheep = detections.blue_sheep + detections.green_sheep
    target = min(sheep, key=lambda sheep: dist(shepherd.center, sheep.center), default=None)
    if target is None:
        return Action(STOP, "No sheep visible")
    if front is None or front == shepherd.center:
        return Action(STOP, "Shepherd heading unknown", target)

    if stop_distance is None:
        stop_distance = max(max(shepherd.box[2:]), max(target.box[2:]))
    if dist(shepherd.center, target.center) <= stop_distance:
        return Action(STOP, "In range", target)

    x, y = shepherd.center
    forward_x, forward_y = front[0] - x, front[1] - y
    goal_x, goal_y = target.center[0] - x, target.center[1] - y
    cross = forward_x * goal_y - forward_y * goal_x
    dot = forward_x * goal_x + forward_y * goal_y
    angle = degrees(atan2(cross, dot))
    if abs(angle) <= TURN_TOLERANCE:
        return Action((FORWARD_SPEED, FORWARD_SPEED), "Forward", target)
    # Image y increases downward, so a positive angle is clockwise.
    if angle > 0:
        return Action((TURN_SPEED, -TURN_SPEED), "Turn right", target)
    return Action((-TURN_SPEED, TURN_SPEED), "Turn left", target)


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
        return [node for node in client.nodes
                if node.status not in (client.NODE_STATUS_UNKNOWN, client.NODE_STATUS_DISCONNECTED)
                and node.props.get("type") != client.NODE_TYPE_DUMMY_NODE]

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
    """Set the shepherd's red light and provide its motor and button controls."""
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

        def write_variables(variables):
            error = client.aw(node.set_variables(variables))
            if error is not None:
                raise RuntimeError(f"Thymio rejected {', '.join(variables)}: {error}")

        def send_wheels(wheels):
            left, right = wheels
            write_variables({"motor.left.target": [left], "motor.right.target": [right]})

        forward_was_pressed = None
        start_requested = False

        def on_variables_changed(_node, variables):
            nonlocal forward_was_pressed, start_requested
            if FORWARD_BUTTON in variables:
                pressed = bool(variables[FORWARD_BUTTON][0])
                if forward_was_pressed is False and pressed:
                    start_requested = True
                forward_was_pressed = pressed

        def take_start_press():
            nonlocal start_requested
            client.process_waiting_messages()
            pressed = start_requested
            start_requested = False
            return pressed

        try:
            lock = client.aw(node.lock())
        except NodeLockError as error:
            raise RuntimeError(f"Cannot take control of Thymio {robot_id}: {error}.") from error
        with lock:
            # Old onboard code may still handle button events and overwrite the lamp or motors.
            error = client.aw(node.stop())
            if error is not None:
                raise RuntimeError(f"Cannot stop the onboard program on Thymio {robot_id}: {error}")
            send_wheels(STOP)
            try:
                write_variables({"leds.top": [32, 0, 0]})
                node.add_variables_changed_listener(on_variables_changed)
                error = client.aw(node.watch(variables=True))
                if error is not None:
                    raise RuntimeError(f"Cannot watch the Thymio forward button: {error}")
                print(f"Thymio {robot_id} connected through {endpoint}. "
                      "Onboard program stopped. Press its forward button to start.", flush=True)
                yield RobotControls(send_wheels, take_start_press)
            finally:
                send_wheels(STOP)


if __name__ == "__main__":
    raise SystemExit("Start the project with python track_thymio_camera.py.")
