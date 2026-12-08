# Autonomous Multi-Class Robotic Shepherding with Thymio II
**Course:** Robôs Móveis | **Group:** One.dollar  
**Members:** Duarte Fernandes (55327), Kaisheng Li (60284), Jiayi Li (62244)

**Team contributions:** this was a group effort by all three members. The design, coding,
debugging and physical testing were done together. The other two members (GitHub: afumaster,
noobbing002) are collaborators on this repository and worked on their own computers, pulling
the code or downloading it as a zip; their changes reached the repository through this account,
which is why all the pushes were made from this machine.

A shepherd Thymio, driven by a PC with an overhead phone camera, captures free-roaming
"sheep" Thymios and escorts each one to the corral of its colour (blue sheep to the blue
corral, green sheep to the green corral). Shepherd and sheep talk over the Thymio's
infrared proximity communication; each sheep reports its own class in every reply.

- Report: [Final report (PDF)](https://drive.google.com/file/d/1bZIfFI6dHfmtXVFoFy4Bu_-EzDg6BmF7/view?usp=sharing)
- Demonstration video: [Google Drive](https://drive.google.com/file/d/1f-v0GD-8rpeoUAFFnMCHMrwYSETbOvc8/view?usp=sharing)

## Repository structure

| Path | Contents |
| --- | --- |
| `vision/track_thymio_camera.py` | Main program: camera loop, sheep detection, overlay, keys |
| `vision/shepherd_action.py` | Shepherd state machine, IR protocol, connection to the robot (uploads the shepherd's Aseba program itself) |
| `vision/shepherd_marker.py` | ArUco detection of the shepherd (ID 0) and corrals (ID 1 blue, ID 2 green); run it to regenerate the marker images |
| `vision/config.py` | Default camera stream URL |
| `vision/camera_test.py` | Quick camera stream check |
| `aseba/sheep/sheep_blue.aesl` | Sheep program, blue (class 0) |
| `aseba/sheep/sheep_green.aesl` | Sheep program, green (class 1) |
| `aseba/shepherd/shepherd_ml2_test.aesl` | ML2 manual test program (not used by the final system) |
| `marker_id*.png` | Printable ArUco markers |
| `tests/` | Offline tests (no robots or camera needed) |
| `docs/notes/` | Change notes from the last test day (in Chinese) |

## Setup

```bash
python -m pip install -r requirements.txt
```

1. Load `sheep_blue.aesl` on the blue sheep and `sheep_green.aesl` on the green sheep
   (Aseba Studio / Thymio Suite). **Do not swap them:** the green sheep only listens to the
   green command codes.
2. Connect the shepherd Thymio to Thymio Suite (Device Manager). Do not run any other program
   on it: the Python code uploads the shepherd program.
3. Tape the corral markers (ID 1 blue, ID 2 green) on the floor and marker ID 0 on top of the
   shepherd. Fix the phone above the arena.

## Running

```bash
# camera only, robot not moved (check detection first)
python vision/track_thymio_camera.py --preview --camera "http://PHONE_IP:4747/video"

# full run
python vision/track_thymio_camera.py --camera "http://PHONE_IP:4747/video" [--robot-id ID]
```

`--camera` also accepts a camera index (`0`, `1`, e.g. Camo or DroidCam virtual cameras).
Without it, `CAMERA_URL` in `vision/config.py` is used. DroidCam over USB:
`adb forward tcp:4747 tcp:4747` and `--camera http://127.0.0.1:4747/video`.

Keys: **S** start/pause · **R** shepherd back to hunting · **M** show masks ·
**B** / **G** then click a sheep's LED to recalibrate blue / green · click = print HSV · **Q** quit.

## Infrared protocol

| Code | From | Meaning |
| --- | --- | --- |
| 1 | shepherd | captured: stop and turn in place to face me |
| 3 | shepherd | READY: search for me and follow when aligned |
| 12 | shepherd | delivered (needs 3 in a row) |
| 10 + k | sheep | captured, cannot see you |
| 30 + k | sheep | I see you (the shepherd only moves after this) |
| 50 + k | sheep | READY received, searching |
| 60 + k | sheep | aligned by IR but too far to see the reflection |
| 20 + k | sheep | delivered |
| 40 + k | sheep | gave up, wandering again |

k = 0 blue, 1 green. Commands for the green sheep are sent with an offset of 100
(101 / 103 / 112), so each sheep only obeys commands meant for its class.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"   # detection and controller checks
python tests/golden_traces.py out.trace.json           # 12 simulated escorts, prints deliveries
```
