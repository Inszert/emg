# robot_control — gestures from the armband move a Dobot Magician

Recognised EMG gestures (the same models and the same signal path as the recorder)
drive a **Dobot Magician** with a suction cup, and a **3D simulation** of the arm that
always runs, so the whole thing can be developed, shown and tested with no robot and
no armband.

![The robot-control window in simulation](../../doc/images/robot_main.png)

*The window in pure simulation (`SOURCE = "manual"`): TEST GESTURE buttons, the 3D arm,
a saved recording ("PICK AND PLACE") and the gesture history. Regenerate this and the
two pictures below with `python tools/make_robot_screens.py`.*

---

## Contents

- [Quick start](#quick-start)
- [How a gesture becomes a move](#how-a-gesture-becomes-a-move)
- [The window](#the-window)
- [The simulation](#the-simulation)
- [Recordings](#recordings)
- [Smooth mode](#smooth-mode)
- [Calibration and models](#calibration-and-models)
- [The real robot](#the-real-robot)
- [Settings](#settings)
- [Files](#files)
- [Tests](#tests)
- [Further reading](#further-reading)

---

## Quick start

Run everything from `src/`.

```powershell
python robot_control\run_robot_control.py                     # armband + saved models, TARGET auto
python robot_control\run_robot_control.py --source manual     # no armband: TEST GESTURE buttons only
python robot_control\run_robot_control.py --source replay     # play recordings from datasets/ instead
python robot_control\run_robot_control.py --classifier ml     # scikit-learn models (no torch)
python robot_control\run_robot_control.py --list-models       # what can be selected
python robot_control\run_robot_control.py --no-gui --duration 20   # text only
```

`SOURCE`, `CLASSIFIER` and `TARGET` live in `robot_config.py`; the flags override them for
one run. The window starts full screen: `F11` / `Esc` toggles it, and the **EXIT** button
(top right) closes the application.

`TARGET = "auto"` (the default): the simulation **always** runs, and the real robot is
used as well when it is connected and ACTIONS is on. With nothing plugged in the app just
shows `SIMULATION ONLY` and everything still works.

---

## How a gesture becomes a move

```mermaid
flowchart LR
    A[Myo armband] --> B[emg_app<br/>acquisition, calibration,<br/>features]
    B --> C[ML vote or<br/>neural net]
    C --> D[HMM decoder<br/>StickyDecoder]
    D --> E[Gate<br/>stable, confirm,<br/>cooldown, repeat]
    E --> F[Controller<br/>GESTURE_ACTIONS]
    F --> G[ArmModel<br/>target pose + limits]
    G --> H[3D simulation]
    G --> I[robot_link.py]
    I -- "JSON over localhost" --> J[bridge32.py<br/>32-bit Python]
    J --> K[DobotDllType<br/>real Dobot]
```

The signal part is **not** re-implemented: `engine.py` reuses `emg_app` (the armband driver,
the wearer's calibration, filtering, resampling, features, `LivePredictor` / `NeuralEngine`).

| Step | What it does | Where |
|---|---|---|
| Classifier | one answer per window: the ML soft vote or the GRU net | `engine.py` |
| Decoder | an HMM that keeps the current gesture "sticky": fewer phantom gestures and a faster switch than the old moving average of 5 answers (switch with the **DECODER** button) | `engine.py` (`StickyDecoder`) |
| Gate | a gesture counts only when it is confident, stable for a few answers and held a moment; then a cooldown, a "same gesture again" wait, and an optional repeat while held | `engine.py` (`Gate`) |
| Controller | turns the confirmed gesture into an action; owns recordings, smooth mode, homing | `controller.py` |
| Arm model | the target pose in base angle / reach / height, with the allowed box and joint limits | `arm.py` |

### Gestures and their actions

Defined in `GESTURE_ACTIONS` in `robot_config.py`. The size of each step is edited in the
SETTINGS window (saved in `robot_settings.json`).

| Gesture | Action | Default step |
|---|---|---|
| `WAVE_LEFT` | turn the base left | +15° |
| `WAVE_RIGHT` | turn the base right | −15° |
| `UP` | raise the tool | +20 mm |
| `DOWN` | lower the tool | −20 mm |
| `FIST` | reach forward | +20 mm |
| `THUMB_UP` | reach back | −20 mm |
| `OPEN` | toggle the suction / gripper | — |
| `REST` | nothing | — |

---

## The window

Two button rows at the top, so nothing runs off a smaller screen:

- **Row 1:** `RECOGNITION` on/off, `ACTIONS` (the master switch that lets anything move the
  real robot), the reconnect buttons when something is missing, `NORMAL SIZE` / `FULL SCREEN`
  and `EXIT`. With a robot connected also `STOP`, `HOME ROBOT`, `READ POSE`, `CLEAR ALARM`.
- **Row 2:** `SETTINGS`, `MODELS`, `DECODER`, `SMOOTH`, `CALIBRATE`, `HOME` (the drawn arm),
  `CLEAR HISTORY`.

Below: the classifier decision and recent answers, the **TEST GESTURE** buttons (they run
the same action a gesture would, with no armband needed), the **RECORDINGS** card, the 3D
arm with its scene controls, the action rules and the gesture history with a log.

The status lines at the top are single, elided lines (full text in the tooltip), so a
missing armband or robot never distorts the layout.

---

## The simulation

![Picking up a cube with the suction](../../doc/images/robot_sim_pick.png)

A painted 3D view (own perspective, depth-sorted faces, shading) of a Magician-shaped arm
on a table. Drag to rotate, wheel to zoom, double-click to reset. The geometry follows the
real robot's measured link lengths, so the drawn pose is the pose the robot takes.

- **Objects**: two cubes and a cylinder (switch each on/off, drag them, add up to 6,
  `RESET OBJECTS`). `BACKGROUND` shows the table and wall.
- **Pick up and put down**: with the tool ON next to an object, it picks it up and carries
  it; OFF drops it. `TOOL: SUCTION / GRIPPER` switches the tool. Objects fall onto the table
  or onto another object, and only things *below* an object support it, so cubes stack:

![Cube stacked on another cube](../../doc/images/robot_sim_stack.png)

- In pure simulation there is no pause between suction switches (the real robot keeps a 5 s
  minimum to protect the valve).
- Your scene (objects and background) is remembered in `sim_scene.json` after you change it.
- Colours and a small side view (`2D VIEW`) are there too.

---

## Recordings

Record the commands you give once, then replay them in order.

1. `RECORD`, give the commands (gestures from the armband or TEST buttons, `HOME`), `STOP + SAVE`
   (optionally with a name; an existing name is never overwritten).
2. Pick it in the list and `PLAY` (`LOOP` repeats it). Each step starts when the arm has
   stopped moving.
3. `DELETE` removes it.

Recordings are stored in `recordings.json` with the start pose. A recording made in the
simulation can be played on the **real robot**: it first goes to the recorded start pose
(refused if that pose is outside the joint limits) and then runs the steps with the same
limits and checks as live control. A recording made in smooth mode keeps how long each
gesture was held.

---

## Smooth mode

The **SMOOTH** button (the choice is remembered). Off: one step per confirmed gesture. On:
the arm moves continuously **while a gesture is active** (or a TEST button is held) and
stops when it ends. Speed and the allowed lead are set in SETTINGS → SMOOTH MODE.

On the real robot the target never runs further than `SMOOTH_MAX_LEAD_MM` ahead of the arm's
real pose, and when the gesture ends the robot is **stopped where it is** (its queue is
aborted and the target is set to its real pose), instead of running on to where the target
had got to.

---

## Calibration and models

- **CALIBRATE** opens the guided per-wearer calibration. **V1** is the quick sweep (REST, then
  one take per gesture); **V2** is supervised (each gesture several times, a fit against the
  classifier in use, ~20–35 s). The last saved calibration is used by default after a restart,
  so the armband can stay on. The window shows how old it is.
- **MODELS** selects the model: any ML or NN entry of the zoo, or a soft vote of several.
  The choice is saved in `selection.json`. The robot models are `ROB_CONTROL_V1…V4-*` in
  `models/zoo/` (the current one is `ROB_CONTROL_V4-nn-gru`); they were trained with
  transitions (REST↔gesture windows) so the decoder sees what live use looks like.

Details and numbers: [`../../doc/ROBOT_CONTROL_V4.md`](../../doc/ROBOT_CONTROL_V4.md) and the reports
listed under [Further reading](#further-reading).

---

## The real robot

`controller.py` and `arm.py` only compute a target pose. **Only two files talk to the robot:**

| File | Role |
|---|---|
| `robot_link.py` | the 64-bit side: starts `bridge32.py`, sends the target as JSON lines over localhost TCP (at most 10×/s), reads status back (real pose, alarm, busy, homed) |
| `bridge32.py` | the 32-bit side, the only code that moves the robot: imports `DobotDllType`, connects, queues moves (`SetPTPCmd`), switches the suction / gripper, stops. `--simulate` runs it with no robot and no DLL |

It is a separate process because Dobot's DLL is 32-bit and the rest (Myo, torch, Qt) is
64-bit. Set `BRIDGE_PYTHON32` (a 32-bit `python.exe`) and `DOBOT_SDK_DIR` in `robot_config.py`.
Close DobotStudio / DobotLab / DobotLink first, they hold the port.

**COM ports are found, not configured.** The Dobot is searched on every port (a configured
`BRIDGE_SERIAL` is only tried first); the armband dongle is found by its USB id. A stale
configured port falls back to a search.

### Safety

- Nothing moves the real robot until **ACTIONS** is on; **STOP** aborts the queue and turns it off.
- A box (`LIMITS`) and joint limits (`JOINT_LIMITS`) are enforced; a target that would need a
  joint past its limit is refused. The helper has its own hard `BRIDGE_LIMITS`, and the
  settings file can never widen a limit past them.
- The helper moves only to the latest target and only when the robot is not busy; if the
  commands stop arriving it holds still. A robot alarm switches actions off.
- Suction switches are rate-limited (`GRIP_MIN_INTERVAL_S`, 5 s) on the real robot.
- First time on hardware: `--source manual`, hand near the power switch, low speed.

Hardware helper scripts (run with the 32-bit Python): `robot_measure.py` (poses against joint
angles, used to check the arm geometry), `robot_record_limits.py` (read-only: move the arm by
hand, record the extremes), `robot_corners.py`, `robot_base_test.py`, `robot_check.py`.

---

## Settings

Two layers: `robot_config.py` (defaults, edit by hand) and the **SETTINGS** window, which
saves only the values that differ into `robot_settings.json`, loaded on top at start. Speeds
(simulation, robot, smooth), the allowed box and joint limits, how a gesture counts (confidence,
stable answers, confirm time, cooldown, repeat) and the step sizes are all there.

---

## Files

| File | Role |
|---|---|
| `run_robot_control.py` | entry point and command-line flags |
| `robot_config.py` | the defaults: source, classifier, target, gesture → action, limits, bridge, simulation |
| `robot_settings.py` / `.json` | the SETTINGS window's values, with hard caps |
| `engine.py` | signal source, classifier wrappers, `StickyDecoder`, `Gate` |
| `controller.py` | ties it together: actions, recordings, smooth mode, homing, model selection |
| `arm.py` | target pose, limits, kinematics, smooth nudging |
| `arm3d.py` | the 3D simulation: drawing, objects, picking, stacking |
| `gui.py`, `dialogs.py` | the window, the CALIBRATE and MODELS windows |
| `calibrator.py` | guided calibration V1 / V2 |
| `recordings.py` | the saved command sequences |
| `robot_link.py`, `bridge32.py` | the real-robot link (see above) |
| `robot_measure.py`, `robot_record_limits.py`, `robot_corners.py`, `robot_base_test.py`, `robot_check.py` | hardware checks |

A map of the whole project, with a description of every file, is in
[`../../floorplan/index.html`](../../floorplan/index.html) (open it in a browser).

---

## Tests

```powershell
python tests\test_decoder.py            # the HMM decoder
python tests\test_calibration_v2.py     # calibration V2 maths
python tests\test_calibrator_v2.py      # the guided calibrator
python bridge32.py --simulate           # the 32-bit helper with no robot (from robot_control/)
python tools\make_robot_screens.py      # drives the window in simulation, writes the pictures above
```

---

## Further reading

All in `../../doc/` (these are internal notes, separate from the article):

- `ROBOT_CONTROL_V4.md`, `ROBOT_CONTROL_V4_REPORT.html`: latency, phantom gestures, calibration V2, models
- `ROBOT_CONTROL_V3_REPORT.html`, `ROBOT_CONTROL_V2_REPORT.md`: earlier versions
- `ROBOT_CONTROL_CALIBRATION_V2_VISUAL.html`: calibration V2 step by step on real signals
- `ROBOT_CONTROL_GRU_VERSIONS.md`, `ROBOT_CONTROL_GRU_VERSIONS_REPORT.html`: the GRU versions
