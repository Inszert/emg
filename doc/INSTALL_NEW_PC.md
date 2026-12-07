# Setting everything up on a new PC (Windows)

From an empty Windows PC to: the EMG tool, the live gesture classifier and the robot-control app running,
first in simulation, then with the real Myo armband and the real Dobot Magician.

This is the one start-to-finish checklist. The details behind each step are in
[`install_windows.md`](install_windows.md) (Python, dependencies, tests), [`sdk_myo.md`](sdk_myo.md) (armband)
and [`../src/robot_control/README.md`](../src/robot_control/README.md) (robot).

**What was actually checked.** On 2026-12-07 a fresh `git clone` of the branch `robot-control-v4` (672 MB on
disk) was started with this PC's Python packages: `python emg_dataset_tool.py --summary` read 360 recordings,
`robot_control\run_robot_control.py --source manual` ran 40 s without an error and
`--list-models` listed the models. The clone was **not** installed into a brand-new virtual environment and
not on a second computer; for that part see "Verified" in `install_windows.md` (done 2026-10-26 with a clean
venv). The armband and robot steps need the hardware and were not repeated for this document.

---

## 0. What comes from git and what does not

| | Where it comes from |
|---|---|
| All code, the 360 recordings (`src/datasets/`, 5 people) and every wearer's `calibration.json` | **git** |
| `src/robot_control/robot_settings.json` and `selection.json` (the saved settings and the selected model) | **git** |
| The robot models `ROB_CONTROL_V1 ... V4W` **neural nets** (23 KB each) and the V1/V2 forests | **git** |
| Python 3.14 (64-bit), the virtual environment, PySide6, scikit-learn, torch | **install** (steps 2-4) |
| Drivers for the armband dongle and for the Dobot | **Windows**, or install by hand (step 1) |
| **A 32-bit Python and Dobot's SDK folder** (`DobotDll.dll`, `DobotDllType.py`) | **install / copy**, real robot only (step 7). The SDK folder is **not** in the repository |
| The V3 / V4 ML forests (`ROB_CONTROL_V3-ml-*`, `V4-ml-*`, 22 MB to 1.1 GB) | **not in git**. Copy them from the old PC or retrain (step 8). Only needed for `--classifier ml` |
| `src/robot_control/sim_scene.json` (your saved cubes), `src/robot_control/logs/` | **not in git**, copy if you want them |

Things you will not find in a clone because they are ignored on purpose: `CLAUDE.md`, `.claude/`,
`coordination/`, `models/jobs/`, the `*.npz` probability files of the ablation runs.

## 1. Hardware and drivers

| Device | What Windows should show (Device Manager, Ports) | If it does not |
|---|---|---|
| Myo armband dongle (Bluegiga **BLED112**, USB id `2458:0001`) | *Bluegiga Bluetooth Low Energy (COMx)*; on the development PC it is `COM3` | unknown device: install the Silicon Labs / Bluegiga BLED112 driver |
| Dobot Magician (USB cable, robot switched on) | *USB-Enhanced-SERIAL CH9102 (COMx)*; on the development PC it is `COM21` | unknown device or a different chip name: install the WCH CH343 / CH9102 serial driver |

You never type a port number: the dongle is found by its USB id and the Dobot by searching every port
(`BRIDGE_SERIAL = ""`). Plug both in, check that the two COM ports are listed:

```powershell
python -c "from serial.tools.list_ports import comports; [print(p.device, p.description) for p in comports()]"
```

(Run it after step 3, when `pyserial` is installed.)

## 2. Install the tools

1. **Python 3.14, 64-bit** from python.org, tick *Add python.exe to PATH*. This is the version the project was
   developed and tested on; 3.12/3.13 probably work but were not tried.
2. **Git for Windows**.
3. *(optional, for the neural net on the GPU)* an up-to-date **NVIDIA driver**. The CUDA toolkit itself is not
   needed, the torch wheel brings it.
4. About **3 GB** of free disk (the clone is 0.7 GB, the PySide6 wheels are large, torch with CUDA is about
   2-3 GB).

## 3. Get the project and install the packages

```powershell
git clone --branch robot-control-v4 https://github.com/Inszert/emg.git EMG
cd EMG\src
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1          # if scripts are blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The same branch is on the university GitLab (`gitlab` remote). **Do not use `main`**: it is frozen on an old
version that an article was written from and has no robot control.

`requirements.txt` only sets lower bounds, except for `scikit-learn>=1.3,<1.8`: the saved models were
pickled with 1.7.2 and a newer version warns or refuses. Everything runs **from the `src` folder**.

The path may contain accents (the project lives under `...\Počítač\EMG`), the app forces UTF-8 itself.

## 4. PyTorch (only for the neural-net models, which is what robot control uses by default)

`selection.json` selects a neural net (`ROB_CONTROL_V4-nn-gru` in git), so install torch unless you will only use
`--classifier ml`. The app never imports torch itself; the net runs in a separate worker process.

With an NVIDIA GPU:

```powershell
python -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # expect: 2.9.1+cu128 True
```

Whether that exact wheel exists for your Python version was last confirmed on the development PC
(3.14, GTX 1650); if pip cannot find it, take the newest `cu12x` build from the same index.

Without a GPU, install the ordinary build (`python -m pip install torch`). The live worker then runs on the CPU:
measured 2.9 ms per window against 1.8 ms on CUDA, both far below the 150 ms prediction interval. Only
*training* a net on the CPU needs `--device cpu`, because the trainer refuses to fall back silently.

## 5. First run, no hardware (simulation)

```powershell
python emg_dataset_tool.py --summary                    # 360 recordings, 5 people, no GUI
python robot_control\run_robot_control.py --list-models # the models in the zoo, the selected one is marked YES
python robot_control\run_robot_control.py --source manual
```

The last one opens the robot window with a simulated arm; the TEST GESTURE buttons run the gesture actions, no
armband and no robot needed. If this works, the software side is installed. Optional, a few minutes:

```powershell
$env:PYTHONPATH = "."
python tools\run_tests.py --fast                        # every offline test suite, one line each
```

## 6. The armband

1. Plug the dongle in. **Close every other program that may hold its port** (a second copy of the app, the
   EMG recorder, `legacy\test_myo.py`, a serial terminal). Only one process can open the COM port; the other gets
   `PermissionError(13, 'Access is denied.')`.
2. Put the band on the forearm and wake it (flex, or shake it). A band that was taken off stops advertising after
   a minute or two.
3. The recorder (`python emg_dataset_tool.py`) shows the live signal; robot control reads the armband itself
   (`--source myo`, the default in `robot_config.py`).
4. **A new wearer calibrates first.** The saved models need a per-wearer calibration; the calibrations of the five
   people in the data come with git. For anyone else press **CALIBRATE** in the robot window (V1: one 3 s take per gesture; V2: every gesture
   several times, default 3, then a fit of about 20 s) and SAVE. Details: [Calibration](../src/robot_control/README.md#calibration).
5. Put the band on the same way as the people in the dataset (the red band-orientation alert tells you when
   it sits mirrored or rotated).

## 7. The real robot (Dobot Magician)

Skip this if you only use the simulation. Dobot's DLL is **32-bit**, so the app talks to it through a small helper
process (`bridge32.py`) run by a second, 32-bit Python.

1. Install **Python 3.13 (32-bit)** (python.org, the *Windows installer (32-bit)*). It needs **no packages**.
   `py -0p` lists the installed interpreters and their paths. On the development PC it is
   `C:\Users\danie\AppData\Local\Programs\Python\Python313-32\python.exe`.
2. Get **Dobot's Python SDK folder**: the one that holds `DobotDllType.py` and `DobotDll.dll` next to the files
   it needs (`msvcp120.dll`, `msvcr120.dll`, `Qt5Core.dll`, `Qt5Network.dll`, `Qt5SerialPort.dll`). It is the `example_files` folder of Dobot's Python demo download, or copy it
   from the old PC (on the development PC it is `...\Počítač\example_files\example_files`). Put it anywhere,
   for example `C:\Dobot\example_files`.
3. **Edit two lines** in `src\robot_control\robot_config.py` (section 6), because the file in git contains the
   paths of the development PC:

   ```python
   BRIDGE_PYTHON32 = r"C:\Users\<you>\AppData\Local\Programs\Python\Python313-32\python.exe"
   DOBOT_SDK_DIR   = r"C:\Dobot\example_files"
   ```

   Leave `BRIDGE_SERIAL = ""` (finds the robot on whatever COM port it is on) and `END_EFFECTOR = "suction"`
   (this robot; `"gripper"` or `"none"` otherwise). Keep `BRIDGE_SPEED_PERCENT` low for the first tests.
4. Switch the robot on, connect the USB cable, **close DobotStudio / DobotLab / DobotLink** (they hold the
   robot's port: "port occupied").
5. First contact with the **32-bit** Python, step by step, it asks before anything moves and never goes above
   10 % speed:

   ```powershell
   & "C:\Users\<you>\AppData\Local\Programs\Python\Python313-32\python.exe" robot_control\robot_check.py
   ```

6. Start the app with a hand near the robot's power switch, first without the armband:

   ```powershell
   python robot_control\run_robot_control.py --source manual --target both
   ```

   Then with the armband: `python robot_control\run_robot_control.py`. Nothing moves the real arm until the
   **ACTIONS** button is on. The limits and what happens when a move is refused:
   [Limits and safety](../src/robot_control/README.md#limits-and-safety).

   Without the robot attached, nothing is lost: the target `auto` runs the simulation and uses the robot
   only when the helper really connected.

## 8. Models that are not in git

The selected model works straight from the clone. The large ML forests of the robot models are not in git
(GitHub's 100 MB limit; one of them is 1.1 GB). They are only used with `--classifier ml` or when you select them
under **MODELS**. Two ways to get them:

- **Copy** `src\models\zoo\ROB_CONTROL_V3-ml-*` and `ROB_CONTROL_V4-ml-*` from the old PC into the same
  place (each folder has a `model.joblib` and a `meta.json`).
- **Retrain** them. The recipe and the commands are in
  [Models](../src/robot_control/README.md#models); it is CPU work and takes a long time, and the Dano-only UP/DOWN
  caveats described there apply again.

The deployed EMG classifier `src\models\gesture_model.joblib` and the net `gesture_nn.pt` *are* in git.

## 9. When something does not work

| Symptom | Cause and fix |
|---|---|
| `could not open port 'COM3': PermissionError(13, 'Access is denied.')` | Another process holds the dongle, or an earlier run left the port locked. Close the other program; if nothing is running, unplug the dongle, wait a few seconds, plug it in again (or disable and enable it in Device Manager, or reboot) |
| `Myo dongle not found!` | Dongle not plugged in or no driver (Device Manager shows an unknown device). Run the COM-port check from step 1 |
| `Armband did not answer in 20 s -- it is probably asleep` | Wake the band (flex, shake) and keep wearing it |
| `port occupied` / robot "not found" | DobotStudio, DobotLab or DobotLink is open, or the cable / power / CH9102 driver is missing |
| `ConnectDobot failed ...` listing several ports | The 32-bit helper could not open any port: same causes; the message names every port it tried |
| `WARNING: this Python is 64-bit` from the helper | `BRIDGE_PYTHON32` points at a 64-bit `python.exe`; use the 32-bit one |
| `DobotDllType.py` not found | `DOBOT_SDK_DIR` is wrong, it must be the folder that contains that file |
| armband mode does not start, buttons only | The classifier could not start (no model, or this wearer has no calibration): read the message in the window; for a new wearer press CALIBRATE and SAVE |
| `InconsistentVersionWarning ... from version 1.7.2` | scikit-learn is too new: `python -m pip install "scikit-learn>=1.3,<1.8"` |
| `ModuleNotFoundError: No module named 'emg_dataset_tool'` from `tests\` | `$env:PYTHONPATH = "."` from `src` |
| NN panel says torch is missing | Step 4, or use `--classifier ml` |
| PowerShell blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or call `..\.venv\Scripts\python.exe` directly |

## 10. Checklist

- [ ] Python 3.14 (64-bit) and Git installed
- [ ] `git clone --branch robot-control-v4 ...` done, venv active, `pip install -r requirements.txt` finished
- [ ] torch installed (GPU `cu128` build, or the plain CPU build)
- [ ] `python emg_dataset_tool.py --summary` prints 360 recordings
- [ ] `python robot_control\run_robot_control.py --source manual` opens the simulation
- [ ] dongle and Dobot both listed in Device Manager under Ports
- [ ] armband: nothing else holds the port, band on and awake, wearer calibrated
- [ ] robot: 32-bit Python installed, `BRIDGE_PYTHON32` and `DOBOT_SDK_DIR` edited, DobotStudio closed,
      `robot_check.py` passed, hand near the power switch
