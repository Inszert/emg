"""
robot_config.py  --  THE ONE FILE YOU EDIT for gesture -> robot control.

Run (from the src folder):
        python robot_control\\run_robot_control.py
Handy:
        python robot_control\\run_robot_control.py --list-models
        python robot_control\\run_robot_control.py --source replay     # no armband
        python robot_control\\run_robot_control.py --classifier nn --target both

Command-line flags override SOURCE / CLASSIFIER / TARGET below for one run.

The signal path is the SAME code the EMG recorder uses (emg_app): the same
armband driver, the same saved settings (datasets/app_settings.json), the same
calibration of the wearer, the same filtering / resampling / features, the same
models. Nothing about the signal is re-implemented here.
"""

# =============================================================================
# 1. WHERE THE SIGNAL COMES FROM
# =============================================================================
SOURCE = "myo"             # DEFAULT: look for the armband; the TEST GESTURE buttons always
                        # work too, and if the classifier cannot start the app falls back
                        # to buttons only (see run_robot_control.py).
                        # "myo"    = the real armband (close the EMG recorder first,
                        #            it holds the dongle's COM port)
                        # "replay" = play recordings from datasets/ in real time,
                        #            no armband needed (for testing everything)
                        # "manual" = no armband, no classifier: you drive the robot
                        #            with the TEST GESTURE buttons in the window
                        #            (use this first with the real robot)

MYO_PORT = None         # None = auto-detect the dongle, like the recorder. Or "COM3".

PERSON_ID = None        # whose calibration.json to use. None = the wearer saved in
                        # the EMG app's settings (config.PERSON_ID, "Dano").

# only for SOURCE = "replay":
REPLAY_PERSON = "Dano"
REPLAY_SESSION = "session_01"
REPLAY_SEQUENCE = ["REST", "WAVE_LEFT", "WAVE_RIGHT", "THUMB_UP", "FIST",
                   "OPEN", "REST"]          # played over and over

# =============================================================================
# 2. WHICH CLASSIFIER DECIDES THE GESTURE
# =============================================================================
CLASSIFIER = "nn"       # "ml" = scikit-learn models (no torch needed)
                        # "nn" = neural net (needs torch; starts its worker process)

# Which exact model(s). Three ways to say it, for each family:
#   "app"                      -> exactly what the EMG app uses right now
#                                 (its MODEL SELECTION from app_settings.json:
#                                 one model, or a soft vote of several)
#   ["ml-rf-500", "ml-et-500"] -> these zoo models, soft-voted if more than one
#                                 (python robot_control\run_robot_control.py --list-models)
#   "models/gesture_model.joblib" -> exactly this one file (path from src/)
ML_MODELS = "app"
NN_MODELS = "app"

# The MODELS button in the window lets you tick models (several of one family =
# soft vote), apply them live and "save as default" into robot_control\selection.json.
# True  = that saved choice wins over CLASSIFIER / ML_MODELS / NN_MODELS above.
# False = ignore it, use the lines above (a --classifier flag also ignores it).
USE_SAVED_SELECTION = True

# CALIBRATE button (real armband only): REST, then one capture per gesture,
# exactly like the recorder's CALIBRATE sweep. Saves datasets/<person>/
# calibration.json (the old one stays in calibration_log.jsonl) and the
# classifier switches to it at once. Do it each time the band is put on.
CALIBRATION_GESTURES = None  # None = the recorder's list (all gestures except REST),
                             # or e.g. ["FIST", "OPEN", "WAVE_LEFT"]
CALIBRATE_AT_START = False   # True = begin the sweep as soon as the band is live
CALIBRATION_V3 = False       # True = offer calibration V3 (templates per gesture + a MOVE AT REST check)
                             # in the CALIBRATE window. Also a tick box in SETTINGS and CALIBRATE. It
                             # only helps a model trained with the "v3" feature family (not trained yet).

# =============================================================================
# 3. WHEN A RECOGNISED GESTURE COUNTS
# =============================================================================
INTERVAL_MS = None          # how often the classifier runs. None = the EMG app's
                            # own setting (150 ms)
# DECODER: how the classifier's per-window probabilities become "the gesture now".
#   "hmm"    (default, 2026-12-04) sticky HMM filter (engine.StickyDecoder) over the RAW
#            per-window probabilities, then the gate below. Median onset->answer latency
#            0.9 s instead of 1.6 s, and ~25x less time showing a wrong gesture on the way
#            in (tools/live_sim*.py, doc/ROBOT_CONTROL_V3_REPORT.html).
#   "legacy" the old chain: the classifier's own moving average of 5 answers, then the gate.
DECODER = "hmm"
HMM_STAY = 0.95             # a gesture continues (per answer)
HMM_TO_REST = 0.25          # ...falls back to REST (cheap: the robot stops repeating promptly)
HMM_SWITCH = 0.01           # ...jumps straight to ANOTHER gesture (expensive: no phantoms)
HMM_REST_STAY = 0.93        # REST continues
# Gate numbers below are the "balanced" profile measured with the HMM. The posterior is
# sharper than an average of 5 answers, so 0.5 here means more than 0.5 did before.
# (legacy decoder: use MIN_CONFIDENCE 0.65, STABLE_PREDICTIONS 3, CONFIRM_S 0.3)
# "fast" profile: STABLE_PREDICTIONS = 1, CONFIRM_S = 0.0  (~0.2 s quicker, still no wrong fires
#  on the held-out test, but the least tolerant of a noisy band).
MIN_CONFIDENCE = 0.7        # below this the answer is treated as REST
STABLE_PREDICTIONS = 4      # same gesture this many answers in a row before it counts
CONFIRM_S = 0.2            # ...AND it must stay above MIN_CONFIDENCE for at least this long
                            # (seconds). Both rules apply: the longer one decides.
PREDICTION_TIMEOUT_S = 2.0  # no fresh answer for this long -> REST (robot holds)

# UNSURE (switch: UNSURE button / SETTINGS; default OFF = behaviour exactly as before). A layer over
# the model's probabilities, no retraining: besides "confidence below MIN_CONFIDENCE" the answer is
# UNSURE when the two best gestures are close (top1 - top2 < UNSURE_MIN_MARGIN) or the whole
# distribution is smeared (normalised entropy > UNSURE_MAX_ENTROPY, 0 = certain, 1 = uniform).
# UNSURE does nothing (like REST for the gate; smooth mode stops after SMOOTH_GAP_S) but is shown as
# its own state. Defaults measured on recorded windows of V4W2 / V6V3IN (in-sample, per window):
# about 12 % of windows flagged, ~60 % of the wrong answers among them.
UNSURE_ENABLED = False
UNSURE_MIN_MARGIN = 0.30
UNSURE_MAX_ENTROPY = 0.50

# =============================================================================
# 4. WHAT EACH GESTURE DOES
# =============================================================================
# An action is a STEP. Keys (all optional):
#   "base_deg": turn the base by this many degrees (+ = left)
#   "reach_mm": move out (+) / in (-) by this many mm
#   "z_mm":     move up (+) / down (-) by this many mm
#   "grip":     "toggle" | "open" | "close"
#   "home":     True = go back to START_POSE
GESTURE_ACTIONS = {
    "REST":       {},
    # base turn (+ = left)
    "WAVE_LEFT":  {"base_deg": +15},      # left
    "WAVE_RIGHT": {"base_deg": -15},      # right
    # height
    "UP":         {"z_mm": +20},          # up
    "DOWN":       {"z_mm": -20},          # down
    # reach (changed 2026-12-04: FIST = forward, THUMB_UP = back)
    "FIST":       {"reach_mm": +20},      # forward
    "THUMB_UP":   {"reach_mm": -20},      # back
    # gripper
    "OPEN":       {"grip": "toggle"},     # open / close
}
# Gestures that only the TEST GESTURE buttons may run. The classifier / net has not been
# trained on them yet, and even if it ever answered one, it would NOT move the robot.
# When they are trained (record on >= 2 people, calibrate, RETRAIN - CLAUDE.md section 7a),
# take them out of this tuple and the armband controls them too.
BUTTON_ONLY = ()

COOLDOWN_S = 0.0        # minimum wait after ANY action before the next one
SAME_GESTURE_WAIT_S = 1.3   # the SAME gesture may count again only this long (seconds) after
                        # it last counted, even if you went through REST in between.
                        # A different gesture is only held back by COOLDOWN_S.
REPEAT_S = 1.2          # gesture HELD: repeat its step every this many seconds.
                        # None = once per gesture (change gesture / REST to fire again)

START_POSE = {"base_deg": 0.0, "reach_mm": 230.0, "z_mm": 40.0}   # picture only; the
                                    # real arm starts from where it really is (SYNC_FROM_ROBOT)

# Hard limits for the target pose (used by the picture AND for the real arm).
# z is the Dobot's own z in mm: your board / table is at about z = -60, so -50 keeps
# the suction cup ~10 mm above it (changed from -20 on 2026-12-02: the arm can go lower). The arm must START inside these limits (see
# SYNC_FROM_ROBOT) - otherwise actions stay locked and the window says why.
# base +-35 deg with reach <= 280 mm keeps |y| <= 161 mm.
# Widened 2026-12-02 to the real range, then pulled in by ONE move step on every side for
# safety (so one more gesture past the edge can never reach the true limit):
#   hard range (verified on the robot)   base +-135 deg, reach 150..310 mm, z -100..160 mm
#   one step                             base 15 deg (WAVE), reach 20 mm (FIST / THUMB_UP),
#                                        z 20 mm (UP / DOWN)
# The real boundary of the reachable space is JOINT_LIMITS (ArmModel.joint_problems); this
# box only has to lie inside it. (Reach tops out near 305 mm: powered tests alarmed at 316-330.)
LIMITS = {"base_deg": (-120.0, 120.0),
          "reach_mm": (170.0, 290.0),
          "z_mm":     (-80.0, 140.0)}

# =============================================================================
# 5. WHAT IS MOVED
# =============================================================================
TARGET = "auto"   # "auto"       = DEFAULT: the arm picture ALWAYS runs (gestures move it);
                        #                the real Magician is driven only while it is connected
                        #                (tried at start and again every AUTO_RECONNECT_S seconds).
                        #                Nothing the picture did while the robot was away is ever
                        #                sent to it: on connect the picture adopts the REAL pose,
                        #                and the robot still moves only after you press ACTIONS.
                        # "simulation" = the arm picture in the window only
                        # "real"       = the real Magician (via the 32-bit helper)
                        # "both"       = picture AND robot

# None = actions ON at start for "simulation", OFF for "real"/"both" (you press
# the ACTIONS button once you are ready, hand near the power switch).
ACTIONS_ENABLED_AT_START = None

SIM_SPEED = {"base_deg_s": 70.0, "mm_s": 90.0}      # how fast the picture moves

# SMOOTH MODE (switch: SMOOTH button in the window). OFF = the arm moves in STEPS (one step
# per gesture, repeated every REPEAT_S). ON = while a gesture is HELD the target moves
# continuously at SMOOTH_SPEED, changes direction WITHOUT stopping when another gesture follows,
# and stops when the gestures end (or the TEST button is released). Gripper / suction / HOME still happen once per gesture.
SMOOTH_MODE = False
# What the SMOOTH button changes: the "WHEN A GESTURE COUNTS" numbers below are the STEP mode's
# (the values above). Switching SMOOTH on swaps these in so the arm really does not pause
# between gestures; switching it off brings the step values back. Both sets can be edited in
# SETTINGS (APPLY + SAVE remembers them per mode); DEFAULTS puts back what is written here.
#   - the arm stops only when the answer is REST or the model is not sure (confidence below
#     MIN_CONFIDENCE) for longer than SMOOTH_GAP_S; a direct change to another gesture does
#     not stop it,
#   - no cooldown and no repeat timer (a held gesture moves continuously, it is never "fired"),
#   - a faster start: fewer answers in a row and a shorter hold are needed.
# SAME_GESTURE_WAIT_S only still matters for gripper / suction (they fire once per gesture);
# 0.5 s keeps one flicker from toggling the gripper twice.
SMOOTH_PROFILE = {
    "MIN_CONFIDENCE": 0.6,
    "STABLE_PREDICTIONS": 3,
    "CONFIRM_S": 0.1,
    "COOLDOWN_S": 0.0,
    "SAME_GESTURE_WAIT_S": 0.5,
    "REPEAT_S": 0.0,            # 0 = once (not used for the moving gestures in smooth mode)
    "SMOOTH_GAP_S": 0.5,
}
SMOOTH_SPEED = {"base_deg_s": 25.0, "mm_s": 35.0}   # how fast the TARGET moves while held
SMOOTH_MAX_LEAD_MM = 30.0       # real robot: the target never runs further than this ahead of
                                # the arm's real position (so it stops soon after you let go)
SMOOTH_GAP_S = 0.4              # a gesture followed by another one (even through a brief REST from
                                # the decoder) is ONE continuous movement: the robot is stopped only
                                # when nothing took over within this many seconds. A direct switch
                                # A -> B never stops it. 0 = stop at the first REST.

# =============================================================================
# 6. THE REAL ROBOT  (second Python, 32-bit, because Dobot's DLL is 32-bit)
# =============================================================================
AUTO_RECONNECT_S = 20          # TARGET "auto": retry the robot this often while it is not connected
BRIDGE_HOST = "127.0.0.1"
BRIDGE_PORT = 9760
BRIDGE_AUTOSTART = True         # start robot_control\bridge32.py for you
BRIDGE_PYTHON32 = r"C:\Users\danie\AppData\Local\Programs\Python\Python313-32\python.exe"         # full path to a 32-bit python.exe. Needs NO packages.
                                # The .venv inside example_files was made on another PC
                                # (C:\Users\Student\...) and probably does not work here:
                                # install "Python 3.13 (32-bit)" from python.org and use
                                # e.g. r"C:\Users\danie\AppData\Local\Programs\Python\Python313-32\python.exe"
                                # (find it with:  py -0p )
DOBOT_SDK_DIR = r"C:\Users\danie\OneDrive\Počítač\example_files\example_files"
                                # folder with DobotDllType.py + DobotDll.dll + Qt DLLs
BRIDGE_SERIAL = ""                   # "" = find the Dobot on whatever COM port it is on (recommended).
                                     # Or "COM5" to try that port FIRST (the others are still tried).
BRIDGE_SPEED_PERCENT = 50       # robot speed ratio 1-100. 50 = medium-fast (every hardware test so
                                # far ran at 10-40): on a new set-up lower it, hand at the power switch.
BRIDGE_HOME_AT_START = False    # True = the arm homes (moves!) when the helper starts.
                                # Otherwise use the HOME ROBOT button when the arm is clear.
END_EFFECTOR = "suction"        # "suction" (your robot) | "gripper" | "none".
                                # The OPEN gesture "grip" action = pump on / off.
GRIP_MIN_INTERVAL_S = 5.0       # at least this long between two gripper / suction-cup
                                # switches (a request inside the pause is refused, not queued)
GRIPPER_ON_MEANS_CLOSED = True  # True: "closed" = pump ON / gripper closed. Flip if the
                                # real tool does the opposite of the picture.
SYNC_FROM_ROBOT = True          # start from the robot's REAL pose (never jump to
                                # START_POSE). Actions stay locked if that pose is
                                # outside LIMITS.
# Last line of defence, inside the 32-bit helper: every target is clamped into this
# (x, y, z, r; mm / degrees), whatever the window asks for.
# Joint limits of the Magician (degrees, as the robot reports them: J2 from vertical,
# J3 the forearm below horizontal). Published specification; the SDK cannot be asked.
# A move whose target needs a joint outside these is refused, like LIMITS above.
# Measured on the real arm (robot_corners.py, 2026-12-02): every corner of LIMITS with
# z <= 40 and every corner at reach 280 was reached to 0.0 mm; every target that needs
# J2 < 0 (reach 180, z >= 100) stopped the arm with an alarm at J2 = -5 deg. So the
# reachable height depends on the reach (ArmModel.z_max) - LIMITS is only the outer box.
# Hand-guided on 2026-12-02 (robot_record_limits.py): J1 -136..+102, J2 -8.8..38, J3 -20..74 at the
# mechanical stops; POWERED moves alarmed at J2 = -5, so J2 min is -4. The upper ends of J2/J3 were
# not explored by hand, J3 min -10 is the powered range actually driven (-6.8) with margin.
# Powered tests at 40 % (2026-12-02) found a 4th limit: the arms may not fold/stretch too far
# against each other - alarms at J3 - J2 = -46 .. -55, none up to -40.2. And J3 stalls at 89.5.
# "j3_minus_j2": (lowest allowed J3 - J2, highest) in degrees.
JOINT_LIMITS = {"j1": (-135.0, 135.0), "j2": (-4.0, 85.0), "j3": (-10.0, 88.0),
                "j3_minus_j2": (-43.0, 90.0)}
BRIDGE_LIMITS = {"x": (-345.0, 345.0), "y": (-345.0, 345.0),
                 "z": (-105.0, 165.0), "r": (-90.0, 90.0)}

# =============================================================================
# 7. THE WINDOW
# =============================================================================
SHOW_SIMULATION = True      # draw the arm (top view + side view)
HISTORY_LENGTH = 200        # rows kept in the gesture history table
STRIP_LENGTH = 90           # answers shown in the colour strip
