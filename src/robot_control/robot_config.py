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
SOURCE = "myo"          # "myo"    = the real armband (close the EMG recorder first,
                        #            it holds the dongle's COM port)
                        # "replay" = play recordings from datasets/ in real time,
                        #            no armband needed (for testing everything)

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

# =============================================================================
# 3. WHEN A RECOGNISED GESTURE COUNTS
# =============================================================================
INTERVAL_MS = None          # how often the classifier runs. None = the EMG app's
                            # own setting (150 ms)
MIN_CONFIDENCE = 0.75       # below this the answer is treated as REST
STABLE_PREDICTIONS = 3      # same gesture this many answers in a row before it counts
CONFIRM_S = 0.3             # ...AND it must stay above MIN_CONFIDENCE for at least this long
                            # (seconds). Both rules apply: the longer one decides. At the
                            # default ~150 ms interval 3 answers take ~0.45 s, so set
                            # STABLE_PREDICTIONS = 1 if you want exactly CONFIRM_S.
PREDICTION_TIMEOUT_S = 2.0  # no fresh answer for this long -> REST (robot holds)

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
    "WAVE_LEFT":  {"base_deg": +15},
    "WAVE_RIGHT": {"base_deg": -15},
    "THUMB_UP":   {"z_mm": +20},
    "FIST":       {"z_mm": -20},
    "OPEN":       {"grip": "toggle"},
}

COOLDOWN_S = 0.8        # minimum wait after ANY action before the next one
SAME_GESTURE_WAIT_S = 2.0   # the SAME gesture may count again only this long (seconds) after
                        # it last counted, even if you went through REST in between.
                        # A different gesture is only held back by COOLDOWN_S.
REPEAT_S = 1.2          # gesture HELD: repeat its step every this many seconds.
                        # None = once per gesture (change gesture / REST to fire again)

START_POSE = {"base_deg": 0.0, "reach_mm": 230.0, "z_mm": 60.0}

# Hard limits for the target pose (used by the picture AND sent to the robot).
# Kept narrow on purpose: base +-40 deg with reach <= 260 mm keeps |y| <= 167 mm.
LIMITS = {"base_deg": (-40.0, 40.0),
          "reach_mm": (200.0, 260.0),
          "z_mm":     (20.0, 130.0)}

# =============================================================================
# 5. WHAT IS MOVED
# =============================================================================
TARGET = "both"   # "simulation" = the arm picture in the window only
                        # "real"       = the real Magician (via the 32-bit helper)
                        # "both"       = picture AND robot

# None = actions ON at start for "simulation", OFF for "real"/"both" (you press
# the ACTIONS button once you are ready, hand near the power switch).
ACTIONS_ENABLED_AT_START = None

SIM_SPEED = {"base_deg_s": 70.0, "mm_s": 90.0}      # how fast the picture moves

# =============================================================================
# 6. THE REAL ROBOT  (second Python, 32-bit, because Dobot's DLL is 32-bit)
# =============================================================================
BRIDGE_HOST = "127.0.0.1"
BRIDGE_PORT = 9760
BRIDGE_AUTOSTART = True         # start robot_control\bridge32.py for you
BRIDGE_PYTHON32 = r""           # full path to the 32-bit python.exe (or the one in
                                # a 32-bit venv), e.g.
                                # r"C:\Users\danie\robot\.venv32\Scripts\python.exe"
DOBOT_SDK_DIR = r""             # folder with DobotDllType.py + DobotDll.dll + Qt DLLs
BRIDGE_SPEED_PERCENT = 10       # robot speed ratio 1-100. Start LOW.
BRIDGE_HOME_AT_START = False    # True = the arm homes (moves!) when the helper starts
GRIPPER_ON_MEANS_CLOSED = True  # not verified on hardware: if the gripper does the
                                # opposite of the picture, flip this

# =============================================================================
# 7. THE WINDOW
# =============================================================================
SHOW_SIMULATION = True      # draw the arm (top view + side view)
HISTORY_LENGTH = 200        # rows kept in the gesture history table
STRIP_LENGTH = 90           # answers shown in the colour strip
