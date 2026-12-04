cd "C:/Users/danie/OneDrive/Počítač/EMG/src"
export PYTHONUTF8=1
python training/train_rob_control.py --ml-only --transitions --window 0.7 --prefix ROB_CONTROL_V4 --multi-calib 12 --stream-repeats 2 --no-cv > results/rob_v4_ml.log 2>&1
python training/train_rob_control.py --nn-only --transitions --prefix ROB_CONTROL_V4 --multi-calib 12 --stream-repeats 2 > results/rob_v4_nn.log 2>&1
