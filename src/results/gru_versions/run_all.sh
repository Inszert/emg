cd "C:/Users/danie/OneDrive/Počítač/EMG/src"
export PYTHONUTF8=1
export PYTHONPATH=robot_control
# wait for the running V4W training (GPU) to finish
while [ ! -f models/zoo/ROB_CONTROL_V4W-nn-gru/model.json ]; do sleep 20; done
sleep 15
for seed in 0 1; do
  for v in zoo sv v1 v2 v3 v4 v4w; do
    if [ -f results/gru_versions/zoo/CMP_$(echo $v | tr a-z A-Z)_s$seed-nn-gru/model.json ]; then continue; fi
    echo "$(date +%H:%M:%S) train $v seed $seed"
    python tools/gru_versions_train.py $v $seed > results/gru_versions/logs/stdout_${v}_s$seed.txt 2>&1 || echo "FAILED $v $seed"
  done
done
echo "$(date +%H:%M:%S) eval"
python tools/gru_versions_eval.py --seeds 0 1 > results/gru_versions/logs/eval_stdout.txt 2>&1
echo "$(date +%H:%M:%S) ALL DONE"
