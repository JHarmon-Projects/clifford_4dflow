#!/bin/bash
# steerable clifford groups, all folds of F first, then G. skips runs that already finished
mkdir -p logs
for g in F; do
  for f in 0 1 2 3; do
    [ -f results/group${g}_fold${f}_seed0.csv ] && continue
    echo "[$(date +%H:%M:%S)] starting group $g fold $f" | tee -a logs/progress.txt
    python -u train.py --group $g --fold $f --seed 0 > logs/run_group${g}_fold$f.txt 2>&1
    if [ $? -eq 0 ]; then
      echo "[$(date +%H:%M:%S)] group $g fold $f done" | tee -a logs/progress.txt
    else
      echo "[$(date +%H:%M:%S)] group $g fold $f FAILED, see logs/run_group${g}_fold$f.txt" | tee -a logs/progress.txt
    fi
  done
done
