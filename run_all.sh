#!/bin/bash
# all 5 groups on fold 0 first, then the other folds, skips runs that already finished
mkdir -p logs
for f in 0 1 2 3; do
  for g in A B C D E; do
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
