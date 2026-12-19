#!/bin/bash
# runs every line of a jobs file one after another, then makes the summary tables and figures.
#   bash run_all.sh              (uses jobs.txt)
#   bash run_all.sh myjobs.txt
# each line is a set of train.py options. lines without --fold run all 4 folds.
# to keep it running after you close the terminal:
#   mkdir -p logs
#   nohup bash run_all.sh > logs/run_all.txt 2>&1 &

jobfile=${1:-jobs.txt}
mkdir -p logs results checkpoints figures

while read -r line; do
  # skip blank lines and comments
  if [ -z "$line" ]; then continue; fi
  if [ "${line:0:1}" = "#" ]; then continue; fi

  if echo "$line" | grep -q -- "--fold"; then
    folds="given"
  else
    folds="0 1 2 3"
  fi

  for f in $folds; do
    if [ "$f" = "given" ]; then
      a="$line"
    else
      a="$line --fold $f"
    fi

    # log file name like run_group_F_noaug_fold_0.txt (slashes in folder names become _ too)
    name=$(echo $a | tr -d '-' | tr ' /' '__')

    echo "[$(date +%H:%M:%S)] starting $a" >> logs/progress.txt
    python -u train.py $a > logs/run_$name.txt 2>&1 < /dev/null
    if [ $? -eq 0 ]; then
      echo "[$(date +%H:%M:%S)] done $a" >> logs/progress.txt
    else
      echo "[$(date +%H:%M:%S)] FAILED $a, see logs/run_$name.txt" >> logs/progress.txt
    fi
  done
done < $jobfile

python summarize.py > results/summary.txt 2>&1
echo "all done, tables in results/summary.txt and figures in figures/"
