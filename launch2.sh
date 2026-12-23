#!/bin/bash
# Confirm and start step-1 searches (s2f/searches2/<name>): write the measured noise into the brief, confirm it with the
# person's name, save the plan, write the controller's job script (a small CPU job that requeues itself) and submit it.
# A search that already has a run r1 is left alone. Noise per search is read from s2f/baselines2/noise.tsv.
# usage: launch.sh <confirmed by> <search> [<search> ...]
set -euo pipefail
R=/grid/koo/home/yuewu/evo_search; E=$R/venv/bin/evoloop; BY=$1; shift
for A in "$@"; do
  D=$R/s2f/searches2/$A
  [ -d $D ] || { echo "no such search: $A"; exit 1; }
  [ -e $D/runs/r1 ] && { echo "already started, left alone: $A"; continue; }
  NOISE=$(awk -v a=$A '$1==a {print $2}' $R/s2f/baselines2/noise.tsv); [ -n "$NOISE" ] || { echo "no noise for $A"; exit 1; }
  $E brief $D --answer evaluation.noise=$NOISE > $D/brief_answers3.log 2>&1
  $E brief $D --confirm "$BY" --accept-defaults > $D/confirm.log 2>&1 || { tail -5 $D/confirm.log; exit 1; }
  $E plan $D > $D/plan_confirmed.txt 2>&1
  $E controller $D --name r1 --partition cpuq --qos cpu_fill --time 1-00:00:00 --python $R/venv/bin/python \
     --setup 'export PATH=/grid/koo/home/yuewu/.local/bin:$PATH' > /dev/null
  J=$(sbatch --parsable -J evo2_$A $D/run_controller_r1.sbatch)
  echo "$(date +%F_%T) $A controller $J noise $NOISE" | tee -a $R/launched2.log
done
