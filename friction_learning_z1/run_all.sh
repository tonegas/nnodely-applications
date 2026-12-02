#!/bin/bash
# Full study, end to end: datasets, tuning, every sweep, then cost, parameter
# recovery and figures. Progress in runs/pipeline.log; finished runs and
# Optuna trials are kept on a restart. Adjust --workers / --cores to the machine.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
export KERAS_BACKEND=jax
log() { echo "[$(date '+%F %H:%M')] $*" | tee -a runs/pipeline.log; }
mkdir -p runs
log "datasets";  $PY datagen/generate.py >> runs/pipeline.log 2>&1
log "tuning (Optuna, 24 trials per model)"
$PY hpo.py --trials 24 --workers 16 --cores 8 >> runs/pipeline.log 2>&1
for s in main ablation sensitivity sensitivity2 fractions stress node; do
  log "sweep $s"; $PY sweep.py $s --cores 16 >> runs/pipeline.log 2>&1
done
log "analysis: cost (run it on an idle machine), recovery, figures"
$PY cost.py >> runs/pipeline.log 2>&1
$PY recovery.py >> runs/pipeline.log 2>&1
$PY summarize.py >> runs/pipeline.log 2>&1
$PY paper/plot_paper.py >> runs/pipeline.log 2>&1
log "all done"
