#!/usr/bin/env bash
# Runs the whole analysis. Inputs and outputs: see src/config.py. QUICK=1 is a short test run with fewer draws.
set -euo pipefail
cd "$(dirname "$0")/src"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
NULL_REPS=100
if [ "${QUICK:-0}" = 1 ]; then export NITER=30000 NSIM=100; NULL_REPS=5; fi
python eda.py area
pids=()
for spec in 1.0:f100:1 1.1:f110:0 1.2:f120:0 1.32:f132:0; do   # recovery factor : label : profile likelihood
  IFS=: read -r f tag prof <<< "$spec"
  ( export ANAM_F=$f TAG=$tag PROFILE=$prof
    python fit.py && python mcmc.py && python simulate.py ) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
export ANAM_F=1.0 TAG=f100
python summarize.py
python soil_groups.py
python export_rasters.py
python null_test.py "$NULL_REPS"
