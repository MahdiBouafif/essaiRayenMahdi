#!/usr/bin/env bash
set -euo pipefail
PY=${PYTHON:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}

$PY baselines.py
$PY train.py --weak --neural --name final
$PY train.py --weak --neural --transcription-blind --no-submission --name blind
$PY analysis/build_corpus.py --emotion model --model artifacts/final.joblib \
    --oof artifacts/final_combined_oof.npy --blind-oof artifacts/blind_combined_oof.npy
$PY analysis/robustness.py
$PY analysis/run_analysis.py
$PY analysis/explain.py --model artifacts/final_student.joblib
$PY analysis/make_figures.py
$PY analysis/write_results_tex.py
