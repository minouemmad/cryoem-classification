#!/bin/bash
# RPC on CryoBench Ribosembly, same settings as CFTR; the envelope comes from the consensus back-projection (no model fit).
# Usage: run.sh GPU CRYOBENCH/Ribosembly        -> $WORK (default ./ribosembly_work): data/, env/, pipe/Ribosembly/start_free{,_s1}/
HERE=$(dirname "$(readlink -f "$0")"); export WORK=${WORK:-$PWD/ribosembly_work}; export DATASETS=$WORK/datasets.tsv
source "$HERE/../../config/env.sh"; set -e
GPU=$1; SRC=$2; D=$WORK/data/Ribosembly; E=$WORK/env/Ribosembly; mkdir -p $WORK
[ -f $D/gt_labels.npy ] || $PY $HERE/prepare.py $SRC $D
[ -f $E/env64.npy ] || CUDA_VISIBLE_DEVICES=$GPU $PY $ROOT/pipeline/1_envelope/envelope.py $D/particles.128.mrcs $D/poses.pkl $D/ctf.pkl $E
echo "Ribosembly $D/particles.128.mrcs $D/poses.pkl $D/ctf.pkl $E/env64.npy $E/mask64.mrc 6.0 10" > $DATASETS
$ROOT/pipeline/run_model.sh $GPU Ribosembly start_free    - - MP_START=free
$ROOT/pipeline/run_model.sh $GPU Ribosembly start_free_s1 - - MP_START=free,MP_SEED=1
$PY $HERE/score.py $WORK
CUDA_VISIBLE_DEVICES=$GPU $PY $HERE/figure.py $WORK $SRC $WORK/ribosembly_k16.png
