#!/bin/bash
# Selection-bias checks for a class set (EVALUATION).  Any per-particle classification at this noise level makes its class maps differ partly because particles
# are chosen on their own noise.  Two checks, both one assignment step from the given labels (class_em.py, PU_IT=1):
#   hold     (PU_HOLD=1)      score with a random half of the Fourier pixels, back-project the OTHER half -> holdout_class*_half*.mrc are free of that bias
#   nullseed (PU_NULLSEED=1)  class maps from the real images, then the stack is replaced by a homogeneous simulation with the same poses / CTF / noise and sorted
#                             against those maps: any class contrast in the result is selection bias alone
# Usage: run.sh GPU DS NAME LABELS.npy hold|nullseed [EVAL_LABELS.npy]      -> $WORK/bias/<DS>_<NAME>_<mode>/ ; then eval.py DS
source "$(dirname "$0")/../../../config/env.sh"; H=$(dirname "$(readlink -f "$0")"); GPU=$1; DS=$2; NAME=$3; LAB=$4; MODE=$5
read -r _ STACK POSES CTF ENV _ < <(awk -v d=$DS '$1 == d' $DATASETS)
export PU_OUT=$WORK/bias/${DS}_${NAME}_$MODE PU_STACK=$STACK PU_POSES=$POSES PU_CTF=$CTF PU_ENV64=$ENV PU_INIT=$LAB PU_IT=1 PU_EVAL=$6 PU_LIB=$ROOT/lib CUDA_VISIBLE_DEVICES=$GPU
[ $MODE = hold ] && export PU_HOLD=1; [ $MODE = nullseed ] && export PU_NULLSEED=1
mkdir -p $PU_OUT; $PY $H/class_em.py > $PU_OUT/log.txt 2>&1; tail -n 2 $PU_OUT/log.txt
