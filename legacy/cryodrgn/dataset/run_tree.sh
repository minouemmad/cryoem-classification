#!/usr/bin/env bash
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"
NAME=$1; AX=${2:-pc1}; KR=${3:-best}; LOG=$RES/$NAME/pipeline.log
until grep -q "all done" $LOG; do sleep 600; done
gpu_lock ${NAME}_${AX}_$KR
run_tree $NAME $AX $KR
