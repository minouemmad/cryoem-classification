#!/bin/bash
source "$(dirname "$(readlink -f "$0")")/../../../config/env.sh"; H=$(dirname "$(readlink -f "$0")")
DS=$1; TAG=$2; STACK=$3; BOX=$4; MODE=$5; SETS=$6; D=$MAPS/$DS$TAG; mkdir -p $D
case $MODE in own) R=False; N=True;; recon) R=True; N=False;; both) R=True; N=True;; *) echo "MODE must be own, recon or both"; exit 1;; esac
CUDA_VISIBLE_DEVICES=$CS_GPU $PY $H/prep.py $DS $TAG $STACK $BOX $SETS > $D/prep.log 2>&1 || { tail -n 3 $D/prep.log; exit 1; }
NAMES=$(echo $SETS | awk '{for (i = 1; i <= NF; i += 2) printf "\"%s\", ", $i}')
CSG="'D': '$D/', 'PROJ': '$CS_PROJECT', 'WS': '$CS_WS', 'HOST': '$CS_HOST', 'GPU': $CS_GPU, 'NU_TEMPLATE': '$CS_NU_TEMPLATE'"
cs $H/chain.py "$CSG, 'SETS': [$NAMES], 'RECON': $R, 'CLSNU': $N, 'NUP': {'refine_defocus_refine': True, 'refine_ctf_global_refine': True},
  'NUPC': {'refine_defocus_refine': False, 'refine_ctf_global_refine': False, 'refine_res_init': 15.0}" >> $D/refine.log
sleep 120
while true; do s=$(cs $H/status.py "$CSG"); echo "$(date '+%m-%d %H:%M') $s" >> $D/refine.log; echo "$s" | grep -q -e running -e queued -e started -e launched || break; sleep 300; done
$PY $H/collect.py $D > $D/collect.log 2>&1 && echo "REFINED $DS$TAG $(date)" >> $D/refine.log
