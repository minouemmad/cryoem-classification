#!/usr/bin/env bash
set -u
NAME=$1; S=/data/hCFTR/mae2183/cryoem-classification/scripts/cryodrgn/newsets; SC=$S/..
R=/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/$NAME; LOCKS=$S/gpu_locks
log() { echo "$(date '+%m-%d %H:%M') $*" >> $R/pipeline.log; }
until grep -q "all done" $R/pipeline.log; do sleep 600; done
GPU=""
while [ -z "$GPU" ]; do
  for g in 3 2 0 1; do
    mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$mem" -lt 40000 ] && mkdir $LOCKS/gpu$g 2>/dev/null; then GPU=$g; echo ${NAME}_bestK > $LOCKS/gpu$g/owner; break; fi
  done
  [ -z "$GPU" ] && sleep 600
done
trap 'rm -rf $LOCKS/gpu$GPU' EXIT
CL=$(python3 -c "
import json; p = json.load(open('$R/nu_consensus/prep.json'))
print(p['name'].split('_')[0], ' '.join(f'{c}={f}' for c, f in zip(p['class_counts'], p['class_files'])))")
O=$R/recon_tree/tree_volume_pc1_bestK; cd $SC
log "tree (pc1, best K) -> $O"
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 ~/miniconda3/envs/cryodrgn/bin/python recon_tree.py --decoded $R/recon_tree/decoded2000_nuposes_e50 \
  --mask64 $R/recon_tree/mask64.mrc --inputs $R/inputs --particles-cs $R/nu_consensus/${NAME}_particles.cs --class-set $CL \
  --accept cv --cv-rule corrected --ks 2 3 4 5 6 7 8 --k-rule best --axis pc1 -o $O > $O.log 2>&1 && log "tree done (pc1, best K): $(tail -n 1 $O.log)" || log "tree failed (pc1, best K)"
