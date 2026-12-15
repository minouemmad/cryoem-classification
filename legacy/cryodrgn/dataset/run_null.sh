#!/usr/bin/env bash
set -u
NAME=$1; shift; source "$(dirname "$(readlink -f "$0")")/lib.sh"
R=$RES/$NAME; O=$R/sim_homog; I=$O/inputs; mkdir -p $O; LOG=$O/pipeline.log; TAG=null
APIX128=$(jget $R/nu_consensus/prep.json apix_128)
gpu_lock ${NAME}_null; log "GPU $GPU"
if ! grep -q "sim stack done" $O/make_sim_stack.log 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=$GPU $PY $SC/dataset/make_sim_stack.py $NAME > $O/make_sim_stack.log 2>&1 || { log "sim failed"; exit 1; }
fi
log "$(grep 'round trip' $O/make_sim_stack.log)"
T=$O/train_sim_z10
if [ ! -f $T/weights.50.pkl ]; then
  log "training -> $T"
  CUDA_VISIBLE_DEVICES=$GPU $CD train_vae $I/particles.128.mrcs --poses $I/poses.pkl --ctf $I/ctf.pkl --zdim 10 --enc-dim 1024 \
    --enc-layers 3 --dec-dim 1024 --dec-layers 3 --no-amp -n 50 --lazy --num-workers 4 --batch-size 64 --checkpoint 5 \
    --log-interval 5000 --seed 44688 -o $T > $T.log 2>&1 || { log "training failed"; exit 1; }
fi
log "training done"
DEC=$O/decoded2000_sim_e50
[ -f $DEC/sample.json ] || CUDA_VISIBLE_DEVICES=$GPU $PY $SC/decode.py --run $T --epoch 50 --samples 2000 --box 64 --native-apix $APIX128 \
  --device 0 -o $DEC > $DEC.log 2>&1 || { log "decode failed"; exit 1; }
tree() {   # OUT AXIS KRULE [extra]
  local OT=$O/$1; shift; local AX=$1 KR=$2; shift 2
  log "tree $AX $KR $* -> $OT"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY $SC/recon_tree.py --decoded $DEC --mask64 $R/recon_tree/mask64.mrc --inputs $I \
    --particles-cs $R/nu_consensus/${NAME}_particles.cs --class-set $(class_set $NAME) --accept cv --cv-rule corrected \
    --ks 2 3 4 5 6 7 8 --k-rule $KR --axis $AX "$@" -o $OT > $OT.log 2>&1 && log "tree done: $(tail -n 1 $OT.log)" || log "tree failed ($OT)"
}
tree tree_volume_pc1_incremental pc1 incremental
tree tree_latent_pc1_incremental latent incremental
while [ $# -ge 2 ]; do tree tree_volume_pc1_bestK_band$1-$2A pc1 best --cv-band $1 $2; shift 2; done
log "null done"
