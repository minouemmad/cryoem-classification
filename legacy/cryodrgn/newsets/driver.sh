#!/usr/bin/env bash
set -u
NAME=$1; CSGPU=$2
S=/data/hCFTR/mae2183/cryoem-classification/scripts/cryodrgn/newsets; SC=/data/hCFTR/mae2183/cryoem-classification/scripts/cryodrgn
R=/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/$NAME; N=$R/nu_consensus; I=$R/inputs; T=$R/train_fullset_128_nuposes
PY=~/miniconda3/envs/cryodrgn/bin/python; CD=~/miniconda3/envs/cryodrgn/bin/cryodrgn; CSM=/opt/cryoem/cryosparc_master/bin/cryosparcm
LOCKS=$S/gpu_locks; mkdir -p $I $LOCKS
log() { echo "$(date '+%m-%d %H:%M') $*" >> $R/pipeline.log; }
jget() { python3 -c "import json;print(json.load(open('$1'))['$2'])"; }
P=$(jget $N/cryosparc_job.json project)
BOX=$(jget $N/prep.json box); APIX=$(jget $N/prep.json apix); APIX128=$(jget $N/prep.json apix_128)
log "start $NAME ($P, cryoSPARC GPU $CSGPU)"

(
  [ -s $I/ctf.pkl ] || $CD parse_ctf_csparc $N/${NAME}_particles.cs -D $BOX --Apix $APIX -o $I/ctf.pkl > $I/parse_ctf.log 2>&1
  [ -f $I/particles.128.done ] || { $CD downsample $N/${NAME}_particles.cs -D 128 -o $I/particles.128.mrcs > $I/downsample_128.log 2>&1 && touch $I/particles.128.done; }
) &
DS_PID=$!

status() { $CSM cli "api.jobs.get_status('$P','$1').value" 2>/dev/null | tail -n 1 | tr -d "'\""; }
run_cs() {   # job uid, gpu ("" = CPU job)
  local j=$1 g=$2 s
  s=$(status $j)
  if [ "$s" = building ]; then
    if [ -n "$g" ]; then $CSM cli "api.jobs.enqueue('$P','$j', hostname='hudson', gpus=[$g])" > /dev/null 2>&1
    else $CSM cli "api.jobs.enqueue('$P','$j', hostname='hudson')" > /dev/null 2>&1; fi
    log "enqueued $P $j"
  fi
  while true; do
    s=$(status $j)
    [ "$s" = completed ] && { log "$P $j completed"; return 0; }
    case "$s" in failed|killed) log "$P $j $s - stopping"; return 1;; esac
    sleep 120
  done
}
run_cs $(jget $N/cryosparc_job.json import_volume) "" || exit 1
run_cs $(jget $N/cryosparc_job.json import_particles) "" || exit 1
run_cs $(jget $N/cryosparc_job.json homo) $CSGPU || exit 1
run_cs $(jget $N/cryosparc_job.json backproject) $CSGPU || exit 1
run_cs $(jget $N/cryosparc_job.json nu) $CSGPU || exit 1

$PY $S/reorder_poses.py $NAME >> $R/pipeline.log 2>&1 || { log "pose reorder failed"; exit 1; }
$CD parse_pose_csparc $N/${NAME}_particles_NUposes.cs -D $BOX -o $N/poses.pkl > $N/parse_pose.log 2>&1 || { log "parse_pose failed"; exit 1; }
ln -sf $N/poses.pkl $I/poses.pkl
wait $DS_PID
[ -f $I/particles.128.done ] && [ -s $I/ctf.pkl ] || { log "cryoDRGN inputs failed (see $I/*.log)"; exit 1; }
log "inputs ready: $I"

GPU=""
while [ -z "$GPU" ]; do
  for g in 3 2 0 1; do
    mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$mem" -lt 40000 ] && mkdir $LOCKS/gpu$g 2>/dev/null; then GPU=$g; echo $NAME > $LOCKS/gpu$g/owner; break; fi
  done
  [ -z "$GPU" ] && sleep 600
done
trap 'rm -rf $LOCKS/gpu$GPU' EXIT
log "training on GPU $GPU -> $T"
if [ ! -f $T/weights.50.pkl ]; then
  CUDA_VISIBLE_DEVICES=$GPU $CD train_vae $I/particles.128.mrcs --poses $I/poses.pkl --ctf $I/ctf.pkl --zdim 10 --enc-dim 1024 \
    --enc-layers 3 --dec-dim 1024 --dec-layers 3 --no-amp -n 50 --lazy --num-workers 4 --batch-size 64 --checkpoint 5 \
    --log-interval 5000 --seed 44688 -o $T > $T.log 2>&1 || { log "training failed"; exit 1; }
fi
log "training done"

cd $SC
DEC=$R/recon_tree/decoded2000_nuposes_e50; mkdir -p $R/recon_tree
if [ ! -f $DEC/sample.json ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY candidate_groups.py decode --run $T --epoch 50 --samples 2000 --box 64 --native-apix $APIX128 \
    --device 0 -o $DEC > $DEC.log 2>&1 || { log "decode failed"; exit 1; }
fi
$PY $S/mask64.py $DEC $R/recon_tree/mask64.mrc >> $R/pipeline.log 2>&1 || { log "mask failed"; exit 1; }
CL=$(python3 -c "
import json; p = json.load(open('$N/prep.json'))
print(p['name'].split('_')[0], ' '.join(f'{c}={f}' for c, f in zip(p['class_counts'], p['class_files'])))")
X="--accept cv --cv-rule corrected --ks 2 3 4 5 6 7 8 --k-rule incremental"
for AX in pc1 latent; do
  [ $AX = pc1 ] && O=$R/recon_tree/tree_volume_pc1_incremental || O=$R/recon_tree/tree_latent_pc1_incremental
  log "tree ($AX axis) -> $O"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY recon_tree.py --decoded $DEC --mask64 $R/recon_tree/mask64.mrc --inputs $I \
    --particles-cs $N/${NAME}_particles.cs --class-set $CL $X --axis $AX -o $O > $O.log 2>&1 || { log "tree failed ($AX)"; continue; }
  log "tree done ($AX): $(tail -n 1 $O.log)"
done
log "all done"
