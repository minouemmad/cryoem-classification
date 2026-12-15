#!/usr/bin/env bash
set -u
GPU=${1:-2}; NAME=${2:-J4001raw}; BOX=160; APIX=1.66
B=/data/hCFTR/mae2183/cryoem-classification; D=$B/data/$NAME; R=$B/results_cryodrgn/$NAME; N=$R/nu_consensus; I=$R/inputs; J=$N/cryosparc_job.json; LOG=$R/consensus.log
PY=$HOME/miniconda3/envs/cryodrgn/bin/python; CRYODRGN=$HOME/miniconda3/envs/cryodrgn/bin/cryodrgn; CSM=/opt/cryoem/cryosparc_master/bin/cryosparcm; H=$(dirname "$(readlink -f "$0")"); cd /   # cryosparcm breaks if run next to our registry.py
log() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
jget() { $PY -c "import json; print(json.load(open('$J'))['$1'])"; }
status() { $CSM cli "api.jobs.get_status('$P','$1').value" 2>/dev/null | tail -n 1 | tr -d "'\""; }
cs_run() {   # JOB [GPU]: enqueue if building, wait; non-zero if it fails or is killed
  [ "$(status $1)" = building ] && { $CSM cli "api.jobs.enqueue('$P','$1', hostname='hudson'${2:+, gpus=[$2]})" > /dev/null 2>&1; log "enqueued $1"; }
  while true; do case $(status $1) in completed) log "$1 completed"; return 0;; failed|killed) log "$1 failed"; return 1;; esac; sleep 120; done; }
P=$(jget project); mkdir -p $I
( [ -s $I/ctf.pkl ] || $CRYODRGN parse_ctf_csparc $N/${NAME}_particles.cs -D $BOX --Apix $APIX -o $I/ctf.pkl > $I/parse_ctf.log 2>&1
  [ -f $I/particles.128.done ] || { $PY $H/stack128.py $N/${NAME}_particles.cs $I/particles.128.mrcs 24 > $I/stack128.log 2>&1 && touch $I/particles.128.done; } ) &
cs_run $(jget import_particles) || exit 1
cs_run $(jget abinit) $GPU || exit 1
for j in homo backproject nu; do cs_run $(jget $j) $GPU || exit 1; done
$PY $H/reorder_poses.py $NAME >> $LOG 2>&1 || { log "pose reorder failed"; exit 1; }
$CRYODRGN parse_pose_csparc $N/${NAME}_particles_NUposes.cs -D $BOX -o $N/poses.pkl > $N/parse_pose.log 2>&1 || { log "parse_pose failed"; exit 1; }
ln -sf $N/poses.pkl $I/poses.pkl; wait
[ -f $I/particles.128.done ] && [ -s $I/ctf.pkl ] && log "inputs ready: $I" || { log "inputs failed (see $I/*.log)"; exit 1; }
