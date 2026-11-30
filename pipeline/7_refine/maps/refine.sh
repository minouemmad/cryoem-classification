#!/bin/bash
# Final class maps for one dataset.  ONE consensus NU refinement of all particles (CTF refined) on the chosen stack; every class keeps the consensus
# particles (Particle Sets intersect) and is refined in one or both ways:
#   own   : own-pose NU refinement per class from the consensus NU map (local pose search, CTF fixed)   -> collect.json keys nu_<SET>_g<k>
#   recon : homogeneous reconstruction at the consensus poses (no pose search)                          -> collect.json keys recon_<SET>_g<k>
# Usage: refine.sh DS TAG STACK BOX own|recon|both "NAME LABELS.npy [NAME LABELS.npy ...]"
#   STACK / BOX: particle stack (use the largest readable one, e.g. 256 or 320 px) and its box; TAG names the working dir $MAPS/<DS><TAG> (e.g. _full).
#   LABELS: stack-index class vectors (7_refine/stars.py writes them for pipeline runs; < 0 = in no class).  Classes under 500 particles are skipped.
#   The set free_K2 ($SETS_DIR/<DS>/start_free_K2) must exist: its two STARs cover every particle and give the STAR template.
# Waits for the cryoSPARC jobs, then collect.py -> $MAPS/<DS><TAG>/cs/collect.json (map, half maps, GSFSC, particles, NBD1/TMD).
# Every call writes the same cs/state.json: run one refine.sh per dataset at a time.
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
