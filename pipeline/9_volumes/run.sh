#!/bin/bash
# How many structurally distinct volumes does a method find?  Grow K, keep only maps with new structure, merge what is the same (label-free; kgrow.py).
# Usage: run.sh DS [KMAX=12]      env METHODS (default "ica gmm"), TAG (default _full: the $MAPS/<DS><TAG> project made by 7_refine/maps)
#   0. class labels to KMAX for the seed-0 and seed-1 runs (kext.py) + 8 equal-population bins along the main coordinate (ktraj.py, the continuum view)
#   1. own-pose NU maps for seed-1 K 2-8 and the trajectory bins (7_refine/maps/refine.sh)
#   2. loop: kgrow.py per method; while a definition says CONTINUE <K>, refine K..K+3 (seed 0, and seed 1 for definition 1) and test again
#   3. merged classes at K* per definition -> own-pose NU -> collect.   Log: $MAPS/<DS><TAG>/kgrow/run.log ends with KGROWDONE
source "$(dirname "$(readlink -f "$0")")/../../config/env.sh"; H=$(dirname "$(readlink -f "$0")"); RF=$ROOT/pipeline/7_refine
DS=$1; KMAX=${2:-12}; MS=${METHODS:-ica gmm}; TAG=${TAG:-_full}; D=$MAPS/$DS$TAG; mkdir -p $D/kgrow; L=$D/kgrow/run.log; exec >> $L 2>&1
read STACK BOX <<< "$($PY -c "import json;m=json.load(open('$D/seeds/seeds.json'))['_meta'];print(m['stack'],m['box'])")"
queue() { [ -z "$1" ] && return; echo "$(date) refine $1" | cut -c1-300; bash $RF/maps/refine.sh $DS $TAG $STACK $BOX own "$1" || exit 1; }
have() { $PY -c "import json,sys;s=json.load(open('$D/seeds/seeds.json'));sys.exit(0 if '$1' in s else 1)"; }
for m in $MS; do for r in start_$m start_${m}_s1; do $PY $H/kext.py $WORK/pipe/$DS/$r $KMAX | tail -n 1 || exit 1; done; $PY $H/ktraj.py $DS start_$m 8 || exit 1; done
ARGS=
for m in $MS; do
  ks=; for K in 2 3 4 5 6 7 8; do have ${m}s1_K$K || ks="$ks $K"; done
  [ -n "$ks" ] && $PY $RF/stars.py $DS start_${m}_s1 $ks > /dev/null
  for K in $ks; do ARGS="$ARGS ${m}s1_K$K $SETS_DIR/$DS/start_${m}_s1_K$K/labels.npy"; done
  have ${m}_traj || ARGS="$ARGS ${m}_traj $SETS_DIR/$DS/start_${m}_traj/labels.npy"
done
queue "$ARGS"
while true; do
  ARGS=; todo=
  for m in $MS; do
    out=$($PY $H/kgrow.py $DS $m $KMAX 2>&1 | tee -a $D/kgrow/trace.log | tail -n 2); echo "$(date) $m: $(echo $out | tr '\n' ' ')"
    n1=$(echo "$out" | grep -o "DEF1 CONTINUE [0-9]*" | awk '{print $3}'); n2=$(echo "$out" | grep -o "DEF2 CONTINUE [0-9]*" | awk '{print $3}')
    [ -z "$n1$n2" ] && continue; todo="$todo $m"; want=
    [ -n "$n2" ] && for K in $(seq $n2 $((n2 + 3))); do want="$want $m:start_$m:$K"; done
    [ -n "$n1" ] && for K in $(seq $n1 $((n1 + 3))); do want="$want $m:start_$m:$K ${m}s1:start_${m}_s1:$K"; done   # seed 1 only while definition 1 needs it
    for w in $(echo $want | tr ' ' '\n' | sort -u); do IFS=: read nm rn K <<< "$w"
      [ $K -le $KMAX ] || continue; have ${nm}_K$K && continue; echo "$ARGS" | grep -q " ${nm}_K$K " && continue
      [ -f $SETS_DIR/$DS/${rn}_K$K/labels.npy ] || $PY $RF/stars.py $DS $rn $K > /dev/null
      ARGS="$ARGS ${nm}_K$K $SETS_DIR/$DS/${rn}_K$K/labels.npy "
    done
  done
  [ -z "$todo" ] && break
  [ -z "$ARGS" ] && { echo "$(date) CONTINUE but nothing new to refine -> stop (check failed maps)"; break; }
  queue "$ARGS"
done
ARGS=
for m in $MS; do for d in 1 2; do
  $PY - <<PYEOF || exit 1
import json, os, numpy as np
o = json.load(open("$D/kgrow/${m}_def$d.json")); ks = o["kstar"]; mp = {int(k): v for k, v in o["final_label_map"].items()}
lab = np.load("$SETS_DIR/$DS/start_${m}_K%d/labels.npy" % ks).astype(int); new = np.array([mp.get(int(l), -1) for l in lab]); O = "$SETS_DIR/$DS/start_${m}_def${d}final/"
os.makedirs(O, exist_ok=True); np.save(O + "labels.npy", new.astype(np.int16)); print("$m def$d K*", ks, "->", len(o["merged"]), "volumes", np.bincount(new[new >= 0]).tolist())
PYEOF
  ARGS="$ARGS ${m}_def${d}final $SETS_DIR/$DS/start_${m}_def${d}final/labels.npy"
done; done
queue "$ARGS"
$PY $ROOT/pipeline/8_compare/cc_all.py $DS && echo "KGROWDONE $DS $(date)"
