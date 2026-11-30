#!/bin/bash
# Label sets of every RPC variant at K = 2-8 (pipeline runs $WORK/pipe/<DS>/start_<m>, written by stars.py when missing), then ONE refine.sh call for all of them.
# Usage: variants.sh DS TAG STACK BOX [own|recon|both]      env: METHODS (default "free vq diffmap mlp ica gmm umap"), KS (default "2 3 4 5 6 7 8")
#   Seed replicates: METHODS="free_s1 ica_s1 ..." refines start_<m>_s1 the same way.  Heteroref classes (evaluation only) go through refine.sh the same way:
#   stars.py DS hetero  ->  refine.sh DS TAG STACK BOX own "hetero $SETS_DIR/<DS>/hetero_K<n>/labels.npy"
source "$(dirname "$(readlink -f "$0")")/../../../config/env.sh"; H=$(dirname "$(readlink -f "$0")")
DS=$1; TAG=$2; STACK=$3; BOX=$4; MODE=${5:-own}; KS=${KS:-2 3 4 5 6 7 8}; MS=${METHODS:-free vq diffmap mlp ica gmm umap}; ARGS=
for m in $MS; do
  need=; for K in $KS; do [ -f $SETS_DIR/$DS/start_${m}_K$K/labels.npy ] || need="$need $K"; done
  [ -n "$need" ] && { $PY $ROOT/pipeline/7_refine/stars.py $DS start_$m $need > /dev/null || exit 1; }
  for K in $KS; do ARGS="$ARGS ${m/_s1/s1}_K$K $SETS_DIR/$DS/start_${m}_K$K/labels.npy"; done
done
bash $H/refine.sh $DS $TAG $STACK $BOX $MODE "$ARGS"
