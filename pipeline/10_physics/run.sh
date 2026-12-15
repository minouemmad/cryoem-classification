#!/bin/bash
source "$(dirname "$(readlink -f "$0")")/../../config/env.sh"; H=$(dirname "$(readlink -f "$0")"); exec >> $MAPS/phys.log 2>&1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
for d in ${@:-J2708 J399 J4001 J4624}; do
  for r in ${RUNS:-start_ica start_gmm}; do [ -f $MAPS/${d}_full/phys/fes_$r.json ] || nice -n 10 $PY $H/fes.py $d $r || echo "FESFAIL $d $r"; done
  nice -n 10 $PY $H/domfit.py $d || echo "DOMFAIL $d"
done
echo "PHYSDONE $(date)"
