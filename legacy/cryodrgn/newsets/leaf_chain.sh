#!/usr/bin/env bash
STATE=$1; LEAF=$2; G=$3; LOG=$4; CSM=/opt/cryoem/cryosparc_master/bin/cryosparcm
jg() { python3 -c "import json;d=json.load(open('$STATE'));print(d['project'] if '$1'=='project' else d['leaves']['$LEAF']['$1'])"; }
P=$(jg project)
log() { echo "$(date '+%m-%d %H:%M') $LEAF $*" >> $LOG; }
status() { $CSM cli "api.jobs.get_status('$P','$1').value" 2>/dev/null | tail -n 1 | tr -d "'\""; }
run() {
  local j=$1 g=$2 s; s=$(status $j)
  if [ "$s" = building ]; then
    if [ -n "$g" ]; then $CSM cli "api.jobs.enqueue('$P','$j', hostname='hudson', gpus=[$g])" >/dev/null 2>&1
    else $CSM cli "api.jobs.enqueue('$P','$j', hostname='hudson')" >/dev/null 2>&1; fi
    log "enqueued $P $j"
  fi
  while true; do s=$(status $j)
    [ "$s" = completed ] && { log "$P $j completed"; return 0; }
    case "$s" in failed|killed) log "$P $j $s - stopping"; return 1;; esac; sleep 120; done
}
run $(jg import_particles) "" && run $(jg abinit) $G && run $(jg nu) $G && log "done"
