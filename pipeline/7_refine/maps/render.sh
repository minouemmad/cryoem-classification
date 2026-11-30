#!/bin/bash
# Low-passed, envelope-masked class maps + (class - consensus) difference maps, then ChimeraX views in the shared consensus frame.   Usage: render.sh DS TAG
source "$(dirname "$(readlink -f "$0")")/../../../config/env.sh"; H=$(dirname "$(readlink -f "$0")"); D=$MAPS/$1$2
$PY $H/render_prep.py $D && D=$D/render cx $H/cx_render.py > $D/render/render.log 2>&1
