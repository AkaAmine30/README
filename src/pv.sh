#!/bin/zsh
# pv.sh out "view pose" "view pose" ...   -> renders & hstacks
cd "$(dirname $0)/.."
B=/Applications/Blender.app/Contents/MacOS/Blender
out=$1; shift; fs=()
for v in "$@"; do a=(${=v}); f=lookdev/_pv_${a[1]}_${a[2]}.png
 $B -b --factory-startup -P src/preview.py -- $a[1] $a[2] $PWD/$f ${a[3]:-48} ${a[4]:-900} ${a[5]:-900} 2>&1 | grep -E "RENDERED|Error|Traceback|  File|rror:"; fs+=($f); done
.venv/bin/python -c "
import cv2,numpy as np,sys
a=[cv2.imread(f) for f in sys.argv[2:]]
cv2.imwrite(sys.argv[1],np.hstack(a))" $out $fs
