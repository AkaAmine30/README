#!/usr/bin/env bash
# pv.sh out "view pose" "view pose" ...   -> renders & hstacks
cd "$(dirname "$0")/.."
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
out=$1; shift; fs=()
for v in "$@"; do read -r -a a <<< "$v"; f=lookdev/_pv_${a[0]}_${a[1]}.png
 "$B" -b --factory-startup -P src/preview.py -- "${a[0]}" "${a[1]}" "$PWD/$f" "${a[2]:-48}" "${a[3]:-900}" "${a[4]:-900}" 2>&1 | grep -E "RENDERED|Error|Traceback|  File|rror:"; fs+=("$f"); done
.venv/bin/python -c "
import cv2,numpy as np,sys
a=[cv2.imread(f) for f in sys.argv[2:]]
cv2.imwrite(sys.argv[1],np.hstack(a))" "$out" "${fs[@]}"
