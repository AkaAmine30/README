#!/usr/bin/env bash
# keys.sh SHOT "f1,f2,..." [pct] [spp] -> lookdev/keys_SHOT.jpg contact sheet
cd "$(dirname "$0")/.."
s=$1; fr=$2; pct=${3:-30}; spp=${4:-8}
mkdir -p lookdev/k$s
blender -b --factory-startup -P src/rend.py -- $s "$PWD/lookdev/k$s/s$s" $spp $pct $fr 2>&1 | grep -E "FRAME|rror|Trace"
.venv/bin/python - "$s" "$fr" <<'PY'
import cv2, numpy as np, sys
s, fr = sys.argv[1], sys.argv[2].split(',')
ims = []
for f in fr:
    im = cv2.imread(f'lookdev/k{s}/s{s}_{int(f):04d}.png')
    cv2.putText(im, f, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ims.append(im)
while len(ims) % 3: ims.append(np.zeros_like(ims[0]))
rows = [np.hstack(ims[i:i + 3]) for i in range(0, len(ims), 3)]
cv2.imwrite(f'lookdev/keys_{s}.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
PY
