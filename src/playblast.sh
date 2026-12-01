#!/usr/bin/env bash
# playblast.sh outdir  -> quarter-res 4spp for every frame of every shot
cd "$(dirname "$0")/.."
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
out=$1; n=(0 78 74 56 84 104 84)
for s in 1 2 3 4 5 6; do
  "$B" -b --factory-startup -P src/rend.py -- $s "$PWD/$out/s$s" 4 34 1-${n[$s]} 2>&1 | grep -E "rror|Trace"
  echo "shot $s done"
done
echo PLAYBLAST_DONE
