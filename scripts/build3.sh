#!/usr/bin/env bash
# build3.sh [shots...] : build clip 4/5 shot .blend files, 3 in parallel
cd "$(dirname "$0")/.."
SH=${@:-41 42 43 44 51 52 53 54}
printf "%s\n" $SH | xargs -P 3 -I{} sh -c 'blender -b --factory-startup -P src/film3.py -- {} > build/log3/{}.log 2>&1; grep -E "SAVED|Error:|Trace" build/log3/{}.log | sed "s/^/[{}] /"'
echo BUILD3 DONE
