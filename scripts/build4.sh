#!/usr/bin/env bash
# build4.sh [shots...] : build clip 6/7/8 shot .blend files, 3 in parallel
cd "$(dirname "$0")/.."
mkdir -p build/log4
SH=${@:-61 62 63 64 71 72 73 74 81 82 83 84}
printf "%s\n" $SH | xargs -P 3 -I{} sh -c 'blender -b --factory-startup -P src/film4.py -- {} > build/log4/{}.log 2>&1; grep -E "SAVED|Error|Trace" build/log4/{}.log | grep -v "CUEW\|HIPEW" | sed "s/^/[{}] /"'
echo BUILD4 DONE
