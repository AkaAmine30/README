#!/usr/bin/env bash
cd "$(dirname $0)/.."
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
$B -b --factory-startup -P src/chick.py 2>&1 | grep -E "OK|rror|Trace|File"
for s in "$@"; do $B -b --factory-startup -P src/film.py -- $s 2>&1 | grep -E "SAVED|rror|Trace|File|line |beak tip"; done
