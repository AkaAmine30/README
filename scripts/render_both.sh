#!/usr/bin/env bash
# waits for clip 2 to finish (if running), then renders clip 3
cd "$(dirname "$0")/.."
while pgrep -f "render_sequel.sh 2" >/dev/null; do sleep 30; done
grep -q "ALL DONE clip 2" renders/clip2/render.log 2>/dev/null || bash scripts/render_sequel.sh 2 67 24
bash scripts/render_sequel.sh 3 67 24
