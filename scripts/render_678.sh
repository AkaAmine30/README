#!/usr/bin/env bash
# renders clips 6, 7 then 8 (resumable: re-run to continue); a clip only starts once its 4 shot .blend files exist
cd "$(dirname "$0")/.."
for c in 6 7 8; do
  grep -q "ALL DONE clip $c" renders/clip$c/render.log 2>/dev/null && continue
  for s in 1 2 3 4; do [ -f build/shot$c$s.blend ] || { echo "clip $c not built yet"; exit 0; }; done
  bash scripts/render_sequel.sh $c 67 24
done
