#!/usr/bin/env bash
# One-shot Keep Warm build: assets -> (audit) -> render -> finish -> score -> mux.
#   bash scripts/make_film.sh            full film (hours on GPU, much longer on CPU)
#   bash scripts/make_film.sh preview    quick playblast (quarter res, 4 spp) with sound
# Env: BLENDER (path to blender), CYCLES_DEVICE (CPU|OPTIX|CUDA|HIP|METAL|ONEAPI), SKIP_BUILD=1, SKIP_AUDIT=1
set -euo pipefail
cd "$(dirname "$0")/.."
export BLENDER=${BLENDER:-$(command -v blender || echo /Applications/Blender.app/Contents/MacOS/Blender)}
PY=.venv/bin/python
MODE=${1:-full}
mkdir -p build lookdev output renders

if [ ! -x "$PY" ]; then
  if [ -x /opt/filmenv/bin/python ]; then ln -sfn /opt/filmenv .venv   # pre-installed by the environment setup script
  else python3.11 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; fi
fi

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  echo "== building character and shots"; bash src/rebuild.sh 1 2 3 4 5 6
fi
if [ "${SKIP_AUDIT:-0}" != 1 ] && [ "$MODE" = full ]; then
  echo "== audit"; "$BLENDER" -b --factory-startup -P src/audit.py -- 1 2 3 4 5 6 2>&1 | grep -vE "WARNING|^$" | tail -40
fi

echo "== score"
( cd audio && { [ -d samples ] || ../$PY fetch.py; } && ../$PY score.py | tail -3 )

if [ "$MODE" = preview ]; then
  echo "== playblast"; bash src/playblast.sh lookdev/pb
  rm -rf lookdev/pb_seq && mkdir -p lookdev/pb_seq; i=1
  for s in 1 2 3 4 5 6; do for f in $(ls lookdev/pb/s${s}_*.png | sort); do
    ln -s "$PWD/$f" "lookdev/pb_seq/f_$(printf %04d $i).png"; i=$((i+1)); done; done
  ffmpeg -y -loglevel error -framerate 24 -i lookdev/pb_seq/f_%04d.png -i audio/mix.wav \
    -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p" -c:v libx264 -crf 20 -c:a aac -b:a 192k output/Keep_Warm_preview.mp4
  echo "DONE -> output/Keep_Warm_preview.mp4"; exit 0
fi

echo "== render (resumable; re-run to continue)"; $PY src/render_final.py
echo "== finishing"; $PY src/final.py renders/final renders/graded; $PY src/qc.py || true
echo "== mux"
ffmpeg -y -framerate 24 -i renders/graded/f_%04d.png -i audio/mix.wav \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -c:v libx264 -preset veryslow -crf 13 -tune grain \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -c:a aac -b:a 320k -movflags +faststart output/Keep_Warm.mp4
echo "DONE -> output/Keep_Warm.mp4"
