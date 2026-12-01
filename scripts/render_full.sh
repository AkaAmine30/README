#!/usr/bin/env bash
# Detached full render -> grade -> mux. Resumable: just run it again.
cd "$(dirname "$0")/.."
export BLENDER=${BLENDER:-/usr/local/bin/blender} FIXED_SPP=${FIXED_SPP:-1}
LOG=renders/full_render.log; mkdir -p renders output
{
  echo "START $(date -u)"
  .venv/bin/python src/render_final.py
  echo "== finishing $(date -u)"; .venv/bin/python src/final.py renders/final renders/graded && .venv/bin/python src/qc.py
  echo "== mux $(date -u)"
  ffmpeg -y -loglevel error -framerate 24 -i renders/graded/f_%04d.png -i audio/mix.wav \
    -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
    -c:v libx264 -preset veryslow -crf 13 -tune grain \
    -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
    -c:a aac -b:a 320k -movflags +faststart output/Keep_Warm.mp4 && echo "ALL DONE $(date -u) -> output/Keep_Warm.mp4" || echo "MUX FAILED"
} >> "$LOG" 2>&1
