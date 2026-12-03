#!/usr/bin/env bash
# render_sequel.sh CLIP [PCT] [SPP]  -> output/Keep_Warm_<CLIP>.mp4   (resumable: re-run to continue)
cd "$(dirname "$0")/.."
export BLENDER=${BLENDER:-/usr/local/bin/blender}
CLIP=$1; PCT=${2:-67}; SPP=${3:-24}
case $CLIP in 2) SHOTS="21:84 22:96 23:72 24:96";; 3) SHOTS="31:96 32:72 33:108 34:108";; 4) SHOTS="41:108 42:120 43:108 44:144";; 5) SHOTS="51:120 52:96 53:120 54:144";; 6) SHOTS="61:120 62:120 63:108 64:132";; 7) SHOTS="71:120 72:132 73:108 74:120";; 8) SHOTS="81:108 82:120 83:120 84:132";; esac
OUT=renders/clip$CLIP; mkdir -p $OUT output; LOG=$OUT/render.log
{
  echo "START clip $CLIP pct $PCT spp $SPP $(date -u)"
  for sl in $SHOTS; do s=${sl%%:*}; n=${sl##*:}
    "$BLENDER" -b --factory-startup -P src/rend.py -- $s "$PWD/$OUT/s$s" $SPP $PCT 1-$n exr 2>&1 | grep -E --line-buffered "FRAME|rror|Trace"
    echo "shot $s done $(date -u)"
  done
  echo "== grade $(date -u)"; .venv/bin/python src/final2.py $CLIP $OUT $OUT/graded
  ( cd audio && ../.venv/bin/python score2.py $CLIP )
  ffmpeg -y -loglevel error -framerate 24 -i $OUT/graded/f_%04d.png -i audio/mix_clip$CLIP.wav \
    -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
    -c:v libx264 -preset slow -crf 15 -tune grain \
    -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
    -c:a aac -b:a 320k -shortest -movflags +faststart output/Keep_Warm_$CLIP.mp4 && echo "ALL DONE clip $CLIP $(date -u)" || echo "MUX FAILED"
} >> $LOG 2>&1
