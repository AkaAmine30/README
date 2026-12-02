#!/usr/bin/env bash
# renders clip 4 then clip 5 (resumable: re-run to continue)
cd "$(dirname "$0")/.."
grep -q "ALL DONE clip 4" renders/clip4/render.log 2>/dev/null || bash scripts/render_sequel.sh 4 67 24
grep -q "ALL DONE clip 5" renders/clip5/render.log 2>/dev/null || bash scripts/render_sequel.sh 5 67 24
