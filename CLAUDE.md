# Keep Warm — procedural animated short (Blender from code)

Read `README.md` (design doc) and `.claude/skills/procedural-film/SKILL.md` (how to run / extend). Original brief: `docs/ORIGINAL_PROMPT.md`.

## Linux / cloud notes (changes from upstream)
- Blender path comes from `$BLENDER` (default macOS path kept). Linux install: `/usr/local/bin/blender` (5.1.2).
- `src/bl.py:gpu()` auto-selects METAL/OPTIX/CUDA/HIP/ONEAPI, falls back to CPU; override with `CYCLES_DEVICE`.
- `src/comp.py` finds Blender's OCIO config next to `$BLENDER` (or `$BLENDER_OCIO`).
- `src/*.sh` are bash (upstream used zsh).
- `audio/fetch.py` falls back to a blobless `git clone` listing when api.github.com is blocked.
- `scripts/make_film.sh [preview]` runs the whole pipeline.

## Rules from the brief
Everything built from code; no downloaded models/textures/animations/SFX/music (CC0 single-note samples are allowed). Review frames at full res and re-render anything that falls short.
