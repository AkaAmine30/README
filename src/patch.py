"""patch.py shot seed outprefix spp frames [preview]  - re-render only the screen region around ice cluster #5"""
import bpy, sys, os, time, numpy as np, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
import world as W
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
shot, seed, out, spp = int(argv[0]), int(argv[1]), argv[2], int(argv[3])
frames = []
for p in argv[4].split(','):
    a = p.split('-'); frames += list(range(int(a[0]), int(a[-1]) + 1))
bpy.ops.wm.open_mainfile(filepath=f'{ROOT}/build/shot{shot}.blend'); gpu()
sc = bpy.context.scene
old = bpy.data.objects['Ice5']
L = (6.0, 21, 2, 1.8, 1.1, .4, .3, 2.2) if shot == 6 else (3.6, 13.0, 2.6, 2.1, 1.9, .4, .3, 2.2)
tmp = bpy.data.collections.new('TMP')
new = W.build_ice(tmp, [L + (seed,)], old.data.materials[0])[0]
co = lambda o: np.array([tuple(o.matrix_world @ v.co) for v in list(o.data.vertices)[::7]])
bpy.context.view_layer.update()
Po = co(old); old.data = new.data; bpy.context.view_layer.update(); Pn = co(old)
P = np.concatenate([Po, Pn])
for o in bpy.data.objects:
    if o.type == 'CURVES': o.hide_render = True
sc.cycles.samples = spp
ims = sc.render.image_settings; ims.media_type = 'IMAGE'
if 'preview' in argv: ims.file_format = 'PNG'
else: ims.file_format = 'OPEN_EXR'; ims.color_depth = '16'; ims.exr_codec = 'ZIP'; ims.color_mode = 'RGB'
sc.render.use_border = True; sc.render.use_crop_to_border = False
box = {}; W_, H_ = 1920, 804
for f in frames:
    sc.frame_set(f); t0 = time.time()
    uv = np.array([tuple(world_to_camera_view(sc, sc.camera, Vector(p)))[:2] for p in P[::3]])
    m = 46
    x0, x1 = (uv[:, 0].min() * W_ - m) / W_, (uv[:, 0].max() * W_ + m) / W_
    y0, y1 = (uv[:, 1].min() * H_ - m) / H_, (uv[:, 1].max() * H_ + m) / H_
    x0, x1, y0, y1 = [float(min(1, max(0, v))) for v in (x0, x1, y0, y1)]
    if x1 - x0 < 0.012 or y1 - y0 < 0.01: continue
    sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = x0, x1, y0, y1
    sc.render.filepath = f'{out}_{f:04d}.' + ('png' if 'preview' in argv else 'exr')
    box[f] = (x0, x1, y0, y1)
    if os.path.exists(sc.render.filepath) and os.path.getsize(sc.render.filepath) > 1000 and 'preview' not in argv:
        continue                       # resume: patch already on disk, only its box is needed
    bpy.ops.render.render(write_still=True)
    print('FRAME', shot, f, '%.1fs' % (time.time() - t0), [round(v, 3) for v in box[f]], flush=True)
json.dump(box, open(out + '_box.json', 'w'))
