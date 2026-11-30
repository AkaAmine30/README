import sys, os, json, numpy as np, cv2
sys.path.insert(0, 'src'); import comp as C, final as F
for shot in [int(a) for a in sys.argv[1:]]:
    box = json.load(open(f'renders/patch/s{shot}_box.json')); E = []; bias = []; mids = []
    for k in list(box)[::6]:
        x0, x1, y0, y1 = box[k]; a = C.load(f'renders/final/s{shot}_{int(k):04d}.exr'); p = C.load(f'renders/patch/s{shot}_{int(k):04d}.exr')
        X0, X1 = int(np.ceil(x0 * C.W)) + 1, int(np.floor(x1 * C.W)) - 1; Y0, Y1 = int(np.ceil((1 - y1) * C.H)) + 1, int(np.floor((1 - y0) * C.H)) - 1
        ta, tp = C.agx(a[Y0:Y1, X0:X1], 'AgX - Medium High Contrast') * 255, C.agx(p[Y0:Y1, X0:X1], 'AgX - Medium High Contrast') * 255
        h, w = ta.shape[:2]; r = 30; ring = np.ones((h, w), bool)
        ring[r:h - r, (r if X0 > 4 else 0):(w - r if X1 < C.W - 6 else w)] = False
        d = (tp - ta)
        E.append(np.abs(d)[ring].mean()); bias.append(np.abs(d[ring].mean(0)).max())
        mids.append((X0, X1))
    print(f'shot {shot}: {len(box)} patches  x-range px {min(m[0] for m in mids)}-{max(m[1] for m in mids)}  ring |diff| mean {np.mean(E):.2f} max {np.max(E):.2f}  colour bias max {np.max(bias):.2f} (8-bit levels)')
