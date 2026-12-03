"""final2.py CLIP renders_dir out_dir : grade the sequel frames (same stabiliser / bloom / AgX / grain as final.py).
Frames rendered below full size are upscaled to 1920x804 before grading."""
import sys, os, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comp as C
import final as Fn
from concurrent.futures import ProcessPoolExecutor

SHOTS = {2: {21: 84, 22: 96, 23: 72, 24: 96}, 3: {31: 96, 32: 72, 33: 108, 34: 108},
         4: {41: 108, 42: 120, 43: 108, 44: 144}, 5: {51: 120, 52: 96, 53: 120, 54: 144},
         6: {61: 120, 62: 120, 63: 108, 64: 132}, 7: {71: 120, 72: 132, 73: 108, 74: 120},
         8: {81: 108, 82: 120, 83: 120, 84: 132}}
for s in (21, 22, 23, 24): C.GRADE[s] = dict(ev=0.30, sat=1.05, con=1.05, bloom=0.090)
for s in (31, 32, 33, 34): C.GRADE[s] = dict(ev=0.30, sat=1.06, con=1.05, bloom=0.095)
for s in (41, 42, 43, 44): C.GRADE[s] = dict(ev=0.30, sat=1.05, con=1.05, bloom=0.090)
for s in (51, 52, 53, 54): C.GRADE[s] = dict(ev=0.26, sat=1.08, con=1.05, bloom=0.110)
for s in (61, 62, 63, 64, 71, 72, 73, 74, 81, 82): C.GRADE[s] = dict(ev=0.26, sat=1.08, con=1.05, bloom=0.110)
for s in (83, 84): C.GRADE[s] = dict(ev=0.30, sat=1.06, con=1.05, bloom=0.100)
# clip 4 ends in a white-out (the burst), clip 5 begins from it: overexposure through AgX goes to white
WHITE_OUT = {44: (118, 142)}
WHITE_IN = {51: (1, 24)}

_load = C.load


def load_up(p):
    x = _load(p)
    if x.shape[0] != C.H or x.shape[1] != C.W:
        x = cv2.resize(x, (C.W, C.H), interpolation=cv2.INTER_LANCZOS4)
        x = np.maximum(x, 0)
    return x


C.load = load_up


def setup(clip):
    Fn.LEN = dict(SHOTS[clip]); Fn.START = {}; n = 0
    for s in Fn.LEN: Fn.START[s] = n; n += Fn.LEN[s]
    Fn.TOTAL = n
    first, last = min(Fn.LEN), max(Fn.LEN)

    def gain(shot, f):
        g = 1.0
        if shot == first and shot not in WHITE_IN: g *= Fn.ss(0.0, 10, f)
        if shot == last and shot not in WHITE_OUT: g *= 1 - Fn.ss(Fn.LEN[last] - 16, Fn.LEN[last] + 0.5, f)
        if shot in WHITE_OUT: a, b = WHITE_OUT[shot]; g *= 1 + 120 * Fn.ss(a, b, f) ** 2
        if shot in WHITE_IN: a, b = WHITE_IN[shot]; g *= 1 + 120 * (1 - Fn.ss(a, b, f)) ** 2
        return float(g)
    Fn.gain = gain


def job(a):
    setup(a[4])
    return Fn.job(a[:4])


if __name__ == '__main__':
    clip, rd, od = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    setup(clip)
    os.makedirs(od, exist_ok=True)
    jobs = [(rd, od, s, f, clip) for s in Fn.LEN for f in range(1, Fn.LEN[s] + 1) if os.path.exists(f'{rd}/s{s}_{f:04d}.exr')]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            if i % 60 == 0: print('comp', i, '/', len(jobs), '%.0fs' % (time.time() - t0), flush=True)
    blk = np.full((C.H, C.W, 3), 65535 if clip == 4 else 0, np.uint16)
    for k in range(29): cv2.imwrite(f'{od}/f_{Fn.TOTAL + 1 + k:04d}.png', blk)
    print('COMP DONE', len(jobs), '%.0fs' % (time.time() - t0))
