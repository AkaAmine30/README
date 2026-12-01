"""Final render driver: renders all shots to EXR inside a hard time budget.
 - resume-safe (rend.py skips finished frames), retries on crash
 - measures the real (thermally throttled) speed and trims / raises samples for the shots still to come
"""
import subprocess, time, os, re, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get('BLENDER', '/Applications/Blender.app/Contents/MacOS/Blender')
OUT = ROOT + '/renders/final'
os.makedirs(OUT, exist_ok=True)
BUDGET = float(os.environ.get('RENDER_BUDGET', 9900.0))           # seconds for rendering; leaves >14 min of the 3 h for comp + encode
LEN = {1: 78, 2: 74, 3: 56, 4: 84, 5: 104, 6: 84}
ORDER = [5, 3, 4, 2, 6, 1]                         # emotional close-ups first
SPP = {1: 48, 2: 26, 3: 28, 4: 28, 5: 28, 6: 52}
MINS = {1: 28, 2: 20, 3: 22, 4: 20, 5: 22, 6: 28}
MAXS = {1: 72, 2: 34, 3: 34, 4: 36, 5: 36, 6: 72}
# per frame model  t = a + b*spp   (seconds, warm machine)
MODEL = {1: (4.8, 0.125), 2: (5.0, 0.46), 3: (6.0, 0.66), 4: (5.5, 0.42), 5: (5.2, 0.33), 6: (4.6, 0.115)}
t0 = time.time()
slow = 1.15
log = open(OUT + '/render_log.txt', 'a')


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()


def est(s, spp): return LEN[s] * (MODEL[s][0] + MODEL[s][1] * spp) * slow


for i, s in enumerate(ORDER):
    rest = ORDER[i:]
    remaining = BUDGET - (time.time() - t0)
    need = sum(est(k, SPP[k]) for k in rest)
    # scale only the sample dependent part so everything that is left fits
    if os.environ.get('FIXED_SPP'):                # slow machines: keep the planned quality, ignore the budget
        spp = SPP[s]
    elif need > remaining or need < remaining * 0.90:
        fixed = sum(LEN[k] * MODEL[k][0] * slow for k in rest)
        var = need - fixed
        f = max(0.5, min(1.35, (remaining * 0.97 - fixed) / var))
        spp = int(round(min(MAXS[s], max(MINS[s], SPP[s] * f))))
    else:
        spp = SPP[s]
    say(f'[{time.time() - t0:6.0f}s] shot {s}: {spp} spp  (projected need {need:.0f}s, remaining {remaining:.0f}s, slowdown x{slow:.2f})')
    ts = time.time(); times = []
    for attempt in range(4):
        miss = [f for f in range(1, LEN[s] + 1) if not os.path.exists(f'{OUT}/s{s}_{f:04d}.exr')]
        if not miss: break
        p = subprocess.Popen([B, '-b', '--factory-startup', '-P', ROOT + '/src/rend.py', '--', str(s), f'{OUT}/s{s}', str(spp), '100', f'1-{LEN[s]}', 'exr'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            m = re.match(r'FRAME (\d+) (\d+) ([\d.]+)s', line)
            if m:
                times.append(float(m[3]))
                if int(m[2]) % 12 == 0: say(f'   shot {s} frame {m[2]}/{LEN[s]}  {times[-1]:.1f}s  elapsed {time.time() - t0:.0f}s')
            elif 'Error' in line or 'Traceback' in line: say('   !', line.strip())
        p.wait()
    if len(times) > 10:
        a, b = MODEL[s]; r = (sum(times[2:]) / len(times[2:])) / (a + b * spp)
        slow = 0.5 * slow + 0.5 * max(0.8, min(2.2, r))
        say(f'   shot {s} done: {sum(times) / len(times):.1f}s/frame, model ratio {r:.2f}')
missing = [(s, f) for s in LEN for f in range(1, LEN[s] + 1) if not os.path.exists(f'{OUT}/s{s}_{f:04d}.exr')]
say(f'RENDER COMPLETE in {time.time() - t0:.0f}s  missing {len(missing)} {missing[:5]}')
