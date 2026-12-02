"""KEEP WARM sequels - score, SFX and mix, reusing the original sampler / synth / mixing chain (score.py).
Run from audio/:  python score2.py 2   (Achoo!)   |   python score2.py 3   (The Stars)
"""
import sys, math, re
import numpy as np, soundfile as sf
import score as S
from score import (midi, ens, hp, gl, pn, chord, place, flute, oboe, horn, hornF, violin, violinF, vtrem, viola, cello, celloF, ctrem, bass,
                   noise, bp, lp, hpf, slow, tone, hall, rng)
from scipy.signal import butter, sosfilt
from pedalboard import Pedalboard, Compressor, HighpassFilter, PeakFilter, HighShelfFilter

CLIP = int(sys.argv[1]) if len(sys.argv) > 1 else 2
FPS = 24.0
LENS = {2: [(21, 84), (22, 96), (23, 72), (24, 96)], 3: [(31, 96), (32, 72), (33, 108), (34, 108)],
        4: [(41, 108), (42, 120), (43, 108), (44, 144)], 5: [(51, 120), (52, 96), (53, 120), (54, 144)]}[CLIP]
START = {}; _t = 0
for s_, n_ in LENS: START[s_] = _t / FPS; _t += n_
FILM = _t / FPS
DUR = FILM + 1.2
SR = S.SR
N = int(SR * DUR)
# re-point the original engine at this clip's length
S.DUR, S.N = DUR, N
S.BUS = {k: np.zeros((N, 2)) for k in S.BUS}
S.SF = {k: np.zeros((N, 2)) for k in ('wind', 'fx', 'voice', 'heart')}
BUS, SF = S.BUS, S.SF


def T(shot, f): return START[shot] + (f - 1) / FPS


def env_pts(*pts):
    t = np.arange(N) / SR
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])


def peep(t, f0, f1, f2, dur=0.13, g=0.5, pan=0.0, vib=0.0, rasp=0.05):
    S.peep(t, f0, f1, f2, dur, g, pan, vib, rasp)


def crunch(t, g=1.0, pan=0.0, seed=0, dur=0.15): S.crunch(t, g, pan, seed, dur)
def rustle(t, dur, g, pan=0.0, seed=0, lo=900, hi=5200): S.rustle(t, dur, g, pan, seed, lo, hi)
def heartbeat(t, a): S.heartbeat(t, a)


def whoosh(t0, t1, g, p0, p1, lo=500, hi=5000, seed=5, peak=0.8):
    n = int((t1 - t0) * SR); u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.2, np.clip((1 - u) / (1 - peak), 0, 1) ** 1.5)
    y = bp(noise(n, seed), lo, hi) * e; y2 = bp(noise(n, seed + 1), 120, 700) * e * 1.2
    y = (y + y2) * g * 0.16
    pan = (p0 + (p1 - p0) * u + 1) * np.pi / 4
    st = np.stack([y * np.cos(pan), y * np.sin(pan)], 1) * 1.414
    i = int(t0 * SR); m = min(n, N - i)
    SF['fx'][i:i + m] += st[:m]


def sparkle(t0, n, g=0.011, f0=2600, df=220, dt=0.05):
    for j in range(n):
        tj = t0 + dt * j + rng.random() * 0.03
        f = f0 + df * j + 300 * rng.random()
        place(SF['fx'], tone(0.22, [(0, f), (1, f * 1.01)], [(0, 1), (0.1, 0.7), (1, 0)], (1, .15)) * g, tj, rng.random() * 1.2 - 0.6)


def plop(t, g=0.4, f=60):
    n = int(0.5 * SR); tt = np.arange(n) / SR
    y = np.sin(np.cumsum(2 * np.pi * (f + 90 * np.exp(-tt * 22)) / SR)) * np.exp(-tt * 9) * np.clip(tt / 0.004, 0, 1); y[-600:] *= np.linspace(1, 0, 600)
    place(SF['fx'], np.stack([y, y], 1) * g, t, 0.1)


def calm_wind(level=0.30):
    lev = env_pts((0, 0), (0.3, level), (FILM - 0.5, level), (DUR, 0))
    for ch in (0, 1):
        a = bp(noise(N, 10 + ch), 90, 420) * slow(N, 0.7, 20 + ch, 0.3, 1.0) * 1.3
        b1 = bp(noise(N, 12 + ch), 400, 1400) * slow(N, 1.1, 22 + ch, 0.1, 0.8) * 0.5
        SF['wind'][:, ch] += (a + b1) * lev * 0.16


def shimmer(gpts):
    t = np.arange(N) / SR; g = lp(env_pts(*gpts), 30)
    for ch in (0, 1):
        y = np.zeros(N)
        for j, (f, a) in enumerate(((880, 1), (1174.66, .7), (1760, .5), (2349.3, .28), (3520, .16))):
            fr = f * (1 + (0.0016 if ch else -0.0016)) * (1 + 0.0012 * np.sin(2 * np.pi * (0.7 + 0.31 * j) * t + j))
            y += a * np.sin(np.cumsum(2 * np.pi * fr / SR) + j + ch) * (0.6 + 0.4 * np.sin(2 * np.pi * (2.1 + 0.77 * j) * t + j * 2 + ch))
        SF['fx'][:, ch] += y * g * 0.028


def theme(notes, t0, step, d, g=0.8, inst=None, layers=3, octave_flute=True, horn_bass=None):
    for i, n in enumerate(notes):
        t = t0 + i * step
        ens(inst or violinF, 'str', 'violin', n, t - 0.05, d, g, 0.07, 0.25, [0.85, 1.05, 0.95], layers)
        if octave_flute: place(BUS['wood'], flute.note(midi(n) + 12, d, 0.22, 0.05, 0.2), t - 0.03, S.PAN['flute'])
        if horn_bass: ens(horn, 'brass', 'horn', horn_bass[i], t - 0.04, d + 0.05, 0.40, 0.09, 0.3, None, 1)


def sneeze_voice(t):
    """'ah... ah... TCHOO!'  - pitched gasp + noisy burst"""
    for i, (tt, f) in enumerate(((T(22, 37), 1500), (T(22, 45), 1750))):
        y = tone(0.30, [(0, f), (0.6, f * 1.35), (1, f * 1.45)], [(0, 0), (0.2, .7), (0.8, 1), (1, 0)], (1, .3, .12), 0.01, 7, 0.25, 50 + i)
        place(SF['voice'], y * (0.10 + 0.03 * i), tt, 0)
    n = int(0.30 * SR); tt = np.arange(n) / SR
    nz = bp(noise(n, 9), 900, 7500) * np.exp(-tt * 11) * np.clip(tt / 0.004, 0, 1)
    ch = np.sin(np.cumsum(2 * np.pi * (2400 - 1400 * np.clip(tt / 0.12, 0, 1)) / SR)) * np.exp(-tt * 16) * np.clip(tt / 0.003, 0, 1)
    y = nz * 1.6 + ch * 0.5; y[-500:] *= np.linspace(1, 0, 500)
    place(SF['voice'], np.stack([y, np.roll(y, 40)], 1) * 0.22, t, 0)


# ================================================================= CLIP 2 : ACHOO!
def clip2():
    s21, s22, s23, s24 = (START[i] for i in (21, 22, 23, 24))
    steps = [T(21, 4 + (i + 1) * 6.2 - 0.4) for i in range(8)]
    t_land, t_ah1, t_ah2, t_snz = T(22, 30), T(22, 37), T(22, 45), T(22, 53)
    t_crash, t_pop, t_boop = T(23, 6), T(23, 31), T(24, 44)
    # --- 21 : bouncy harp on every step, playful flute theme, warm pad
    chord(['D2', 'A2', 'D3', 'F#3', 'A3'], -0.05, 1.7, 0.42, 0.25, 0.4, [0.6, 1.0, 0.9])
    chord(['G2', 'D3', 'G3', 'B3'], 1.65, 1.0, 0.40, 0.2, 0.3)
    chord(['A2', 'E3', 'A3', 'C#4'], 2.62, s22 - 2.62 + 0.3, 0.38, 0.2, 0.5, [0.9, 1.0, 0.5])
    arp = ['D4', 'F#4', 'A4', 'F#4', 'G4', 'B4', 'A4', 'C#5']
    for n, t in zip(arp, steps): hp(n, t, 0.55, 0.7); crunch(t, 0.35, 0.05 * (-1) ** steps.index(t), 400 + steps.index(t), 0.12)
    for n, t, d in (('A4', 0.30, 0.18), ('D5', 0.55, 0.18), ('E5', 0.80, 0.18), ('F#5', 1.05, 0.40), ('A5', 1.80, 0.18), ('G5', 2.05, 0.18), ('F#5', 2.30, 0.18), ('E5', 2.55, 0.45)):
        place(BUS['wood'], flute.note(midi(n), d, 0.55, 0.02, 0.12), t, S.PAN['flute'])
    for i in range(6): whoosh(0.4 + 0.95 * i, 0.4 + 0.95 * i + 0.55, 0.18, -0.6 + 0.25 * i, 0.6 - 0.2 * i, 1800, 7000, 30 + i, 0.5)
    sparkle(T(21, 60), 12, 0.010, 2400, 200, 0.06)
    for t, f in ((0.9, 2400), (1.95, 2600), (T(21, 70), 2900)): peep(t, f, f * 1.25, f * 1.1, 0.11, 0.45, -0.1)
    # --- 22 : the flake drifts down (tiny glock), lands (ting), ah... ah... TCHOO!
    for i, n in enumerate(('E6', 'D6', 'B5', 'A5', 'F#5', 'E5')):
        gl(n, s22 + 0.1 + i * (t_land - s22 - 0.15) / 5, 0.12 + 0.01 * i, 1.4)
    gl('A6', t_land, 0.22, 1.6); hp('A5', t_land, 0.4, 1.0)
    ens(vtrem, 'str', 'violin', 'A4', t_land + 0.15, t_snz - t_land - 0.1, 0.40, 0.8, 0.05, [0.2, 0.5, 1.4])
    ens(vtrem, 'str', 'violin', 'E5', t_ah1, t_snz - t_ah1 - 0.02, 0.36, 0.5, 0.05, [0.3, 0.7, 1.6])
    ens(ctrem, 'low', 'cello', 'A2', t_land + 0.2, t_snz - t_land - 0.15, 0.40, 0.8, 0.05, [0.3, 0.6, 1.3])
    pn('C#5', t_ah1, 0.3, 0.55); pn('E5', t_ah2, 0.3, 0.65)
    place(BUS['wood'], flute.note(midi('A5'), t_snz - t_ah2 - 0.05, 0.40, 0.25, 0.05, dyn=[0.4, 1.4]), t_ah2, S.PAN['flute'])
    sneeze_voice(t_snz)
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4', 'F#4', 'A4'], t_snz, 0.28, 0.85, 0.01, 0.22, [1.2, 0.6], True)
    ens(hornF, 'brass', 'horn', 'D4', t_snz, 0.3, 0.6, 0.01, 0.2, None, 2)
    for i, n in enumerate(('D7', 'A6', 'F#6', 'D6', 'A5', 'F#5', 'D5', 'A4', 'F#4', 'D4')): hp(n, t_snz + 0.03 + 0.035 * i, 0.42, 0.6)
    whoosh(t_snz - 0.02, t_snz + 0.55, 0.9, 0.0, -0.8, 900, 7000, 60, 0.15)
    for t, f in ((T(22, 66), 1500), (T(22, 76), 1650)): peep(t, f, f * 0.85, f * 0.8, 0.14, 0.40, 0, 0.03, 0.06)  # dazed
    rustle(T(22, 63), 0.5, 0.6, 0, 70)
    # --- 23 : crash into the drift, muffled struggle, POP, shake, giggles, zoom off
    whoosh(s23 - 0.15, t_crash + 0.02, 0.7, -0.7, 0.2, 900, 6000, 80, 0.9)
    plop(t_crash, 0.45, 55); crunch(t_crash, 1.2, 0.1, 801, 0.25)
    for i, n in enumerate(('A2', 'G#2', 'G2')):
        ens(cello, 'low', 'cello', n, t_crash + 0.25 + i * 0.28, 0.16, 0.55, 0.01, 0.10, None, 1)
    for i in range(5): rustle(t_crash + 0.15 + i * 0.17, 0.10, 0.4, 0.1, 90 + i, 1500, 6000)
    plop(t_pop, 0.25, 140); crunch(t_pop, 0.8, 0.1, 802, 0.15)
    for i, n in enumerate(('D5', 'F#5', 'A5', 'D6', 'F#6', 'A6')): gl(n, t_pop + 0.03 * i, 0.20, 1.0)
    for i in range(6): rustle(T(23, 38) + i * 0.11, 0.09, 0.6, 0.15 * (-1) ** i, 100 + i, 2000, 8000)
    for i, (n, f_) in enumerate((('A5', 40), ('B5', 44), ('C#6', 48))):
        gl(n, T(23, f_), 0.22, 0.6); gl(re.sub(r'\d', lambda m: str(int(m[0]) + 1), n), T(23, f_) + 0.06, 0.12, 0.5)
    for n, t in (('D5', 0.0), ('E5', 0.09), ('F#5', 0.18), ('G5', 0.27), ('A5', 0.36), ('B5', 0.45), ('C#6', 0.54), ('D6', 0.63)):
        place(BUS['wood'], flute.note(midi(n), 0.08, 0.5, 0.01, 0.06), T(23, 55) + t, -0.3)
    whoosh(T(23, 56), s24 + 0.55, 0.6, 0.6, -0.4, 1500, 8000, 120, 0.6)
    chord(['B2', 'F#3', 'D4'], s23 + 0.9, 1.0, 0.28, 0.3, 0.4)
    peep(T(23, 20), 2000, 1600, 1500, 0.20, 0.45, -0.3, 0.02)          # Pip, worried, far away
    peep(T(23, 46), 2300, 3100, 2900, 0.12, 0.35, -0.3)
    # --- 24 : return, tender beat, BOOP, giggles, theme in D major
    chord(['G2', 'D3', 'G3', 'B3', 'D4'], s24, t_boop - s24 - 0.15, 0.40, 0.4, 0.3, [0.7, 1.0, 0.9])
    for i, n in enumerate(('B4', 'D5', 'G5', 'D5', 'B4', 'D5')): hp(n, s24 + 0.15 + 0.28 * i, 0.38, 1.0)
    gl('A6', t_boop, 0.42, 1.4); hp('A5', t_boop, 0.75, 0.9); hp('A6', t_boop + 0.012, 0.48, 0.8)
    place(SF['fx'], tone(0.16, [(0, 620), (0.35, 1150), (1, 980)], [(0, 1), (0.2, .9), (1, 0)], (1, .12, .05)) * 0.085, t_boop, 0.05)
    t_g = T(24, 50)
    for i in range(9):
        f = 2300 + 260 * (i % 4) + 80 * i
        peep(t_g + 0.17 * i, f, f * 1.3, f * 1.08, 0.085, 0.50 - 0.02 * i, -0.1 + 0.03 * i)
    for j in range(5): gl(('A6', 'B6', 'C#7', 'B6', 'A6')[j], t_g + 0.05 + 0.24 * j, 0.14, 0.5)
    L = FILM - t_g
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], t_g - 0.05, L * 0.45, 0.62, 0.12, 0.35, [0.8, 1.0, 1.0], True)
    chord(['G2', 'B2', 'D3', 'G3', 'B3', 'E4'], t_g + L * 0.42, L * 0.30, 0.55, 0.12, 0.3, [0.9, 1.0, 0.8])
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'E4'], t_g + L * 0.70, L * 0.30 + 0.9, 0.52, 0.12, 0.9, [1.0, 0.8, 0.35])
    theme(['A4', 'D5', 'E5', 'F#5'], t_g, L * 0.17, L * 0.18, 0.8, horn_bass=['F#3', 'A3', 'B3', 'D4'])
    for j, n in enumerate(('D5', 'F#5', 'A5', 'D6', 'F#6', 'A6', 'D7')): hp(n, t_g + L * 0.70 + 0.06 * j, 0.40, 1.6)
    for n, dt in (('A6', 0), ('D7', 0.16)): gl(n, FILM - 0.9 + dt, 0.16, 1.8)
    shimmer([(0, 0.30), (T(22, 50), 0.30), (t_snz, 0.6), (T(22, 62), 0.0), (t_crash, 0.0), (t_pop, 0.5), (s24, 0.35), (t_boop, 0.6), (FILM, 0.35), (DUR, 0)])
    S.swell_pts = [(t_snz, 0.7, 0.14), (s24 + 0.9, 0.8, 0.10)]
    calm_wind(0.32)
    return dict(hb=None, focus=[(0, 1.0), (DUR, 1.0)])


# ================================================================= CLIP 3 : THE STARS
def clip3():
    s31, s32, s33, s34 = (START[i] for i in (31, 32, 33, 34))
    t_shoot0, t_shoot1 = T(31, 14), T(31, 30)
    t_fam = T(31, 36); b33 = T(33, 70); t_hes = T(33, 46)
    t_lub = [T(34, 86), T(34, 98)]
    # --- 31 : together (pad as in the original's last shot), shooting star, the family appears
    prog = [(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], 0.0, 1.5), (['B1', 'F#2', 'D3', 'F#3', 'B3'], 1.5, 1.1), (['G2', 'D3', 'G3', 'B3', 'D4'], 2.6, s32 - 2.6 + 0.2)]
    for nn, a, d in prog: chord(nn, a - 0.05, d, 0.40, 0.4, 0.5, [0.7, 1.0, 0.9])
    for i, n in enumerate(('A6', 'F#6', 'E6', 'D6', 'A5', 'F#5', 'E5', 'D5')):
        hp(n, t_shoot0 + (t_shoot1 - t_shoot0) * i / 7, 0.40, 0.8)
    whoosh(t_shoot0 - 0.05, t_shoot1 + 0.2, 0.45, -0.8, 0.7, 1800, 8000, 200, 0.6)
    fam = ['E5', 'F#5', 'A5', 'B5', 'A5', 'F#5', 'E5', 'D5']
    for i, n in enumerate(fam): gl(n, t_fam + 0.34 * i, 0.16 + 0.01 * i, 1.6); gl(re.sub(r'\d', lambda m: str(int(m[0]) + 1), n), t_fam + 0.34 * i + 0.17, 0.08, 1.2)
    ens(vtrem, 'str', 'violin', 'A5', t_fam, s32 - t_fam + 0.3, 0.30, 0.9, 0.3, [0.2, 0.8, 1.2])
    ens(vtrem, 'str', 'violin', 'E6', t_fam + 0.4, s32 - t_fam, 0.22, 0.9, 0.3, [0.2, 0.8, 1.2])
    # --- 32 : wonder; excited heartbeat of the star
    chord(['G2', 'D3', 'G3', 'B3', 'D4', 'F#4'], s32 - 0.05, 1.6, 0.50, 0.5, 0.4, [0.6, 1.0, 1.1])
    chord(['A2', 'E3', 'A3', 'D4', 'E4'], s32 + 1.55, s33 - s32 - 1.5, 0.48, 0.3, 0.4, [0.8, 1.0, 0.9])
    for i, n in enumerate(('E5', 'F#5', 'A5', 'B5', 'A5')):
        place(BUS['wood'], flute.note(midi(n), 0.42, 0.50, 0.06, 0.25), s32 + 0.25 + 0.55 * i, S.PAN['flute'])
    ens(horn, 'brass', 'horn', 'D4', s32, 2.8, 0.32, 0.6, 0.6, [0.5, 1.0, 0.7], 1)
    for f_ in (6, 16, 26, 36, 46, 56, 66): heartbeat(T(32, f_), 0.30)
    peep(T(32, 12), 1900, 2600, 2700, 0.24, 0.45, 0, 0.01)                      # "ooh"
    # --- 33 : ring of lights (circular harp), the star rises... hesitates (theme in MINOR, cello alone)... comes back: boop; theme in MAJOR as it goes
    ring = ['D4', 'F#4', 'A4', 'D5', 'A4', 'F#4']
    for i in range(14): hp(ring[i % 6], s33 + 0.08 + i * 0.20, 0.40, 1.0)
    chord(['D3', 'A3', 'D4'], s33, t_hes - s33, 0.35, 0.3, 0.3)
    for i, n in enumerate(('D5', 'E5', 'F#5', 'A5')): ens(violin, 'str', 'violin', n, T(33, 14) + 0.25 * i, 0.3, 0.45, 0.06, 0.2, None, 2)
    for n, t, d in (('A2', t_hes, 0.40), ('D3', t_hes + 0.38, 0.38), ('E3', t_hes + 0.74, 0.34), ('F3', t_hes + 1.06, 0.80)):
        ens(celloF, 'low', 'cello', n, t - 0.05, d, 0.75, 0.10, 0.30, [0.8, 1.0, 0.85])
    ens(bass, 'low', 'bass', 'D2', t_hes, 1.8, 0.5, 0.3, 0.5, None, 1)
    peep(T(33, 56), 2300, 2000, 1700, 0.24, 0.45, 0.0, 0.02)                    # "don't go..."
    whoosh(T(33, 58), b33 - 0.05, 0.35, 0.3, 0.0, 1500, 6000, 230, 0.7)
    gl('A6', b33, 0.42, 1.4); hp('A5', b33, 0.75, 0.9); hp('A6', b33 + 0.012, 0.48, 0.8)
    place(SF['fx'], tone(0.16, [(0, 620), (0.35, 1150), (1, 980)], [(0, 1), (0.2, .9), (1, 0)], (1, .12, .05)) * 0.085, b33, 0.05)
    peep(b33 + 0.12, 1750, 1980, 1900, 0.20, 0.42, -0.05, 0.03, 0.03)
    L = s34 - b33
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], b33 + 0.1, L * 0.55, 0.55, 0.3, 0.35, [0.7, 1.0, 1.05])
    chord(['G2', 'B2', 'D3', 'G3', 'B3', 'D4'], b33 + 0.1 + L * 0.55, L * 0.5, 0.55, 0.2, 0.4, [0.9, 1.1, 0.9])
    theme(['A4', 'D5', 'E5', 'F#5'], b33 + 0.35, 0.42, 0.44, 0.78, horn_bass=['F#3', 'A3', 'B3', 'D4'])
    sparkle(T(33, 84), 16, 0.010, 2400, 220, 0.07)
    # --- 34 : farewell. Theme broadened (horns + strings), then quiet; two twinkles = lub-dub
    c = [s34, s34 + 1.0, s34 + 2.0, s34 + 3.0]
    progc = [['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], ['F#2', 'C#3', 'E3', 'A3', 'C#4'], ['G2', 'D3', 'G3', 'B3', 'D4', 'F#4'], ['G2', 'D3', 'A#3', 'D4', 'E4']]
    for i, nn in enumerate(progc): chord(nn, c[i] - 0.05, 1.08, [0.72, 0.64, 0.66, 0.50][i], 0.2, 0.45, [0.9, 1.05, 0.9], i < 3)
    M = [('F#5', c[0], 0.5), ('A5', c[0] + 0.5, 0.45), ('C#6', c[1], 0.5), ('A5', c[1] + 0.5, 0.45), ('B5', c[2], 1.0), ('A#5', c[3], 1.0)]
    for n, t, d in M:
        ens(violinF, 'str', 'violin', n, t - 0.05, d + 0.07, 0.78, 0.08, 0.4, [0.9, 1.05, 0.95], 3)
        ens(hornF, 'brass', 'horn', re.sub(r'\d', lambda m: str(int(m[0]) - 2), n), t - 0.05, d + 0.05, 0.38, 0.12, 0.4, None, 1)
    end = c[3] + 1.0
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'E4'], end - 0.05, DUR - end, 0.42, 0.4, 1.0, [1.0, 0.8, 0.3])
    for i, n in enumerate(('D5', 'F#5', 'A5', 'D6', 'E6')): hp(n, end + 0.08 * i, 0.35, 2.0)
    for t in t_lub:
        heartbeat(t, 0.32); gl('A6', t, 0.30, 1.6); gl('D7', t + 0.25, 0.20, 1.4)
    peep(t_lub[1] + 0.45, 1750, 1950, 1850, 0.22, 0.38, 0, 0.03, 0.03)
    shimmer([(0, 0.35), (t_fam, 0.45), (s32, 0.6), (t_hes, 0.25), (b33, 0.6), (s34 + 2, 0.4), (FILM - 2, 0.1), (t_lub[0], 0.35), (DUR, 0)])
    S.swell_pts = [(t_fam + 1.2, 1.2, 0.10), (b33, 0.6, 0.10), (s34, 1.0, 0.18)]
    calm_wind(0.28)
    return dict()


# ================================================================= CLIP 4 : MOKA
def mpeep(t, f0, f1, f2, dur=0.12, g=0.42, pan=0.2, vib=0.0, rasp=0.03):
    """Moka's voice: a little higher, softer, breathier"""
    peep(t, f0 * 1.22, f1 * 1.22, f2 * 1.22, dur, g * 0.85, pan, vib, rasp)


def wsteps(shot, f0, steps, spf):
    return [T(shot, f0 + (i + 1) * spf - 0.4) for i in range(steps)]


def clip4():
    s41, s42, s43, s44 = (START[i] for i in (41, 42, 43, 44))
    # --- 41 : alone. B minor, a lonely oboe; curious harp blips when Moka peeks
    chord(['B1', 'F#2', 'B2', 'D3', 'F#3'], -0.05, 2.4, 0.36, 0.5, 0.5, [0.6, 1.0, 0.9])
    chord(['G1', 'D2', 'G2', 'B2', 'E3'], 2.3, s42 - 2.3 + 0.3, 0.34, 0.4, 0.5, [0.9, 1.0, 0.8])
    for n, t, d in (('F#4', 0.4, 0.7), ('E4', 1.15, 0.35), ('D4', 1.5, 0.35), ('C#4', 1.85, 0.9), ('B3', 2.9, 1.2)):
        place(BUS['wood'], oboe.note(midi(n), d, 0.42, 0.10, 0.3), t, -0.2)
    peep(T(41, 50), 1500, 1350, 1250, 0.30, 0.30, -0.25, 0.01, 0.06)                  # a sigh
    for i, n in enumerate(('A5', 'C#6')): hp(n, T(41, 22) + 0.09 * i, 0.30, 0.7)       # peek!
    for i, n in enumerate(('C#6', 'A5', 'E5')): hp(n, T(41, 44) + 0.05 * i, 0.26, 0.5)  # hide!
    gl('E6', T(41, 70), 0.16, 1.2); gl('A6', T(41, 78), 0.12, 1.2)
    rustle(T(41, 45), 0.25, 0.35, 0.35, 140)
    # --- 42 : tip-toe steps on pizzicato harp, a curious flute; Pip turns: "oh!"; a warm smile in G
    st = wsteps(42, 26, 8, 8.6)
    for i, t in enumerate(st):
        crunch(t, 0.30, 0.25, 500 + i, 0.10); hp(('D4', 'F#4', 'A4', 'F#4', 'G4', 'B4', 'A4', 'D5')[i], t, 0.32, 0.5)
    chord(['D2', 'A2', 'D3', 'F#3'], s42, 2.0, 0.32, 0.4, 0.4)
    for n, t, d in (('A4', 0.2, 0.25), ('B4', 0.5, 0.25), ('D5', 0.8, 0.5), ('E5', 1.6, 0.25), ('F#5', 1.9, 0.6)):
        place(BUS['wood'], flute.note(midi(n), d, 0.42, 0.04, 0.15), s42 + 0.9 + t, S.PAN['flute'])
    peep(T(42, 50), 1700, 2500, 2400, 0.16, 0.48, -0.25, 0.0, 0.05)                   # "oh!?"
    gl('B5', T(42, 52), 0.18, 1.0)
    chord(['G2', 'D3', 'G3', 'B3', 'D4'], T(42, 84), s43 - T(42, 84) + 0.2, 0.42, 0.5, 0.4, [0.7, 1.0, 0.9])
    ens(violin, 'str', 'violin', 'B4', T(42, 88), 1.2, 0.35, 0.3, 0.4, [0.6, 1.0, 0.9], 2)
    mpeep(T(42, 104), 1800, 2100, 2000, 0.12, 0.35, 0.25)                             # shy "hi"
    # --- 43 : hello, waves, giggles; then a light from above
    chord(['D2', 'A2', 'D3', 'F#3', 'A3'], s43 - 0.05, 2.5, 0.42, 0.3, 0.4, [0.8, 1.0, 0.9])
    peep(T(43, 12), 2200, 2900, 2700, 0.13, 0.50, -0.2); peep(T(43, 18), 2500, 3100, 2900, 0.10, 0.45, -0.2)   # "hi! hi!"
    for i, n in enumerate(('D5', 'E5', 'F#5', 'A5')): hp(n, T(43, 12) + 0.18 * i, 0.32, 0.8)
    mpeep(T(43, 42), 2000, 2400, 2300, 0.12, 0.40, 0.25); mpeep(T(43, 47), 2200, 2600, 2500, 0.10, 0.36, 0.25)
    for i in range(8):
        f = 2300 + 240 * (i % 4) + 60 * i
        (peep if i % 2 == 0 else mpeep)(T(43, 58) + 0.15 * i, f, f * 1.28, f * 1.08, 0.08, 0.46 - 0.02 * i, (-0.2 if i % 2 == 0 else 0.25))
    for j in range(5): gl(('A6', 'B6', 'C#7', 'B6', 'A6')[j], T(43, 58) + 0.05 + 0.22 * j, 0.12, 0.5)
    chord(['G2', 'D3', 'G3', 'B3', 'E4'], T(43, 56), T(43, 80) - T(43, 56), 0.40, 0.2, 0.3)
    ens(vtrem, 'str', 'violin', 'A5', T(43, 80), s44 - T(43, 80) + 0.4, 0.30, 0.9, 0.2, [0.2, 0.8, 1.3])
    ens(vtrem, 'str', 'violin', 'E6', T(43, 86), s44 - T(43, 86) + 0.4, 0.24, 0.9, 0.2, [0.2, 0.8, 1.3])
    for i, n in enumerate(('E5', 'A5', 'C#6', 'E6')): gl(n, T(43, 82) + 0.2 * i, 0.14, 1.4)
    peep(T(43, 94), 1900, 2600, 2700, 0.24, 0.40, -0.2, 0.01); mpeep(T(43, 97), 1900, 2600, 2700, 0.24, 0.36, 0.25, 0.01)   # "ooh"
    # --- 44 : the dance (circular harp, accelerating), crescendo, BURST
    t_land, t_b = T(44, 40), T(44, 114)
    fam = ['E5', 'F#5', 'A5', 'B5', 'A5', 'F#5', 'E5', 'D5']
    for i, n in enumerate(fam): gl(n, s44 + 0.12 + 0.20 * i, 0.15, 1.2)
    ring = ['D4', 'F#4', 'A4', 'D5', 'F#5', 'A5', 'F#5', 'D5']
    t = t_land; i = 0
    while t < t_b - 0.05:
        u = (t - t_land) / (t_b - t_land)
        hp(ring[i % 8], t, 0.28 + 0.2 * u, 0.6); i += 1
        t += 0.30 - 0.21 * u ** 0.8
    chord(['D2', 'A2', 'D3', 'F#3', 'A3'], s44, t_land - s44 + 0.2, 0.42, 0.4, 0.3)
    chord(['B1', 'F#2', 'B2', 'D3', 'F#3', 'A3'], t_land, 1.3, 0.48, 0.3, 0.3)
    chord(['G1', 'D2', 'G2', 'B2', 'D3', 'G3'], t_land + 1.25, 1.0, 0.55, 0.2, 0.2)
    chord(['A1', 'E2', 'A2', 'C#3', 'E3', 'A3', 'E4'], t_land + 2.2, t_b - t_land - 2.2, 0.62, 0.2, 0.05, [0.6, 1.0, 1.6])
    ens(vtrem, 'str', 'violin', 'E5', t_land, t_b - t_land, 0.40, 1.0, 0.02, [0.3, 0.8, 1.8])
    ens(ctrem, 'low', 'cello', 'A2', t_land + 1.0, t_b - t_land - 1.0, 0.42, 1.0, 0.02, [0.3, 0.8, 1.7])
    for j in range(6): whoosh(t_land + 0.45 * j, t_land + 0.45 * j + 0.5, 0.10 + 0.04 * j, -0.6, 0.6, 2000, 8000, 300 + j, 0.5)
    # BURST
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4', 'F#4', 'A4', 'D5'], t_b, DUR - t_b, 0.95, 0.01, 1.4, [1.3, 0.9, 0.6], True)
    ens(hornF, 'brass', 'horn', 'D4', t_b, 1.4, 0.7, 0.01, 0.8, None, 2)
    ens(hornF, 'brass', 'horn', 'A4', t_b, 1.4, 0.55, 0.01, 0.8, None, 2)
    whoosh(t_b - 0.05, t_b + 1.2, 1.0, 0.0, 0.0, 600, 9000, 400, 0.08)
    for i, n in enumerate(('D7', 'A6', 'F#6', 'D6', 'A5', 'F#5', 'D5', 'A4')): gl(n, t_b + 0.02 + 0.05 * i, 0.30, 1.6)
    sparkle(t_b + 0.1, 30, 0.013, 2600, 120, 0.04)
    shimmer([(0, 0.15), (s43, 0.2), (T(43, 80), 0.5), (t_land, 0.5), (t_b, 1.0), (DUR, 0.8)])
    S.swell_pts = [(t_b, 3.4, 0.22)]
    calm_wind(0.30)
    return dict()


# ================================================================= CLIP 5 : THE FAIRY WORLD
def clip5():
    s51, s52, s53, s54 = (START[i] for i in (51, 52, 53, 54))
    # --- 51 : out of the white: shimmering, growing tinkles, harp glissandi, wonder in D add9
    chord(['D2', 'A2', 'D3', 'E3', 'F#3', 'A3', 'E4'], -0.05, 2.6, 0.48, 0.5, 0.5, [0.8, 1.0, 0.9])
    chord(['G2', 'D3', 'G3', 'A3', 'B3', 'F#4'], 2.5, s52 - 2.5 + 0.3, 0.46, 0.4, 0.5, [0.9, 1.0, 0.9])
    gnotes = ['D5', 'E5', 'F#5', 'A5', 'B5', 'D6', 'E6', 'F#6', 'A6', 'B6', 'D7']
    for i, n in enumerate(gnotes): gl(n, 0.30 + 0.12 * i, 0.12, 1.6)
    for i, n in enumerate(gnotes[::-1]): hp(n, 1.7 + 0.06 * i, 0.30, 0.9)
    sparkle(0.2, 24, 0.010, 2600, 110, 0.08)
    peep(T(51, 34), 1800, 2500, 2600, 0.30, 0.42, -0.2, 0.01); mpeep(T(51, 40), 1800, 2500, 2600, 0.30, 0.40, 0.25, 0.01)   # "ooooh"
    for n, t, d in (('A4', 2.6, 0.5), ('D5', 3.1, 0.5), ('E5', 3.6, 0.4), ('F#5', 4.0, 0.9)):
        ens(violinF, 'str', 'violin', n, t - 0.05, d + 0.1, 0.55, 0.15, 0.4, [0.8, 1.0, 0.95], 3)
        place(BUS['wood'], flute.note(midi(n) + 12, d, 0.22, 0.05, 0.2), t - 0.03, S.PAN['flute'])
    # --- 52 : the firefly - playful flute that follows it; landing "ting"; giggles; off it goes
    LAND, OFF = T(52, 40), T(52, 54)
    chord(['D2', 'A2', 'D3', 'F#3', 'A3'], s52, 1.8, 0.38, 0.3, 0.4)
    for n, t, d in (('F#5', 0.00, 0.14), ('A5', 0.16, 0.14), ('G5', 0.32, 0.14), ('B5', 0.48, 0.30), ('A5', 0.85, 0.14), ('F#5', 1.0, 0.14), ('E5', 1.15, 0.40)):
        place(BUS['wood'], flute.note(midi(n), d, 0.48, 0.02, 0.10), s52 + 0.1 + t, 0.0)
    gl('A6', LAND, 0.30, 1.4); hp('A5', LAND, 0.5, 0.9)
    mpeep(LAND + 0.15, 2600, 2300, 2200, 0.10, 0.32, 0.25)
    chord(['G2', 'D3', 'G3', 'B3', 'D4'], LAND, OFF - LAND + 0.3, 0.40, 0.2, 0.3)
    for i in range(9):
        f = 2300 + 250 * (i % 4) + 70 * i
        (mpeep if i % 2 == 0 else peep)(OFF + 0.16 * i, f, f * 1.3, f * 1.08, 0.08, 0.46 - 0.02 * i, (0.25 if i % 2 == 0 else -0.2))
    whoosh(T(52, 58), T(52, 92), 0.30, 0.0, 0.8, 2500, 9000, 500, 0.4)
    for i, n in enumerate(('D6', 'E6', 'F#6', 'A6', 'B6')): gl(n, T(52, 60) + 0.12 * i, 0.12, 1.0)
    chord(['A2', 'E3', 'A3', 'C#4', 'E4'], OFF + 0.3, s53 - OFF, 0.40, 0.3, 0.4)
    # --- 53 : walking side by side - harp on both chicks' steps, the theme sings
    for i, t in enumerate(wsteps(53, 6, 10, 10.2)): hp(('D4', 'A4', 'F#4', 'A4')[i % 4], t, 0.28, 0.5); crunch(t, 0.16, -0.2, 600 + i, 0.08)
    for i, t in enumerate(wsteps(53, 10, 11, 9.0)): hp(('A4', 'D5', 'B4', 'D5')[i % 4], t, 0.22, 0.5); crunch(t, 0.13, 0.2, 650 + i, 0.08)
    L = s54 - s53
    chord(['D2', 'A2', 'D3', 'F#3', 'A3'], s53 - 0.05, L * 0.5, 0.48, 0.3, 0.3, [0.8, 1.0, 0.9])
    chord(['G2', 'D3', 'G3', 'B3', 'D4'], s53 + L * 0.5, L * 0.5 + 0.2, 0.48, 0.2, 0.3, [0.9, 1.0, 0.9])
    theme(['A4', 'D5', 'E5', 'F#5', 'A5', 'G5', 'F#5', 'E5'], s53 + 0.3, L / 8.4, L / 8.2, 0.72)
    for t in (T(53, 44), T(53, 96)): peep(t, 2400, 2900, 2700, 0.10, 0.36, -0.2); mpeep(t + 0.12, 2400, 2900, 2700, 0.10, 0.32, 0.25)
    # --- 54 : the tree; the star is born; lub-dub; the theme in full, then a tender ending
    BORN = T(54, 58); lub = [T(54, 84), T(54, 96)]
    chord(['B1', 'F#2', 'B2', 'D3', 'F#3', 'A3'], s54 - 0.05, BORN - s54, 0.48, 0.3, 0.2, [0.7, 1.0, 1.3])
    ens(vtrem, 'str', 'violin', 'F#5', s54, BORN - s54, 0.30, 0.8, 0.05, [0.3, 0.8, 1.5])
    for i, n in enumerate(('D5', 'F#5', 'A5', 'D6', 'F#6', 'A6', 'D7')): gl(n, BORN + 0.04 * i, 0.30, 1.8)
    sparkle(BORN, 22, 0.012, 2600, 140, 0.05)
    whoosh(BORN - 0.3, BORN + 0.8, 0.5, 0.0, 0.0, 1200, 9000, 600, 0.3)
    c = [BORN, BORN + 1.4, BORN + 2.6]
    progc = [['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], ['B1', 'F#2', 'B2', 'D3', 'F#3', 'B3'], ['G2', 'D3', 'G3', 'B3', 'D4', 'F#4']]
    for i, nn in enumerate(progc): chord(nn, c[i] - 0.05, 1.45, [0.78, 0.68, 0.66][i], 0.15, 0.45, [0.9, 1.05, 0.9], True)
    M = [('F#5', c[0], 0.7), ('A5', c[0] + 0.7, 0.65), ('B5', c[1], 0.6), ('A5', c[1] + 0.6, 0.6), ('D6', c[2], 1.2)]
    for n, t, d in M:
        ens(violinF, 'str', 'violin', n, t - 0.05, d + 0.07, 0.80, 0.08, 0.4, [0.9, 1.05, 0.95], 3)
        ens(hornF, 'brass', 'horn', re.sub(r'\d', lambda m: str(int(m[0]) - 2), n), t - 0.05, d + 0.05, 0.40, 0.12, 0.4, None, 1)
    for t in lub: heartbeat(t, 0.34); gl('A6', t, 0.28, 1.6); gl('D7', t + 0.25, 0.18, 1.4)
    end = c[2] + 1.2
    chord(['G2', 'D3', 'G3', 'B3', 'D4'], end - 0.05, 1.2, 0.48, 0.3, 0.6)
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'E4'], end + 1.1, DUR - end - 1.1, 0.44, 0.4, 1.2, [1.0, 0.8, 0.3])
    for i, n in enumerate(('D5', 'F#5', 'A5', 'D6', 'E6')): hp(n, end + 1.15 + 0.09 * i, 0.32, 2.0)
    mpeep(T(54, 118), 1700, 1900, 1800, 0.22, 0.32, 0.2, 0.03, 0.02); peep(T(54, 122), 1600, 1800, 1700, 0.22, 0.32, -0.2, 0.03, 0.02)
    shimmer([(0, 0.9), (2.0, 0.6), (s52, 0.4), (s53, 0.35), (BORN, 0.8), (FILM - 1, 0.4), (DUR, 0)])
    S.swell_pts = [(BORN, 1.6, 0.14)]
    calm_wind(0.18)
    return dict()


def perc():
    def swell(peak, dur, g):
        cy = 'samples/VSCO 1 Percussion/varMetal/Cymbals/susp/susp_hit_softmall_roll2_cresc.wav'
        from scipy.signal import resample
        x, sr = sf.read(cy, always_2d=True)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        x = resample(x, int(len(x) * SR / sr))
        ee = np.convolve(np.abs(x).max(1), np.ones(4800) / 4800, 'same'); ip = int(np.argmax(ee))
        a0 = max(0, ip - int(dur * SR)); y = x[a0:ip + int(1.5 * SR)].copy()
        tt = np.arange(len(y)) / SR - (ip - a0) / SR
        env = np.where(tt < 0, np.clip(1 + tt / dur, 0, 1) ** 1.8, np.exp(-np.maximum(tt, 0) * 2.6))
        y = y / np.abs(y).max() * env[:, None] * g; y[-2000:] *= np.linspace(1, 0, 2000)[:, None]
        place(BUS['perc'], y, peak - (ip - a0) / SR, 0.1)
    for p_ in getattr(S, 'swell_pts', []): swell(*p_)


def main():
    {2: clip2, 3: clip3, 4: clip4, 5: clip5}[CLIP]()
    perc()
    g = dict(str=1.10, low=0.85, wood=1.15, brass=0.80, harp=0.95, glock=0.95, piano=1.25, perc=0.90)
    send = dict(str=0.50, low=0.36, wood=0.55, brass=0.60, harp=0.52, glock=0.65, piano=0.45, perc=0.42)
    dry = sum(BUS[k] * g[k] for k in BUS)
    wet = hall(sum(BUS[k] * g[k] * send[k] for k in BUS), 2.3, 0.024, 3)
    music = Pedalboard([HighpassFilter(32), PeakFilter(320, -1.5, 0.8), PeakFilter(2600, -1.2, 0.8), HighShelfFilter(8500, 1.8, 0.7)])((dry + wet).astype(np.float32).T, SR).T
    voice = SF['voice'] + hall(SF['voice'], 1.1, 0.012, 9, 4200, 0.34)
    fx = SF['fx'] + hall(SF['fx'], 1.5, 0.015, 12, 5200, 0.24)
    heart = SF['heart'] + hall(SF['heart'], 1.0, 0.01, 15, 900, 0.18)
    tt = np.arange(N) / SR
    mix = music * 0.95 + SF['wind'] * 2.1 + fx * 1.0 + voice * 2.1 + heart * 0.9
    fade = np.interp(tt, [0, 0.12, FILM, DUR - 0.05], [0, 1, 1, 0]) ** 1.2
    mix = mix * fade[:, None]
    pre = mix / (np.abs(mix).max() + 1e-9)

    def lufs(x):
        y = sosfilt(butter(1, 1500, 'high', fs=SR, output='sos'), x, axis=0) * 0.58 + sosfilt(butter(2, 40, 'high', fs=SR, output='sos'), x, axis=0)
        b = int(.4 * SR); h = b // 4
        p = np.array([(y[i:i + b] ** 2).mean(0).sum() for i in range(0, len(y) - b, h)])
        L = -0.691 + 10 * np.log10(p + 1e-12); p = p[L > -70]
        r = -0.691 + 10 * np.log10(p.mean()) - 10
        p = p[-0.691 + 10 * np.log10(p) > r]
        return -0.691 + 10 * np.log10(p.mean())
    x = pre * 10 ** ((-17.0 - lufs(pre)) / 20)
    x = Pedalboard([Compressor(threshold_db=-17, ratio=1.7, attack_ms=25, release_ms=220)])(x.astype(np.float32).T, SR).T
    x = x * 10 ** ((-16.0 - lufs(x)) / 20)
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    ceil = 10 ** (-1.2 / 20); pk = np.abs(x).max(1); need = np.minimum(1, ceil / np.maximum(pk, 1e-9)); L_ = int(0.004 * SR)
    gr = np.minimum(uniform_filter1d(minimum_filter1d(need, 2 * L_ + 1), L_), need); x = x * gr[:, None]
    print('CLIP %d  %.2fs  LUFS %.1f  peak %.2f dBFS  max GR %.1f dB' % (CLIP, DUR, lufs(x), 20 * np.log10(np.abs(x).max()), 20 * np.log10(gr.min())))
    sf.write(f'mix_clip{CLIP}.wav', x, SR, subtype='PCM_24')


if __name__ == '__main__':
    main()
