"""KEEP WARM - sequels III.  blender -b -P film4.py -- <shot>
Clip 6 "The Campfire"   : shots 61-64  (the firefly lights a crystal fire; they sit, warm up, sparks rise to the stars)
Clip 7 "The Light Show" : shots 71-74  (a heart of stars, little planets, dancing crystals, an arrow pointing home)
Clip 8 "Going Home"     : shots 81-84  (Pip's star leads them back across the snow to a glowing igloo; asleep, together)
"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film as F
import film3 as F3
from film3 import *
import fairy as FY
import camp as CP

LEN4 = {61: 120, 62: 120, 63: 108, 64: 132, 71: 120, 72: 132, 73: 108, 74: 120, 81: 108, 82: 120, 83: 120, 84: 132}
F.LEN.update(LEN4)
CLIPS = {6: (61, 62, 63, 64), 7: (71, 72, 73, 74), 8: (81, 82, 83, 84)}

FIRE = np.array([0.0, -0.10])
P6, M6 = np.array([-0.64, 0.95]), np.array([0.64, 1.00])
HP6, HM6 = 20.0, -20.0
CAMP_C = np.array([0.0, 0.45])


def camp_clear(x, y):
    if math.hypot(x - CAMP_C[0], y - CAMP_C[1]) < 2.1: return True
    if -1.0 < x < 1.0 and y < -1.0 and y > -5.5: return True        # keep the lens side clear
    if abs(x - TREE_AT[0]) < 1.2 and 1.5 < y < TREE_AT[1] + 1.0: return True
    for (cx, cy, s, h) in CRYSTALS:
        if math.hypot(x - cx, y - cy) < s * 0.35: return True
    return False


def camp_base(shot, cam, look, half=40, rmin=0.8, flowers=560, tree=True, avoid=camp_clear):
    c = night_base(shot, cam, look, half=half, rmin=rmin, sparkle=2.6)
    fairy_aurora(c)
    c.fl = FY.build_flowers(c.env, flowers, 0.6, 9.5, g0, avoid=avoid, seed=5)
    c.cry, c.crylights = FY.build_crystals(c.env, CRYSTALS, g0)
    c.tree = None; c.tips = None
    if tree: c.tree, c.tips = FY.build_tree(c.env, TREE_AT, g0)
    return c


def gz_(p): return float(g0([p[0]], [p[1]])[0])


def campfire(c):
    c.fire = CP.build_fire(c, FIRE, gz_(FIRE))
    return c.fire


def sit_pose(ck, k, K, sit, sg=1):
    """penguin sit: drop onto the belly (shape key + body lowered), feet stay planted"""
    ck.set(sit=sit, bob=-0.066 * sit)


def warm_light(c, cp, glowpos, glow, key_from=None, eye_at=None, fill=120, rim=360, aur=1.0, cry=0.8, flg=0.8, prox=None, atm_start=8.0):
    fairy_light(c, cp, glowpos, glow, key_from=key_from, eye_at=eye_at, fill=fill, rim=rim, aur=aur, cry=cry, flg=flg, prox=prox, atm_start=atm_start)


# ============================================================================ CLIP 6 : THE CAMPFIRE
HP, HM = 8.0, -8.0          # seated headings (slightly turned in, toward the fire)


def seated(c, who, root, H, sit):
    stand(c, who, root, H)
    ckx = c.ck if who is None else who.ck
    ckx.set(sit=sit, bob=-0.066 * sit)


def fire_glowpos(k):
    return np.tile(np.array([FIRE[0], FIRE[1], gz_(FIRE) + 0.45]), (k.n, 1))


# shot 61 : the firefly leads them into a clearing; it dives into a ring of stones... and lights a crystal fire
IGN = 80.0


def shot61():
    cam0 = np.array([0.25, -4.7, 1.15])
    c = camp_base(61, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    ps, ms = np.array([-0.70, 3.05]), np.array([0.70, 3.15])
    Hp_, Hm_ = heading_to(ps, P6), heading_to(ms, M6)
    wp = walk(k, ps, Hp_, float(np.linalg.norm(P6 - ps)), 4, 7, 9.0, ground=g0, roll=6.0, lift=0.07)
    wm = walk(k, ms, Hm_, float(np.linalg.norm(M6 - ms)), 7, 7, 9.2, lat=(0.205 * MS, 0.205 * MS), ground=g0, roll=6.0, lift=0.06, first='R')
    mid = (wp['root'] + wm['root']) / 2
    # firefly : leads in front of them, hovers over the stones, dives in
    lead = np.column_stack([mid, np.zeros(k.n)]) + np.array([0.0, -1.0, 1.35])
    lead = lead + np.stack([0.18 * np.sin(k.t * 2.6), 0.10 * np.cos(k.t * 2.1), 0.10 * np.sin(k.t * 3.7)], -1)
    over = np.array([FIRE[0], FIRE[1], 0.95]) + np.stack([0.25 * np.sin(k.t * 4.0), 0.18 * np.cos(k.t * 4.0), 0.06 * np.sin(k.t * 7)], -1)
    dive = np.array([FIRE[0], FIRE[1], gz_(FIRE) + 0.12])
    w1 = sstep(58, 68, k.f)[:, None]; w2 = sstep(IGN - 7, IGN, k.f)[:, None]
    fp = lead * (1 - w1) + over * w1
    fp = fp * (1 - w2) + dive * w2
    fo, flo = orb(c, 'Firefly', (1.0, 0.82, 0.45), 7.0)
    bake(fo, 'location', k.bf, fp)
    alive = 1 - sstep(IGN - 1, IGN + 1, k.f)
    pulse = (1 + 0.25 * np.sin(k.t * 9)) * alive + 0.001
    bake(fo, 'scale', k.bf, np.stack([pulse] * 3, -1)); bake(flo.data, 'energy', k.bf, 7.0 * pulse)
    lvl = K((1, 0), (IGN - 1, 0), (IGN + 2, 0.6), (IGN + 9, 1.3), (IGN + 24, 1.0), (120, 1.0))
    flare = np.exp(-((k.f - IGN - 4) / 4.0) ** 2) * 1.2
    fire = campfire(c); CP.animate_fire(c, fire, lvl, flare=flare)
    FY.sparkle_burst(c, np.array([FIRE[0], FIRE[1], gz_(FIRE) + 0.25]), IGN, n=600, speed=1.5, seed=31, name='SparkIgn', strength=12.0, life=2.4, grav=-0.15,
                     cols=[np.array(x) for x in ((1.0, 0.55, 0.12), (1.0, 0.8, 0.35), (1.0, 0.35, 0.08), (1.0, 0.9, 0.6))])
    for who, ckx, wk, H, sg, f0 in ((None, ck, wp, Hp_, 1, 4), (m, m.ck, wm, Hm_, -1, 7)):
        ckx.set(heading=H, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
        ckx.feet = wk['feet']
        root3 = np.column_stack([wk['root'], np.zeros(k.n)])
        yw = np.clip(yaw_to(wk['root'], H, fp), -40, 40)
        b = IGN
        ckx.set(roll=wk['roll'], twist=wk['twist'], squash=wk['squash'] * K((1, 1), (b, 1), (b + 2, 0.94), (b + 7, 1.03), (b + 12, 1)), bob=wk['bob'],
                lean=K((1, 3), (60, 2), (b, 2), (b + 3, -6), (b + 14, 2), (120, 1)),
                hpitch=K((1, -8), (50, -6), (66, 4), (b - 2, 12), (b + 4, 2), (b + 14, 6), (120, 4)) - 0.3 * wk['bob'] * 60,
                hyaw=yw * 0.6 - wk['twist'] * 0.4, hroll=-wk['roll'] * 0.5 + K((1, 3 * sg), (b + 14, 6 * sg), (120, 8 * sg)),
                up=K((1, 1.0), (b, 1.0), (b + 2, 1.4), (b + 12, 1.3), (120, 1.1)), cheek=K((1, 0.5), (b, 0.4), (b + 16, 0.9), (120, 0.9)),
                jaw=K((1, 6), (b - 2, 6), (b + 3, 14), (b + 16, 12), (120, 10)),
                squint=K((b - 1, 0), (b + 2, 0.8), (b + 10, 0)),
                lidU=K((1, 54), (b + 10, 58)), lidD=K((1, -44), (b + 10, -48)),
                blink=K((b - 0.5, 0), (b + 1, 1), (b + 4, 1), (b + 7, 0)) + K((30 + 5 * sg, 0), (32 + 5 * sg, 1), (35 + 5 * sg, 0)),
                abdL=K((1, 12), (b, 12), (b + 2, 50), (b + 10, 30), (120, 18)), abdR=K((1, 12), (b, 12), (b + 2, 50), (b + 10, 30), (120, 18)),
                fwdL=K((1, 4), (b + 2, 20), (120, 8)) + wk['twist'] * 1.2, fwdR=K((1, 4), (b + 2, 20), (120, 8)) - wk['twist'] * 1.2,
                windx=k.const(-0.004), flutter=k.const(0.02), furpuff=K((b, 0.006), (b + 2, 0.03), (b + 14, 0.008)))
        happy_eyes(ckx, K, 100 + 2 * sg, 160)
        curls(ckx, k, 1.0)
        breathing(view(c, who), 0.9, 0.25); follow_through(view(c, who)); ckx.bake_all()
        ckx.aim_eyes(fp * alive[:, None] + fire_glowpos(k) * (1 - alive[:, None]), weight=1.0, conv=0.4, maxyaw=15, maxpitch=16)
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    e = smooth(sstep(-4, 124, k.f), 6)[:, None]
    cp = cam0 + np.array([-0.05, 0.55, -0.05]) * e
    tg = np.array([0.0, 1.6, 0.95]) * (1 - e) + np.array([0.0, 0.9, 0.82]) * e
    c.focus_pt = np.array([0.0, 1.0, 0.9])
    camera(c, cp, tg, k.const(28), np.column_stack([mid, np.full(k.n, 1.0)]), k.const(2.6))
    hide_star(c)
    warm_light(c, cp, fire_glowpos(k), 0.6 * np.minimum(lvl, 1.2), key_from=np.array([1.5, -5.0, 3.6]), eye_at=np.array([0.6, -5.0, 3.5]), fill=140)
    fairy_motes(c, (0, 1), 5.5, 420)
    return c


# shot 62 : they sit by the fire and hold their flippers to the warmth. Moka shivers; Pip leans close. Warm.
def shot62():
    cam0 = np.array([0.1, -3.7, 0.95])
    c = camp_base(62, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    sitv = K((1, 0), (10, 0), (28, 0.42), (120, 0.42))
    seated(c, None, P6, HP, sitv); seated(c, m, M6, HM, sitv)
    fire = campfire(c); CP.animate_fire(c, fire, k.const(1.0))
    shiv = K((36, 0), (42, 1), (66, 1), (74, 0))
    sh = np.sin(k.t * 2 * math.pi * 7.5) * shiv
    lean = K((1, 0), (58, 0), (76, 1), (120, 1))
    warm = K((1, 0), (26, 0), (40, 1), (120, 1))
    wig = np.sin(k.t * 2 * math.pi * 1.1) * warm
    # Pip
    ck.set(lean=K((1, 2), (10, 6), (28, 0), (120, 1)), roll=4 * lean, hroll=K((1, 4), (50, 2), (58, 8), (76, 10), (120, 10)),
           hyaw=K((1, 0), (46, 0), (54, 26), (70, 18), (82, 6), (120, 4)), hpitch=K((1, 6), (28, 10), (46, 8), (54, 2), (90, 6), (120, 6)),
           up=K((1, 0.9), (54, 1.2), (70, 0.8)), sad=K((46, 0), (52, 0.4), (60, 0)), cheek=K((1, 0.5), (76, 0.9), (120, 1.0)),
           jaw=K((1, 6), (52, 4), (76, 9), (120, 8)),
           abdL=K((1, 12), (26, 14), (40, 24), (60, 24), (74, 40), (120, 34)), abdR=K((1, 12), (26, 14), (40, 26), (120, 26)) + 3 * wig,
           fwdL=K((1, 4), (26, 6), (40, 34), (60, 34), (74, 16), (120, 18)), fwdR=K((1, 4), (26, 6), (40, 36), (120, 36)) + 4 * wig,
           blink=K((18, 0), (20, 1), (23, 0)) + K((44, 0), (46, 1), (49, 0)), windx=k.const(-0.004), flutter=k.const(0.02))
    happy_eyes(ck, K, 84, 160)
    curls(ck, k, 1.0)
    breathing(c, 0.7, 0.3); follow_through(c); ck.bake_all()
    mk = m.ck
    mk.set(lean=K((1, 2), (12, 6), (30, 0), (120, 1)), roll=-8 * lean, swayx=0.007 * sh,
           hroll=K((1, -4), (60, -6), (76, -12), (120, -12)) + 2.5 * sh, hyaw=K((1, 0), (60, 0), (74, -14), (120, -10)),
           hpitch=K((1, 6), (28, 10), (36, 14), (66, 14), (76, 8), (120, 6)),
           sad=K((34, 0), (40, 0.5), (66, 0.5), (74, 0)), squint=K((36, 0), (40, 0.4), (66, 0.4), (72, 0)),
           up=K((1, 0.8), (40, 0.4), (72, 0.9)), cheek=K((1, 0.4), (76, 1.0), (120, 1.0)),
           jaw=K((1, 5), (38, 2), (66, 2), (78, 8), (120, 7)) + 1.5 * np.abs(sh),
           abdL=K((1, 12), (26, 14), (36, 8), (68, 8), (80, 22), (120, 22)), abdR=K((1, 12), (26, 14), (36, 8), (68, 8), (80, 24), (120, 24)) + 3 * wig,
           fwdL=K((1, 4), (26, 6), (36, 28), (68, 28), (80, 34), (120, 34)) + 2 * sh, fwdR=K((1, 4), (26, 6), (36, 28), (68, 28), (80, 36), (120, 36)) - 2 * sh + 4 * wig,
           furpuff=K((34, 0.006), (40, 0.028), (66, 0.028), (76, 0.008)), flutter=K((1, 0.02), (40, 0.05), (66, 0.05), (76, 0.02)),
           blink=K((26, 0), (28, 1), (31, 0)), windx=k.const(-0.004))
    happy_eyes(mk, K, 82, 160)
    curls(mk, k, 1.0)
    breathing(view(c, m), 0.9, 0.3); follow_through(view(c, m)); mk.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    gp = fire_glowpos(k) - np.array([0, 0, 0.25])
    lk_p = K((1, 0), (46, 0), (52, 1), (70, 1), (80, 0))[:, None]
    ck.aim_eyes(gp * (1 - lk_p) + hm_ * lk_p, weight=1.0, conv=0.4, maxyaw=15, maxpitch=16)
    lk_m = K((1, 0), (70, 0), (76, 1), (84, 1), (90, 0))[:, None]
    mk.aim_eyes(gp * (1 - lk_m) + hp_ * lk_m, weight=1.0, conv=0.4, maxyaw=15, maxpitch=16)
    mid = (hp_ + hm_) / 2
    e = smooth(sstep(-4, 124, k.f), 6)[:, None]
    cp = cam0 + np.array([0.0, 0.45, -0.02]) * e
    tg = smooth(mid, 8) * np.array([1, 1, 0]) + np.array([0, 0, 0.82])
    c.focus_pt = mid[0]
    camera(c, cp, tg, k.const(34), mid, k.const(2.4))
    hide_star(c)
    warm_light(c, cp, fire_glowpos(k), k.const(0.6), key_from=np.array([1.5, -5.0, 3.6]), eye_at=np.array([0.4, -4.0, 2.4]), fill=110)
    fairy_motes(c, (0, 1), 5.0, 380)
    return c


# shot 63 : close: their faces in the firelight. A swirl of sparks lifts off... their eyes follow it up to the sky
SW = 34.0


def shot63():
    cam0 = np.array([0.05, -2.95, 0.82])
    c = camp_base(63, cam0, 180, half=34, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    sitv = k.const(0.42)
    seated(c, None, P6, HP, sitv); seated(c, m, M6, HM, sitv)
    fire = campfire(c)
    flare = 0.9 * np.exp(-((k.f - SW) / 5.0) ** 2)
    CP.animate_fire(c, fire, k.const(1.0), flare=flare)
    base = np.array([FIRE[0], FIRE[1], gz_(FIRE) + 0.4])
    FY.sparkle_burst(c, base, SW, n=420, speed=0.55, seed=41, name='SparkSwirl', strength=13.0, life=4.5, grav=-0.45, size=(0.004, 0.010),
                     cols=[np.array(x) for x in ((1.0, 0.55, 0.12), (1.0, 0.8, 0.35), (1.0, 0.4, 0.1), (1.0, 0.92, 0.6))])
    # where the swirl is (for eyes / camera): rises ~ like the burst's centre
    T = np.maximum((k.f - SW) / 24.0, 0)
    sz = base[2] + 0.45 * (T - (1 - np.exp(-1.6 * T)) / 1.6) / 1.0 + 0.0
    sw = np.stack([np.full(k.n, FIRE[0]), np.full(k.n, FIRE[1]), base[2] + 0.45 * (T - (1 - np.exp(-1.6 * T)) / 1.6)], -1)
    up = sstep(SW, SW + 50, k.f)
    for who, ckx, sg in ((None, ck, 1), (m, m.ck, -1)):
        ckx.set(roll=(2 if who is None else -5) * k.const(1), lean=K((1, 1), (SW, 1), (SW + 30, -4), (108, -6)),
                hroll=K((1, (10 if who is None else -12)), (SW, (8 if who is None else -10)), (SW + 40, 4 * sg), (108, 2 * sg)),
                hyaw=K((1, 4 * sg), (SW, 2 * sg), (SW + 30, 0)), hpitch=K((1, 8), (SW, 8), (SW + 20, -6), (SW + 50, -26), (108, -32)) + k.drift(1.0, 0.3, 3 + sg),
                up=K((1, 0.9), (SW, 0.9), (SW + 10, 1.3), (108, 1.3)), cheek=K((1, 1.0), (SW, 0.9), (SW + 20, 0.5), (108, 0.7)),
                jaw=K((1, 8), (SW, 8), (SW + 12, 13), (108, 12)),
                abdL=k.const(20), abdR=k.const(22), fwdL=K((1, 30), (SW + 10, 30), (SW + 40, 12)), fwdR=K((1, 32), (SW + 10, 32), (SW + 40, 12)),
                lidU=K((1, 52), (SW + 10, 60)), lidD=K((1, -44), (SW + 10, -50)),
                blink=K((60 + 4 * sg, 0), (62 + 4 * sg, 1), (65 + 4 * sg, 0)), windx=k.const(-0.004), flutter=k.const(0.02))
        happy_eyes(ckx, K, -10, SW - 6)
        curls(ckx, k, 1.0)
        breathing(view(c, who), 0.7, 0.3); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    look = sw * up[:, None] + fire_glowpos(k) * (1 - up[:, None])
    ck.aim_eyes(look, weight=1.0, conv=0.35, maxyaw=15, maxpitch=17)
    m.ck.aim_eyes(look, weight=1.0, conv=0.35, maxyaw=15, maxpitch=17)
    mid = (hp_ + hm_) / 2
    e = smooth(sstep(SW + 6, 108, k.f), 6)[:, None]
    cp = cam0 * (1 - e) + np.array([0.05, -3.2, 0.62]) * e
    tg = (mid + np.array([0, 0, -0.04])) * (1 - e) + np.array([0.0, 1.2, 2.5]) * e
    c.focus_pt = mid[0]
    camera(c, cp, tg, 40 * (1 - e[:, 0]) + 30 * e[:, 0], mid, k.const(2.4))
    hide_star(c)
    warm_light(c, cp, fire_glowpos(k), k.const(0.6), key_from=np.array([1.5, -5.0, 3.6]), eye_at=np.array([0.2, -3.5, 2.0]), fill=100, aur=K((1, 1.0), (108, 1.4)))
    fairy_motes(c, (0, 1), 4.0, 300)
    return c


# shot 64 : from behind them: the sparks fade among the stars... and the stars answer. The family comes down. Pip's star too.
def shot64():
    cam0 = np.array([0.35, 4.4, 1.30])
    c = camp_base(64, cam0, 0.0, half=42)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    sitv = k.const(0.42)
    seated(c, None, P6, HP, sitv); seated(c, m, M6, HM, sitv)
    fire = campfire(c); CP.animate_fire(c, fire, k.const(1.0))
    ARR = 96.0
    C0 = np.array([FIRE[0], FIRE[1] - 0.2, 2.35])
    fam = family(c, 10); n = len(fam)
    rng = np.random.default_rng(64)
    lp = []
    for i, (o, lo) in enumerate(fam):
        a = 2 * math.pi * i / n
        th = a + 0.25 * k.t
        ring = C0 + np.stack([1.45 * np.cos(th), 1.0 * np.sin(th), 0.25 * np.sin(2 * th + i)], -1)
        start = np.array([rng.uniform(-10, 10), rng.uniform(-30, -22), rng.uniform(7, 11)])
        u = sstep(6 + i * 3.0, ARR - 10 + i * 1.5, k.f)[:, None]
        sw = (1 - u) * 1.4
        p = start * (1 - u) + ring * u + np.stack([sw[:, 0] * np.sin(k.t * 1.3 + i), 0 * k.t, sw[:, 0] * np.cos(k.t * 1.1 + i)], -1)
        tw = 0.3 + 0.9 * sstep(6 + i * 3, 30 + i * 3, k.f)
        gl = tw * (1.3 + 0.2 * np.sin(k.t * (3 + i * .4) + i))
        anim_obj(c, o, p, np.stack([k.f * (4 + i), k.f * 3, k.const(20 * i)], -1), np.full(k.n, 0.85 + 0.1 * (i % 3)), gl, i * 1.3, lo, 4.0)
        lp.append(p)
    # Pip's star leaves the top of the tree (behind us) and flies over to join them, at the centre
    tips = c.tips
    top = np.array([TREE_AT[0], TREE_AT[1], tips[:, 2].max() + 0.45])
    u = sstep(52, 112, k.f)[:, None]
    ctr = C0 + np.array([0, 0, 0.35])
    arc = top * (1 - u) + ctr * u + np.array([0, 0, 1.2]) * (4 * u * (1 - u))
    pos = arc + np.stack([0 * k.t, 0 * k.t, 0.04 * np.sin(k.t * 2)], -1)
    glow = K((1, 1.3), (110, 1.3), (118, 2.2), (132, 1.8))
    star_anim(c, pos, np.stack([k.const(-80), k.f * 4, k.const(0)], -1), glow, np.tile(np.array([1.6, 1.6, 1.6]), (k.n, 1)), e_out=50.0)
    FY.sparkle_burst(c, ctr, 114, n=500, speed=1.4, seed=64, name='SparkJoin', strength=11.0, life=2.4, grav=0.05)
    cen = np.mean(np.array(lp), 0)
    for who, ckx, root, H, sg in ((None, ck, P6, HP, 1), (m, m.ck, M6, HM, -1)):
        yw = np.clip(yaw_to(root, H, cen), -35, 35)
        ckx.set(roll=(4 if who is None else -8) * k.const(1), lean=K((1, -2), (60, -6), (132, -6)),
                hpitch=K((1, -10), (30, -20), (70, -30), (110, -36), (132, -34)),
                hyaw=yw * 0.5 + K((1, 0), (100, 0), (112, 22 * sg), (124, 26 * sg), (132, 24 * sg)) * (1 if who is None else 1),
                hroll=K((1, 6 * sg), (60, 2 * sg), (112, 10 * sg), (132, 12 * sg)),
                up=K((1, 0.9), (30, 1.3), (132, 1.3)), jaw=K((1, 6), (30, 12), (132, 12)), cheek=K((1, 0.6), (110, 0.9)),
                abdL=K((1, 18), (132, 20)) + (K((1, 0), (60, 0), (70, 40), (92, 40), (100, 0)) if who is None else 0),
                abdR=k.const(20), fwdL=K((1, 12), (132, 12)) + (K((1, 0), (60, 0), (70, 60), (92, 60), (100, 0)) if who is None else 0), fwdR=k.const(12),
                blink=K((40 + 5 * sg, 0), (42 + 5 * sg, 1), (45 + 5 * sg, 0)), windx=k.const(-0.004), flutter=k.const(0.02))
        curls(ckx, k, 1.0)
        breathing(view(c, who), 0.7, 0.3); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    e = smooth(sstep(-6, 136, k.f), 6)[:, None]
    cp = cam0 * (1 - e) + np.array([0.30, 4.65, 1.45]) * e
    tg = np.array([0.0, -2.0, 2.2]) * (1 - e) + np.array([0.0, -2.4, 2.9]) * e
    c.focus_pt = np.array([0.0, 0.2, 1.6])
    camera(c, cp, tg, k.const(24), np.tile(np.array([0.0, 0.8, 1.1]), (k.n, 1)), k.const(4.0))
    warm_light(c, cp, fire_glowpos(k), k.const(0.6), key_from=np.array([2.5, 5.0, 3.0]), fill=230, aur=K((1, 1.1), (132, 1.4)))
    rays_on(c, pos, cp, glow * u[:, 0], 0.04)
    fairy_motes(c, (0, 0), 5.0, 380)
    return c


# ============================================================================ CLIP 7 : THE LIGHT SHOW
HC = np.array([0.0, 2.3, 3.05])          # centre of the heart of stars
RING64 = np.array([FIRE[0], FIRE[1] - 0.2, 2.35])


def heart_pts(n=11, w=1.05, h=1.0):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3 / 16 * w
    z = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 16 * h
    return np.stack([x, np.zeros(n), z], -1) + HC


def ring64(k, i, n=10):
    th = 2 * math.pi * i / n + 0.25 * (k.t + 5.5)
    return RING64 + np.stack([1.45 * np.cos(th), 1.0 * np.sin(th), 0.25 * np.sin(2 * th + i)], -1)


def sky_wheel(k, i, n, r=2.6, z=3.9, spd=0.18, c0=(0.0, 1.0)):
    th = 2 * math.pi * i / n + spd * k.t
    return np.stack([c0[0] + r * np.cos(th), c0[1] + 0.8 * r * np.sin(th), z + 0.3 * np.sin(2 * th + i)], -1)


def seated_pair(c, m, sitv):
    seated(c, None, P6, HP, sitv); seated(c, m, M6, HM, sitv)


# shot 71 : the stars draw a heart above them, line by line. Lub-dub: it beats.
BEATS71 = [(88, 1.0), (100, 0.8)]


def shot71():
    cam0 = np.array([0.0, -3.75, 0.55])
    c = camp_base(71, cam0, 180, half=44)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    seated_pair(c, m, k.const(0.42))
    fire = campfire(c); CP.animate_fire(c, fire, k.const(1.0), flare=0.5 * k.pulse(BEATS71, 1.6))
    H = heart_pts(11, 1.45, 1.35)
    fam = family(c, 10)
    beat = k.pulse(BEATS71, 1.6)
    pts = []
    order = list(range(1, 11))      # family on points 1..10 ; Pip's star on point 0 (the notch)
    for j, (o, lo) in enumerate(fam):
        tgt = H[order[j]]
        u = sstep(2 + j * 2.0, 34 + j * 2.0, k.f)[:, None]
        p = ring64(k, j) * (1 - u) + tgt * u + np.stack([0.015 * np.sin(k.t * 2 + j), 0 * k.t, 0.015 * np.cos(k.t * 1.7 + j)], -1) * u
        gl = (1.4 + 0.2 * np.sin(k.t * (3 + j * .4) + j)) * (1 + 1.3 * beat)
        anim_obj(c, o, p, np.stack([k.f * (3 + j), k.f * 2, k.const(20 * j)], -1), (0.8 + 0.08 * (j % 3)) * (1 + 0.25 * beat), gl, j * 1.3, lo, 4.0)
        pts.append(p)
    u = sstep(4, 40, k.f)[:, None]
    pos = (RING64 + np.array([0, 0, 0.35])) * (1 - u) + H[0] * u + np.array([0, 0, 0.6]) * (4 * u * (1 - u))
    glow = (1.6 + 2.0 * beat)
    star_anim(c, pos, np.stack([k.const(-80), k.f * 3, k.const(0)], -1), glow, np.stack([1.4 * (1 + 0.3 * beat)] * 3, -1), e_out=45.0)
    allp = [pos] + pts            # index = heart point
    # lines, drawn one after the other around the heart
    bm = []
    for j in range(11):
        a, b = allp[j], allp[(j + 1) % 11]
        o = CP.beam(c, f'HeartLine{j}', (1.0, 0.78, 0.55), 10.0, 0.007)
        g0_ = 44 + j * 3.2
        CP.set_beam(c, o, a, b, sstep(g0_, g0_ + 5, k.f), thick=1 + 0.8 * beat)
        bm.append(o)
    nt = bpy.data.materials['BeamM_HeartLine0'].node_tree
    for j in range(11):
        o = bm[j]; o.material_slots[0].material = bpy.data.materials['BeamM_HeartLine0']
    bake(nt, 'nodes["E"].inputs[1].default_value', k.bf, 10.0 * (1 + 2.0 * beat))
    for j, (f_, a_) in enumerate(BEATS71):
        FY.sparkle_burst(c, H, f_, n=500, speed=0.9, seed=70 + j, name=f'SparkHeart{j}', strength=11.0, life=1.8, grav=0.03)
    for who, ckx, root, H_, sg in ((None, ck, P6, HP, 1), (m, m.ck, M6, HM, -1)):
        tl = 70 + (8 if who is None else 0)
        ckx.set(roll=(2 if who is None else -4) * k.const(1), lean=K((1, -2), (40, -6), (120, -5)),
                hpitch=K((1, -22), (30, -30), (tl - 2, -32), (tl + 6, -14), (tl + 16, -14), (tl + 24, -30), (120, -30)) + k.drift(1.0, 0.3, 7 + sg),
                hyaw=K((1, 0), (tl, 0), (tl + 6, 20 * sg), (tl + 16, 20 * sg), (tl + 24, 4 * sg), (120, 0)),
                hroll=K((1, 4 * sg), (tl, 6 * sg), (tl + 6, 14 * sg), (120, 8 * sg)),
                up=K((1, 1.2), (120, 1.3)), jaw=K((1, 10), (tl, 12), (tl + 8, 8), (120, 10)), cheek=K((1, 0.5), (tl + 6, 1.0), (120, 1.0)),
                abdL=k.const(18), abdR=k.const(18), fwdL=k.const(10), fwdR=k.const(10),
                lidU=K((1, 58), (120, 60)), lidD=k.const(-48),
                blink=K((24 + 6 * sg, 0), (26 + 6 * sg, 1), (29 + 6 * sg, 0)), windx=k.const(-0.004), flutter=k.const(0.02))
        happy_eyes(ckx, K, tl + 6, tl + 15)
        curls(ckx, k, 1.0)
        breathing(view(c, who), 0.7, 0.3); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    for ckx, other, tl in ((ck, hm_, 78), (m.ck, hp_, 70)):
        w = K((1, 0), (tl + 2, 0), (tl + 6, 1), (tl + 16, 1), (tl + 22, 0))[:, None]
        ckx.aim_eyes(HC * (1 - w) + other * w, weight=1.0, conv=0.3, maxyaw=15, maxpitch=17)
    e = smooth(sstep(-6, 124, k.f), 6)[:, None]
    cp = cam0 + np.array([0.0, 0.3, 0.05]) * e
    tg = np.array([0.0, 1.5, 1.95]) * (1 - e) + np.array([0.0, 1.6, 2.15]) * e
    c.focus_pt = np.array([0.0, 1.0, 1.1])
    camera(c, cp, tg, k.const(22), np.tile(np.array([0.0, 1.2, 1.4]), (k.n, 1)), k.const(4.0))
    warm_light(c, cp, np.tile(HC, (k.n, 1)), 0.4 + 0.5 * beat, key_from=np.array([1.5, -5.0, 2.6]), eye_at=np.array([0.3, -4.0, 1.4]), fill=120, aur=K((1, 1.2), (120, 1.5)))
    fairy_motes(c, (0, 1), 5.5, 400)
    return c


# shot 72 : little planets bloom out of the fire and orbit around them. The ringed one comes to say hello: boop!
PL_SPEC = [('PlanetA', 0.15, (0.35, 0.12, 0.85), (0.85, 0.30, 0.65), (1.5, 2.4, (1.0, 0.65, 0.30), (0.55, 0.35, 1.0)), 1.15, 1.92, 0.42, 0.0),
           ('PlanetB', 0.10, (0.05, 0.55, 0.65), (0.03, 0.18, 0.60), None, 1.45, 1.80, -0.30, 1.8),
           ('PlanetC', 0.12, (0.95, 0.28, 0.10), (1.0, 0.62, 0.25), None, 1.75, 2.05, 0.24, 3.4),
           ('PlanetD', 0.07, (1.0, 0.80, 0.25), (0.80, 0.50, 0.15), None, 0.95, 2.25, 0.55, 4.6)]
OC = np.array([0.0, 0.95])


def planets(c, k):
    out = []
    for nm, r, c1, c2, ring, R, z, spd, ph in PL_SPEC:
        o, lo = CP.build_planet(c, nm, r, c1, c2, ring=ring, glow=0.8, light=2.5, seed=ph)
        out.append((o, lo, r, R, z, spd, ph))
    return out


def orbit(k, R, z, spd, ph, tilt=0.12, t0=0.0):
    th = ph + spd * (k.t + t0) * 2 * math.pi / 3.0
    return np.stack([OC[0] + R * np.cos(th), OC[1] + 0.75 * R * np.sin(th), z + tilt * R * np.sin(th + 0.7)], -1)


BOOP = 78.0


def shot72():
    cam0 = np.array([0.1, -2.95, 1.05])
    c = camp_base(72, cam0, 180, half=38, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    seated_pair(c, m, k.const(0.42))
    fire = campfire(c); CP.animate_fire(c, fire, k.const(1.0), flare=0.8 * np.exp(-((k.f - 8) / 5) ** 2))
    # the heart drifts up and away
    H = heart_pts(11, 1.45, 1.35)
    fam = family(c, 10)
    for j, (o, lo) in enumerate(fam):
        u = sstep(1, 40, k.f)[:, None]
        p = H[j + 1] * (1 - u) + sky_wheel(k, j, 11, 3.0, 4.6) * u
        anim_obj(c, o, p, np.stack([k.f * (3 + j), k.f * 2, k.const(20 * j)], -1), np.full(k.n, 0.8), 1.4 + 0.2 * np.sin(k.t * 3 + j), j * 1.3, lo, 4.0)
    u = sstep(1, 40, k.f)[:, None]
    spos = H[0] * (1 - u) + sky_wheel(k, 10, 11, 3.0, 4.6) * u
    star_anim(c, spos, np.stack([k.const(-80), k.f * 3, k.const(0)], -1), k.const(1.6), np.tile(np.array([1.3] * 3), (k.n, 1)), e_out=40.0)
    # Moka (needed first: the planet comes to her beak)
    mk = m.ck
    gig = np.sin((k.f - BOOP - 2) * 2 * math.pi / 4.4) * K((BOOP, 0), (BOOP + 3, 1), (BOOP + 20, 1), (BOOP + 26, 0))
    mk.set(roll=k.const(-5), lean=K((1, -2), (BOOP - 8, -2), (BOOP - 2, 7), (BOOP + 1, 7), (BOOP + 5, -3), (132, -2)),
           hpitch=K((1, -14), (40, -16), (60, -6), (BOOP - 6, 2), (BOOP, 10), (BOOP + 4, 0), (BOOP + 20, -6), (132, -14)) + 2 * gig,
           hroll=K((1, -6), (60, -10), (BOOP - 4, -4), (BOOP + 8, -12), (132, -10)),
           up=K((1, 1.1), (BOOP - 8, 1.3), (BOOP, 0.9), (132, 1.0)), cheek=K((1, 0.5), (BOOP + 2, 1.0), (132, 0.9)),
           jaw=K((1, 8), (BOOP - 4, 4), (BOOP + 3, 14), (BOOP + 20, 12), (132, 9)) + 3 * np.abs(gig), squash=1 + 0.014 * gig, bob=-0.028 + 0.010 * gig,
           abdL=K((1, 16), (BOOP - 10, 22), (BOOP, 22), (BOOP + 4, 40), (BOOP + 20, 30), (132, 18)), abdR=K((1, 16), (BOOP - 10, 30), (BOOP - 2, 34), (BOOP + 4, 40), (132, 18)),
           fwdL=K((1, 8), (132, 10)), fwdR=K((1, 8), (BOOP - 10, 40), (BOOP - 2, 44), (BOOP + 6, 14), (132, 10)),
           blink=K((BOOP - 0.5, 0), (BOOP + 1, 1), (BOOP + 3, 0)) + K((30, 0), (32, 1), (35, 0)), windx=k.const(-0.004), flutter=k.const(0.02))
    happy_eyes(mk, K, BOOP + 3, BOOP + 22)
    curls(mk, k, 1.1)
    breathing(view(c, m), 0.9, 0.25); follow_through(view(c, m)); mk.bake_all()
    flippers_ok(c, m, 0.02, 2)
    tipm = beak_of(c, m); hm_ = head_of(c, m)
    # planets : seeds rise from the fire, open into orbits ; A visits Moka
    pls = planets(c, k)
    fpos = np.array([FIRE[0], FIRE[1], gz_(FIRE) + 0.3])
    ppos = []
    for i, (o, lo, r, R, z, spd, ph) in enumerate(pls):
        b0 = 6 + 6 * i
        u = sstep(b0, b0 + 26, k.f)[:, None]
        orb_ = orbit(k, R, z, spd, ph)
        p = fpos * (1 - u) + orb_ * u + np.array([0, 0, 0.5]) * (4 * u * (1 - u))
        if i == 0:
            i_b = int(np.argmin(np.abs(k.f - BOOP)))
            hover = tipm[i_b] + np.array([0.16, -0.13, 0.03])
            hov = np.tile(hover, (k.n, 1)) + np.stack([0.02 * np.sin(k.t * 3), 0 * k.t, 0.02 * np.cos(k.t * 2.5)], -1)
            bump = np.exp(-((k.f - BOOP - 2) / 3.0) ** 2)
            hov = hov + np.array([0.03, -0.10, 0.04]) * bump[:, None]
            w = K((1, 0), (54, 0), (70, 1), (92, 1), (112, 0))[:, None]
            p = p * (1 - w) + hov * w
        p = smooth(p, 2)
        sc = np.maximum(sstep(b0, b0 + 14, k.f), 0.001)
        spin = np.stack([k.const(20 * i), k.const(10), k.f * (3 + i) + (K((BOOP, 0), (BOOP + 12, 140)) if i == 0 else 0)], -1)
        bake(o, 'location', k.bf, p); bake(o, 'rotation_euler', k.bf, np.radians(spin))
        bake(o, 'scale', k.bf, np.stack([sc] * 3, -1)); bake(lo.data, 'energy', k.bf, 2.5 * sc)
        ppos.append(p)
        FY.sparkle_burst(c, fpos, b0, n=120, speed=0.6, seed=80 + i, name=f'SparkPl{i}', strength=10.0, life=1.4, grav=-0.1,
                         cols=[np.array(PL_SPEC[i][2]), np.array(PL_SPEC[i][3])])
    FY.sparkle_burst(c, ppos[0][int(np.argmin(np.abs(k.f - BOOP)))], BOOP, n=160, speed=0.7, seed=88, name='SparkBoop', strength=10.0, life=1.4, grav=0.05)
    # Pip watches the planets, then laughs at the boop
    gp = np.sin((k.f - BOOP - 4) * 2 * math.pi / 4.2) * K((BOOP + 2, 0), (BOOP + 5, 1), (BOOP + 22, 1), (BOOP + 28, 0))
    ck.set(roll=k.const(2), lean=K((1, -2), (132, -2)), hpitch=K((1, -14), (40, -10), (70, -4), (BOOP + 6, 0), (132, -10)) + 2 * gp,
           hyaw=K((1, 0), (60, 0), (72, 16), (BOOP + 24, 18), (110, 6), (132, 0)), hroll=K((1, 6), (60, 4), (BOOP + 4, 12), (132, 8)),
           up=K((1, 1.1), (BOOP, 1.3), (132, 1.1)), cheek=K((1, 0.5), (BOOP + 4, 1.0), (132, 0.9)),
           jaw=K((1, 8), (BOOP + 3, 14), (BOOP + 22, 12), (132, 9)) + 3 * np.abs(gp), squash=1 + 0.012 * gp, bob=-0.028 + 0.010 * gp,
           abdL=K((1, 16), (BOOP + 4, 30), (132, 18)), abdR=K((1, 16), (BOOP + 4, 30), (132, 18)), fwdL=k.const(8), fwdR=k.const(8),
           blink=K((20, 0), (22, 1), (25, 0)), windx=k.const(-0.004), flutter=k.const(0.02))
    happy_eyes(ck, K, BOOP + 5, BOOP + 24)
    curls(ck, k, 1.1)
    breathing(c, 0.8, 0.25); follow_through(c); ck.bake_all()
    flippers_ok(c, None, 0.02, 2)
    hp_ = head_of(c)
    trk = smooth(np.mean(np.array(ppos), 0), 4)
    ck.aim_eyes(ppos[2] * K((1, 1), (64, 1), (70, 0))[:, None] + hm_ * K((1, 0), (64, 0), (70, 1))[:, None], weight=1.0, conv=0.35, maxyaw=15, maxpitch=17)
    mk.aim_eyes(ppos[0], weight=1.0, conv=K((1, 0.4), (BOOP - 10, 0.9), (BOOP + 2, 0.9), (BOOP + 6, 0.4)), maxyaw=15, maxpitch=17,
                maxconv=K((1, 3), (BOOP - 10, 9), (BOOP + 2, 9), (BOOP + 6, 3)))
    mid = (hp_ + hm_) / 2
    e = smooth(sstep(-4, 136, k.f), 6)[:, None]
    cp = cam0 + np.array([0.08, 0.30, 0.0]) * e
    tg = smooth(mid, 8) * np.array([1, 1, 0]) + np.array([0.06, 0, 1.30])
    c.focus_pt = mid[0]
    camera(c, cp, tg, k.const(30), mid, k.const(2.6))
    warm_light(c, cp, fire_glowpos(k), k.const(0.5), key_from=np.array([1.5, -5.0, 3.0]), eye_at=np.array([0.3, -3.5, 2.0]), fill=110, aur=k.const(1.3))
    fairy_motes(c, (0, 1), 4.5, 330)
    return c


# shot 73 : the crystals light up to the beat; shards rise and dance around the camp; the two chicks get up and dance too
BEAT = 12.0


def shot73():
    cam0 = np.array([0.35, -5.0, 1.45])
    c = camp_base(73, cam0, 180, half=40)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    sitv = K((1, 0.42), (6, 0.42), (16, 0))
    seated_pair(c, m, sitv)
    beats = [(f, 1.0) for f in np.arange(18, 109, BEAT)]
    bp = k.pulse(beats, 2.2)
    fire = campfire(c); CP.animate_fire(c, fire, k.const(1.0), flare=0.6 * bp)
    on = sstep(12, 20, k.f)
    ph = (k.f - 18) * 2 * math.pi / (2 * BEAT)
    for who, ckx, sg in ((None, ck, 1), (m, m.ck, -1)):
        sway = np.sin(ph) * on
        hop = np.abs(np.sin(ph)) * on
        flap = np.maximum(0, np.sin(ph + (0 if sg > 0 else math.pi))) * on
        ckx.set(roll=7 * sway, swayx=0.03 * sway, bob=-0.066 * sitv + 0.025 * (1 - hop) * on,
                squash=1 + 0.03 * bp * on, lean=K((1, 4), (8, 8), (16, 0), (108, 0)) + 3 * hop,
                hroll=-9 * sway, hyaw=K((1, 0), (40, 0), (52, 20 * sg), (64, 20 * sg), (74, 0), (108, 0)), hpitch=K((1, -6), (108, -4)) - 6 * hop,
                up=k.const(1.2), cheek=k.const(1.0), jaw=K((1, 8), (20, 13), (108, 12)),
                abdL=16 + 40 * flap, abdR=16 + 40 * np.maximum(0, np.sin(ph + (math.pi if sg > 0 else 0))) * on, fwdL=k.const(10), fwdR=k.const(10),
                windx=k.const(-0.004), flutter=k.const(0.03))
        happy_eyes(ckx, K, 22, 48); happy_eyes(ckx, K, 70, 200)
        curls(ckx, k, 1.2)
        breathing(view(c, who), 0.9, 0.2); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    # shards rise and circle the camp
    sh = CP.build_shards(c, 18)
    for i, o in enumerate(sh):
        a0 = 2 * math.pi * i / len(sh)
        th = a0 + 0.55 * k.t
        r = 2.25 + 0.15 * math.sin(i * 1.7)
        rise = sstep(6 + i * 1.2, 36 + i * 1.2, k.f)
        z = 0.05 + rise * (0.75 + 0.35 * math.sin(i * 2.1)) + 0.12 * np.sin(k.t * 2 * math.pi / (2 * BEAT / 24) * 0.5 + i) * rise
        p = np.stack([CAMP_C[0] + r * np.cos(th), CAMP_C[1] + 0.85 * r * np.sin(th), z], -1)
        bake(o, 'location', k.bf, p)
        bake(o, 'rotation_euler', k.bf, np.stack([k.f * 0.05 + i, k.f * 0.08, k.f * 0.06 * (1 + i % 3)], -1))
        sc = np.maximum(rise, 0.001) * (1 + 0.25 * bp)
        bake(o, 'scale', k.bf, np.stack([sc] * 3, -1))
    # stars and planets wheel high above
    fam = family(c, 10)
    for j, (o, lo) in enumerate(fam):
        p = sky_wheel(k, j, 11, 3.0, 4.6, 0.25)
        anim_obj(c, o, p, np.stack([k.f * (3 + j), k.f * 2, k.const(20 * j)], -1), np.full(k.n, 0.85), (1.4 + 0.2 * np.sin(k.t * 3 + j)) * (1 + 0.6 * bp), j * 1.3, lo, 4.0)
    spos = sky_wheel(k, 10, 11, 3.0, 4.6, 0.25)
    star_anim(c, spos, np.stack([k.const(-80), k.f * 3, k.const(0)], -1), 1.6 * (1 + 0.5 * bp), np.tile(np.array([1.3] * 3), (k.n, 1)), e_out=40.0)
    pls = planets(c, k)
    for i, (o, lo, r, R, z, spd, ph_) in enumerate(pls):
        p = orbit(k, R * 1.25, z + 0.35, spd, ph_, t0=5.5)
        bake(o, 'location', k.bf, p); bake(o, 'rotation_euler', k.bf, np.radians(np.stack([k.const(20 * i), k.const(10), k.f * (3 + i)], -1)))
    e = smooth(sstep(-6, 112, k.f), 6)[:, None]
    cp = cam0 + np.array([-0.15, 0.4, 0.1]) * e
    tg = np.array([0.0, 1.2, 1.25]) * (1 - e) + np.array([0.0, 1.3, 1.45]) * e
    c.focus_pt = np.array([0.0, 1.0, 1.0])
    camera(c, cp, tg, k.const(25), np.tile(np.array([0.0, 1.0, 1.0]), (k.n, 1)), k.const(3.2))
    warm_light(c, cp, fire_glowpos(k), k.const(0.5), key_from=np.array([1.5, -5.0, 3.0]), eye_at=np.array([0.3, -5.0, 2.5]), fill=120,
               aur=1.3 + 0.4 * bp, cry=1.0 + 1.4 * bp, flg=1.0 + 0.8 * bp)
    fairy_motes(c, (0, 1), 6.0, 480)
    return c


# shot 74 : finale. Everything rises, gathers into a comet that streaks across the sky: an arrow pointing the way home.
# Fireworks. They look at each other... and Moka yawns. Then Pip.
FW = 70.0


def shot74():
    cam0 = np.array([0.0, -3.9, 0.62])
    c = camp_base(74, cam0, 180, half=44)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    stand(c, None, P6, HP); stand(c, m, M6, HM)
    fire = campfire(c); CP.animate_fire(c, fire, k.const(1.0), flare=0.6 * np.exp(-((k.f - FW) / 6) ** 2))
    # comet : all lights converge into a head that streaks to the right (+x), the rest trail behind it
    head = k.v((1, np.array([0.0, 2.0, 3.4])), (20, np.array([-1.5, 2.6, 3.9])), (44, np.array([0.5, 3.4, 4.2])), (FW - 4, np.array([5.5, 5.5, 3.6])),
               (FW + 20, np.array([12.0, 8.0, 2.6])), (120, np.array([16.0, 9.0, 1.8])))
    head = smooth(head, 4)
    fam = family(c, 10)
    trail = []
    for j, (o, lo) in enumerate(fam):
        lag = 3 + 2.2 * j
        idx = np.clip(np.arange(k.n) - lag, 0, k.n - 1).astype(int)
        u = sstep(1 + j, 26 + j, k.f)[:, None]
        p = sky_wheel(k, j, 11, 3.0, 4.6, 0.25, ) * (1 - u) + head[idx] * u
        fade = 1 - sstep(FW + 6 + j, FW + 30 + j, k.f)
        anim_obj(c, o, p, np.stack([k.f * (3 + j), k.f * 2, k.const(20 * j)], -1), np.maximum(0.8 * fade, 0.001), 1.8 * fade, j * 1.3, lo, 4.0)
        trail.append(p)
    pos = head + np.array([0, 0, 0])
    sfade = 1 - sstep(FW + 4, FW + 30, k.f)
    star_anim(c, pos, np.stack([k.const(-80), k.f * 6, k.const(0)], -1), 2.2 * sfade + 0.001, np.stack([np.maximum(1.6 * sfade, 0.001)] * 3, -1), e_out=60.0)
    for j in range(9):
        f_ = 24 + j * 6
        FY.sparkle_burst(c, head[int(f_) - 1], f_, n=110, speed=0.25, seed=740 + j, name=f'SparkTrail{j}', strength=11.0, life=2.6, grav=0.06, size=(0.006, 0.016))
    fwp = [np.array([-5.0, 12.0, 4.6]), np.array([5.0, 12.0, 5.0]), np.array([0.5, 13.0, 6.0])]
    for j, p_ in enumerate(fwp):
        FY.sparkle_burst(c, p_, FW + 6 * j, n=1500, speed=3.0, seed=750 + j, name=f'Firework{j}', strength=16.0, life=2.8, grav=0.5, size=(0.010, 0.026))
    pls = planets(c, k)
    for i, (o, lo, r, R, z, spd, ph_) in enumerate(pls):
        idx = np.clip(np.arange(k.n) - (6 + 4 * i), 0, k.n - 1).astype(int)
        u = sstep(8 + 3 * i, 34 + 3 * i, k.f)[:, None]
        p = orbit(k, R * 1.25, z + 0.35, spd, ph_, t0=10.0) * (1 - u) + head[idx] * u
        fade = np.maximum(1 - sstep(FW + 2, FW + 24, k.f), 0.001)
        bake(o, 'location', k.bf, p); bake(o, 'scale', k.bf, np.stack([fade] * 3, -1)); bake(lo.data, 'energy', k.bf, 2.5 * fade)
    # acting
    YM, YP = 92.0, 104.0
    for who, ckx, root, H_, sg, Y in ((None, ck, P6, HP, 1, YP), (m, m.ck, M6, HM, -1, YM)):
        yw = np.clip(yaw_to(root, H_, head), -50, 50) * K((1, 0.6), (FW + 10, 0.6), (FW + 16, 0))
        look_o = K((1, 0), (FW + 10, 0), (FW + 16, 1), (Y - 4, 1), (Y + 2, 0.3), (120, 0.3))
        ckx.set(lean=K((1, -2), (40, -5), (FW, -6), (Y - 2, -2), (Y + 4, -8), (Y + 14, -2), (120, -1)),
                hpitch=K((1, -26), (40, -30), (FW + 10, -20), (FW + 16, -4), (Y - 2, -4), (Y + 4, -26), (Y + 14, -4), (120, 2)),
                hyaw=yw + 30 * sg * look_o, hroll=K((1, 4 * sg), (FW + 16, 12 * sg), (120, 8 * sg)),
                up=K((1, 1.3), (FW + 16, 1.0), (Y, 0.8), (Y + 4, 1.4), (Y + 12, 0.2), (120, 0.2)), cheek=K((1, 0.6), (FW + 16, 1.0), (120, 0.8)),
                jaw=K((1, 10), (FW + 16, 7), (Y - 2, 5), (Y + 4, 30), (Y + 12, 30), (Y + 16, 3), (120, 3)),
                abdL=K((1, 16), (Y - 2, 16), (Y + 4, 70), (Y + 12, 70), (Y + 18, 14)), abdR=K((1, 16), (Y - 2, 16), (Y + 4, 70), (Y + 12, 70), (Y + 18, 14)),
                fwdL=K((1, 8), (Y + 4, 30), (Y + 18, 6)), fwdR=K((1, 8), (Y + 4, 30), (Y + 18, 6)),
                squash=K((1, 1), (Y + 2, 1), (Y + 6, 1.05), (Y + 12, 1.05), (Y + 16, 0.98), (Y + 20, 1)),
                lidU=K((1, 58), (Y + 14, 58), (Y + 20, 36), (120, 34)), lidD=K((1, -48), (Y + 16, -40)),
                blink=K((Y + 1, 0), (Y + 4, 1), (Y + 13, 1), (Y + 16, 0)) + K((34 + 4 * sg, 0), (36 + 4 * sg, 1), (39 + 4 * sg, 0)),
                windx=k.const(-0.004), flutter=k.const(0.02))
        happy_eyes(ckx, K, FW + 16, Y - 6)
        curls(ckx, k, 1.1)
        breathing(view(c, who), 0.8, 0.3); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    for ckx, other, Y in ((ck, hm_, YP), (m.ck, hp_, YM)):
        w = K((1, 0), (FW + 10, 0), (FW + 16, 1), (120, 1))[:, None]
        ckx.aim_eyes(head * (1 - w) + other * w, weight=1.0, conv=0.35, maxyaw=15, maxpitch=17)
    e = smooth(sstep(-6, 124, k.f), 6)[:, None]
    cp = cam0 + np.array([0.0, 0.5, 0.25]) * e
    tg = np.array([0.6, 1.5, 3.2]) * (1 - e) + np.array([0.3, 1.0, 1.9]) * e
    mid = (hp_ + hm_) / 2
    c.focus_pt = mid[0]
    camera(c, cp, tg, 20 * (1 - e[:, 0]) + 28 * e[:, 0], mid, k.const(3.0))
    warm_light(c, cp, pos, 0.5 * sfade, key_from=np.array([1.5, -5.0, 3.0]), eye_at=np.array([0.3, -4.0, 1.8]), fill=120, aur=K((1, 1.3), (120, 1.0)))
    fairy_motes(c, (0, 1), 5.5, 400)
    return c


# ============================================================================ CLIP 8 : GOING HOME
# shot 81 : the fire is down to embers; they doze. Pip's star comes down to wake them: time to go home
def shot81():
    cam0 = np.array([0.1, -3.45, 0.95])
    c = camp_base(81, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    UP = 74.0
    sitv = K((1, 0.42), (UP, 0.42), (UP + 16, 0.0))
    seated_pair(c, m, sitv)
    fire = campfire(c); CP.animate_fire(c, fire, k.const(0.32), ember_glow=1.2, spark_n=40)
    ARRV = 44.0
    hov = np.array([0.0, 0.55, 1.70])
    u = sstep(6, ARRV, k.f)[:, None]
    top = np.array([0.4, 1.5, 4.4])
    pos = top * (1 - u) + hov * u + np.stack([0.06 * np.sin(k.t * 2.2), 0 * k.t, 0.05 * np.sin(k.t * 3.1)], -1)
    beck = K((1, 0), (UP + 4, 0), (100, 1), (108, 1))[:, None]
    pos = pos + np.array([0.55, -0.15, 0.08]) * beck + np.stack([0.06 * np.sin(k.t * 7) * beck[:, 0], 0 * k.t, 0 * k.t], -1)
    glow = K((1, 1.0), (ARRV, 1.4), (108, 1.5)) * (1 + 0.15 * np.sin(k.t * 4))
    star_anim(c, pos, np.stack([k.const(-80), k.f * 3, k.const(0)], -1), glow, np.tile(np.array([1.25] * 3), (k.n, 1)), e_out=40.0)
    WP, WM = 50.0, 62.0             # Pip wakes, nudges ; Moka wakes
    sleepy = lambda w: K((1, 1), (w - 2, 1), (w + 6, 0))
    ck.set(roll=K((1, 4), (WM - 8, 4), (WM - 4, 7), (WM, 3), (UP, 2)), lean=K((1, 6), (WP, 6), (WP + 8, -2), (UP, 2), (UP + 10, 6), (UP + 18, 0), (108, 0)),
           hroll=K((1, 8), (WP, 8), (WP + 8, 3), (WM - 6, 7), (WM, 4), (108, 3)), hpitch=K((1, 14), (WP, 12), (WP + 6, -10), (WM - 6, 0), (WM, -6), (108, -8)),
           hyaw=K((1, 6), (WP + 8, 6), (WM - 8, 22), (WM + 2, 16), (UP, 6), (108, 10)),
           up=K((1, 0.3), (WP, 0.4), (WP + 6, 1.3), (108, 1.1)), cheek=K((1, 0.6), (WP + 10, 1.0), (108, 0.9)), jaw=K((1, 3), (WP + 6, 10), (108, 9)),
           lidU=K((1, 22), (WP - 2, 24), (WP + 6, 58), (108, 56)), lidD=K((1, -30), (WP + 6, -48)),
           blink=K((WP + 1, 0), (WP + 3, 1), (WP + 6, 0)) + K((90, 0), (92, 1), (95, 0)),
           abdL=K((1, 14), (WM - 8, 14), (WM - 4, 40), (WM, 16), (UP, 20), (UP + 8, 34), (UP + 18, 16)), abdR=K((1, 14), (UP, 18), (UP + 8, 34), (UP + 18, 16)),
           fwdL=K((1, 6), (WM - 8, 6), (WM - 4, 20), (WM, 6), (108, 6)), fwdR=k.const(6), windx=k.const(-0.004), flutter=k.const(0.02))
    curls(ck, k, 1.0)
    breathing(c, 0.45, 0.4); follow_through(c); ck.bake_all()
    mk = m.ck
    mk.set(roll=K((1, -8), (WM, -8), (WM + 8, -3), (UP, -2)), lean=K((1, 6), (WM, 6), (WM + 8, 0), (UP + 4, 2), (UP + 14, 6), (UP + 22, 0), (108, 0)),
           hroll=K((1, -11), (WM, -11), (WM + 8, -5), (108, -5)), hpitch=K((1, 16), (WM, 16), (WM + 8, -6), (108, -8)), hyaw=K((1, -8), (WM + 6, -8), (WM + 14, -24), (UP + 2, -10), (108, 0)),
           up=K((1, 0.2), (WM, 0.2), (WM + 8, 1.2), (108, 1.0)), cheek=K((1, 0.7), (WM + 10, 1.0)), jaw=K((1, 2), (WM + 4, 4), (WM + 10, 9), (108, 8)),
           lidU=K((1, 8), (WM, 8), (WM + 8, 56), (108, 56)), lidD=K((1, -20), (WM + 8, -46)),
           blink=K((1, 1), (WM, 1), (WM + 4, 0)) + K((WM + 10, 0), (WM + 12, 1), (WM + 15, 0)),
           abdL=K((1, 12), (UP, 16), (UP + 10, 32), (UP + 20, 14)), abdR=K((1, 12), (UP, 16), (UP + 10, 32), (UP + 20, 14)),
           fwdL=k.const(6), fwdR=k.const(6), windx=k.const(-0.004), flutter=k.const(0.02))
    curls(mk, k, 1.0)
    breathing(view(c, m), 0.45, 0.4); follow_through(view(c, m)); mk.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    w = K((1, 0), (WM - 8, 0), (WM - 4, 1), (WM + 2, 1), (WM + 8, 0))[:, None]
    ck.aim_eyes(pos * (1 - w) + hm_ * w, weight=1.0, conv=0.45, maxyaw=15, maxpitch=16)
    w = K((1, 0), (WM + 8, 0), (WM + 12, 1), (UP, 1), (UP + 4, 0))[:, None]
    mk.aim_eyes(pos * (1 - w) + hp_ * w, weight=1.0, conv=0.45, maxyaw=15, maxpitch=16)
    mid = (hp_ + hm_) / 2
    e = smooth(sstep(-4, 112, k.f), 6)[:, None]
    cp = cam0 + np.array([0.05, 0.3, 0.12]) * e
    tg = smooth(mid, 10) * np.array([1, 1, 0]) + np.array([0.1, 0, 1.06]) + np.array([0, 0, 0.12]) * e
    c.focus_pt = mid[0]
    camera(c, cp, tg, k.const(31), mid, k.const(2.4))
    warm_light(c, cp, pos, 0.5 * glow, key_from=np.array([1.5, -5.0, 3.0]), eye_at=np.array([0.3, -4.0, 2.0]), fill=90, aur=k.const(0.9), cry=k.const(0.55), flg=k.const(0.55))
    fairy_motes(c, (0, 1), 5.0, 300)
    return c


# shot 82 : side by side through the glowing garden, the star leading. Moka yawns; Pip smiles.
def shot82():
    cam0 = np.array([1.1, -0.45, 1.0])
    c = fairy_base(82, cam0, heading_to(cam0[:2], (-1.6, 0.1)), half=44, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    H = 90.0
    ps, ms = np.array([-3.0, -0.48]), np.array([-2.78, 0.62])
    wp = walk(k, ps, H, 2.9, 6, 10, 10.2, ground=g0, roll=7.0, lift=0.08)
    wm = walk(k, ms, H, 2.75, 10, 11, 9.0, lat=(0.205 * MS, 0.205 * MS), ground=g0, roll=7.0, lift=0.07, first='R')
    Y = 56.0
    for who, ckx, wk, sg in ((None, ck, wp, 1), (m, m.ck, wm, -1)):
        ckx.set(heading=H, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
        ckx.feet = wk['feet']
        other = wm['root'] if who is None else wp['root']
        yaw_o = np.clip(yaw_to(wk['root'], H, other), -60, 60)
        glance = K((1, 0), (Y + 4, 0), (Y + 12, 1), (Y + 30, 1), (Y + 38, 0)) if who is None else K((1, 0), (Y + 22, 0), (Y + 28, 1), (Y + 40, 1), (Y + 46, 0))
        yawn = K((1, 0), (Y - 2, 0), (Y + 4, 1), (Y + 14, 1), (Y + 20, 0)) if who is not None else k.const(0)
        ckx.set(roll=wk['roll'], twist=wk['twist'], squash=wk['squash'], bob=wk['bob'],
                lean=K((1, 3), (120, 3)) + 1.0 * np.sin(k.t * 5.0) - 8 * yawn,
                hpitch=K((1, -6), (120, -4)) - 0.3 * wk['bob'] * 60 - 20 * yawn, hyaw=yaw_o * 0.7 * glance - wk['twist'] * 0.5,
                hroll=-wk['roll'] * 0.5 + 6 * sg * glance,
                up=k.const(1.0) + 0.4 * yawn, cheek=K((1, 0.6), (120, 0.9)), jaw=K((1, 6), (120, 8)) + 26 * yawn,
                lidU=k.const(52), lidD=k.const(-44), blink=np.maximum(K((24 + 4 * sg, 0), (26 + 4 * sg, 1), (29 + 4 * sg, 0)), sstep(0.5, 0.9, yawn)),
                abdL=K((1, 14), (120, 16)) + 50 * yawn, abdR=K((1, 14), (120, 16)) + 50 * yawn,
                fwdL=wk['twist'] * 1.4 + 4 + 20 * yawn, fwdR=-wk['twist'] * 1.4 + 4 + 20 * yawn,
                windx=k.const(-0.006), flutter=k.const(0.02))
        if who is None: happy_eyes(ckx, K, Y + 14, Y + 34)
        else: happy_eyes(ckx, K, Y + 26, Y + 42)
        curls(ckx, k, 0.9)
        breathing(view(c, who), 0.9, 0.25); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    mid = (wp['root'] + wm['root']) / 2
    pos = np.column_stack([mid, np.zeros(k.n)]) + np.array([0.5, 0.05, 1.80]) + np.stack([0.06 * np.sin(k.t * 2.1), 0.10 * np.cos(k.t * 1.7), 0.05 * np.sin(k.t * 3.3)], -1)
    glow = 1.5 * (1 + 0.12 * np.sin(k.t * 4))
    star_anim(c, pos, np.stack([k.const(-80), k.f * 3, k.const(0)], -1), glow, np.tile(np.array([1.2] * 3), (k.n, 1)), e_out=40.0)
    cx = mid[:, 0]
    cp = np.stack([smooth(cx, 6) + 4.1, np.full(k.n, -0.45), np.full(k.n, 1.0)], -1)
    tg = np.stack([smooth(cx, 6) + 0.2, np.full(k.n, 0.07), np.full(k.n, 0.85)], -1)
    c.focus_pt = np.array([cx[0], 0.0, 1.0])
    camera(c, cp, tg, k.const(27), np.stack([cx, np.full(k.n, -0.05), np.full(k.n, 1.0)], -1), k.const(2.0))
    prox = np.stack([mid[:, 0], mid[:, 1], np.full(k.n, g0([0.0], [0.0])[0])], -1)
    fairy_light(c, cp, pos, 0.4 * glow, key_from=np.array([4.0, -3.0, 3.6]), eye_at=np.array([4.0, -2.5, 4.0]), fill=170, prox=prox)
    fairy_motes(c, (-1, 0), 5.5, 420)
    return c


# shot 83 : the last flowers fade behind them; the snow again... and there, a little igloo with a warm light. Home.
IG83 = (0.9, 7.6)


def shot83():
    cam0 = np.array([0.2, -3.6, 2.8])
    c = night_base(83, cam0, 180, half=40)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    dome, door, homel, doorpt, dm = CP.build_igloo(c, IG83, g0, 1.75, heading_to(IG83, (0.0, 0.0)))
    # the edge of the fairy world, behind and beside them
    fl = FY.build_flowers(c.env, 140, 1.4, 4.2, g0, avoid=lambda x, y: (abs(x) < 1.3 and y > -2.6) or y > -0.4 or (abs(x - 0.15) < 0.9 and y < -2.6), seed=9, center=(0.0, -1.5))
    cr, crl = FY.build_crystals(c.env, [(-2.6, -1.6, 0.9, 0.85), (2.9, -1.0, 1.0, 0.52), (-3.6, 0.4, 0.7, 0.62)], g0)
    H = 180.0
    ps, ms = np.array([-0.62, -0.35]), np.array([0.62, -0.25])
    wp = walk(k, ps, H, 2.6, 6, 10, 9.6, ground=g0, roll=6.0, lift=0.07)
    wm = walk(k, ms, H, 2.5, 9, 10, 9.2, lat=(0.205 * MS, 0.205 * MS), ground=g0, roll=6.0, lift=0.06, first='R')
    STOP = 104.0
    for who, ckx, wk, sg in ((None, ck, wp, 1), (m, m.ck, wm, -1)):
        ckx.set(heading=H, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
        ckx.feet = wk['feet']
        see = K((1, 0), (60, 0), (72, 1), (120, 1))
        look_o = K((1, 0), (STOP - 4, 0), (STOP + 4, 1), (120, 1))
        ckx.set(roll=wk['roll'], twist=wk['twist'], squash=wk['squash'], bob=wk['bob'],
                lean=K((1, 3), (120, 2)) + 1.0 * np.sin(k.t * 5.0),
                hpitch=K((1, -4), (72, -8), (120, -6)) - 0.3 * wk['bob'] * 60, hyaw=-wk['twist'] * 0.5 + 34 * sg * look_o * -1,
                hroll=-wk['roll'] * 0.5 + K((1, 0), (72, 6 * sg), (120, 10 * sg)),
                up=K((1, 0.9), (60, 0.9), (72, 1.4), (120, 1.2)), cheek=K((1, 0.6), (80, 1.0)), jaw=K((1, 6), (70, 6), (76, 12), (120, 10)),
                abdL=K((1, 14), (120, 16)), abdR=K((1, 14), (120, 16)), fwdL=wk['twist'] * 1.4 + 4, fwdR=-wk['twist'] * 1.4 + 4,
                blink=K((30 + 4 * sg, 0), (32 + 4 * sg, 1), (35 + 4 * sg, 0)), windx=k.const(-0.008), flutter=k.const(0.02))
        happy_eyes(ckx, K, STOP + 6, 200)
        curls(ckx, k, 0.9)
        breathing(view(c, who), 0.9, 0.25); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    mid = (wp['root'] + wm['root']) / 2
    lead = np.column_stack([mid, np.zeros(k.n)]) + np.array([0.0, 1.5, 1.45])
    u = sstep(50, 118, k.f)[:, None]
    dtarget = doorpt + np.array([0.0, -0.6, 1.1])
    pos = lead * (1 - u) + dtarget * u + np.stack([0.07 * np.sin(k.t * 2.0), 0 * k.t, 0.06 * np.sin(k.t * 3.0)], -1)
    glow = 1.5 * (1 + 0.12 * np.sin(k.t * 4))
    star_anim(c, pos, np.stack([k.const(-80), k.f * 3, k.const(0)], -1), glow, np.tile(np.array([1.2] * 3), (k.n, 1)), e_out=40.0)
    bake(homel.data, 'energy', k.bf, 90 * (1 + 0.05 * np.sin(k.t * 3.0)))
    FY.animate_flowers(k, np.tile(np.array([0.0, -50, 0]), (k.n, 1)), K((1, 0.9), (60, 0.5), (120, 0.35)))
    FY.animate_crystals(k, K((1, 0.8), (120, 0.4)))
    for i, (p_, col) in enumerate(crl):
        l = bpy.data.lights.new(f'CryL{i}', 'POINT'); l.color = tuple(col); l.shadow_soft_size = 0.3
        lo = bpy.data.objects.new(f'CryL{i}', l); c.env.objects.link(lo); lo.location = tuple(p_)
        bake(l, 'energy', k.bf, K((1, 60), (120, 30)))
    e = smooth(sstep(-4, 124, k.f), 6)[:, None]
    cpa, cpb = np.array([0.2, -3.6, 2.8]), np.array([0.25, -3.9, 3.05])
    cp = cpa * (1 - e) + cpb * e
    tg = np.array([0.6, 7.6, 0.9]) * (1 - e) + np.array([0.75, 7.6, 0.85]) * e
    c.focus_pt = np.array([0.4, 3.5, 1.0])
    camera(c, cp, tg, K((1, 30), (120, 32)), np.column_stack([mid, np.full(k.n, 1.0)]), k.const(5.6))
    night_light(c, cp, pos, 0.5 * glow, key_from=np.array([1.5, -5.0, 3.4]), fill=170, aur=K((1, 1.0), (120, 1.3)))
    calm_snow(c, 1300, (0, 1.5), 5.5)
    return c


# shot 84 : home. Snuggled in front of the igloo, the star between them like an egg; their eyes close. Lub-dub. Goodnight.
IG84 = (1.8, 3.0)
BEATS84 = [(74, 1.0), (86, 0.8)]


def shot84():
    cam0 = np.array([0.1, -3.55, 0.95])
    c = night_base(84, cam0, 180, half=40)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    dome, door, homel, doorpt, dm = CP.build_igloo(c, IG84, g0, 1.75, 0.0)
    P8, M8 = np.array([-0.63, -0.05]), np.array([0.63, 0.0])
    seated(c, None, P8, 10.0, k.const(0.42)); seated(c, m, M8, -10.0, k.const(0.42))
    beat = k.pulse(BEATS84, 1.6)
    SL = 40.0
    for who, ckx, sg in ((None, ck, 1), (m, m.ck, -1)):
        shut = K((1, 0), (SL + (0 if who is not None else 10), 0), (SL + 14 + (0 if who is not None else 10), 1), (132, 1))
        ckx.set(roll=(4 if who is None else -7) * K((1, 0.6), (30, 1.0)), lean=K((1, 3), (SL, 4), (132, 7)),
                hroll=K((1, 6 * sg), (SL, 9 * sg), (132, 12 * sg)), hpitch=K((1, 6), (SL, 8), (SL + 20, 16), (132, 18)),
                hyaw=k.const(-6 * sg), up=K((1, 0.8), (SL + 20, 0.3)), cheek=K((1, 0.9), (132, 1.0)), jaw=K((1, 6), (SL + 20, 3), (132, 2)),
                lidU=K((1, 50), (SL, 40)), lidD=K((1, -44), (SL, -38)),
                blink=np.maximum(shut, K((14 + 6 * sg, 0), (16 + 6 * sg, 1), (19 + 6 * sg, 0))),
                abdL=K((1, 12), (132, 10)), abdR=K((1, 12), (132, 10)), fwdL=k.const(14), fwdR=k.const(14),
                windx=k.const(-0.005), flutter=k.const(0.015), furpuff=0.01 * beat)
        curls(ckx, k, 0.8)
        breathing(view(c, who), 0.35, 0.45); follow_through(view(c, who)); ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    hp_, hm_ = head_of(c), head_of(c, m)
    for ckx, w0 in ((ck, 50), (m.ck, 40)):
        ckx.aim_eyes(np.tile(np.array([0.0, -0.40, 0.25]), (k.n, 1)), weight=1.0, conv=0.2, maxyaw=12, maxpitch=17)
    spot = np.array([0.0, -0.42, gz_((0.0, -0.42)) + 0.22])
    pos = np.tile(spot, (k.n, 1)) + np.stack([0 * k.t, 0 * k.t, 0.01 * np.sin(k.t * 1.5)], -1)
    glow = K((1, 1.2), (60, 1.0), (132, 0.9)) * (1 + 1.5 * beat)
    sc = 0.75 * (1 + 0.15 * beat)
    star_anim(c, pos, np.stack([k.const(-70), k.f * 0.6, k.const(0)], -1), glow, np.stack([sc] * 3, -1), e_out=35.0)
    for j, (f_, a_) in enumerate(BEATS84):
        FY.sparkle_burst(c, spot + np.array([0, 0, 0.1]), f_, n=140, speed=0.5, seed=840 + j, name=f'SparkB{j}', strength=10.0, life=1.4, grav=-0.05)
    # the family keeps watch: a small heart of stars high above the igloo
    fam = family(c, 10)
    hp = heart_pts(11, 2.4, 2.2)
    for j, (o, lo) in enumerate(fam):
        p = hp[j + 1] - HC + np.array([0.3, 9.0, 4.6])
        anim_obj(c, o, np.tile(p, (k.n, 1)), np.stack([k.f * 2, k.f, k.const(20 * j)], -1), np.full(k.n, 2.0), (1.2 + 0.3 * np.sin(k.t * (2 + j * .3) + j)) * (1 + 0.6 * beat), j * 1.3, lo, 3.0)
    bake(homel.data, 'energy', k.bf, 80 * (1 + 0.05 * np.sin(k.t * 3.0)))
    dl = bpy.data.lights.new('DoorSpill', 'POINT'); dl.color = (1.0, 0.62, 0.30); dl.shadow_soft_size = 0.25
    dlo = bpy.data.objects.new('DoorSpill', dl); c.env.objects.link(dlo)
    dlo.location = tuple(np.array(doorpt) + np.array([0.0, -0.35, 0.30]))
    bake(dl, 'energy', k.bf, 45 * (1 + 0.06 * np.sin(k.t * 2.3)))
    mid = (hp_ + hm_) / 2
    e = smooth(sstep(20, 132, k.f), 8)[:, None]
    cp = cam0 * (1 - e) + np.array([0.9, -8.6, 3.3]) * e
    tg = (mid * np.array([1, 1, 0]) + np.array([0, 0, 0.80])) * (1 - e) + np.array([0.4, 2.6, 1.65]) * e
    c.focus_pt = mid[0]
    camera(c, cp, tg, 33 * (1 - e[:, 0]) + 26 * e[:, 0], np.tile(np.array([0.0, 0.0, 0.8]), (k.n, 1)), K((1, 2.4), (132, 5.0)))
    night_light(c, cp, pos, 0.45 * glow, key_from=np.array([1.5, -5.0, 3.0]), eye_at=np.array([0.3, -4.0, 2.0]), fill=120, aur=K((1, 1.0), (132, 1.4)))
    calm_snow(c, 1100, (0, 0), 6.5)
    return c


# ============================================================================ lookdev
def shot60():
    F.LEN[60] = 24
    cam0 = np.array([0.1, -4.3, 1.05])
    c = camp_base(60, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    stand(c, None, P6, HP6); stand(c, m, M6, HM6)
    for who, ckx, sg in ((None, ck, 1), (m, m.ck, -1)):
        sit_pose(ckx, k, K, k.const(0.42))
        ckx.set(up=k.const(0.8), cheek=k.const(0.7), jaw=k.const(6), hpitch=k.const(4), abdL=k.const(22), abdR=k.const(22), fwdL=k.const(30), fwdR=k.const(30), lean=k.const(4))
        curls(ckx, k, 1.0); ckx.bake_all()
    fire = campfire(c)
    CP.animate_fire(c, fire, k.const(1.0))
    pl, plo = CP.build_planet(c, 'PlanetA', 0.16, (0.75, 0.55, 1.0), (0.98, 0.75, 0.95), ring=(1.5, 2.4, (1.0, 0.85, 0.7), (0.8, 0.7, 1.0)))
    pl.location = (1.35, 0.6, 1.75)
    pb, _ = CP.build_planet(c, 'PlanetB', 0.10, (0.35, 0.85, 0.95), (0.15, 0.45, 0.85), glow=1.0, seed=2)
    pb.location = (-1.3, 0.8, 1.9)
    tg = np.tile(np.array([0.0, 0.9, 0.85]), (k.n, 1))
    c.focus_pt = np.array([0.0, 1.0, 0.9])
    camera(c, np.tile(cam0, (k.n, 1)), tg, k.const(30), np.tile(np.array([0, 1.0, 0.9]), (k.n, 1)), k.const(2.8))
    hide_star(c)
    warm_light(c, np.tile(cam0, (k.n, 1)), np.tile(np.array([FIRE[0], FIRE[1], 0.5]), (k.n, 1)), k.const(0.6), eye_at=np.array([0.8, -4.0, 2.5]))
    fairy_motes(c, (0, 1), 5.0, 380)
    return c


def shot59():
    F.LEN[59] = 12
    cam0 = np.array([1.2, -5.0, 1.2])
    c = night_base(59, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    ig = CP.build_igloo(c, (0.0, 2.4), g0, 1.75, 0.0)
    stand(c, None, np.array([-1.6, -0.3]), 20.0)
    sit_pose(ck, k, K, k.const(0.42)); ck.bake_all()
    tg = np.tile(np.array([0.0, 1.2, 0.9]), (k.n, 1))
    c.focus_pt = np.array([0.0, 0.5, 0.9])
    camera(c, np.tile(cam0, (k.n, 1)), tg, k.const(30), tg, k.const(3.5))
    hide_star(c)
    night_light(c, np.tile(cam0, (k.n, 1)), np.tile(np.array([0.0, 0.6, 0.6]), (k.n, 1)), k.const(0.5), eye_at=np.array([1.5, -6.0, 4.2]))
    calm_snow(c, 900)
    return c


if __name__ == '__main__':
    which = [int(a) for a in sys.argv[sys.argv.index('--') + 1:]]
    for s in which:
        t0 = time.time()
        c = globals()[f'shot{s}']()
        finish3(c)
        print('built in %.1fs' % (time.time() - t0))
