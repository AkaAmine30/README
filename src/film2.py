"""KEEP WARM - sequels.  blender -b -P film2.py -- <shot>
Clip 2 "Achoo!"   : shots 21-24      Clip 3 "The Stars" : shots 31-34
Built on the original toolkit (film.py / anim.py / world.py): same chick, same star, clear aurora night.
"""
import bpy, sys, os, math, time, colorsys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film as F
from film import *          # base, camera, star_anim, flakes, atmosphere, eye_light, plant_feet, ...
from mathutils import Vector

LEN2 = {21: 84, 22: 96, 23: 72, 24: 96, 31: 96, 32: 72, 33: 108, 34: 108}
F.LEN.update(LEN2)
CLIPS = {2: (21, 22, 23, 24), 3: (31, 32, 33, 34)}


def g0(x, y):
    return W.height(np.asarray(x, float), np.asarray(y, float), (), False, 0.0)


def fwd(h):
    h = math.radians(h); return np.array([math.sin(h), -math.cos(h), 0.0])


def left(h):
    h = math.radians(h); return np.array([math.cos(h), math.sin(h), 0.0])


def heading_to(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    return math.degrees(math.atan2(d[0], -d[1]))


# ------------------------------------------------------------------ the clear aurora night (from shot 6)
NIGHT_MOUNDS = [(-5.5, 5.0, 3.0, 1.4, 0.35), (6.2, 6.5, 3.4, 1.5, 0.42), (1.5, 11.0, 6.0, 1.8, 0.30), (-3.5, -7.0, 3.0, 1.0, 0.25)]


def night_base(shot, cam, look, prints=(), half=40, rmin=0.8, mounds=None, sparkle=1.5):
    W.MOUNDS[:] = list(NIGHT_MOUNDS if mounds is None else mounds)
    c = base(shot, hollow=0.0, prints=prints, view=(cam[0], cam[1], look, half, rmin, 860, 560), crumbs=False, ice=False, snow_sss=False, sparkle=sparkle)
    im = W.ice_mat()
    W.build_ice(c.env, [(-8.5, 15, 3.2, 2.6, 1.6, .35, .25, .4, 1), (-13.0, 20, 3.6, 2.9, 3.0, -.4, -.5, 1.1, 2), (-5.4, 20, 2.0, 1.6, 1.0, .2, -.5, .6, 7),
                        (9.0, 17, 3.0, 2.3, 1.8, .5, -.3, .2, 3), (14, 23, 4, 3.2, 3.4, -.2, .48, .9, 4), (6.0, 21, 2, 1.8, 1.1, .4, .3, 2.2, 17),
                        (-16, 6, 3.0, 2.4, 2.2, .3, .2, 1.3, 9), (17, 5, 3.2, 2.6, 2.6, -.3, .4, .7, 11)], im)
    W.build_mountains(c.env, W.mountain_mat())
    k = c.clip
    sky = W.build_sky(c.env); bake(sky, '["stime"]', k.bf, k.t)
    c.au = W.build_aurora(c.env, [([(-330, 300), (-150, 240), (-20, 290), (120, 230), (330, 320)], 56, 84, 1.0),
                                  ([(-260, 420), (-60, 380), (90, 430), (330, 380)], 104, 118, 2.4)])
    return c


def night_light(c, cp, glowpos, glow, aur=None, key_from=None, eye_at=None, fill=210, rim=430, atm_start=8.0, clouds=0.0):
    k = c.clip; K = k.c
    for i, o in enumerate(c.au):
        bake(o, '["stime"]', k.bf, k.t * 1.6 + 2.0 + 7 * c.shot)
        a = K((1, 0.85), (k.N, 0.95)) if aur is None else aur
        bake(o, '["amp"]', k.bf, a * (1.0 if i == 0 else 0.75))
    W.set_world(c.sc, (0.032, 0.066, 0.100), (0.005, 0.011, 0.030), 1.15, 0.45, clear=1.0)
    W.add_light(c.env, 'SUN', 'AuroraKey', (-0.5, 0.85, 0.62), (0, 0, 0), 0.34, (0.30, 1.0, 0.72), angle=0.7)
    W.add_light(c.env, 'SUN', 'Moon', (-0.95, -0.15, 0.55), (0, 0, 0), 0.40, (0.55, 0.72, 1.0), angle=0.04)
    tgt = c.focus_pt
    W.add_light(c.env, 'AREA', 'RimG', tuple(tgt + np.array([-2.6, 3.6, 3.2])), tuple(tgt), rim, (0.34, 1.0, 0.78), size=2.4)
    kf = np.array(key_from if key_from is not None else (-5.0, -6.5, 4.6))
    W.add_light(c.env, 'AREA', 'FillB', tuple(tgt + kf), tuple(tgt), fill, (0.46, 0.72, 1.0), size=3.0)
    if eye_at is not None:
        eye_light(c, tuple(eye_at), tuple(tgt + np.array([0, 0, 0.1])), 70, 1.2, (0.85, 0.95, 1.0))
    atmosphere(c, 0.0034, (0.034, 0.078, 0.108), (0.012, 0.030, 0.055), sun=(0.0, 0.0, 0.0), sundir=(0, 1, 0.3), glowpos=glowpos, glow=glow,
               clouds=clouds, campos=cp, start=k.const(atm_start), clear=k.const(1.0))


def calm_snow(c, n=1700, center=(0, 0), r=6.5):
    k = c.clip
    vel = np.stack([k.const(-0.14), k.const(-0.05), k.const(-0.26)], -1)
    flakes(c, 'FlakesA', n, (center[0] - r, center[1] - r, 0.0), (center[0] + r, center[1] + r, 5.5), 0.0045, 0.0095, vel, 0.07, 1 + c.shot)


def rays_on(c, pos, cp, glow, amp=0.055, radius=2.6):
    k = c.clip
    rays = W.build_rays(c.env, radius)
    rays.rotation_mode = 'QUATERNION'
    bake(rays, 'location', k.bf, pos + (pos - cp) / np.linalg.norm(pos - cp, axis=1, keepdims=True) * 0.02)
    bake(rays, 'rotation_quaternion', k.bf, np.array([tuple((Vector(cp[i]) - Vector(pos[i])).to_track_quat('Z', 'Y')) for i in range(k.n)]))
    bake(rays, '["amp"]', k.bf, amp * glow); bake(rays, '["stime"]', k.bf, k.t)


# ------------------------------------------------------------------ helpers
def beak_tips(c):
    """world beak tip for every baked frame (real deformed geometry)"""
    k = c.clip; out = np.zeros((k.n, 3))
    me = bpy.data.objects['BeakU'].data
    a = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', a); a = a.reshape(-1, 3)
    idx = int(np.argmin(a[:, 1]))
    for i, fr in enumerate(k.bf):
        c.sc.frame_set(int(fr)); dg = bpy.context.evaluated_depsgraph_get()
        V, _ = F._mesh_world(bpy.data.objects['BeakU'], dg)
        out[i] = V[idx]
    return out


def head_pt(c, local=(0, -0.02, 1.40)):
    k = c.clip; out = np.zeros((k.n, 3))
    for i, fr in enumerate(k.bf):
        c.sc.frame_set(int(fr))
        Mh = c.rig.matrix_world @ c.rig.pose.bones['head'].matrix @ c.rig.data.bones['head'].matrix_local.inverted()
        out[i] = Mh @ Vector(local)
    return out


def _shift(col, dh, sat=1.0):
    r, g, b = col[:3]
    h, s, v = colorsys.rgb_to_hsv(max(r, 0), max(g, 0), max(b, 0))
    r, g, b = colorsys.hsv_to_rgb((h + dh) % 1.0, min(1.0, s * sat), v)
    return (r, g, b) + tuple(col[3:])


def mini_star(c, name, dh, sat=1.0, light=3.0):
    """a member of the star's family: same body, its own colour (hue-rotated material) and a small coloured light"""
    o = c.star.copy(); o.name = name; o.animation_data_clear()
    bpy.data.collections['STAR'].objects.link(o)
    m = c.star.material_slots[0].material.copy(); m.name = 'Star_' + name
    for nd in m.node_tree.nodes:
        if nd.bl_idname == 'ShaderNodeValToRGB':
            for e in nd.color_ramp.elements: e.color = _shift(tuple(e.color), dh, sat)
        if nd.bl_idname == 'ShaderNodeMix' and nd.data_type == 'RGBA':
            for j in (6, 7):
                v = tuple(nd.inputs[j].default_value)
                if v[0] > 0.5 and v[0] > v[2] * 1.5: nd.inputs[j].default_value = _shift(v, dh, sat)
    o.material_slots[0].link = 'OBJECT'; o.material_slots[0].material = m
    col = _shift((1.0, 0.56, 0.20, 1), dh, sat)
    l = bpy.data.lights.new('L_' + name, 'POINT'); l.color = col[:3]; l.shadow_soft_size = 0.08; l.energy = light
    lo = bpy.data.objects.new('L_' + name, l); bpy.data.collections['STAR'].objects.link(lo); lo.parent = o
    o['glow'] = 1.0
    return o, lo


def anim_obj(c, o, pos, rot, scale, glow, stime_off=0.0, lo=None, e=3.0):
    k = c.clip
    bake(o, 'location', k.bf, pos); bake(o, 'rotation_euler', k.bf, np.radians(rot))
    sc = np.asarray(scale, float)
    if sc.ndim == 0: sc = np.full(k.n, float(sc))
    if sc.ndim == 1: sc = np.stack([sc] * 3, -1)
    bake(o, 'scale', k.bf, sc)
    bake(o, '["glow"]', k.bf, glow); bake(o, '["stime"]', k.bf, k.t + stime_off)
    if lo is not None: bake(lo.data, 'energy', k.bf, e * glow)


def flake_obj(c, name='Flake'):
    """one big hexagonal snow crystal (procedural mesh)"""
    V = []; Fc = []
    R = 0.060
    # arms as thin quads + side barbs
    def quad(p0, p1, w):
        d = np.array(p1) - np.array(p0); n = np.array([-d[1], d[0], 0.0]); n = n / (np.linalg.norm(n) + 1e-9) * w
        i = len(V); V.extend([tuple(np.array(p0) + n), tuple(np.array(p0) - n), tuple(np.array(p1) - n * 0.6), tuple(np.array(p1) + n * 0.6)])
        Fc.append((i, i + 1, i + 2, i + 3))
    for i in range(6):
        a = i * math.pi / 3; u = np.array([math.cos(a), math.sin(a), 0.0])
        quad((0, 0, 0), tuple(u * R), 0.0042)
        for t_, ln in ((0.45, 0.021), (0.72, 0.014)):
            p = u * R * t_
            for sg in (1, -1):
                b = a + sg * math.pi / 3; v = np.array([math.cos(b), math.sin(b), 0.0])
                quad(tuple(p), tuple(p + v * ln), 0.0028)
    m, t = new_mat('FlakeMat')
    out = t.n('ShaderNodeOutputMaterial'); p = t.n('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.85, 0.92, 1.0, 1); p.inputs['Roughness'].default_value = 0.15
    p.inputs['Transmission Weight'].default_value = 0.4
    p.inputs['Emission Color'].default_value = (0.7, 0.85, 1.0, 1); p.inputs['Emission Strength'].default_value = 1.2
    t.link(p, out.inputs['Surface'])
    ob = mesh_obj(name, np.array(V)[:, :3], np.array(Fc), smooth=False, coll=c.env, mats=[m])
    sol = ob.modifiers.new('sol', 'SOLIDIFY'); sol.thickness = 0.0015
    ob.rotation_mode = 'XYZ'
    return ob


def orbit_path(k, center, r, rev_per_s, phase=0.0, tilt=0.18, zamp=0.10):
    th = 2 * math.pi * rev_per_s * k.t + phase
    p = center + np.stack([r * np.cos(th), r * np.sin(th), zamp * np.sin(2 * th) + tilt * r * np.sin(th)], -1)
    return p, th


def ease(k, a, b):
    return sstep(a, b, k.f)


# ============================================================================ CLIP 2 : ACHOO!
# shot 21 : waddle under the aurora, the star loops around Pip's head
def shot21():
    H = 90.0; FW = fwd(H)
    start = np.array([-1.25, 0.0]); dist = 1.75
    prints = []
    for i in range(14):
        p = start - FW[:2] * (0.18 + i * 0.30) + left(H)[:2] * (0.205 if i % 2 else -0.205)
        prints.append((p[0], p[1], math.atan2(FW[1], FW[0])))
    cam0 = np.array([-0.15, -6.3, 0.85])
    c = night_base(21, cam0, 180 + 8, prints)
    k, ck = c.clip, c.ck; K = k.c
    wk = walk(k, start, H, dist, 4, 8, 6.2, ground=g0, roll=7.0, lift=0.085)
    ck.set(heading=H, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
    ck.feet = wk['feet']
    root3 = np.stack([ck.rootx, ck.rooty, ck.rootz], -1)
    # star : loops around the head, then shoots up out of frame
    ctr = root3 + np.array([0.05, 0, 1.38])
    p_orb, th = orbit_path(k, ctr, 0.62, 0.50, phase=-0.6, tilt=0.30, zamp=0.08)
    up = ease(k, 60, 80)[:, None]
    exitp = ctr + np.array([0.9, -0.3, 2.6])
    pos = smooth(p_orb * (1 - up) + exitp * up, 2)
    spin = np.degrees(th) * 1.6
    rot = np.stack([K((1, -10), (84, -30)), spin, np.degrees(th) + 90], -1)
    glow = 1.0 + k.pulse([(10, 0.12), (34, 0.14), (58, 0.16)], 1.6)
    vel = np.linalg.norm(np.gradient(pos, axis=0), axis=1) * 24
    st = 1 + np.clip(vel - 2.0, 0, 3) * 0.05
    star_anim(c, pos, rot, glow, np.stack([1 / np.sqrt(st), 1 / np.sqrt(st), st], -1), curl=k.const(-0.1),
              swirl=np.clip(-k.spring(np.gradient(np.radians(spin)) * 1.4, 3.0, 0.4), -0.8, 0.8), e_out=40.0)
    # Pip : happy waddle, head bobbing after the star, looks up as it leaves
    ck.set(roll=wk['roll'], twist=wk['twist'], squash=wk['squash'], bob=wk['bob'],
           lean=K((1, 3), (60, 2), (72, -4), (84, -5)) + 1.0 * np.sin(k.t * 5.0),
           clean=K((1, 1), (84, -2)),
           hpitch=K((1, -2), (58, -3), (70, -14), (84, -16)) - 0.3 * wk['bob'] * 60,
           hroll=-wk['roll'] * 0.6 + 6 * np.sin(th) * K((1, 1), (60, 1), (70, 0)),
           hyaw=-wk['twist'] * 0.5 + 16 * np.sin(th + 0.4) * K((1, 1), (60, 1), (68, 0)) + K((60, 0), (72, -8), (84, -6)),
           lidU=K((1, 50), (84, 54)), lidD=k.const(-40), lroll=k.const(-6),
           up=K((1, 0.3), (60, 0.35), (70, 0.9), (84, 0.8)), cheek=K((1, 0.55), (60, 0.55), (72, 0.3)),
           jaw=K((1, 3), (24, 5), (40, 3), (60, 4), (70, 8), (84, 7)),
           blink=K((26, 0), (28, 1), (31, 0)) + K((52, 0), (54, 1), (57, 0)))
    ab = 14 * np.abs(np.sin((k.f - 4) / 6.2 * math.pi / 2)) * K((2, 0), (6, 1), (52, 1), (58, 0)) + K((1, 10), (58, 10), (70, 18), (84, 14))
    ck.set(abdL=ab, abdR=k.delay(ab, 1.8), fwdL=wk['twist'] * 1.4 + 4, fwdR=-wk['twist'] * 1.4 + 4)
    for s_ in 'LR':
        a = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a, 3.2, 0.35) - a) * 0.9
    ck.set(windx=k.const(-0.008), flutter=k.const(0.020))
    breathing(c, 0.9, 0.25)
    follow_through(c)
    ck.bake_all()
    ck.aim_eyes(pos, weight=K((1, 1), (84, 1)), conv=0.35, maxyaw=15, maxpitch=16)
    # camera : gentle tracking pan
    e = smooth(sstep(-10, 100, k.f), 6)[:, None]
    cp = cam0 + np.array([1.25, 0.15, 0.10]) * e
    tg = np.array([-0.55, 0.0, 1.55]) * (1 - e) + np.array([0.85, 0.0, 1.80]) * e
    foc = root3 + np.array([0, 0, 1.2])
    c.focus_pt = np.array([0.0, 0.0, 1.2])
    camera(c, cp, tg, k.const(32), foc, k.const(1.4))
    night_light(c, cp, pos, 0.62 * glow, eye_at=np.array([1.5, -6.0, 4.2]))
    rays_on(c, pos, cp, glow)
    calm_snow(c)
    return c


# shot 22 : a snowflake lands on the beak... ah... ah... ACHOO!
SNZ = 53.0


def shot22():
    H = 18.0; FW = fwd(H); LF = left(H)
    root = np.array([0.0, 0.0])
    a = math.radians(H + 26)
    cdir = np.array([math.sin(a), -math.cos(a), 0.0])
    cam0 = cdir * 4.7 + np.array([0, 0, 1.30])
    c = night_base(22, cam0, heading_to(cam0[:2], root) , half=38, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    ck.set(heading=H, rootx=root[0], rooty=root[1], rootz=float(g0([0.0], [0.0])[0]))
    plant_feet(c, root, H, 0.205, g0)
    s = SNZ
    # ---- acting
    ck.set(hpitch=K((1, -14), (14, -10), (26, 2), (31, 6), (36, 4), (s - 16, -6), (s - 3, -20), (s, 24), (s + 3, 20), (s + 8, 10), (s + 18, 4), (80, 2), (96, 0)),
           hyaw=K((1, 4), (26, 2), (s - 3, -2), (s, 3), (70, 0), (78, 14), (86, -12), (96, -10)),
           hroll=K((1, 0), (s - 3, 4), (s, -3), (s + 6, 0)) + 9 * np.sin((k.f - s - 10) * 0.9) * np.exp(-np.maximum(k.f - s - 10, 0) / 8) * (k.f > s + 10),
           lean=K((1, 1), (s - 16, 0), (s - 3, -7), (s, 11), (s + 4, 8), (s + 14, 2), (96, 1)),
           clean=K((1, 0), (s - 3, -4), (s, 6), (s + 8, 1)),
           squash=K((1, 1.0), (s - 16, 1.0), (s - 3, 1.045), (s, 0.915), (s + 3, 0.945), (s + 8, 1.025), (s + 13, 0.99), (s + 18, 1.0)),
           bob=K((1, 0), (s - 3, 0.02), (s, -0.04), (s + 5, -0.025), (s + 12, 0.005), (s + 18, 0)),
           inhale=K((1, 0), (s - 22, 0), (s - 13, 0.5), (s - 9, 0.35), (s - 3, 1.3), (s, -0.4), (s + 6, 0.2), (s + 14, 0)),
           puff=K((1, 0), (s - 3, 0.25), (s, 0.6), (s + 6, 0.2), (s + 16, 0.0)),
           furpuff=K((1, 0.006), (s - 1, 0.008), (s + 1, 0.042), (s + 8, 0.018), (s + 20, 0.008)),
           lidU=K((1, 52), (26, 54), (34, 46), (s - 13, 40), (s - 9, 46), (s - 4, 30), (s - 1, 30), (s + 12, 38), (s + 16, 56), (96, 50)),
           lidD=K((1, -42), (s - 13, -30), (s - 9, -38), (s - 4, -22), (s + 12, -26), (s + 16, -44), (96, -40)),
           blink=K((s - 1.5, 0), (s, 1.0), (s + 7, 1.0), (s + 11, 0)) + K((84, 0), (86, 1), (89, 0)),
           up=K((1, 0.6), (30, 0.9), (s - 4, 1.1), (s, 0), (s + 14, 0.5), (96, 0.4)),
           sad=K((1, 0), (s - 13, 0.3), (s - 4, 0.6), (s, 0.0), (s + 16, 0.2), (96, 0.25)),
           cheek=K((1, 0.1), (s - 4, 0.3), (s, 0.6), (s + 10, 0.2)), squint=K((s - 6, 0), (s - 3, 0.6), (s, 1.0), (s + 10, 0.3), (s + 16, 0)),
           jaw=K((1, 0), (s - 16, 0), (s - 12, 5), (s - 9, 2), (s - 4, 8), (s - 1, 9), (s, 15), (s + 3, 10), (s + 8, 3), (s + 14, 0), (96, 1)))
    ab = K((1, 8), (s - 16, 8), (s - 3, 26), (s, 46), (s + 3, 38), (s + 10, 14), (s + 18, 8), (96, 8))
    ck.set(abdL=ab, abdR=k.delay(ab, 1.2), fwdL=K((1, 4), (s - 3, -10), (s, 18), (s + 10, 4)), fwdR=K((1, 4), (s - 3, -10), (s, 18), (s + 10, 4)))
    for s_ in 'LR':
        a_ = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a_, 3.2, 0.35) - a_) * 1.2
    ck.set(windx=k.const(-0.006), flutter=k.const(0.020))
    breathing(c, 1.0, 0.22)
    follow_through(c, 1.2)
    ck.bake_all()
    resolve_flippers(c, 0.02, 3)
    tip = beak_tips(c)
    # ---- the flake : drifts down onto the beak tip, rides it, is blasted away by the sneeze
    land = 30.0
    i_land = int(np.argmin(np.abs(k.f - land)))
    top = tip[i_land] + np.array([0, 0, 0.022])
    sway = np.stack([0.05 * np.sin(k.t * 3.1), 0.035 * np.sin(k.t * 2.3 + 1), 0 * k.t], -1)
    fall = top[None] + np.stack([0 * k.t, 0 * k.t, np.maximum(land - k.f, 0) * 0.038], -1) + sway * (np.maximum(land - k.f, 0) / land)[:, None]
    ride = tip + np.array([0, 0, 0.022])
    w = sstep(land - 3, land, k.f)[:, None]
    fpos = fall * (1 - w) + ride * w
    blast = np.clip((k.f - s) / 4, 0, 1)[:, None]
    fpos = fpos + (FW * 0.9 + np.array([0, 0, 0.25]))[None] * blast ** 1.5
    fl = flake_obj(c)
    fsc = np.clip(1 - (k.f - s) / 3, 0, 1)
    bake(fl, 'location', k.bf, fpos)
    bake(fl, 'rotation_euler', k.bf, np.stack([np.radians(K((1, 70), (land, 8), (96, 8))), np.radians(10 * np.sin(k.t * 2)), np.radians(k.f * 3.0)], -1))
    bake(fl, 'scale', k.bf, np.stack([np.maximum(fsc, 0.001)] * 3, -1))
    W.build_puff(c.env, k, tuple(tip[int(np.argmin(np.abs(k.f - s)))] + FW * 0.05), s + 0.5, n=13, speed=1.6, amp=0.10, name='Puff1')
    W.build_burst(c.env, k, tuple(tip[int(np.argmin(np.abs(k.f - s)))] + FW * 0.06), s + 0.3, n=500, speed=2.2, wind=(FW[0] * 1.5, FW[1] * 1.5, 0.3), name='Burst4')
    # eyes : follow the flake, cross on it
    ck.aim_eyes(fpos, weight=K((1, 1), (s - 1, 1), (s + 2, 0), (96, 0)), conv=K((1, 0.4), (land - 8, 0.9), (land, 1.0), (s, 1.0)),
                maxyaw=12, maxpitch=17, bias=0, maxconv=K((1, 2), (land - 6, 6), (land, 10), (s, 10), (s + 4, 2)))
    # ---- star : hovers in front-left, watching, then is blown away tumbling
    hp_ = head_pt(c)
    hover = hp_[0] + FW * 0.62 - LF * 0.42 + np.array([0, 0, 0.10])
    pos = np.tile(hover, (k.n, 1)) + np.stack([0.02 * np.sin(k.t * 2.1), 0.02 * np.cos(k.t * 1.7), 0.025 * np.sin(k.t * 2 * math.pi * 0.9)], -1)
    pos = pos + (np.array([0, 0, 0.05]) - LF * 0.06)[None] * sstep(s - 14, s - 4, k.f)[:, None]     # leans in curiously
    bl = np.clip((k.f - s) / 9, 0, 1)
    pos = pos + (FW * 2.6 - LF * 1.0 + np.array([0, 0, 0.9]))[None] * (bl ** 1.3)[:, None]
    rot = np.stack([K((1, -10), (s, -10)) + 900 * bl, 8 * np.sin(k.t * 1.3) + 620 * bl, k.const(H - 160) + 300 * bl], -1)
    glow = 0.95 + k.pulse([(12, 0.10), (36, 0.12)], 1.6) + 0.35 * np.exp(-np.maximum(k.f - s, 0) / 3) * (k.f > s)
    scl = 1 + 0.25 * np.exp(-((k.f - s - 1) / 2.0) ** 2)
    star_anim(c, pos, rot, glow, np.stack([scl, 1 / scl, scl], -1), curl=K((1, 0), (s - 4, 0.15), (s, -0.6), (s + 6, 0.2)),
              swirl=K((s, 0), (s + 2, 0.9), (s + 8, -0.4)), e_out=40.0)
    # ---- camera : slow push during the build-up, a small kick on the sneeze
    e = sstep(-6, s, k.f)[:, None]
    cp = cam0 - cdir * 0.70 * e + np.array([0, 0, -0.04]) * e
    kick = np.exp(-np.maximum(k.f - s, 0) / 3) * (k.f >= s) * np.sin((k.f - s) * 1.9)
    cp = cp + cdir[None] * (0.03 * kick)[:, None]
    tg = smooth(hp_ * 0.7 + tip * 0.3, 4) + np.array([0, 0, 0.10])
    c.focus_pt = hp_[0]
    camera(c, cp, tg, K((1, 50), (s, 58), (96, 58)), tip * 0.5 + hp_ * 0.5, k.const(1.2))
    night_light(c, cp, pos, 0.62 * glow, key_from=cdir * 5 + np.array([1.5, 0, 3.6]), eye_at=cdir * 5 + np.array([-1.0, 0, 4.0]), fill=170)
    calm_snow(c, 1400, (0, 0), 4.5)
    return c


# shot 23 : the star, head-first in a snowdrift, pops out and shakes it off
def shot23():
    S = np.array([1.45, -3.55])
    gS = float(g0([S[0]], [S[1]])[0])
    cam0 = np.array([S[0] + 1.35, S[1] - 1.45, gS + 0.36])
    c = night_base(23, cam0, heading_to(cam0[:2], (0, 0)), half=40, rmin=0.4,
                   mounds=NIGHT_MOUNDS + [(S[0] + 0.15, S[1] + 0.25, 0.55, 0.45, 0.16)])
    k, ck = c.clip, c.ck; K = k.c
    gS = float(g0([S[0]], [S[1]])[0])
    Hp = heading_to((0, 0), S)
    # Pip in the distance, worried, then relieved
    ck.set(heading=Hp, rootx=0.0, rooty=0.0, rootz=float(g0([0.0], [0.0])[0]))
    plant_feet(c, np.array([0.0, 0.0]), Hp, 0.205, g0)
    ck.set(hpitch=K((1, 10), (30, 12), (40, 4), (72, 2)), hroll=K((1, -10), (30, -12), (42, 6), (72, 4)), lean=K((1, 6), (30, 8), (40, 2)),
           sad=K((1, 0.9), (30, 0.9), (42, 0.1)), up=K((1, 0.7), (36, 1.1), (50, 0.6)), cheek=K((36, 0), (48, 0.7)), jaw=K((1, 2), (36, 8), (48, 10), (72, 8)),
           abdL=K((1, 20), (30, 22), (40, 34), (72, 26)), abdR=K((1, 20), (30, 22), (40, 34), (72, 26)), blink=K((18, 0), (20, 1), (23, 0)))
    breathing(c, 1.2, 0.3)
    ck.bake_all()
    # star
    dive = S + np.array([-0.2, 0.25])
    p_in = np.array([dive[0] - 1.6, dive[1] + 1.2, gS + 1.6])
    stuck = np.array([S[0], S[1], gS - 0.06])
    pop = np.array([S[0] + 0.05, S[1] - 0.05, gS + 0.55])
    pos = k.v((1, p_in), (6, stuck), (29, stuck), (34, pop + np.array([0, 0, 0.10])), (38, pop), (54, pop), (60, pop + np.array([-0.4, 0.5, 0.25])), (72, np.array([-0.6, 0.6, 1.9])))
    pos[:, 2] += K((6, 0), (9, -0.015), (13, 0.0), (29, 0.0)) + 0.02 * np.sin(k.t * 31) * K((10, 0), (14, 1), (26, 1), (29, 0))
    shake = np.sin((k.f - 38) * 2.2) * K((37, 0), (39, 1), (50, 1), (53, 0))
    rot = np.stack([K((1, 300), (6, 205), (29, 200), (34, 0), (72, 0)) + 28 * shake, K((1, 0), (29, 10), (36, -20), (72, 0)) + 55 * shake,
                    K((1, 40), (34, Hp + 180 - 20), (72, Hp + 180 + 30))], -1)
    st = K((1, 1.0), (29, 1.0), (31, 0.78), (34, 1.22), (38, 0.94), (42, 1.03), (46, 1.0), (54, 1.0), (58, 1.15), (72, 1.15))
    glow = K((1, 1.0), (6, 1.0), (10, 0.35), (28, 0.45), (32, 1.2), (72, 1.05)) + k.pulse([(40, 0.25), (44, 0.25), (48, 0.25)], 0.8)
    star_anim(c, pos, rot, glow, np.stack([1 / np.sqrt(st), 1 / np.sqrt(st), st], -1), curl=K((1, 0), (29, 0.5), (34, -0.5), (40, 0.1)),
              swirl=0.8 * shake, droop=K((10, 0), (20, 0.6), (29, 0.6), (33, 0)), e_out=40.0)
    W.build_puff(c.env, k, (stuck[0], stuck[1], gS + 0.08), 6.2, n=13, speed=1.7, amp=0.12, name='Puff2')
    W.build_burst(c.env, k, (stuck[0], stuck[1], gS + 0.05), 6.0, n=900, speed=2.6, wind=(0.4, -0.3, 0), name='Burst5')
    W.build_puff(c.env, k, (stuck[0], stuck[1], gS + 0.06), 30.0, n=10, speed=1.3, amp=0.08, name='Puff3')
    W.build_burst(c.env, k, tuple(pop), 39.0, n=700, speed=2.0, wind=(0, 0, 0.2), name='Burst6')
    # camera : low, on the drift; Pip soft in the back
    cp = cam0 + np.array([0, 0, 0.12]) * sstep(28, 40, k.f)[:, None]
    tg = smooth(k.v((1, stuck + np.array([0, 0, 0.12])), (30, stuck + np.array([0, 0, 0.14])), (40, pop), (56, pop), (66, pop + np.array([-0.3, 0.4, 0.4]))), 4)
    c.focus_pt = np.array([S[0], S[1], gS + 0.3])
    camera(c, cp, tg, k.const(42), smooth(pos, 3), k.const(1.6))
    night_light(c, cp, pos, 0.55 * glow, key_from=np.array([1.0, -4.0, 3.0]), eye_at=np.array([2.5, -3.0, 4.0]), fill=120, rim=220, atm_start=4.0)
    calm_snow(c, 1500, (S[0], S[1]), 4.5)
    return c


# shot 24 : the star comes back, boops the beak; giggles
BOOP = 44.0


def shot24():
    H = 18.0; FW = fwd(H); LF = left(H)
    a = math.radians(H + 62)
    cdir = np.array([math.sin(a), -math.cos(a), 0.0])
    cam0 = cdir * 4.6 + np.array([0, 0, 1.25])
    c = night_base(24, cam0, heading_to(cam0[:2], (0, 0)), half=38, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    ck.set(heading=H, rootx=0.0, rooty=0.0, rootz=float(g0([0.0], [0.0])[0]))
    plant_feet(c, np.array([0.0, 0.0]), H, 0.205, g0)
    b = BOOP
    gig = np.sin((k.f - b - 6) * 2 * math.pi / 4.2) * K((b + 5, 0), (b + 8, 1), (80, 1), (90, 0.3), (96, 0))
    ck.set(hpitch=K((1, -6), (16, -2), (28, 6), (b - 4, 8), (b, 3), (b + 3, -4), (b + 8, -2), (80, -4), (96, -12)) + 3 * gig,
           hyaw=K((1, 18), (14, 8), (28, 0), (b, 0), (b + 10, -4), (96, -10)),
           hroll=K((1, 0), (28, -8), (b - 4, -10), (b + 4, 0), (b + 12, 6), (80, 8), (96, 4)),
           lean=K((1, -2), (16, 2), (28, 4), (b, 2), (b + 3, -5), (b + 10, 2), (96, -2)),
           squash=K((1, 1.0), (b, 1.0), (b + 2, 0.97), (b + 6, 1.02), (b + 10, 1.0)) + 0.012 * gig,
           bob=K((1, 0), (b + 2, -0.01), (b + 6, 0.01), (b + 10, 0)) + 0.012 * gig,
           lidU=K((1, 50), (16, 46), (b - 3, 48), (b, 54), (b + 4, 40), (b + 8, 23), (96, 23)), lidD=K((1, -42), (b, -44), (b + 4, -30), (b + 8, 23), (96, 23)),
           arcU=K((b + 4, 0.55), (b + 8, 1.05)), arcD=K((b + 4, -0.55), (b + 8, 1.05)),
           sad=K((1, 0.6), (20, 0.5), (32, 0.0)), up=K((1, 0.4), (20, 0.9), (b, 1.1), (b + 6, 0.6), (96, 0.5)),
           cheek=K((1, 0.0), (30, 0.4), (b + 6, 0.95), (96, 0.9)), squint=K((b + 4, 0), (b + 8, 1.0)),
           jaw=K((1, 2), (20, 6), (b - 2, 3), (b + 2, 1), (b + 6, 13), (96, 12)) + 4 * np.abs(gig),
           blink=K((10, 0), (12, 1), (15, 0)))
    flap = K((b + 6, 0), (b + 10, 1), (84, 1), (94, 0.2)) * (22 + 12 * np.sin(2 * math.pi * 2.6 * k.t))
    ab = K((1, 8), (b, 10), (b + 6, 14), (96, 12)) + flap
    ck.set(abdL=k.delay(ab, 1.0), abdR=ab, fwdL=K((1, 6), (b + 6, 2)), fwdR=K((1, 6), (b + 6, 2)))
    for s_ in 'LR':
        a_ = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a_, 3.2, 0.35) - a_) * 1.3
    ck.set(windx=k.const(-0.006), flutter=k.const(0.02))
    breathing(c, 0.9, 0.25)
    follow_through(c)
    ck.bake_all()
    resolve_flippers(c, 0.02, 3)
    tip = beak_tips(c)
    hp_ = head_pt(c)
    ib = int(np.argmin(np.abs(k.f - b)))
    boop = tip[ib] + FW * 0.185 + np.array([0, 0, 0.01])
    front = boop + FW * 0.30 + np.array([0, 0, 0.04])
    back_ = boop + FW * 0.46 + np.array([0, 0, 0.12])
    enter = hp_[0] + LF * 2.2 + FW * 1.3 + np.array([0, 0, 0.9])
    side = hp_[0] - LF * 0.48 + FW * 0.30 + np.array([0, 0, 0.18])
    p = k.v((1, enter), (14, front + LF * 0.25 + np.array([0, 0, 0.2])), (22, front), (34, front), (b - 4, back_), (b - 0.6, boop), (b + 0.4, boop),
            (b + 7, front + np.array([0, 0, 0.25])), (b + 20, side + np.array([0, 0, 0.12])), (96, side))
    q = smooth(p, 1); wl = np.exp(-((k.f - b) / 1.2) ** 2)[:, None]
    pos = q * (1 - wl) + p * wl
    pos[:, 2] += 0.015 * np.sin(k.t * 2 * math.pi * 1.1) * K((16, 1), (b - 6, 1), (b - 2, 0), (b + 8, 0), (b + 14, 1))
    spin = K((1, 0), (14, 200), (24, 360), (b + 4, 360), (b + 16, 720), (96, 730))
    rot = np.stack([K((1, -30), (22, 0), (96, 0)), spin, k.const(heading_to((0, 0), cam0[:2]))], -1)
    glow = 1.0 + k.pulse([(26, 0.12), (b + 2, 0.45), (b + 10, 0.3), (b + 16, 0.3), (b + 22, 0.25)], 1.0)
    st = K((1, 1), (b - 1, 1), (b, 0.86), (b + 3, 1.10), (b + 7, 1.0))
    star_anim(c, pos, rot, glow, np.stack([1 / np.sqrt(st), 1 / np.sqrt(st), st], -1), curl=K((b - 4, 0.2), (b, -0.3), (b + 6, 0)),
              swirl=np.clip(-k.spring(np.gradient(np.radians(spin)) * 1.4, 3.0, 0.4), -0.8, 0.8), e_out=42.0)
    ck.aim_eyes(pos, weight=K((1, 0.6), (12, 1), (b + 3, 1), (b + 7, 0), (96, 0)), conv=K((1, 0.4), (b - 6, 0.9), (b, 1.0), (b + 4, 0.4)),
                maxyaw=14, maxpitch=14, maxconv=K((1, 2), (b - 8, 7), (b, 9), (b + 6, 2)))
    e = sstep(-4, 110, k.f)[:, None]
    cp = cam0 - cdir * 0.25 * e
    tg = smooth(hp_ * 0.55 + pos * 0.45, 6) + np.array([0, 0, 0.08])
    c.focus_pt = hp_[0]
    camera(c, cp, tg, k.const(45), smooth(hp_ * 0.6 + tip * 0.4, 3), k.const(1.4))
    night_light(c, cp, pos, 0.62 * glow, key_from=cdir * 5 + np.array([1.0, 0, 3.6]), eye_at=cdir * 5 + np.array([-1.0, 0, 4.0]), fill=170)
    rays_on(c, pos, cp, glow, 0.045)
    calm_snow(c, 1400, (0, 0), 4.5)
    return c


# ============================================================================ CLIP 3 : THE STARS
FAMILY = [(0.50, 1.0), (0.33, 1.0), (0.78, 0.9), (0.88, 0.8), (0.60, 0.8), (0.10, 0.7), (0.42, 0.9), (0.70, 1.0), (0.95, 0.7), (0.20, 0.9)]


def family(c, n=10):
    return [mini_star(c, f'Fam{i}', dh, sat, 2.6) for i, (dh, sat) in enumerate(FAMILY[:n])]


def descend_paths(k, n, f0, f1, target, r_end=1.25, z_end=1.55, seed=3, start_alt=(9, 15)):
    """family drifts down from the aurora on lazy spirals to a ring around `target`"""
    rng = np.random.default_rng(seed); P = []
    for i in range(n):
        a0 = rng.random() * 2 * math.pi
        start = np.array([target[0] + rng.uniform(-9, 9), target[1] + rng.uniform(12, 24), rng.uniform(*start_alt)])
        ang = a0 + 2 * math.pi * i / n
        end = np.array([target[0] + r_end * math.cos(ang), target[1] + r_end * math.sin(ang), z_end + 0.25 * math.sin(3 * ang)])
        u = np.clip((k.f - f0 - i * 2.0) / (f1 - f0), 0, 1); u = u * u * (3 - 2 * u)
        p = start[None] * (1 - u[:, None]) + end[None] * u[:, None]
        sw = (1 - u) * 0.9
        p = p + np.stack([sw * np.sin(k.t * 1.3 + i), sw * np.cos(k.t * 1.1 + i), 0 * u], -1)
        P.append(p)
    return P


# shot 31 : together under the aurora... a shooting star, then lights coming down
def shot31():
    X0 = np.array([-0.30, 0.0])
    cam0 = np.array([0.40, -7.4, 1.05])
    c = night_base(31, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    ck.set(heading=180.0, rootx=X0[0], rooty=X0[1], rootz=float(g0([X0[0]], [X0[1]])[0]))
    ck.set(hpitch=K((1, -12), (30, -14), (40, -24), (60, -20), (96, -24)) + k.drift(0.4, 0.3, 4),
           hroll=K((1, -12), (28, -12), (36, 2), (96, 4)), hyaw=K((1, -4), (24, 10), (34, -6), (96, -2)),
           sit=K((1, 0.10), (30, 0.10), (44, 0.02)), lean=K((1, -2), (40, -5), (96, -6)), roll=K((1, -3), (30, -3), (40, 0)),
           abdL=K((1, 7), (40, 9), (96, 12)), abdR=K((1, 13), (40, 12), (96, 14)), fwdL=k.const(4), fwdR=k.const(6))
    plant_feet(c, X0, 180.0, 0.205, g0)
    ck.set(windx=-0.010 + k.drift(0.008, 0.35, 2), flutter=k.const(0.02))
    breathing(c, 0.42, 0.45)
    follow_through(c)
    ck.bake_all()
    snug = head_pt(c, (-0.735, -0.02, 1.395))
    lift_ = sstep(40, 70, k.f)[:, None]
    pos = smooth(snug, 2) * (1 - lift_) + (snug + np.array([-0.25, 0.10, 0.40])) * lift_
    glow = 1.0 + k.pulse([(8, 0.12), (50, 0.25), (62, 0.3), (74, 0.35), (86, 0.4)], 1.4)
    rot = np.stack([k.const(0), K((1, 18), (40, 18), (70, -10), (96, 0)) + k.drift(1.5, 0.4, 7), K((1, 10), (60, -20), (96, -30))], -1)
    star_anim(c, pos, rot, glow, None, curl=K((1, -0.15), (50, -0.15), (70, 0.2)), e_out=44.0)
    # shooting star across the sky
    A = np.array([-38.0, 60.0, 34.0]); B = np.array([22.0, 70.0, 22.0])
    u = np.clip((k.f - 14) / 16, 0, 1)
    sp = A[None] + (B - A)[None] * u[:, None]
    tr = W.build_trail(c.env, 9.0, 0.35, 'Shoot')
    tr.rotation_mode = 'QUATERNION'
    q = Vector(tuple(A - B)).normalized().to_track_quat('Y', 'Z')
    bake(tr, 'location', k.bf, sp); bake(tr, 'rotation_quaternion', k.bf, np.tile(np.array(tuple(q)), (k.n, 1)))
    g_ = np.sin(np.pi * u) * (k.f >= 14) * (k.f <= 30)
    bake(tr, 'scale', k.bf, np.stack([np.maximum(g_, 0.001)] * 3, -1)); bake(tr, '["amp"]', k.bf, g_)
    # the family comes down
    fam = family(c)
    P = descend_paths(k, len(fam), 36, 150, np.array([X0[0], X0[1] + 2.5]), r_end=2.2, z_end=4.0, start_alt=(14, 22))
    for i, ((o, lo), p) in enumerate(zip(fam, P)):
        gi = K((1, 0), (34 + i * 2, 0), (44 + i * 2, 1.0)) * (1 + 0.15 * np.sin(k.t * (3 + i * 0.4) + i))
        anim_obj(c, o, p, np.stack([k.f * (5 + i), k.f * (3 + i * 0.5), k.const(20 * i)], -1), np.full(k.n, 0.55 + 0.06 * (i % 3)), gi, i * 1.7, lo, 3.0)
    e = smooth(sstep(0, 110, k.f), 8)[:, None]
    cp = cam0 * (1 - e) + np.array([0.30, -9.2, 0.95]) * e
    tg = np.array([0.15, 0, 1.6]) * (1 - e) + np.array([0.15, 0, 3.0]) * e
    c.focus_pt = np.array([X0[0], X0[1], 1.2])
    camera(c, cp, tg, 32 * (1 - e[:, 0]) + 26 * e[:, 0], np.tile(np.array([X0[0], -0.3, 1.2]), (k.n, 1)), k.const(1.2))
    night_light(c, cp, pos, 0.62 * glow, aur=K((1, 0.85), (40, 1.1), (96, 1.25)))
    rays_on(c, pos, cp, glow, 0.05)
    calm_snow(c, 1500)
    return c


# shot 32 : wonder - Pip's face lit by the coloured lights, the star trembling with joy
def shot32():
    H = -12.0; FW = fwd(H); LF = left(H)
    a = math.radians(H + 14)
    cdir = np.array([math.sin(a), -math.cos(a), 0.0])
    cam0 = cdir * 4.3 + np.array([0, 0, 1.10])
    c = night_base(32, cam0, heading_to(cam0[:2], (0, 0)), half=38, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    ck.set(heading=H, rootx=0.0, rooty=0.0, rootz=float(g0([0.0], [0.0])[0]))
    plant_feet(c, np.array([0.0, 0.0]), H, 0.205, g0)
    ck.set(hpitch=K((1, -18), (40, -22), (72, -20)), hyaw=K((1, -6), (24, 8), (46, -10), (72, 4)), hroll=K((1, 4), (30, -4), (60, 6), (72, 5)),
           lean=K((1, -3), (72, -6)),
           lidU=K((1, 56), (10, 60), (72, 60)), lidD=K((1, -46), (72, -48)), up=K((1, 0.8), (12, 1.2), (72, 1.1)),
           jaw=K((1, 4), (12, 10), (40, 8), (72, 9)), cheek=K((1, 0.1), (50, 0.4), (72, 0.5)),
           blink=K((36, 0), (38, 1), (41, 0)),
           abdL=K((1, 10), (20, 18), (72, 22)), abdR=K((1, 10), (20, 18), (72, 22)), fwdL=k.const(6), fwdR=k.const(6))
    ck.set(windx=k.const(-0.006), flutter=k.const(0.02))
    breathing(c, 0.7, 0.4)
    follow_through(c)
    ck.bake_all()
    hp_ = head_pt(c)
    # star : beside the head, trembling, little hops upward
    side = hp_[0] - LF * 0.50 + FW * 0.20 + np.array([0, 0, 0.12])
    hop = np.abs(np.sin((k.f - 4) * math.pi / 9)) * 0.08
    pos = np.tile(side, (k.n, 1)) + np.stack([0.006 * np.sin(k.t * 40), 0.006 * np.cos(k.t * 37), hop], -1) + np.array([0, 0, 0.12]) * sstep(30, 72, k.f)[:, None]
    rot = np.stack([K((1, -40), (72, -50)), 10 * np.sin(k.t * 9), k.const(H + 180 - 30)], -1)
    glow = 1.1 + k.pulse([(6, 0.3), (16, 0.35), (26, 0.4), (36, 0.4), (46, 0.45), (56, 0.5), (66, 0.5)], 0.7)
    star_anim(c, pos, rot, glow, None, curl=k.const(-0.2), swirl=0.15 * np.sin(k.t * 9), e_out=40.0)
    # family drifting across, above & around the face
    fam = family(c, 7)
    rng = np.random.default_rng(32)
    ctr = hp_[0] + np.array([0, 0, 0.8]) + FW * 0.4
    for i, (o, lo) in enumerate(fam):
        r = 1.0 + 0.5 * rng.random(); ph = rng.random() * 6.28; z = 0.3 + 1.2 * rng.random()
        th = ph + 0.55 * k.t * (1 if i % 2 else -1)
        p = ctr + np.stack([r * np.cos(th), r * np.sin(th) * 0.8 + 0.6, z + 0.1 * np.sin(k.t * 1.5 + i) - 0.4 * sstep(1, 72, k.f)], -1)
        anim_obj(c, o, p, np.stack([k.f * (5 + i), k.f * 4, k.const(20 * i)], -1), np.full(k.n, 0.5 + 0.05 * (i % 3)), 1.0 + 0.15 * np.sin(k.t * (3 + i * .4) + i), i * 1.3, lo, 3.2)
    ck.aim_eyes(ctr + np.stack([0.4 * np.sin(k.t * 0.9), 0 * k.t, 0 * k.t], -1), weight=0.8, conv=0.2, maxyaw=12, maxpitch=16)
    e = sstep(-6, 80, k.f)[:, None]
    cp = cam0 - cdir * 0.30 * e - np.array([0, 0, 0.05]) * e
    tg = hp_ + np.array([0, 0, 0.12])
    c.focus_pt = hp_[0]
    camera(c, cp, tg, k.const(52), hp_ + FW * 0.2, k.const(1.4))
    night_light(c, cp, pos, 0.62 * glow, key_from=cdir * 5 + np.array([1.5, 0, 3.6]), eye_at=cdir * 5 + np.array([-1.0, 0, 4.2]), fill=150, aur=k.const(1.2))
    calm_snow(c, 1300, (0, 0), 4.5)
    return c


# shot 33 : the ring of lights; the star rises, hesitates, comes back for a last boop, and goes
B33 = 70.0


def shot33():
    H = -12.0; FW = fwd(H); LF = left(H)
    a = math.radians(H + 48)
    cdir = np.array([math.sin(a), -math.cos(a), 0.0])
    cam0 = cdir * 5.6 + np.array([0, 0, 1.35])
    c = night_base(33, cam0, heading_to(cam0[:2], (0, 0)), half=40, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    ck.set(heading=H, rootx=0.0, rooty=0.0, rootz=float(g0([0.0], [0.0])[0]))
    plant_feet(c, np.array([0.0, 0.0]), H, 0.205, g0)
    b = B33
    ck.set(hpitch=K((1, -16), (20, -26), (40, -28), (52, -18), (62, 0), (b - 3, 6), (b, 2), (b + 6, -4), (90, -24), (108, -30)),
           hyaw=K((1, -4), (40, 4), (60, 0), (96, -6), (108, -4)), hroll=K((1, 4), (40, 8), (54, -6), (b, 0), (b + 10, -8), (108, -6)),
           lean=K((1, -4), (40, -6), (62, 2), (b, 3), (b + 4, -3), (108, -6)),
           lidU=K((1, 56), (44, 58), (54, 50), (b - 4, 52), (b + 2, 36), (b + 6, 23), (b + 26, 23), (b + 32, 48), (108, 50)),
           lidD=K((1, -46), (b - 4, -44), (b + 2, -30), (b + 6, 23), (b + 26, 23), (b + 32, -40), (108, -40)),
           arcU=K((b + 2, 0.55), (b + 6, 1.05), (b + 26, 1.05), (b + 32, 0.55)), arcD=K((b + 2, -0.55), (b + 6, 1.05), (b + 26, 1.05), (b + 32, -0.55)),
           up=K((1, 1.0), (44, 1.0), (54, 0.4), (b, 0.8), (b + 30, 0.6), (108, 0.9)), sad=K((1, 0), (44, 0), (54, 0.8), (62, 0.6), (b, 0.2), (b + 30, 0.4), (108, 0.55)),
           cheek=K((1, 0.3), (50, 0.0), (b, 0.3), (b + 8, 0.9), (b + 26, 0.6), (108, 0.2)), squint=K((b + 2, 0), (b + 6, 0.8), (b + 26, 0.6), (b + 32, 0)),
           jaw=K((1, 6), (40, 6), (54, 1), (b, 0), (b + 8, 5), (b + 26, 2), (108, 3)),
           abdL=K((1, 18), (40, 26), (54, 40), (62, 22), (b, 14), (90, 18), (108, 30)), abdR=K((1, 18), (40, 26), (54, 44), (62, 24), (b, 14), (90, 18), (108, 28)),
           fwdL=K((1, 4), (50, 30), (62, 8)), fwdR=K((1, 4), (50, 34), (62, 8)))
    ck.set(windx=k.const(-0.006), flutter=k.const(0.02))
    breathing(c, 0.8, 0.35)
    follow_through(c)
    ck.bake_all()
    resolve_flippers(c, 0.02, 3)
    tip = beak_tips(c); hp_ = head_pt(c)
    ib = int(np.argmin(np.abs(k.f - b)))
    boop = tip[ib] + FW * 0.185 + np.array([0, 0, 0.01])
    side = hp_[0] - LF * 0.50 + FW * 0.20 + np.array([0, 0, 0.24])
    high = np.array([0.0, 0.25, 2.55]); hes = np.array([0.15, 0.25, 2.30])
    front = boop + FW * 0.32 + np.array([0, 0, 0.10])
    away = np.array([0.4, 1.5, 6.5])
    p = k.v((1, side), (14, side + np.array([0, 0, 0.1])), (36, high), (46, hes), (54, hes + np.array([0, 0, -0.05])), (62, front + np.array([0, 0, 0.25])),
            (b - 4, front), (b - 0.6, boop), (b + 0.4, boop), (b + 8, front + np.array([0, 0, 0.3])), (b + 22, high + np.array([0, 0, 0.4])), (108, away))
    q = smooth(p, 1); wl = np.exp(-((k.f - b) / 1.2) ** 2)[:, None]
    pos = q * (1 - wl) + p * wl
    rot = np.stack([K((1, -20), (108, -20)), K((1, 0), (36, 180), (46, 200), (62, 360), (b + 8, 380), (108, 720)), k.const(heading_to((0, 0), cam0[:2]))], -1)
    glow = 1.15 + k.pulse([(20, 0.2), (40, 0.25), (b + 1, 0.6), (b + 12, 0.35), (b + 24, 0.3)], 1.2)
    st = K((1, 1), (b - 1, 1), (b, 0.86), (b + 3, 1.10), (b + 7, 1.0))
    star_anim(c, pos, rot, glow, np.stack([1 / np.sqrt(st), 1 / np.sqrt(st), st], -1), curl=K((40, 0), (50, 0.4), (60, 0), (b, -0.3), (b + 6, 0)),
              droop=K((40, 0), (48, 0.5), (58, 0)), e_out=42.0)
    # ring of the family
    fam = family(c, 10)
    for i, (o, lo) in enumerate(fam):
        ph = 2 * math.pi * i / len(fam)
        th = ph + 0.45 * k.t
        r = 1.55 + 0.1 * math.sin(i * 1.7)
        rise = sstep(b + 10, 108, k.f) * (2.5 + 0.3 * i)
        p_ = np.stack([r * np.cos(th), 0.2 + r * np.sin(th), 2.15 + 0.25 * np.sin(th * 2 + i) + rise], -1)
        anim_obj(c, o, p_, np.stack([k.f * (5 + i), k.f * 4, k.const(20 * i)], -1), np.full(k.n, 0.55 + 0.05 * (i % 3)), 1.0 + 0.15 * np.sin(k.t * (3 + i * .4) + i), i * 1.1, lo, 3.0)
    ck.aim_eyes(pos, weight=K((1, 1), (b + 3, 1), (b + 6, 0), (b + 28, 0), (b + 32, 1)), conv=K((1, 0.3), (b - 6, 0.9), (b, 1.0), (b + 4, 0.3)),
                maxyaw=14, maxpitch=17, maxconv=K((1, 2), (b - 8, 7), (b, 9), (b + 6, 2)))
    e = smooth(sstep(-4, 120, k.f), 6)[:, None]
    cp = cam0 - cdir * 0.35 * e + np.array([0, 0, 0.15]) * e
    tg = smooth(hp_ * 0.6 + np.clip(pos, -9, np.array([9, 9, 2.6])) * 0.4, 8) + np.array([0, 0, 0.15])
    c.focus_pt = hp_[0]
    camera(c, cp, tg, k.const(38), hp_, k.const(1.4))
    night_light(c, cp, pos, 0.62 * glow, key_from=cdir * 5 + np.array([1.5, 0, 3.6]), eye_at=cdir * 5 + np.array([-1.0, 0, 4.2]), fill=150, aur=k.const(1.25))
    rays_on(c, pos, cp, glow, 0.045)
    calm_snow(c, 1500, (0, 0), 5)
    return c


# shot 34 : the lights rise into the sky. Pip waves. One star blinks twice - lub-dub.
def shot34():
    X0 = np.array([-0.30, 0.0])
    cam0 = np.array([0.45, -6.6, 1.05])
    c = night_base(34, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    ck.set(heading=180.0, rootx=X0[0], rooty=X0[1], rootz=float(g0([X0[0]], [X0[1]])[0]))
    wave = np.sin((k.f - 30) * 2 * math.pi / 13) * K((28, 0), (34, 1), (64, 1), (72, 0))
    ck.set(hpitch=K((1, -24), (40, -30), (80, -34), (108, -32)) + k.drift(0.4, 0.3, 4),
           hroll=K((1, 4), (40, -6), (84, 8), (108, 10)), hyaw=K((1, -2), (108, 2)),
           lean=K((1, -4), (108, -7)), roll=K((1, 0), (34, -2), (70, -2), (84, 0)),
           abdL=K((1, 12), (108, 12)), abdR=K((1, 14), (28, 20), (34, 95), (64, 95), (74, 26), (108, 22)) + 18 * wave,
           fwdL=k.const(4), fwdR=K((1, 6), (34, 20), (64, 20), (74, 8)) + 6 * wave,
           squash=1 + K((84, 0), (88, 0.02), (93, -0.02), (98, 0.0)), bob=K((84, 0), (88, 0.02), (93, -0.015), (98, 0)))
    for s_ in 'LR':
        a_ = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a_, 3.0, 0.3) - a_) * 1.2
    plant_feet(c, X0, 180.0, 0.205, g0)
    ck.set(windx=-0.010 + k.drift(0.008, 0.35, 2), flutter=k.const(0.02))
    breathing(c, 0.42, 0.45)
    follow_through(c)
    ck.bake_all()
    # star + family spiral up into the sky
    S0 = np.array([0.3, 1.8, 6.2])
    top = np.array([-6.0, 90.0, 52.0])
    u = sstep(1, 80, k.f)
    th = 2 * math.pi * 0.8 * u
    pos = S0[None] * (1 - u[:, None]) + top[None] * u[:, None] + np.stack([0.8 * np.cos(th), 0.8 * np.sin(th), 0 * u], -1) * (1 - u[:, None])
    beats = [(86, 0.9), (98, 0.8)]
    glow = 1.2 + 0.6 * u + 2.5 * k.pulse(beats, 1.6)
    sc = 1 + 2.2 * u + 1.6 * k.pulse(beats, 1.6)
    star_anim(c, pos, np.stack([k.const(0), k.f * 3, k.const(0)], -1), glow, np.stack([sc, sc, sc], -1), e_out=44.0)
    fam = family(c, 10)
    for i, (o, lo) in enumerate(fam):
        ph = 2 * math.pi * i / len(fam)
        ui = sstep(-4 + i * 2, 70 + i * 2, k.f)
        tgt = top + np.array([math.cos(ph) * 12, 0, math.sin(ph) * 7 + 3])
        st0 = np.array([1.6 * math.cos(ph), 0.2 + 1.6 * math.sin(ph), 4.8 + 0.3 * i])
        p_ = st0[None] * (1 - ui[:, None]) + tgt[None] * ui[:, None]
        anim_obj(c, o, p_, np.stack([k.f * (5 + i), k.f * 4, k.const(20 * i)], -1), 0.55 + 2.0 * ui, 1.1 + 0.6 * ui, i * 1.1, lo, 3.0 * (1 - ui))
    e = smooth(sstep(0, 108, k.f), 8)[:, None]
    cp = cam0 * (1 - e) + np.array([0.30, -10.5, 1.35]) * e
    tg = np.array([0.1, 0, 2.0]) * (1 - e) + np.array([0.1, 0, 3.6]) * e
    c.focus_pt = np.array([X0[0], X0[1], 1.2])
    camera(c, cp, tg, 30 * (1 - e[:, 0]) + 26 * e[:, 0], np.tile(np.array([X0[0], -0.3, 1.2]), (k.n, 1)), k.const(1.4))
    night_light(c, cp, np.tile(np.array([X0[0], X0[1] - 0.2, 1.4]), (k.n, 1)), K((1, 0.3), (60, 0.0)) + 0.5 * k.pulse(beats, 1.6),
                aur=K((1, 1.25), (108, 1.0)))
    calm_snow(c, 1500)
    return c


if __name__ == '__main__':
    which = [int(a) for a in sys.argv[sys.argv.index('--') + 1:]]
    for s in which:
        t0 = time.time()
        c = globals()[f'shot{s}']()
        F.finish(c)
        print('built in %.1fs' % (time.time() - t0))
