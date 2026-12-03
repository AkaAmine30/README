"""KEEP WARM - sequels II.  blender -b -P film3.py -- <shot>
Clip 4 "Moka"            : shots 41-44  (a new friend; the stars return, spin around them and burst)
Clip 5 "The Fairy World" : shots 51-54  (glowing crystal garden, the crystal tree, Pip's star reborn)
Second character: MOKA, a fluffy brown king-penguin chick (same rig, recoloured, 0.9 scale, teal eyes).
"""
import bpy, sys, os, math, time, colorsys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film as F
import film2 as F2
from film2 import *          # night_base, night_light, calm_snow, rays_on, mini_star, anim_obj, family, helpers
from geo import fbm, sstep as gsstep, quadsphere
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import fairy as FY

LEN3 = {41: 108, 42: 120, 43: 108, 44: 144, 51: 120, 52: 96, 53: 120, 54: 144}
F.LEN.update(LEN3)
CLIPS = {4: (41, 42, 43, 44), 5: (51, 52, 53, 54)}
MS = 0.90                      # Moka's size


# ============================================================================ MOKA
def _lin(h): return np.array(rgb(h)[:3])


M_DARK, M_BROWN, M_LIGHT, M_BELLY = _lin('1e0f08'), _lin('42200f'), _lin('58301a'), _lin('74462c')
M_FACE, M_BLUSH = _lin('b97650'), _lin('e98070')


def moka_color(P, rng=None):
    import chick as CH
    jit = 1.1 if rng is not None else 0
    wm = CH.white_mask(P, jit, rng)
    n = fbm(P * 2.2 + 5, 3)
    front = gsstep(0.30, -0.35, P[:, 1] + 0.10 * n)
    col = lerp(M_BROWN, M_LIGHT, gsstep(-0.5, 0.5, n)[:, None])
    col = lerp(col, M_BELLY, (front * 0.75)[:, None])
    az, el = CH.head_angles(P)
    bz = P[:, 2] + 0.035 * fbm(P * 5, 2)
    cap = gsstep(1.06, 1.14, bz) * (1 - 0.6 * front)
    col = lerp(col, M_DARK, (cap * 0.85)[:, None])
    col = lerp(col, M_FACE, (wm * 0.92)[:, None])
    hp = P.copy(); hp[:, 0] = np.abs(hp[:, 0])
    bl = np.exp(-(np.linalg.norm(hp - np.array([0.315, -0.42, 1.265]), axis=1) / 0.095) ** 2)
    col = lerp(col, M_BLUSH, (bl * 0.6 * wm)[:, None])
    return col


def _ramp_recolor(mat, stops):
    for nd in mat.node_tree.nodes:
        if nd.bl_idname == 'ShaderNodeValToRGB':
            els = nd.color_ramp.elements
            for e, h in zip(els, stops): e.color = rgb(h)


def add_moka(c):
    """append a second chick, recolour it, give it its own controller"""
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(ROOT + '/build/chick.blend') as (src, dst):
        dst.collections = ['CHICK']
    cc = dst.collections[0]; c.sc.collection.children.link(cc)
    obs = {o.name.rsplit('.', 1)[0]: o for o in cc.objects}
    rig = obs['ChickRig']; body = obs['Body']
    rig.scale = (MS, MS, MS)
    furs = [o for o in cc.objects if o.type == 'CURVES']
    lids = {p + s: obs[f'Lid{p}_{s}'] for p in 'UD' for s in 'LR'}
    rng = np.random.default_rng(11)
    # fur colours from rest roots
    for fo in furs:
        a = fo.data.attributes
        n = len(fo.data.curves)
        if 'Lid' in fo.name:
            col = np.tile(M_FACE * 0.95, (n, 1))
        else:
            rr = np.zeros(n * 3, np.float32); a['rroot'].data.foreach_get('vector', rr)
            col = moka_color(rr.reshape(-1, 3).astype(float), rng)
        c4 = np.concatenate([col, np.ones((n, 1))], 1).astype(np.float32)
        a['col'].data.foreach_set('color', c4.ravel())
    # skin under the fur
    for nm in ('Body', 'Flip_L', 'Flip_R'):
        me = obs[nm].data
        at = me.attributes.get('col')
        if at is None: continue
        V = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3).astype(float)
        if at.domain == 'CORNER':
            li = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', li); V = V[li]
        col = moka_color(V)
        c4 = np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32)
        at.data.foreach_set('color', c4.ravel())
    # teal eyes, caramel lids
    eye = obs['Eye_L'].material_slots[0].material
    _ramp_recolor(eye, ['0a2430', '2b8aa3', '1c6680', '0e3445', '050c10'])
    for nd in eye.node_tree.nodes:
        if nd.bl_idname == 'ShaderNodeMix' and nd.data_type == 'RGBA':
            v = tuple(nd.inputs[7].default_value)
            if abs(v[0] - rgb('f2a94a')[0]) < 1e-3: nd.inputs[7].default_value = rgb('9ff0f0')
    lid = obs['LidU_L'].material_slots[0].material
    for nd in lid.node_tree.nodes:
        if nd.bl_idname == 'ShaderNodeMix' and nd.data_type == 'RGBA':
            for j in (6, 7):
                v = tuple(nd.inputs[j].default_value)
                if v[0] > 0.4: nd.inputs[j].default_value = tuple(np.array(rgb('a8693f')) * (1.0 if v[0] < 0.7 else 1.12))
    m = Ctx()
    m.cc = cc; m.rig = rig; m.body = body; m.obs = obs; m.clip = c.clip; m.sc = c.sc
    m.ck = ChickCtl(c.clip, rig, body, furs, lids); m.ck.scale = MS
    for s in 'LR': c.eyecoll.objects.link(obs['Cornea_' + s])
    c.moka = m
    return m


def view(c, who):
    """a ctx whose .ck/.rig/.cc point at Pip (who=None) or Moka"""
    if who is None: return c
    v = Ctx(); v.__dict__.update(c.__dict__); v.ck = who.ck; v.rig = who.rig; v.cc = who.cc
    return v


def ob_(c, who, name):
    return bpy.data.objects[name] if who is None else who.obs[name]


def head_of(c, who=None, local=(0, -0.02, 1.40)):
    rig = c.rig if who is None else who.rig
    k = c.clip; out = np.zeros((k.n, 3))
    for i, fr in enumerate(k.bf):
        c.sc.frame_set(int(fr))
        Mh = rig.matrix_world @ rig.pose.bones['head'].matrix @ rig.data.bones['head'].matrix_local.inverted()
        out[i] = Mh @ Vector(local)
    return out


def beak_of(c, who=None):
    k = c.clip; out = np.zeros((k.n, 3)); o = ob_(c, who, 'BeakU')
    a = np.zeros(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', a); a = a.reshape(-1, 3)
    idx = int(np.argmin(a[:, 1]))
    for i, fr in enumerate(k.bf):
        c.sc.frame_set(int(fr)); dg = bpy.context.evaluated_depsgraph_get()
        V, _ = F._mesh_world(o, dg); out[i] = V[idx]
    return out


def flippers_ok(c, who=None, margin=0.02, iters=3):
    """film.resolve_flippers for either chick"""
    v = view(c, who)
    if who is None: return F.resolve_flippers(c, margin, iters)
    k, ck = c.clip, who.ck
    hid = [(o, o.hide_viewport) for o in who.cc.objects if o.type == 'CURVES']
    for o, _ in hid: o.hide_viewport = True
    sel = {}
    for sn in 'LR':
        me = who.obs['Flip_' + sn].data
        z = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', z)
        sel[sn] = np.nonzero(z.reshape(-1, 3)[:, 2] < 0.74)[0][::6]
    for it in range(iters):
        need = {'L': np.zeros(k.n), 'R': np.zeros(k.n)}
        for i, fr in enumerate(k.bf):
            c.sc.frame_set(int(fr)); dg = bpy.context.evaluated_depsgraph_get()
            B, pol = F._mesh_world(who.obs['Body'], dg)
            bt = BVHTree.FromPolygons([Vector(x) for x in B], pol)
            for sn in 'LR':
                Fv, _ = F._mesh_world(who.obs['Flip_' + sn], dg)
                mm = -9
                for p in Fv[sel[sn]]:
                    q = bt.find_nearest(Vector(p))
                    if q[0] is None: continue
                    dd = q[3] if F.inside(bt, p) else -q[3]
                    mm = max(mm, dd)
                need[sn][i] = max(0.0, mm + margin)
        worst = max(need['L'].max(), need['R'].max())
        print('   moka flipper solve it', it, 'worst need %.3f' % worst)
        if worst < 0.004: break
        for sn in 'LR':
            a = np.degrees(need[sn] / (0.42 * MS)) * 1.15
            d = a.copy()
            for _ in range(3): d = np.maximum(d, np.maximum(np.roll(d, 1), np.roll(d, -1)))
            ck.ch['abd' + sn] = ck.ch['abd' + sn] + smooth(d, 3)
        ck.bake_all()
    for o, h in hid: o.hide_viewport = h


def feet_at(c, who, root, heading, ground=g0):
    v = view(c, who)
    F.plant_feet(v, root, heading, 0.205 * (MS if who else 1.0), ground)


def hide_star(c):
    c.star.hide_render = True; c.star.location = (0, 0, -50)
    c.sl.data.energy = 0; c.si.data.energy = 0


def finish3(c):
    allc = bpy.data.collections.new('CHARS')
    allc.children.link(c.cc)
    if getattr(c, 'moka', None): allc.children.link(c.moka.cc)
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and o.name.startswith(('Rim', 'Fill')):
            o.light_linking.receiver_collection = allc
    for o in bpy.data.objects:
        if o.name.startswith(('Ground', 'Ice', 'Crumb', 'Mountains', 'Stars', 'Crys', 'Flora', 'Tree')):
            o.cycles.use_motion_blur = False
    bpy.ops.wm.save_as_mainfile(filepath=f'{ROOT}/build/shot{c.shot}.blend', compress=True)
    print('SAVED shot', c.shot, 'frames', c.N)



# ============================================================================ FAIRY WORLD
CRYSTALS = [(-2.7, 2.3, 1.25, 0.85), (3.0, 2.9, 1.45, 0.52), (-4.6, -0.6, 1.05, 0.75), (4.4, -0.2, 0.95, 0.92),
            (-1.4, 5.4, 1.6, 0.58), (5.6, 5.2, 1.9, 0.80), (-5.8, 4.4, 1.7, 0.50), (1.6, 8.8, 2.2, 0.90),
            (-7.5, 1.0, 1.3, 0.62), (7.6, 1.8, 1.4, 0.70), (-3.4, 9.0, 2.0, 0.78), (6.2, 9.5, 2.3, 0.55)]
TREE_AT = (0.6, 6.6)


def path_clear(x, y):
    if math.hypot(x, y) < 0.95: return True                       # where the chicks stand
    if -3.4 < x < 1.6 and -1.05 < y < 1.15: return True           # the walk (shot 53)
    if 1.6 <= x < 5.2 and -0.95 < y < 0.05: return True            # shot 53 camera track
    if abs(x - TREE_AT[0]) < 1.4 and 0.8 < y < TREE_AT[1] + 1.0: return True   # approach to the tree
    for (cx, cy, s, h) in CRYSTALS:
        if math.hypot(x - cx, y - cy) < s * 0.35: return True
    return False


def fairy_aurora(c):
    m = bpy.data.materials['Aurora']
    for nd in m.node_tree.nodes:
        if nd.bl_idname == 'ShaderNodeValToRGB':
            cols = [(1.0, 0.35, 0.78), (0.78, 0.32, 1.0), (0.30, 0.55, 1.0), (0.20, 0.95, 0.85), (1.0, 0.75, 0.45)]
            for e, cc in zip(nd.color_ramp.elements, cols): e.color = cc + (1,)


def fairy_base(shot, cam, look, half=40, rmin=0.8, flowers=520, tree=False, crystals=True, grow=False):
    c = night_base(shot, cam, look, half=half, rmin=rmin, sparkle=2.6)
    fairy_aurora(c)
    c.fl = FY.build_flowers(c.env, flowers, 0.6, 9.5, g0, avoid=path_clear, seed=3 + 0 * shot)
    c.cry, c.crylights = FY.build_crystals(c.env, CRYSTALS, g0) if crystals else (None, [])
    c.tree = None; c.tips = None
    if tree:
        c.tree, c.tips = FY.build_tree(c.env, TREE_AT, g0)
    return c


def fairy_light(c, cp, glowpos, glow, key_from=None, eye_at=None, fill=190, rim=420, atm_start=8.0, aur=1.2, cry=1.0, flg=1.0, prox=None):
    k = c.clip; K = k.c
    for i, o in enumerate(c.au):
        bake(o, '["stime"]', k.bf, k.t * 1.6 + 2.0 + 7 * c.shot)
        bake(o, '["amp"]', k.bf, np.broadcast_to(aur, (k.n,)) * (1.0 if i == 0 else 0.75))
    W.set_world(c.sc, (0.060, 0.040, 0.110), (0.012, 0.008, 0.040), 1.2, 0.45, clear=1.0)
    W.add_light(c.env, 'SUN', 'AuroraKey', (-0.5, 0.85, 0.62), (0, 0, 0), 0.30, (0.85, 0.50, 1.0), angle=0.7)
    W.add_light(c.env, 'SUN', 'Moon', (-0.95, -0.15, 0.55), (0, 0, 0), 0.34, (0.55, 0.75, 1.0), angle=0.04)
    tgt = c.focus_pt
    W.add_light(c.env, 'AREA', 'RimP', tuple(tgt + np.array([-2.6, 3.6, 3.2])), tuple(tgt), rim, (1.0, 0.50, 0.85), size=2.4)
    W.add_light(c.env, 'AREA', 'RimC', tuple(tgt + np.array([2.8, 3.2, 2.6])), tuple(tgt), rim * 0.6, (0.35, 0.95, 1.0), size=2.4)
    kf = np.array(key_from if key_from is not None else (-5.0, -6.5, 4.6))
    W.add_light(c.env, 'AREA', 'FillB', tuple(tgt + kf), tuple(tgt), fill, (0.62, 0.70, 1.0), size=3.0)
    if eye_at is not None:
        eye_light(c, tuple(eye_at), tuple(tgt + np.array([0, 0, 0.1])), 70, 1.2, (0.95, 0.92, 1.0))
    for i, (p, col) in enumerate(c.crylights):
        l = bpy.data.lights.new(f'CryL{i}', 'POINT'); l.color = tuple(col); l.shadow_soft_size = 0.35
        lo = bpy.data.objects.new(f'CryL{i}', l); c.env.objects.link(lo); lo.location = tuple(p)
        bake(l, 'energy', k.bf, 120.0 * np.broadcast_to(cry, (k.n,)))
    if c.cry is not None: FY.animate_crystals(k, cry)
    FY.animate_flowers(k, prox if prox is not None else np.tile(np.array([0, 0, -50.0]), (k.n, 1)), flg)
    atmosphere(c, 0.0034, (0.060, 0.045, 0.110), (0.020, 0.016, 0.050), sun=(0.0, 0.0, 0.0), sundir=(0, 1, 0.3), glowpos=glowpos, glow=glow,
               clouds=0.0, campos=cp, start=k.const(atm_start), clear=k.const(1.0))


def fairy_motes(c, center=(0, 0), r=6.0, n=500):
    x, y = center
    for i, (col, st) in enumerate((((1.0, 0.45, 0.85), 9.0), ((0.35, 0.95, 1.0), 9.0), ((1.0, 0.85, 0.45), 8.0))):
        FY.motes(c, f'Mote{i}', n, (x - r, y - r, 0.0), (x + r, y + r, 4.0), col, st * 0.4, rise=0.10 + 0.03 * i, seed=40 + i)


# ============================================================================ lookdev : fairy world
def shot50():
    F.LEN[50] = 12
    cam0 = np.array([0.4, -6.0, 1.45])
    c = fairy_base(50, cam0, 180, tree=True)
    k, ck = c.clip, c.ck
    m = add_moka(c)
    ck.set(heading=20.0, rootx=-0.6, rooty=0.0, rootz=float(g0([-0.6], [0.0])[0]))
    F.plant_feet(c, np.array([-0.6, 0.0]), 20.0, 0.205, g0)
    ck.set(up=k.const(1.0), jaw=k.const(9), hpitch=k.const(-12), abdL=k.const(14), abdR=k.const(14))
    ck.bake_all()
    mk = m.ck
    mk.set(heading=-25.0, rootx=0.6, rooty=0.05, rootz=float(g0([0.6], [0.05])[0]))
    feet_at(c, m, np.array([0.6, 0.05]), -25.0)
    mk.set(up=k.const(1.1), jaw=k.const(10), hpitch=k.const(-16), hroll=k.const(8), abdL=k.const(16), abdR=k.const(16))
    mk.bake_all()
    tg = np.tile(np.array([0.3, 3.0, 1.6]), (k.n, 1))
    c.focus_pt = np.array([0.05, 0.0, 1.0])
    camera(c, np.tile(cam0, (k.n, 1)), tg, k.const(24), np.tile(np.array([0, 0, 1.0]), (k.n, 1)), k.const(2.8))
    hide_star(c)
    fairy_light(c, np.tile(cam0, (k.n, 1)), np.tile(np.array([0.6, 6.6, 3.0]), (k.n, 1)), k.const(0.5), eye_at=np.array([1.5, -6.0, 4.2]))
    fairy_motes(c)
    return c


# ============================================================================ shared acting helpers
def wrap(a): return (np.asarray(a) + 180) % 360 - 180


def yaw_to(root, heading, target):
    """head yaw (deg, rig frame) that points the face from root at target (per frame)"""
    d = np.atleast_2d(target)[:, :2] - np.atleast_2d(root)[:, :2]
    return wrap(np.degrees(np.arctan2(d[:, 0], -d[:, 1])) - heading)


def stand(c, who, root, heading):
    ck = c.ck if who is None else who.ck
    ck.set(heading=float(heading), rootx=float(root[0]), rooty=float(root[1]), rootz=float(g0([root[0]], [root[1]])[0]))
    if who is None: F.plant_feet(c, np.asarray(root), heading, 0.205, g0)
    else: feet_at(c, who, np.asarray(root), heading)


def curls(ck, k, amt=1.0):
    for s_ in 'LR':
        a_ = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a_, 3.2, 0.35) - a_) * amt


def happy_eyes(ck, K, a, b, ramp=4):
    """eyes close into happy arcs between frames a..b"""
    ck.set(lidU=ck.lidU * (1 - K((a - ramp, 0), (a, 1), (b, 1), (b + ramp, 0))) + 23 * K((a - ramp, 0), (a, 1), (b, 1), (b + ramp, 0)),
           lidD=ck.lidD * (1 - K((a - ramp, 0), (a, 1), (b, 1), (b + ramp, 0))) + 23 * K((a - ramp, 0), (a, 1), (b, 1), (b + ramp, 0)),
           arcU=K((a - ramp, 0.55), (a, 1.05), (b, 1.05), (b + ramp, 0.55)), arcD=K((a - ramp, -0.55), (a, 1.05), (b, 1.05), (b + ramp, -0.55)),
           squint=K((a - ramp, 0), (a, 0.9), (b, 0.9), (b + ramp, 0)))


def orb(c, name, col, e=6.0, r=0.028):
    D, Q, _ = quadsphere(3)
    o = mesh_obj(name, D * r, Q, None, coll=c.env, mats=[FY.glow_mat(name + 'M', col, 30.0)])
    l = bpy.data.lights.new('L_' + name, 'POINT'); l.color = tuple(col); l.shadow_soft_size = 0.05; l.energy = e
    lo = bpy.data.objects.new('L_' + name, l); c.env.objects.link(lo); lo.parent = o
    o.visible_shadow = False
    return o, lo


# ============================================================================ CLIP 4 : MOKA
PIP4 = np.array([-0.35, 0.0]); BLOCK = (2.35, 1.15); MOKA4 = np.array([2.60, 1.85])


def moka_block(c):
    W.build_ice(c.env, [(BLOCK[0], BLOCK[1], 1.7, 1.0, 1.9, 0.05, 0.02, 0.15, 23)], W.ice_mat())


# shot 41 : Pip alone, sitting, gazing at the empty sky. Behind him, someone peeks from behind an ice block...
def shot41():
    cam0 = np.array([0.15, -5.6, 1.02])
    c = night_base(41, cam0, 180)
    moka_block(c)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    H = 5.0
    stand(c, None, PIP4, H)
    ck.set(hpitch=K((1, -22), (40, -26), (62, -18), (80, -8), (108, -10)) + k.drift(0.5, 0.3, 3),
           hroll=K((1, 6), (50, 9), (80, 4), (108, 5)), hyaw=K((1, 4), (60, -3), (108, -2)),
           sit=K((1, 0.10), (108, 0.10)), lean=K((1, -3), (50, -4), (80, 1), (108, 1)), clean=K((50, 0), (62, 3), (108, 2)),
           sad=K((1, 0.65), (108, 0.75)), up=K((1, 0.5), (108, 0.4)),
           inhale=K((1, 0), (34, 0), (44, 0.9), (52, 0.9), (64, -0.5), (76, 0)),
           lidU=K((1, 44), (44, 48), (60, 36), (80, 34), (108, 36)), lidD=K((1, -40), (108, -38)),
           blink=K((22, 0), (24, 1), (27, 0)) + K((86, 0), (88, 1), (92, 0)),
           abdL=K((1, 6), (108, 6)), abdR=K((1, 7), (108, 7)), fwdL=k.const(3), fwdR=k.const(3), jaw=K((1, 1), (52, 3), (66, 0)))
    ck.set(windx=-0.010 + k.drift(0.008, 0.35, 2), flutter=k.const(0.02))
    breathing(c, 0.42, 0.40)
    follow_through(c)
    ck.bake_all()
    # Moka : hidden, peeks (f18-44), ducks back, peeks again slowly and stays
    mk = m.ck; Hm = -25.0
    stand(c, m, MOKA4, Hm)
    pk = K((1, 0), (16, 0), (24, 1), (42, 1), (47, 0), (64, 0), (78, 0.85), (108, 0.95))
    mk.set(roll=-20 * pk, croll=-8 * pk, hroll=-14 * pk + 4 * np.sin(k.t * 1.3) * pk, swayx=-0.06 * pk,
           twist=-6 * pk, hyaw=yaw_to(MOKA4, Hm, np.tile(PIP4, (k.n, 1))) * 0.6 * pk,
           hpitch=K((1, 4), (30, 6), (90, 8)), lean=K((1, 4), (108, 4)),
           up=K((1, 0.4), (24, 0.9), (60, 0.6), (80, 0.9)), sad=K((1, 0.2), (80, 0.15)), cheek=K((80, 0), (100, 0.35)),
           lidU=K((1, 50), (24, 56), (44, 52), (80, 54)), lidD=k.const(-42),
           blink=K((32, 0), (34, 1), (37, 0)) + K((96, 0), (98, 1), (101, 0)),
           abdL=K((1, 10), (108, 10)), abdR=K((1, 10), (108, 10)), fwdL=K((1, 18), (108, 22)), fwdR=K((1, 18), (108, 22)), jaw=K((1, 1), (80, 3)))
    curls(mk, k, 0.8)
    breathing(view(c, m), 0.9, 0.3)
    follow_through(view(c, m))
    mk.bake_all()
    mk.aim_eyes(np.tile(np.array([PIP4[0], PIP4[1], 1.25]), (k.n, 1)), weight=pk, conv=0.4, maxyaw=15, maxpitch=12)
    e = smooth(sstep(-4, 120, k.f), 6)[:, None]
    cp = cam0 + np.array([0.05, 0.55, -0.02]) * e
    tg = np.array([0.35, 0.8, 1.05]) * (1 - e) + np.array([0.25, 0.6, 1.0]) * e
    c.focus_pt = np.array([PIP4[0], PIP4[1], 1.0])
    camera(c, cp, tg, k.const(34), np.tile(np.array([PIP4[0], PIP4[1] - 0.3, 1.1]), (k.n, 1)), k.const(2.2))
    hide_star(c)
    night_light(c, cp, np.tile(np.array([0.0, 3.0, 2.0]), (k.n, 1)), k.const(0.0), eye_at=np.array([1.5, -6.0, 4.2]), aur=K((1, 0.8), (108, 0.9)))
    calm_snow(c, 1500)
    return c


# shot 42 : Moka steps out and waddles over, shy. Pip hears, turns: a new face!
def shot42():
    cam0 = np.array([0.45, -4.6, 1.06])
    c = night_base(42, cam0, heading_to(cam0[:2], (0.5, 0.6)))
    moka_block(c)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    H = 25.0
    stand(c, None, PIP4, H)
    start = np.array([1.62, 1.90]); end = np.array([0.85, -0.35])
    Hm = heading_to(start, end); dist = float(np.linalg.norm(end - start))
    wk = walk(k, start, Hm, dist, 24, 7, 8.8, lat=(0.205 * MS, 0.205 * MS), ground=g0, roll=6.0, lift=0.07)
    mroot = np.stack([wk['root'][:, 0], wk['root'][:, 1]], -1)
    # Pip : turns toward the footsteps, surprised, then a smile
    look = K((1, 0), (34, 0), (46, 1), (120, 1))
    yaw = np.clip(yaw_to(PIP4, H, mroot), -75, 75)
    ck.set(hpitch=K((1, -10), (30, -8), (46, -2), (70, 2), (120, 0)), hyaw=yaw * 0.55 * look, twist=yaw * 0.14 * look, ctwist=yaw * 0.12 * look,
           hroll=K((1, 6), (40, 2), (60, -6), (90, -8), (120, -6)),
           sit=K((1, 0.10), (50, 0.10), (62, 0.02)), lean=K((1, 1), (48, -2), (60, 1)),
           sad=K((1, 0.7), (40, 0.6), (52, 0.0)), up=K((1, 0.4), (44, 0.5), (50, 1.3), (70, 1.1), (120, 0.8)),
           lidU=K((1, 38), (46, 40), (50, 58), (80, 56), (120, 52)), lidD=K((1, -38), (50, -46), (120, -44)),
           blink=K((52, 0), (54, 1), (57, 0)) + K((96, 0), (98, 1), (101, 0)),
           cheek=K((1, 0), (84, 0), (100, 0.7), (120, 0.8)), jaw=K((1, 1), (48, 2), (52, 8), (70, 6), (100, 7)),
           abdL=K((1, 6), (50, 12), (120, 14)), abdR=K((1, 7), (50, 12), (120, 14)), fwdL=k.const(4), fwdR=k.const(4))
    ck.set(windx=k.const(-0.008), flutter=k.const(0.02))
    breathing(c, 0.6, 0.3)
    follow_through(c)
    ck.bake_all()
    # Moka : shy waddle, head low, flippers together; arrives, sways, peeks up at Pip
    mk = m.ck
    mk.set(heading=Hm, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
    mk.feet = wk['feet']
    myaw = yaw_to(mroot, Hm, np.tile(PIP4, (k.n, 1)))
    arr = K((1, 0), (92, 0), (104, 1))
    mk.set(roll=wk['roll'], twist=wk['twist'], squash=wk['squash'], bob=wk['bob'],
           lean=K((1, 4), (26, 6), (90, 5), (104, 2), (120, 3)),
           hpitch=K((1, 10), (60, 12), (96, 8), (106, -2), (120, 0)) - 0.3 * wk['bob'] * 60,
           hyaw=myaw * K((1, 0.5), (40, 0.2), (90, 0.25), (104, 0.42)), hroll=-wk['roll'] * 0.5 + K((1, 6), (100, 8), (110, 12), (120, 10)),
           up=K((1, 0.7), (100, 0.9)), cheek=K((1, 0.2), (104, 0.5)), sad=k.const(0.15),
           lidU=K((1, 46), (104, 52)), lidD=k.const(-42), blink=K((16, 0), (18, 1), (21, 0)) + K((108, 0), (110, 1), (113, 0)),
           abdL=k.const(8), abdR=k.const(8), fwdL=K((1, 24), (120, 26)) + wk['twist'] * 1.2, fwdR=K((1, 24), (120, 26)) - wk['twist'] * 1.2,
           swayx=0.015 * np.sin(k.t * 3.0) * arr, jaw=k.const(2))
    curls(mk, k, 0.8)
    mk.set(windx=k.const(-0.008), flutter=k.const(0.02))
    breathing(view(c, m), 0.9, 0.25)
    follow_through(view(c, m))
    mk.bake_all()
    flippers_ok(c, m)
    ck.aim_eyes(head_of(c, m), weight=look, conv=0.4, maxyaw=15, maxpitch=12)
    mk.aim_eyes(head_of(c), weight=K((1, 0.6), (40, 0.3), (90, 0.4), (104, 1.0)), conv=0.4, maxyaw=15, maxpitch=12)
    mid = np.stack([0.5 * (PIP4[0] + mroot[:, 0]), 0.5 * (PIP4[1] + mroot[:, 1]), np.full(k.n, 1.0)], -1)
    e = smooth(sstep(0, 120, k.f), 6)[:, None]
    cp = cam0 + np.array([0.05, 0.40, -0.03]) * e
    tg = smooth(mid, 10) + np.array([0, 0, 0.05])
    c.focus_pt = np.array([0.2, 0.6, 1.0])
    camera(c, cp, tg, k.const(32), smooth(mid, 6), k.const(2.6))
    hide_star(c)
    night_light(c, cp, np.tile(np.array([0.0, 3.0, 2.0]), (k.n, 1)), k.const(0.0), key_from=np.array([1.0, -5.5, 4.2]), eye_at=np.array([0.5, -5.5, 4.0]), aur=k.const(0.9))
    calm_snow(c, 1500, (0, 0), 5.5)
    return c


# shot 43 : hello. A wave, a shy wave back, giggles... and a light comes down from above
P43 = np.array([-0.64, 0.0]); M43 = np.array([0.64, 0.22])


def shot43():
    cam0 = np.array([0.02, -4.35, 1.06])
    c = night_base(43, cam0, 180, half=36, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    Hp, Hm = 42.0, -46.0
    stand(c, None, P43, Hp); stand(c, m, M43, Hm)
    gig = np.sin((k.f - 58) * 2 * math.pi / 4.4) * K((56, 0), (59, 1), (74, 1), (78, 0))
    upl = K((1, 0), (80, 0), (92, 1), (108, 1))
    wave = np.sin((k.f - 10) * 2 * math.pi / 11) * K((8, 0), (13, 1), (36, 1), (42, 0))
    ck.set(hpitch=K((1, 2), (50, 0), (58, -2), (80, -4), (92, -28), (108, -32)) + 2 * gig,
           hyaw=K((1, 4), (80, 4), (92, -8)), hroll=K((1, -6), (30, -10), (56, -4), (80, -8), (92, 2)),
           lean=K((1, 1), (58, -3), (76, 1), (92, -4)), squash=1 + 0.012 * gig, bob=0.010 * gig,
           up=K((1, 0.8), (40, 0.9), (80, 0.6), (92, 1.3)), cheek=K((1, 0.5), (56, 0.9), (80, 0.8), (96, 0.3)),
           jaw=K((1, 4), (12, 8), (40, 6), (58, 12), (78, 10), (90, 6), (100, 9)) + 3 * np.abs(gig),
           lidU=K((1, 50), (90, 52), (96, 60), (108, 60)), lidD=K((1, -42), (96, -48)),
           blink=K((46, 0), (48, 1), (51, 0)),
           abdL=K((1, 10), (92, 14), (108, 18)), abdR=K((1, 12), (8, 30), (12, 92), (36, 92), (44, 24), (92, 16)) + 18 * wave,
           fwdL=k.const(4), fwdR=K((1, 6), (12, 20), (36, 20), (44, 6)) + 6 * wave)
    happy_eyes(ck, K, 60, 76)
    curls(ck, k, 1.2)
    ck.set(windx=k.const(-0.006), flutter=k.const(0.02))
    breathing(c, 0.8, 0.25)
    follow_through(c)
    ck.bake_all()
    mk = m.ck
    mwave = np.sin((k.f - 40) * 2 * math.pi / 9) * K((38, 0), (42, 1), (54, 1), (58, 0))
    mk.set(hpitch=K((1, 14), (24, 12), (32, 2), (56, 0), (80, -2), (93, -28), (108, -30)) + 2 * gig,
           hyaw=K((1, 10), (30, 0), (80, 0), (93, 6)), hroll=K((1, 12), (24, 14), (34, 6), (56, 10), (80, 6), (93, -2)),
           lean=K((1, 5), (30, 2), (58, -2), (76, 1), (93, -4)), squash=1 + 0.014 * gig, bob=0.010 * gig,
           swayx=0.02 * np.sin(k.t * 2.6) * K((1, 1), (30, 1), (40, 0)),
           up=K((1, 0.7), (30, 1.0), (80, 0.7), (93, 1.3)), cheek=K((1, 0.3), (30, 0.6), (56, 1.0), (90, 0.6)), sad=K((1, 0.2), (30, 0)),
           jaw=K((1, 2), (34, 5), (58, 10), (78, 8), (93, 9)) + 3 * np.abs(gig),
           lidU=K((1, 48), (30, 54), (93, 52), (99, 60)), lidD=K((1, -42), (99, -48)),
           blink=K((26, 0), (28, 1), (31, 0)) + K((84, 0), (86, 1), (89, 0)),
           abdL=K((1, 8), (36, 10), (40, 60), (54, 60), (60, 14), (108, 16)) + 12 * mwave, abdR=K((1, 8), (108, 14)),
           fwdL=K((1, 26), (34, 24), (40, 12), (58, 20), (108, 10)) + 4 * mwave, fwdR=K((1, 26), (40, 22), (108, 10)))
    happy_eyes(mk, K, 61, 77)
    curls(mk, k, 1.2)
    mk.set(windx=k.const(-0.006), flutter=k.const(0.02))
    breathing(view(c, m), 0.9, 0.25)
    follow_through(view(c, m))
    mk.bake_all()
    flippers_ok(c, m)
    flippers_ok(c, None, 0.02, 2)
    # the light arriving from above (Pip's star, still out of frame)
    lp_ = k.v((1, np.array([0.1, 0.6, 6.0])), (80, np.array([0.1, 0.6, 5.0])), (108, np.array([0.05, 0.45, 3.1])))
    star_anim(c, lp_, np.stack([k.const(0), k.f * 4, k.const(0)], -1), K((1, 0.0), (78, 0.0), (92, 1.1), (108, 1.5)), None, e_out=60.0)
    hp_, hm_ = head_of(c), head_of(c, m)
    ck.aim_eyes(hm_ * (1 - upl[:, None]) + lp_ * upl[:, None], weight=1.0, conv=0.4, maxyaw=15, maxpitch=16)
    mk.aim_eyes(hp_ * (1 - upl[:, None]) + lp_ * upl[:, None], weight=1.0, conv=0.4, maxyaw=15, maxpitch=16)
    mid = (hp_ + hm_) / 2
    e = smooth(sstep(-4, 112, k.f), 6)[:, None]
    cp = cam0 + np.array([0.0, 0.40, 0.03]) * e
    tg = smooth(mid, 8) + np.array([0, 0, -0.02]) + np.array([0, 0, 0.12]) * upl[:, None]
    c.focus_pt = mid[0]
    camera(c, cp, tg, k.const(40), mid, k.const(2.2))
    night_light(c, cp, lp_, K((1, 0.0), (80, 0.0), (100, 0.8), (108, 1.0)), key_from=np.array([1.5, -5.0, 3.6]), eye_at=np.array([-1.0, -5.0, 4.0]), fill=170, aur=k.const(1.0))
    calm_snow(c, 1300, (0, 0), 4.5)
    return c


# shot 44 : the stars come back and dance around them, faster and faster... and burst
BURST = 114.0


def shot44():
    cam0 = np.array([0.15, -5.0, 0.62])
    c = night_base(44, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    P0, M0 = np.array([-0.64, 0.0]), np.array([0.64, 0.10])
    stand(c, None, P0, 12.0); stand(c, m, M0, -14.0)
    b = BURST
    # ring : centre above the pair; speed ramps; tightens & rises before the burst
    C0 = np.array([0.0, 0.05])
    land = 40.0
    omega = K((1, 0.20), (land, 0.25), (80, 0.6), (100, 1.1), (b, 1.7))
    th = np.cumsum(omega) * 2 * math.pi / 24.0
    R = K((1, 1.45), (land, 1.40), (96, 1.20), (106, 0.95), (b, 0.55))
    Z = K((1, 1.75), (land, 1.70), (96, 1.85), (106, 2.05), (b, 2.25))
    fam = family(c, 10)
    n = len(fam)
    sp_pos = []
    for i, (o, lo) in enumerate(fam):
        ph = 2 * math.pi * i / (n + 1)
        ring = np.stack([C0[0] + R * np.cos(th + ph), C0[1] + R * np.sin(th + ph) * 0.85, Z + 0.18 * np.sin(2 * (th + ph) + i)], -1)
        rng_ = np.random.default_rng(i)
        start = np.array([rng_.uniform(-9, 9), rng_.uniform(18, 30), rng_.uniform(9, 13)])
        u = sstep(1 + i * 1.5, land + i * 1.5, k.f)[:, None]
        sw = (1 - u) * 1.2
        p = start[None] * (1 - u) + ring * u + np.stack([sw[:, 0] * np.sin(k.t * 1.5 + i), sw[:, 0] * np.cos(k.t * 1.2 + i), 0 * k.t], -1)
        boom = sstep(b - 1, b + 3, k.f)
        sc = (0.85 + 0.1 * (i % 3)) * (1 + 1.2 * np.exp(-((k.f - b) / 1.6) ** 2)) * (1 - boom) + 0.001
        gl = (1.4 + K((1, 0), (80, 0.3), (b - 4, 1.6), (b, 3.0))) * (1 + 0.15 * np.sin(k.t * (3 + i * .4) + i))
        anim_obj(c, o, p, np.stack([k.f * (8 + i), k.f * (5 + i * 0.5), k.const(20 * i)], -1), sc, gl, i * 1.3, lo, 3.0)
        sp_pos.append(p[int(np.argmin(np.abs(k.f - b)))])
    # Pip's star leads them in, then joins the ring
    ph = 2 * math.pi * n / (n + 1)
    ring = np.stack([C0[0] + R * np.cos(th + ph), C0[1] + R * np.sin(th + ph) * 0.85, Z + 0.1 * np.sin(2 * (th + ph))], -1)
    top = np.array([0.0, 0.6, 5.2])
    u = sstep(1, land - 6, k.f)[:, None]
    pos = top[None] * (1 - u) + ring * u
    boom = sstep(b - 1, b + 3, k.f)
    st = (1 + 1.4 * np.exp(-((k.f - b) / 1.6) ** 2)) * (1 - boom) + 0.001
    glow = (1.2 + K((1, 0), (80, 0.3), (b - 4, 1.6), (b, 3.5))) * (1 - 0.9 * sstep(b + 2, b + 8, k.f))
    star_anim(c, pos, np.stack([k.const(0), k.f * 9, k.const(0)], -1), glow, np.stack([st, st, st], -1), e_out=55.0)
    sp_pos.append(pos[int(np.argmin(np.abs(k.f - b)))])
    FY.sparkle_burst(c, np.array(sp_pos), b, n=2600, speed=3.6, seed=8, name='SparkA', strength=16.0, life=3.2)
    FY.sparkle_burst(c, np.array(sp_pos), b + 1, n=900, speed=1.6, seed=9, name='SparkB', strength=10.0, life=2.6, grav=0.08)
    # flash light
    l = bpy.data.lights.new('Flash', 'POINT'); l.color = (1.0, 0.9, 0.85); l.shadow_soft_size = 1.2
    lo = bpy.data.objects.new('Flash', l); c.env.objects.link(lo); lo.location = (0.0, 0.1, 2.25)
    bake(l, 'energy', k.bf, 4500 * np.exp(-np.maximum(k.f - b, 0) / 5.0) * (k.f >= b - 0.5) * sstep(b - 1, b, k.f) + 30 * sstep(80, b, k.f) * (k.f < b))
    # acting : awe, heads follow the dance, squint at the brightness, flinch at the burst, then wonder
    look = pos
    for who, ckx, root, H, sg in ((None, ck, P0, 12.0, 1), (m, m.ck, M0, -14.0, -1)):
        yw = np.clip(yaw_to(root, H, look), -40, 40) * K((1, 0.2), (land, 0.5), (b - 10, 0.3), (b, 0.0))
        ckx.set(hpitch=K((1, -18), (30, -26), (land, -30), (100, -32), (b, -36), (b + 4, -26), (144, -30)) + 3 * np.sin(k.t * 3 + sg),
                hyaw=yw, hroll=K((1, 4 * sg), (60, 8 * sg), (b, -4 * sg), (144, 6 * sg)),
                lean=K((1, -4), (b, -6), (b + 3, 4), (b + 12, -3), (144, -5)),
                squash=K((1, 1.0), (b, 1.0), (b + 2, 0.93), (b + 7, 1.03), (b + 12, 1.0)),
                up=K((1, 1.0), (land, 1.2), (b - 6, 1.3), (b, 0.4), (b + 10, 1.4), (144, 1.3)),
                cheek=K((1, 0.3), (70, 0.6), (b - 6, 0.4), (b, 0.0), (144, 0.2)),
                squint=K((b - 12, 0), (b - 4, 0.8), (b, 1.0), (b + 8, 0.4), (b + 14, 0)),
                jaw=K((1, 6), (land, 10), (100, 12), (b - 4, 4), (b + 6, 14), (144, 13)),
                lidU=K((1, 54), (b - 10, 56), (b - 2, 30), (b + 10, 40), (b + 16, 62), (144, 62)), lidD=K((1, -44), (b - 2, -24), (b + 16, -50)),
                blink=K((b - 0.5, 0), (b + 1, 1), (b + 8, 1), (b + 12, 0)) + K((20 + 6 * sg, 0), (22 + 6 * sg, 1), (25 + 6 * sg, 0)),
                abdL=K((1, 12), (land, 18), (b, 20), (b + 2, 70), (b + 10, 60), (144, 40)), abdR=K((1, 12), (land, 18), (b, 20), (b + 2, 70), (b + 10, 60), (144, 40)),
                fwdL=K((1, 4), (b, 4), (b + 3, 30), (144, 14)), fwdR=K((1, 4), (b, 4), (b + 3, 30), (144, 14)),
                windx=K((1, -0.006), (b, -0.006), (b + 3, -0.05), (b + 20, -0.012)), flutter=K((1, 0.02), (b + 2, 0.06), (b + 20, 0.025)),
                furpuff=K((1, 0.006), (b, 0.006), (b + 2, 0.04), (b + 14, 0.012)))
        curls(ckx, k, 1.2)
        breathing(view(c, who), 0.9, 0.3)
        follow_through(view(c, who))
        ckx.bake_all()
        ckx.aim_eyes(look, weight=K((1, 1), (b, 1), (b + 2, 0.4)), conv=0.35, maxyaw=15, maxpitch=17)
    e = smooth(sstep(-6, 150, k.f), 6)[:, None]
    shake = (k.f >= b) * np.exp(-np.maximum(k.f - b, 0) / 6) * np.sin((k.f - b) * 2.3)
    cp = cam0 + np.array([0, 0.65, 0.10]) * e + np.array([0.012, 0, 0.018]) * shake[:, None]
    tg = np.array([0.0, 0.3, 1.45]) * (1 - e) + np.array([0.0, 0.3, 1.75]) * e
    c.focus_pt = np.array([0.0, 0.05, 1.1])
    camera(c, cp, tg, K((1, 26), (144, 24)), np.tile(np.array([0.0, 0.05, 1.2]), (k.n, 1)), k.const(2.4))
    night_light(c, cp, pos, 0.62 * glow, key_from=np.array([1.2, -5.0, 3.6]), eye_at=np.array([-1.0, -5.0, 4.0]), fill=150,
                aur=K((1, 0.9), (b, 1.4), (b + 4, 2.0), (144, 1.8)))
    rays_on(c, pos, cp, glow * (1 - boom), 0.05)
    calm_snow(c, 1500, (0, 0), 5.5)
    return c


# ============================================================================ CLIP 5 : THE FAIRY WORLD
P5, M5 = np.array([-0.64, 0.0]), np.array([0.64, 0.08])


def chick_wonder(c, who, ck, root, H, look, k, K, opens=24, sg=1):
    """eyes open after the flash, look around in awe"""
    yw = np.clip(yaw_to(root, H, look), -45, 45)
    ck.set(hpitch=K((1, 6), (opens, 2), (opens + 10, -8)) + k.drift(1.5, 0.3, 5 + sg) - 6 * sstep(opens, opens + 20, k.f),
           hyaw=yw * sstep(opens, opens + 12, k.f) * 0.8, hroll=K((1, 0), (opens + 8, 6 * sg), (80, -4 * sg), (120, 5 * sg)),
           twist=yw * 0.15 * sstep(opens, opens + 12, k.f),
           blink=K((1, 1), (opens - 2, 1), (opens + 2, 0)) + K((opens + 40, 0), (opens + 42, 1), (opens + 45, 0)),
           squint=K((1, 1.0), (opens - 2, 0.8), (opens + 4, 0)),
           up=K((1, 0.5), (opens, 0.8), (opens + 6, 1.4), (120, 1.2)), jaw=K((1, 2), (opens + 4, 4), (opens + 10, 14), (120, 11)),
           cheek=K((1, 0.0), (opens + 30, 0.0), (opens + 60, 0.6)),
           lidU=K((1, 50), (opens + 6, 62), (120, 58)), lidD=K((1, -40), (opens + 6, -50)),
           lean=K((1, 3), (opens + 6, -3), (120, -2)),
           abdL=K((1, 40), (opens, 30), (opens + 14, 16), (120, 18)), abdR=K((1, 40), (opens, 30), (opens + 14, 16), (120, 18)),
           fwdL=K((1, 20), (opens + 14, 6)), fwdR=K((1, 20), (opens + 14, 6)),
           windx=k.const(-0.005), flutter=k.const(0.02), furpuff=K((1, 0.012), (40, 0.006)))


# shot 51 : from white... a world of light grows out of the snow around them
def shot51():
    cam0 = np.array([0.25, -3.9, 1.0])
    c = fairy_base(51, cam0, 180, tree=False)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    stand(c, None, P5, 10.0); stand(c, m, M5, -12.0)
    FY.bake_grow([c.fl, c.cry], k, K((1, -0.3), (8, 0.3), (40, 4.5), (80, 12.0)), 1.4)
    # where they look : sweep left -> right -> up
    look = k.v((1, np.array([0.0, -3.0, 1.2])), (30, np.array([-3.0, 2.0, 1.4])), (60, np.array([-2.5, 3.0, 1.8])), (84, np.array([3.0, 3.0, 1.6])), (120, np.array([1.0, 6.0, 3.0])))
    look = smooth(look, 6)
    chick_wonder(c, None, ck, P5, 10.0, look, k, K, 22, 1); curls(ck, k, 1.0)
    breathing(c, 0.8, 0.3); follow_through(c); ck.bake_all()
    look_m = smooth(look + np.array([0.4, 0, 0]), 4)
    chick_wonder(c, m, m.ck, M5, -12.0, look_m, k, K, 27, -1); curls(m.ck, k, 1.0)
    breathing(view(c, m), 0.9, 0.3); follow_through(view(c, m)); m.ck.bake_all()
    ck.aim_eyes(look, weight=K((1, 0), (22, 0), (30, 1)), conv=0.3, maxyaw=15, maxpitch=16)
    m.ck.aim_eyes(look_m, weight=K((1, 0), (27, 0), (35, 1)), conv=0.3, maxyaw=15, maxpitch=16)
    e = smooth(sstep(0, 140, k.f), 8)[:, None]
    cp = cam0 * (1 - e) + np.array([0.55, -6.8, 2.25]) * e
    tg = np.array([0.0, 0.0, 1.05]) * (1 - e) + np.array([0.0, 2.6, 1.25]) * e
    c.focus_pt = np.array([0.0, 0.0, 1.0])
    camera(c, cp, tg, 34 * (1 - e[:, 0]) + 24 * e[:, 0], np.tile(np.array([0.0, 0.0, 1.1]), (k.n, 1)), K((1, 2.0), (120, 2.8)))
    hide_star(c)
    fairy_light(c, cp, np.tile(np.array([0.0, 2.0, 2.5]), (k.n, 1)), k.const(0.0), eye_at=np.array([1.2, -5.5, 4.0]),
                aur=K((1, 0.3), (20, 0.6), (80, 1.3)), cry=K((1, 0.0), (10, 0.3), (60, 1.0)), flg=K((1, 0.2), (40, 1.0)))
    fairy_motes(c, (0, 1), 6.5, 500)
    return c


# shot 52 : a firefly of light visits them, lands on Moka's beak; giggles; it flies off, as if to say "follow me"
def shot52():
    cam0 = np.array([0.05, -3.55, 1.12])
    c = fairy_base(52, cam0, 180, half=36, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    P, M = np.array([-0.62, 0.0]), np.array([0.62, 0.06])
    Hp, Hm = 28.0, -30.0
    stand(c, None, P, Hp); stand(c, m, M, Hm)
    LAND = 40.0; OFF = 54.0
    gig = np.sin((k.f - OFF) * 2 * math.pi / 4.2) * K((OFF - 2, 0), (OFF + 2, 1), (74, 1), (80, 0))
    ck.set(hpitch=K((1, -6), (20, -14), (LAND, 2), (OFF, 4), (70, 0), (80, -4), (96, -2)) + 2 * gig,
           hroll=K((1, -4), (24, 8), (LAND, -4), (70, -8), (96, -6)), lean=K((1, -1), (OFF, -3), (80, 0)),
           up=K((1, 1.0), (LAND, 1.1), (OFF, 0.8), (96, 0.9)), cheek=K((1, 0.4), (OFF, 0.9), (96, 0.8)),
           jaw=K((1, 6), (LAND, 9), (OFF + 2, 13), (80, 10), (96, 8)) + 3 * np.abs(gig),
           squash=1 + 0.012 * gig, bob=0.010 * gig,
           abdL=K((1, 12), (OFF, 16), (96, 14)), abdR=K((1, 12), (OFF, 16), (96, 14)), fwdL=k.const(5), fwdR=k.const(5),
           blink=K((14, 0), (16, 1), (19, 0)) + K((88, 0), (90, 1), (93, 0)))
    happy_eyes(ck, K, OFF + 1, 76)
    curls(ck, k, 1.1); ck.set(windx=k.const(-0.005), flutter=k.const(0.02))
    breathing(c, 0.8, 0.25); follow_through(c); ck.bake_all()
    mk = m.ck
    mk.set(hpitch=K((1, -6), (20, -12), (LAND - 4, 6), (LAND, 10), (OFF, 4), (70, 0), (80, -4), (96, -2)) + 2 * gig,
           hroll=K((1, 6), (24, -6), (LAND, 2), (70, 10), (96, 8)), lean=K((1, -1), (LAND, 2), (OFF, -3), (80, 0)),
           up=K((1, 1.0), (LAND, 1.3), (OFF, 0.8), (96, 0.9)), cheek=K((1, 0.4), (OFF, 1.0), (96, 0.8)),
           jaw=K((1, 6), (LAND, 4), (OFF + 2, 13), (80, 10), (96, 8)) + 3 * np.abs(gig),
           squash=1 + 0.014 * gig, bob=0.010 * gig,
           abdL=K((1, 12), (OFF, 18), (96, 14)), abdR=K((1, 12), (OFF, 18), (96, 14)), fwdL=k.const(6), fwdR=k.const(6),
           blink=K((OFF - 1, 0), (OFF + 1, 0)) + K((30, 0), (32, 1), (35, 0)))
    happy_eyes(mk, K, OFF + 2, 77)
    curls(mk, k, 1.1); mk.set(windx=k.const(-0.005), flutter=k.const(0.02))
    breathing(view(c, m), 0.9, 0.25); follow_through(view(c, m)); mk.bake_all()
    tipm = beak_of(c, m)
    hp_, hm_ = head_of(c), head_of(c, m)
    mid = (hp_ + hm_) / 2
    # the firefly
    i_l = int(np.argmin(np.abs(k.f - LAND)))
    on = tipm + np.array([0, 0, 0.035]) + (tipm - hm_) * 0.04
    loop = mid + np.stack([0.42 * np.sin(k.t * 2.4), -0.30 + 0.12 * np.cos(k.t * 2.4), 0.34 + 0.10 * np.sin(k.t * 4.8)], -1)
    away = np.array([3.2, 2.4, 1.9])
    w1 = sstep(LAND - 10, LAND, k.f)[:, None]; w2 = sstep(OFF - 1, OFF + 3, k.f)[:, None]
    hop = mid[i_l] + np.array([0.05, -0.45, 0.42])
    w3 = sstep(OFF + 3, 92, k.f)[:, None]
    fp = loop * (1 - w1) + on * w1
    fp = fp * (1 - w2) + hop * w2
    fp = fp * (1 - w3) + away * w3
    fp = smooth(fp, 1) * (1 - np.exp(-((k.f - LAND - 6) / 7) ** 2))[:, None] + fp * np.exp(-((k.f - LAND - 6) / 7) ** 2)[:, None]
    fo, flo = orb(c, 'Firefly', (1.0, 0.82, 0.45), 7.0)
    bake(fo, 'location', k.bf, fp)
    pulse = 1 + 0.25 * np.sin(k.t * 9) + 0.8 * np.exp(-((k.f - LAND) / 2.0) ** 2)
    bake(fo, 'scale', k.bf, np.stack([pulse] * 3, -1)); bake(flo.data, 'energy', k.bf, 7.0 * pulse)
    ck.aim_eyes(fp, weight=K((1, 1), (OFF + 1, 1), (OFF + 3, 0.0), (80, 0), (86, 1)), conv=0.5, maxyaw=15, maxpitch=16)
    mk.aim_eyes(fp, weight=K((1, 1), (OFF + 2, 1), (OFF + 4, 0.0), (80, 0), (86, 1)), conv=K((1, 0.5), (LAND - 8, 0.9), (LAND, 1.0), (OFF, 1.0), (OFF + 3, 0.4)),
                maxyaw=14, maxpitch=17, maxconv=K((1, 3), (LAND - 6, 8), (LAND, 11), (OFF, 11), (OFF + 4, 3)))
    e = smooth(sstep(-4, 110, k.f), 6)[:, None]
    cp = cam0 + np.array([0.0, 0.25, 0.0]) * e
    tg = smooth(mid * 0.9 + np.clip(fp, -9, np.array([9, 9, 1.8])) * 0.1, 8) + np.array([0, 0, 0.06])
    c.focus_pt = mid[0]
    camera(c, cp, tg, k.const(40), smooth(mid * 0.7 + fp * 0.3, 4), k.const(2.0))
    hide_star(c)
    fairy_light(c, cp, fp, k.const(0.3), key_from=np.array([1.5, -5.0, 3.6]), eye_at=np.array([-1.0, -5.0, 4.0]), fill=170)
    fairy_motes(c, (0, 1), 5.0, 380)
    return c


# shot 53 : side by side, they walk into the garden; the flowers light up as they pass
def shot53():
    cam0 = np.array([1.1, -0.45, 1.0])
    c = fairy_base(53, cam0, heading_to(cam0[:2], (-1.6, 0.1)), half=44, rmin=0.6)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    H = 90.0
    ps, ms = np.array([-3.0, -0.48]), np.array([-2.78, 0.62])
    wp = walk(k, ps, H, 2.9, 6, 10, 10.2, ground=g0, roll=7.0, lift=0.08)
    wm = walk(k, ms, H, 2.75, 10, 11, 9.0, lat=(0.205 * MS, 0.205 * MS), ground=g0, roll=7.0, lift=0.07, first='R')
    for who, ckx, wk, sg in ((None, ck, wp, 1), (m, m.ck, wm, -1)):
        ckx.set(heading=H, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
        ckx.feet = wk['feet']
        other = wm['root'] if who is None else wp['root']
        oth = np.stack([other[:, 0], other[:, 1]], -1)
        glance = K((1, 0), (30, 0), (38, 1), (54, 1), (62, 0), (86, 0), (92, 1), (108, 1), (116, 0))
        yaw_o = np.clip(yaw_to(np.stack([wk['root'][:, 0], wk['root'][:, 1]], -1), H, oth), -60, 60)
        look_side = 18 * np.sin(k.t * 0.9 + sg) * sg
        ckx.set(roll=wk['roll'], twist=wk['twist'], squash=wk['squash'], bob=wk['bob'],
                lean=K((1, 3), (60, 2), (120, 3)) + 1.0 * np.sin(k.t * 5.0),
                hpitch=K((1, -6), (60, -10), (120, -6)) - 0.3 * wk['bob'] * 60, hyaw=yaw_o * 0.7 * glance + look_side * (1 - glance) - wk['twist'] * 0.5,
                hroll=-wk['roll'] * 0.5 + 6 * sg * glance,
                up=k.const(1.0), cheek=K((1, 0.5), (38, 0.9), (120, 0.8)), jaw=K((1, 6), (40, 10), (120, 9)),
                lidU=k.const(54), lidD=k.const(-44), blink=K((20 + 4 * sg, 0), (22 + 4 * sg, 1), (25 + 4 * sg, 0)) + K((76, 0), (78, 1), (81, 0)),
                abdL=K((1, 14), (120, 16)), abdR=K((1, 14), (120, 16)), fwdL=wk['twist'] * 1.4 + 4, fwdR=-wk['twist'] * 1.4 + 4,
                windx=k.const(-0.006), flutter=k.const(0.02))
        happy_eyes(ckx, K, 40 + 2 * sg, 52)
        curls(ckx, k, 0.9)
        breathing(view(c, who), 0.9, 0.25)
        follow_through(view(c, who))
        ckx.bake_all()
    flippers_ok(c, None, 0.02, 2); flippers_ok(c, m, 0.02, 2)
    # firefly leads the way
    mid = (wp['root'] + wm['root']) / 2
    fp = np.column_stack([mid, np.zeros(k.n)]) + np.array([1.0, -0.8, 1.5]) + np.stack([0.10 * np.sin(k.t * 3.1), 0.12 * np.cos(k.t * 2.3), 0.08 * np.sin(k.t * 4.4)], -1)
    fo, flo = orb(c, 'Firefly', (1.0, 0.82, 0.45), 7.0)
    bake(fo, 'location', k.bf, fp)
    pulse = 1 + 0.25 * np.sin(k.t * 9); bake(fo, 'scale', k.bf, np.stack([pulse] * 3, -1)); bake(flo.data, 'energy', k.bf, 7.0 * pulse)
    e = smooth(sstep(-6, 126, k.f), 4)[:, None]
    cx = mid[:, 0]
    cp = np.stack([smooth(cx, 6) + 4.1, np.full(k.n, -0.45), np.full(k.n, 1.0)], -1)
    tg = np.stack([smooth(cx, 6) + 0.2, np.full(k.n, 0.07), np.full(k.n, 0.82)], -1)
    c.focus_pt = np.array([cx[0], 0.0, 1.0])
    camera(c, cp, tg, k.const(27), np.stack([cx, np.full(k.n, -0.05), np.full(k.n, 1.0)], -1), k.const(2.0))
    hide_star(c)
    prox = np.stack([mid[:, 0], mid[:, 1], np.full(k.n, g0([0.0], [0.0])[0])], -1)
    fairy_light(c, cp, fp, k.const(0.2), key_from=np.array([4.0, -3.0, 3.6]), eye_at=np.array([4.0, -2.5, 4.0]), fill=170, prox=prox)
    fairy_motes(c, (-1, 0), 5.5, 420)
    return c


# shot 54 : the crystal tree. Pip's star is born again at its top: lub-dub. Moka rests her head on Pip. The world glows.
def shot54():
    cam0 = np.array([0.75, -0.9, 1.25])
    c = fairy_base(54, cam0, 180, tree=True, half=44)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    H = 180.0
    ps, ms = np.array([-0.02, 2.55]), np.array([1.22, 2.62])
    wp = walk(k, ps, H, 1.0, 2, 4, 9.5, ground=g0, roll=6.0, lift=0.07)
    wm = walk(k, ms, H, 0.95, 4, 4, 9.0, lat=(0.205 * MS, 0.205 * MS), ground=g0, roll=6.0, lift=0.06, first='R')
    tips = c.tips
    top = np.array([TREE_AT[0], TREE_AT[1], tips[:, 2].max() + 0.45])
    BORN = 58.0; beats = [(84, 0.9), (96, 0.8)]
    lean_in = K((1, 0), (100, 0), (116, 1), (144, 1))
    for who, ckx, wk, sg in ((None, ck, wp, 1), (m, m.ck, wm, -1)):
        ckx.set(heading=H, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
        ckx.feet = wk['feet']
        ckx.set(roll=wk['roll'] + (14 * lean_in if who is not None else 0), twist=wk['twist'], squash=wk['squash'], bob=wk['bob'],
                lean=K((1, 2), (40, -2), (144, -4)),
                hpitch=K((1, -8), (36, -14), (BORN, -24), (90, -26), (144, -22)),
                hroll=K((1, 0), (60, 4 * sg), (100, 2 * sg), (116, (16 if who is not None else -6)), (144, (18 if who is not None else -8))),
                hyaw=K((1, 0), (100, 0), (116, (-12 if who is not None else 8)), (144, (-10 if who is not None else 6))),
                up=K((1, 0.9), (BORN, 1.4), (100, 1.0), (144, 0.7)), cheek=K((1, 0.4), (BORN + 20, 0.8), (144, 0.9)),
                jaw=K((1, 6), (BORN, 12), (100, 8), (144, 6)),
                abdL=K((1, 14), (144, 16)), abdR=K((1, 14), (144, 16)), fwdL=k.const(5), fwdR=k.const(5),
                lidU=K((1, 54), (BORN, 60), (110, 56)), lidD=K((1, -44), (BORN, -48)),
                blink=K((BORN - 2, 0), (BORN, 1), (BORN + 3, 0)) + K((120 + 3 * sg, 0), (122 + 3 * sg, 1), (125 + 3 * sg, 0)),
                windx=k.const(-0.005), flutter=k.const(0.02))
        happy_eyes(ckx, K, 118 + 2 * sg, 160)
        curls(ckx, k, 0.9)
        breathing(view(c, who), 0.7, 0.3)
        follow_through(view(c, who))
        ckx.bake_all()
    # star fruits : the family glows on the branch tips
    fam = family(c, 10)
    rng = np.random.default_rng(5)
    sel = rng.choice(len(tips), size=min(10, len(tips)), replace=False)
    for j, ((o, lo), ti) in enumerate(zip(fam, sel)):
        p = np.tile(tips[ti] + np.array([0, 0, -0.06]), (k.n, 1)) + np.stack([0.02 * np.sin(k.t * 1.3 + j), 0.02 * np.cos(k.t * 1.1 + j), 0.025 * np.sin(k.t * 2 + j)], -1)
        gl = (1.2 + 0.2 * np.sin(k.t * (2 + j * .3) + j)) * (1 + 0.8 * k.pulse(beats, 1.6))
        anim_obj(c, o, p, np.stack([k.f * (2 + j * 0.3), k.f * 2, k.const(20 * j)], -1), np.full(k.n, 0.85 + 0.08 * (j % 3)), gl, j * 1.3, lo, 6.0)
    # Pip's star, born again
    born = sstep(BORN - 2, BORN + 6, k.f)
    pos = np.tile(top, (k.n, 1)) + np.stack([0 * k.t, 0 * k.t, 0.03 * np.sin(k.t * 2.0)], -1)
    glow = (0.05 + 1.3 * born + 3.0 * np.exp(-((k.f - BORN - 1) / 2.5) ** 2) + 2.5 * k.pulse(beats, 1.6))
    sc = 0.001 + born * (2.0 + 0.8 * k.pulse(beats, 1.6)) + 0.4 * np.exp(-((k.f - BORN - 2) / 2.5) ** 2)
    star_anim(c, pos, np.stack([k.const(-80), k.f * 2.5, k.const(0)], -1), glow, np.stack([sc, sc, sc], -1), e_out=90.0)
    FY.sparkle_burst(c, top, BORN, n=700, speed=1.6, seed=12, name='SparkBorn', strength=12.0, life=2.6, grav=0.05)
    for j, (f_, a_) in enumerate(beats):
        FY.sparkle_burst(c, top, f_, n=220, speed=1.1, seed=20 + j, name=f'SparkBeat{j}', strength=10.0, life=1.6, grav=0.02)
    # camera : low behind them, cranes up and back to reveal the whole glowing world
    e = smooth(sstep(0, 150, k.f), 8)[:, None]
    cp = cam0 * (1 - e) + np.array([1.0, -3.6, 3.3]) * e
    tg = np.array([0.6, 6.6, 3.0]) * (1 - e) + np.array([0.6, 6.6, 2.6]) * e
    mid = (wp['root'] + wm['root']) / 2
    c.focus_pt = np.array([0.6, 3.5, 1.0])
    camera(c, cp, tg, 30 * (1 - e[:, 0]) + 24 * e[:, 0], np.tile(np.array([0.6, 5.0, 1.8]), (k.n, 1)), k.const(3.2))
    prox = np.stack([mid[:, 0], mid[:, 1], np.full(k.n, g0([0.0], [3.0])[0])], -1)
    fairy_light(c, cp, pos, 0.62 * glow, key_from=np.array([1.5, -4.0, 3.6]), fill=120, rim=500,
                aur=K((1, 1.2), (144, 1.4)), cry=K((1, 1.0), (BORN, 1.0), (BORN + 4, 1.6), (144, 1.3)) + 0.4 * k.pulse(beats, 1.6), prox=prox)
    rays_on(c, pos, cp, glow * born, 0.05)
    fairy_motes(c, (0.5, 5.6), 4.6, 520)
    return c


# ============================================================================ test: both chicks side by side
def shot40():
    F.LEN[40] = 12
    cam0 = np.array([0.3, -4.6, 1.0])
    c = night_base(40, cam0, 180)
    k, ck = c.clip, c.ck; K = k.c
    m = add_moka(c)
    ck.set(heading=20.0, rootx=-0.6, rooty=0.0, rootz=float(g0([-0.6], [0.0])[0]))
    F.plant_feet(c, np.array([-0.6, 0.0]), 20.0, 0.205, g0)
    ck.set(up=k.const(0.6), cheek=k.const(0.5), jaw=k.const(5), abdL=k.const(10), abdR=k.const(10))
    ck.bake_all()
    mk = m.ck
    mk.set(heading=-25.0, rootx=0.6, rooty=0.05, rootz=float(g0([0.6], [0.05])[0]))
    feet_at(c, m, np.array([0.6, 0.05]), -25.0)
    mk.set(up=k.const(0.8), cheek=k.const(0.6), jaw=k.const(6), hroll=k.const(10), abdL=k.const(14), abdR=k.const(14))
    mk.bake_all()
    tg = np.tile(np.array([0.05, 0, 1.0]), (k.n, 1))
    c.focus_pt = np.array([0.05, 0.0, 1.0])
    camera(c, np.tile(cam0, (k.n, 1)), tg, k.const(40), tg, k.const(2.8))
    night_light(c, np.tile(cam0, (k.n, 1)), tg + np.array([0, -0.6, 0.8]), k.const(0.4), eye_at=np.array([1.5, -6.0, 4.2]))
    calm_snow(c, 900)
    hide_star(c)
    return c


if __name__ == '__main__':
    which = [int(a) for a in sys.argv[sys.argv.index('--') + 1:]]
    for s in which:
        t0 = time.time()
        c = globals()[f'shot{s}']()
        finish3(c)
        print('built in %.1fs' % (time.time() - t0))
