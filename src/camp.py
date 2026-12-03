"""camp.py - props for clips 6-8, all procedural:
crystal campfire (flames, embers, stone ring, light), little planets with rings, light beams (constellations),
floating crystal shards, and the snow-block igloo with its warm doorway."""
import bpy, math
import numpy as np
from bl import *
from geo import fbm, sstep, quadsphere
import world as W
from anim import bake
import fairy as FY
from mathutils import Vector


def _noise1(t, hz, seed):
    """smooth pseudo-random signal in [-1, 1]"""
    r = np.random.default_rng(seed)
    out = np.zeros_like(t)
    for j in range(4):
        f = hz * (0.6 + 0.9 * r.random()) * (1.7 ** j)
        out += np.sin(2 * math.pi * f * t + r.random() * 6.28) / (1.6 ** j)
    return out / 1.9


# ------------------------------------------------------------------ flames
def flame_mat():
    m = bpy.data.materials.get('FlameMat')
    if m: return m
    m, t = new_mat('FlameMat')
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    ft = t.n('ShaderNodeValue'); ft.name = 'FTIME'
    fg = t.n('ShaderNodeValue'); fg.name = 'FGLOW'; fg.outputs[0].default_value = 1.0
    sep = t.n('ShaderNodeSeparateXYZ'); t.link(tc, sep.inputs[0])
    u = sep.outputs[2]
    rid = t.n('ShaderNodeAttribute', {'attribute_name': 'fid', 'attribute_type': 'OBJECT'}).outputs['Fac']
    shift = t.n('ShaderNodeCombineXYZ')
    t.set(shift, 0, t.math('MULTIPLY', rid, 3.1)); t.set(shift, 1, t.math('MULTIPLY', rid, 1.7))
    t.set(shift, 2, t.math('MULTIPLY', ft.outputs[0], -3.2))
    v = t.vmath('ADD', t.vmath('MULTIPLY', tc, (3.4, 3.4, 1.6)), shift.outputs[0])
    nz = t.n('ShaderNodeTexNoise'); nz.noise_dimensions = '4D'
    t.link(v, nz.inputs['Vector']); t.link(t.math('MULTIPLY', ft.outputs[0], 1.3), nz.inputs['W'])
    nz.inputs['Scale'].default_value = 2.2; nz.inputs['Detail'].default_value = 3.0; nz.inputs['Roughness'].default_value = 0.55
    u2 = t.math('ADD', u, t.math('MULTIPLY', t.math('SUBTRACT', nz.outputs[0], 0.5), t.math('ADD', 0.18, t.math('MULTIPLY', u, 0.9))))
    col = t.ramp(u2, [(0.0, (1.0, 0.62, 0.16)), (0.20, (1.0, 0.40, 0.05)), (0.50, (0.95, 0.18, 0.012)), (0.80, (0.70, 0.07, 0.008)), (1.0, (0.35, 0.02, 0.004))])
    st = t.math('MULTIPLY', t.math('POWER', t.math('SUBTRACT', 1.0, u2, clamp=True), 1.5), 6.0)
    st = t.math('MULTIPLY', t.math('ADD', st, 0.5), fg.outputs[0])
    em = t.n('ShaderNodeEmission'); t.link(col, em.inputs[0]); t.link(st, em.inputs[1])
    lw = t.n('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.5
    edge = t.math('SUBTRACT', 1.0, t.math('MULTIPLY', t.math('POWER', lw.outputs['Facing'], 2.2), 0.95))
    a = t.math('MULTIPLY', t.maprange(u2, 0.92, 0.55), edge)
    tr = t.n('ShaderNodeBsdfTransparent')
    mx = t.n('ShaderNodeMixShader'); t.link(a, mx.inputs[0]); t.link(tr, mx.inputs[1]); t.link(em, mx.inputs[2])
    t.link(mx, out.inputs['Surface'])
    return m


def flame_mesh(name):
    D, Q, _ = quadsphere(3)
    z = D[:, 2]; u = (z + 1) / 2
    r = np.linalg.norm(D[:, :2], axis=1) + 1e-9
    prof = 0.5 * np.clip(u, 0, 1) ** 0.35 * (1.0 - u) ** 1.25 * 2.2
    V = np.stack([D[:, 0] / r * prof * np.minimum(1, r * 4), D[:, 1] / r * prof * np.minimum(1, r * 4), u], -1)
    V[:, 2] = np.where(z < 0, u * 0.6 - 0.0, u)       # flatter bottom
    return V, Q


class Fire:
    pass


def build_fire(c, at, gz, scale=1.25, seed=3):
    """crystal campfire at (x, y), ground height gz. returns Fire with objects to animate"""
    F_ = Fire(); F_.at = np.array([at[0], at[1], gz]); F_.scale = scale
    rng = np.random.default_rng(seed)
    # stone ring
    D, Q, _ = quadsphere(3)
    m, t = new_mat('StoneMat')
    out = t.n('ShaderNodeOutputMaterial')
    nrm = t.n('ShaderNodeNewGeometry').outputs['Normal']
    sz = t.n('ShaderNodeSeparateXYZ'); t.link(nrm, sz.inputs[0])
    pos = t.n('ShaderNodeNewGeometry').outputs['Position']
    nz = t.noise(pos, 14.0, 4.0, 0.6).outputs[0]
    snow = t.maprange(t.math('ADD', sz.outputs[2], t.math('MULTIPLY', t.math('SUBTRACT', nz, 0.5), 0.6)), 0.55, 0.85)
    rock = t.mix(nz, (0.035, 0.036, 0.045, 1), (0.085, 0.08, 0.09, 1))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.8)
    t.set(p, 'Base Color', t.mix(snow, rock, (0.75, 0.82, 0.95, 1)))
    bp = t.n('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.35; t.link(nz, bp.inputs['Height']); t.link(bp, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    Vs, Fs = [], []
    ns = 10
    for i in range(ns):
        a = 2 * math.pi * i / ns + rng.uniform(-0.1, 0.1)
        rr = 0.33 * scale
        s = np.array([0.095, 0.075, 0.062]) * scale * rng.uniform(0.85, 1.2, 3)
        V = D * (1 + 0.18 * fbm(D * 1.6 + i * 3.1, 2))[:, None] * s
        ca, sa = math.cos(a), math.sin(a)
        R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        V = V @ R.T + np.array([at[0] + rr * ca, at[1] + rr * sa, gz + s[2] * 0.45])
        Fs.append(Q + i * len(D)); Vs.append(V)
    F_.stones = mesh_obj('FireStones', np.concatenate(Vs), np.concatenate(Fs), None, coll=c.env, mats=[m])
    # crystal embers (own copy of the crystal material so they glow on their own)
    Vc, Fc = [], []; A = {'h': [], 'cc': []}
    for j in range(9):
        ang = rng.random() * 2 * math.pi; tilt = 0.5 + 0.6 * rng.random()
        dvec = np.array([math.sin(tilt) * math.cos(ang), math.sin(tilt) * math.sin(ang), math.cos(tilt)])
        p0 = np.array([at[0], at[1], gz - 0.01]) + np.array([math.cos(ang + 2), math.sin(ang + 2), 0]) * 0.10 * rng.random() * scale
        L = (0.12 + 0.12 * rng.random()) * scale
        col = FY.hue(0.04 + 0.07 * rng.random(), 0.85 + 0.1 * rng.random())
        FY.prism(Vc, Fc, A, p0, p0 + dvec * L, L * 0.2, L * 0.18, col, 0.0, 1.0, rot=rng.random())
    em = FY.crystal_mat().copy(); em.name = 'EmberMat'
    F_.embers = mesh_obj('FireEmbers', np.array(Vc), np.array(Fc), None, smooth=False, coll=c.env, mats=[em])
    point_attr(F_.embers.data, 'h', np.array(A['h']))
    point_attr(F_.embers.data, 'cc', np.concatenate([np.array(A['cc']), np.ones((len(Vc), 1))], 1), 'FLOAT_COLOR')
    F_.emat = em
    # flames
    V, Q2 = flame_mesh('Flame')
    fm = flame_mat()
    me = bpy.data.meshes.new('FlameMesh')
    me.from_pydata(V.tolist(), [], Q2.tolist()); me.update()
    for pl in me.polygons: pl.use_smooth = True
    me.materials.append(fm)
    F_.flames = []
    spec = [((0, 0), 0.50, 0.30), ((0.07, 0.03), 0.36, 0.22), ((-0.07, 0.02), 0.38, 0.23), ((0.02, -0.07), 0.32, 0.20),
            ((-0.03, 0.08), 0.30, 0.20), ((0.10, -0.04), 0.22, 0.16), ((-0.09, -0.05), 0.24, 0.16)]
    for i, (off, h, w) in enumerate(spec):
        o = bpy.data.objects.new(f'Flame{i}', me); c.env.objects.link(o)
        o['fid'] = float(i) * 0.37
        o.visible_shadow = False
        o.visible_glossy = True
        F_.flames.append((o, np.array(off) * scale, h * scale, w * scale))
    # warm light
    l = bpy.data.lights.new('FireL', 'POINT'); l.color = (1.0, 0.52, 0.20); l.shadow_soft_size = 0.10 * scale
    F_.light = bpy.data.objects.new('FireL', l); c.env.objects.link(F_.light)
    F_.light.location = (at[0], at[1], gz + 0.30 * scale)
    l2 = bpy.data.lights.new('FireL2', 'POINT'); l2.color = (1.0, 0.62, 0.30); l2.shadow_soft_size = 0.25 * scale
    F_.light2 = bpy.data.objects.new('FireL2', l2); c.env.objects.link(F_.light2)
    F_.light2.location = (at[0], at[1], gz + 0.70 * scale)
    return F_


def animate_fire(c, F_, level, energy=70.0, ember_glow=1.0, sparks=True, spark_n=110, flare=None):
    """level: N array (0 = out, 1 = full). flare: optional N extra brightness"""
    k = c.clip
    lv = np.broadcast_to(np.asarray(level, float), (k.n,)).copy()
    fl = np.zeros(k.n) if flare is None else np.asarray(flare, float)
    x, y, gz = F_.at
    for i, (o, off, h, w) in enumerate(F_.flames):
        fz = 1 + 0.16 * _noise1(k.t, 2.3, 10 + i) + 0.10 * fl
        fx = 1 + 0.08 * _noise1(k.t, 1.7, 30 + i)
        s = np.maximum(lv * (0.35 + 0.65 * np.clip(lv * 1.6 - 0.25 * i / 6, 0, 1)), 0.0005)
        sc = np.stack([w * fx * s, w * fx * s, h * fz * s * (1 + 0.35 * fl)], -1)
        tilt = np.stack([np.radians(7 * _noise1(k.t, 1.2, 50 + i)), np.radians(7 * _noise1(k.t, 1.3, 70 + i)), k.t * 0.5 + i], -1)
        bake(o, 'location', k.bf, np.tile(np.array([x + off[0], y + off[1], gz - 0.02]), (k.n, 1)))
        bake(o, 'rotation_euler', k.bf, tilt)
        bake(o, 'scale', k.bf, sc)
    nt = bpy.data.materials['FlameMat'].node_tree
    bake(nt, 'nodes["FTIME"].outputs[0].default_value', k.bf, k.t)
    bake(nt, 'nodes["FGLOW"].outputs[0].default_value', k.bf, 0.8 + 0.2 * lv + 0.4 * fl)
    flick = 1 + 0.18 * _noise1(k.t, 3.1, 5) + 0.08 * _noise1(k.t, 7.0, 6)
    bake(F_.light.data, 'energy', k.bf, energy * lv * flick * (1 + 0.8 * fl))
    bake(F_.light2.data, 'energy', k.bf, energy * 0.55 * lv * (1 + 0.05 * _noise1(k.t, 1.5, 9)) * (1 + 0.8 * fl))
    bake(F_.light, 'location', k.bf, np.stack([x + 0.015 * _noise1(k.t, 2.0, 11), y + 0.015 * _noise1(k.t, 2.2, 12), gz + 0.30 * F_.scale + 0.03 * _noise1(k.t, 2.5, 13)], -1))
    bake(F_.emat.node_tree, 'nodes["CGLOW"].outputs[0].default_value', k.bf, (0.25 + 1.6 * np.maximum(lv, 0.15 * ember_glow)) * ember_glow * (1 + 0.15 * flick))
    if sparks:
        o = FY.motes(c, 'Embers', spark_n, (-0.22, -0.22, 0.25), (0.22, 0.22, 2.4), (1.0, 0.45, 0.10), 12.0, rise=0.55, seed=77, r0=0.003, r1=0.007)
        ids = o['ids'].to_dict()
        bake(o, f'modifiers["gn"]["{ids["Turb"]}"]', k.bf, k.const(0.05))
        e = np.maximum(sstep(0.1, 0.7, lv), 0.0005)
        bake(o, 'location', k.bf, np.tile(np.array([x, y, gz]), (k.n, 1)))
        bake(o, 'scale', k.bf, np.stack([e, e, e], -1))
        F_.sparks = o
    return F_


# ------------------------------------------------------------------ planets
def planet_mat(name, c1, c2, glow=0.8, bands=6.0, seed=0.0):
    m, t = new_mat(name)
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sep = t.n('ShaderNodeSeparateXYZ'); t.link(tc, sep.inputs[0])
    nz = t.noise(tc, 3.0, 4.0, 0.6, dist=0.5)
    b = t.math('SINE', t.math('ADD', t.math('MULTIPLY', sep.outputs[2], bands * 3.14), t.math('MULTIPLY', nz.outputs[0], 3.0 + seed)))
    f = t.maprange(b, -0.6, 0.8)
    col = t.mix(f, tuple(c1) + (1,), tuple(c2) + (1,))
    lw = t.n('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.35
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.55)
    t.set(p, 'Base Color', col)
    t.set(p, 'Emission Color', col)
    gv = t.n('ShaderNodeValue'); gv.name = 'PGLOW'; gv.outputs[0].default_value = 1.0
    t.set(p, 'Emission Strength', t.math('MULTIPLY', t.math('ADD', glow * 0.25, t.math('MULTIPLY', lw.outputs['Fresnel'], 0.8)), gv.outputs[0]))
    t.link(p, out.inputs['Surface'])
    return m


def ring_mat(name, c1, c2):
    m, t = new_mat(name)
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    r = t.vmath('LENGTH', tc)
    b = t.math('SINE', t.math('MULTIPLY', r, 90.0))
    nz = t.noise(t.vmath('SCALE', tc, scale=1.0), 40.0, 2.0, 0.5).outputs[0]
    a = t.math('MULTIPLY', t.maprange(t.math('ADD', b, nz), -0.4, 1.2), 0.85)
    col = t.mix(nz, tuple(c1) + (1,), tuple(c2) + (1,))
    em = t.n('ShaderNodeEmission'); t.link(col, em.inputs[0]); em.inputs[1].default_value = 0.6
    tr = t.n('ShaderNodeBsdfTransparent')
    mx = t.n('ShaderNodeMixShader'); t.link(a, mx.inputs[0]); t.link(tr, mx.inputs[1]); t.link(em, mx.inputs[2])
    t.link(mx, out.inputs['Surface'])
    m.use_backface_culling = False
    return m


def build_planet(c, name, r, c1, c2, ring=None, glow=0.8, light=2.0, seed=0.0):
    D, Q, _ = quadsphere(4)
    o = mesh_obj(name, D * r, Q, None, coll=c.env, mats=[planet_mat(name + 'M', c1, c2, glow, seed=seed)])
    o.visible_shadow = False
    if ring is not None:
        n = 96; a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        r0, r1 = r * ring[0], r * ring[1]
        V = np.concatenate([np.stack([r0 * np.cos(a), r0 * np.sin(a), 0 * a], -1), np.stack([r1 * np.cos(a), r1 * np.sin(a), 0 * a], -1)])
        Fq = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        ro = mesh_obj(name + 'Ring', V, np.array(Fq), None, smooth=False, coll=c.env, mats=[ring_mat(name + 'RM', ring[2], ring[3])])
        ro.parent = o; ro.rotation_euler = (math.radians(70), math.radians(12), 0)
        ro.visible_shadow = False
    l = bpy.data.lights.new('L_' + name, 'POINT'); l.color = tuple(np.array(c1) * 0.5 + 0.5); l.shadow_soft_size = r; l.energy = light
    lo = bpy.data.objects.new('L_' + name, l); c.env.objects.link(lo); lo.parent = o
    return o, lo


# ------------------------------------------------------------------ light beams (constellation lines)
def beam(c, name, col, strength=12.0, radius=0.006):
    """unit-length thin cylinder along +Z from its origin; animate with set_beam"""
    n = 8; a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    V = np.concatenate([np.stack([radius * np.cos(a), radius * np.sin(a), 0 * a], -1), np.stack([radius * np.cos(a), radius * np.sin(a), 1 + 0 * a], -1)])
    Fq = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    m = bpy.data.materials.get('BeamM_' + name) or FY.glow_mat('BeamM_' + name, col, strength)
    o = mesh_obj(name, V, np.array(Fq), None, coll=c.env, mats=[m])
    o.visible_shadow = False
    return o


def set_beam(c, o, p0, p1, grow, thick=None):
    k = c.clip
    o.rotation_mode = 'QUATERNION'
    d = p1 - p0; L = np.linalg.norm(d, axis=1) + 1e-6
    q = np.array([tuple(Vector(d[i]).to_track_quat('Z', 'Y')) for i in range(k.n)])
    for i in range(1, k.n):
        if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
    th = np.ones(k.n) if thick is None else thick
    bake(o, 'location', k.bf, p0)
    bake(o, 'rotation_quaternion', k.bf, q)
    g = np.maximum(grow, 0.0005)
    bake(o, 'scale', k.bf, np.stack([th * np.minimum(1, g * 8), th * np.minimum(1, g * 8), L * g], -1))


# ------------------------------------------------------------------ floating crystal shards
def build_shards(c, n, seed=4, name='Shards'):
    """n small crystals (separate objects, origin at centre) to fly around"""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        V, Fc = [], []; A = {'h': [], 'cc': []}
        L = 0.10 + 0.10 * rng.random()
        col = FY.hue(FY.FLOWER_HUES[i % len(FY.FLOWER_HUES)] + 0.03 * rng.standard_normal(), 0.75)
        FY.prism(V, Fc, A, np.array([0, 0, -L * 0.5]), np.array([0, 0, L * 0.5]), L * 0.22, L * 0.2, col, 0.2, 1.0, tip=0.3, rot=rng.random())
        V = np.array(V)
        # double-pointed
        V[:, 2] = np.where(V[:, 2] < -L * 0.45, V[:, 2] - L * 0.15, V[:, 2])
        o = mesh_obj(f'{name}{i}', V, np.array(Fc), None, smooth=False, coll=c.env, mats=[FY.crystal_mat()])
        point_attr(o.data, 'h', np.array(A['h']))
        point_attr(o.data, 'cc', np.concatenate([np.array(A['cc']), np.ones((len(V), 1))], 1), 'FLOAT_COLOR')
        point_attr(o.data, 'base', np.zeros((len(V), 3)), 'FLOAT_VECTOR'); point_attr(o.data, 'rr', np.zeros(len(V)))
        o.visible_shadow = False
        out.append(o)
    return out


# ------------------------------------------------------------------ the igloo
def snowblock_mat():
    m = bpy.data.materials.get('IglooMat')
    if m: return m
    m, t = new_mat('IglooMat')
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sep = t.n('ShaderNodeSeparateXYZ'); t.link(tc, sep.inputs[0])
    ang = t.math('ARCTAN2', sep.outputs[1], sep.outputs[0])
    rr = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', sep.outputs[0], sep.outputs[0]), t.math('MULTIPLY', sep.outputs[1], sep.outputs[1])))
    # blocks along the arc length; rows by elevation angle (constant block height on the dome)
    el = t.math('ARCTAN2', sep.outputs[2], rr)
    cb = t.n('ShaderNodeCombineXYZ')
    t.set(cb, 0, t.math('MULTIPLY', ang, 1.15)); t.set(cb, 1, t.math('MULTIPLY', el, 1.15))
    br = t.n('ShaderNodeTexBrick'); t.link(cb.outputs[0], br.inputs['Vector'])
    br.inputs['Scale'].default_value = 1.0; br.inputs['Mortar Size'].default_value = 0.010; br.inputs['Mortar Smooth'].default_value = 0.6
    br.inputs['Brick Width'].default_value = 0.42; br.inputs['Row Height'].default_value = 0.19
    br.offset = 0.5; br.squash = 1.0
    nz = t.noise(tc, 9.0, 5.0, 0.6).outputs[0]
    mortar = br.outputs['Fac']
    base = t.mix(nz, (0.70, 0.80, 0.95, 1), (0.86, 0.92, 1.0, 1))
    col = t.mix(mortar, base, (0.40, 0.52, 0.72, 1))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.62)
    t.set(p, 'Base Color', col)
    p.inputs['Subsurface Weight'].default_value = 0.35
    p.inputs['Subsurface Radius'].default_value = (0.5, 0.7, 1.0)
    p.inputs['Subsurface Scale'].default_value = 0.08
    bp = t.n('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.55; bp.inputs['Distance'].default_value = 0.02
    t.link(t.math('ADD', t.math('MULTIPLY', t.math('SUBTRACT', 1.0, mortar), 1.0), t.math('MULTIPLY', nz, 0.25)), bp.inputs['Height'])
    t.link(bp, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


def door_mat():
    m, t = new_mat('DoorGlow')
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    r = t.vmath('LENGTH', t.vmath('MULTIPLY', tc, (1.0, 1.0, 0.8)))
    gv = t.n('ShaderNodeValue'); gv.name = 'DGLOW'; gv.outputs[0].default_value = 1.0
    f = t.maprange(r, 0.45, 0.0)
    col = t.mix(f, (0.60, 0.16, 0.04, 1), (1.0, 0.70, 0.32, 1))
    em = t.n('ShaderNodeEmission'); t.link(col, em.inputs[0])
    t.link(t.math('MULTIPLY', t.math('ADD', 0.6, t.math('MULTIPLY', f, 5.0)), gv.outputs[0]), em.inputs[1])
    t.link(em, out.inputs['Surface'])
    return m


def build_igloo(c, center, ground, R=1.2, door_heading=0.0, name='Igloo'):
    """snow-block dome with a short entrance tunnel facing door_heading (heading convention: 0 = -y).
    returns (dome, door point in world, light object)"""
    cx, cy = center
    gz = float(ground(np.array([cx]), np.array([cy]))[0])
    na, ne = 128, 40
    az = np.linspace(0, 2 * math.pi, na, endpoint=False)
    el = np.linspace(-0.12, math.pi / 2, ne)
    A_, E_ = np.meshgrid(az, el)
    rr = R * np.cos(np.maximum(E_, 0)) * (1 + 0.012 * np.sin(A_ * 7 + E_ * 5))
    Z = R * 0.95 * np.sin(E_)
    V = np.stack([rr * np.cos(A_), rr * np.sin(A_), Z], -1).reshape(-1, 3)
    Fq = []
    for j in range(ne - 1):
        for i in range(na):
            a = j * na + i; b = j * na + (i + 1) % na
            Fq.append((a, b, b + na, a + na))
    top = len(V); V = np.concatenate([V, [[0, 0, R * 0.95]]])
    for i in range(na): Fq.append(((ne - 1) * na + i, (ne - 1) * na + (i + 1) % na, top, top))
    Fq = [f if f[2] != f[3] else (f[0], f[1], f[2], f[2]) for f in Fq]
    # tunnel (half-cylinder arch) along -y in local space
    h = math.radians(door_heading)
    TL, TR = 0.85, 0.46
    nt, nl = 24, 8
    th = np.linspace(-0.08, math.pi + 0.08, nt)
    ys = np.linspace(-R * 0.75, -R * 0.75 - TL, nl)
    Vt = []; Ft = []
    for side, rad in (('out', TR), ('in', TR - 0.09)):
        b0 = len(Vt)
        for j, y_ in enumerate(ys):
            for i, a in enumerate(th):
                Vt.append([rad * math.cos(a), y_, rad * math.sin(a) * 1.05 - 0.03])
        for j in range(nl - 1):
            for i in range(nt - 1):
                a = b0 + j * nt + i
                Ft.append((a, a + 1, a + nt + 1, a + nt) if side == 'out' else (a, a + nt, a + nt + 1, a + 1))
    # front rim joining outer and inner arch
    o0 = (nl - 1) * nt; i0 = nl * nt + (nl - 1) * nt
    for i in range(nt - 1): Ft.append((o0 + i, i0 + i, i0 + i + 1, o0 + i + 1))
    Vt = np.array(Vt)
    Vall = np.concatenate([V, Vt]); Fall = [tuple(f) for f in Fq] + [tuple(np.array(f) + len(V)) for f in Ft]
    # rotate so the tunnel faces door_heading, move to center
    ch, sh = math.cos(h), math.sin(h)
    Rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
    Vw = Vall @ Rz.T + np.array([cx, cy, gz - 0.04])
    clean = []
    for f in Fall:
        ff = []
        for x in f:
            if x not in ff: ff.append(x)
        if len(ff) >= 3: clean.append(tuple(ff))
    me = bpy.data.meshes.new(name)
    me.from_pydata(Vw.tolist(), [], clean); me.update()
    for pl in me.polygons: pl.use_smooth = True
    o = bpy.data.objects.new(name, me); c.env.objects.link(o)
    o.data.materials.append(snowblock_mat())
    # glowing doorway: a disc inside the dome at the tunnel's back, plus a warm light in the tunnel
    D, Q, _ = quadsphere(3)
    dv = D * np.array([TR * 0.95, 0.02, TR * 0.95])
    dv = dv @ Rz.T + np.array([cx, cy, gz]) + Rz @ np.array([0, -R * 0.70, TR * 0.30])
    dm = door_mat()
    door = mesh_obj(name + 'Door', dv, Q, None, coll=c.env, mats=[dm])
    door.visible_shadow = False
    lt = bpy.data.lights.new('HomeL', 'POINT'); lt.color = (1.0, 0.58, 0.26); lt.shadow_soft_size = 0.2; lt.energy = 60
    lo = bpy.data.objects.new('HomeL', lt); c.env.objects.link(lo)
    lo.location = tuple(np.array([cx, cy, gz]) + Rz @ np.array([0, -R * 0.85, TR * 0.45]))
    doorpt = np.array([cx, cy, gz]) + Rz @ np.array([0, -R * 0.75 - TL, 0])
    return o, door, lo, doorpt, dm
