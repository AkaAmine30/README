"""fairy.py - the fairy world of clip 5 (and the star burst of clip 4), all procedural.
crystal clusters, glowing lantern flowers, floating motes, the crystal tree, sparkle bursts, grow-from-the-ground GN."""
import bpy, math
import numpy as np
from bl import *
from geo import fbm, sstep, lerp, quadsphere
import world as W
from anim import bake


def tris(Fq):
    Fq = np.asarray(Fq)
    return np.concatenate([Fq[:, [0, 1, 2]], Fq[:, [0, 2, 3]]])


def _frame(d):
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a); u /= np.linalg.norm(u); v = np.cross(d, u)
    return u, v


def hue(h, s=0.65, v=1.0):
    import colorsys
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v))


# ------------------------------------------------------------------ GN: grow out of the ground from a centre
def grow_mod(ob, name):
    ng = bpy.data.node_groups.get('GrowGN')
    if ng is None:
        ng = bpy.data.node_groups.new('GrowGN', 'GeometryNodeTree')
        ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        ng.interface.new_socket('Front', in_out='INPUT', socket_type='NodeSocketFloat')
        ng.interface.new_socket('Width', in_out='INPUT', socket_type='NodeSocketFloat')
        t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

        def named(nm, typ='FLOAT'):
            nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = nm
            return nd.outputs['Attribute']
        base = named('base', 'FLOAT_VECTOR'); rr = named('rr')
        g = t.math('DIVIDE', t.math('SUBTRACT', gi.outputs['Front'], rr), gi.outputs['Width'])
        g = t.maprange(g, 0.0, 1.0, 0.0, 1.0)
        pos = t.n('GeometryNodeInputPosition').outputs[0]
        p = t.vmath('ADD', base, t.vmath('SCALE', t.vmath('SUBTRACT', pos, base), scale=g))
        sp = t.n('GeometryNodeSetPosition'); t.link(gi.outputs[0], sp.inputs[0]); t.link(p, sp.inputs['Position'])
        t.link(sp.outputs[0], go.inputs[0])
    md = ob.modifiers.new('grow', 'NODES'); md.node_group = ng
    ids = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, 'in_out', '') == 'INPUT' and it.name != 'Geometry'}
    md[ids['Front']] = 100.0; md[ids['Width']] = 1.0
    ob['grow_ids'] = ids
    return md


def bake_grow(obs, k, front, width=1.2):
    for ob in obs:
        ids = ob['grow_ids'].to_dict()
        bake(ob, f'modifiers["grow"]["{ids["Front"]}"]', k.bf, np.broadcast_to(front, (k.n,)))
        bake(ob, f'modifiers["grow"]["{ids["Width"]}"]', k.bf, np.broadcast_to(width, (k.n,)))


# ------------------------------------------------------------------ materials
def crystal_mat():
    m = bpy.data.materials.get('CrystalMat')
    if m: return m
    m, t = new_mat('CrystalMat')
    out = t.n('ShaderNodeOutputMaterial')
    col = t.n('ShaderNodeAttribute', {'attribute_name': 'cc'}).outputs['Color']
    h = t.n('ShaderNodeAttribute', {'attribute_name': 'h'}).outputs['Fac']
    gv = t.n('ShaderNodeValue'); gv.name = 'CGLOW'; gv.outputs[0].default_value = 1.0
    lw = t.n('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.35
    pos = t.n('ShaderNodeNewGeometry').outputs['Position']
    nz = t.noise(pos, 6.0, 3.0, 0.6).outputs[0]
    inner = t.math('ADD', t.math('MULTIPLY', t.math('POWER', h, 1.5), 4.0), 0.45)
    inner = t.math('MULTIPLY', inner, t.maprange(nz, 0.3, 0.7, 0.6, 1.3))
    inner = t.math('ADD', inner, t.math('MULTIPLY', lw.outputs['Fresnel'], 1.1))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.06)
    t.set(p, 'Base Color', t.vmath('SCALE', col, scale=0.30))
    p.inputs['Coat Weight'].default_value = 0.5; p.inputs['Coat Roughness'].default_value = 0.02
    p.inputs['Specular IOR Level'].default_value = 0.8
    t.set(p, 'Emission Color', col)
    t.set(p, 'Emission Strength', t.math('MULTIPLY', inner, gv.outputs[0]))
    t.link(p, out.inputs['Surface'])
    return m


def flower_mat():
    m = bpy.data.materials.get('FlowerMat')
    if m: return m
    m, t = new_mat('FlowerMat')
    out = t.n('ShaderNodeOutputMaterial')
    fc = t.n('ShaderNodeAttribute', {'attribute_name': 'fc'}).outputs['Color']
    em = t.n('ShaderNodeAttribute', {'attribute_name': 'em'}).outputs['Fac']
    base = t.n('ShaderNodeAttribute', {'attribute_name': 'base'}).outputs['Vector']
    ph = t.n('ShaderNodeAttribute', {'attribute_name': 'ph'}).outputs['Fac']
    px = t.n('ShaderNodeCombineXYZ'); px.name = 'PROX'; px.inputs[2].default_value = -50
    tm = t.n('ShaderNodeValue'); tm.name = 'FTIME'
    gv = t.n('ShaderNodeValue'); gv.name = 'FGLOW'; gv.outputs[0].default_value = 1.0
    d = t.vmath('DISTANCE', base, px.outputs[0])
    boost = t.math('ADD', 1.0, t.math('MULTIPLY', t.maprange(d, 1.7, 0.35), 2.6))
    tw = t.math('ADD', 0.80, t.math('MULTIPLY', t.math('SINE', t.math('ADD', t.math('MULTIPLY', tm.outputs[0], 2.2), t.math('MULTIPLY', ph, 6.28))), 0.20))
    st = t.math('MULTIPLY', t.math('MULTIPLY', t.math('MULTIPLY', boost, tw), gv.outputs[0]), 5.0)
    stem = (0.020, 0.075, 0.065, 1)
    bc = t.mix(em, stem, t.vmath('SCALE', fc, scale=0.7))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.45)
    t.set(p, 'Base Color', bc)
    p.inputs['Subsurface Weight'].default_value = 0.0
    t.set(p, 'Emission Color', t.mix(em, t.vmath('SCALE', fc, scale=0.06), fc))
    t.set(p, 'Emission Strength', t.math('ADD', t.math('MULTIPLY', em, st), t.math('MULTIPLY', t.math('SUBTRACT', 1.0, em), t.math('MULTIPLY', gv.outputs[0], 0.6))))
    t.link(p, out.inputs['Surface'])
    return m


def glow_mat(name, col, strength):
    m, t = new_mat(name)
    out = t.n('ShaderNodeOutputMaterial')
    e = t.n('ShaderNodeEmission'); e.inputs[0].default_value = tuple(col) + (1,); e.inputs[1].default_value = strength
    e.name = 'E'
    t.link(e, out.inputs['Surface'])
    return m


# ------------------------------------------------------------------ crystal geometry
def prism(V, Fc, A, p0, p1, r0, r1, col, h0, h1, sides=6, tip=0.35, rot=0.0):
    """tapered hex prism p0->p1 with a pointed tip; appends verts/tri faces/attrs"""
    d = p1 - p0; L = np.linalg.norm(d); u, v = _frame(d)
    i0 = len(V)
    pt = p0 + d * (1 - tip)
    for ring, (c, r, hh) in enumerate(((p0, r0, h0), (pt, r1, h0 + (h1 - h0) * (1 - tip)))):
        for s in range(sides):
            a = rot + 2 * math.pi * s / sides
            V.append(c + (u * math.cos(a) + v * math.sin(a)) * r); A['h'].append(hh); A['cc'].append(col)
    V.append(p1); A['h'].append(h1); A['cc'].append(col)
    V.append(p0); A['h'].append(h0); A['cc'].append(col)
    tp, bt = i0 + 2 * sides, i0 + 2 * sides + 1
    for s in range(sides):
        a0, a1 = i0 + s, i0 + (s + 1) % sides
        b0, b1 = a0 + sides, a1 + sides
        Fc.append((a0, a1, b1)); Fc.append((a0, b1, b0))
        Fc.append((b0, b1, tp))
        Fc.append((a1, a0, bt))


def build_crystals(coll, clusters, ground, seed=7, name='Crys'):
    """clusters: list of (x, y, size, hue). returns (object, list of (pos, colour) for lights)"""
    rng = np.random.default_rng(seed)
    V, Fc = [], []; A = {'h': [], 'cc': []}; base, rr = [], []
    lights = []
    for (x, y, s, hh) in clusters:
        gz = float(ground(np.array([x]), np.array([y]))[0])
        n = rng.integers(5, 9)
        for j in range(n):
            big = j == 0
            L = s * (1.0 if big else 0.35 + 0.55 * rng.random())
            r = L * (0.12 + 0.05 * rng.random())
            ang = rng.random() * 2 * math.pi; tilt = 0.0 if big else 0.25 + 0.55 * rng.random()
            dvec = np.array([math.sin(tilt) * math.cos(ang), math.sin(tilt) * math.sin(ang), math.cos(tilt)])
            off = np.array([math.cos(ang), math.sin(ang), 0]) * (0 if big else s * 0.18 * rng.random())
            p0 = np.array([x, y, gz - 0.06]) + off
            col = hue(hh + (rng.random() - 0.5) * 0.08, 0.75 + 0.2 * rng.random())
            n0 = len(V)
            prism(V, Fc, A, p0, p0 + dvec * L, r, r * 0.92, col, 0.0, 1.0, rot=rng.random())
            base += [[x, y, gz]] * (len(V) - n0); rr += [math.hypot(x, y)] * (len(V) - n0)
        lights.append((np.array([x, y, gz + s * 0.55]), hue(hh, 0.55)))
    o = mesh_obj(name, np.array(V), np.array(Fc), None, smooth=False, coll=coll, mats=[crystal_mat()])
    point_attr(o.data, 'h', np.array(A['h']))
    point_attr(o.data, 'cc', np.concatenate([np.array(A['cc']), np.ones((len(V), 1))], 1), 'FLOAT_COLOR')
    point_attr(o.data, 'base', np.array(base), 'FLOAT_VECTOR'); point_attr(o.data, 'rr', np.array(rr))
    grow_mod(o, name)
    return o, lights


# ------------------------------------------------------------------ lantern flowers
FLOWER_HUES = [0.92, 0.55, 0.78, 0.12, 0.48, 0.85]


def build_flowers(coll, n, rmin, rmax, ground, avoid=None, seed=3, center=(0, 0), name='Flora', yrange=None):
    rng = np.random.default_rng(seed)
    D, Q, _ = quadsphere(3)
    Dt = D * np.array([1, 1, 1.25]); Dt[:, 2] -= 0.15 * (Dt[:, 2] < 0)
    BF = tris(Q)
    V, Fc = [], []; fc, em, base, rr, ph = [], [], [], [], []
    placed = 0; tries = 0
    while placed < n and tries < n * 30:
        tries += 1
        r = math.sqrt(rmin ** 2 + (rmax ** 2 - rmin ** 2) * rng.random()); a = rng.random() * 2 * math.pi
        x, y = center[0] + r * math.cos(a), center[1] + r * math.sin(a)
        if yrange and not (yrange[0] < y < yrange[1]): continue
        if avoid and avoid(x, y): continue
        placed += 1
        gz = float(ground(np.array([x]), np.array([y]))[0]) - 0.02
        Hh = 0.18 + 0.40 * rng.random() ** 1.4
        col = hue(FLOWER_HUES[rng.integers(len(FLOWER_HUES))] + (rng.random() - .5) * .06, 0.72 + 0.22 * rng.random())
        p = rng.random()
        bend = np.array([rng.normal(), rng.normal(), 0]) * 0.08
        # stem: 4 sided tube, 4 segments, curving
        segs = 5; rad = 0.006 + 0.004 * rng.random()
        pts = [np.array([x, y, gz]) + bend * (i / segs) ** 2 * Hh * 3 + np.array([0, 0, Hh * i / segs]) for i in range(segs + 1)]
        i0 = len(V)
        for i, pp in enumerate(pts):
            rr_ = rad * (1 - 0.4 * i / segs)
            for s in range(4):
                aa = s * math.pi / 2
                V.append(pp + np.array([math.cos(aa), math.sin(aa), 0]) * rr_)
        for i in range(segs):
            for s in range(4):
                a0 = i0 + i * 4 + s; a1 = i0 + i * 4 + (s + 1) % 4
                Fc.append((a0, a1, a1 + 4)); Fc.append((a0, a1 + 4, a0 + 4))
        nst = len(V) - i0
        # leaves: two flat blades near the bottom
        for lf in range(2):
            la = rng.random() * 2 * math.pi; ll = 0.06 + 0.07 * rng.random()
            dl = np.array([math.cos(la), math.sin(la), 0.55]); dl /= np.linalg.norm(dl)
            sv = np.array([-math.sin(la), math.cos(la), 0]) * 0.016
            b0 = pts[1] * 0.5 + pts[0] * 0.5
            j = len(V)
            V += [b0, b0 + dl * ll * 0.5 + sv, b0 + dl * ll + np.array([0, 0, -0.02]), b0 + dl * ll * 0.5 - sv]
            Fc.append((j, j + 1, j + 2)); Fc.append((j, j + 2, j + 3))
        nleaf = len(V) - i0 - nst
        # bulb: drooping lantern at the top
        top = pts[-1]
        bs = 0.034 + 0.034 * rng.random()
        j = len(V)
        V += list(top + Dt * bs + np.array([0, 0, bs * 0.6]))
        Fc += [tuple(f + j) for f in BF]
        nb = len(V) - j
        cnt = nst + nleaf + nb
        fc += [col] * cnt
        em += [0.0] * (nst + nleaf) + [1.0] * nb
        base += [[x, y, gz]] * cnt; rr += [math.hypot(x - center[0], y - center[1])] * cnt; ph += [p] * cnt
    o = mesh_obj(name, np.array(V), np.array(Fc), None, smooth=True, coll=coll, mats=[flower_mat()])
    point_attr(o.data, 'fc', np.concatenate([np.array(fc), np.ones((len(fc), 1))], 1), 'FLOAT_COLOR')
    point_attr(o.data, 'em', np.array(em)); point_attr(o.data, 'ph', np.array(ph))
    point_attr(o.data, 'base', np.array(base), 'FLOAT_VECTOR'); point_attr(o.data, 'rr', np.array(rr))
    grow_mod(o, name)
    print('flowers', placed, 'verts', len(V))
    return o


def animate_flowers(k, prox, glow=1.0):
    m = bpy.data.materials['FlowerMat']; nt = m.node_tree
    for i in range(3):
        bake(nt, f'nodes["PROX"].inputs[{i}].default_value', k.bf, np.ascontiguousarray(prox[:, i]))
    bake(nt, 'nodes["FTIME"].outputs[0].default_value', k.bf, k.t)
    bake(nt, 'nodes["FGLOW"].outputs[0].default_value', k.bf, np.broadcast_to(glow, (k.n,)))


def animate_crystals(k, glow):
    nt = bpy.data.materials['CrystalMat'].node_tree
    bake(nt, 'nodes["CGLOW"].outputs[0].default_value', k.bf, np.broadcast_to(glow, (k.n,)))


# ------------------------------------------------------------------ crystal tree
def build_tree(coll, root, ground, height=4.4, seed=21, name='TreeCrys'):
    """recursive glowing crystal tree with a canopy of crystal leaves; returns (object, tips)"""
    rng = np.random.default_rng(seed)
    gz = float(ground(np.array([root[0]]), np.array([root[1]]))[0])
    V, Fc = [], []; A = {'h': [], 'cc': []}
    tips = []

    def branch(p0, d, L, r, depth, hh):
        p1 = p0 + d * L
        col = hue(0.50 + 0.38 * (1 - depth / 5) + (rng.random() - .5) * .05, 0.45 + 0.08 * (5 - depth))
        prism(V, Fc, A, p0, p1, r, r * 0.74, col, hh, min(1.0, hh + 0.18), sides=6, tip=0.08 if depth else 0.3, rot=rng.random())
        if depth == 0:
            tips.append(p1)
            for q in range(5):                                       # crystal leaves
                dv = rng.normal(size=3); dv[2] = abs(dv[2]) + 0.3; dv /= np.linalg.norm(dv)
                ll = 0.10 + 0.16 * rng.random()
                prism(V, Fc, A, p1, p1 + dv * ll, ll * 0.16, ll * 0.14, hue([0.92, 0.80, 0.12, 0.55][q % 4] + (rng.random() - .5) * .06, 0.7), 0.85, 1.0, rot=rng.random())
            return
        nb = 3 if depth >= 3 else int(rng.integers(2, 4))
        for b in range(nb):
            ang = rng.random() * 2 * math.pi
            u, v = _frame(d)
            spread = 0.40 + 0.38 * rng.random()
            nd = d * math.cos(spread) + (u * math.cos(ang) + v * math.sin(ang)) * math.sin(spread)
            nd[2] = max(nd[2], 0.20); nd /= np.linalg.norm(nd)
            branch(p1 - d * L * 0.05, nd, L * (0.66 + 0.14 * rng.random()), r * 0.64, depth - 1, min(1.0, hh + 0.17))

    p0 = np.array([root[0], root[1], gz - 0.1])
    branch(p0, np.array([0.02, 0.0, 1.0]) / np.linalg.norm([0.02, 0, 1]), height * 0.30, 0.26, 5, 0.15)
    for j in range(9):                                                  # roots / base shards
        a = j * 2 * math.pi / 9 + rng.random() * 0.4
        dvec = np.array([math.cos(a) * 0.8, math.sin(a) * 0.8, 0.55]); dvec /= np.linalg.norm(dvec)
        prism(V, Fc, A, p0 + np.array([math.cos(a), math.sin(a), 0]) * 0.15, p0 + dvec * (0.5 + 0.5 * rng.random()), 0.09, 0.07, hue(0.5 + rng.random() * .1, .5), 0.1, 0.7)
    o = mesh_obj(name, np.array(V), np.array(Fc), None, smooth=False, coll=coll, mats=[crystal_mat()])
    point_attr(o.data, 'h', np.array(A['h']))
    point_attr(o.data, 'cc', np.concatenate([np.array(A['cc']), np.ones((len(V), 1))], 1), 'FLOAT_COLOR')
    point_attr(o.data, 'base', np.tile(p0, (len(V), 1)), 'FLOAT_VECTOR'); point_attr(o.data, 'rr', np.zeros(len(V)))
    print('tree tips', len(tips), 'verts', len(V))
    return o, np.array(tips)


# ------------------------------------------------------------------ glowing motes (rising, drifting)
def motes(c, name, n, bmin, bmax, col, strength, rise=0.10, seed=1, r0=0.004, r1=0.010):
    k = c.clip
    o = W.build_snowfall(c.env, n, bmin, bmax, r0, r1, seed, name)
    m = bpy.data.materials[name + 'Mat']; nt = m.node_tree
    nt.nodes['FL'].inputs[0].default_value = tuple(col) + (1,); nt.nodes['FL'].inputs[1].default_value = strength
    for nd in nt.nodes:
        if nd.bl_idname in ('ShaderNodeBsdfDiffuse', 'ShaderNodeBsdfTranslucent'): nd.inputs[0].default_value = tuple(np.array(col) * 0.5) + (1,)
    ids = o['ids'].to_dict()
    vel = np.stack([k.const(0.03), k.const(0.02), k.const(rise)], -1)
    off = np.cumsum(vel, 0) / 24.0
    for j, nm in enumerate(('OffX', 'OffY', 'OffZ')):
        bake(o, f'modifiers["gn"]["{ids[nm]}"]', k.bf, off[:, j])
    bake(o, f'modifiers["gn"]["{ids["Turb"]}"]', k.bf, k.const(0.12))
    bake(o, f'modifiers["gn"]["{ids["Time"]}"]', k.bf, k.t * 0.6)
    o.visible_shadow = False
    return o


# ------------------------------------------------------------------ sparkle burst (coloured, emissive, drag + slight fall)
def sparkle_burst(c, origins, f0, n=900, speed=2.4, seed=5, name='Spark', cols=None, size=(0.004, 0.012), grav=0.25, life=3.0, strength=14.0):
    k = c.clip
    rng = np.random.default_rng(seed)
    origins = np.atleast_2d(origins)
    me = bpy.data.meshes.new(name); me.vertices.add(n)
    which = rng.integers(len(origins), size=n)
    dvec = rng.normal(size=(n, 3)); dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
    sp = speed * (0.25 + 0.9 * rng.random(n) ** 0.8)
    vel = dvec * sp[:, None]
    P = origins[which] + dvec * 0.02
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    if cols is None: cols = [hue(h, 0.85) for h in FLOWER_HUES]
    cl = np.array([cols[i % len(cols)] for i in rng.integers(len(cols), size=n)])
    point_attr(me, 'v0', vel, 'FLOAT_VECTOR'); point_attr(me, 'sz', size[0] + (size[1] - size[0]) * rng.random(n) ** 2)
    point_attr(me, 'pc', cl, 'FLOAT_VECTOR'); point_attr(me, 'lf', life * (0.55 + 0.45 * rng.random(n)))
    ob = bpy.data.objects.new(name, me); c.env.objects.link(ob)
    D, Q, _ = quadsphere(2)
    pc = bpy.data.collections.new(name + '_PROTO')
    m, t = new_mat(name + 'Mat')
    out = t.n('ShaderNodeOutputMaterial')
    a = t.n('ShaderNodeAttribute', {'attribute_name': 'pc', 'attribute_type': 'INSTANCER'}).outputs['Vector']
    e = t.n('ShaderNodeEmission'); t.set(e, 'Color', a); e.inputs[1].default_value = strength * 0.35
    t.link(e, out.inputs['Surface'])
    pr = mesh_obj(name + '_proto', D, Q, None, coll=pc, mats=[m])
    ng = bpy.data.node_groups.new(name + 'GN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('T', in_out='INPUT', socket_type='NodeSocketFloat')
    t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

    def named(nm, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = nm
        return nd.outputs['Attribute']
    T = gi.outputs['T']; kd = 1.6
    dr = t.math('DIVIDE', t.math('SUBTRACT', 1.0, t.math('EXPONENT', t.math('MULTIPLY', T, -kd))), kd)
    off = t.vmath('SCALE', named('v0', 'FLOAT_VECTOR'), scale=dr)
    cb = t.n('ShaderNodeCombineXYZ'); t.set(cb, 2, t.math('MULTIPLY', t.math('SUBTRACT', T, dr), -grav))
    off = t.vmath('ADD', off, cb.outputs[0])
    spn = t.n('GeometryNodeSetPosition'); t.link(gi.outputs[0], spn.inputs[0]); t.link(off, spn.inputs['Offset'])
    mp = t.n('GeometryNodeMeshToPoints'); t.link(spn.outputs[0], mp.inputs[0])
    oi = t.n('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = pr
    ip = t.n('GeometryNodeInstanceOnPoints')
    t.link(mp.outputs[0], ip.inputs['Points']); t.link(oi.outputs['Geometry'], ip.inputs['Instance'])
    lf = named('lf')
    fade = t.math('MULTIPLY', t.maprange(T, 0.0, 0.05), t.maprange(T, lf, t.math('MULTIPLY', lf, 0.35)))
    tw = t.math('ADD', 0.75, t.math('MULTIPLY', t.math('SINE', t.math('ADD', t.math('MULTIPLY', T, 13.0), t.math('MULTIPLY', named('sz'), 3000.0))), 0.25))
    t.link(t.math('MULTIPLY', t.math('MULTIPLY', named('sz'), fade), tw), ip.inputs['Scale'])
    t.link(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('gn', 'NODES'); md.node_group = ng
    idn = next(it.identifier for it in ng.interface.items_tree if it.name == 'T')
    bake(ob, f'modifiers["gn"]["{idn}"]', k.bf, np.maximum((k.f - f0) / 24.0, 0.0))
    ob.visible_shadow = False
    return ob
