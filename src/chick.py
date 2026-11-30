"""PIP - the penguin chick. Geometry, groom, materials, rig. Faces -Y, ~2 units tall."""
import bpy, math, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
from bl import *
from mathutils import Vector, Matrix, Euler

HC = np.array([0, -0.04, 1.44])
ER = 0.190                       # eyeball radius
OPEN = 0.875                     # visible eye opening (x ER)
IRIS, PUPIL = 0.775, 0.455
EY = np.array([0.203, -0.312, 1.450])  # left eye centre (+x)
EYAW = math.radians(13)
BK = np.array([0, -0.470, 1.318])      # beak base
SIDES = (('L', 1), ('R', -1))


def eye_c(s):
    return EY * np.array([s, 1, 1])


def eye_ax(s):
    """socket forward axis"""
    return np.array([s * math.sin(EYAW), -math.cos(EYAW), 0.02])


# ------------------------------------------------------------------ body sdf
def f_body(p):
    q = p * np.array([1, 1, 1])
    body = sd_ellipsoid(q, (0, 0.025, 0.66), (0.535, 0.495, 0.60))
    belly = sd_ellipsoid(q, (0, -0.06, 0.54), (0.46, 0.44, 0.44))
    d = smin(body, belly, 0.15)
    tail = sd_cone_capsule(q, (0, 0.36, 0.34), (0, 0.66, 0.20), 0.15, 0.045)
    d = smin(d, tail, 0.16)
    d = smax(d, 0.10 - q[..., 2], 0.16)
    head = sd_ellipsoid(q, HC, (0.505, 0.470, 0.462))
    hq = q.copy(); hq[..., 0] = np.abs(hq[..., 0])
    cheek = sd_ellipsoid(hq, (0.232, -0.240, 1.232), (0.218, 0.198, 0.168))
    head = smin(head, cheek, 0.14)
    mound = sd_ellipsoid(hq, EY + np.array([0.004, 0.004, 0.0]), np.array([1.11, 1.045, 1.11]) * ER)
    head = smin(head, mound, 0.095)
    muz = sd_ellipsoid(q, BK + np.array([0, 0.055, 0.0]), (0.105, 0.085, 0.075))
    head = smin(head, muz, 0.085)
    return smin(d, head, 0.20)


def carve_sockets(V):
    V = V.copy()
    for sn, s in SIDES:
        e = eye_c(s); a = unit(eye_ax(s))
        d = V - e
        dep = d @ a
        perp = d - dep[:, None] * a
        rho = np.linalg.norm(perp, axis=1)
        tgt = np.full(len(V), -0.08 * ER)
        w = sstep((OPEN + 0.02) * ER, (OPEN - 0.08) * ER, rho) * (dep > -0.02)
        nd = np.minimum(dep, lerp(dep, tgt, w))
        V = V + (nd - dep)[:, None] * a
    return V


# ------------------------------------------------------------------ colour pattern (rest-space)
C_CAP = np.array(rgb('1d222e')[:3])
C_WHITE = np.array(rgb('f3efe6')[:3])
C_GREY = np.array(rgb('9aa3b2')[:3])
C_BACK = np.array(rgb('7f899b')[:3])
C_BELLY = np.array(rgb('d8d7d4')[:3])
C_BLUSH = np.array(rgb('f0b79a')[:3])


def head_angles(P):
    d = P - HC
    n = unit(d)
    az = np.degrees(np.arctan2(n[:, 0], -n[:, 1]))
    el = np.degrees(np.arcsin(np.clip(n[:, 2], -1, 1)))
    return az, el


def white_mask(P, jitter=0.0, rng=None):
    az, el = head_angles(P)
    az = np.abs(az)
    if rng is not None:
        az = az + rng.normal(size=len(az)) * jitter
        el = el + rng.normal(size=len(el)) * jitter
    w = fbm(P * 7.0, 2) * 5.0
    goggle = 1 - np.sqrt(((az - 29) / 31) ** 2 + ((el - 6) / 33) ** 2)
    cheek = 1 - np.sqrt(((az - 18) / 50) ** 2 + ((el + 30) / 36) ** 2)
    m = np.maximum(goggle, cheek) * 30 + w
    return sstep(-2.2, 2.2, m) * sstep(0.80, 1.02, P[:, 2])


def color_at(P, rng=None):
    jit = 1.1 if rng is not None else 0
    wm = white_mask(P, jit, rng)
    az, el = head_angles(P)
    n = fbm(P * 2.2 + 5, 3)
    front = sstep(0.30, -0.35, P[:, 1] + 0.10 * n)  # 1 at belly
    bz = P[:, 2] + (rng.normal(size=len(P)) * 0.018 if rng is not None else 0) + 0.035 * fbm(P * 5, 2)
    body = lerp(C_BACK, C_GREY, sstep(-0.5, 0.5, n)[:, None])
    body = lerp(body, C_BELLY, (front * 0.92)[:, None])
    back = np.abs(az) / 180
    capline = 1.085 + 0.05 * back - 0.02 * np.cos(np.radians(az))
    cap = sstep(capline - 0.035, capline + 0.035, bz)
    col = lerp(body, C_CAP, cap[:, None])
    # pale throat: white mask melts into the belly
    throat = sstep(70, 20, np.abs(az)) * sstep(1.24, 1.02, P[:, 2]) * sstep(0.35, 1.02, P[:, 2])
    col = lerp(col, lerp(C_BELLY, C_WHITE, 0.5), (throat * 0.95)[:, None])
    col = lerp(col, C_WHITE, wm[:, None])
    hp = P.copy(); hp[:, 0] = np.abs(hp[:, 0])
    bl = np.exp(-(np.linalg.norm(hp - np.array([0.315, -0.42, 1.265]), axis=1) / 0.095) ** 2)
    col = lerp(col, C_BLUSH, (bl * 0.55 * wm)[:, None])
    return col


# ------------------------------------------------------------------ materials
def fur_mat(name='Fur', rough=0.42, rad=0.62, coat=0.0, gain=1.0):
    m, t = new_mat(name)
    out = t.n('ShaderNodeOutputMaterial')
    col = t.n('ShaderNodeAttribute', {'attribute_name': 'col'}).outputs['Color']
    hi = t.n('ShaderNodeHairInfo')
    shade = t.maprange(hi.outputs['Intercept'], 0.0, 0.75, 0.62, 1.0)
    rnd = t.maprange(hi.outputs['Random'], 0, 1, 0.84 * gain, 1.10 * gain, smooth=False)
    k = t.math('MULTIPLY', shade, rnd)
    c = t.vmath('SCALE', col, scale=k)
    h = t.n('ShaderNodeBsdfHairPrincipled', {'parametrization': 'COLOR'})
    t.set(h, 'Color', c)
    h.inputs['Roughness'].default_value = rough
    h.inputs['Radial Roughness'].default_value = rad
    h.inputs['Coat'].default_value = coat
    h.inputs['Random Roughness'].default_value = 0.15
    t.link(h, out.inputs['Surface'])
    return m


def skin_mat():
    m, t = new_mat('SkinUnderFur')
    out = t.n('ShaderNodeOutputMaterial')
    col = t.n('ShaderNodeAttribute', {'attribute_name': 'col'}).outputs['Color']
    c = t.vmath('SCALE', col, scale=0.80)
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.9)
    p.inputs['Specular IOR Level'].default_value = 0.1
    t.set(p, 'Base Color', c)
    t.link(p, out.inputs['Surface'])
    return m


def eye_mat():
    """Sclera + iris with radial fibres; polar coords around local -Y."""
    m, t = new_mat('EyeBall')
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeAttribute', {'attribute_name': 'epos'}).outputs['Vector']
    sx = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    x, y, z = sx.outputs[0], sx.outputs[1], sx.outputs[2]
    r = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', x, x), t.math('MULTIPLY', z, z)))  # 0..1 in eyeball radii
    ang = t.math('ARCTAN2', z, x)
    ca, sa = t.math('COSINE', ang), t.math('SINE', ang)
    cv = t.n('ShaderNodeCombineXYZ'); t.set(cv, 0, ca); t.set(cv, 1, sa); t.set(cv, 2, t.math('MULTIPLY', r, 0.55))
    fib = t.noise(cv, 15.0, 7.0, 0.62).outputs[0]
    cv2 = t.n('ShaderNodeCombineXYZ'); t.set(cv2, 0, ca); t.set(cv2, 1, sa); t.set(cv2, 2, t.math('MULTIPLY', r, 2.2))
    fib2 = t.noise(cv2, 5.0, 5.0, 0.6).outputs[0]
    IR, PR = IRIS, PUPIL
    ir = t.maprange(r, PR, IR, 0.0, 1.0, smooth=False)
    wob = t.math('ADD', ir, t.math('MULTIPLY', t.math('SUBTRACT', fib2, 0.5), 0.35))
    base = t.ramp(wob, [(0.0, rgb('5a2a0c')[:3]), (0.22, rgb('b5661c')[:3]), (0.52, rgb('8a4412')[:3]), (0.80, rgb('4a210b')[:3]), (1.0, rgb('150a06')[:3])])
    streak = t.maprange(fib, 0.38, 0.68, 0.45, 2.1)
    iris = t.vmath('SCALE', base, scale=streak)
    collar = t.math('MULTIPLY', t.maprange(ir, 0.10, 0.30), t.maprange(ir, 0.52, 0.28))
    iris = t.mix(t.math('MULTIPLY', collar, t.maprange(fib, 0.40, 0.62)), iris, rgb('f2a94a'))
    limb = t.maprange(r, IR - 0.085, IR - 0.005)
    iris = t.mix(limb, iris, (0.006, 0.004, 0.004, 1))
    pup = t.maprange(t.math('ADD', r, t.math('MULTIPLY', t.math('SUBTRACT', fib2, 0.5), 0.02)), PR + 0.012, PR - 0.012)
    iris = t.mix(pup, iris, (0.0015, 0.0013, 0.0018, 1))
    # sclera: warm white, pinker to the corners, faint veins
    vn = t.noise(tc, 9.0, 6.0, 0.65, dist=1.2).outputs[0]
    vein = t.math('MULTIPLY', t.maprange(t.math('ABSOLUTE', t.math('SUBTRACT', vn, 0.5)), 0.022, 0.0), t.maprange(r, 0.80, 1.0, 0, 0.16))
    scl = t.mix(t.maprange(r, 0.72, 1.0, 0.0, 0.55), rgb('ece7e0'), rgb('c9aea4'))
    scl = t.mix(vein, scl, rgb('a5483f'))
    inside = t.maprange(r, IR + 0.012, IR - 0.012)
    front = t.math('LESS_THAN', y, 0.0)
    inside = t.math('MULTIPLY', inside, front)
    col = t.mix(inside, scl, iris)
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.42)
    t.set(p, 'Base Color', col)
    p.inputs['Subsurface Weight'].default_value = 0.0
    p.inputs['Specular IOR Level'].default_value = 0.0
    # tiny self-lit lift in the iris so eyes never go dead in the storm
    em = t.n('ShaderNodeValue'); em.name = 'IRIS_LIFT'; em.outputs[0].default_value = 0.05
    t.set(p, 'Emission Color', iris)
    t.set(p, 'Emission Strength', t.math('MULTIPLY', inside, em.outputs[0]))
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.25; bm.inputs['Distance'].default_value = 0.004
    t.set(bm, 'Height', t.math('MULTIPLY', fib, inside))
    t.link(bm, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


def cornea_mat():
    m, t = new_mat('Cornea')
    out = t.n('ShaderNodeOutputMaterial')
    fr = t.n('ShaderNodeFresnel'); fr.inputs['IOR'].default_value = 1.42
    gl = t.n('ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value = 0.035
    gl.inputs['Color'].default_value = (1, 1, 1, 1)
    tr = t.n('ShaderNodeBsdfTransparent')
    mx = t.n('ShaderNodeMixShader')
    f = t.math('ADD', t.math('MULTIPLY', fr.outputs[0], 1.15), 0.012)
    t.link(f, mx.inputs[0]); t.link(tr, mx.inputs[1]); t.link(gl, mx.inputs[2])
    t.link(mx, out.inputs['Surface'])
    return m


def beak_mat():
    m, t = new_mat('Beak')
    out = t.n('ShaderNodeOutputMaterial')
    pos = t.n('ShaderNodeAttribute', {'attribute_name': 'rpos'}).outputs['Vector']
    inner = t.n('ShaderNodeAttribute', {'attribute_name': 'inner'}).outputs['Fac']
    along = t.n('ShaderNodeAttribute', {'attribute_name': 'along'}).outputs['Fac']
    n1 = t.noise(pos, 26, 6, 0.6).outputs[0]
    st = t.vmath('MULTIPLY', pos, (60, 9, 60))
    n2 = t.noise(st, 2.2, 5, 0.6).outputs[0]
    c = t.mix(t.maprange(n1, 0.3, 0.7), rgb('262428'), rgb('3a353a'))
    c = t.mix(t.math('MULTIPLY', t.maprange(along, 0.50, 1.0), 0.55), c, rgb('4a4146'))
    c = t.mix(t.math('MULTIPLY', t.maprange(n2, 0.55, 0.75), 0.25), c, rgb('575059'))
    c = t.mix(inner, c, rgb('b4525a'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', c)
    t.set(p, 'Roughness', t.maprange(n1, 0.2, 0.8, 0.30, 0.50))
    p.inputs['Coat Weight'].default_value = 0.35; p.inputs['Coat Roughness'].default_value = 0.22
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.45; bm.inputs['Distance'].default_value = 0.006
    t.set(bm, 'Height', t.math('ADD', n2, t.math('MULTIPLY', n1, 0.5)))
    t.link(bm, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


def foot_mat():
    m, t = new_mat('Foot')
    out = t.n('ShaderNodeOutputMaterial')
    pos = t.n('ShaderNodeAttribute', {'attribute_name': 'rpos'}).outputs['Vector']
    claw = t.n('ShaderNodeAttribute', {'attribute_name': 'claw'}).outputs['Fac']
    v = t.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'}); t.set(v, 'Vector', pos); v.inputs['Scale'].default_value = 34
    edge = t.maprange(v.outputs['Distance'], 0.0, 0.12)
    n1 = t.noise(pos, 14, 5, 0.6).outputs[0]
    c = t.mix(t.maprange(n1, 0.3, 0.7), rgb('3b3840'), rgb('57525a'))
    c = t.mix(t.math('MULTIPLY', t.math('SUBTRACT', 1.0, edge), 0.6), c, rgb('1f1d22'))
    c = t.mix(claw, c, rgb('1b191c'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', c)
    t.set(p, 'Roughness', t.mix(claw, (0.55, 0.55, 0.55, 1), (0.25, 0.25, 0.25, 1)))
    p.inputs['Subsurface Weight'].default_value = 0.0
    p.inputs['Coat Weight'].default_value = 0.15; p.inputs['Coat Roughness'].default_value = 0.35
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.5; bm.inputs['Distance'].default_value = 0.005
    t.set(bm, 'Height', t.math('MULTIPLY', edge, t.math('SUBTRACT', 1.0, claw)))
    t.link(bm, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


def lid_mat():
    m, t = new_mat('Lid')
    out = t.n('ShaderNodeOutputMaterial')
    e = t.n('ShaderNodeAttribute', {'attribute_name': 'edge'}).outputs['Fac']
    pos = t.n('ShaderNodeAttribute', {'attribute_name': 'rpos'}).outputs['Vector']
    n1 = t.noise(pos, 40, 5, 0.6).outputs[0]
    c = t.mix(t.maprange(n1, 0.3, 0.7), rgb('cfc3b8'), rgb('e6dccf'))
    c = t.mix(e, c, rgb('17151a'))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.5)
    t.set(p, 'Base Color', c)
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.2; bm.inputs['Distance'].default_value = 0.003
    t.set(bm, 'Height', n1); t.link(bm, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


# ------------------------------------------------------------------ GN: attach + wind + puff
def fur_gn():
    ng = bpy.data.node_groups.new('FurDeform', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for nm, d in (('WindX', 0.0), ('WindY', 0.0), ('WindZ', 0.0), ('Flutter', 0.0), ('Time', 0.0), ('Puff', 0.0),
                  ('TuftX', 0.0), ('TuftY', 0.0), ('TuftZ', 0.0)):
        s = ng.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocketFloat'); s.default_value = d
    t = NT(ng)
    gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')
    dc = t.n('GeometryNodeDeformCurvesOnSurface')
    t.link(gi.outputs['Geometry'], dc.inputs[0])

    def named(n, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ
        nd.inputs['Name'].default_value = n
        return nd.outputs['Attribute']
    wt = named('tipw')       # 0 root..1 tip, squared * strand length
    tuft = named('tuftw')
    nd = t.n('ShaderNodeCombineXYZ'); t.set(nd, 0, gi.outputs['WindX']); t.set(nd, 1, gi.outputs['WindY']); t.set(nd, 2, gi.outputs['WindZ'])
    wind = nd.outputs[0]
    nd = t.n('ShaderNodeCombineXYZ'); t.set(nd, 0, gi.outputs['TuftX']); t.set(nd, 1, gi.outputs['TuftY']); t.set(nd, 2, gi.outputs['TuftZ'])
    tv = nd.outputs[0]
    pos = t.n('GeometryNodeInputPosition').outputs[0]
    rootp = named('rroot', 'FLOAT_VECTOR')
    # travelling gust noise, sampled at strand root so each lock moves as one
    sh = t.vmath('SCALE', wind, scale=t.math('MULTIPLY', gi.outputs['Time'], -5.5))
    q = t.vmath('ADD', rootp, sh)
    nz = t.n('ShaderNodeTexNoise', {'noise_dimensions': '4D'})
    t.set(nz, 'Vector', q); nz.inputs['Scale'].default_value = 2.4; nz.inputs['Detail'].default_value = 1.5
    t.set(nz, 'W', t.math('MULTIPLY', gi.outputs['Time'], 1.3))
    cen = t.vmath('SUBTRACT', nz.outputs['Color'], (0.5, 0.5, 0.5))
    flut = t.vmath('SCALE', cen, scale=gi.outputs['Flutter'])
    gust = t.vmath('SCALE', wind, scale=t.math('ADD', 0.45, t.math('MULTIPLY', nz.outputs[0], 1.1)))
    off = t.vmath('ADD', flut, gust)
    off = t.vmath('SCALE', off, scale=wt)
    off2 = t.vmath('SCALE', tv, scale=tuft)
    off = t.vmath('ADD', off, off2)
    sp = t.n('GeometryNodeSetPosition')
    t.link(dc.outputs[0], sp.inputs['Geometry']); t.link(off, sp.inputs['Offset'])
    # puff: raise strands along surface normal (named 'rn' is rest normal, good enough on body)
    rn = named('rn', 'FLOAT_VECTOR')
    sp2 = t.n('GeometryNodeSetPosition')
    po = t.vmath('SCALE', rn, scale=t.math('MULTIPLY', gi.outputs['Puff'], wt))
    t.link(sp.outputs[0], sp2.inputs['Geometry']); t.link(po, sp2.inputs['Offset'])
    t.link(sp2.outputs[0], go.inputs[0])
    return ng


def add_fur(name, surf_ob, S, P, N, uv, pts, rad_root, rad_tip, col, mat, ng, coll, tuftw=None, K=6):
    n = len(P)
    t = np.linspace(0, 1, K)
    prof = rad_tip + (rad_root - rad_tip) * (1 - t) ** 0.75
    prof = np.where(t < 0.25, prof, prof)
    rr = np.broadcast_to(np.asarray(rad_root, float), (n,)) / rad_root if np.ndim(rad_root) == 0 else np.ones(n)
    rng = np.random.default_rng(5)
    radius = prof[None, :] * rr[:, None] * (0.8 + 0.45 * rng.random(n))[:, None]
    L = np.linalg.norm(np.diff(pts, axis=1), axis=2).sum(1)
    tipw = (t[None, :] ** 1.7) * L[:, None] / 0.13
    tw = (t[None, :] ** 1.5) * (tuftw[:, None] if tuftw is not None else 0)
    tw = np.broadcast_to(tw, (n, K))
    c4 = np.concatenate([col, np.ones((n, 1))], 1)
    ob = curves_obj(name, pts, radius, surf_ob, uv, {
        'col': ('FLOAT_COLOR', 'CURVE', c4),
        'tipw': ('FLOAT', 'POINT', tipw),
        'tuftw': ('FLOAT', 'POINT', tw),
        'rroot': ('FLOAT_VECTOR', 'CURVE', P),
        'rn': ('FLOAT_VECTOR', 'CURVE', N)}, mat, coll)
    md = ob.modifiers.new('FurDeform', 'NODES'); md.node_group = ng
    return ob


# ------------------------------------------------------------------ build
def build(dens=1.0):
    sc = bpy.context.scene
    coll = bpy.data.collections.new('CHICK'); sc.collection.children.link(coll)
    M = dict(skin=skin_mat(), eye=eye_mat(), cornea=cornea_mat(), beak=beak_mat(), foot=foot_mat(), lid=lid_mat(),
             fur=fur_mat('FurBody', 0.40, 0.62), furF=fur_mat('FurFace', 0.46, 0.68))
    ng = fur_gn()
    obs = {}

    # ---------------- body
    V, F, UV = sdf_mesh(f_body, (0, 0, 1.06), n=72, rmax=1.4, relax=160)
    V = carve_sockets(V)
    body = mesh_obj('Body', V, F, UV, coll=coll, mats=[M['skin']])
    c = color_at(V)
    mq = (V - BK - np.array([0, 0, 0.006])) / np.array([0.072, 0.2, 0.026])
    mk = sstep(1.10, 0.85, np.linalg.norm(mq[:, [0, 2]], axis=1)) * (V[:, 1] < -0.40)
    c = lerp(c, np.array(rgb('6a1f2a')[:3]), mk[:, None])
    point_attr(body.data, 'col', np.concatenate([c, np.ones((len(c), 1))], 1), 'FLOAT_COLOR')
    obs['body'] = body
    S = Surf(V, F, UV)

    # ---------------- shape keys (deltas in rest space)
    N0 = S.N
    body.shape_key_add(name='Basis')

    def key(name, D):
        k = body.shape_key_add(name=name, from_mix=False)
        k.data.foreach_set('co', (V + D).astype(np.float32).ravel())
        k.slider_min = -1.0; k.slider_max = 1.5
        k.value = 0
    az, el = head_angles(V)
    z = V[:, 2]
    bodyw = sstep(1.25, 0.75, z) * sstep(0.08, 0.35, z)
    key('inhale', N0 * (bodyw * 0.030)[:, None])
    key('puff', N0 * (sstep(1.2, 0.8, z) * 0.035)[:, None])
    # sit: body lowers & spreads like a soft bean bag
    zz = z.copy()
    D = np.zeros_like(V)
    low = sstep(1.05, 0.10, zz)
    rad = unit(np.stack([V[:, 0], V[:, 1], 0 * zz], -1))
    D += rad * (0.120 * np.exp(-((zz - 0.38) / 0.24) ** 2))[:, None]
    key('sit', D)
    for sn, s in SIDES:
        e = eye_c(s)
        a_ = unit(eye_ax(s)); dv_ = V - e; dp_ = dv_ @ a_
        rim_ = np.linalg.norm(dv_ - dp_[:, None] * a_, axis=1) - OPEN * ER
        safe = sstep(0.004, 0.085, rim_)
        top = e + np.array([0.0, -0.05, 0.20])
        d = np.linalg.norm((V - top) / np.array([0.17, 0.2, 0.11]), axis=1)
        w = np.exp(-d ** 2) * safe
        key('browUp_' + sn, w[:, None] * (np.array([0, -0.016, 0.062])))
        key('browDn_' + sn, w[:, None] * (np.array([0, -0.030, -0.030])))
        inn = e + np.array([-0.10 * s, -0.06, 0.185])
        d = np.linalg.norm((V - inn) / np.array([0.10, 0.2, 0.10]), axis=1)
        wi = np.exp(-d ** 2) * safe
        outr = e + np.array([0.13 * s, -0.0, 0.16])
        d = np.linalg.norm((V - outr) / np.array([0.11, 0.2, 0.10]), axis=1)
        wo = np.exp(-d ** 2) * safe
        key('browSad_' + sn, wi[:, None] * np.array([-0.014 * s, -0.034, 0.066]) + wo[:, None] * np.array([0, -0.006, -0.030]))
        ck = e + np.array([0.075 * s, -0.07, -0.185])
        d = np.linalg.norm((V - ck) / np.array([0.15, 0.2, 0.10]), axis=1)
        wc = np.exp(-d ** 2) * safe
        sq = e + np.array([0.012 * s, -0.10, -0.185])
        d = np.linalg.norm((V - sq) / np.array([0.175, 0.22, 0.088]), axis=1)
        key('squint_' + sn, (np.exp(-d ** 2.4) * sstep(-0.10, 0.02, (V - e) @ a_))[:, None] * np.array([0.0, -0.066, 0.062]))
        key('cheek_' + sn, wc[:, None] * np.array([0.020 * s, -0.052, 0.050]))

    # ---------------- fur: body + head in one groom
    rng = np.random.default_rng(42)
    NB = int(140000 * dens)

    def dens_fn(P):
        head = sstep(1.0, 1.25, P[:, 2])
        face = white_mask(P)
        near = np.zeros(len(P))
        for _, s_ in SIDES:
            dv = P - eye_c(s_); a = unit(eye_ax(s_)); dp = dv @ a
            rho = np.linalg.norm(dv - dp[:, None] * a, axis=1) - OPEN * ER
            near = np.maximum(near, np.where(dp > -0.12, np.exp(-(np.maximum(rho, 0) / 0.045) ** 2), 0))
        return (1.0 + 0.9 * head + 1.5 * face + 3.0 * near) * (0.35 + 0.65 * sstep(0.10, 0.22, P[:, 2]))
    P, N, uv = S.sample(NB, dens_fn, rng)
    keep = np.ones(len(P), bool)
    rl = ER * 1.095
    for sn, s in SIDES:
        e = eye_c(s); a = unit(eye_ax(s))
        dv = P - e
        dp = dv @ a
        rho = np.linalg.norm(dv - dp[:, None] * a, axis=1)
        keep &= ~((rho < OPEN * ER) & (dp > -0.02))
    bq = (P - BK) / np.where(P[:, 2:3] > BK[2], np.array([[0.078, 0.2, 0.050]]), np.array([[0.066, 0.2, 0.026]]))
    keep &= ~((np.linalg.norm(bq[:, [0, 2]], axis=1) < 0.92) & (P[:, 1] < -0.40))
    P, N, uv = P[keep], N[keep], uv[keep]
    n = len(P)
    az, el = head_angles(P)
    z = P[:, 2]
    headw = sstep(1.02, 1.28, z)
    wm = white_mask(P)
    # length map
    L = lerp(0.150, 0.088, headw)
    L = lerp(L, 0.052, wm * sstep(0.95, 1.15, z))
    L *= lerp(1.0, 0.8, sstep(0.30, 0.10, z))
    eyed = np.full(n, 9.0)
    for sn, s in SIDES:
        dv = P - eye_c(s); a = unit(eye_ax(s)); dp = dv @ a
        rho = np.linalg.norm(dv - dp[:, None] * a, axis=1) - OPEN * ER
        eyed = np.minimum(eyed, np.where(dp > -0.12, rho, 9.0))
    L *= lerp(0.62, 1.0, sstep(0.0, 0.085, eyed))
    bd = np.linalg.norm((P - BK) / np.array([1.0, 1.0, 0.8]), axis=1)
    L *= lerp(0.36, 1.0, sstep(0.075, 0.20, bd))
    # flow map
    down = np.array([0, 0.10, -1.0])
    out_b = unit(P - (BK + np.array([0, 0.16, 0.06])))
    flow = lerp(np.broadcast_to(down, P.shape), out_b, (headw)[:, None])
    sweep = np.array([0, 0.9, 0.1])
    flow = flow + sweep * (headw * sstep(20, 70, el))[:, None]
    for sn, s in SIDES:
        e = eye_c(s)
        dv = P - e
        a = unit(eye_ax(s))
        dp = dv @ a
        dist = np.linalg.norm(dv - dp[:, None] * a, axis=1) - OPEN * ER
        w = sstep(0.11, 0.0, dist) * (dp > -0.12)
        rad_ = dv - (dv @ a)[:, None] * a
        flow = lerp(flow, unit(rad_), w[:, None])
    flow = unit(flow)
    lean = lerp(0.52, 0.64, headw)
    lean = lerp(lean, 0.74, wm)
    lean = lerp(0.80, lean, sstep(0.0, 0.06, eyed))
    cl = lerp(1.0, 0.55, wm)
    pts = groom(P, N, flow, L, lean, K=5, curl=0.13, clump=0.20, clump_n=int(4200), clump_pow=1.5, clump2=0.34,
                clump2_n=int(24000), rand_dir=0.21, rand_len=0.34, droop=0.12, seed=7)
    col = color_at(P, rng)
    # crown tuft : a few soft long plumes
    topc = np.array([0.0, 0.01, 1.905])
    tw = np.exp(-(np.linalg.norm((P - topc) / np.array([0.07, 0.09, 0.2]), axis=1)) ** 2)
    fur = add_fur('FurBody', body, S, P, N, uv, pts, 0.00190, 0.00038, col, M['fur'], ng, coll, tuftw=tw * 0.25, K=5)
    obs['fur'] = fur
    # dedicated plume strands
    rs = np.random.default_rng(77)
    plume_pts, plume_roots = [], []
    seeds = [(-0.016, 0.010, -0.42, 0.25, 260), (0.006, -0.012, 0.10, 0.33, 380), (0.024, 0.016, 0.62, 0.23, 240), (0.012, 0.045, 0.28, 0.19, 200), (-0.010, 0.050, -0.20, 0.18, 200)]
    tri_c = S.cent
    for (sx, sy, ang, ln, m_) in seeds:
        rp = np.array([sx, 0.01 + sy, 1.9]) + rs.normal(size=(m_, 3)) * np.array([0.013, 0.013, 0])
        rp = project_sdf(f_body, rp, 8)
        ts = np.linspace(0, 1, 9)
        dir0 = unit(np.array([math.sin(ang) * 0.6, 0.15, 1.0]))
        dir1 = unit(np.array([math.sin(ang) * 1.6, 0.95, -0.55]))
        spread = rs.normal(size=(m_, 3)) * 0.0085
        ll = ln * (0.72 + 0.36 * rs.random(m_))
        Pp = np.zeros((m_, 9, 3)); cur = rp.copy(); Pp[:, 0] = cur
        for k in range(1, 9):
            u = (ts[k] + ts[k - 1]) / 2
            d = unit(dir0 * (1 - u) ** 1.2 + dir1 * u ** 1.3)
            cur = cur + d * (ll * (ts[k] - ts[k - 1]))[:, None]
            belly_ = math.sin(math.pi * ts[k] ** 0.8)
            cen_ = rp.mean(0) + (cur - rp).mean(0)
            Pp[:, k] = cen_ + (cur - cen_) * (1 - 0.45 * ts[k]) + spread * belly_ * (1 + 0.8 * ts[k])
        plume_pts.append(Pp); plume_roots.append(rp)
    pp = np.concatenate(plume_pts); rp = np.concatenate(plume_roots)
    # nearest triangle uv for roots
    ti = knn_idx(S.cent, rp)
    puv = S.TUV[ti].mean(1)
    pp = pp + (S.cent[ti] - pp[:, 0])[:, None, :] * np.linspace(1, 0, 9)[None, :, None]
    pN = unit(S.N[S.T[ti]].mean(1))
    pc = lerp(C_CAP, C_GREY, 0.10 + 0.35 * rs.random((len(rp), 1)) ** 2)
    tl = np.ones(len(rp)) * 1.0
    obs['tuft'] = add_fur('FurTuft', body, S, rp, pN, puv, pp, 0.0020, 0.0005, pc, M['fur'], ng, coll, tuftw=tl, K=9)

    # ---------------- eyes + lids
    Ev, Ef, _ = quadsphere(40)
    for sn, s in SIDES:
        e = eye_c(s)
        # iris bowl: push in the iris region (concave dish) for real parallax
        Q = Ev.copy()
        # rotate quadsphere so a face centre looks to -Y already (cube-sphere is axis aligned)
        r = np.sqrt(Q[:, 0] ** 2 + Q[:, 2] ** 2)
        front = Q[:, 1] < 0
        IR = IRIS
        yy = Q[:, 1].copy()
        rim = -math.sqrt(1 - IR * IR)
        dish = rim + 0.17 * (1 - (np.minimum(r, IR) / IR) ** 2)
        w = sstep(IR + 0.015, IR - 0.05, r) * front
        Qd = Q.copy(); Qd[:, 1] = lerp(yy, dish, w)
        ob = mesh_obj('Eye_' + sn, Qd * ER, Ef, coll=coll, mats=[M['eye']])
        point_attr(ob.data, 'epos', Q, 'FLOAT_VECTOR')
        ob.location = e
        # cornea
        Qc = Q.copy()
        bulge = 0.014 * sstep(0.85, 0.0, r) * front
        Qc = Qc * (1.008 + bulge)[:, None]
        oc = mesh_obj('Cornea_' + sn, Qc * ER, Ef, coll=coll, mats=[M['cornea']])
        oc.location = e
        oc.visible_shadow = False; oc.visible_diffuse = False
        obs['eye_' + sn] = ob; obs['cornea_' + sn] = oc
        nr_, na_ = 14, 128
        pa_ = np.linspace(math.asin(0.835), math.asin(0.985), nr_)
        aa_ = np.linspace(0, 2 * math.pi, na_, endpoint=False)
        rr_ = 1.010 + 0.012 * np.sin(np.linspace(0.12, math.pi, nr_))
        RG = np.zeros((nr_, na_, 3))
        RG[..., 0] = (rr_ * np.sin(pa_))[:, None] * np.cos(aa_); RG[..., 2] = (rr_ * np.sin(pa_))[:, None] * np.sin(aa_); RG[..., 1] = -(rr_ * np.cos(pa_))[:, None]
        id_ = np.arange(nr_ * na_).reshape(nr_, na_); nx_ = np.roll(id_, -1, 1)
        FR = np.stack([id_[:-1], nx_[:-1], nx_[1:], id_[1:]], -1).reshape(-1, 4)
        VR = RG.reshape(-1, 3)
        if (vnormals(VR, FR) * VR).sum(1).mean() < 0: FR = FR[:, ::-1]
        ro = mesh_obj('EyeRing_' + sn, VR * ER, FR, coll=coll, mats=[M['lid']])
        point_attr(ro.data, 'edge', np.ones(len(VR))); point_attr(ro.data, 'rpos', VR, 'FLOAT_VECTOR')
        ro.location = e; ro.rotation_euler = (0, 0, s * EYAW); obs['ring_' + sn] = ro
        # lids
        for part, sg in (('U', 1), ('D', -1)):
            nx, nc = 96, 40
            chi = np.radians(np.linspace(-89.0, 89.0, nx))
            span = math.radians(118)
            Ro, Ri = 1.070, 1.030
            mid, half = (Ro + Ri) / 2, (Ro - Ri) / 2
            prof = []   # (psi offset, r unit in [-1,1], edgeweight)
            nb = nc // 2 - 4
            for k in range(nb):           # outer, back -> front
                u = k / (nb - 1)
                prof.append((span * (1 - u) ** 1.35 + half * 0.0, 1.0))
            for k in range(1, 8):         # rounded rim
                a_ = math.pi / 2 - math.pi * k / 8
                prof.append((-math.cos(a_) * half, math.sin(a_)))
            for k in range(nb):
                u = k / (nb - 1)
                prof.append((span * u ** 1.35, -1.0))
            prof = np.array(prof)
            mm = len(prof)
            G = np.zeros((nx, mm, 3)); ED = np.zeros((nx, mm)); GA = np.zeros((nx, mm, 3))
            for i, c_ in enumerate(chi):
                th = half * max(math.cos(c_), 0.0) ** 0.35
                psi = prof[:, 0] + half
                RR = mid + prof[:, 1] * th
                cc = math.cos(c_)
                pz = psi * sg
                G[i, :, 0] = RR * math.sin(c_)
                G[i, :, 1] = -RR * cc * np.cos(pz)
                G[i, :, 2] = RR * cc * np.sin(pz)
                ED[i] = sstep(0.150, 0.095, psi) if part == 'U' else sstep(0.095, 0.055, psi)
                pa = pz - math.radians(26) * math.sin(c_) ** 2
                GA[i, :, 0] = G[i, :, 0]
                GA[i, :, 1] = -RR * cc * np.cos(pa)
                GA[i, :, 2] = RR * cc * np.sin(pa)
            idx = np.arange(nx * mm).reshape(nx, mm)
            a = idx[:-1, :]; b = idx[1:, :]
            Fq = np.stack([a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]], -1).reshape(-1, 4)
            if sg < 0: Fq = Fq[:, ::-1]
            VV = G.reshape(-1, 3)
            uu = np.stack(np.meshgrid(np.linspace(0.02, 0.98, nx), np.linspace(0.02, 0.98, mm), indexing='ij'), -1).reshape(-1, 2)
            LUV = uu[Fq]
            nmid = vnormals(VV, Fq)
            test = (nmid[idx[nx // 2, 3]] * VV[idx[nx // 2, 3]]).sum()
            if test < 0:
                Fq = Fq[:, ::-1]; LUV = LUV[:, ::-1]
            lo = mesh_obj(f'Lid{part}_{sn}', VV * ER, Fq, LUV, coll=coll, mats=[M['lid']])
            point_attr(lo.data, 'edge', ED.reshape(-1))
            point_attr(lo.data, 'rpos', VV, 'FLOAT_VECTOR')
            lo.shape_key_add(name='Basis')
            ka = lo.shape_key_add(name='arch', from_mix=False); ka.slider_min = -2; ka.slider_max = 2; ka.value = 0
            ka.data.foreach_set('co', (GA.reshape(-1, 3) * ER).astype(np.float32).ravel())
            lo.location = e
            lo.rotation_euler = (0, 0, s * EYAW)
            obs[f'lid{part}_{sn}'] = lo
            # fuzz on lids
            SL = Surf(VV * ER, Fq, LUV)
            rgl = np.random.default_rng(3)
            edge_tri = ED.reshape(-1)[SL.T].max(1)
            outer = (np.linalg.norm(SL.cent, axis=1) > mid * ER) & (edge_tri < 0.35)
            xs = np.abs(SL.cent[:, 0]) / ER < 1.0
            outer &= xs
            dl = outer.astype(float)
            SLd = SL
            w_ = SL.area * dl; cdf = np.cumsum(w_); cdf /= cdf[-1]
            nl = int(5200 * dens)
            ti2 = np.searchsorted(cdf, (np.arange(nl) + rgl.random(nl)) / nl)
            r1 = np.sqrt(rgl.random(nl)); r2 = rgl.random(nl)
            bb = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], -1)
            LP = (SL.V[SL.T[ti2]] * bb[..., None]).sum(1)
            LN = unit((SL.N[SL.T[ti2]] * bb[..., None]).sum(1))
            Luv = (SL.TUV[ti2] * bb[..., None]).sum(1)
            fl = np.array([0, 0.3, 1.0 * sg])
            psi_ = np.abs(np.arctan2(LP[:, 2], -LP[:, 1]))
            lp = groom(LP, LN, np.broadcast_to(fl, LP.shape), lerp(0.024, 0.056, sstep(0.25, 1.0, psi_)), 0.76, K=4, curl=0.05, clump=0.15, clump_n=300,
                       clump2=0.25, clump2_n=1400, rand_dir=0.16, rand_len=0.25, seed=11)
            lc = np.broadcast_to(C_WHITE, (nl, 3)) * (0.92 + 0.08 * rgl.random((nl, 1)))
            obs[f'lidfur{part}_{sn}'] = add_fur(f'FurLid{part}_{sn}', lo, SL, LP, LN, Luv, lp, 0.0011, 0.0003, lc, M['furF'], ng, coll, K=4)

    # ---------------- beak
    Bv, Bf, _ = quadsphere(36)

    def mandible(up):
        Q = Bv.copy()
        L_, W_, H_ = (0.300, 0.090, 0.062) if up else (0.258, 0.076, 0.046)
        u = (1 - Q[:, 1]) / 2           # 0 base .. 1 tip
        x = Q[:, 0]; zc = Q[:, 2]
        tp = (1 - 0.62 * sstep(0.30, 1.0, u)) if up else (1 - 0.58 * sstep(0.3, 1.0, u))
        X = np.sign(x) * np.abs(x) ** 0.95 * W_ * tp
        flat = 0.16
        Z = np.where(zc > 0, zc, zc * flat) if up else np.where(zc < 0, zc, zc * flat)
        Z = Z * H_ * (1 - 0.45 * sstep(0.25, 1.0, u))
        Y = -u * L_
        if up:
            Z = Z - 0.030 * sstep(0.60, 1.0, u) ** 1.5 + 0.004
        else:
            Z = Z - 0.004 + 0.010 * sstep(0.35, 1.0, u)
        # gape line smiles up towards the cheeks
        Z = Z + 0.030 * (np.abs(X) / W_) ** 2 * sstep(0.62, 0.15, u)
        VB = np.stack([X, Y, Z], -1)
        inn = sstep(0.02, -0.20, zc) if up else sstep(-0.02, 0.20, zc)
        inn = inn * sstep(0.97, 0.80, np.sqrt(x ** 2 + 0 * u)) * sstep(1.0, 0.85, u)
        return VB, inn, u
    for up, nm in ((True, 'BeakU'), (False, 'BeakD')):
        VB, inn, u = mandible(up)
        bo = mesh_obj(nm, VB, Bf, coll=coll, mats=[M['beak']])
        point_attr(bo.data, 'inner', inn); point_attr(bo.data, 'along', u); point_attr(bo.data, 'rpos', VB, 'FLOAT_VECTOR')
        bo.location = BK + np.array([0, 0.085, 0.0])
        obs[nm] = bo

    mm_, tt_ = new_mat('Mouth')
    po = tt_.n('ShaderNodeOutputMaterial'); pp_ = tt_.n('ShaderNodeBsdfPrincipled', Roughness=0.35)
    pos_ = tt_.n('ShaderNodeAttribute', {'attribute_name': 'rpos'}).outputs['Vector']
    nn_ = tt_.noise(pos_, 45, 5, 0.6).outputs[0]
    tt_.set(pp_, 'Base Color', tt_.mix(tt_.maprange(nn_, 0.3, 0.7), rgb('a03a44'), rgb('c9626a')))
    pp_.inputs['Subsurface Weight'].default_value = 0.0
    pp_.inputs['Coat Weight'].default_value = 0.5; pp_.inputs['Coat Roughness'].default_value = 0.2
    bb_ = tt_.n('ShaderNodeBump'); bb_.inputs['Strength'].default_value = 0.4; bb_.inputs['Distance'].default_value = 0.003
    tt_.set(bb_, 'Height', nn_); tt_.link(bb_, pp_.inputs['Normal']); tt_.link(pp_, po.inputs['Surface'])
    Q = Bv.copy(); u = (1 - Q[:, 1]) / 2
    VT = np.stack([Q[:, 0] * 0.046 * (1 - 0.45 * u), -0.03 - u * 0.175, Q[:, 2] * 0.013 * (1 - 0.3 * u) + 0.006 - 0.010 * (1 - np.abs(Q[:, 0])) * (Q[:, 2] > 0)], -1)
    to = mesh_obj('Tongue', VT, Bf, coll=coll, mats=[mm_]); point_attr(to.data, 'rpos', VT, 'FLOAT_VECTOR')
    to.location = BK + np.array([0, 0.085, 0.002]); obs['Tongue'] = to
    md_, td_ = new_mat('Throat')
    od_ = td_.n('ShaderNodeOutputMaterial'); pd_ = td_.n('ShaderNodeBsdfPrincipled', Roughness=0.5)
    pd_.inputs['Base Color'].default_value = rgb('5a1c26'); td_.link(pd_, od_.inputs['Surface'])
    VH = Q * np.array([0.058, 0.080, 0.026])
    th = mesh_obj('Throat', VH, Bf, coll=coll, mats=[md_]); th.location = BK + np.array([0, 0.055, -0.004]); obs['Throat'] = th

    # ---------------- flippers
    def f_flip(p):
        q = p.copy()
        bendx = 0.10 * (np.clip(-q[..., 2], 0, 1)) ** 2
        q[..., 0] = (q[..., 0] + bendx * 0.6) * 2.9
        a = sd_cone_capsule(q, (0, 0.0, -0.06), (0, 0.015, -0.32), 0.095, 0.150)
        b = sd_cone_capsule(q, (0, 0.015, -0.32), (0, 0.060, -0.63), 0.150, 0.066)
        return smin(a, b, 0.08)
    Vf, Ff, UVf = sdf_mesh(f_flip, (0.0, 0.01, -0.26), n=32, rmax=0.8, relax=120)
    for sn, s in SIDES:
        Vs = Vf * np.array([-s, 1, 1])
        Fs, UVs = (Ff, UVf) if -s > 0 else (Ff[:, ::-1], UVf[:, ::-1])
        fo = mesh_obj('Flip_' + sn, Vs, Fs, UVs, coll=coll, mats=[M['skin']])
        obs['flip_' + sn] = fo
        SF = Surf(Vs, Fs, UVs)
        rgf = np.random.default_rng(21 if s > 0 else 22)
        nf = int(17000 * dens)
        PF, NF, uvF = SF.sample(nf, lambda P: np.ones(len(P)), rgf)
        outerw = sstep(-0.3, 0.5, NF[:, 0] * s)
        cf = lerp(lerp(C_BELLY, C_GREY, 0.45), lerp(C_BACK, C_CAP, 0.45), outerw[:, None])
        cf = lerp(cf, C_CAP, (sstep(-0.40, -0.62, PF[:, 2]) * 0.6)[:, None])
        cf = lerp(cf, lerp(C_GREY, C_BELLY, 0.35), (sstep(-0.30, -0.06, PF[:, 2]) * 0.85)[:, None])
        point_attr(fo.data, 'col', np.concatenate([np.broadcast_to(C_BACK, (len(Vs), 3)), np.ones((len(Vs), 1))], 1), 'FLOAT_COLOR')
        Lf = 0.066 * (1 - 0.40 * sstep(-0.3, -0.65, PF[:, 2])) + 0.030 * sstep(-0.22, -0.05, PF[:, 2])
        fp = groom(PF, NF, np.broadcast_to(np.array([0, 0.12, -1.0]), PF.shape), Lf, 0.86, K=5, curl=0.06, clump=0.34, clump_n=500,
                   clump2=0.3, clump2_n=2600, rand_dir=0.12, rand_len=0.25, seed=31)
        obs['flipfur_' + sn] = add_fur('FurFlip_' + sn, fo, SF, PF, NF, uvF, fp, 0.0016, 0.00035, cf, M['fur'], ng, coll, K=5)

    # ---------------- feet
    def f_foot(p):
        ankle = sd_cone_capsule(p, (0, 0.10, 0.20), (0, 0.05, 0.085), 0.070, 0.085)
        d = ankle
        for ang, ln in ((-30, 0.235), (0, 0.275), (30, 0.235)):
            a_ = math.radians(ang)
            tip = np.array([math.sin(a_) * ln, 0.03 - math.cos(a_) * ln, 0.044])
            mid_ = np.array([math.sin(a_) * ln * 0.45, 0.03 - math.cos(a_) * ln * 0.45, 0.070])
            toe = smin(sd_cone_capsule(p, (0, 0.04, 0.072), mid_, 0.060, 0.050), sd_cone_capsule(p, mid_, tip, 0.050, 0.046), 0.02)
            d = smin(d, toe, 0.030)
        web = sd_ellipsoid(p, (0, -0.045, 0.040), (0.105, 0.120, 0.026))
        d = smin(d, web, 0.03)
        heel = sd_sphere(p, (0, 0.115, 0.050), 0.046)
        d = smin(d, heel, 0.05)
        return smax(d, 0.004 - p[..., 2], 0.022)
    Vo, Fo, UVo = sdf_mesh(f_foot, (0, -0.02, 0.062), n=56, rmax=0.5, relax=140)
    for sn, s in SIDES:
        fo = mesh_obj('Foot_' + sn, Vo, Fo, UVo, coll=coll, mats=[M['foot']])
        point_attr(fo.data, 'rpos', Vo, 'FLOAT_VECTOR')
        point_attr(fo.data, 'claw', np.zeros(len(Vo)))
        obs['foot_' + sn] = fo
        for k, (ang, ln) in enumerate(((-30, 0.235), (0, 0.275), (30, 0.235))):
            a_ = math.radians(ang)
            Q = Bv.copy()
            u = (1 - Q[:, 1]) / 2
            rr_ = 0.0235 * np.sqrt(np.clip(1 - u ** 1.6, 0, 1))
            hyp = np.maximum(np.sqrt(Q[:, 0] ** 2 + Q[:, 2] ** 2), 1e-6)
            prof_ = np.sqrt(np.clip(1 - Q[:, 1] ** 2, 0, 1))
            X = Q[:, 0] * 0.024 * (1 - 0.60 * u); Zc = Q[:, 2] * 0.022 * (1 - 0.58 * u) - 0.015 * u ** 2
            Y = -u * 0.062
            VC = np.stack([X, Y, Zc], -1)
            co_, si_ = math.cos(a_), math.sin(a_)
            R = np.array([[co_, -si_, 0], [si_, co_, 0], [0, 0, 1]])
            VC = VC @ R.T
            base = np.array([math.sin(a_) * (ln + 0.018), 0.03 - math.cos(a_) * (ln + 0.018), 0.050])
            # rotate dir: toe direction is (sin, -cos)
            cl_ = mesh_obj(f'Claw_{sn}{k}', VC + base, Bf, coll=coll, mats=[M['foot']])
            point_attr(cl_.data, 'rpos', VC, 'FLOAT_VECTOR'); point_attr(cl_.data, 'claw', np.ones(len(VC)))
            obs[f'claw_{sn}{k}'] = cl_
    obs['coll'] = coll; obs['ng'] = ng; obs['mats'] = M
    rig(obs)
    return obs


# ------------------------------------------------------------------ rig
def rig(obs):
    coll = obs['coll']
    arm = bpy.data.armatures.new('ChickRig')
    ao = bpy.data.objects.new('ChickRig', arm); coll.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones

    def bone(n, h, t, par=None, inh='FULL'):
        b = eb.new(n); b.head = h; b.tail = t; b.roll = 0
        if par: b.parent = eb[par]
        b.use_deform = True
        b.inherit_scale = inh
        return b
    bone('root', (0, 0, 0), (0, 0.3, 0))
    bone('squash', (0, 0, 0), (0, 0, 0.2), 'root')
    bone('body', (0, 0, 0.22), (0, 0, 0.72), 'squash')
    bone('chest', (0, 0, 0.78), (0, 0, 1.10), 'body')
    bone('head', (0, 0.02, 1.16), (0, 0.02, 1.96), 'chest')
    for sn, s in SIDES:
        e = Vector(eye_c(s)); ax = Vector(unit(eye_ax(s)))
        bone('eye_' + sn, e, e + Vector((0, -0.25, 0)), 'head')
        bone('socket_' + sn, e, e + Vector((math.sin(s * EYAW), -math.cos(EYAW), 0)) * 0.22, 'head')
        bone('lidU_' + sn, e, e + Vector((math.sin(s * EYAW), -math.cos(EYAW), 0)) * 0.20, 'socket_' + sn)
        bone('lidD_' + sn, e, e + Vector((math.sin(s * EYAW), -math.cos(EYAW), 0)) * 0.18, 'socket_' + sn)
    bk = Vector(BK + np.array([0, 0.085, 0]))
    bone('beakU', bk, bk + Vector((0, -0.2, 0)), 'head')
    bone('jaw', bk + Vector((0, 0.01, 0)), bk + Vector((0, -0.17, 0)), 'head')
    for sn, s in SIDES:
        sh = Vector((s * 0.488, -0.015, 0.985))
        out = math.radians(21)
        d = Vector((s * math.sin(out), 0.0, -math.cos(out)))
        p = sh
        prev = 'chest'
        for k, ln in enumerate((0.22, 0.22, 0.24)):
            bone(f'flip{k + 1}_{sn}', p, p + d * ln, prev); prev = f'flip{k + 1}_{sn}'; p = p + d * ln
        bone('foot_' + sn, (s * 0.205, -0.06, 0.0), (s * 0.205, -0.06, 0.15), 'root')
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ao.pose.bones:
        pb.rotation_mode = 'XYZ' if pb.name not in () else 'XYZ'
    obs['rig'] = ao

    def weights(ob, W):
        for nm, w in W.items():
            vg = ob.vertex_groups.new(name=nm)
            idx = np.nonzero(w > 1e-4)[0]
            q = np.round(w * 400) / 400
            for val in np.unique(q[idx]):
                vg.add([int(i) for i in idx[q[idx] == val]], float(val), 'REPLACE')
        md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = ao
        md.use_deform_preserve_volume = True

    body = obs['body']
    n = len(body.data.vertices)
    co = np.zeros(n * 3, np.float32); body.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    z = co[:, 2]
    wh = sstep(0.98, 1.24, z)
    wc = sstep(0.55, 1.02, z) * (1 - wh)
    wb = 1 - wh - wc
    weights(body, {'body': wb, 'chest': wc, 'head': wh})
    for nm in ('body', 'fur', 'tuft', 'flip_L', 'flip_R', 'flipfur_L', 'flipfur_R'):
        obs[nm].parent = ao

    def parent_bone(ob, b):
        mw = ob.matrix_world.copy()
        loc, rot, scl = ob.location.copy(), ob.rotation_euler.copy(), ob.scale.copy()
        M_ = Matrix.LocRotScale(loc, rot, scl)
        ob.parent = ao; ob.parent_type = 'BONE'; ob.parent_bone = b
        bl = ao.data.bones[b]
        bm = bl.matrix_local @ Matrix.Translation((0, bl.length, 0))
        ob.matrix_parent_inverse = bm.inverted()
    for sn, s in SIDES:
        parent_bone(obs['eye_' + sn], 'eye_' + sn)
        parent_bone(obs['cornea_' + sn], 'eye_' + sn)
        parent_bone(obs['ring_' + sn], 'head')
        parent_bone(obs['lidU_' + sn], 'lidU_' + sn)
        parent_bone(obs['lidD_' + sn], 'lidD_' + sn)
        for part in 'UD':
            fo = obs[f'lidfur{part}_{sn}']
            fo.parent = obs[f'lid{part}_{sn}']
    parent_bone(obs['BeakU'], 'beakU'); parent_bone(obs['BeakD'], 'jaw'); parent_bone(obs['Tongue'], 'jaw'); parent_bone(obs['Throat'], 'head')
    for sn, s in SIDES:
        fo = obs['flip_' + sn]
        n = len(fo.data.vertices)
        co = np.zeros(n * 3, np.float32); fo.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        t = -co[:, 2]
        # place in world rest
        R = Matrix.Rotation(-s * math.radians(21), 4, 'Y')
        Rn = np.array(R.to_3x3())
        cw = co @ Rn.T + np.array([s * 0.488, -0.015, 0.985])
        fo.data.vertices.foreach_set('co', cw.astype(np.float32).ravel())
        hf = obs['flipfur_' + sn]
        hp = hf.data.attributes['position']
        m_ = len(hp.data); a = np.zeros(m_ * 3, np.float32); hp.data.foreach_get('vector', a); a = a.reshape(-1, 3)
        a = a @ Rn.T + np.array([s * 0.488, -0.015, 0.985]); hp.data.foreach_set('vector', a.astype(np.float32).ravel())
        w2 = sstep(0.12, 0.34, t); w3 = sstep(0.34, 0.56, t)
        weights(fo, {f'flip1_{sn}': 1 - w2, f'flip2_{sn}': w2 - w3, f'flip3_{sn}': w3})
        ft = obs['foot_' + sn]
        ft.location = (s * 0.205, -0.06, 0.0); ft.rotation_euler = (0, 0, s * math.radians(9))
        parent_bone(ft, 'foot_' + sn)
        for k in range(3):
            c_ = obs[f'claw_{sn}{k}']
            c_.location = ft.location; c_.rotation_euler = ft.rotation_euler
            parent_bone(c_, 'foot_' + sn)
    return ao


def set_fur(obs, **kw):
    """Set GN inputs on all furs."""
    ng = obs['ng']
    ids = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, 'in_out', '') == 'INPUT'}
    for k, ob in obs.items():
        if isinstance(ob, bpy.types.Object) and ob.type == 'CURVES':
            md = ob.modifiers['FurDeform']
            for kk, v in kw.items():
                md[ids[kk]] = v


if __name__ == '__main__':
    reset()
    o = build(1.0)
    bpy.ops.wm.save_as_mainfile(filepath=ROOT + '/build/chick.blend')
    print('OK verts', len(o['body'].data.vertices), 'hairs', len(o['fur'].data.curves))
