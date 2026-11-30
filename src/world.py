"""Star character + environment."""
import bpy, math, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
from bl import *
from mathutils import Vector, Matrix

# =================================================================== STAR
def f_star(p):
    q = p * np.array([1, 1.0, 1])
    d = sd_ellipsoid(q, (0, 0, 0), (0.108, 0.082, 0.108))
    for k in range(5):
        a = math.pi / 2 + k * 2 * math.pi / 5
        tip = (math.cos(a) * 0.158, 0, math.sin(a) * 0.158)
        d = smin(d, sd_cone_capsule(q, (0, 0, 0), tip, 0.070, 0.036), 0.050)
    return d


def star_mat():
    m, t = new_mat('StarBody')
    out = t.n('ShaderNodeOutputMaterial')
    glow = t.n('ShaderNodeAttribute', {'attribute_name': 'glow', 'attribute_type': 'OBJECT'}).outputs['Fac']
    tm = t.n('ShaderNodeAttribute', {'attribute_name': 'stime', 'attribute_type': 'OBJECT'}).outputs['Fac']
    pos = t.n('ShaderNodeAttribute', {'attribute_name': 'rpos'}).outputs['Vector']
    rr = t.math('DIVIDE', t.vmath('LENGTH', pos), 0.194)
    lw = t.n('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.5
    face = t.math('SUBTRACT', 1.0, lw.outputs['Facing'])
    # slow swirling luminous veins
    n4 = t.n('ShaderNodeTexNoise', {'noise_dimensions': '4D'}); t.set(n4, 'Vector', pos)
    n4.inputs['Scale'].default_value = 13; n4.inputs['Detail'].default_value = 4; n4.inputs['Distortion'].default_value = 1.1
    t.set(n4, 'W', t.math('MULTIPLY', tm, 0.35))
    veins = t.maprange(n4.outputs[0], 0.35, 0.72)
    n2 = t.noise(pos, 60, 5, 0.65).outputs[0]
    core = t.maprange(rr, 1.06, 0.10, 0.0, 1.0)
    fr2 = t.math('POWER', face, 1.15)
    heat = t.math('ADD', t.math('MULTIPLY', t.math('MULTIPLY', core, fr2), 0.86), t.math('MULTIPLY', t.math('MULTIPLY', veins, core), 0.16))
    ecol = t.ramp(heat, [(0.0, (1.0, 0.13, 0.004)), (0.28, (1.0, 0.27, 0.014)), (0.58, (1.0, 0.50, 0.06)), (0.82, (1.0, 0.74, 0.22)), (1.0, (1.0, 0.90, 0.52))])
    # glitter flecks suspended near the surface
    vo = t.n('ShaderNodeTexVoronoi'); t.set(vo, 'Vector', pos); vo.inputs['Scale'].default_value = 150
    sc_ = t.n('ShaderNodeSeparateColor'); t.set(sc_, 0, vo.outputs['Color'])
    fleck = t.math('MULTIPLY', t.maprange(sc_.outputs[0], 0.82, 0.95), t.maprange(vo.outputs['Distance'], 0.40, 0.15))
    es = t.math('ADD', t.math('MULTIPLY', t.math('POWER', heat, 2.5), 5.2), 0.52)
    es = t.math('ADD', es, t.math('MULTIPLY', fleck, 1.4))
    es = t.math('MULTIPLY', es, glow)
    cold = t.mix(t.maprange(n2, 0.35, 0.7), rgb('54566f'), rgb('83859c'))
    warm = t.mix(t.maprange(n2, 0.3, 0.7), rgb('ffab45'), rgb('ffc25e'))
    base = t.mix(t.maprange(glow, 0.0, 0.7), cold, warm)
    # frost on up-facing parts while cold
    geo = t.n('ShaderNodeNewGeometry')
    sx = t.n('ShaderNodeSeparateXYZ'); t.set(sx, 0, geo.outputs['Normal'])
    fr = t.math('ADD', sx.outputs[2], t.math('MULTIPLY', t.math('SUBTRACT', t.noise(pos, 24, 6, .65).outputs[0], 0.5), 1.8))
    frost = t.math('MULTIPLY', t.maprange(fr, 0.45, 0.85), t.maprange(glow, 0.55, 0.12))
    base = t.mix(frost, base, rgb('dfe8f2'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', base)
    t.set(p, 'Roughness', t.math('ADD', t.maprange(n2, 0.3, 0.7, 0.26, 0.42), t.math('MULTIPLY', frost, 0.4)))
    p.inputs['Subsurface Weight'].default_value = 0.7
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.45, 0.16)
    p.inputs['Subsurface Scale'].default_value = 0.05
    p.inputs['Coat Weight'].default_value = 0.45
    p.inputs['Coat Roughness'].default_value = 0.16
    t.set(p, 'Emission Color', ecol)
    t.set(p, 'Emission Strength', es)
    bm = t.n('ShaderNodeBump'); t.set(bm, 'Strength', t.maprange(glow, 0.1, 0.8, 0.35, 0.10)); bm.inputs['Distance'].default_value = 0.004
    t.set(bm, 'Height', t.math('ADD', n2, t.math('MULTIPLY', frost, 2.0)))
    t.link(bm, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


def build_star():
    sc = bpy.context.scene
    coll = bpy.data.collections.new('STAR'); sc.collection.children.link(coll)
    V, F, UV = sdf_mesh(f_star, (0, 0, 0), n=56, rmax=0.35, relax=120)
    ob = mesh_obj('Star', V, F, UV, coll=coll, mats=[star_mat()])
    point_attr(ob.data, 'rpos', V, 'FLOAT_VECTOR')
    ob['glow'] = 1.0; ob['stime'] = 0.0
    ob.shape_key_add(name='Basis')
    r = np.sqrt(V[:, 0] ** 2 + V[:, 2] ** 2) / 0.194

    def key(n, W):
        k = ob.shape_key_add(name=n, from_mix=False); k.slider_min = -2; k.slider_max = 2
        k.data.foreach_set('co', W.astype(np.float32).ravel()); k.value = 0
    W = V.copy(); W[:, 1] -= 0.085 * r ** 2; W[:, [0, 2]] *= (1 - 0.14 * r ** 2)[:, None]
    key('curl', W)
    a = 0.42 * r ** 2
    W = V.copy(); W[:, 0] = V[:, 0] * np.cos(a) - V[:, 2] * np.sin(a); W[:, 2] = V[:, 0] * np.sin(a) + V[:, 2] * np.cos(a)
    key('swirl', W)
    W = V.copy(); W[:, 2] -= 0.05 * r ** 2 * (np.abs(V[:, 0]) / 0.18); key('droop', W)
    ob.visible_shadow = False
    ob.rotation_mode = 'XYZ'
    l = bpy.data.lights.new('StarLight', 'POINT'); l.color = (1.0, 0.56, 0.20); l.shadow_soft_size = 0.11; l.energy = 30
    lo = bpy.data.objects.new('StarLight', l); coll.objects.link(lo); lo.parent = ob
    return ob, lo


# =================================================================== GROUND
WIND = np.array([-1.0, -0.22])
MOUNDS = []      # (x, y, rx, ry, h) art-directed drifts, set per shot


def height(x, y, prints=(), detail=True, hollow=1.0):
    x = np.asarray(x, float); y = np.asarray(y, float)
    P = np.stack([x, y, np.zeros_like(x)], -1)
    r = np.sqrt(x ** 2 + y ** 2)
    flat = sstep(2.6, 9.0, np.sqrt((x + 0.8) ** 2 + (y * 1.2) ** 2))
    h = 0.75 * fbm(P * 0.055 + 3.3, 3) * flat
    h = h + 0.10 * fbm(P * 0.35 + 9, 3) * (0.10 + 0.90 * flat)
    # sastrugi: ridges stretched along the wind
    w = WIND / np.linalg.norm(WIND)
    u = x * w[0] + y * w[1]; v = -x * w[1] + y * w[0]
    Q = np.stack([u * 0.42, v * 1.9 + 0.35 * fbm(P * 0.5, 2), np.zeros_like(x) + 4.2], -1)
    rd = ridged(Q, 3)
    h = h + 0.085 * (rd - 0.6) * (0.16 + 0.84 * flat)
    if detail:
        Q2 = np.stack([u * 3.0, v * 8.5, np.zeros_like(x) + 1.7], -1)
        h = h + 0.0075 * ridged(Q2, 3) + 0.0045 * fbm(P * 17, 3)
    if hollow > 0:
        ang = np.arctan2(y, x)
        wob = 1 + 0.10 * perlin(np.stack([np.cos(ang) * 1.6, np.sin(ang) * 1.6, 0 * x + 2.2], -1))
        rr = r * wob
        bowl = -0.165 * sstep(0.46, 0.06, rr)
        lump = perlin(np.stack([np.cos(ang) * 3.2, np.sin(ang) * 3.2, 0 * x + 7.7], -1))
        rim = 0.040 * np.exp(-((rr - 0.50) / 0.115) ** 2) * (1 + 0.8 * lump)
        h = h * lerp(1.0, 0.5, sstep(0.9, 0.3, r)) + hollow * (bowl + rim)
        if detail:
            h = h + hollow * 0.010 * fbm(P * 26 + 4, 3) * np.exp(-((rr - 0.46) / 0.22) ** 2)
    for (mx_, my_, rx_, ry_, hh_) in MOUNDS:
        q_ = ((x - mx_) / rx_) ** 2 + ((y - my_) / ry_) ** 2
        n_ = 1 + 0.22 * perlin(np.stack([x * 0.9, y * 0.9, 0 * x + 6], -1))
        h = h + hh_ * np.exp(-q_ * n_)
    for (px, py, pa) in prints:
        dx, dy = x - px, y - py
        c, s = math.cos(pa), math.sin(pa)       # pa: heading angle (toes direction)
        fx = dx * c + dy * s; fy = -dx * s + dy * c
        near = (np.abs(fx) < 0.5) & (np.abs(fy) < 0.5)
        if not near.any(): continue
        fxn, fyn = fx[near], fy[near]
        d = np.full(fxn.shape, 9.0)
        for a_, ln in ((-0.52, .22), (0, .26), (0.52, .22)):
            tx, ty = math.cos(a_), math.sin(a_)
            tt = np.clip(fxn * tx + fyn * ty, -0.02, ln)
            dd = np.sqrt((fxn - tt * tx) ** 2 + (fyn - tt * ty) ** 2) - 0.048
            d = smin(d, dd, 0.03)
        dep = -0.034 * sstep(0.018, -0.030, d) + 0.010 * np.exp(-((d - 0.028) / 0.020) ** 2)
        hh = np.zeros_like(x); hh[near] = dep
        h = h + hh
    return h


def snow_mat(sss=True, sparkle=1.0, sss_r=1.15):
    m, t = new_mat('Snow')
    out = t.n('ShaderNodeOutputMaterial')
    pos = t.n('ShaderNodeTexCoord').outputs['Object']
    g1 = t.noise(pos, 3.1, 5, 0.6).outputs[0]
    g2 = t.noise(pos, 55, 6, 0.68).outputs[0]
    g3 = t.noise(pos, 240, 3, 0.6).outputs[0]
    col = t.mix(t.maprange(g1, 0.3, 0.7), rgb('dfe8f3'), rgb('f4f7fb'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', col)
    t.set(p, 'Roughness', t.maprange(g2, 0.3, 0.7, 0.48, 0.72))
    if sss:
        t.set(p, 'Subsurface Weight', t.maprange(t.vmath('LENGTH', t.vmath('MULTIPLY', pos, (1, 1, 0))), sss_r, sss_r * 0.72))
        p.inputs['Subsurface Radius'].default_value = (0.45, 0.65, 1.0)
        p.inputs['Subsurface Scale'].default_value = 0.055
        p.subsurface_method = 'BURLEY' if False else 'RANDOM_WALK'
    bh = t.math('ADD', t.math('MULTIPLY', g2, 1.0), t.math('MULTIPLY', g3, 0.35))
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.55; bm.inputs['Distance'].default_value = 0.012
    t.set(bm, 'Height', bh); t.link(bm, p.inputs['Normal'])
    # deterministic, view dependent glints -> twinkle without sampling noise
    vo = t.n('ShaderNodeTexVoronoi'); t.set(vo, 'Vector', pos); vo.inputs['Scale'].default_value = 95
    cd = t.vmath('NORMALIZE', t.vmath('SUBTRACT', vo.outputs['Color'], (0.5, 0.5, 0.5)))
    geo = t.n('ShaderNodeNewGeometry')
    dt = t.math('ABSOLUTE', t.vmath('DOT_PRODUCT', cd, geo.outputs['Incoming']))
    gl = t.maprange(dt, 0.9915, 0.9995)
    dot = t.maprange(vo.outputs['Distance'], 0.34, 0.10)
    cam = t.n('ShaderNodeCameraData')
    fade = t.maprange(cam.outputs['View Distance'], 11.0, 4.0)
    lp = t.n('ShaderNodeLightPath')
    gs = t.math('MULTIPLY', t.math('MULTIPLY', gl, dot), t.math('MULTIPLY', fade, lp.outputs['Is Camera Ray']))
    v = t.n('ShaderNodeValue'); v.name = 'SPARKLE'; v.outputs[0].default_value = sparkle
    c = t.n('ShaderNodeRGB'); c.name = 'SPARKLE_COL'; c.outputs[0].default_value = (0.75, 0.88, 1.0, 1)
    t.set(p, 'Emission Color', c.outputs[0])
    t.set(p, 'Emission Strength', t.math('MULTIPLY', gs, v.outputs[0]))
    cheap_secondary(t, out, p.outputs[0], (0.86, 0.90, 0.95, 1))
    return m


def build_ground(prints=(), mat=None, N=1300, coll=None, hollow=1.0, center=(0, 0), view=None):
    """view=(cx,cy,heading_deg,half_angle_deg,rmin,n_ang,n_rad): camera-adapted fan grid + fine hero patch, coarse skirt."""
    parts = []

    def patch(X, Y):
        Z = np.zeros_like(X)
        for i in range(0, X.shape[0], 60):
            Z[i:i + 60] = height(X[i:i + 60], Y[i:i + 60], prints, True, hollow)
        V = np.stack([X, Y, Z], -1).reshape(-1, 3)
        n, m = X.shape
        idx = np.arange(n * m).reshape(n, m)
        F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        e1 = V[F[:, 1]] - V[F[:, 0]]; e2 = V[F[:, 3]] - V[F[:, 0]]
        if np.cross(e1, e2)[:, 2].mean() < 0: F = F[:, ::-1]
        return V, F
    if view is None:
        k, Lm = 5.6, 170.0
        u = np.linspace(-1, 1, N)
        ax = Lm * np.sinh(k * u) / math.sinh(k)
        X, Y = np.meshgrid(ax + center[0], ax + center[1], indexing='ij')
        V, F = patch(X, Y)
    else:
        cx, cy, hd, half, rmin, na, nr = view
        # full 360 fan; angular density is concentrated inside the view wedge, radii are logarithmic -> ~constant screen size
        h0 = math.radians(hd)
        inner = np.linspace(-half, half, na)
        outer = np.linspace(half, 360 - half, 48)[1:]
        ang = np.radians(np.concatenate([inner, outer]))
        rad = np.concatenate([[0.0], rmin * np.exp(np.linspace(0, math.log(260.0 / rmin), nr))])
        A, R = np.meshgrid(ang, rad, indexing='ij')
        dx = R * np.sin(h0 + A); dy = -R * np.cos(h0 + A)
        V, F = patch(cx + dx, cy + dy)
    return mesh_obj('Ground', V, F, None, coll=coll, mats=[mat])


def crumb_mat():
    m, t = new_mat('Crumb'); out = t.n('ShaderNodeOutputMaterial')
    df = t.n('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = (.90, .94, .98, 1)
    tr = t.n('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.88, .94, 1, 1)
    pos = t.n('ShaderNodeTexCoord').outputs['Object']
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.6; bm.inputs['Distance'].default_value = 0.2
    t.set(bm, 'Height', t.noise(pos, 4.0, 6, .7).outputs[0]); t.link(bm, df.inputs['Normal'])
    mx = t.n('ShaderNodeMixShader'); mx.inputs[0].default_value = 0.48
    t.link(df, mx.inputs[1]); t.link(tr, mx.inputs[2])
    em = t.n('ShaderNodeEmission'); em.name = 'MS'; em.inputs[0].default_value = (0.34, 0.52, 0.85, 1); em.inputs[1].default_value = 0.085
    ad = t.n('ShaderNodeAddShader'); t.link(mx, ad.inputs[0]); t.link(em, ad.inputs[1])
    t.link(ad, out.inputs['Surface'])
    return m


def build_crumbs(mat, coll, n=300, seed=3):
    """Instanced crumbs of snow thrown out by the impact + wind-strewn bits."""
    rng = np.random.default_rng(seed)
    D, F, _ = quadsphere(7)
    mat = crumb_mat()
    protos = []
    pc = bpy.data.collections.new('CRUMB_PROTO')
    for k in range(5):
        d = 1 + 0.42 * fbm(D * 1.5 + k * 9, 3)
        V = D * d[:, None] * np.array([1, 0.85 + 0.2 * rng.random(), 0.7])
        o = mesh_obj(f'Crumb{k}', V, F, None, coll=pc, mats=[mat]); protos.append(o)
    r = 0.36 + rng.gamma(1.7, 0.30, n); a = rng.random(n) * 2 * math.pi
    x, y = r * np.cos(a), r * np.sin(a) * 0.95
    far = rng.random(n) < 0.12
    x = np.where(far, rng.normal(size=n) * 4.0, x); y = np.where(far, rng.normal(size=n) * 4.0, y)
    s = 0.0032 * (rng.random(n) ** -0.55)
    s = np.minimum(s, 0.019)
    keep = ~((np.hypot(x, y) < 0.43))
    x, y, s = x[keep], y[keep], s[keep]
    z = height(x, y) + s * 0.05
    me = bpy.data.meshes.new('CrumbPts'); me.vertices.add(len(x))
    me.vertices.foreach_set('co', np.stack([x, y, z], -1).astype(np.float32).ravel())
    point_attr(me, 'sz', s)
    ob = bpy.data.objects.new('Crumbs', me); coll.objects.link(ob)
    ng = bpy.data.node_groups.new('CrumbGN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')
    ci = t.n('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = pc
    ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    ip = t.n('GeometryNodeInstanceOnPoints')
    t.link(gi.outputs[0], ip.inputs['Points']); t.link(ci.outputs[0], ip.inputs['Instance'])
    ip.inputs['Pick Instance'].default_value = True
    na = t.n('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'sz'
    rv = t.n('FunctionNodeRandomValue'); rv.data_type = 'FLOAT_VECTOR'; rv.inputs[1].default_value = (6.28, 6.28, 6.28)
    t.link(rv.outputs[0], ip.inputs['Rotation']); t.link(na.outputs[0], ip.inputs['Scale'])
    t.link(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('gn', 'NODES'); md.node_group = ng
    return ob


# =================================================================== ICE
def ice_mat():
    m, t = new_mat('Ice')
    out = t.n('ShaderNodeOutputMaterial')
    pos = t.n('ShaderNodeTexCoord').outputs['Object']
    geo = t.n('ShaderNodeNewGeometry')
    sx = t.n('ShaderNodeSeparateXYZ'); t.set(sx, 0, geo.outputs['Normal'])
    n1 = t.noise(pos, 1.3, 6, 0.6, dist=0.6).outputs[0]
    n2 = t.noise(pos, 9, 6, 0.65).outputs[0]
    st = t.noise(t.vmath('MULTIPLY', pos, (0.6, 0.6, 7.0)), 1.4, 5, 0.6).outputs[0]
    vo = t.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'})
    t.set(vo, 'Vector', t.vmath('ADD', pos, t.vmath('SCALE', t.noise(pos, 2.5, 4, .6).outputs['Color'], scale=0.5)))
    vo.inputs['Scale'].default_value = 1.7
    crack = t.maprange(vo.outputs['Distance'], 0.035, 0.0)
    c = t.ramp(t.math('ADD', t.math('MULTIPLY', n1, 0.7), t.math('MULTIPLY', st, 0.4)),
               [(0.28, rgb('5a8aa6')[:3]), (0.48, rgb('8ab6cc')[:3]), (0.66, rgb('b9d8e5')[:3]), (0.85, rgb('e2eff5')[:3])])
    c = t.mix(t.math('MULTIPLY', crack, 0.30), c, rgb('e6f5fa'))
    sn = t.maprange(t.math('ADD', sx.outputs[2], t.math('MULTIPLY', t.math('SUBTRACT', n2, 0.5), 0.9)), 0.30, 0.62)
    c = t.mix(sn, c, rgb('eef4fa'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', c)
    t.set(p, 'Roughness', t.math('ADD', t.maprange(n2, 0.3, 0.7, 0.10, 0.38), t.math('MULTIPLY', sn, 0.4)))
    p.inputs['IOR'].default_value = 1.31
    p.inputs['Subsurface Weight'].default_value = 0.0
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.5; bm.inputs['Distance'].default_value = 0.05
    t.set(bm, 'Height', t.math('ADD', t.math('MULTIPLY', st, 1.0), t.math('ADD', t.math('MULTIPLY', n2, 0.35), t.math('MULTIPLY', crack, -0.5))))
    t.link(bm, p.inputs['Normal'])
    cheap_secondary(t, out, p.outputs[0], (0.45, 0.68, 0.80, 1))
    return m


def ice_slab_mesh(rng, n=30):
    """one jagged pressure-ridge slab ~1 unit tall, thin, with fractured crest"""
    th = 0.15 + 0.10 * rng.random(); wd = 0.30 + 0.18 * rng.random()
    pl = []
    for nrm, o in (((1, 0, 0), wd), ((-1, 0, 0), wd), ((0, 1, 0), th), ((0, -1, 0), th), ((0, 0, -1), 0.55)):
        v = np.array(nrm, float) + rng.normal(size=3) * 0.13
        pl.append((v / np.linalg.norm(v), o))
    for k in range(3):
        v = np.array([rng.normal() * 0.75, rng.normal() * 0.35, 0.75 + 0.3 * rng.random()]); v /= np.linalg.norm(v)
        pl.append((v, 0.42 + 0.30 * rng.random()))
    for k in range(3):
        v = rng.normal(size=3); v[2] *= 0.4; v /= np.linalg.norm(v)
        pl.append((v, 0.24 + 0.22 * rng.random()))

    def f(p):
        d = np.full(p.shape[:-1], -9.0)
        for nn, o in pl:
            d = smax(d, p @ nn - o, 0.014)
        return d
    V, F, _ = sdf_mesh(f, (0, 0, 0), n=n, rmax=1.8, relax=14)
    N = vnormals(V, F)
    up = sstep(0.25, 0.8, N[:, 2])
    sd = rng.random() * 50
    V = V + N * (0.016 * ridged(V * 3.4 + sd, 3) - 0.012 + 0.007 * ridged(V * np.array([2, 2, 16.]) + sd, 2))[:, None]
    V[:, 2] += up * (0.030 + 0.02 * fbm(V * 4 + sd, 2))
    return V, F


def build_ice(coll, layout, mat):
    """each layout entry becomes a cluster of interlocking slabs (single mesh)"""
    obs = []
    for i, (x, y, sx, sy, sz, rx, ry, rz, seed) in enumerate(layout):
        rng = np.random.default_rng(seed * 13 + 5)
        Vs, Fs, off = [], [], 0
        m = 5
        for j in range(m):
            V, F = ice_slab_mesh(rng, 26 if j else 34)
            k = 1.0 if j == 0 else 0.35 + 0.50 * rng.random()
            S = np.array([sx * 0.95, sx * 0.95, sz * 1.25]) * k
            tilt = Matrix.Rotation((rng.random() - 0.5) * 1.15, 3, 'Y') @ Matrix.Rotation((rng.random() - 0.5) * 0.7, 3, 'X') @ Matrix.Rotation(rng.random() * 2.6 - 1.3, 3, 'Z')
            V = (V * S) @ np.array(tilt).T
            if j:
                V = V + np.array([(rng.random() - 0.5) * sx * 1.9, (rng.random() - 0.5) * sy * 1.1, -0.10 * sz])
            Vs.append(V); Fs.append(F + off); off += len(V)
        V = np.concatenate(Vs); F = np.concatenate(Fs)
        o = mesh_obj(f'Ice{i}', V, F, None, coll=coll, mats=[mat])
        o.location = (x, y, float(height(np.array([x]), np.array([y]))[0]) + sz * 0.22)
        o.rotation_euler = (0, 0, rz * 0.5)
        obs.append(o)
    return obs


def build_mountains(coll, mat, y0=120, y1=330, x0=-340, x1=340, seed=0, hmax=46):
    nx, ny = 1300, 420
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny), indexing='ij')
    W_ = noise_vec(np.stack([X * 0.02, Y * 0.02, 0 * X + 5], -1)) * 14
    P = np.stack([(X + W_[..., 0]) * 0.0085 + seed, (Y + W_[..., 1]) * 0.0105, 0 * X + 1.3], -1)
    r1 = ridged(P, 2, 2.1, 0.45)
    r2 = ridged(P * 4.3 + 7, 4, 2.15, 0.5)
    r3 = fbm(P * 40, 4)
    env = sstep(y0, y0 + 110, Y) * (0.34 + 0.66 * sstep(10, 170, np.abs(X + 12)))
    base = np.clip(r1 - 0.30, 0, 1) ** 1.25
    Z = (base * 1.55 + 0.30 * base * (r2 - 0.5) * 2.0 + 0.012 * r3) * hmax * env - 1.8
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(nx, ny)
    F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    return mesh_obj('Mountains', V, F, None, coll=coll, mats=[mat])


def mountain_mat():
    m, t = new_mat('Mountain')
    out = t.n('ShaderNodeOutputMaterial')
    pos = t.n('ShaderNodeTexCoord').outputs['Object']
    geo = t.n('ShaderNodeNewGeometry')
    sx = t.n('ShaderNodeSeparateXYZ'); t.set(sx, 0, geo.outputs['Normal'])
    n = t.noise(pos, 0.35, 7, 0.65).outputs[0]
    f = t.maprange(t.math('ADD', sx.outputs[2], t.math('MULTIPLY', t.math('SUBTRACT', n, 0.5), 0.8)), 0.40, 0.62)
    c = t.mix(f, rgb('56647c'), rgb('e6eef7'))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.8); t.set(p, 'Base Color', c)
    bm = t.n('ShaderNodeBump'); bm.inputs['Strength'].default_value = 0.6; bm.inputs['Distance'].default_value = 0.8
    t.set(bm, 'Height', n); t.link(bm, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


# =================================================================== SNOWFALL
def build_snowfall(coll, n, box_min, box_max, rmin, rmax, seed=1, name='Flakes', emit=0.0):
    rng = np.random.default_rng(seed)
    bmin, bmax = np.array(box_min, float), np.array(box_max, float)
    P = bmin + rng.random((n, 3)) * (bmax - bmin)
    me = bpy.data.meshes.new(name); me.vertices.add(n)
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    sz = rmin + (rmax - rmin) * rng.random(n) ** 2.2
    point_attr(me, 'sz', sz); point_attr(me, 'sp', 0.65 + 0.7 * rng.random(n))
    point_attr(me, 'ph', rng.random((n, 3)) * 6.28, 'FLOAT_VECTOR')
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    # flake prototype: soft irregular clump
    D, F, _ = quadsphere(4)
    V = D * (1 + 0.30 * fbm(D * 1.7 + seed, 2))[:, None] * np.array([1, .9, .7])
    m, t = new_mat(name + 'Mat')
    out = t.n('ShaderNodeOutputMaterial')
    df = t.n('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = (.93, .96, 1, 1)
    tr = t.n('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.93, .96, 1, 1)
    mx = t.n('ShaderNodeMixShader'); mx.inputs[0].default_value = 0.5
    t.link(df, mx.inputs[1]); t.link(tr, mx.inputs[2])
    em = t.n('ShaderNodeEmission'); em.name = 'FL'; em.inputs[0].default_value = (0.55, 0.72, 1.0, 1); em.inputs[1].default_value = 0.16
    ad = t.n('ShaderNodeAddShader'); t.link(mx, ad.inputs[0]); t.link(em, ad.inputs[1])
    t.link(ad, out.inputs['Surface'])
    pc = bpy.data.collections.new(name + '_PROTO')
    pr = mesh_obj(name + '_proto', V, F, None, coll=pc, mats=[m])
    ng = bpy.data.node_groups.new(name + 'GN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for nm in ('OffX', 'OffY', 'OffZ', 'Turb', 'Time'):
        ng.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocketFloat')
    t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

    def named(nm, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = nm
        return nd.outputs['Attribute']
    pos = t.n('GeometryNodeInputPosition').outputs[0]
    cb = t.n('ShaderNodeCombineXYZ')
    for i, nm in enumerate(('OffX', 'OffY', 'OffZ')): t.set(cb, i, gi.outputs[nm])
    mv = t.vmath('SCALE', cb.outputs[0], scale=named('sp'))
    ph = named('ph', 'FLOAT_VECTOR')
    tt = t.n('ShaderNodeCombineXYZ')
    t.set(tt, 0, t.math('MULTIPLY', gi.outputs['Time'], 1.7)); t.set(tt, 1, t.math('MULTIPLY', gi.outputs['Time'], 1.3)); t.set(tt, 2, t.math('MULTIPLY', gi.outputs['Time'], 2.1))
    wob = t.vmath('SCALE', t.vmath('SINE', t.vmath('ADD', ph, tt.outputs[0])), scale=gi.outputs['Turb'])
    q = t.vmath('ADD', t.vmath('ADD', pos, mv), wob)
    size = bmax - bmin
    rel = t.vmath('SUBTRACT', q, tuple(bmin))
    wr = t.n('ShaderNodeVectorMath', {'operation': 'WRAP'})
    t.set(wr, 0, rel); wr.inputs[1].default_value = tuple(size); wr.inputs[2].default_value = (0, 0, 0)
    final = t.vmath('ADD', wr.outputs[0], tuple(bmin))
    # fade scale to 0 at the wrap borders
    nrm = t.vmath('DIVIDE', wr.outputs[0], tuple(size))
    sp = t.n('ShaderNodeSeparateXYZ'); t.set(sp, 0, nrm)
    fade = None
    for i in range(3):
        c = sp.outputs[i]
        f = t.math('MULTIPLY', t.math('MULTIPLY', c, t.math('SUBTRACT', 1.0, c)), 4.0)
        f = t.math('MULTIPLY', f, 9.0, clamp=True)
        fade = f if fade is None else t.math('MULTIPLY', fade, f)
    sps = t.n('GeometryNodeSetPosition'); t.link(gi.outputs[0], sps.inputs[0]); t.link(final, sps.inputs['Position'])
    mp = t.n('GeometryNodeMeshToPoints'); t.link(sps.outputs[0], mp.inputs[0])
    oi = t.n('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = pr
    ip = t.n('GeometryNodeInstanceOnPoints')
    t.link(mp.outputs[0], ip.inputs['Points']); t.link(oi.outputs['Geometry'], ip.inputs['Instance'])
    sca = t.n('GeometryNodeStoreNamedAttribute')
    t.link(ph, ip.inputs['Rotation'])
    t.link(t.math('MULTIPLY', named('sz'), fade), ip.inputs['Scale'])
    t.link(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('gn', 'NODES'); md.node_group = ng
    ob['ids'] = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, 'in_out', '') == 'INPUT' and it.name != 'Geometry'}
    return ob


# =================================================================== SKY
def build_sky(coll, seed=5, n=6500):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3)); d[:, 2] = np.abs(d[:, 2]) * 0.9 + 0.015; d = unit(d)
    # milky way: extra density along a tilted great circle
    n2 = int(n * 1.1)
    pole = unit(np.array([0.72, -0.35, 0.60]))
    e = rng.normal(size=(n2, 3)); e = unit(e); dd = e @ pole
    e = unit(e - dd[:, None] * pole + pole * (rng.normal(size=(n2, 1)) * 0.11))
    e = e[e[:, 2] > 0.015]
    D = np.concatenate([d, e])
    N = len(D)
    R = 900.0
    mag = rng.random(N) ** 7.0
    mag[len(d):] *= 0.35
    size = 0.24 + 0.52 * mag
    br = 0.45 + 9.0 * mag
    temp = rng.random(N)
    col = np.where(temp[:, None] < 0.55, np.array([[0.78, 0.88, 1.0]]), np.where(temp[:, None] < 0.85, np.array([[1.0, 0.96, 0.90]]), np.array([[1.0, 0.80, 0.58]])))
    up = np.array([0, 0, 1.0])
    s1 = unit(np.cross(D, up)); s2 = np.cross(D, s1)
    K = 8
    an = np.linspace(0, 2 * math.pi, K, endpoint=False)
    V = (D * R)[:, None, :] + size[:, None, None] * (np.cos(an)[None, :, None] * s1[:, None, :] + np.sin(an)[None, :, None] * s2[:, None, :])
    V = V.reshape(-1, 3)
    F = np.arange(N * K).reshape(N, K)
    ob = mesh_obj('Stars', V, F, None, smooth=False, coll=coll)
    point_attr(ob.data, 'br', np.repeat(br, K)); point_attr(ob.data, 'scol', np.concatenate([np.repeat(col, K, 0), np.ones((N * K, 1))], 1), 'FLOAT_COLOR')
    point_attr(ob.data, 'sph', np.repeat(rng.random(N) * 6.28, K))
    ob['stime'] = 0.0; ob['vis'] = 1.0
    m, t = new_mat('StarsMat'); out = t.n('ShaderNodeOutputMaterial')
    b = t.n('ShaderNodeAttribute', {'attribute_name': 'br'}).outputs['Fac']
    c = t.n('ShaderNodeAttribute', {'attribute_name': 'scol'}).outputs['Color']
    ph = t.n('ShaderNodeAttribute', {'attribute_name': 'sph'}).outputs['Fac']
    tm = t.n('ShaderNodeAttribute', {'attribute_name': 'stime', 'attribute_type': 'OBJECT'}).outputs['Fac']
    vis = t.n('ShaderNodeAttribute', {'attribute_name': 'vis', 'attribute_type': 'OBJECT'}).outputs['Fac']
    tw = t.math('ADD', 0.80, t.math('MULTIPLY', t.math('SINE', t.math('ADD', t.math('MULTIPLY', tm, 4.0), t.math('MULTIPLY', ph, 5.0))), 0.20))
    e_ = t.n('ShaderNodeEmission'); t.set(e_, 'Color', c); t.set(e_, 'Strength', t.math('MULTIPLY', t.math('MULTIPLY', b, tw), vis))
    t.link(e_, out.inputs['Surface'])
    ob.data.materials.append(m)
    for a in ('visible_diffuse', 'visible_glossy', 'visible_shadow', 'visible_transmission', 'visible_volume_scatter'):
        setattr(ob, a, False)
    return ob


def aurora_mat():
    m, t = new_mat('Aurora'); out = t.n('ShaderNodeOutputMaterial')
    u = t.n('ShaderNodeAttribute', {'attribute_name': 'au'}).outputs['Fac']
    v = t.n('ShaderNodeAttribute', {'attribute_name': 'av'}).outputs['Fac']
    sd = t.n('ShaderNodeAttribute', {'attribute_name': 'aseed'}).outputs['Fac']
    tm = t.n('ShaderNodeAttribute', {'attribute_name': 'stime', 'attribute_type': 'OBJECT'}).outputs['Fac']
    amp = t.n('ShaderNodeAttribute', {'attribute_name': 'amp', 'attribute_type': 'OBJECT'}).outputs['Fac']

    def nz(scale_u, speed, off, detail=3.0, vs=0.0):
        cv = t.n('ShaderNodeCombineXYZ')
        t.set(cv, 0, t.math('ADD', t.math('MULTIPLY', u, scale_u), t.math('MULTIPLY', tm, speed)))
        t.set(cv, 1, t.math('ADD', t.math('MULTIPLY', sd, 7.3), off))
        t.set(cv, 2, t.math('MULTIPLY', v, vs))
        return t.noise(cv, 1.0, detail, 0.55).outputs[0]
    rays = t.maprange(nz(70, 0.22, 0.0, 3.0, 0.35), 0.28, 0.78, 0.30, 1.25)
    big = t.maprange(nz(5.0, 0.07, 3.0, 2.0), 0.30, 0.66, 0.06, 1.2)
    hgt = t.maprange(nz(16, 0.12, 6.0, 2.0), 0.25, 0.75, 0.45, 1.0)
    vv = t.math('DIVIDE', v, hgt)
    bot = t.maprange(v, 0.0, 0.16)
    fall = t.math('POWER', t.math('SUBTRACT', 1.0, t.math('MINIMUM', vv, 1.0)), 1.7)
    ends = t.math('MULTIPLY', t.maprange(u, 0.0, 0.16), t.maprange(u, 1.0, 0.84))
    I = t.math('MULTIPLY', t.math('MULTIPLY', t.math('MULTIPLY', rays, big), t.math('MULTIPLY', bot, fall)), t.math('MULTIPLY', ends, amp))
    c = t.ramp(vv, [(0.0, (0.16, 1.0, 0.50)), (0.22, (0.07, 0.95, 0.58)), (0.50, (0.10, 0.52, 0.88)), (0.80, (0.42, 0.18, 0.85)), (1.0, (0.62, 0.14, 0.60))])
    e_ = t.n('ShaderNodeEmission'); t.set(e_, 'Color', c); t.set(e_, 'Strength', I)
    tr = t.n('ShaderNodeBsdfTransparent'); ad = t.n('ShaderNodeAddShader')
    t.link(e_, ad.inputs[0]); t.link(tr, ad.inputs[1]); t.link(ad, out.inputs['Surface'])
    return m


def build_aurora(coll, curtains):
    """curtains: list of (control pts [(x,y)], z0, height, seed)"""
    mat = aurora_mat(); obs = []
    for ci, (cp, z0, H, sd) in enumerate(curtains):
        cp = np.array(cp, float)
        n = 1400
        s = np.linspace(0, len(cp) - 1, n)
        # catmull-rom
        i = np.clip(np.floor(s).astype(int), 0, len(cp) - 2); f = (s - i)[:, None]
        p0 = cp[np.maximum(i - 1, 0)]; p1 = cp[i]; p2 = cp[i + 1]; p3 = cp[np.minimum(i + 2, len(cp) - 1)]
        C = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
        uu = np.linspace(0, 1, n)
        tan = np.gradient(C, axis=0); nrm = unit(np.stack([-tan[:, 1], tan[:, 0]], -1))
        C = C + nrm * (9.0 * np.sin(uu * 34 + sd) * perlin(np.stack([uu * 9, uu * 0 + sd, uu * 0], -1)))[:, None]
        m = 26
        vv = np.linspace(0, 1, m)
        V = np.zeros((n, m, 3))
        V[:, :, 0] = C[:, None, 0] + 10 * vv[None, :]; V[:, :, 1] = C[:, None, 1] + 18 * vv[None, :]
        V[:, :, 2] = z0 + 7 * np.sin(uu * 7 + sd)[:, None] + H * vv[None, :]
        idx = np.arange(n * m).reshape(n, m)
        F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        o = mesh_obj(f'Aurora{ci}', V.reshape(-1, 3), F, None, coll=coll, mats=[mat])
        point_attr(o.data, 'au', np.repeat(uu, m)); point_attr(o.data, 'av', np.tile(vv, n)); point_attr(o.data, 'aseed', np.full(n * m, sd))
        o['stime'] = 0.0; o['amp'] = 1.0
        for a in ('visible_diffuse', 'visible_glossy', 'visible_shadow', 'visible_transmission', 'visible_volume_scatter'):
            setattr(o, a, False)
        obs.append(o)
    return obs


# =================================================================== WORLD / FOG
def set_world(sc, horizon, zenith, strength=1.0, power=0.6, clear=0.0):
    """Lighting dome for all rays; camera rays see sky through the same analytic haze + star airlight."""
    w = bpy.data.worlds.new('World'); sc.world = w; w.use_nodes = True
    t = NT(w.node_tree); w.node_tree.nodes.clear()
    out = t.n('ShaderNodeOutputWorld')
    geo = t.n('ShaderNodeNewGeometry')
    dirn = t.vmath('SCALE', geo.outputs['Incoming'], scale=-1.0)
    sx = t.n('ShaderNodeSeparateXYZ'); t.set(sx, 0, dirn)
    f = t.math('POWER', t.math('MAXIMUM', sx.outputs[2], 0.0), power)
    c = t.mix(f, tuple(horizon) + (1,), tuple(zenith) + (1,))
    b = t.n('ShaderNodeBackground'); t.set(b, 'Color', c); b.inputs['Strength'].default_value = strength
    b.name = 'BG'
    # camera branch
    def val(n, v):
        nd = t.n('ShaderNodeValue'); nd.name = n; nd.outputs[0].default_value = v; return nd.outputs[0]
    def col(n, v):
        nd = t.n('ShaderNodeRGB'); nd.name = n; nd.outputs[0].default_value = tuple(v) + (1,); return nd.outputs[0]
    sig = val('SIGMA', 0.03); clr = val('CLEAR', clear)
    c0 = col('HAZE_LOW', (0.05, 0.09, 0.15)); c1 = col('HAZE_HIGH', (0.02, 0.04, 0.08)); cs = col('HAZE_SUN', (0, 0, 0))
    sd = t.n('ShaderNodeCombineXYZ'); sd.name = 'SUNDIR'; sd.inputs[1].default_value = 1
    cp = t.n('ShaderNodeCombineXYZ'); cp.name = 'CAMPOS'
    lp = t.n('ShaderNodeCombineXYZ'); lp.name = 'GLOWPOS'
    gi_ = val('GLOW', 0.0); gcol = col('GLOWCOL', (1.0, 0.50, 0.16))
    hz = t.mix(t.maprange(sx.outputs[2], -0.05, 0.55), c0, c1)
    mu = t.math('MAXIMUM', t.vmath('DOT_PRODUCT', dirn, t.vmath('NORMALIZE', sd.outputs[0])), 0.0)
    hz = t.mix(1.0, hz, t.vmath('SCALE', cs, scale=t.math('POWER', mu, 6.0)), 'ADD')
    # drifting storm cloud structure
    tm = val('TIME', 0.0)
    q = t.vmath('MULTIPLY', dirn, (1.6, 1.6, 4.2))
    cb = t.n('ShaderNodeCombineXYZ'); t.set(cb, 0, t.math('MULTIPLY', tm, 0.10))
    cl = t.noise(t.vmath('ADD', q, cb.outputs[0]), 1.5, 5, 0.55, dist=0.4).outputs[0]
    cla = val('CLOUDS', 0.35)
    mod = t.math('ADD', 1.0, t.math('MULTIPLY', t.math('SUBTRACT', cl, 0.5), t.math('MULTIPLY', cla, 2.4)))
    hz = t.vmath('SCALE', hz, scale=mod)
    sky = t.mix(clr, hz, c)
    CL = t.vmath('SUBTRACT', lp.outputs[0], cp.outputs[0])
    t0 = t.vmath('DOT_PRODUCT', CL, dirn)
    cl2 = t.vmath('DOT_PRODUCT', CL, CL)
    h2 = t.math('ADD', t.math('MAXIMUM', t.math('SUBTRACT', cl2, t.math('MULTIPLY', t0, t0)), 0.0), 0.012)
    hh = t.math('SQRT', h2)
    a2 = t.math('ARCTANGENT', t.math('DIVIDE', t0, hh))
    air = t.math('DIVIDE', t.math('ADD', math.pi / 2, a2), hh)
    air = t.math('MULTIPLY', air, t.math('EXPONENT', t.math('MULTIPLY', hh, -0.95)))
    glow = t.vmath('SCALE', gcol, scale=t.math('MULTIPLY', t.math('MULTIPLY', air, gi_), 0.03))
    b2 = t.n('ShaderNodeBackground'); t.set(b2, 'Color', t.vmath('ADD', sky, glow)); b2.inputs['Strength'].default_value = 1.0
    lpth = t.n('ShaderNodeLightPath')
    mx = t.n('ShaderNodeMixShader'); t.set(mx, 0, lpth.outputs['Is Camera Ray'])
    t.link(b, mx.inputs[1]); t.link(b2, mx.inputs[2])
    t.link(mx, out.inputs['Surface'])
    return w


def build_fog(coll, size, center, density, color=(0.8, 0.88, 1.0), g=0.35, camera_only=True):
    me_ob = None
    import bmesh
    me = bpy.data.meshes.new('Fog'); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new('Fog', me); coll.objects.link(ob)
    ob.scale = size; ob.location = center
    m, t = new_mat('FogMat'); out = t.n('ShaderNodeOutputMaterial')
    s = t.n('ShaderNodeVolumeScatter'); s.inputs['Color'].default_value = tuple(color) + (1,); s.inputs['Anisotropy'].default_value = g
    v = t.n('ShaderNodeValue'); v.name = 'DENS'; v.outputs[0].default_value = density
    if camera_only:
        lp = t.n('ShaderNodeLightPath')
        t.set(s, 'Density', t.math('MULTIPLY', v.outputs[0], lp.outputs['Is Camera Ray']))
    else:
        t.set(s, 'Density', v.outputs[0])
    t.link(s.outputs[0], out.inputs['Volume'])
    me.materials.append(m)
    return ob


def cheap_secondary(t, out, full_socket, color, rough=0.9):
    """full look for camera rays; plain diffuse for bounce rays (SVM skips the unused branch)"""
    lp = t.n('ShaderNodeLightPath')
    df = t.n('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = tuple(color)
    mx = t.n('ShaderNodeMixShader')
    t.set(mx, 0, lp.outputs['Is Camera Ray'])
    t.link(df.outputs[0], mx.inputs[1]); t.link(full_socket, mx.inputs[2])
    t.link(mx.outputs[0], out.inputs['Surface'])


def atmosphere_group():
    """Exact homogeneous aerial perspective + closed-form point-light airlight, evaluated in shader.
    All parameters live on scene-level value nodes so they can be animated once."""
    ng = bpy.data.node_groups.get('ATMOS')
    if ng: return ng
    ng = bpy.data.node_groups.new('ATMOS', 'ShaderNodeTree')
    ng.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader')
    ng.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    t = NT(ng)
    gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

    def val(n, v):
        nd = t.n('ShaderNodeValue'); nd.name = n; nd.outputs[0].default_value = v; return nd.outputs[0]

    def col(n, v):
        nd = t.n('ShaderNodeRGB'); nd.name = n; nd.outputs[0].default_value = tuple(v) + (1,); return nd.outputs[0]
    sig = val('SIGMA', 0.03)
    c0 = col('HAZE_LOW', (0.05, 0.09, 0.15)); c1 = col('HAZE_HIGH', (0.02, 0.04, 0.08)); cs = col('HAZE_SUN', (0.0, 0.0, 0.0))
    sd = t.n('ShaderNodeCombineXYZ'); sd.name = 'SUNDIR'; sd.inputs[0].default_value = 0; sd.inputs[1].default_value = 1; sd.inputs[2].default_value = 0.3
    lp = t.n('ShaderNodeCombineXYZ'); lp.name = 'GLOWPOS'
    gi_ = val('GLOW', 0.0); gcol = col('GLOWCOL', (1.0, 0.50, 0.16))
    light = t.n('ShaderNodeLightPath'); geo = t.n('ShaderNodeNewGeometry')
    d = light.outputs['Ray Length']
    P = geo.outputs['Position']
    I = geo.outputs['Incoming']                   # surface -> camera
    w = t.vmath('SCALE', I, scale=-1.0)           # camera -> surface
    C = t.vmath('ADD', P, t.vmath('SCALE', I, scale=d))
    start = val('START', 4.0)
    T = t.math('EXPONENT', t.math('MULTIPLY', t.math('MULTIPLY', sig, t.math('MAXIMUM', t.math('SUBTRACT', d, start), 0.0)), -1.0))
    sx = t.n('ShaderNodeSeparateXYZ'); t.set(sx, 0, w)
    hz = t.mix(t.maprange(sx.outputs[2], -0.05, 0.55, 0.0, 1.0), c0, c1)
    mu = t.math('MAXIMUM', t.vmath('DOT_PRODUCT', w, t.vmath('NORMALIZE', sd.outputs[0])), 0.0)
    hz = t.mix(1.0, hz, t.vmath('SCALE', cs, scale=t.math('POWER', mu, 6.0)), 'ADD')
    haze = t.vmath('SCALE', hz, scale=t.math('SUBTRACT', 1.0, T))
    # airlight of the star: I/(4pi) * [atan((d-t0)/h)+atan(t0/h)]/h, softened core
    CL = t.vmath('SUBTRACT', lp.outputs[0], C)
    t0 = t.vmath('DOT_PRODUCT', CL, w)
    cl2 = t.vmath('DOT_PRODUCT', CL, CL)
    h2 = t.math('ADD', t.math('MAXIMUM', t.math('SUBTRACT', cl2, t.math('MULTIPLY', t0, t0)), 0.0), 0.012)
    hh = t.math('SQRT', h2)
    a1 = t.math('ARCTANGENT', t.math('DIVIDE', t.math('SUBTRACT', d, t0), hh))
    a2 = t.math('ARCTANGENT', t.math('DIVIDE', t0, hh))
    air = t.math('DIVIDE', t.math('MAXIMUM', t.math('ADD', a1, a2), 0.0), hh)
    air = t.math('MULTIPLY', air, t.math('EXPONENT', t.math('MULTIPLY', hh, -0.95)))
    glow = t.vmath('SCALE', gcol, scale=t.math('MULTIPLY', t.math('MULTIPLY', air, gi_), 0.03))
    total = t.vmath('ADD', haze, glow)
    cam = light.outputs['Is Camera Ray']
    em0 = t.n('ShaderNodeEmission'); t.set(em0, 'Color', total); em0.inputs['Strength'].default_value = 1.0
    nul = t.n('ShaderNodeEmission'); nul.inputs[0].default_value = (0, 0, 0, 1); nul.inputs[1].default_value = 0
    em = t.n('ShaderNodeMixShader'); t.set(em, 0, cam)
    t.link(nul.outputs[0], em.inputs[1]); t.link(em0.outputs[0], em.inputs[2])
    mx = t.n('ShaderNodeMixShader')
    t.set(mx, 0, t.math('MULTIPLY', t.math('SUBTRACT', 1.0, T), cam))
    t.link(gi.outputs[0], mx.inputs[1])
    blk = t.n('ShaderNodeEmission'); blk.inputs[0].default_value = (0, 0, 0, 1); blk.inputs[1].default_value = 0
    t.link(blk.outputs[0], mx.inputs[2])
    ad = t.n('ShaderNodeAddShader'); t.link(mx.outputs[0], ad.inputs[0]); t.link(em.outputs[0], ad.inputs[1])
    t.link(ad.outputs[0], go.inputs[0])
    return ng


def apply_atmosphere(skip=()):
    ng = atmosphere_group()
    for m in bpy.data.materials:
        m.cycles.emission_sampling = 'NONE'
        if not m.use_nodes or m.name in skip or m.name.startswith(('Cornea', 'Stars', 'Aurora', 'Trail', 'Fog', 'Rays', 'Shaft')): continue
        nt = m.node_tree
        out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if out is None or not out.inputs['Surface'].is_linked: continue
        src = out.inputs['Surface'].links[0].from_socket
        g = nt.nodes.new('ShaderNodeGroup'); g.node_tree = ng
        nt.links.new(src, g.inputs[0]); nt.links.new(g.outputs[0], out.inputs['Surface'])


def add_light(coll, kind, name, loc, target, energy, color, size=1.0, angle=None, spec=1.0, size_y=None, diff=1.0, volume=1.0):
    l = bpy.data.lights.new(name, kind); l.energy = energy; l.color = color
    if kind == 'AREA':
        l.size = size
        l.shape = 'DISK' if size_y is None else 'ELLIPSE'
        if size_y: l.size_y = size_y
    elif kind == 'SUN':
        l.angle = angle or 0.02
    else:
        l.shadow_soft_size = size
    l.specular_factor = spec; l.diffuse_factor = diff; l.volume_factor = volume
    o = bpy.data.objects.new(name, l); coll.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_camera = False
    return o


# =================================================================== FX
def _novis(o):
    for a in ('visible_diffuse', 'visible_glossy', 'visible_shadow', 'visible_transmission', 'visible_volume_scatter'):
        setattr(o, a, False)


def _additive(name):
    m, t = new_mat(name)
    out = t.n('ShaderNodeOutputMaterial')
    e = t.n('ShaderNodeEmission'); tr = t.n('ShaderNodeBsdfTransparent'); ad = t.n('ShaderNodeAddShader')
    t.link(e, ad.inputs[0]); t.link(tr, ad.inputs[1]); t.link(ad, out.inputs['Surface'])
    m.cycles.emission_sampling = 'NONE'
    return m, t, e


def build_trail(coll, length=7.0, r=0.16, name='Trail'):
    """soft comet tail along +Y (behind the star which flies toward -Y)"""
    n, mm = 80, 28
    v = np.linspace(0, 1, n); a = np.linspace(0, 2 * math.pi, mm, endpoint=False)
    rad = r * (1 - v) ** 0.8 * np.minimum(1, v * 14) + 0.002
    V = np.stack([rad[:, None] * np.cos(a), np.broadcast_to((v * length)[:, None], (n, mm)), rad[:, None] * np.sin(a)], -1).reshape(-1, 3)
    idx = np.arange(n * mm).reshape(n, mm); nx = np.roll(idx, -1, 1)
    F = np.stack([idx[:-1], idx[1:], nx[1:], nx[:-1]], -1).reshape(-1, 4)
    m, t, e = _additive(name)
    al = t.n('ShaderNodeAttribute', {'attribute_name': 'al'}).outputs['Fac']
    amp = t.n('ShaderNodeAttribute', {'attribute_name': 'amp', 'attribute_type': 'OBJECT'}).outputs['Fac']
    lw = t.n('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.5
    f = t.math('POWER', t.math('SUBTRACT', 1.0, lw.outputs['Facing']), 2.2)
    fade = t.math('POWER', t.math('SUBTRACT', 1.0, al), 2.4)
    t.set(e, 'Color', t.ramp(al, [(0.0, (1.0, 0.80, 0.45)), (0.25, (1.0, 0.50, 0.14)), (1.0, (0.75, 0.22, 0.10))]))
    t.set(e, 'Strength', t.math('MULTIPLY', t.math('MULTIPLY', f, fade), t.math('MULTIPLY', amp, 3.2)))
    o = mesh_obj(name, V, F, None, coll=coll, mats=[m]); point_attr(o.data, 'al', np.repeat(v, mm)); o['amp'] = 1.0
    _novis(o)
    return o


def build_rays(coll, radius=2.4, name='Rays'):
    """camera facing fan of soft light shafts centred on the star (additive, animated)"""
    m, t, e = _additive(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sx = t.n('ShaderNodeSeparateXYZ'); t.set(sx, 0, tc)
    r = t.math('DIVIDE', t.vmath('LENGTH', tc), radius)
    ang = t.math('ARCTAN2', sx.outputs[1], sx.outputs[0])
    amp = t.n('ShaderNodeAttribute', {'attribute_name': 'amp', 'attribute_type': 'OBJECT'}).outputs['Fac']
    tm = t.n('ShaderNodeAttribute', {'attribute_name': 'stime', 'attribute_type': 'OBJECT'}).outputs['Fac']
    cv = t.n('ShaderNodeCombineXYZ'); t.set(cv, 0, t.math('COSINE', ang)); t.set(cv, 1, t.math('SINE', ang)); t.set(cv, 2, t.math('MULTIPLY', tm, 0.22))
    n1 = t.noise(cv, 2.3, 2, 0.5).outputs[0]
    n2 = t.noise(t.vmath('ADD', cv.outputs[0], (4.0, 2.0, 1.0)), 5.5, 1, 0.5).outputs[0]
    ray = t.math('MULTIPLY', t.maprange(n1, 0.30, 0.75, 0.15, 1.0), t.maprange(n2, 0.22, 0.78, 0.55, 1.0))
    fall = t.math('MULTIPLY', t.math('POWER', t.math('SUBTRACT', 1.0, t.math('MINIMUM', r, 1.0)), 2.6), t.maprange(r, 0.05, 0.22))
    t.set(e, 'Color', (1.0, 0.56, 0.20, 1))
    t.set(e, 'Strength', t.math('MULTIPLY', t.math('MULTIPLY', ray, fall), amp))
    V = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * radius
    o = mesh_obj(name, V, np.array([[0, 1, 2, 3]]), None, smooth=False, coll=coll, mats=[m])
    o['amp'] = 1.0; o['stime'] = 0.0
    _novis(o)
    return o


def build_shafts(coll, specs, color=(0.42, 0.64, 1.0)):
    """moonbeams: slanted soft additive sheets. specs: (x,y,width,height,tilt_deg,strength,seed)"""
    obs = []
    m, t, e = _additive('Shaft')
    u = t.n('ShaderNodeAttribute', {'attribute_name': 'su'}).outputs['Fac']
    v = t.n('ShaderNodeAttribute', {'attribute_name': 'sv'}).outputs['Fac']
    st = t.n('ShaderNodeAttribute', {'attribute_name': 'ss'}).outputs['Fac']
    sd = t.n('ShaderNodeAttribute', {'attribute_name': 'sd'}).outputs['Fac']
    tm = t.n('ShaderNodeAttribute', {'attribute_name': 'stime', 'attribute_type': 'OBJECT'}).outputs['Fac']
    amp = t.n('ShaderNodeAttribute', {'attribute_name': 'amp', 'attribute_type': 'OBJECT'}).outputs['Fac']
    cv = t.n('ShaderNodeCombineXYZ'); t.set(cv, 0, t.math('MULTIPLY', u, 5.0)); t.set(cv, 1, t.math('ADD', t.math('MULTIPLY', tm, 0.12), t.math('MULTIPLY', sd, 5.0))); t.set(cv, 2, t.math('MULTIPLY', v, 0.5))
    n1 = t.noise(cv, 1.0, 3, 0.5).outputs[0]
    prof = t.math('MULTIPLY', t.maprange(u, 0.0, 0.5), t.maprange(u, 1.0, 0.5))
    vert = t.math('MULTIPLY', t.maprange(v, 0.0, 0.30), t.maprange(v, 1.0, 0.45))
    s_ = t.math('MULTIPLY', t.math('MULTIPLY', prof, vert), t.math('MULTIPLY', t.maprange(n1, 0.28, 0.72, 0.15, 1.3), t.math('MULTIPLY', st, amp)))
    t.set(e, 'Color', tuple(color) + (1,)); t.set(e, 'Strength', s_)
    for i, (x, y, w, h, tilt, stg, seed) in enumerate(specs):
        n, k = 24, 24
        U, Vv = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k), indexing='ij')
        off = math.tan(math.radians(tilt)) * h * Vv
        sp = w * (1.0 - 0.45 * Vv)
        X = x + (U - 0.5) * sp + off; Z = -0.5 + h * Vv
        VV = np.stack([X, np.full_like(X, y), Z], -1).reshape(-1, 3)
        idx = np.arange(n * k).reshape(n, k)
        F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        o = mesh_obj(f'Shaft{i}', VV, F, None, coll=coll, mats=[m])
        point_attr(o.data, 'su', U.reshape(-1)); point_attr(o.data, 'sv', Vv.reshape(-1))
        point_attr(o.data, 'ss', np.full(n * k, stg)); point_attr(o.data, 'sd', np.full(n * k, seed))
        o['stime'] = 0.0; o['amp'] = 1.0
        _novis(o); obs.append(o)
    return obs


def build_burst(coll, clip, origin, f0, n=900, speed=3.2, seed=2, name='Burst', wind=(-1.2, -0.2, 0)):
    """ballistic snow spray with drag; animated analytically in geometry nodes"""
    rng = np.random.default_rng(seed)
    me = bpy.data.meshes.new(name); me.vertices.add(n)
    a = rng.random(n) * 2 * math.pi; el = np.radians(28 + 58 * rng.random(n) ** 0.7)
    sp = speed * (0.25 + 0.95 * rng.random(n) ** 1.3)
    vel = np.stack([np.cos(a) * np.cos(el) * sp, np.sin(a) * np.cos(el) * sp, np.sin(el) * sp * 1.15], -1)
    P = np.array(origin) + np.stack([np.cos(a), np.sin(a), 0 * a], -1) * (rng.random(n) * 0.22)[:, None]
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    point_attr(me, 'v0', vel, 'FLOAT_VECTOR'); point_attr(me, 'sz', 0.004 + 0.013 * rng.random(n) ** 2.6)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    D, F, _ = quadsphere(4)
    V = D * (1 + 0.35 * fbm(D * 1.9 + seed, 2))[:, None]
    pc = bpy.data.collections.new(name + '_PROTO')
    bmat = crumb_mat(); bmat.name = 'BurstMat'
    bmat.node_tree.nodes['MS'].inputs[0].default_value = (0.62, 0.74, 0.95, 1)
    bmat.node_tree.nodes['MS'].inputs[1].default_value = 0.26
    pr = mesh_obj(name + '_proto', V, F, None, coll=pc, mats=[bmat])
    ng = bpy.data.node_groups.new(name + 'GN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('T', in_out='INPUT', socket_type='NodeSocketFloat')
    t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

    def named(nm, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = nm
        return nd.outputs['Attribute']
    T = gi.outputs['T']
    kd = 1.9
    dr = t.math('DIVIDE', t.math('SUBTRACT', 1.0, t.math('EXPONENT', t.math('MULTIPLY', T, -kd))), kd)
    off = t.vmath('SCALE', named('v0', 'FLOAT_VECTOR'), scale=dr)
    fall = t.math('MULTIPLY', t.math('SUBTRACT', T, dr), -1.15)
    cb = t.n('ShaderNodeCombineXYZ'); t.set(cb, 2, fall)
    wd = t.vmath('SCALE', tuple(wind), scale=t.math('SUBTRACT', T, dr))
    off = t.vmath('ADD', t.vmath('ADD', off, cb.outputs[0]), wd)
    spn = t.n('GeometryNodeSetPosition'); t.link(gi.outputs[0], spn.inputs[0]); t.link(off, spn.inputs['Offset'])
    mp = t.n('GeometryNodeMeshToPoints'); t.link(spn.outputs[0], mp.inputs[0])
    oi = t.n('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = pr
    ip = t.n('GeometryNodeInstanceOnPoints')
    t.link(mp.outputs[0], ip.inputs['Points']); t.link(oi.outputs['Geometry'], ip.inputs['Instance'])
    sc_ = t.math('MULTIPLY', t.maprange(T, 0.0, 0.06), t.maprange(T, 1.5, 0.5))
    t.link(t.math('MULTIPLY', named('sz'), sc_), ip.inputs['Scale'])
    t.link(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('gn', 'NODES'); md.node_group = ng
    idn = next(it.identifier for it in ng.interface.items_tree if it.name == 'T')
    from anim import bake
    bake(ob, f'modifiers["gn"]["{idn}"]', clip.bf, np.maximum(0, (clip.f - f0) / 24.0))
    return ob


def build_puff(coll, clip, origin, f0, n=13, speed=1.9, seed=4, name='Puff', amp=0.10):
    """soft glowing powder cloud: expanding camera-facing (-Y) sprites with noise, additive"""
    rng = np.random.default_rng(seed)
    m, t, e = _additive('RaysPuff')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    r = t.vmath('LENGTH', tc)
    oi_ = t.n('ShaderNodeObjectInfo')
    cb = t.n('ShaderNodeCombineXYZ'); t.set(cb, 2, t.math('MULTIPLY', oi_.outputs['Random'], 37.0))
    nz = t.noise(t.vmath('ADD', tc, cb.outputs[0]), 1.7, 5, 0.62).outputs[0]
    soft = t.maprange(t.math('ADD', r, t.math('MULTIPLY', t.math('SUBTRACT', nz, 0.5), 0.9)), 1.0, 0.0)
    A = t.n('ShaderNodeValue'); A.name = 'AMP'; H = t.n('ShaderNodeValue'); H.name = 'WARM'
    t.set(e, 'Color', t.mix(H.outputs[0], (0.34, 0.52, 0.85, 1), (1.0, 0.62, 0.28, 1)))
    t.set(e, 'Strength', t.math('MULTIPLY', t.math('POWER', soft, 1.5), A.outputs[0]))
    pc = bpy.data.collections.new(name + '_PROTO')
    Vq = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], float)
    pr = mesh_obj(name + '_proto', Vq, np.array([[0, 1, 2, 3]]), None, smooth=False, coll=pc, mats=[m])
    _novis(pr)
    me = bpy.data.meshes.new(name); me.vertices.add(n)
    a = rng.random(n) * 2 * math.pi; el = np.radians(15 + 70 * rng.random(n))
    sp = speed * (0.2 + 0.9 * rng.random(n))
    v0 = np.stack([np.cos(a) * np.cos(el) * sp * 1.5, np.sin(a) * np.cos(el) * sp * 0.4, np.sin(el) * sp], -1)
    P = np.array(origin) + rng.normal(size=(n, 3)) * np.array([0.22, 0.12, 0.05])
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    point_attr(me, 'v0', v0, 'FLOAT_VECTOR'); point_attr(me, 'sz', 0.75 + 0.75 * rng.random(n)); point_attr(me, 'rr', rng.random(n) * 6.28)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob); _novis(ob)
    ng = bpy.data.node_groups.new(name + 'GN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('T', in_out='INPUT', socket_type='NodeSocketFloat')
    t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

    def named(nm, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = nm
        return nd.outputs['Attribute']
    T = gi.outputs['T']
    dr = t.math('DIVIDE', t.math('SUBTRACT', 1.0, t.math('EXPONENT', t.math('MULTIPLY', T, -2.6))), 2.6)
    off = t.vmath('ADD', t.vmath('SCALE', named('v0', 'FLOAT_VECTOR'), scale=dr), t.vmath('SCALE', (-1.5, 0, 0.0), scale=t.math('SUBTRACT', T, dr)))
    spn = t.n('GeometryNodeSetPosition'); t.link(gi.outputs[0], spn.inputs[0]); t.link(off, spn.inputs['Offset'])
    mp = t.n('GeometryNodeMeshToPoints'); t.link(spn.outputs[0], mp.inputs[0])
    oi = t.n('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = pr
    ip = t.n('GeometryNodeInstanceOnPoints')
    t.link(mp.outputs[0], ip.inputs['Points']); t.link(oi.outputs['Geometry'], ip.inputs['Instance'])
    cbr = t.n('ShaderNodeCombineXYZ'); t.set(cbr, 1, named('rr')); t.link(cbr.outputs[0], ip.inputs['Rotation'])
    g = t.math('ADD', 0.15, t.math('MULTIPLY', dr, 3.4))
    t.link(t.math('MULTIPLY', t.math('MULTIPLY', named('sz'), g), t.maprange(T, 0.0, 0.05)), ip.inputs['Scale'])
    t.link(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('gn', 'NODES'); md.node_group = ng
    idn = next(it.identifier for it in ng.interface.items_tree if it.name == 'T')
    from anim import bake
    k = clip
    T_ = np.maximum(0, (k.f - f0) / 24.0)
    bake(ob, f'modifiers["gn"]["{idn}"]', k.bf, T_)
    env = np.clip((k.f - f0) / 0.8, 0, 1) * np.exp(-T_ * 2.1) + 0.0
    bake(m.node_tree, 'nodes["AMP"].outputs[0].default_value', k.bf, amp * env)
    bake(m.node_tree, 'nodes["WARM"].outputs[0].default_value', k.bf, np.exp(-T_ * 3.2))
    return ob
