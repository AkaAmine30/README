"""Geometric audit: penetration, foot contact / slide, jerk. blender -b -P audit.py -- 1 2 3 4 5 6"""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
from mathutils import Vector
from mathutils.bvhtree import BVHTree
shots = sys.argv[sys.argv.index('--') + 1:]


def verts(ob, dg):
    e = ob.evaluated_get(dg); me = e.to_mesh()
    n = len(me.vertices); a = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', a); a = a.reshape(-1, 3)
    M = np.array(e.matrix_world)
    w = a @ M[:3, :3].T + M[:3, 3]
    polys = [tuple(p.vertices) for p in me.polygons] if ob.name == 'Body' else None
    e.to_mesh_clear()
    return w, polys


POL = None
for s in shots:
    bpy.ops.wm.open_mainfile(filepath=f'{ROOT}/build/shot{s}.blend')
    sc = bpy.context.scene
    for o in bpy.data.objects:
        if o.type == 'CURVES' or o.name.startswith(('Flakes', 'Drift', 'Burst', 'Puff', 'Stars', 'Aurora', 'Mountains', 'Ice', 'Shaft')):
            o.hide_viewport = True
    g = bpy.data.objects['Ground']
    dg = bpy.context.evaluated_depsgraph_get()
    gt = BVHTree.FromObject(g, dg)
    N = sc.frame_end
    res = {k: [] for k in ('star', 'beak', 'flipL', 'flipR', 'starbeak', 'footz', 'bodyz')}
    fp = {'L': [], 'R': []}; hd = []; stp = []
    for f in range(1, N + 1):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
        B, pol = verts(bpy.data.objects['Body'], dg)
        if POL is None: POL = pol
        bt = BVHTree.FromPolygons([Vector(v) for v in B], POL)

        def depth(P):
            m = -9
            for p in P:
                loc, nrm, idx, dist = bt.find_nearest(Vector(p))
                votes = 0
                for dr in (Vector((0.013, 0.021, 1.0)), Vector((0.61, -0.33, 0.72)), Vector((-0.47, 0.58, 0.66))):
                    dr = dr.normalized(); o = Vector(p); n_ = 0
                    for _ in range(40):
                        h_ = bt.ray_cast(o, dr)
                        if h_[0] is None: break
                        n_ += 1; o = h_[0] + dr * 1e-5
                    votes += n_ % 2
                d = dist if votes >= 2 else -dist
                if d > m: m = d
            return m
        St, _ = verts(bpy.data.objects['Star'], dg)
        res['star'].append(depth(St[::9]))
        bk = []
        for nm in ('BeakU', 'BeakD'):
            b, _ = verts(bpy.data.objects[nm], dg)
            bo = bpy.data.objects[nm].matrix_world
            loc = np.array([(bo.inverted() @ Vector(p))[1] for p in b[::11]])
            bk.append(b[::11][loc < -0.17])          # the part that should be outside
        bk = np.concatenate(bk)
        res['beak'].append(depth(bk))
        res['starbeak'].append(min(np.linalg.norm(St[:, None, :] - bk[None, :, :], axis=2).min(), 9))
        for sn in 'LR':
            F, _ = verts(bpy.data.objects['Flip_' + sn], dg)
            rest = np.zeros(len(F) * 3, np.float32); bpy.data.objects['Flip_' + sn].data.vertices.foreach_get('co', rest)
            z = rest.reshape(-1, 3)[:, 2]
            res['flip' + sn].append(depth(F[z < 0.72][::5]))
            ft, _ = verts(bpy.data.objects['Foot_' + sn], dg)
            c = ft.mean(0); fp[sn].append(c)
            h = gt.ray_cast(Vector((c[0], c[1], 5)), Vector((0, 0, -1)))[0]
            res['footz'].append(ft[:, 2].min() - (h.z if h else 0))
        hd.append(np.array(bpy.data.objects['ChickRig'].matrix_world @ bpy.data.objects['ChickRig'].pose.bones['head'].tail))
        stp.append(St.mean(0))
    hd = np.array(hd); stp = np.array(stp)
    print(f'AUDIT shot {s}:')
    for k in ('star', 'beak', 'flipL', 'flipR'):
        a = np.array(res[k]); print('   %-8s max penetration %.4f at f%d   frames>0.005: %s' % (k, a.max(), a.argmax() + 1, [int(x) for x in (np.nonzero(a > 0.005)[0] + 1)][:40]))
    a = np.array(res['starbeak']); print('   star-beak min dist %.4f at f%d' % (a.min(), a.argmin() + 1))
    a = np.array(res['footz']).reshape(-1, 2); print('   foot sole above ground: min %.3f max %.3f (planted median %.3f)' % (a.min(), a.max(), np.median(a)))
    for sn in 'LR':
        P = np.array(fp[sn]); v = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1); z = a[1:, 0 if sn == 'L' else 1]
        low = z < np.median(a) + 0.002
        print('   foot %s slide while planted: max %.4f/frame' % (sn, v[low & (v < 1)].max() if low.any() else 0), ' frames', [int(x) for x in (np.nonzero(low & (v > 0.004))[0] + 2)][:12])
    for nm, P in (('head', hd), ('star', stp)):
        j = np.linalg.norm(np.diff(P, 3, axis=0), axis=1)
        print('   %s peak speed %.3f  peak jerk %.4f at f%d' % (nm, np.linalg.norm(np.diff(P, axis=0), axis=1).max(), j.max(), j.argmax() + 3))
