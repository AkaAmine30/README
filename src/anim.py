"""Animation toolkit: monotone spline channels, springs, gait, baking to layered actions."""
import bpy, math, numpy as np
from mathutils import Matrix, Vector, Quaternion

PAD = 6


class Clip:
    def __init__(self, N, off=0):
        self.N = N
        self.bf = np.arange(1 - PAD, N + PAD + 1).astype(float)   # frames written to the scene
        self.f = self.bf + off                                     # authored timeline
        self.n = len(self.f)
        self.t = (self.f - 1) / 24.0

    # -- channels
    def c(self, *keys):
        """monotone cubic through (frame, value) keys: eased extremes, smooth breakdowns, never overshoots"""
        keys = sorted(keys)
        x = np.array([k[0] for k in keys], float); y = np.array([k[1] for k in keys], float)
        f = np.clip(self.f, x[0], x[-1])
        if len(x) == 1: return np.full(self.n, y[0])
        h = np.diff(x); d = np.diff(y) / h
        m = np.zeros(len(x))
        for i in range(1, len(x) - 1):
            if d[i - 1] * d[i] > 0:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        i = np.clip(np.searchsorted(x, f, side='right') - 1, 0, len(x) - 2)
        s = (f - x[i]) / h[i]
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2; h11 = s ** 3 - s ** 2
        return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]

    def v(self, *keys):
        return np.stack([self.c(*[(k[0], k[1][j]) for k in keys]) for j in range(len(keys[0][1]))], -1)

    def const(self, v):
        return np.full(self.n, float(v))

    def drift(self, amp, hz, seed=0):
        """slow organic moving-hold noise (sum of incommensurate sines)"""
        r = np.random.default_rng(seed); o = 0
        for k, a in ((1.0, 1.0), (1.73, 0.5), (2.91, 0.22)):
            o = o + a * np.sin(2 * math.pi * hz * k * self.t + r.random() * 6.28)
        return amp * o / 1.4

    def delay(self, a, frames):
        return np.interp(self.f - frames, self.f, a)

    def spring(self, x, hz=3.0, z=0.35, sub=16):
        """second-order follow-through of x"""
        x = np.asarray(x, float)
        w = 2 * math.pi * hz; dt = 1 / 24 / sub
        out = np.zeros_like(x); p = x[0].copy() if x.ndim > 1 else x[0]; vel = p * 0
        for i in range(self.n):
            a = x[max(i - 1, 0)]; b = x[i]
            for k in range(sub):
                tgt = a + (b - a) * (k + 1) / sub
                acc = w * w * (tgt - p) - 2 * z * w * vel
                vel = vel + acc * dt; p = p + vel * dt
            out[i] = p
        return out

    def pulse(self, beats, sharp=1.0):
        """heartbeat lub-dub envelope. beats=[(frame, amp)]"""
        o = np.zeros(self.n)
        for f0, a in beats:
            for off, aa in ((0, 1.0), (6.0, 0.62)):
                x = self.f - f0 - off
                e = np.where(x < 0, np.exp(-(x / 1.3) ** 2), np.exp(-np.maximum(x, 0) / (5.0 * sharp)))
                o = np.maximum(o, a * aa * e)
        # tiny smoothing
        k = np.array([0.25, 0.5, 0.25])
        return np.convolve(np.pad(o, 1, mode='edge'), k, 'valid')


def smooth(a, n=1):
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(n):
        if a.ndim == 1:
            a = np.convolve(np.pad(a, 1, mode='edge'), k, 'valid')
        else:
            a = np.stack([np.convolve(np.pad(a[:, j], 1, mode='edge'), k, 'valid') for j in range(a.shape[1])], -1)
    return a


# ------------------------------------------------------------------ baking
def channelbag(idb):
    ad = idb.animation_data_create()
    if ad.action is None:
        act = bpy.data.actions.new(idb.name + '_act')
        slot = act.slots.new(id_type=idb.id_type, name=idb.name)
        ad.action = act
        ad.action_slot = slot
        layer = act.layers.new('L')
        layer.strips.new(type='KEYFRAME')
    act = ad.action
    return act.layers[0].strips[0].channelbag(ad.action_slot, ensure=True)


def bake(idb, path, frames, arr, index=-1):
    cb = channelbag(idb)
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        arr = arr[:, None]; idxs = [max(index, 0)]
    else:
        idxs = range(arr.shape[1])
    for j, i in enumerate(idxs):
        for old in [c for c in cb.fcurves if c.data_path == path and c.array_index == i]:
            cb.fcurves.remove(old)
        fc = cb.fcurves.new(path, index=i)
        n = len(frames)
        fc.keyframe_points.add(n)
        co = np.empty(n * 2, np.float32); co[0::2] = frames; co[1::2] = arr[:, j]
        fc.keyframe_points.foreach_set('co', co)
        fc.keyframe_points.foreach_set('interpolation', np.ones(n, np.int32))
        fc.update()


def Rx(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def Ry(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def Rz(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


class ChickCtl:
    """High level pose channels -> baked bones / shape keys / fur params."""
    BONES = ('squash', 'body', 'chest', 'head', 'eye_L', 'eye_R', 'socket_L', 'socket_R', 'lidU_L', 'lidU_R', 'lidD_L', 'lidD_R',
             'jaw', 'flip1_L', 'flip2_L', 'flip3_L', 'flip1_R', 'flip2_R', 'flip3_R', 'foot_L', 'foot_R')

    def __init__(self, clip, rig, body, furs, lids):
        self.k = clip; self.rig = rig; self.body = body; self.furs = furs; self.lids = lids
        z = clip.const(0)
        self.ch = {}
        for n in ('rootx', 'rooty', 'rootz', 'heading',
                  'bob', 'swayx', 'swayy', 'lean', 'roll', 'twist', 'clean', 'croll', 'ctwist',
                  'hpitch', 'hroll', 'hyaw', 'eyaw', 'epitch', 'eyawL', 'eyawR', 'jaw',
                  'sad', 'up', 'dn', 'cheek', 'squint', 'inhale', 'sit', 'puff',
                  'windx', 'windy', 'windz', 'flutter', 'furpuff', 'tx', 'ty', 'tz',
                  'abdL', 'abdR', 'fwdL', 'fwdR', 'curlL', 'curlR', 'twL', 'twR', 'blink'):
            self.ch[n] = z.copy()
        self.ch['squash'] = clip.const(1.0)
        self.ch['lidU'] = clip.const(44); self.ch['lidD'] = clip.const(-42)
        self.ch['lidUL'] = z.copy(); self.ch['lidUR'] = z.copy()       # per-eye offsets
        self.ch['arcU'] = clip.const(0.55); self.ch['arcD'] = clip.const(-0.55)
        self.ch['lroll'] = clip.const(-6)
        self.ch['bshape'] = clip.const(-18)   # where blinks close
        self.feet = None     # dict side -> (pos Nx3 world, yaw deg N, pitch deg N)
        self.rest = {b: np.array(rig.data.bones[b].matrix_local.to_3x3()) for b in self.BONES}

    def __getattr__(self, n):
        ch = object.__getattribute__(self, '__dict__').get('ch')
        if ch is not None and n in ch: return ch[n]
        raise AttributeError(n)

    def set(self, **kw):
        for k, v in kw.items():
            assert k in self.ch, k
            self.ch[k] = v if isinstance(v, np.ndarray) else self.k.const(v)

    def add(self, **kw):
        for k, v in kw.items():
            assert k in self.ch, k
            self.ch[k] = self.ch[k] + v

    def rot(self, b, pitch=0, roll=0, yaw=0):
        n = self.k.n
        p, r, y = [np.broadcast_to(np.asarray(a, float), (n,)) for a in (pitch, roll, yaw)]
        Q = Rz(y) @ Rx(p) @ Ry(r)
        self.rotm(b, Q)

    def rotm(self, b, Q):
        R = self.rest[b]
        L = R.T[None] @ Q @ R[None]
        qs = np.zeros((self.k.n, 4)); prev = None
        for i in range(self.k.n):
            q = Matrix(L[i].tolist()).to_quaternion()
            if prev is not None and prev.dot(q) < 0: q.negate()
            prev = q; qs[i] = q
        pb = self.rig.pose.bones[b]; pb.rotation_mode = 'QUATERNION'
        bake(self.rig, f'pose.bones["{b}"].rotation_quaternion', self.k.bf, qs)

    def loc(self, b, v):
        R = self.rest[b]
        bake(self.rig, f'pose.bones["{b}"].location', self.k.bf, np.asarray(v) @ R)

    def bake_all(self):
        k, c = self.k, self.ch
        f = k.bf
        self.rig.rotation_mode = 'XYZ'
        bake(self.rig, 'location', f, np.stack([c['rootx'], c['rooty'], c['rootz']], -1))
        bake(self.rig, 'rotation_euler', f, np.stack([c['rootx'] * 0, c['rootx'] * 0, np.radians(c['heading'])], -1))
        s = c['squash']
        # squash bone points up (+Y local = world up)
        inv = 1 / np.sqrt(s)
        bake(self.rig, 'pose.bones["squash"].scale', f, np.stack([inv, s, inv], -1))
        self.loc('body', np.stack([c['swayx'], c['swayy'], c['bob']], -1))
        self.rot('body', c['lean'], c['roll'], c['twist'])
        self.loc('chest', np.stack([c['sit'] * 0, c['sit'] * 0, -0.115 * c['sit']], -1))
        self.rot('chest', c['clean'], c['croll'], c['ctwist'])
        self.rot('head', c['hpitch'], c['hroll'], c['hyaw'])
        # lids with soft blink: blink 1 -> both lids meet at bshape
        b = np.clip(c['blink'], 0, 1)
        for sn, sg in (('L', 1), ('R', -1)):
            self.rot('eye_' + sn, c['epitch'] * -1.0, 0, c['eyaw'] + c['eyaw' + sn])
            U = c['lidU'] + c['lidU' + sn]; Dn = c['lidD']
            bb = b
            if getattr(self, 'lid_close', None) is not None:
                bb = np.maximum(b, self.lid_close[sn])
            foll = c['epitch'] * 0.35
            U = U + foll * (1 - bb); Dn = Dn + foll * 0.6 * (1 - bb)
            U = U * (1 - bb) + c['bshape'] * bb; Dn = Dn * (1 - bb) + c['bshape'] * bb
            U = np.maximum(U, Dn + 0.0)
            au = c['arcU'] * (1 - bb) + (-0.80) * bb; ad_ = c['arcD'] * (1 - bb) + (-0.80) * bb
            # lids can never cross: share arc when shut
            shut = np.clip(1 - (U - Dn) / 14.0, 0, 1)
            mid = (au + ad_) / 2
            au2 = au * (1 - shut) + mid * shut; ad2 = ad_ * (1 - shut) + mid * shut
            # lid bones: local +X raises
            for part, val in (('U', U), ('D', Dn)):
                bn = f'lid{part}_{sn}'
                self.rig.pose.bones[bn].rotation_mode = 'XYZ'
                bake(self.rig, f'pose.bones["{bn}"].rotation_euler', f, np.stack([np.radians(val), val * 0, val * 0], -1))
            self.rig.pose.bones['socket_' + sn].rotation_mode = 'XYZ'
            bake(self.rig, f'pose.bones["socket_{sn}"].rotation_euler', f, np.stack([b * 0, np.radians(c['lroll']) * sg, b * 0], -1))
            bake(self.lids['U' + sn].data.shape_keys, 'key_blocks["arch"].value', f, au2)
            bake(self.lids['D' + sn].data.shape_keys, 'key_blocks["arch"].value', f, ad2)
        self.rig.pose.bones['jaw'].rotation_mode = 'XYZ'
        bake(self.rig, 'pose.bones["jaw"].rotation_euler', f, np.stack([-np.radians(c['jaw']), c['jaw'] * 0, c['jaw'] * 0], -1))
        for sn, sg in (('L', 1), ('R', -1)):
            a, fw, cu, tw = c['abd' + sn], c['fwd' + sn], c['curl' + sn], c['tw' + sn]
            self.rot('flip1_' + sn, -fw, -sg * a, sg * tw)
            self.rot('flip2_' + sn, -fw * 0.18, -sg * (cu * 0.5), 0)
            self.rot('flip3_' + sn, -fw * 0.12, -sg * cu, 0)
        # feet: world-locked
        if self.feet is None:
            self.feet = {}
            for sn, sg in (('L', 1), ('R', -1)):
                h = np.radians(c['heading']); lx, ly = sg * 0.205 * getattr(self, 'scale', 1.0), -0.06 * getattr(self, 'scale', 1.0)
                wx = c['rootx'] + lx * np.cos(h) - ly * np.sin(h); wy = c['rooty'] + lx * np.sin(h) + ly * np.cos(h)
                self.feet[sn] = (np.stack([wx, wy, c['rootz']], -1), c['heading'], k.const(0))
        for sn, sg in (('L', 1), ('R', -1)):
            P, yaw, pit = self.feet[sn]
            h = np.radians(c['heading'])
            d = P - np.stack([c['rootx'], c['rooty'], c['rootz']], -1)
            lx = d[:, 0] * np.cos(h) + d[:, 1] * np.sin(h); ly = -d[:, 0] * np.sin(h) + d[:, 1] * np.cos(h)
            sc_ = getattr(self, 'scale', 1.0)       # rig object scale (second, smaller chick)
            off = np.stack([lx / sc_ - sg * 0.205, ly / sc_ + 0.06, d[:, 2] / sc_], -1)
            self.loc('foot_' + sn, off)
            self.rot('foot_' + sn, pit, 0, yaw - c['heading'])
        sk = self.body.data.shape_keys
        m = {'inhale': c['inhale'], 'sit': c['sit'], 'puff': c['puff']}
        for sn in 'LR':
            m['browSad_' + sn] = c['sad']; m['browUp_' + sn] = c['up']; m['browDn_' + sn] = c['dn']; m['cheek_' + sn] = c['cheek']; m['squint_' + sn] = c['squint']
        for n, a in m.items():
            bake(sk, f'key_blocks["{n}"].value', f, a)
        # fur
        ng = self.furs[0].modifiers['FurDeform'].node_group
        ids = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, 'in_out', '') == 'INPUT'}
        # wind is authored in world space -> rotate into the rig heading
        h = np.radians(c['heading'])
        wx = c['windx'] * np.cos(h) + c['windy'] * np.sin(h); wy = -c['windx'] * np.sin(h) + c['windy'] * np.cos(h)
        par = {'WindX': wx, 'WindY': wy, 'WindZ': c['windz'], 'Flutter': c['flutter'], 'Time': k.t + 3.0, 'Puff': c['furpuff'],
               'TuftX': c['tx'], 'TuftY': c['ty'], 'TuftZ': c['tz']}
        for fo in self.furs:
            lid = 'Lid' in fo.name
            for nme, a in par.items():
                scl = 0.0 if lid and nme not in ('Time',) else 1.0
                bake(fo, f'modifiers["FurDeform"]["{ids[nme]}"]', f, a * scl)

    # ---- eyes aim at a world target (second pass, after bake_all)
    def aim_eyes(self, target, weight=1.0, conv=0.6, maxyaw=15, maxpitch=13, bias=0.0, maxconv=6.0, post=None):
        sc = bpy.context.scene
        n = self.k.n
        w = np.broadcast_to(np.asarray(weight, float), (n,))
        yaw = {s: np.zeros(n) for s in 'LR'}; pit = np.zeros(n)
        for i, fr in enumerate(self.k.bf):
            sc.frame_set(int(fr))
            Mh = self.rig.matrix_world @ self.rig.pose.bones['head'].matrix @ self.rig.data.bones['head'].matrix_local.inverted()
            inv = Mh.inverted()
            tl = inv @ Vector(target[i])
            ps = 0
            for sn in 'LR':
                e = self.rig.data.bones['eye_' + sn].head_local
                d = tl - e
                yaw[sn][i] = math.degrees(math.atan2(d.x, -d.y))
                ps += math.degrees(math.atan2(d.z, math.hypot(d.x, d.y))) / 2
            pit[i] = ps
        mean = (yaw['L'] + yaw['R']) / 2; half = (yaw['R'] - yaw['L']) / 2 * conv
        mean = np.clip(mean, -maxyaw, maxyaw) + bias; half = np.clip(half, -1, maxconv); pit = np.clip(pit, -maxpitch, maxpitch)
        self.ch['eyaw'] = self.ch['eyaw'] * (1 - w) + smooth(mean) * w
        self.ch['eyawL'] = -smooth(half) * w; self.ch['eyawR'] = smooth(half) * w
        self.ch['epitch'] = self.ch['epitch'] * (1 - w) + smooth(pit) * w
        if post: post(self)
        self.bake_all()


def walk(clip, start, heading, dist, f0, steps, spf, lat=(0.205, 0.205), lift=0.085, ground=None, roll=8.0, first='L', sink=0.012):
    """Planted-foot waddle. Returns dict of channels + feet."""
    h = math.radians(heading)
    fwd = np.array([math.sin(h), -math.cos(h)]); side = np.array([math.cos(h), math.sin(h)])   # +side = chick's left
    start = np.array(start, float)
    L = dist / max(steps - 1, 1)
    order = [first if i % 2 == 0 else ('R' if first == 'L' else 'L') for i in range(steps)]
    s_at = [min((i + 1) * L, dist) for i in range(steps)]

    def latf(s):
        x = np.clip((s / max(dist, 1e-6) - 0.30) / 0.5, 0, 1); x = x * x * (3 - 2 * x)
        return lat[0] + (lat[1] - lat[0]) * x
    f = clip.f
    feet = {}
    for sn, sg in (('L', 1), ('R', -1)):
        spos = np.zeros(clip.n); lft = np.zeros(clip.n); pit = np.zeros(clip.n); cur = 0.0; la = np.full(clip.n, lat[0]); cl = lat[0]
        for i in range(steps):
            if order[i] != sn: continue
            a, b = f0 + i * spf, f0 + (i + 1) * spf - 0.4
            u = np.clip((f - a) / (b - a), 0, 1)
            e = u * u * u * (u * (6 * u - 15) + 10)
            tgt = s_at[i]
            m = f >= a
            spos = np.where(m, cur + (tgt - cur) * e, spos)
            nl = latf(tgt)
            la = np.where(m, cl + (nl - cl) * e, la)
            arc = np.sin(np.pi * u) ** 1.0 * (0.85 + 0.15 * np.cos(np.pi * u))
            lft = np.where(m & (f <= b), lift * arc, lft)
            pit = np.where(m & (f <= b), 17 * np.sin(np.pi * np.clip(u * 1.25, 0, 1)) * (u < 0.8) - 10 * np.sin(np.pi * np.clip((u - 0.45) / 0.55, 0, 1)), pit)
            cur = tgt; cl = nl
        P = start[None] + fwd[None] * (spos[:, None] + 0.06) + side[None] * (sg * la)[:, None]
        pit = smooth(pit)
        sp = np.sin(np.radians(pit))
        comp = np.where(sp > 0, 0.335 * sp, -0.165 * sp)          # keep the lowest point of the pitched foot on the lift curve
        z = (ground(P[:, 0], P[:, 1]) if ground else 0) - sink + lft + comp
        feet[sn] = (np.stack([P[:, 0], P[:, 1], z], -1), clip.const(heading), pit)
    # root
    total = steps * spf
    u = np.clip((f - f0 + 1) / (total), 0, 1)
    e = np.where(u < 0.12, u * u / 0.24 / (1 - 0.12), np.where(u > 0.82, 1 - (1 - u) ** 2 / (2 * 0.18) / (1 - 0.15) , (u - 0.06) / (1 - 0.15)))
    e = smooth(np.clip(e, 0, 1), 4)
    s = dist * e
    root = start[None] + fwd[None] * s[:, None]
    rk, bk, tk, sk = [(f0 - 2, 0)], [(f0 - 2, 0)], [(f0 - 2, 0)], [(f0 - 2, 1.0)]
    for i in range(steps):
        a = f0 + i * spf
        sg = 1 if order[i] == 'L' else -1
        amp = 1.0 if i < steps - 1 else 0.6
        rk.append((a + spf * 0.48, -sg * roll * amp)); tk.append((a + spf * 0.75, -sg * 6.5 * amp))
        bk.append((a + spf * 0.50, 0.026 * amp)); bk.append((a + spf * 1.02, -0.012))
        sk.append((a + spf * 0.50, 1.018)); sk.append((a + spf * 1.06, 0.982))
    e_ = f0 + total
    for arr, end in ((rk, 0), (bk, 0), (tk, 0), (sk, 1.0)):
        arr.append((e_ + spf * 0.9, end))
    return dict(root=root, feet=feet, roll=clip.c(*rk), bob=clip.c(*bk), twist=clip.c(*tk), squash=clip.c(*sk), end=e_)
