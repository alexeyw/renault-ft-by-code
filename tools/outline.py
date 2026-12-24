"""How well does the outline of the model fit the outline of the real tank on a photo?
  blender -b --factory-startup --python-exit-code 1 -P tools/outline.py -- models/renault-ft.glb side|left|right|above [out.json]
Searches a plain pinhole camera (7 numbers; on the view from above also the angle of the turret) for the largest overlap:
the area both outlines share, divided by the area either of them covers. 1 is a perfect fit. About a minute for each view.
outlines.npz holds the outlines of the real tank. Two were cut from photos on white, two were drawn by hand; the *_ignore areas do not count."""
import bpy, json, sys
import numpy as np
from math import radians as rad
import os
OUTLINES = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outlines.npz')); BONE = 'turret'

def up(o):
    r = []
    while o.parent: o = o.parent; r.append(o.name)
    return r

def load(glb, bone=None, n=260000):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene; s.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=glb)
    for a in bpy.data.objects:
        if a.animation_data:
            a.animation_data.action = None
            for t in a.animation_data.nla_tracks: t.mute = True
        if a.type == 'ARMATURE':
            for b in a.pose.bones: b.matrix_basis.identity()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); rng = np.random.default_rng(0)
    P, A, T, base = [], [], [], None
    for o in bpy.data.objects:
        if bone and o.name == bone and o.type != 'ARMATURE': base = np.array(o.matrix_world.translation); inside = set()
        if o.type == 'ARMATURE' and bone and bone in o.pose.bones:
            b = o.pose.bones[bone]; base = np.array(o.matrix_world @ b.head)
            inside = {bone} | {c.name for c in b.children_recursive}
    for o in s.objects:
        if o.type != 'MESH' or o.hide_render or 'cosphere' in o.name.lower(): continue
        e = o.evaluated_get(dg); m = e.to_mesh(); m.calc_loop_triangles()
        v = np.empty(len(m.vertices) * 3); m.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
        w = np.array(o.matrix_world); v = v @ w[:3, :3].T + w[:3, 3]
        t = np.empty(len(m.loop_triangles) * 3, np.int64); m.loop_triangles.foreach_get('vertices', t); t = t.reshape(-1, 3)
        P.append(v[t]); A.append(0.5 * np.linalg.norm(np.cross(v[t][:, 1] - v[t][:, 0], v[t][:, 2] - v[t][:, 0]), axis=1))
        flag = np.zeros(len(v), bool)
        if bone:
            names = {g.index for g in o.vertex_groups if g.name in inside}
            for x in o.data.vertices:
                flag[x.index] = sum(g.weight for g in x.groups if g.group in names) > .5
            if (o.parent_type == 'BONE' and o.parent_bone in inside) or o.name == bone or bone in up(o): flag[:] = True
        T.append(flag[t[:, 0]]); e.to_mesh_clear()
    P, A, T = np.concatenate(P), np.concatenate(A), np.concatenate(T)
    k = rng.choice(len(P), n, p=A / A.sum()); u, v = rng.random((2, n)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    Q = P[k, 0] + (P[k, 1] - P[k, 0]) * u[:, None] + (P[k, 2] - P[k, 0]) * v[:, None]
    return Q, T[k], base

def camera(p):
    """az, el, roll, log distance, log focal (in image widths), where the middle of the tank falls in the picture"""
    az, el, ro, ld, lf, cx, cy = p[:7]; f = np.exp(lf)
    d = np.array([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)]); z = -d
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.array([x, y, z])
    r = np.array([cx / f, cy / f, 1]); r /= np.linalg.norm(r)
    v = np.cross([0, 0, 1.], r); c = r[2]; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = (np.eye(3) + K + K @ K / (1 + c)) @ R
    c, s = np.cos(ro), np.sin(ro); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    return d * np.exp(ld), R, f

def outline(Q, p, w, h, turret=None, base=None):
    if turret is not None and len(p) > 7:
        c, s = np.cos(p[7]), np.sin(p[7]); Q = Q.copy(); q = Q[turret] - base
        Q[turret] = np.stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1], q[:, 2]], 1) + base
    pos, R, f = camera(p); q = (Q - pos) @ R.T; ok = q[:, 2] > .05
    x = (q[ok, 0] / q[ok, 2] * f * w + w / 2).astype(int); y = (q[ok, 1] / q[ok, 2] * f * w + h / 2).astype(int)
    k = (x >= 0) & (x < w) & (y >= 0) & (y < h); m = np.zeros((h, w), bool); m[y[k], x[k]] = True
    # close pin holes between the sample points
    n = sum(np.roll(m, s, a).astype(int) for s in (1, -1) for a in (0, 1)); return m | (n >= 3)

def small(m, w):
    k = m.shape[1] // w; h = m.shape[0] // k
    return m[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3)) > .5

def score(m, t, ig):
    a, b = m & ~ig, t & ~ig; return (a & b).sum() / max((a | b).sum(), 1)

def nelder(f, x0, step, n):
    S = [np.array(x0, float)]
    for i, s in enumerate(step): x = S[0].copy(); x[i] += s; S.append(x)
    V = [f(x) for x in S]
    for _ in range(n):
        o = np.argsort(V); S, V = [S[i] for i in o], [V[i] for i in o]
        if V[-1] - V[0] < 2e-5: break
        c = np.mean(S[:-1], 0); r = c + (c - S[-1]); fr = f(r)
        if fr < V[0]:
            e = c + 2 * (c - S[-1]); fe = f(e); S[-1], V[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < V[-2]: S[-1], V[-1] = r, fr
        else:
            k = c + .5 * (S[-1] - c); fk = f(k)
            if fk < V[-1]: S[-1], V[-1] = k, fk
            else:
                S = [S[0]] + [S[0] + .5 * (x - S[0]) for x in S[1:]]; V = [V[0]] + [f(x) for x in S[1:]]
    i = int(np.argmin(V)); return S[i], V[i]

def box(m):
    y, x = np.nonzero(m); return x.min(), x.max(), y.min(), y.max()

def pick(C, n=9):
    """the best starts, but not nine copies of the same one"""
    got = []
    for c in C:
        if all(np.abs((np.array(c[1]) - g[1])[:4] / [rad(8), rad(6), 1, .4]).sum() > 1.4 for g in got): got.append(c)
        if len(got) == n: break
    return got

def fit(Q, T, base, target, ignore, start, free):
    t1, g1, t2, g2 = small(target, 120), small(ignore, 120), small(target, 240), small(ignore, 240)
    q = Q[:50000]; k = T[:50000]; h, w = t1.shape; b = box(t1 & ~g1); C = []
    az0, el0, tu0 = start
    for az in az0 + np.radians(np.arange(-24, 25, 8)):
        for el in el0 + np.radians(np.arange(-12, 13, 6)):
            for ld in np.log([4.5, 6.5, 10]):
                p = [az, el, 0, ld, 0, 0, 0] + ([tu0] if free else [])
                for _ in range(3):     # scale and shift from the bounding boxes
                    m = outline(q, p, w, h, k, base) & ~g1
                    if not m.any(): break
                    a = box(m); p[4] += np.log((b[1] - b[0] + 1) / (a[1] - a[0] + 1)) * .9
                    p[5] += ((b[0] + b[1]) - (a[0] + a[1])) / 2 / w; p[6] += ((b[2] + b[3]) - (a[2] + a[3])) / 2 / w
                    p[4] = min(max(p[4], -1.2), 2.2)
                C.append((-score(outline(q, p, w, h, k, base), t1, g1), p))
    C.sort(key=lambda c: c[0]); st = [rad(4), rad(3), rad(2), .12, .1, .03, .03] + ([rad(15)] if free else [])
    D = [nelder(lambda p: -score(outline(q, p, w, h, k, base), t1, g1), p, st, 260) for _, p in pick(C)]
    D.sort(key=lambda d: d[1]); h2, w2 = t2.shape; best = None
    for x, _ in D[:3]:
        for s in (.5, .25): x, v = nelder(lambda p: -score(outline(Q, p, w2, h2, T, base), t2, g2), x, [i * s for i in st], 260)
        if best is None or v < best[1]: best = (x, v)
    return best[0], -best[1], -C[0][0]

# Rough direction of each photograph: azimuth from the nose (his left is +), height of the camera, turret
VIEW = {'side': (rad(-80), rad(22), 0), 'left': (rad(50), rad(5), 0), 'right': (rad(-95), rad(5), 0), 'above': (rad(-100), rad(45), rad(-35))}
if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]; glb, view = os.path.abspath(a[0]), a[1]
    Q, T, base = load(glb, BONE); lo, hi = Q.min(0), Q.max(0); mid = (lo + hi) / 2; Q = Q - mid; base = base - mid
    tg = OUTLINES[view]; ig = OUTLINES[view + '_ignore'] if view + '_ignore' in OUTLINES else np.zeros_like(tg)
    x, s, _ = fit(Q, T, base, tg, ig, VIEW[view], view == 'above')
    if len(a) > 2:
        f = open(a[2], 'w'); json.dump(dict(view=view, overlap=s, camera=list(map(float, x)), mid=mid.tolist()), f); f.close()
    print('OUTLINE', view, 'overlap %.4f' % s)
