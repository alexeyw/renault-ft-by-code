"""Reads a GLB without Blender's importer and checks what the game will get.
   <blender's python> tools/check.py [file.glb]      (needs only numpy)"""
import sys, os, json, struct, numpy as np
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'result.glb')
b = open(f, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); B = b[28 + n:]
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
def acc(i):
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; c = NC[a['type']]; t = np.dtype(CT[a['componentType']]); o = v.get('byteOffset', 0) + a.get('byteOffset', 0); s = v.get('byteStride') or t.itemsize * c
    return np.ndarray((a['count'], c), t, B, o, (s, t.itemsize)).copy()
def quat(q): x, y, z, w = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
N = J['nodes']; par = {c: i for i, m in enumerate(N) for c in m.get('children', [])}; ID = {m.get('name'): i for i, m in enumerate(N)}
CL = {}
for a in J['animations']:
    d = CL[a['name']] = {}
    for c in a['channels']: s = a['samplers'][c['sampler']]; d[c['target']['node'], c['target']['path']] = (acc(s['input'])[:, 0], acc(s['output']), s.get('interpolation', 'LINEAR'))
def value(clip, i, path, t):
    k = CL[clip].get((i, path)) if clip else None
    if k is None: return np.array(N[i].get(path, dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])[path]), float)
    T, V, _ = k; j = int(np.clip(np.searchsorted(T, t, 'right') - 1, 0, max(len(T) - 2, 0)))
    if len(T) == 1: return V[0].astype(float)
    u = np.clip((t - T[j]) / (T[j + 1] - T[j]), 0, 1); a, c = V[j].astype(float), V[j + 1].astype(float)
    if path == 'rotation' and a @ c < 0: c = -c
    r = a * (1 - u) + c * u; return r / np.linalg.norm(r) if path == 'rotation' else r
def world(clip, i, t):
    M = np.eye(4); M[:3, :3] = quat(value(clip, i, 'rotation', t)) * value(clip, i, 'scale', t); M[:3, 3] = value(clip, i, 'translation', t); return world(clip, par[i], t) @ M if i in par else M
def points(clip, t, names=None):
    out = {}
    for i, m in enumerate(N):
        if 'mesh' not in m or (names and m['name'] not in names): continue
        P = []
        for p in J['meshes'][m['mesh']]['primitives']:
            v = acc(p['attributes']['POSITION']).astype(float); v = np.c_[v, np.ones(len(v))]
            if 'skin' in m:
                s = J['skins'][m['skin']]; I = acc(s['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1); M = np.array([world(clip, j, t) @ I[k] for k, j in enumerate(s['joints'])]); q = acc(p['attributes']['JOINTS_0'])[:, 0]; P.append(np.einsum('nij,nj->ni', M[q], v)[:, :3])
            else: P.append((v @ world(clip, i, t).T)[:, :3])
        out[m['name']] = np.concatenate(P)
    return out
print('clips:', {k: '%.2f s' % max(v[0].max() for v in d.values()) for k, d in CL.items()})
R = points(None, 0); A = np.concatenate([v for k, v in R.items() if k != 'muzzle_flash']); print('box min', A.min(0).round(3), 'max', A.max(0).round(3), 'size', np.ptp(A, 0).round(3))
print('gun looks along +Z:', R['barrel'][:, 2].max() > R['turret'][:, 2].max(), ' tail at', A[:, 2].min().round(2))
for clip, d in CL.items():
    T = max(v[0].max() for v in d.values()); a, c = points(clip, 0), points(clip, T); print(clip, 'last pose against first pose, worst point per mesh, mm:', {k: round(float(np.linalg.norm(a[k] - c[k], axis=1).max() * 1000), 2) for k in a if not k.startswith('gear') or clip != 'drive'})
    if clip == 'drive':                                                # a sprocket may stop some teeth further on: its sectors are the same, so each point must land on a point with the same place in the texture
        for m in ('gear_L', 'gear_R'):
            uv = np.concatenate([acc(p['attributes']['TEXCOORD_0']) for n in N if n.get('name') == m and 'mesh' in n for p in J['meshes'][n['mesh']]['primitives']]).astype(float)
            A0, A1 = np.c_[a[m], uv], np.c_[c[m], uv]; moved = np.nonzero(np.linalg.norm(a[m] - c[m], axis=1) > 1e-5)[0]; worst = 0
            for k in np.array_split(moved, max(1, len(moved) // 400)):
                if len(k): worst = max(worst, np.abs(A1[k, None] - A0[None, moved]).max(2).min(1).max())
            print('  ', m, 'points not back in their own place:', len(moved), 'of', len(uv), '- the farthest from a point that looks the same, mm: %.3f' % (worst * 1000))
    lo = [min(points(clip, t, ('gear_R', 'gear_L'))[k][:, 1].min() for k in ('gear_R', 'gear_L')) for t in np.linspace(0, T, 9)]; print('   lowest track point through the clip, mm: %.1f .. %.1f' % (min(lo) * 1000, max(lo) * 1000))
# speed: shoes that lie on the ground must move straight back (-Z) at one speed
for side, s in zip('RL', J['skins']):
    sh = [j for j in s['joints'] if N[j]['name'].startswith('shoe')]; v = []
    for t in np.linspace(.1, 3.7, 25):
        for j in sh:
            p, q = world('drive', j, t)[:3, 3], world('drive', j, t + 1 / 30)[:3, 3]
            if p[1] < min(world('drive', k, t)[1, 3] for k in sh) + .002: v.append((q - p) * 30)
    v = np.array(v); print('ground shoes', s.get('name'), 'velocity m/s mean', v.mean(0).round(3), 'spread', v.std(0).round(3))
b0 = world('fire', ID['barrel'], 0)
for t in (0, 1.0, 1.7, 2.4, 76 / 30, 3.0, 4.0, 5.2):
    g = world('fire', ID['barrel'], t); d = g[:3, 2]; print('fire t=%.2f  yaw %6.1f deg  elevation %5.1f  recoil %.3f m  flash %.2f' % (t, np.degrees(np.arctan2(d[0], d[2])), np.degrees(np.arcsin(d[1])), np.linalg.norm(value('fire', ID['barrel'], 'translation', t) - value('fire', ID['barrel'], 'translation', 0)), value('fire', ID['muzzle_flash'], 'scale', t)[0]))
print('triangles:', {J['nodes'][i]['name']: sum(J['accessors'][p['indices']]['count'] // 3 for p in J['meshes'][m['mesh']]['primitives']) for i, m in enumerate(N) if 'mesh' in m}); print('file %.1f MB' % (len(b) / 1e6), 'materials', [(m['name'], m.get('alphaMode', 'OPAQUE'), 'two-sided' if m.get('doubleSided') else 'one-sided') for m in J['materials']], [(i['name'], i['mimeType']) for i in J['images']])
