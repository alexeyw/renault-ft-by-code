"""Small mesh kit: every part is built from metres, tagged with a paint kind, and collected into one Mesh."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector, Matrix

# paint kinds, read by paint.py
CAMO, TRACK, DARK, STRAP, CHAIN, GUN, BORE, BARE = range(8)


def V(*a): return Vector(a[0] if len(a) == 1 else a)


def frame(n, up=(0, 0, 1)):
    """3x3 matrix whose Z is n."""
    n = V(n).normalized(); up = V(up)
    if abs(n.dot(up.normalized())) > .95: up = V(0, 1, 0)
    x = up.cross(n).normalized(); y = n.cross(x)
    return Matrix((x, y, n)).transposed()


class Mesh:
    def __init__(self):
        self.v, self.f, self.tag, self.small, self.obj = [], [], [], [], []
        self.cur = 0            # which final object the next parts belong to
        self.M = Matrix()       # transform applied to every added part
        self.islands = 0
        self.riv = []           # every rivet: place, normal, radius (the paint puts dirt under them)

    # ---- core
    def add(self, verts, faces, tag=CAMO, small=False, flip=False):
        o = len(self.v); M = self.M
        self.v += [tuple(M @ V(p)) for p in verts]
        if M.determinant() < 0: flip = not flip
        self.f += [tuple(o + i for i in (reversed(f) if flip else f)) for f in faces]
        k = -1
        if small: k = self.islands; self.islands += 1
        self.tag += [tag] * len(faces); self.small += [k] * len(faces); self.obj += [self.cur] * len(faces)

    def solid(self, verts, faces, tag=CAMO, bevel=0.0, seg=1, angle=30):
        """Closed part; normals are fixed and hard edges bevelled."""
        bm = bmesh.new(); vs = [bm.verts.new(p) for p in verts]
        for f in faces: bm.faces.new([vs[i] for i in f])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if bevel > 0:
            es = [e for e in bm.edges if e.is_manifold and e.calc_face_angle(0) > math.radians(angle)]
            bmesh.ops.bevel(bm, geom=es, offset=bevel, segments=seg, profile=.5, affect='EDGES', clamp_overlap=True)
        bm.verts.index_update()
        self.add([v.co[:] for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces], tag)
        bm.free()

    # ---- parts
    def prism(self, poly, axis, a, b, tag=CAMO, bevel=.002, seg=1):
        """Extrude a 2D outline. axis 'x': outline is (y,z); 'y': (x,z); 'z': (x,y)."""
        def p(u, v, w): return {'x': (w, u, v), 'y': (u, w, v), 'z': (u, v, w)}[axis]
        n = len(poly)
        vs = [p(u, v, a) for u, v in poly] + [p(u, v, b) for u, v in poly]
        fs = [list(range(n)), list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        self.solid(vs, fs, tag, bevel, seg)

    def box(self, c, s, tag=CAMO, bevel=.002, rot=None, seg=1):
        c = V(c); h = V(s) / 2; vs = []
        for x in (-1, 1):
            for y in (-1, 1):
                for z in (-1, 1):
                    q = V(x * h.x, y * h.y, z * h.z); vs.append((rot @ q if rot else q) + c)
        self.solid(vs, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], tag, bevel, seg)

    def bar(self, a, b, w, t, up=(0, 0, 1), tag=CAMO, bevel=.002):
        """Flat bar from a to b: w across (in 'up'), t thick."""
        a, b, up = V(a), V(b), V(up); d = b - a; L = d.length; d.normalize()
        s = d.cross(up).normalized(); u = s.cross(d)
        self.box((a + b) / 2, (L, t, w), tag, bevel, Matrix((d, s, u)).transposed())

    def plate(self, corners, t, tag=CAMO, bevel=.002, n=None):
        """Flat plate of thickness t standing on the given (planar) corners, outward along n."""
        c = [V(p) for p in corners]; k = len(c)
        if n is None: n = (c[1] - c[0]).cross(c[2] - c[1])
        n = V(n).normalized() * t
        self.solid(c + [p + n for p in c], [list(range(k)), list(range(k, 2 * k))] +
                   [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)], tag, bevel)

    def lathe(self, prof, o, n=(0, 0, 1), seg=24, tag=CAMO, small=False, up=(0, 0, 1), a0=0.0, a1=2 * math.pi):
        """Turn a profile [(radius, height)...] around axis n through o."""
        R = frame(n, up); o = V(o); vs = []; rows = []; full = abs(a1 - a0 - 2 * math.pi) < 1e-6
        m = seg if full else seg + 1
        for r, h in prof:
            if r < 1e-6: rows.append([len(vs)]); vs.append(o + R @ V(0, 0, h)); continue
            row = []
            for i in range(m):
                a = a0 + (a1 - a0) * i / seg
                row.append(len(vs)); vs.append(o + R @ V(r * math.cos(a), r * math.sin(a), h))
            rows.append(row)
        fs = []
        for A, B in zip(rows, rows[1:]):
            for i in range(seg):
                j = (i + 1) % m
                if len(A) == 1 and len(B) == 1: continue
                if len(A) == 1: fs.append((A[0], B[j], B[i]))
                elif len(B) == 1: fs.append((A[i], A[j], B[0]))
                else: fs.append((A[i], A[j], B[j], B[i]))
        self.add(vs, fs, tag, small)

    def cyl(self, a, b, r, seg=16, tag=CAMO, ch=.002, r2=None):
        a, b = V(a), V(b); L = (b - a).length; r2 = r if r2 is None else r2; ch = min(ch, L / 3, r / 3)
        self.lathe([(0, 0), (r - ch, 0), (r, ch), (r2, L - ch), (r2 - ch, L), (0, L)], a, b - a, seg, tag)

    def rivet(self, p, n, r=.0125, h=.0105, seg=8, tag=CAMO):
        q, m = self.M @ V(p), (self.M.to_3x3() @ V(n)).normalized(); self.riv.append((*q, *m, r))
        self.lathe([(r, -.001), (r * .74, h * .62), (0, h * 1.12)], p, n, seg, tag, small=True)

    def bolt(self, p, n, r=.018, h=.014, stud=.012, tag=CAMO, washer=True):
        """Hex nut with washer and stud end."""
        n = V(n).normalized(); p = V(p)
        if washer: self.lathe([(r * 1.35, 0), (r * 1.3, .003), (r, .003)], p, n, 10, tag, small=True)
        self.lathe([(r, .002), (r, h * .85), (r * .82, h), (r * .5, h), (r * .5, h + stud * .8), (r * .35, h + stud), (0, h + stud)], p, n, 6, tag, small=True)

    def tube(self, pts, r, seg=8, tag=CAMO, caps=True, closed=False):
        pts = [V(p) for p in pts]; n = len(pts); vs = []; fs = []; prev = None
        for i, p in enumerate(pts):
            t = (pts[(i + 1) % n] - pts[i - 1]) if closed else (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
            t.normalize()
            if prev is None:
                prev = t.orthogonal().normalized()
            u = (prev - t * prev.dot(t)).normalized(); prev = u; w = t.cross(u)
            vs += [p + (u * math.cos(a) + w * math.sin(a)) * r for a in [2 * math.pi * k / seg for k in range(seg)]]
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            fs += [(i * seg + k, i * seg + (k + 1) % seg, j * seg + (k + 1) % seg, j * seg + k) for k in range(seg)]
        if caps and not closed: fs += [tuple(reversed(range(seg))), tuple((n - 1) * seg + k for k in range(seg))]
        self.add(vs, fs, tag)

    def link(self, c, d, side, L=.062, W=.042, r=.0075, tag=CHAIN):
        """One chain link: long along d, wide along side."""
        c, d = V(c), V(d).normalized(); s = V(side); s = (s - d * s.dot(d)).normalized(); R = W / 2 - r; H = L / 2 - W / 2
        pts = []
        for k in range(7): a = math.pi * k / 6; pts.append(c + d * (H + R * math.sin(a)) + s * R * math.cos(a))
        for k in range(7): a = math.pi * k / 6; pts.append(c - d * (H + R * math.sin(a)) - s * R * math.cos(a))
        o = self.islands; self.islands += 1; k0 = len(self.f)
        self.tube(pts, r, 6, tag, closed=True)
        for i in range(k0, len(self.f)): self.small[i] = -2     # auto-unwrapped, low texel share

    # ---- output
    def build(self, name):
        me = bpy.data.meshes.new(name); me.from_pydata(self.v, [], self.f); me.update()
        for nm, arr in (('tag', self.tag), ('small', self.small), ('obj', self.obj)):
            me.attributes.new(nm, 'INT', 'FACE').data.foreach_set('value', arr)
        ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
        return ob


def smooth(ob, angle=48):
    """Soft bevels, flat plates: smooth shading, sharp edges by angle, area-weighted normals."""
    me = ob.data
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(angle))
    m = ob.modifiers.new('wn', 'WEIGHTED_NORMAL'); m.keep_sharp = True; m.weight = 80
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier='wn')


def split(ob, ids, name):
    """Copy of ob with only the faces of the given final objects."""
    me = ob.data.copy(); me.name = name; bm = bmesh.new(); bm.from_mesh(me); la = bm.faces.layers.int['obj']
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[la] not in ids], context='FACES'); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def drop_hidden(ob, reach=.035, keep=()):
    """Delete faces that nothing can see: every ray from them ends within a few centimetres."""
    from mathutils.bvhtree import BVHTree
    me = ob.data; vs = [v.co for v in me.vertices]; bvh = BVHTree.FromPolygons(vs, [p.vertices[:] for p in me.polygons]); rnd = np.random.default_rng(1)
    dirs = rnd.normal(size=(40, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True); dirs = [Vector(d) for d in dirs]
    ob_id = me.attributes['obj'].data; hide = []
    for p in me.polygons:
        if ob_id[p.index].value in keep: continue
        n = p.normal; pts = [p.center] + [p.center.lerp(vs[i], .85) for i in p.vertices[:8]]; seen = False
        for q in pts:
            for d in dirs[:40 // len(pts) + 4]:
                if d.dot(n) < 0: d = -d
                hit = bvh.ray_cast(q + n * .0025, d, 3.0)
                if hit[0] is None or (hit[1].dot(d) < 0 and hit[3] > reach): seen = True; break      # a back side means: inside a solid
            if seen: break
        if not seen:            # second look along the rim: a face may show only as a sliver
            c = [vs[i] for i in p.vertices]; rim = [p.center.lerp(v, .97) for v in c] + [p.center.lerp(c[i].lerp(c[i - 1], .5), .97) for i in range(len(c))]
            for q in rim:
                for d in dirs:
                    if d.dot(n) < 0: d = -d
                    hit = bvh.ray_cast(q + n * .0012, d, 3.0)
                    if hit[0] is None or (hit[1].dot(d) < 0 and hit[3] > reach): seen = True; break
                if seen: break
        if not seen: hide.append(p.index)
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.faces[i] for i in hide], context='FACES'); bm.to_mesh(me); bm.free(); return len(hide)


def face_worth(ob):
    """Texture share per face: full where the face looks into the open, less for undersides and the insides of frames."""
    from mathutils.bvhtree import BVHTree
    me = ob.data; bvh = BVHTree.FromPolygons([v.co for v in me.vertices], [p.vertices[:] for p in me.polygons]); rnd = np.random.default_rng(2)
    dirs = rnd.normal(size=(16, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True); dirs = [Vector(d) for d in dirs]; w = np.empty(len(me.polygons), np.float32)
    for p in me.polygons:
        n = p.normal; o = p.center + n * .0008; k = 0
        for d in dirs: d = -d if d.dot(n) < 0 else d; k += bvh.ray_cast(o, d, .45)[0] is None
        w[p.index] = min(1, .38 + 1.3 * k / 16) * (.45 if n.z < -.75 else 1)
    return w


def scale_islands(ob, w):
    """Scale every UV island by the area-weighted mean of w."""
    me = ob.data; uv = me.uv_layers[0]; a = np.empty(len(me.loops) * 2); uv.data.foreach_get('uv', a); a = a.reshape(-1, 2); par = list(range(len(me.polygons)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    seen = {}; r = np.round(a * 20000).astype(np.int64)
    for p in me.polygons:
        for li in p.loop_indices:
            k = (me.loops[li].vertex_index, r[li][0], r[li][1]); j = seen.setdefault(k, p.index)
            if j != p.index: par[find(p.index)] = find(j)
    g = {}
    for p in me.polygons: g.setdefault(find(p.index), []).append(p)
    for ps in g.values():
        A = sum(p.area for p in ps) + 1e-12; s = sum(p.area * w[p.index] for p in ps) / A; li = np.concatenate([np.arange(p.loop_start, p.loop_start + p.loop_total) for p in ps]); c = a[li].mean(0); a[li] = c + (a[li] - c) * s
    uv.data.foreach_set('uv', a.ravel())


def unwrap(ob, margin=.0012, shape='CONCAVE', worth=None):
    """Metric UVs: rivets flat from above, everything else by smart projection, then packed as one atlas."""
    me = ob.data; uv = me.uv_layers.new(name='UVMap') if not me.uv_layers else me.uv_layers[0]
    small = np.empty(len(me.polygons), int); me.attributes['small'].data.foreach_get('value', small)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects: o.select_set(False)
    ob.select_set(True)
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    me.polygons.foreach_set('select', small < 0)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    uv = me.uv_layers[0]; uvs = np.empty(len(me.loops) * 2); uv.data.foreach_get('uv', uvs); uvs = uvs.reshape(-1, 2)
    groups = {}
    for p in me.polygons:
        if small[p.index] >= 0: groups.setdefault(int(small[p.index]), []).append(p)
    for g in groups.values():
        n = np.zeros(3)
        for p in g: n += np.array(p.normal) * p.area
        R = np.array(frame(n if np.linalg.norm(n) > 1e-9 else (0, 0, 1)))
        for p in g:
            for li in p.loop_indices: uvs[li] = (co[me.loops[li].vertex_index] @ R)[:2]
    uv.data.foreach_set('uv', uvs.ravel())
    me.polygons.foreach_set('select', [True] * len(me.polygons))
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    if worth is not None: bpy.ops.object.mode_set(mode='OBJECT'); scale_islands(ob, worth); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, rotate_method='CARDINAL', scale=True, margin_method='FRACTION', margin=margin, shape_method=shape)
    bpy.ops.object.mode_set(mode='OBJECT')
