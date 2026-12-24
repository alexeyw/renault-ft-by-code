"""Builds result.glb from nothing but this folder's code.
  blender -b --factory-startup --python-exit-code 1 -P src/build.py -- [out.glb] [--clay] [--tex 4096]"""
import sys, os, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import bpy, numpy as np
from mathutils import Matrix, Vector, Euler
import geo, tank, paint
from geo import Mesh, smooth, unwrap
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
CLAY = '--clay' in args
TEX = int(args[args.index('--tex') + 1]) if '--tex' in args else 4096
OUT = os.path.abspath(args[0]) if args and args[0].endswith('.glb') else os.path.join(HERE, '..', 'result.glb')
T0 = time.time()
def log(*a): print('[%5.1fs]' % (time.time() - T0), *a, flush=True)

FPS, DRIVE_FRAMES = 30, 120
NVAR = 8                               # different shoe paintings

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene; scene.render.fps = FPS

# ---------------------------------------------------------------- 1. geometry
body = Mesh(); tank.hull(body); tank.turret(body)
for s in (-1, 1): tank.frame_side(body, s)
path, LAP, R_IDLER, R_SPROCKET = tank.track_path(); PITCH = LAP / tank.NSHOE
log('track lap %.3f m, pitch %.4f, pin radius idler %.4f, sprocket %.4f' % (LAP, PITCH, R_IDLER, R_SPROCKET))
gear = Mesh()                          # the parts of the running gear, each painted once
G_ROAD, G_TOP, G_IDLER, G_SPR = NVAR, NVAR + 1, NVAR + 2, NVAR + 3
OFF = {}
def gpart(i, fn):
    OFF[i] = Vector((0, 0, 0)) + Vector((2.0 * i, 0, 0)); gear.cur = i; gear.M = Matrix.Translation(OFF[i]); fn(); gear.M = Matrix()
for i in range(NVAR): gpart(i, lambda: tank.shoe(gear, i, PITCH))
gpart(G_ROAD, lambda: tank.wheel_road(gear)); gpart(G_TOP, lambda: tank.wheel_top(gear)); gpart(G_IDLER, lambda: tank.wheel_idler(gear)); gpart(G_SPR, lambda: tank.wheel_sprocket_sector(gear, R_SPROCKET))
ob_body = body.build('body_all'); ob_gear = gear.build('gear_all')
if not CLAY or os.environ.get('DROP'): log('hidden faces dropped:', geo.drop_hidden(ob_body, keep=(tank.BARREL,)))
ob_hull, ob_top = geo.split(ob_body, (0,), 'hull_all'), geo.split(ob_body, range(1, 9), 'top_all'); bpy.data.objects.remove(ob_body)
for o in (ob_hull, ob_top, ob_gear): smooth(o)
log('geometry: body %d tris, gear parts %d tris' % tuple(sum(len(f) - 2 for f in m.f) for m in (body, gear)))

# ---------------------------------------------------------------- 2. unwrap, bake helper maps, paint
if CLAY:
    m = bpy.data.materials.new('clay'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.22, .19, .11, 1); b.inputs['Roughness'].default_value = .55
    MAT_HULL = MAT_TOP = MAT_GEAR = m
    for o in (ob_hull, ob_top, ob_gear): o.data.uv_layers.new(name='UVMap')
else:
    for o in (ob_hull, ob_top): unwrap(o, .0011, worth=geo.face_worth(o))
    unwrap(ob_gear, .002); log('unwrapped')
    paint.RIVETS = body.riv; paint.OFF = OFF
    MAT_HULL = paint.make(ob_hull, 'FT_hull', TEX, 'body', log, (ob_gear,))
    MAT_TOP = paint.make(ob_top, 'FT_turret_frames', TEX, 'body', log, (ob_gear,))
    MAT_GEAR = paint.make(ob_gear, 'FT_running_gear', TEX // 2, 'gear', log, (ob_hull, ob_top))

# ---------------------------------------------------------------- 3. final objects
def extract(ob):
    me = ob.data; g = lambda c, k, n, t=np.float64: (lambda a: (c.foreach_get(k, a), a.reshape(-1, n) if n > 1 else a)[1])(np.empty(len(c) * n, t))
    return dict(co=g(me.vertices, 'co', 3), start=g(me.polygons, 'loop_start', 1, np.int32), tot=g(me.polygons, 'loop_total', 1, np.int32), lv=g(me.loops, 'vertex_index', 1, np.int32),
                nrm=g(me.corner_normals, 'vector', 3), uv=g(me.uv_layers[0].data, 'uv', 2), obj=g(me.attributes['obj'].data, 'value', 1, np.int32))
def take(D, k):
    sel = np.nonzero(D['obj'] == k)[0]; loops = np.concatenate([np.arange(D['start'][i], D['start'][i] + D['tot'][i]) for i in sel])
    vi, inv = np.unique(D['lv'][loops], return_inverse=True)
    return dict(co=D['co'][vi], tot=D['tot'][sel], lv=inv.ravel(), nrm=D['nrm'][loops], uv=D['uv'][loops])
def moved(p, M):
    M = np.array(M); q = dict(p); q['co'] = p['co'] @ M[:3, :3].T + M[:3, 3]; q['nrm'] = p['nrm'] @ np.linalg.inv(M[:3, :3])
    if np.linalg.det(M[:3, :3]) < 0:        # mirrored: turn the faces round
        idx = np.concatenate([np.arange(a, a + n)[::-1] for a, n in zip(np.r_[0, np.cumsum(p['tot'])[:-1]], p['tot'])])
        q['lv'], q['nrm'], q['uv'] = q['lv'][idx], q['nrm'][idx], q['uv'][idx]
    return q
def make(name, parts, mat, parent=None, pivot=(0, 0, 0), groups=None):
    o = 0; co, lv, tot, nrm, uv, vg = [], [], [], [], [], []
    for i, p in enumerate(parts):
        co.append(p['co'] - np.array(pivot)); lv.append(p['lv'] + o); tot.append(p['tot']); nrm.append(p['nrm']); uv.append(p['uv']); vg.append((o, o + len(p['co']))); o += len(p['co'])
    co, lv, tot, nrm, uv = map(np.concatenate, (co, lv, tot, nrm, uv))
    me = bpy.data.meshes.new(name); me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel()); me.loops.add(len(lv)); me.loops.foreach_set('vertex_index', lv.astype(np.int32))
    me.polygons.add(len(tot)); me.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(tot)[:-1]].astype(np.int32))
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv.astype(np.float32).ravel()); me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', [True] * len(tot)); me.normals_split_custom_set(nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)); me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    if parent: ob.parent = parent
    if groups:
        for g, (a, b) in zip(groups, vg): (ob.vertex_groups.get(g) or ob.vertex_groups.new(name=g)).add(list(range(a, b)), 1.0, 'REPLACE')
    return ob
def tris(ob): return sum(len(p.vertices) - 2 for p in ob.data.polygons)

root = bpy.data.objects.new('RenaultFT_73523', None); scene.collection.objects.link(root)
D = extract(ob_hull), extract(ob_top); PIV = {'hull': Vector((0, 1.303, .48)), 'turret': tank.TUR, 'gun': tank.GUNP, 'barrel': tank.GUNP, 'frame_R': Vector(), 'frame_L': Vector()}
PAR = {'hull': None, 'turret': 'hull', 'gun': 'turret', 'barrel': 'gun', 'frame_R': None, 'frame_L': None}
OB = {}
for k, nm in enumerate(tank.NAMES):
    par = OB.get(PAR[nm]); ob = make(nm, [take(D[k > 0], k)], MAT_TOP if k else MAT_HULL, par or root, PIV[nm]); ob.location = PIV[nm] - (PIV[PAR[nm]] if par else Vector((0, 0, -tank.LIFT))); OB[nm] = ob
# muzzle flash: four long sheets crossed on the bore and two bursts across it, scaled to nothing except in the firing frames
v, uv = [], []
for k in range(4):
    t = k * math.pi / 4 + .2; c, d = .21 * math.cos(t), .21 * math.sin(t); v += [(-c, .02, -d), (-c, -.78, -d), (c, -.78, d), (c, .02, d)]; uv += [(0, 0), (.5, 0), (.5, 1), (0, 1)]
for y, r, t in ((-.05, .20, .3), (-.20, .25, 1.4)): v += [(r * math.cos(t + i * math.pi / 2), y, r * math.sin(t + i * math.pi / 2)) for i in range(4)]; uv += [(.5, 0), (1, 0), (1, 1), (.5, 1)]
fm = bpy.data.meshes.new('muzzle_flash'); fm.from_pydata(v, [], [tuple(range(i, i + 4)) for i in range(0, len(v), 4)]); fo = bpy.data.objects.new('muzzle_flash', fm); scene.collection.objects.link(fo)
fm.uv_layers.new(name='UVMap').data.foreach_set('uv', [q for p in uv for q in p]); fm.materials.append(paint.flash_material())
fo.parent = OB['barrel']; fo.location = Vector((-.13, tank.MUZ - .005, 1.727)) - tank.GUNP; fo.scale = (.001,) * 3; OB['flash'] = fo

# running gear: one skinned mesh and one 50-bone rig per side
def path_at(s):
    q = (s / LAP % 1.0) * len(path); i = int(q); f = q - i; return path[i] * (1 - f) + path[(i + 1) % len(path)] * f
def shoe_matrix(s):
    a, b = path_at(s), path_at(s + PITCH); t = (b - a) / np.linalg.norm(b - a); y = Vector((0, t[0], t[1])); z = Vector((0, t[1], -t[0])); x = y.cross(z)
    M = Matrix((x, y, z)).transposed().to_4x4(); M.translation = (tank.CX, a[0], a[1]); return M
i0 = int(np.argmin(np.hypot(path[:, 0] - (tank.YS + R_SPROCKET), path[:, 1] - tank.ZS))); a0 = path[i0]
# phase of the sprocket: put a pocket under the pin nearest to its rear
s_pins = np.arange(tank.NSHOE) * PITCH; sp = min(s_pins, key=lambda s: np.linalg.norm(path_at(s) - a0)); pp = path_at(sp); PH = math.atan2(pp[1] - tank.ZS, pp[0] - tank.YS)
top_n = [min(range(len(path)), key=lambda i: abs(path[i][0] - y) + (10 if path[i][1] < .55 else 0)) for y, z in tank.GIRD]
WHEELS = {'idler': (G_IDLER, tank.YI, tank.ZI, 3), 'sprocket': (G_SPR, tank.YS, tank.ZS, tank.NSHOE / 7)}
for k, y in enumerate(tank.ROAD_Y):
    WHEELS['road_%d' % (k + 1)] = (G_ROAD, y, .084 + .031 + .0946, 13)
for k, (y, z) in enumerate(tank.GIRD): WHEELS['top_%d' % (k + 1)] = (G_TOP, y, z, 20)
GD = extract(ob_gear); PT = {i: moved(take(GD, i), Matrix.Translation(-OFF[i])) for i in OFF}
S = Matrix.Scale(-1, 4, (1, 0, 0)); RIG = {}
def wheel_matrix(nm, turn):
    g, y, z, n = WHEELS[nm]; return Matrix.Translation((tank.CX, y, z)) @ Matrix.Rotation(turn * n * math.tau + (PH if nm == 'sprocket' else 0), 4, 'X')
for side in 'RL':
    parts, groups, rest = [], [], {}
    for i in range(tank.NSHOE):
        nm = 'shoe_%02d' % (i + 1); rest[nm] = shoe_matrix(i * PITCH); parts.append(moved(PT[i * 5 % NVAR], rest[nm])); groups.append(nm)
    for nm in WHEELS:
        rest[nm] = wheel_matrix(nm, 0)
        if nm == 'sprocket':
            for k in range(7): parts.append(moved(PT[G_SPR], rest[nm] @ Matrix.Rotation(k * math.tau / 7, 4, 'X'))); groups.append(nm)
        else: parts.append(moved(PT[WHEELS[nm][0]], rest[nm])); groups.append(nm)
    if side == 'L':                     # wheels are mirrored; shoes are symmetric and only change place, so their cast figures stay readable
        rest = {k: S @ m @ S for k, m in rest.items()}; parts = [moved(PT[i * 5 % NVAR], rest[g]) if i < tank.NSHOE else moved(p, S) for i, (p, g) in enumerate(zip(parts, groups))]
    arm = bpy.data.armatures.new('rig_' + side); rig = bpy.data.objects.new('rig_' + side, arm); scene.collection.objects.link(rig); rig.parent = root; rig.location.z = tank.LIFT
    bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
    for nm, m in rest.items(): e = arm.edit_bones.new(nm); e.head = (0, 0, 0); e.tail = (0, .06, 0); e.matrix = m
    bpy.ops.object.mode_set(mode='OBJECT')
    ob = make('gear_' + side, parts, MAT_GEAR, rig, groups=groups); ob.modifiers.new('rig', 'ARMATURE').object = rig
    RIG[side] = (rig, rest); OB['gear_' + side] = ob
for o in (ob_hull, ob_top, ob_gear): bpy.data.objects.remove(o)
log('tris: ' + ', '.join('%s %d' % (k, tris(o)) for k, o in OB.items()), 'total', sum(tris(o) for o in OB.values()))

# ---------------------------------------------------------------- 4. clips
import anim
anim.make(OB, RIG, dict(fps=FPS, drive=DRIVE_FRAMES, lap=LAP, shoe=lambda i, u: shoe_matrix(i * PITCH + u * LAP), wheel=wheel_matrix, wheels=list(WHEELS), n=tank.NSHOE, S=S))
log('clips made; drive speed %.3f m/s' % (LAP / (DRIVE_FRAMES / FPS)))

# ---------------------------------------------------------------- 5. export
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_yup=True, export_apply=False, export_animations=True, export_animation_mode='NLA_TRACKS', export_force_sampling=True,
                          export_frame_range=False, export_anim_slide_to_zero=True, export_optimize_animation_size=True, export_skins=True, export_def_bones=False, export_rest_position_armature=True,
                          export_image_format='AUTO', export_tangents=False, export_extras=False)
log('wrote', OUT, '%.1f MB' % (os.path.getsize(OUT) / 1e6))
