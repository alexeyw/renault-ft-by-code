"""Renders result.glb from the solved cameras of the three photos and puts photo and render side by side.
  blender -b --factory-startup -P tools/compare.py -- out_dir [side left front rear top] [--w 960] [--spp 48] [--clip fire --frame 76] [--glb file]"""
import sys, os, json, math
import bpy, numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); a = sys.argv[sys.argv.index('--') + 1:]
opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
OUT = os.path.abspath(a[0]); os.makedirs(OUT, exist_ok=True); WD, SPP = opt('--w', 960), opt('--spp', 40); CLIP, FR = opt('--clip', 'none'), opt('--frame', 0)
views = [v for v in a[1:] if v in ('side', 'left', 'front', 'rear', 'top', 'low', 'q')] or ['side', 'left', 'front']
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.fps = 30
bpy.ops.import_scene.gltf(filepath=opt('--glb', os.path.join(HERE, '..', 'result.glb')))
for o in bpy.data.objects:                                         # the photo cameras were solved before the tank was lifted onto z = 0 (tank.LIFT)
    if o.parent is None: o.location.z -= .0162
for o in bpy.data.objects:
    if o.animation_data:
        o.animation_data.action = None
        for t in o.animation_data.nla_tracks: t.mute = t.name != CLIP
sc.frame_set(FR)
sc.render.engine = 'CYCLES'; sc.cycles.samples = SPP; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 5
try:
    p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'METAL'; p.get_devices()
    for d in p.devices: d.use = True
    sc.cycles.device = 'GPU'
except Exception as e: print('cpu', e)
sc.view_settings.view_transform = 'Standard' if '--std' in a else 'AgX'; sc.view_settings.look = 'None' if '--std' in a else 'AgX - Medium High Contrast'
def mat(n, c, r=.8): m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = r; return m
def plane(sz, M, m): me = bpy.data.meshes.new('p'); me.from_pydata([(-sz, -sz, 0), (sz, -sz, 0), (sz, sz, 0), (-sz, sz, 0)], [], [(0, 1, 2, 3)]); o = bpy.data.objects.new('p', me); o.matrix_world = M; me.materials.append(m); sc.collection.objects.link(o); return o
stone, floor = mat('stone', (.52, .43, .31)), mat('floor', (.42, .40, .37), .6); plane(12, Matrix(), floor)
def area(loc, tgt, size, power, col): l = bpy.data.lights.new('a', 'AREA'); l.size = size; l.energy = power; l.color = col; o = bpy.data.objects.new('a', l); o.location = loc; o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.collection.objects.link(o); return o
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']
CAL = json.load(open(os.path.join(HERE, 'photo_cameras.json')))['cams']
import OpenImageIO as oiio
for v in views:
    tmp = []
    if v in ('side',): tmp += [plane(12, Matrix.Translation((1.9, 0, 0)) @ Matrix.Rotation(-math.pi / 2, 4, 'Y'), stone), area((-1.5, 4.5, 4.8), (0, .4, .8), 2.5, 420, (.78, .89, 1)), area((-1.2, -2.0, 5.5), (0, -.2, .8), 3.5, 330, (1, .95, .87)), area((-6, -1, 2.6), (0, 0, .8), 3, 110, (1, .93, .8))]; bg.inputs[0].default_value = (.9, .9, 1, 1); bg.inputs[1].default_value = .22
    elif v == 'left': tmp += [plane(12, Matrix.Translation((-4.2, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'), stone), area((3.5, 6, 3.5), (0, .5, .8), 4, 900, (.95, .98, 1)), area((5, 0, 3.4), (0, 0, .6), 3, 260, (.95, .98, 1))]; bg.inputs[0].default_value = (.9, .95, 1, 1); bg.inputs[1].default_value = .22
    elif v == 'front': tmp += [plane(12, Matrix.Translation((2.6, 0, 0)) @ Matrix.Rotation(-math.pi / 2, 4, 'Y'), stone), area((-5, 3, 3), (0, 0, .8), 3, 330, (.92, .96, 1)), area((-2, -4.5, 5), (0, -1, .6), 3, 330, (.95, .95, 1))]; bg.inputs[0].default_value = (.9, .92, 1, 1); bg.inputs[1].default_value = .3
    else: tmp += [area((-4, -4, 5), (0, 0, .8), 4, 420, (1, .95, .88)), area((5, 4, 4), (0, 0, .8), 4, 420, (.85, .92, 1))]; bg.inputs[0].default_value = (.85, .9, 1, 1); bg.inputs[1].default_value = .4
    cam = bpy.data.cameras.new(v); co = bpy.data.objects.new(v, cam); sc.collection.objects.link(co); sc.camera = co
    if v in CAL:
        q = CAL[v]; W, H = q['wh']; R = np.array(q['R']); cam.sensor_width = 36; cam.lens = q['f'] * 36 / W; cam.shift_x = -q['pp'][0] / W; cam.shift_y = q['pp'][1] / W
        M = Matrix((R[0], -R[1], -R[2])).transposed().to_4x4(); M.translation = q['C']; co.matrix_world = M
    else:
        W, H = 1920, 1273; loc, tg, cam.lens = {'rear': ((3.3, 5.6, 2.3), (0, .55, .85), 45), 'top': ((-3.6, -4.6, 4.6), (0, .3, .8), 45), 'low': ((3.6, -4.2, .8), (0, 0, .85), 38), 'q': ((-3.6, -4.6, 1.9), (0, .3, .9), 42)}[v]
        co.location = loc; co.rotation_euler = (Vector(tg) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    sc.render.resolution_x = WD; sc.render.resolution_y = round(WD * H / W); Z = [float(t) for t in opt('--zoom', '').split(',')] if '--zoom' in a else None; f = os.path.join(OUT, 'r_%s.png' % v); sc.render.filepath = f; sc.render.image_settings.file_format = 'PNG'
    if Z:
        k = Z[4] / (Z[2] - Z[0]); sc.render.resolution_x = round(W * k); sc.render.resolution_y = round(H * k); sc.render.use_border = sc.render.use_crop_to_border = True
        sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = Z[0] / W, Z[2] / W, 1 - Z[3] / H, 1 - Z[1] / H
    bpy.ops.render.render(write_still=True)
    if v in CAL:
        ph = oiio.ImageBuf(os.path.join(HERE, '..', 'photos', v + '.jpg')); rr = oiio.ImageBuf(f).get_pixels(oiio.FLOAT)[..., :3]; hh, ww = rr.shape[:2]
        if Z: ph = oiio.ImageBufAlgo.cut(ph, oiio.ROI(int(Z[0]), int(Z[2]), int(Z[1]), int(Z[3])))
        ph = oiio.ImageBufAlgo.resize(ph, roi=oiio.ROI(0, ww, 0, hh)).get_pixels(oiio.FLOAT)[..., :3]
        for nm, im in (('cmp', np.concatenate([ph, rr], 1)), ('mix', (ph + rr) / 2)):
            o = oiio.ImageBuf(oiio.ImageSpec(im.shape[1], im.shape[0], 3, 'uint8')); o.set_pixels(oiio.ROI(0, im.shape[1], 0, im.shape[0], 0, 1, 0, 3), im.astype(np.float32).copy()); o.write(os.path.join(OUT, '%s_%s.png' % (nm, v)))
    for o in tmp: bpy.data.objects.remove(o)
