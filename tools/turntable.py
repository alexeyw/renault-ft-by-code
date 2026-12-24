"""Renders the tank on a slowly turning table in a room written in code (the shot from the film).
  blender -b --factory-startup --python-exit-code 1 -P tools/turntable.py -- models/renault-ft.glb frames [first last step] [--samples 12] [--width 1920]
420 frames are one whole turn, 14 s at 30 fps, and loop without a seam. To make a film of them:
  ffmpeg -framerate 30 -i frames/%04d.png -pix_fmt yuv420p turn.mp4"""
import sys, os, math, bpy
from mathutils import Matrix, Vector
a = sys.argv[sys.argv.index('--') + 1:]
def opt(k, d):
    if k not in a: return d
    i = a.index(k); v = int(a[i + 1]); del a[i:i + 2]; return v
SAMPLES, WIDTH = opt('--samples', 12), opt('--width', 1920); GLB, OUT = map(os.path.abspath, a[:2]); FIRST, LAST, STEP = (list(map(int, a[2:])) + [0, 420, 1][len(a) - 2:])[:3]; TURN = 420

def stone(name, along, rows, wall):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; N, L = t.nodes, t.links; b = N['Principled BSDF']
    def nd(k, **v):
        n = N.new(k)
        for a, x in v.items(): (setattr(n, a, x) if hasattr(n, a) else n.inputs[a].__setattr__('default_value', x))
        return n
    co = nd('ShaderNodeTexCoord'); br = nd('ShaderNodeTexBrick', offset=.37, offset_frequency=2, squash=.72, squash_frequency=3)
    for k, v in (('Scale', 1), ('Mortar Size', .009 if wall else .005), ('Mortar Smooth', .9), ('Bias', 0), ('Brick Width', along), ('Row Height', rows), ('Color1', (0, 0, 0, 1)), ('Color2', (1, 1, 1, 1)), ('Mortar', (.5, .5, .5, 1))): br.inputs[k].default_value = v
    L.new(co.outputs['Object'], br.inputs['Vector'])
    big = nd('ShaderNodeTexNoise'); big.inputs['Scale'].default_value = 1.7; big.inputs['Detail'].default_value = 8; big.inputs['Roughness'].default_value = .62; L.new(co.outputs['Object'], big.inputs['Vector'])
    st = nd('ShaderNodeMapping'); st.inputs['Scale'].default_value = (.8, 2.2, 1); L.new(co.outputs['Object'], st.inputs['Vector'])
    fine = nd('ShaderNodeTexNoise'); fine.inputs['Scale'].default_value = 6; fine.inputs['Detail'].default_value = 10; fine.inputs['Roughness'].default_value = .7; L.new(st.outputs[0] if wall else co.outputs['Object'], fine.inputs['Vector'])
    grit = nd('ShaderNodeTexNoise'); grit.inputs['Scale'].default_value = 70; grit.inputs['Detail'].default_value = 6; L.new(co.outputs['Object'], grit.inputs['Vector'])
    def ramp(src, stops):
        r = nd('ShaderNodeValToRGB'); e = r.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for i, (p, c) in enumerate(stops): e[i].position = p; e[i].color = (*c, 1)
        L.new(src, r.inputs[0]); return r.outputs[0]
    def mix(f, a, c, mode='MIX'):
        x = nd('ShaderNodeMix', data_type='RGBA', blend_type=mode)
        if isinstance(f, (int, float)): x.inputs[0].default_value = f
        else: L.new(f, x.inputs[0])
        for s, v in ((6, a), (7, c)):
            if isinstance(v, tuple): x.inputs[s].default_value = (*v, 1)
            else: L.new(v, x.inputs[s])
        return x.outputs[2]
    if wall: base = ramp(big.outputs[0], [(.28, (.33, .25, .16)), (.45, (.47, .385, .275)), (.6, (.56, .48, .365)), (.75, (.65, .585, .475))]); tone = ramp(br.outputs['Color'], [(0, (.82, .80, .76)), (.35, (1, .97, .92)), (.65, (.90, .80, .66)), (1, (1.0, .92, .80))])
    else: base = ramp(big.outputs[0], [(.3, (.22, .19, .165)), (.5, (.31, .275, .245)), (.7, (.39, .355, .32))]); tone = ramp(br.outputs['Color'], [(0, (.84, .83, .82)), (.5, (1, 1, 1)), (1, (.92, .87, .82))])
    c = mix(1, base, tone, 'MULTIPLY'); c = mix(.6, c, ramp(fine.outputs[0], [(.32, (.60, .54, .46)), (.52, (1, 1, 1)), (.75, (1.0, .97, .92))]), 'MULTIPLY'); c = mix(.25, c, ramp(grit.outputs[0], [(.35, (.7, .68, .64)), (.6, (1, 1, 1))]), 'MULTIPLY')
    c = mix(br.outputs['Fac'], c, (.50, .43, .33) if wall else (.27, .235, .205)); L.new(c, b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = .88 if wall else .5; b.inputs['Specular IOR Level'].default_value = .3 if wall else .5
    if not wall: L.new(ramp(fine.outputs[0], [(.3, (.34, .34, .34)), (.7, (.62, .62, .62))]), b.inputs['Roughness'])
    h = nd('ShaderNodeMath', operation='MULTIPLY_ADD'); L.new(br.outputs['Fac'], h.inputs[0]); h.inputs[1].default_value = -.5; L.new(fine.outputs[0], h.inputs[2])
    bp = nd('ShaderNodeBump'); bp.inputs['Strength'].default_value = .35; bp.inputs['Distance'].default_value = .012; L.new(h.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Normal']); return m

def quad(name, M, x0, x1, y0, y1, mat):
    me = bpy.data.meshes.new(name); me.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)]); me.materials.append(mat); o = bpy.data.objects.new(name, me); o.matrix_world = M; bpy.context.scene.collection.objects.link(o); return o

def area(at, to, size, power, col, sy=None):
    l = bpy.data.lights.new('a', 'AREA'); l.size, l.energy, l.color = size, power, col
    if sy: l.shape = 'RECTANGLE'; l.size_y = sy
    o = bpy.data.objects.new('a', l); o.location = at; o.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(o); return o

bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.fps = 30       # before the import: it turns seconds into frames
bpy.ops.import_scene.gltf(filepath=GLB)
for o in s.objects:
    if 'cosphere' in o.name.lower(): o.hide_render = True                                        # the importer's bone shape
    if o.animation_data:
        o.animation_data.action = None
        for t in o.animation_data.nla_tracks: t.mute = t.name != 'idle'
# the wall and the floor stand where the photograph has them, seen from the other side
p, q = Vector((1.4654333475466332, 3.695950920956004, 0)), Vector((1.1439691978194162, -2.380873494448828, 0)); u = (q - p).normalized(); n = Vector((0, 0, 1))
W = Matrix((u, n, u.cross(n))).transposed().to_4x4(); W.translation = p; F = Matrix.Rotation(math.atan2(u.y, u.x), 4, 'Z'); F.translation = p
K = Matrix.Translation((-5.6, 0, 0)) @ Matrix.Rotation(math.pi, 4, 'Z') @ Matrix.Translation((-1.3, 0, 0)); quad('wall', K @ W, -45, 45, 0, 13, stone('wall', 1.33, .577, True)); quad('floor', K @ F, -45, 45, -16, 0, stone('floor', .95, .82, False))
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (1, .95, .88, 1); bg.inputs[1].default_value = .30
area((2.6, -6.6, 5.4), (0, 0, .9), 3.5, 780, (1, .94, .85)); area((6.4, 2.6, 4.6), (.3, .2, .8), 3, 420, (1, .96, .9)); area((-3.2, 5.0, 3.8), (0, .3, 1), 2.2, 480, (.55, .74, 1), 2.6)
area((-3.4, -3.0, 5.4), (-5.4, -.5, 1.6), 3, 420, (1, .93, .82)); area((0, 0, 6.6), (0, .001, 0), 4, 300, (1, .96, .9))
R, H = 2.78, .07; bpy.ops.mesh.primitive_cylinder_add(vertices=256, radius=R, depth=H, location=(0, 0, H / 2)); t = bpy.context.object; b = t.modifiers.new('b', 'BEVEL'); b.width, b.segments, b.limit_method = .012, 3, 'ANGLE'
m = bpy.data.materials.new('table'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.075, .072, .066, 1); b.inputs['Roughness'].default_value = .62; t.data.materials.append(m)
s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'; s.view_settings.exposure = .05
r = s.render; r.engine = 'BLENDER_EEVEE'; r.resolution_x, r.resolution_y, r.resolution_percentage = WIDTH, round(WIDTH * .625), 100; r.image_settings.file_format = 'PNG'; r.use_persistent_data = True; s.eevee.taa_render_samples = SAMPLES; s.eevee.use_raytracing = True; s.eevee.use_shadows = True
c = bpy.data.cameras.new('c'); c.sensor_width = 36; c.sensor_fit = 'HORIZONTAL'; c.clip_start = .05; c.lens = 39; cam = bpy.data.objects.new('c', c); s.collection.objects.link(cam); s.camera = cam
root = bpy.data.objects['RenaultFT_73523']; base = root.matrix_world.copy(); mid = Vector((0, .40, 0))
for i in range(FIRST, LAST, STEP):
    s.frame_set(1 + i % 60); k = 2 * math.pi * i / TURN; root.matrix_world = Matrix.Translation((0, 0, H)) @ Matrix.Rotation(k, 4, 'Z') @ Matrix.Translation(-mid) @ base
    at, to = Vector((5.45, -3.3, 1.55 + .4125 * (1 - math.cos(k)))), Vector((0, 0, .92)); cam.matrix_world = Matrix.Translation(at) @ (to - at).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    r.filepath = os.path.join(OUT, f'{i:04d}.png'); bpy.ops.render.render(write_still=True)
