"""Paint: every texel is computed from its place on the tank (position, normal, occlusion), nothing is taken from the photos'
pixels; the shades were measured on them against the white panel, the single marks are drawn in marks.py.
Change the colours in PAL, the amounts in the constants below."""
import os, math
from concurrent.futures import ThreadPoolExecutor
import bpy, numpy as np
import OpenImageIO as oiio
from geo import CAMO, TRACK, DARK, STRAP, CHAIN, GUN, BORE, BARE
import tank, marks

HERE = os.path.dirname(os.path.abspath(__file__)); TMP = os.path.join(HERE, '..', 'tmp', 'tex')
def C(h): c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(np.float32)
PAL = dict(olive=C('4a4325'), brown=C('4a3925'), green=C('434528'), old=C('575033'), dust=C('74705f'), pale=C('a39c88'), earth=C('6a5e48'), soot=C('3d3020'), mud=C('5c5140'), grime=C('1d1811'), chip=C('2a231c'), rub=C('837b66'), rust=C('5e3620'), steel=C('5d5a53'),
           steel_worn=C('8a8680'), steel_brown=C('463f35'), steel_dark=C('2f2b26'), leather=C('83401f'), leather_dark=C('4a2417'), chain=C('484036'), gun=C('45402f'), dark=C('100e0b'), white=C('dcdad0'), red=C('94203a'))
DUST, WEAR = 1.0, 1.0
RIVETS, OFF = [], {}


# ---------------------------------------------------------------- noise in space
_tab = np.random.default_rng(73523).random(65536).astype(np.float32)
_pool = ThreadPoolExecutor(10)
def _vn(p, seed):
    i = np.floor(p).astype(np.int32); f = p - i; u = f * f * (3 - 2 * f); r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[:, 0] + dx) * 73856093) ^ ((i[:, 1] + dy) * 19349663) ^ ((i[:, 2] + dz) * 83492791) ^ (seed * 2654435)
                h = (h ^ (h >> 13)) * 1274126177; h ^= h >> 16
                r = r + _tab[h & 65535] * (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
    return r.astype(np.float32)
_rot = np.array([[.36, .48, -.80], [-.80, .60, 0], [.48, .64, .60]], np.float32)    # turns every octave, hides the grid
def noise(P, freq, seed=0, octaves=1, gain=.5):
    """Values 0..1, mean .5; freq in cells per metre (number or xyz)."""
    P = (P * np.asarray(freq, np.float32)).astype(np.float32); k = max(1, len(P) // 40); parts = [P[a:a + k] for a in range(0, len(P), k)]
    def job(q):
        r, a, s = 0, 1., 0
        q = q @ _rot
        for o in range(octaves): r = r + a * _vn(q + 17.3 * o, seed + o * 31); s += a; a *= gain; q = (q * 2) @ _rot
        return r / s
    with np.errstate(over='ignore'): return np.concatenate(list(_pool.map(job, parts)))
def step(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t): t = np.clip(t, 0, 1)[:, None]; return a * (1 - t) + b * t


# ---------------------------------------------------------------- lettering
def _poly(u, v, pts):
    c = np.zeros(u.shape, bool); n = len(pts)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]; s = (y0 > v) != (y1 > v)
        c ^= s & (u < (x1 - x0) * (v - y0) / (y1 - y0 + 1e-12) + x0)
    return c
def _ell(u, v, x, y, a, b): return ((u - x) / a) ** 2 + ((v - y) / b) ** 2 < 1
def soft(f, u, v, d):
    """Edge of a painted figure without steps: mean of four looks half a texel apart."""
    return sum(f(u + a * d, v + b * d).astype(np.float32) for a, b in ((-1, -.5), (.5, -1), (1, .5), (-.5, 1))) / 4
def stencil(ch, u, v):
    """Stencil numerals as on the frames; u 0..~.7, v 0..1."""
    bowl = lambda: (_ell(u, v, .33, .27, .33, .28) & ~_ell(u, v, .26, .29, .115, .30) & (u > .30) & (v < .56)) | (_ell(u, v, .16, .22, .16, .20) & (u < .245) & ~_ell(u, v, .30, .30, .12, .22))
    if ch == '7': return _poly(u, v, [(.02, 1), (.72, 1), (.60, .70), (.09, .69), (.06, .58), (.02, .58)]) | _poly(u, v, [(.46, .66), (.55, .66), (.43, .32), (.45, .12), (.60, .02), (.60, 0), (.02, 0), (.02, .02), (.20, .10), (.28, .20)])
    if ch == '3': return _poly(u, v, [(.06, 1), (.72, 1), (.54, .70), (.14, .67), (.10, .56), (.06, .56)]) | _poly(u, v, [(.44, .67), (.50, .67), (.36, .46), (.29, .46)]) | bowl()
    if ch == '5': return _poly(u, v, [(.10, 1), (.17, .95), (.30, .90), (.33, .93), (.24, .80), (.19, .54), (.12, .54)]) | _ell(u, v, .53, .88, .12, .12) | _poly(u, v, [(.24, .84), (.32, .76), (.50, .78), (.46, .90), (.36, .84), (.28, .92)]) | _poly(u, v, [(.20, .56), (.34, .58), (.34, .52), (.20, .48)]) | bowl()
    if ch == '2': return (_ell(u, v, .33, .73, .33, .27) & ~_ell(u, v, .30, .72, .085, .24) & ((u < .27) | (u > .335)) & ((v > .52) | (u < .27))) | _poly(u, v, [(.66, .70), (.40, .34), (.30, .34), (.42, .56), (.40, .70)]) | _poly(u, v, [(0, 0), (.64, 0), (.68, .36), (.63, .36), (.58, .29), (.26, .29)])
    return np.zeros(u.shape, bool)
STROKES = {'P': [(0, 0, 0, 1), (0, 1, .5, 1), (.6, .9, .6, .6), (.5, .5, 0, .5)], 'G': [(.6, .85, .4, 1), (.4, 1, .1, .9), (.1, .9, 0, .5), (0, .5, .1, .1), (.1, .1, .5, 0), (.5, 0, .6, .4), (.6, .4, .35, .4)], 'I': [(.3, 0, .3, 1)],
           'R': [(0, 0, 0, 1), (0, 1, .5, 1), (.6, .9, .6, .6), (.5, .5, 0, .5), (.3, .5, .6, 0)], 'O': [(.1, .05, 0, .5), (0, .5, .1, .95), (.1, 1, .5, 1), (.6, .9, .6, .1), (.5, 0, .1, 0)], 'D': [(0, 0, 0, 1), (0, 1, .4, 1), (.4, 1, .6, .7), (.6, .7, .6, .3), (.6, .3, .4, 0), (.4, 0, 0, 0)],
           'U': [(0, 1, 0, .2), (0, .2, .3, 0), (.3, 0, .6, .2), (.6, .2, .6, 1)], 'N': [(0, 0, 0, 1), (0, 1, .6, 0), (.6, 0, .6, 1)], 'E': [(0, 0, 0, 1), (0, 1, .6, 1), (0, .5, .45, .5), (0, 0, .6, 0)], 'J': [(.6, 1, .6, .2), (.6, .2, .3, 0), (.3, 0, 0, .2)], 'T': [(0, 1, .6, 1), (.3, 1, .3, 0)],
           '3': [(0, 1, .6, 1), (.6, 1, .3, .6), (.3, .6, .6, .4), (.6, .4, .5, 0), (.5, 0, 0, .05)], '2': [(0, .8, .3, 1), (.3, 1, .6, .75), (.6, .75, 0, 0), (0, 0, .6, 0)], '1': [(.1, .8, .3, 1), (.3, 1, .3, 0)], '4': [(.5, 0, .5, 1), (.5, 1, 0, .35), (0, .35, .65, .35)], '7': [(0, 1, .6, 1), (.6, 1, .2, 0)], '9': [(.6, .6, .3, .45), (.3, .45, 0, .7), (0, .7, .3, 1), (.3, 1, .6, .75), (.6, .75, .4, 0)], '0': [(.1, .1, .0, .5), (0, .5, .1, .95), (.1, .95, .5, .95), (.5, .95, .6, .5), (.6, .5, .5, .05), (.5, .05, .1, .1)]}
def cast_text(txt, u, v, w=.11, gap=.95):
    """Raised cast letters: returns 0..1 height; u,v in letter heights."""
    r = np.zeros(u.shape, np.float32)
    for k, ch in enumerate(txt):
        for x0, y0, x1, y1 in STROKES.get(ch, []):
            x0 += k * gap; x1 += k * gap; dx, dy = x1 - x0, y1 - y0; L = dx * dx + dy * dy + 1e-9
            t = np.clip(((u - x0) * dx + (v - y0) * dy) / L, 0, 1); d = np.hypot(u - x0 - t * dx, v - y0 - t * dy); r = np.maximum(r, 1 - step(w * .6, w * 1.3, d))
    return r


# ---------------------------------------------------------------- helper maps from Cycles
def bake(ob, size, what, spp, margin, hide=()):
    m = bpy.data.materials.new('bake'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N = nt.nodes.new; L = nt.links.new
    out, em = N('ShaderNodeOutputMaterial'), N('ShaderNodeEmission'); L(em.outputs[0], out.inputs[0]); g = N('ShaderNodeNewGeometry')
    def vm(op, a, b): n = N('ShaderNodeVectorMath'); n.operation = op; L(a, n.inputs[0]); n.inputs[1].default_value = b; return n.outputs[0]
    if what == 'pos': L(vm('MULTIPLY', vm('ADD', g.outputs['Position'], (8, 8, 8)), (1 / 64,) * 3), em.inputs[0])
    elif what == 'nrm': L(vm('MULTIPLY', vm('ADD', g.outputs['Normal'], (1, 1, 1)), (.5,) * 3), em.inputs[0])
    elif what == 'tag':
        a = N('ShaderNodeAttribute'); a.attribute_name = 'tagf'; L(a.outputs['Fac'], em.inputs[0])
    else:
        c = N('ShaderNodeCombineColor')
        for k, (dist, inside, local) in enumerate(((.45, False, False), (.0032, True, True), (.030, False, False))):
            a = N('ShaderNodeAmbientOcclusion'); a.samples = 10; a.inputs['Distance'].default_value = dist; a.inside = inside; a.only_local = local; L(a.outputs['AO'], c.inputs[k])
        L(c.outputs[0], em.inputs[0])
    img = bpy.data.images.new('b_' + what, size, size, alpha=True, float_buffer=True); img.colorspace_settings.name = 'Non-Color'; img.generated_color = (0, 0, 0, 0)
    t = N('ShaderNodeTexImage'); t.image = img; nt.nodes.active = t; ob.data.materials.clear(); ob.data.materials.append(m)
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; p = bpy.context.preferences.addons['cycles'].preferences; gpu = False
    try:
        p.compute_device_type = 'METAL'; p.get_devices(); gpu = any(d.type == 'METAL' for d in p.devices)
        for d in p.devices: d.use = d.type == 'METAL'
    except TypeError: pass
    sc.cycles.device = 'GPU' if gpu and os.environ.get('GPU_BAKE') else 'CPU'      # the card changes the last bits from run to run; GPU_BAKE=1 is quicker but not repeatable
    sc.cycles.samples = spp; sc.cycles.use_denoising = False; sc.cycles.use_adaptive_sampling = False; sc.render.bake.margin = margin; sc.render.bake.margin_type = 'EXTEND'; sc.render.bake.use_clear = True
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in hide: o.hide_render = True
    ob.select_set(True); bpy.context.view_layer.objects.active = ob; bpy.ops.object.bake(type='EMIT')
    for o in hide: o.hide_render = False
    a = np.empty(size * size * 4, np.float32); img.pixels.foreach_get(a); a = a.reshape(size, size, 4); bpy.data.images.remove(img); ob.data.materials.clear(); bpy.data.materials.remove(m); return a


# ---------------------------------------------------------------- the paints
_sheets = None
def body_marks(P, N, tr):
    """Look every texel up on the sheet that lies against it."""
    global _sheets
    if _sheets is None: _sheets = marks.draw(RIVETS, tank.TUR, tank.ZT)
    out = {k: np.zeros(len(P), np.float32) for k in marks.KINDS}; ax, ay, az = np.abs(N).T; flat = (az > .75) & ~tr; x, y, z = P.T
    for nm, sel, u, v in (('C', tr & (N[:, 2] < .8), np.arctan2(x - tank.TUR.x, -(y - tank.TUR.y)) * .47, z), ('R', ~tr & ~flat & (ax >= ay) & (N[:, 0] < 0), y, z), ('L', ~tr & ~flat & (ax >= ay) & (N[:, 0] >= 0), y, z),
                          ('F', ~tr & ~flat & (ax < ay) & (N[:, 1] < 0), x, z), ('B', ~tr & ~flat & (ax < ay) & (N[:, 1] >= 0), x, z), ('T', (flat & (N[:, 2] > 0)) | (tr & (N[:, 2] >= .8)), x, y)):
        i = np.nonzero(sel)[0]
        if len(i):
            for k in marks.KINDS: out[k][i] = _sheets[nm].look(k, u[i], v[i])
    return out


def camo_paint(P, N, ao, edge, crev, X, cast, h, mk, lie=1.0):
    """Sprayed olive with soft brown and green clouds, half gloss, a century of small damage. X: noise coordinates; cast: 1 on the turret; lie: how much dust lies on level faces."""
    n = len(P); W = X + .12 * np.stack([noise(X, 4, s, 2) - .5 for s in (1, 2, 3)], 1); up = np.clip(N[:, 2], 0, 1); side = 1 - step(.35, .75, np.abs(N[:, 2])); cr = 1 - crev
    brown = step(.38, .74, noise(W, 2.3, 11, 2)); green = step(.42, .74, noise(W, 2.7, 23, 2)) * (1 - .7 * brown)
    col = np.tile(PAL['olive'], (n, 1)); col = mix(col, PAL['brown'], brown * .75); col = mix(col, PAL['green'], green * .70)
    tone = noise(X, 1.6, 41, 3); fine = noise(X, 150, 42, 2); mid = noise(X, 22, 43, 4, .6); col = col * (.72 + .26 * tone + .14 * fine + .18 * mid)[:, None]
    col = mix(col, C('545140'), cast * .38)
    # older coats showing through: patches with a crisp edge and hardly any contrast
    pn = noise(X, 5.5, 44, 6, .62); peel = step(.592, .602, pn) * step(.40, .60, noise(X, 1.7, 45, 2)); rim = step(.578, .592, pn) * (1 - step(.602, .612, pn)) * peel; col = mix(col, PAL['old'], peel * .34); col = mix(col, PAL['rub'], rim * .10)
    # rolled plate: shallow pits drawn out along the plate, in fields; castings: coarse skin
    fld = step(.40, .66, noise(X, 3.4, 46, 3)); pit = step(.50, .66, noise(X, (72, 58, 128), 47, 3, .55)); wr = noise(X, (55, 45, 190), 48, 2)
    h += (1 - cast) * (.00016 * (noise(X, 58, 49, 3, .6) - .5) + .0011 * (noise(X, 7, 55, 2) - .5) - .00026 * pit * (.15 + .85 * fld) + .00016 * (wr - .5) * (.3 + .7 * fld)) + cast * (.0008 * (noise(X, 26, 50, 4, .55) - .5) + .00035 * (noise(X, (40, 40, 210), 51, 2) - .5)) + .00007 * (fine - .5) + .00012 * peel
    col = mix(col, PAL['grime'], pit * (.05 + .09 * fld) * (1 - cast) * (1 - .4 * up))
    # dirt: corners, under rivets, long soft washes down the walls
    wash = step(.56, .80, noise(X, (26, 26, 1.7), 52, 3)) * side; gr = np.clip(step(.08, .50, cr) * (.35 + .75 * noise(X, 30, 53, 3)), 0, 1)
    col = mix(col, PAL['grime'], np.clip(wash * .20 + mk['soil'] * .55 * side, 0, .7)); col = mix(col, PAL['grime'], gr * .66)
    # dust lies on what looks up; it is wiped off the high spots and thick along the edges of things
    dn = noise(X, 3.1, 61, 4, .55); dm = noise(X, 40, 62, 5, .72); wipe = step(.60, .68, noise(X, 7, 63, 4, .55)) * step(.45, .62, noise(X, 2.3, 64, 2))
    d = up ** 1.6 * lie * np.clip(.49 + .40 * (dn - .5) + 1.05 * (1 - .55 * cast) * (dm - .5) - .12 * wipe, .05, 1) + up * lie * step(.06, .30, cr) * (1 - step(.42, .62, cr)) * .22
    grit = step(.50, .66, noise(X, 165, 81, 3, .62)); drift = step(.40, .62, noise(X, 5.5, 82, 4, .6)); corner = step(.05, .34, cr) * (.45 + .55 * step(.35, .6, noise(X, 34, 83, 3)))
    d = d + up * lie * (1 - .6 * cast) * (.34 * grit * drift + .55 * corner)
    shelf = up ** 3 * lie * (1 - cast) * (1 - step(.98, 1.08, P[:, 2])) * step(.30, .55, P[:, 2]); d = d + shelf * (.24 + .30 * grit)      # nobody wipes the top of the track frames
    d = np.clip(d * DUST, 0, .95); tint = step(.40, .72, noise(X, 13, 69, 4, .62)); col = mix(col, mix(np.tile(PAL['dust'], (n, 1)), PAL['earth'], tint * .38) * (.88 + .24 * noise(X, 11, 65, 3))[:, None], d * .66); col = mix(col, PAL['soot'], np.clip(gr * up * lie * .45, 0, .3))
    st = step(.60, .74, noise(X, 6.5, 66, 5, .58)) * step(.48, .64, noise(X, 1.9, 67, 2)) * (.15 + .85 * up) * lie; col = mix(col, PAL['rust'], st * .20)      # brown stains on the deck
    low = (1 - step(.10, .55, P[:, 2])) * step(.36, .66, noise(X, 9, 68, 5, .6)); col = mix(col, PAL['mud'], low * .55 * DUST)
    # pale runs, scratches, specks
    r = mk['run'] * (1 - .5 * up); col = mix(col, PAL['pale'], r * .46); lime = mk['lime'] * (1 - .6 * up); col = mix(col, C('b9b8b1'), lime * .46); col = mix(col, PAL['rub'], mk['light'] * .52 * WEAR); col = mix(col, PAL['chip'], mk['dark'] * .60 * WEAR)
    # bare edges and chips: hard borders, dark metal inside a thin light rim
    en = noise(X, 95, 71, 3, .6); e = edge * (.45 + 1.1 * noise(X, 9, 72, 3)); lim = .18 + 1.05 * np.abs(en - .5) * 2; thin = step(-.02, .05, e - lim * .80); bare = step(-.02, .04, e - lim * 1.15)
    cn = noise(X, 64, 73, 4, .58); area = noise(X, 3.7, 74, 3); lvl = .765 - .09 * step(.52, .74, area) - .05 * step(.05, .3, edge); chip = step(0, .008, cn - lvl) * (1 - .55 * up); crim = step(0, .008, cn - lvl + .016) * (1 - chip) * (1 - .55 * up)
    col = mix(col, PAL['rub'], thin * .30 * WEAR * (1 - .7 * up)); col = mix(col, PAL['steel_worn'], bare * .34 * WEAR * (1 - .6 * up)); col = mix(col, PAL['rub'], crim * .34 * WEAR); core = np.where(noise(X, 14, 75, 2)[:, None] > .66, PAL['rust'] * .7, PAL['chip']); col = col * (1 - (chip * .82 * WEAR)[:, None]) + core * (chip * .82 * WEAR)[:, None]
    h += shelf * grit * .0005 - .00016 * chip - .00010 * thin - .00008 * mk['dark'] - .00005 * mk['light'] + .00012 * r + .00015 * lime
    rough = .40 + .20 * (mid - .5) + .16 * (tone - .5) + .24 * d + .20 * gr + .14 * low + .12 * wash + .10 * peel + .14 * st + .16 * r + .25 * lime + .10 * pit - .06 * cast - .08 * bare
    metal = .55 * bare * WEAR + .25 * chip * (1 - up)
    return col, np.clip(rough, .24, .97), metal


def paint_body(P, N, tag, ao, edge, crev):
    n = len(P); h = np.zeros(n, np.float32); col = np.zeros((n, 3), np.float32); rough = np.full(n, .6, np.float32); metal = np.zeros(n, np.float32)
    x, y, z = P.T; ax = np.abs(x); T = tank; m = tag == CAMO
    tr = (np.hypot(x - T.TUR.x, y - T.TUR.y) < .56) & (z > 1.47) & (y < .33) & m
    # --- joints of the plates
    wall = (np.abs(N[:, 0]) > .95) & (np.abs(ax - T.W) < .006) & m; line = np.zeros(n, np.float32)
    for yy in (T.Y1, T.Y2): line = np.maximum(line, wall * (1 - step(.0010, .0024, np.abs(y - yy))))
    line = np.maximum(line, .6 * wall * (y > T.Y2) * (1 - step(.0008, .0022, np.abs(z - .942 + .02 * (y - .9)))))
    line = np.maximum(line, .5 * wall * (y < BEND(z)) * (1 - step(.0010, .0022, np.abs(y - BEND(z) - .001))))
    # weld between the drum and the roof: a thin dark joint with beads along it
    ph = np.arctan2(x - T.TUR.x, -(y - T.TUR.y)); zs = 1.843 + .0040 * (noise(P, 11, 201, 3) - .5) * 2; body = tr & (np.hypot(x, y - T.TUR.y) < .47) & (N[:, 2] < .8); dz = np.abs(z - zs)
    weld = body * (1 - step(.0008, .0024, dz)); bead = body * (1 - step(.001, .0055, np.abs(z - zs + .003))) * step(.50, .64, noise(P, (60, 60, 30), 202, 2)); h += -line * .0014 - weld * .0012 + bead * .0011
    # cast maker's name on the turret (left front), and the small mark on the right
    t1 = cast_text('PGIROD', (ph * .50 - .175) / .021, (z - 1.590) / .021) * (ph > .3) + cast_text('UGINE', (ph * .50 - .188) / .021, (z - 1.558) / .021) * (ph > .3) + cast_text('JT', (ph * .50 + .345) / .026, (z - 1.545) / .026) * (ph < 0)
    t1 *= tr & (N[:, 2] < .7); h += t1 * .0014
    # scars of the casting on the roof, in front to the right of the cupola
    k = np.nonzero(tr & (N[:, 2] > .5) & (y < -.25))[0]; q = P[k]; sc = np.zeros(len(k), np.float32)
    for cx, cy, a, L in ((-.215, -.420, .9, .070), (-.200, -.455, .7, .055), (-.235, -.470, 1.1, .045), (-.170, -.490, .8, .030), (-.100, -.395, 2.2, .060), (-.085, -.350, 1.9, .035), (.14, -.46, .4, .04), (.02, -.52, 1.2, .028)):
        u, v = (q[:, 0] - cx) * math.cos(a) + (q[:, 1] - cy) * math.sin(a), -(q[:, 0] - cx) * math.sin(a) + (q[:, 1] - cy) * math.cos(a); sc = np.maximum(sc, (1 - step(.0012, .0034, np.abs(v + .10 * u * np.sin(u * 90)))) * (np.abs(u) < L / 2))
    h[k] -= sc * .0012
    mk = body_marks(P[m], N[m], tr[m]); hh = h[m]; muf = (x < -.475) & (x > -.80) & (y > .60) & (y < 1.62) & (z > .78) & (z < 1.30); mk['lime'] = mk['lime'] * (1 - .8 * muf[m]); c, r, me = camo_paint(P[m], N[m], ao[m], edge[m], crev[m], P[m], tr[m].astype(np.float32), hh, mk, 1 - .72 * muf[m] - .30 * tr[m]); h[m] = hh; col[m], rough[m], metal[m] = c, r, me
    col = mix(col, PAL['grime'], np.maximum(line * .85, weld * .80)); col = mix(col, PAL['rub'], np.clip(bead * .16 + t1 * .12 + body * (1 - step(.004, .030, z - zs)) * (z > zs) * step(.45, .7, noise(P, 26, 203, 4)) * .22, 0, 1)); col[k] = mix(col[k], PAL['grime'], sc * .7)
    # --- numbers on both frames
    face = (np.abs(N[:, 0]) > .9) & (ax > .785) & (ax < .803) & m & (z > .3)
    H, V0 = .074, .384; scuff = 1 - .50 * step(.62, .65, noise(P, 60, 211, 4)) - .2 * step(.55, .75, noise(P, 14, 212, 3))
    for sgn, u, pitch in ((-1, .180 - y, .1125), (1, y + .315, .097)):
        k = np.nonzero(face & (x * sgn > 0) & (u > -.01) & (u < .53) & (z > V0 - .01) & (z < V0 + H + .01))[0]
        for i, ch in enumerate('73523'): q = soft(lambda a, b: stencil(ch, a, b), (u[k] - i * pitch) / H, (z[k] - V0) / H, .0006 / H); col[k] = mix(col[k], PAL['white'], q * scuff[k] * .92); rough[k] = rough[k] * (1 - q) + .6 * q
    # --- white panel with the red lozenge on the right rear corner plate (squadron mark)
    k = np.nonzero(m & (x < -.15) & (y > 1.43) & (y < 1.95) & (N[:, 0] < -.5) & (z > .5) & (z < 1.25))[0]
    if len(k):
        w = soft(lambda a, b: _poly(a, b, WHITE), y[k], z[k], .0006); rd = soft(lambda a, b: _poly(a, b, RED), y[k], z[k], .0006); old = 1 - .55 * step(.750, .765, noise(P[k], 48, 213, 4)); dirt = step(.45, .8, noise(P[k], 9, 214, 4)) * .16 + .10 * noise(P[k], (40, 40, 3), 215, 2)
        paper = mix(np.tile(PAL['white'], (len(k), 1)), PAL['grime'], dirt); col[k] = mix(col[k], paper, w * old); col[k] = mix(col[k], PAL['red'] * (.85 + .3 * noise(P[k], 14, 216, 3))[:, None], rd * old); rough[k] = rough[k] * (1 - w) + .5 * w
    others(P, N, tag, ao, edge, crev, col, rough, metal, h)
    return col, rough, metal, h


def BEND(z): return -.553 + (1.438 - z) * (-.120 / .260)
WHITE = [(1.817, 1.057), (1.532, 1.043), (1.529, .695), (1.810, .707)]
RED = [(1.674, .999), (1.573, .869), (1.665, .756), (1.770, .887)]


def others(P, N, tag, ao, edge, crev, col, rough, metal, h):
    """Everything that is not camouflage paint."""
    cr = 1 - crev
    def sel(t): return np.nonzero(tag == t)[0]
    k = sel(GUN)
    if len(k):
        q = P[k]; f = noise(q, 24, 301, 4); c = np.tile(PAL['gun'], (len(k), 1)) * (.75 + .5 * f)[:, None]; e = step(-.02, .06, edge[k] - .22 - .9 * np.abs(noise(q, 80, 302, 3) - .5)); d = np.clip(N[k, 2], 0, 1) * (.15 + .7 * noise(q, 18, 303, 4))
        s = step(.70, .76, noise(q, (170, 9, 170), 306, 2)) * step(.45, .6, noise(q, 8, 307, 2)); c = mix(c, PAL['rub'], np.clip(e * .5 + s * .3, 0, 1)); c = mix(c, PAL['dust'], d * .5 * DUST); c = mix(c, PAL['grime'], step(.1, .6, cr[k]) * .6)
        col[k] = c; rough[k] = .38 + .35 * d + .2 * (f - .5) + .1 * noise(q, 90, 304, 2); metal[k] = .4 * e + .12; h[k] += .00022 * (noise(q, 90, 305, 3) - .5)
    k = sel(STRAP)
    if len(k):
        q = P[k]; f = noise(q, 60, 311, 4); c = mix(np.tile(PAL['leather'], (len(k), 1)), PAL['leather_dark'], step(.45, .72, f) * .75); c = mix(c, C('5b5143'), .85 * (q[:, 0] > 0)); cx = step(.60, .66, noise(q, (90, 90, 260), 312, 2)); c = mix(c, PAL['leather_dark'], np.clip(cx * .5 + step(.1, .5, cr[k]) * .6, 0, 1))
        col[k] = c; rough[k] = .55 + .2 * (f - .5); h[k] += .0004 * f - .0003 * cx
    k = sel(CHAIN)
    if len(k): q = P[k]; f = noise(q, 34, 321, 4); c = mix(np.tile(PAL['chain'], (len(k), 1)), PAL['rust'], step(.50, .66, f) * .28); w = step(.56, .66, noise(q, 95, 322, 3)); c = mix(c, PAL['steel_worn'], w * .30); c = mix(c, PAL['grime'], step(.15, .6, cr[k]) * .5); col[k] = c; rough[k] = .52 + .3 * f; metal[k] = .30 + .3 * w; h[k] += .0006 * (noise(q, 110, 323, 3) - .5)
    k = sel(DARK); col[k] = PAL['dark']; rough[k] = .8
    k = sel(BORE); col[k] = C('050505'); rough[k] = .7


def paint_gear(P, N, tag, ao, edge, crev):
    n = len(P); h = np.zeros(n, np.float32); col = np.zeros((n, 3), np.float32); rough = np.full(n, .6, np.float32); metal = np.zeros(n, np.float32); T = tank
    part = np.round((P[:, 0]) / 2.0).astype(int); L = P.copy(); L[:, 0] -= part * 2.0
    X = P * 1.0; X[:, 1] += part * 3.1                                 # every part has its own noise
    m = (tag == CAMO)
    if m.any():
        # wheels: the same paint without lying dust (they turn); thin joints of the front wheel's sheet disc
        Lm = L[m]; r = np.hypot(Lm[:, 1], Lm[:, 2]); t = np.arctan2(Lm[:, 2], Lm[:, 1]); idl = part[m] == 10; out = idl & (N[m, 0] < -.8)
        d = np.min([np.abs((t - a + math.pi) % math.tau - math.pi) for a in (.42, 1.20, 1.99, 2.77, 3.56, 4.35, 5.13, 5.92)], 0) * r; line = out * np.maximum((r > .085) * (r < .330) * (1 - step(.0007, .0023, d)) * (.55 + .45 * (np.sin(2.5 * t + 1) > 0)), .35 * (1 - step(.0006, .0020, np.abs(r - .331))))
        hh = -.0008 * line + out * (.0022 * (noise(X[m], 6, 401, 2) - .5) * 2 - .0020 * step(.66, .80, noise(X[m], 11, 404, 2)))
        Z = Lm.copy(); Z[:, 2] = 1.0; NN = N[m].copy(); NN[:, 2] = 0; zero = {k: np.zeros(m.sum(), np.float32) for k in marks.KINDS}; q = X[m]
        g = np.nonzero(out)[0]; sh = marks.Sheet(-.4, .4, -.4, .4); rng = np.random.default_rng(5)
        for _ in range(150): marks.scratch(sh, rng, 'light' if rng.random() < .6 else 'dark', rng.uniform(-.38, .38), rng.uniform(-.38, .38), rng.uniform(0, 3.14), min(.18, rng.lognormal(-3.4, .7)), rng.uniform(.5, 1.0), rng.uniform(.3, .9))
        for k in ('light', 'dark'): zero[k][g] = sh.look(k, Lm[g, 1], Lm[g, 2])
        c, rg, me = camo_paint(Z, NN, ao[m], edge[m], crev[m], q, np.zeros(m.sum(), np.float32), hh, zero)
        ds = step(.36, .80, noise(q, 9, 402, 6, .68)); c = mix(c, PAL['dust'], ds * .26 * DUST); c = mix(c, PAL['grime'], line * .85); rim = step(.340, .372, r) * idl; c = mix(c, PAL['mud'], rim * step(.40, .60, noise(q, 20, 405, 4)) * .7); sb = rim * step(.60, .64, noise(q, (40, 60, 60), 406, 3)); c = mix(c, PAL['steel_worn'], sb * .5)
        inside = (~idl) * step(.10, .16, r) * step(.42, .60, noise(q, 14, 403, 4)); c = mix(c, PAL['steel_brown'], inside * .65); c = mix(c, PAL['mud'], (~idl) * step(.35, .7, noise(q, 10, 407, 4)) * .35)
        col[m], rough[m], metal[m], h[m] = c, np.clip(rg + .18 * ds + .4 * line, .3, 1), np.clip(me + .4 * sb, 0, 1), hh
    k = np.nonzero(tag == TRACK)[0]; q = X[k]; l = L[k]; Nk = N[k]; pt = part[k]; sh = pt < 8; crk = 1 - crev[k]; edg = edge[k]
    face = step(.45, .85, Nk[:, 2]) * step(.058, .066, l[:, 2]) * sh                              # tread side of a shoe
    f1, f2, f3 = noise(q, 7, 411, 4), noise(q, 26, 412, 4, .6), noise(q, 130, 413, 2)
    # steel, rusted brown, with a dry crust of dust that has broken off along a hard line: the outer half of the tread is bare
    c = np.tile(PAL['steel'], (len(k), 1)); c = mix(c, PAL['steel_brown'], step(.34, .66, f1) * .22 + .20); c = mix(c, PAL['rust'], step(.60, .70, noise(q, 19, 414, 4)) * .12); f4 = noise(q, (210, 13, 60), 427, 3, .6); c = c * (.66 + .30 * f2 + .46 * f4)[:, None]; c = mix(c, PAL['steel_dark'], (1 - face) * .45)
    sgn = np.where(pt % 2, 1., -1.); off = np.array([.02, -.05, .06, -.01, .10, -.09, .03, -.03])[np.minimum(pt, 7)]; crustn = (noise(q, 13, 415, 5, .6) - .5) * .62 + (l[:, 0] * sgn) * 1.3 + off
    crust = np.where(face > .5, step(-.006, .014, crustn), step(.0, .012, noise(q, 15, 416, 5, .6) - .50)); lipc = (step(-.012, -.004, crustn) * (1 - step(-.004, .006, crustn))) * face
    c = mix(c, PAL['dust'] * (.72 + .5 * f2)[:, None], crust * (.20 * face * (.5 + f3) + .22 * (1 - face)) * DUST); c = mix(c, PAL['grime'], lipc * .18)
    pol = face * (1 - crust) * step(.38, .66, noise(q, (12, 7, 12), 417, 4, .6)); c = mix(c, PAL['steel_worn'], pol * .24)
    e = step(-.02, .05, edg - .16 - .95 * np.abs(noise(q, 85, 418, 3, .6) - .5)); lip = face * step(.088, .100, l[:, 2]); c = mix(c, PAL['steel_worn'], np.clip(e * .55 + lip * .30, 0, 1) * WEAR); c = mix(c, PAL['rust'], lip * step(.48, .60, noise(q, 30, 419, 3)) * .45)
    a1, a2 = np.zeros(len(k), np.float32), np.zeros(len(k), np.float32); S = marks.shoes()
    for v in range(8): a = np.nonzero((pt == v) & (face > .4))[0]; a1[a] = S[v].look('light', l[a, 0], l[a, 1]); a2[a] = S[v].look('dark', l[a, 0], l[a, 1])
    c = mix(c, PAL['steel_worn'], a1 * .60); c = mix(c, PAL['steel_dark'], a2 * .65); c = mix(c, PAL['rust'], face * step(.60, .66, noise(q, 44, 428, 4, .62)) * .30)
    mud = step(.50, .54, noise(q, 16, 420, 5, .6)) * (1 - face) * .7 + face * step(.160, .182, l[:, 1]) * (1 - step(.232, .238, l[:, 1])) * step(.35, .6, f2) * .7; dirt = np.clip(mud + step(.10, .45, crk) * .6, 0, 1); c = mix(c, PAL['mud'] * (.7 + .6 * f3)[:, None], dirt * .72); c = mix(c, PAL['grime'], step(.22, .75, crk) * .60)
    gl = face * (1 - step(.004, .010, np.abs(l[:, 1] - .009))); c = mix(c, PAL['grime'], gl * .6)
    # small slots in the recess of the hinge, holes in the link plates, cut figures
    slot = sh * (np.hypot(np.maximum(np.abs(np.abs(l[:, 0]) - .042) - .0085, 0), l[:, 1] - .208) < .0052) * (np.abs(Nk[:, 2]) > .6) * (l[:, 2] > .045); hole = 0
    for hy in T.HOLES: hole = np.maximum(hole, sh * (np.abs(np.abs(l[:, 0]) - .066) < .010) * (np.abs(Nk[:, 0]) > .8) * (1 - step(.0160, .0175, np.hypot(l[:, 1] - hy, l[:, 2] - .006))))
    hh = .0007 * (f2 - .5) + .00035 * (noise(q, 75, 421, 3) - .5) + face * (.0018 * (noise(q, 10, 422, 2) - .5) + .00045 * crust) - .00010 * a2 + .0005 * dirt * f3
    for v in (0, 2, 3, 6):
        a = np.nonzero((pt == v) & (face > .5))[0]; tx = ['3', '42', '37', '17', '3', '90', '34', '12'][v]; w = noise(q[a], 40, 423, 2) - .5
        sl = (.09, 0, -.16, .05, 0, 0, -.07, 0)[v]; cu = (-l[a, 0] + .012 * len(tx) + .036 * ((v * 7) % 5 - 2) + sl * l[a, 1]) / .025 + .16 * w; cv = (.105 + .019 * (v % 4) - l[a, 1] + sl * l[a, 0]) / .025 + .16 * w; tt = cast_text(tx, cu, cv, .075); tt = tt * (.35 + .65 * step(.35, .6, noise(q[a], 55, 425, 3))); hh[a] -= .0006 * tt; c[a] = mix(c[a], PAL['grime'], tt * .30)
    black = np.maximum(slot, hole); c = mix(c, C('0b0908'), black * .97); hh = hh - .002 * slot
    wh = ~sh; rr = np.hypot(l[:, 1], l[:, 2]); c[wh] = mix(c[wh], PAL['steel_worn'], (step(.055, .06, rr) * step(.40, .62, f2) * .25)[wh]); c[wh] = c[wh] * .38 + C('33271e') * .62
    col[k] = c; rough[k] = np.clip(.60 + .22 * crust - .14 * pol - .16 * e - .10 * a1 + .28 * dirt + .20 * (f2 - .5), .26, 1); metal[k] = np.clip((.40 * pol + .55 * e + .5 * a1 + .22) * (1 - dirt) * (1 - black) * (1 - .85 * crust), 0, .8); h[k] = hh
    others(P, N, tag, ao, edge, crev, col, rough, metal, h)
    return col, rough, metal, h


# ---------------------------------------------------------------- muzzle flash
def flash_material(n=256):
    """Fire with soft edges: left half of the picture = seen from the side, right half = seen from the front."""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32); u = (u + .5) / n; v = (v + .5) / n * 2 - 1; z = np.zeros_like(u)
    def turb(a, b, f, s): return noise(np.stack([a, b, z], -1).reshape(-1, 3), f, s, 4, .6).reshape(n, n) - .5
    w = .16 + .60 * np.sin(np.pi * np.clip(u, 0, 1) ** .75) ** 1.2; vv = v + turb(u, v, 5, 501) * .75 * u
    side = 1 - (np.abs(vv) / w) ** 1.4 - .75 * u ** 2.2 + turb(u, v, 6, 502) * 1.5 * (.15 + u)
    x = u * 2 - 1; r = np.hypot(x, v); a = np.arctan2(v, x); front = 1 - r * 1.25 + (turb(np.cos(a), np.sin(a), 2.2, 503) * 1.6 + turb(x, v, 4, 504)) * np.clip(r * 1.6, 0, 1)
    side *= step(0, .04, u) * step(0, .06, 1 - u) * step(0, .08, 1 - np.abs(v)); front *= step(0, .10, 1 - r)
    heat = np.clip(np.concatenate([side, front], 1), 0, 1)
    ramp = np.array([[.10, .018, .004], [.55, .10, .012], [1, .34, .05], [1, .66, .24], [1, .92, .68]]); g = np.linspace(0, 1, 5) ** 1.3
    rgb = np.stack([np.interp(heat, g, ramp[:, i]) for i in range(3)], -1); rgb = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    im = (np.concatenate([rgb, step(.02, .42, heat)[..., None]], -1)[::-1] * 255 + .5).astype(np.uint8).copy()
    os.makedirs(TMP, exist_ok=True); f = os.path.join(TMP, 'FT_flash.png'); s = oiio.ImageSpec(2 * n, n, 4, 'uint8'); s.attribute('oiio:UnassociatedAlpha', 1); o = oiio.ImageOutput.create(f); o.open(f, s); o.write_image(im); o.close()
    m = bpy.data.materials.new('muzzle_flash'); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']; t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f); t.image.alpha_mode = 'CHANNEL_PACKED'
    b.inputs['Base Color'].default_value = (0, 0, 0, 1); b.inputs['Roughness'].default_value = 1; b.inputs['Emission Strength'].default_value = 6; nt.links.new(t.outputs[0], b.inputs['Emission Color']); nt.links.new(t.outputs[1], b.inputs['Alpha']); m.surface_render_method = 'BLENDED'; return m


# ---------------------------------------------------------------- one material: bake, paint, save, wire up
def save(name, a, q):
    os.makedirs(TMP, exist_ok=True); f = os.path.join(TMP, name + '.jpg'); a = np.clip(a[::-1] * 255 + .5, 0, 255).astype(np.uint8).copy()
    s = oiio.ImageSpec(a.shape[1], a.shape[0], 3, 'uint8'); s.attribute('Compression', 'jpeg:%d' % q); s.attribute('jpeg:subsampling', '4:4:4' if 'normal' in name else '4:2:0'); o = oiio.ImageOutput.create(f); o.open(f, s); o.write_image(a); o.close(); return f


def maps(ob, size, hide, log):
    """Where every texel is, which way it looks, what it is made of, how deep in a corner or how near an edge."""
    me = ob.data; t = np.empty(len(me.polygons), np.int32); me.attributes['tag'].data.foreach_get('value', t); me.attributes.new('tagf', 'FLOAT', 'FACE').data.foreach_set('value', (t + 1) / 16.); mg = max(4, size // 512)
    pos = bake(ob, size, 'pos', 1, mg, hide)[..., :3]; tg = bake(ob, size, 'tag', 1, mg, hide)[..., 0]; mask = tg > .03; P = (pos[mask] * 64 - 8).astype(np.float32); tag = np.round(tg[mask] * 16).astype(np.int8) - 1; del pos, tg
    N = bake(ob, size, 'nrm', 1, mg, hide)[..., :3][mask] * 2 - 1; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6); occ = bake(ob, size, 'occ', 8, mg, hide)[..., :3][mask]
    A3 = sum(p.area for p in me.polygons); uv = np.empty(len(me.loops) * 2); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); AU = 0
    for p in me.polygons: q = uv[p.loop_start:p.loop_start + p.loop_total]; AU += abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) / 2
    return dict(mask=mask, P=P, N=N.astype(np.float32), tag=tag, occ=occ.astype(np.float32), mpt=math.sqrt(A3 / AU) / size)


def colour(name, M, kind, log):
    """Paint from the maps; writes three pictures."""
    mask, mpt = M['mask'], M['mpt']; size = len(mask); ao, inn, crev = M['occ'].T; edge = np.clip((1 - inn - .02) / .5, 0, 1); tag = M['tag'].astype(int)
    col, rough, metal, h = (paint_body if kind == 'body' else paint_gear)(M['P'], M['N'], tag, ao, edge, crev)
    # slope of the relief: height step over the true distance between the two neighbours, since the islands do not share one scale
    Hm = np.zeros((size, size), np.float32); Hm[mask] = h; Pm = np.zeros((size, size, 3), np.float32); Pm[mask] = M['P']; gx = np.zeros_like(Hm); gy = np.zeros_like(Hm)
    def slope(a, b): return np.clip((Hm[a] - Hm[b]) / np.clip(np.linalg.norm(Pm[a] - Pm[b], axis=-1), .8 * mpt, 12 * mpt), -1.2, 1.2) * (mask[a] & mask[b])
    al = slice(None); gx[:, 1:-1] = slope((al, slice(2, None)), (al, slice(None, -2))); gy[1:-1] = slope((slice(2, None), al), (slice(None, -2), al))
    nn = np.stack([-gx, -gy, np.ones_like(gx)], -1); nn /= np.linalg.norm(nn, axis=-1, keepdims=True); del gx, gy, Hm, Pm
    full = lambda v, bg: (lambda im: (im.__setitem__(mask, v), im)[1])(np.tile(np.asarray(bg, np.float32), (size, size, 1)))
    s = np.clip(col, 0, 1); s = np.where(s <= .0031308, s * 12.92, 1.055 * s ** (1 / 2.4) - .055).astype(np.float32); f_n = save(name + '_normal', nn * .5 + .5, 88); del nn; f_c = save(name + '_color', full(s, (.27, .24, .15)), 88)
    orm = full(np.stack([np.clip(ao, 0, 1) ** .8, rough, metal], 1), (1, .6, 0)); orm = (orm[::2, ::2] + orm[1::2, ::2] + orm[::2, 1::2] + orm[1::2, 1::2]) / 4; f_o = save(name + '_orm', orm, 88)
    log(name, 'painted, %.2f mm per texel, texels used %.0f%%' % (mpt * 1000, 100 * mask.mean())); return f_c, f_n, f_o


def make(ob, name, size, kind, log, hide=()):
    M = maps(ob, size, hide, log); log(name, 'maps baked')
    if os.environ.get('KEEP_MAPS'): np.savez(os.path.join(os.environ['KEEP_MAPS'], name + '.npz'), kind=kind, rivets=np.array(RIVETS), **M)
    f_c, f_n, f_o = colour(name, M, kind, log)
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = .5
    def tex(f, data): i = bpy.data.images.load(f); i.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; t = nt.nodes.new('ShaderNodeTexImage'); t.image = i; return t.outputs[0]
    nt.links.new(tex(f_c, False), b.inputs['Base Color']); nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(tex(f_n, True), nm.inputs['Color']); nt.links.new(nm.outputs[0], b.inputs['Normal'])
    sp = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(tex(f_o, True), sp.inputs[0]); nt.links.new(sp.outputs[1], b.inputs['Roughness']); nt.links.new(sp.outputs[2], b.inputs['Metallic'])
    gr = bpy.data.node_groups.get('glTF Material Output') or bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    if not gr.interface.items_tree: gr.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    g = nt.nodes.new('ShaderNodeGroup'); g.node_tree = gr; nt.links.new(sp.outputs[0], g.inputs['Occlusion']); return m
