"""Renault FT no. 73523: all shapes. Metres, z=0 is the ground, the tank faces -Y, its right side is -X.
The numbers were measured on the three photos (cameras solved from ~70 matched points)."""
import json, math, os
import numpy as np
from mathutils.geometry import tessellate_polygon
from mathutils import Vector, Matrix
from geo import *
import rear, cupola

HERE = os.path.dirname(os.path.abspath(__file__))
# final objects
HULL, TURRET, GUN_, BARREL, FRAME_R, FRAME_L = range(6)
NAMES = ['hull', 'turret', 'gun', 'barrel', 'frame_R', 'frame_L']

# ---------------------------------------------------------------- main sizes
W = .461                                   # half width of the armoured hull
ZT = 1.438                                 # top of the side walls
Y1, Y2 = -.500, .242                       # vertical joints of the side armour
A = (1.134, ZT); B = (1.423, 1.305)        # (y,z) where the engine deck starts to slope, and the rear corner
CT = (.19, 1.935, 1.205); CB = (.2456, 1.83, .465)   # rear corners of the stern
BOT = .45
HT = (.244, -.819, ZT); HB = (.239, -.912, 1.169)  # driver's visor opening, top and bottom corner
BT = (.455, -.553, ZT); BB = (.455, -.673, 1.178)  # where the front armour bends inwards
GL = (.286, -1.520, .940)                  # lower corner of the sloping driver's door
NT = (.281, -1.546, .932); NB = (.177, -1.726, .589); NL = (.24, -1.633, .43)
TUR = Vector((0, -.254, 1.452))            # turret pivot
LIFT = .0162                               # all shapes are measured from the pins' plane; this sets the tread of the lower shoes on z = 0
CUP = (.100, -.122)                        # cupola centre
GUNP = Vector((-.13, -.62, 1.717))         # gun trunnion
MUZ = -1.005                               # muzzle y
ROOF = [(Y2, W, ZT, .24, 1.545, 1.585), (A[0], W, ZT, .24, 1.540, 1.572), (B[0], W, B[1], .23, 1.425, 1.440), (CT[1], CT[0], CT[2], .11, 1.216, 1.222)]


def mx(p, s): return (p[0] * s, p[1], p[2])


def hull_body(M):
    """Closed armour box without any overlays."""
    v, f = [], []
    def P(p):
        p = tuple(round(c, 5) for c in p)
        if p not in v: v.append(p)
        return v.index(p)
    def F(*ps): f.append([P(p) for p in ps])
    a15 = (W, Y2, ZT); a0 = (W, *A); a1 = (W, *B); a2 = (W, B[0], BOT); a7 = (W, BB[1], BOT); fb = (GL[0], GL[1], BOT)
    a5 = (W, BT[1], ZT); a6 = (W, BB[1], BB[2])
    for s in (1, -1):
        m = lambda *q: [mx(p, s) for p in q]
        F(*m(a5, a15, a0, a1, a2, a7, a6)); F(*m(a1, CT, CB, a2)); F(*m(a5, a6, HB, HT)); F(*m(a6, GL, HB))
        F(*m(a6, a7, fb, GL)); F(*m(GL, fb, NL, NB, NT))
        for (y0, w0, z0, m0, zm0, zc0), (y1, w1, z1, m1, zm1, zc1) in zip(ROOF, ROOF[1:]):
            F(*m((w0, y0, z0), (m0, y0, zm0), (m1, y1, zm1), (w1, y1, z1))); F(*m((m0, y0, zm0), (0, y0, zc0), (0, y1, zc1), (m1, y1, zm1)))
        y, w, z, mm, zm, zc = ROOF[0]; F(*m((w, y, z), (mm, y, zm), (0, y, zc), (0, y, z)))
        y, w, z, mm, zm, zc = ROOF[-1]; F(*m((w, y, z), (mm, y, zm), (0, y, zc), (0, CB[1], CB[2]), CB))
        F(*m(a2, CB, (0, CB[1], CB[2]), (0, B[0], BOT))); F(*m(a7, a2, (0, B[0], BOT), (0, BB[1], BOT))); F(*m(fb, a7, (0, BB[1], BOT), (0, GL[1], BOT)))
        F(*m(NL, fb, (0, GL[1], BOT), (0, NL[1], NL[2])))
        F(*m(HT, a5, a15, (0, Y2, ZT), (0, HT[1], ZT)))
    F(HT, HB, mx(HB, -1), mx(HT, -1)); F(HB, GL, mx(GL, -1), mx(HB, -1)); F(GL, NT, mx(NT, -1), mx(GL, -1))
    F(NT, NB, mx(NB, -1), mx(NT, -1)); F(NB, NL, mx(NL, -1), mx(NB, -1))
    M.solid(v, f, CAMO, .003)


def arc(c, r, a0, a1, n):
    return [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def hinge(M, p, d, n, L=.09, r=.009, leaf=.05):
    """Hinge barrel along d at p with a riveted leaf lying on the plate."""
    p, d, n = V(p), V(d).normalized(), V(n).normalized(); s = n.cross(d)
    M.cyl(p - d * L / 2 + n * r, p + d * L / 2 + n * r, r, 10)
    for q in (1, -1):
        M.plate([p - d * L * .42, p + d * L * .42, p + d * L * .42 + s * q * leaf, p - d * L * .42 + s * q * leaf], .005, n=n)
        for k in (-1, 1): M.rivet(p + d * k * L * .24 + s * q * leaf * .62 + n * .005, n, .008, .006)


def slope_n(a, b, c): return (V(b) - V(a)).cross(V(c) - V(a)).normalized()


def hull(M):
    M.cur = HULL
    hull_body(M)
    for s in (1, -1):
        m = lambda p: V(mx(p, s))
        out = V(s, 0, 0)
        # angled armour beside the driver's visor: a riveted plate laid over the bend
        a, b, c, d = m(BT), m(BB), m(HB), m(HT); a = a.lerp(d, -.02); b = b.lerp(c, .02)
        n = slope_n(a, b, c) * (-1 if slope_n(a, b, c).y > 0 else 1)
        M.plate([a, b, c, d], .009, n=n)
        # side strip under the turret ring
        ya, yb = (-.439, -.062)
        M.box((s * (W + .004), (ya + yb) / 2, 1.409), (.008, yb - ya, .054), bevel=.002)
        # cover strip along the engine deck, hinges between deck panels
        n1 = slope_n((W * s, A[0], ZT), (.24 * s, A[0], 1.540), (W * s, B[0], B[1])); n1 = n1 if n1.z > 0 else -n1
        hinge(M, (.40 * s, A[0] - .003, 1.468), (-s * .22, 0, .103), (s * .2, .25, 1), .075)
        hinge(M, (.24 * s, A[0] - .003, 1.543), (-s * .22, 0, .06), (s * .1, .25, 1), .075)
        # driver's door hinges on both edges of the slope
        g = lambda y: V(s * (.335 + (y + .93) / (-1.546 + .93) * (.285 - .335)), y, 1.150 + (y + .93) / (-1.546 + .93) * (.932 - 1.150))
        nd = V(0, -.334, .943)
        for y in (-1.0, -1.42):
            p = g(y) + nd * .008; q = (g(y - .05) - g(y + .05)).normalized()
            M.cyl(p - q * .05 + nd * .008 + V(s * .008, 0, 0), p + q * .05 + nd * .008 + V(s * .008, 0, 0), .011, 10)
            M.plate([p - q * .036, p + q * .036, p + q * .036 - V(s * .06, 0, 0), p - q * .036 - V(s * .06, 0, 0)], .012, n=nd)
            for k in (-1, 1): M.rivet(p + q * k * .02 - V(s * .036, 0, 0) + nd * .012, nd, .0085, .008)
            c = V(s * .03, 0, -.045)
            M.box(p + c + V(-s * .018, 0, 0), (.012, .075, .05), rot=None, bevel=.002)
        # door leaf
        e = lambda x, y: V(x * s, y, 1.150 + (y + .93) / (-1.546 + .93) * (.932 - 1.150))
        M.plate([p - nd * .024 for p in (e(.001, -.925), e(.335, -.925), e(.287, -1.552), e(.001, -1.552 + (.006 if s > 0 else 0)))], .033 if s < 0 else .032, n=nd)
        # hand grip on each leaf
        hx, hy = (.070, -1.165) if s > 0 else (.076, -1.18)
        z = lambda y: e(0, y).z
        a, b = V(hx * s, hy + .055, z(hy + .055)), V(hx * s, hy - .055, z(hy - .055))
        u = nd * .045
        M.tube([a, a + u * .6, a.lerp(b, .12) + u, a.lerp(b, .5) + u * 1.08, a.lerp(b, .88) + u, b + u * .6, b], .007, 8)
        for q in (a, b): M.lathe([(.017, .007), (.015, .013), (.007, .016), (.007, .02)], q, nd, 8)
        # nose cheek overlay and tow ring
        if s > 0: M.tube([V(s * .372, -1.13, .70) + V(s * .012 * math.cos(t), .045 * math.cos(t), .045 * math.sin(t)) for t in [k * math.pi / 6 for k in range(12)]], .009, 8, closed=True)
        M.box((s * .365, -1.09, .70), (.05, .035, .05))
        if s < 0:                           # small safety chain on the right cheek
            chain(M, [(-.362, -1.30, .875), (-.372, -1.31, .80), (-.374, -1.315, .72), (-.374, -1.32, .64), (-.370, -1.325, .56)], .030, .017, .0028)
            M.box((-.345, -1.30, .885), (.06, .05, .006), CAMO, .002)
        # cross arm to the track frame
        M.solid([(s * .22, -1.565, .400), (s * .22, -1.42, .400), (s * .22, -1.42, .485), (s * .22, -1.565, .485),
                 (s * .60, -1.545, .425), (s * .60, -1.47, .425), (s * .60, -1.47, .480), (s * .60, -1.545, .480)],
                [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .006)
        # rear axle and final drive box
        M.cyl((s * (W - .02), 1.303, .48), (s * .60, 1.303, .48), .075, 18)
        M.lathe([(.13, 0), (.125, .015), (.085, .03), (.08, .05)], (s * W, 1.303, .48), (s, 0, 0), 20)
        for k in range(8): t = k * math.pi / 4; M.bolt((s * (W + .013), 1.303 + .108 * math.cos(t), .48 + .108 * math.sin(t)), (s, 0, 0), .010, .009, .004, washer=False)
        # small guide roller low at the stern
        M.cyl((s * .30, 1.70, .57), (s * .385, 1.70, .57), .042, 16); M.cyl((s * .20, 1.70, .57), (s * .40, 1.70, .57), .016, 10)
        # pistol-port / plate straps low on the wall (behind the frame)
    # --- driver's visor: a door hung from a sprung rod, slightly ajar
    hn = V(0, -.945, .327)
    t, b = V(0, -.826, 1.430), V(0, -.934, 1.166)
    M.plate([t + V(.247, 0, 0), t - V(.247, 0, 0), b - V(.262, 0, 0), b + V(.262, 0, 0)], .010, n=hn)
    at = lambda x, k, h=.010: t.lerp(b, k) + V(x, 0, 0) + hn * h
    M.cyl(at(-.165, .10, .022), at(.165, .10, .022), .0085, 10)
    M.tube([at(-.10 + .2 * i / 150, .10, .022) + (hn * math.cos(i * .84) + V(0, .327, .945) * math.sin(i * .84)) * .0125 for i in range(151)], .003, 4)
    for x in (-.165, .165):
        M.solid(*boxat(at(x, .22, .0145), frame(hn), (.030, .098, .009)), CAMO, .003)
        M.lathe([(.016, -.018), (.016, .018)], at(x, .10, .022), (1, 0, 0), 10); M.cyl(at(x, .10, .022) - V(.017, 0, 0), at(x, .10, .022) + V(.017, 0, 0), .0155, 10)
    for x in (-.016, .018): M.tube([at(x, .10, .034), at(x, .25, .02), at(x + .004, .40, .012)], .0035, 6); M.rivet(at(x + .004, .41), hn, .008, .008)
    for x, k in ((-.055, .42), (.05, .42), (-.215, .14), (.215, .14), (-.20, .74), (.20, .74)): M.rivet(at(x, k), hn, .0095, .009)
    M.solid(*boxat(at(0, .69, .0102), frame(hn), (.118, .005, .0012)), BORE, 0)
    for s in (1, -1):
        n = V(s * .632, -.735, .247).normalized(); a, b = V(s * .380, -.7155, 1.2475), V(s * .296, -.7865, 1.2475)
        t0, t1, t2 = V(mx(BT, s)), V(mx(BB, s)), V(mx(HB, s)); n = slope_n(t0, t1, t2); n = n if n.y < 0 else -n
        M.solid(*boxat(a.lerp(b, .5) + n * ((t0 - a.lerp(b, .5)).dot(n) + SLIT_H), Matrix((V(0, 0, 1).cross(n).normalized(), n.cross(V(0, 0, 1).cross(n).normalized()), n)).transposed(), (.105, .0062, .003)), BORE, 0)
    # --- nose plates
    q = [mx(NT, -1), NT, NB, mx(NB, -1)]; nn = V(0, -.885, .465) if False else slope_n(*q[:3]); nn = nn if nn.y < 0 else -nn
    M.plate([V(*q[0]) + V(-.004, 0, .002), V(*q[1]) + V(.004, 0, .002), q[2], q[3]], .008, n=nn)
    # --- deck: sheet that covers the engine, with a lip over the turret platform
    for s in (1, -1):
        prof = [(W * s, ZT), (.24 * s, 1.545), (0, 1.585)]
        for (xa, za), (xb, zb) in zip(prof, prof[1:]):
            n = V(-(zb - za), 0, xb - xa).normalized(); n = n if n.z > 0 else -n
            M.plate([(xa, Y2 - .035, za), (xb, Y2 - .035, zb), (xb, Y2 + .03, zb), (xa, Y2 + .03, za)], .006, n=n)
            q = 1.127
            z1 = {W: ZT, .24: 1.540, 0: 1.572}
            M.plate([(xa, Y2 + .025, za), (xb, Y2 + .025, zb), (xb, q, z1[abs(xb)]), (xa, q, z1[abs(xa)])], .004, n=n)
    rear.hatch(M)
    # --- turret race
    M.lathe([(.50, 0), (.50, .016), (.47, .016)], (TUR.x, TUR.y, ZT), (0, 0, 1), 48, DARK)
    # --- stern: transmission door (not on the photos), rod and crank dog
    for s in (1, -1):
        M.plate([(0, 1.932, 1.17), (s * .165, 1.932, 1.17), (s * .165, 1.846, .58), (0, 1.846, .58)], .008, n=(0, .99, -.14))
        for k in range(5): M.rivet((s * .145, 1.932 - .086 * (k * .23 + .04) + .006, 1.17 - .59 * (k * .23 + .04)), (0, .99, -.14), .011, .009)
    M.cyl((0, 1.86, .80), (0, 1.95, .80), .035, 14); M.cyl((0, 1.94, .80), (0, 1.985, .80), .020, 10)
    M.cyl((-.20, 1.90, .985), (-.20, 1.985, .985), .008, 8)
    muffler(M); brackets(M); rear.tail(M, chain)
    # --- rivets measured on the photos
    for p, n, r in json.load(open(os.path.join(HERE, 'rivets.json')))['hull']: M.rivet(p, n, r, r * .85)


def boxat(c, R, s):
    vs = []
    for x in (-1, 1):
        for y in (-1, 1):
            for z in (-1, 1): vs.append(tuple(V(c) + R @ V(x * s[0] / 2, y * s[1] / 2, z * s[2] / 2)))
    return vs, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def muffler(M):
    x, z, y0, y1, r = -.568, 1.222, .789, 1.472, .073
    M.lathe([(0, .004), (r - .012, .004), (r - .010, .010), (r - .004, .010), (r, 0), (r + .003, .003), (r + .003, .016), (r, .02), (r, y1 - y0 - .02),
             (r + .003, y1 - y0 - .016), (r + .002, y1 - y0 - .002), (r - .006, y1 - y0), (.03, y1 - y0 + .008), (0, y1 - y0 + .008)], (x, y0, z), (0, 1, 0), 28)
    for k in range(6): t = k * math.pi / 3 + .3; M.bolt((x + .05 * math.cos(t), y0 + .006, z + .05 * math.sin(t)), (0, -1, 0), .008, .009, .010, washer=False)
    M.tube([(x, y1, z + .01), (x, y1 + .03, z + .012), (x, y1 + .08, z + .006), (x, y1 + .125, z - .018), (x, y1 + .165, z - .040)], .017, 12, caps=False)
    M.tube([(x, y1 + .165, z - .040), (x, y1 + .10, z - .008), (x, y1 + .05, z + .008)], .0145, 10, BORE, caps=False)
    for y in (y0 + .10, y1 - .10):
        M.box((-.49, y, z + .055), (.075, .030, .006)); M.rivet((-.463, y, z + .078), (-1, 0, 0), .011, .009)
    M.cyl((-.45, y0 + .20, z), (-.52, y0 + .20, z), .026, 14)


def brackets(M):
    # right side: two hook-shaped tool holders with leather straps
    for y in (.18, -.395):
        x = -W
        M.box((x - .004, y, 1.305), (.008, .030, .20), GUN)
        M.tube([(x - .006, y, 1.288), (x - .070, y, 1.284), (x - .102, y, 1.288), (x - .122, y, 1.306), (x - .118, y, 1.330), (x - .134, y, 1.352), (x - .140, y, 1.366)], .0070, 6, GUN)
        M.box((x - .012, y + .010, 1.215), (.020, .034, .030), GUN)
        for z in (1.39, 1.215): M.rivet((x - .008, y, z), (-1, 0, 0), .010, .009, tag=GUN)
        # strap from the top of the plate to the hook, its end hanging down
        strap(M, [(x - .010, y, 1.404), (x - .030, y, 1.392), (x - .070, y, 1.372), (x - .110, y, 1.366), (x - .143, y, 1.371), (x - .153, y, 1.355), (x - .151, y, 1.325), (x - .146, y + .002, 1.290), (x - .144, y + .003, 1.268)], (0, 1, 0), .024)
        M.box((x - .150, y, 1.340), (.010, .031, .020), GUN)
    # left side: a double shelf for tools
    s = W
    for y, z0, z1 in ((.452, 1.0, 1.285), (.823, 1.0, 1.285), (.868, 1.135, 1.285), (1.215, 1.135, 1.290)):
        M.box((s + .009, y, (z0 + z1) / 2), (.018, .010, z1 - z0), GUN)
        M.box((s + .003, y + .014, (z0 + z1) / 2), (.005, .028, z1 - z0), GUN)
    for y0, y1 in ((.452, .868), (.823, 1.215)): M.box((s + .027, (y0 + y1) / 2, 1.137), (.054, y1 - y0, .008), GUN)
    for y0, w in ((.452, .30), (.823, .30)):
        g = [(y0, 1.0), (y0 + .012, 1.0)] + [(y0 + w - (w - .012) * math.cos(a), 1.0 + .128 * math.sin(a)) for a in [k * math.pi / 14 for k in range(1, 7)]] + [(y0 + w, 1.135), (y0, 1.135)]
        M.prism(g, 'x', s + .001, s + .006, GUN, 0)
        cu = [(y0 + w - w * math.cos(a), 1.0 + .134 * math.sin(a)) for a in [k * math.pi / 16 for k in range(9)]]      # flange along the curve
        for (ya, za), (yb, zb) in zip(cu, cu[1:]): M.solid([(xx, yy, zz + dz) for xx in (s, s + .046) for yy, zz in ((ya, za), (yb, zb)) for dz in (-.004, .004)], [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)], GUN, 0)
        M.rivet((s + .007, y0 + .012, 1.013), (1, 0, 0), .010, .009, tag=GUN)
    for y0, y1 in ((.452, .860), (.868, 1.215)):
        P = [(s + .022, y0 + (y1 - y0) * t, 1.275 - .062 * math.sin(math.pi * min(1, t * 1.25)) if t < .55 else 1.213 + (t - .55) / .45 * .062) for t in (0, .12, .25, .4, .5, .55, .7, .85, 1)]
        strap(M, P, (0, 0, 1), .014)
    M.box((s + .006, 1.09, 1.225), (.012, .035, .075), GUN); M.rivet((s + .012, 1.09, 1.20), (1, 0, 0), .009, .008, tag=GUN)
    # small foot stirrup
    M.box((s + .004, 1.095, 1.0), (.008, .012, .105), GUN)
    for z in (1.05, .953): M.tube([(s + .004, 1.095, z), (s + .035, 1.11, z), (s + .038, 1.19, z), (s + .035, 1.275, z), (s + .002, 1.285, z)], .0055, 6, GUN)


SLIT_H = .0116         # middle of the slit strip above the plane of the corner plate's back
def strap(M, pts, up, w, t=.004):
    pts = [V(p) for p in pts]; up = V(up); e = (pts[-1] - pts[-2]).normalized(); pts += [pts[-1] + e * w * .45, pts[-1] + e * w * .70]; wd = [w] * (len(pts) - 2) + [w * .72, w * .16]      # pointed end
    vs = []; n = len(pts)
    for i, p in enumerate(pts):
        d = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized(); u = (up - d * up.dot(d)).normalized(); s = d.cross(u) * t / 2
        w = wd[i]; vs += [p + u * w / 2 + s, p - u * w / 2 + s, p - u * w / 2 - s, p + u * w / 2 - s]
        if i in (n - 3, n - 4, n - 5): c = (p + pts[i - 1]) / 2; M.cyl(c - s * 1.12, c + s * 1.12, w * .085, 6, BORE, ch=0)
    fs = [(0, 1, 2, 3), tuple(4 * (n - 1) + k for k in (3, 2, 1, 0))]
    for i in range(n - 1): fs += [(4 * i + k, 4 * i + 4 + k, 4 * i + 4 + (k + 1) % 4, 4 * i + (k + 1) % 4) for k in range(4)]
    M.solid(vs, fs, STRAP, 0)


def chain(M, pts, L=.078, W_=.056, r=.0088):
    P = np.array(pts); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    step = L - 2 * r - .001; n = int(d[-1] / step); s = np.linspace(0, d[-1], n + 1)
    # smooth curve through the points
    q = np.stack([np.interp(np.linspace(0, d[-1], 400), d, P[:, k]) for k in range(3)], 1)
    for _ in range(20): q[1:-1] = (q[:-2] + q[1:-1] * 2 + q[2:]) / 4
    dq = np.linspace(0, d[-1], 400); c = np.stack([np.interp(s, dq, q[:, k]) for k in range(3)], 1)
    for i in range(n):
        a, b = c[i], c[i + 1]; t = V(*(b - a)).normalized(); u = t.cross(V(1, .15, .1)).normalized()
        w = t.cross(u); ang = math.radians(45 if i % 2 else -45)
        M.link((a + b) / 2, t, u * math.cos(ang) + w * math.sin(ang), L, W_, r)


# ---------------------------------------------------------------- turret
from cupola import WALL, SEAM
TURP = [(.455, 0), (.516, 0), (.519, .006), (.519, .020), (.512, .027), (.505, .050), (.491, .115), (.462, .250), (WALL(SEAM), SEAM - 1.452)]
PLY = lambda z: -.7115 + (z - 1.689) * .205           # gun shield plane: y at height z, before it is stood off


def turret(M):
    M.cur = TURRET
    i0 = len(M.v); M.lathe(TURP, TUR, (0, 0, 1), 72, up=(0, 1, 0)); i1 = len(M.v)
    for i in range(i0, i1):                 # the casting is flat where the gun shield sits
        x, y, z = M.v[i]; lim = PLY(z) + .004; k = min(1, max(0, (z - 1.478) / .028))
        if y < lim and z < 1.90: M.v[i] = (x, y + (lim - y) * k, z)
    i2 = len(M.v); cupola.roof(M, TUR, CUP)
    for i in range(i2, len(M.v)):           # the roof is flat behind the shield too
        x, y, z = M.v[i]; lim = PLY(min(z, 1.866)) + .004
        if y < lim and z < 1.88: M.v[i] = (x, lim, z)
    cupola.cupola(M, CUP, boxat)
    # gun shield: plate stood off the turret wall, box frame behind it, square opening
    x0, x1, z0, z1 = -.261, .126, 1.508, 1.856
    ox0, ox1, oz0, oz1 = -.196, .074, 1.578, 1.792
    pn = V(0, -1, .205).normalized()
    p = lambda x, z, h=0: V(x, PLY(z), z) + pn * h
    def ring(a0, a1, b0, b1, h0, h1, tag):
        o = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)] if a0 is None else a0
        i = a1; vs = [p(x, z, h) for h in (h0, h1) for q in (o, i) for x, z in q]
        f = []
        for k in range(4):
            j = (k + 1) % 4
            f += [(k, j, 4 + j, 4 + k), (8 + k, 12 + k, 12 + j, 8 + j), (k, 8 + k, 8 + j, j), (4 + k, 4 + j, 12 + j, 12 + k)]
        M.solid(vs, f, tag, .0025)
    ring(None, [(ox0, oz0), (ox1, oz0), (ox1, oz1), (ox0, oz1)], 0, 0, 0, .014, CAMO)
    # side walls of the frame, down to the turret
    for x in (x0 + .012, x1 - .012):
        zt = 1.832
        M.solid([(x - .006, PLY(z0), z0 + .01), (x + .006, PLY(z0), z0 + .01), (x + .006, PLY(zt), zt), (x - .006, PLY(zt), zt),
                 (x - .006, -.60, z0 + .01), (x + .006, -.60, z0 + .01), (x + .006, -.60, zt - .012), (x - .006, -.60, zt - .012)],
                [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .002)
    M.solid([p(ox0 - .012, oz0 - .012, -.045), p(ox1 + .012, oz0 - .012, -.045), p(ox1 + .012, oz1 + .012, -.045), p(ox0 - .012, oz1 + .012, -.045)] +
            [p(ox0 - .012, oz0 - .012, -.05), p(ox1 + .012, oz0 - .012, -.05), p(ox1 + .012, oz1 + .012, -.05), p(ox0 - .012, oz1 + .012, -.05)],
            [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], DARK, 0)
    for x, z in ((-.232, 1.832), (.098, 1.832), (-.232, 1.535), (.098, 1.535)): M.rivet(p(x, z, .014), pn, .0065, .003, 8)
    for s, x in ((-1, x0 + .006), (1, x1 - .006)):
        for z in (1.55, 1.605, 1.755, 1.815): M.rivet((x, PLY(z) + .045, z), (s, 0, 0), .010, .009)
    M.plate([p(-.20, 1.572, .014), p(.03, 1.572, .014), p(.0, 1.556, .014), p(-.17, 1.556, .014)], .012, n=pn)
    cupola.door(M, TUR, boxat)
    for p, n, r in json.load(open(os.path.join(HERE, 'rivets.json')))['turret']:
        t = math.degrees(math.atan2(p[1] - TUR.y, p[0] - TUR.x))
        if 38 < t < 114: continue                                   # hidden under the door
        if p[2] > SEAM - .004: p, n = cupola.on_roof(p, TUR, CUP)
        M.rivet(p, n, r, r * .85)

    # ------------ gun: mantlet with recoil cylinder and sight tube (elevates), barrel (recoils)
    M.cur = GUN_
    x, y, z = GUNP.x, GUNP.y, GUNP.z
    mz = 1.689
    M.solid(*boxat((-.061, -.688, mz), frame((0, -.9796, .2008)), (.262, .212, .018)), CAMO, .004)
    M.solid(*boxat((-.10, -.700, mz - .008), frame((0, -.9796, .2008)), (.165, .185, .016)), CAMO, .004)
    zb = 1.727; zr = 1.641
    M.lathe([(.0545, 0), (.0545, .203), (.0525, .206), (.040, .206)], (x, -.715, zb), (0, -1, 0), 24, GUN)           # cradle sleeve
    M.lathe([(.0405, 0), (.0405, .215), (.0395, .218), (.0395, .222), (.0405, .225), (.0405, .260), (.038, .278), (.030, .292), (.016, .300), (0, .302)], (x, -.712, zr), (0, -1, 0), 22, GUN)
    M.lathe([(.0445, 0), (.0445, .145), (.0425, .147), (.040, .147)], (x, -.712, zr), (0, -1, 0), 22, GUN)
    M.box((x, -.79, (zb + zr) / 2 + .003), (.030, .15, .045), GUN, .004)
    for s in (-1, 1):
        M.box((x + s * .044, -.785, zr + .012), (.010, .14, .022), GUN, .003)
        for q in (-.735, -.785, -.835): M.rivet((x + s * .049, q, zr + .012), (s, 0, 0), .006, .005, tag=GUN)
    M.lathe([(.0230, 0), (.0230, .110), (.0215, .113), (.0135, .113), (.0135, .080), (0, .080)], (.020, -.70, 1.722), (0, -1, 0), 16, GUN)
    M.box((.045, -.705, 1.79), (.03, .02, .012), GUN)
    M.cur = BARREL
    L = -.72 - MUZ
    M.lathe([(.0400, -.06), (.0400, L - .087), (.0362, L - .085), (.0362, L - .002), (.0342, L), (.0195, L), (.0185, L - .003), (.0185, L - .12), (0, L - .12)], (x, -.72, zb), (0, -1, 0), 24, GUN)
    # dark bore
    M.lathe([(.0184, L - .004), (.0184, L - .119), (0, L - .119)], (x, -.72, zb), (0, -1, 0), 16, BORE)


# ---------------------------------------------------------------- track frames (drawn for the right side, mirrored for the left)
YI, ZI, YS, ZS = -1.450, .600, 1.303, .482
GIRD = [(-.978, .992), (-.574, .937), (-.197, .883), (.179, .832), (.559, .785), (.962, .728)]
CX = -.7025                                                  # middle of the track


def frame_side(M, s):
    """s=-1 right, +1 left."""
    M.cur = FRAME_R if s < 0 else FRAME_L
    M.M = Matrix() if s < 0 else Matrix.Scale(-1, 4, (1, 0, 0))
    XO, XI, ZTB = -.795, -.540, .514
    # outer and inner side plates
    low = [(1.352, .412), (1.24, .295), (1.12, .222), (.98, .186), (.80, .176), (-1.13, .176), (-1.60, .395)]
    up = [(-1.615, ZTB), (.83, ZTB), (.95, .497), (1.03, .497), (1.10, .508), (1.17, .538), (1.23, .562)] + arc((YS, ZS), .110, 118, -52, 14)
    M.prism(up + low, 'x', XO + .012, XO, CAMO, .002)
    lowi = [(1.10, .222), (.98, .186), (.80, .176), (-1.02, .176)]
    M.prism([(-1.02, ZTB), (.83, ZTB), (.95, .497), (1.10, .497)] + lowi, 'x', XI, XI - .010, CAMO, .002)
    M.prism([(-1.60, .505), (-1.02, .512), (-1.02, .40), (-1.60, .42)], 'x', XI, XI - .014, CAMO, .002)
    # bogie plate between the halves of the road wheels: closes the row to the light
    M.box(((XO + XI) / 2, .02, .222), (.014, 2.20, .184), DARK, 0)
    # top plate, front end block
    M.box(((XO + XI) / 2, (.83 - .975) / 2, ZTB - .001), (XI - XO + .006, .83 + .975, .010), CAMO, .002)
    M.prism([(-1.615, .418), (-1.615, .505), (-1.60, .518), (-1.575, .518), (-1.575, .418)], 'x', -.843, -.725, CAMO, .011, 2)
    M.bolt((-.785, -1.597, .516), (0, 0, 1), .017, .014, .004)
    M.box((-.770, -1.30, ZTB - .001), (.062, .60, .012), CAMO, .002)
    # heavy rail along the upper front edge, and the angled guard bar below
    M.prism([(-.812, .452), (-.840, .456), (-.843, .478), (-.838, .512), (-.822, .520), (-.77, .520), (-.77, .452)], 'y', -.548, -1.612, CAMO, .007, 2)
    def band(path, h, x0, x1):
        vs = []; n = len(path)
        for i, (y, z) in enumerate(path):
            a, b = path[max(i - 1, 0)], path[min(i + 1, n - 1)]; d = Vector((b[0] - a[0], b[1] - a[1])).normalized(); u = Vector((-d.y, d.x)); u = u if u.y > 0 or (abs(u.y) < .3 and u.x < 0) else -u
            for x, hh in ((x0, 0), (x1, 0), (x1, h), (x0, h)): vs.append((x, y + u.x * hh, z + u.y * hh))
        fs = [(0, 1, 2, 3), tuple(4 * (n - 1) + k for k in (3, 2, 1, 0))]
        for i in range(n - 1): fs += [(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k) for k in range(4)]
        M.solid(vs, fs, CAMO, .002)
    band([(-.845, .160), (-1.10, .158), (-1.15, .170), (-1.19, .186), (-1.612, .378)], .038, -.800, -.838)
    # bottom flange, sweeping up round the sprocket
    band([(-.86, .162), (.80, .162), (.98, .172), (1.12, .208), (1.24, .280), (1.33, .362)] + arc((YS, ZS), .114, -40, 122, 16) + [(1.215, .562), (1.17, .534), (1.10, .504), (1.03, .489), (.95, .489), (.83, .507)], .013, -.795, -.832)
    for a in (17, 82):                                             # clamps on the flange
        c = V(-.812, YS + .128 * math.cos(math.radians(a)), ZS + .128 * math.sin(math.radians(a))); R = Matrix.Rotation(math.radians(a), 3, 'X'); M.box(c, (.036, .036, .030), CAMO, .003, R); M.box(c + R @ V(0, .024, 0), (.028, .016, .022), CAMO, .003, R)
    band([(-.86, .174), (.80, .174), (.98, .184)], .040, -.795, -.801)
    # sprocket bearing
    M.lathe([(.086, 0), (.086, .005), (.082, .008), (.056, .009), (.052, .014), (.050, .014)], (XO + .001, YS, ZS), (-1, 0, 0), 28)
    M.lathe([(.047, .010), (.047, .034), (.044, .038), (.036, .038), (.036, .052), (.033, .055), (.0165, .055), (.0155, .030)], (XO, YS, ZS), (-1, 0, 0), 24); M.lathe([(.0165, .034), (0, .034)], (XO, YS, ZS), (-1, 0, 0), 12, BORE)
    for k in range(6): t = k * math.pi / 3 + .2; M.box((XO - .037, YS + .041 * math.cos(t), ZS + .041 * math.sin(t)), (.004, .015, .006), DARK, 0, Matrix.Rotation(t, 3, 'X'))
    # rivet rows
    for k in range(38):
        y = .80 - k * .0365
        if y > -.53: M.rivet((XO + .018, y, ZTB + .004), (0, 0, 1), .0062, .005, 6)
        M.rivet((XI - .018, y, ZTB + .004), (0, 0, 1), .0062, .005, 6)
    for k in range(31): M.rivet((XO - .006, .93 - k * .0585, .200 if k > 1 else .204), (-1, 0, 0), .0085, .007)
    for y, z in ((1.02, .218), (1.10, .245), (.98, .375), (.90, .375), (1.05, .315), (.96, .315), (.87, .315), (.78, .315), (.80, .375), (1.20, .33), (-.55, .28), (-1.28, .34), (-.95, .27)): M.rivet((XO, y, z), (-1, 0, 0), .0085, .007)
    M.bolt((XO, .080, .330), (-1, 0, 0), .019, .014, .012)
    # splice plate low on the side, and the curved seam plate over the rear third
    M.box((XO - .009, .575, .214), (.008, .26, .062), CAMO, .003)
    for k in range(6): M.rivet((XO - .013, .47 + k * .042, .232), (-1, 0, 0), .007, .006, 6); M.rivet((XO - .013, .49 + k * .036, .196), (-1, 0, 0), .0055, .005, 6)
    sp = [(1.18, .54), (.54, .492), (.60, .455), (.645, .41), (.645, .372), (.60, .315), (.50, .252), (.98, .19), (1.12, .235), (1.235, .305), (1.24, .56)]
    M.prism([(.83, .508), (.52, .508), (.57, .476), (.628, .440), (.655, .395), (.640, .350), (.585, .300), (.50, .250), (.95, .235), (1.08, .262), (1.17, .315), (1.20, .40), (1.17, .520), (1.10, .492), (.98, .482)], 'x', XO, XO - .004, CAMO, .001)
    # caps and the lubricator box on top
    for y in (.49, -.488):
        M.lathe([(.046, 0), (.046, .004), (.028, .004), (.028, .026), (.025, .029), (0, .029)], (-.684, y, ZTB + .004), (0, 0, 1), 18)
    M.prism([(-.735, 0), (-.735, .035), (-.722, .050), (-.700, .058), (-.640, .058), (-.618, .050), (-.605, .035), (-.605, 0)] and [(-.745, ZTB), (-.745, ZTB + .032), (-.733, ZTB + .046), (-.712, ZTB + .053), (-.640, ZTB + .053), (-.619, ZTB + .046), (-.607, ZTB + .032), (-.607, ZTB)], 'y', -.095, .085, CAMO, .011, 2)
    M.box((-.676, -.005, ZTB + .006), (.160, .235, .008), CAMO, .003)
    for x in (-.742, -.61):
        for y in (-.108, .098): M.bolt((x, y, ZTB + .010), (0, 0, 1), .009, .009, .006, washer=False)
    for y in (-.05, .045): M.bolt((-.745, y, ZTB + .024), (-1, 0, 0), .012, .008, .005, washer=False)
    # upper girder with its roller bolts
    g0, g5 = GIRD[0], GIRD[-1]
    for x in (-.786, -.628):
        M.bar((x, .985, .727), (x, -.880, .9788), .064, .013, tag=CAMO, bevel=.003)
        for y, z in GIRD[1:5]:
            if x < -.7: M.bolt((x - .0065, y, z), (-1, 0, 0), .0215, .018, .014)
    for y, z in GIRD[1:]: M.cyl((-.79, y, z), (-.62, y, z), .012, 8)
    y, z = g5; M.lathe([(.034, 0), (.034, .012), (.030, .015), (.022, .015), (.022, .026), (0, .026)], (-.792, y, z), (-1, 0, 0), 14); M.bolt((-.816, y, z), (-1, 0, 0), .019, .012, .010, washer=False)
    # rear strut of the girder
    for x, t in ((-.800, .012), (-.622, .010)):
        M.prism([(.930, .755), (.995, .755), (1.000, .705), (.985, .655), (.975, .600), (.985, .520), (.815, .520), (.845, .560), (.885, .620), (.915, .690)], 'x', x, x + t, CAMO, .003)
    M.prism([(-.805, .545), (-.795, .60), (-.79, .69), (-.735, .70), (-.63, .69), (-.615, .60), (-.60, .545), (-.66, .585), (-.70, .592), (-.74, .585)], 'y', .945, .958, CAMO, .003)
    M.box((-.71, .90, .517), (.215, .185, .012), CAMO, .003)
    for y in (.835, .885, .945): M.bolt((-.805, y, .523), (0, 0, 1), .0115, .012, .006)
    # cast bracket of the spring: two bowed webs, joined at the top by a plate with a window
    BOW = [(.985, -.7935), (.940, -.798), (.885, -.822), (.860, -.832), (.835, -.836), (.800, -.826), (.760, -.792), (.720, -.766), (.680, -.761), (.630, -.763), (.580, -.776), (.535, -.796), (.518, -.800)]
    bow = lambda z: float(np.interp(z, [a for a, _ in BOW][::-1], [b for _, b in BOW][::-1]))
    zz = [.518 + (.985 - .518) * k / 18 for k in range(19)]
    for y, t in ((-.668, .0055), (-.803, .0055)):
        inner = [(-.690, .985), (-.660, .900), (-.640, .800), (-.625, .700), (-.600, .600), (-.560, .518)]
        M.prism([(bow(z) + .004, z) for z in zz] + inner, 'y', y - t, y + t, CAMO, .0015)
        M.prism([(bow(z), z) for z in zz] + [(bow(z) + .011, z) for z in reversed(zz)], 'y', y - .0105, y + .0105, CAMO, .003)      # thick outer edge
    def face(z0, z1, a, b, h=.004, n=5):
        zs = [z0 + (z1 - z0) * k / n for k in range(n + 1)]; M.prism([(bow(z) + h, z) for z in zs] + [(bow(z) + h + .010, z) for z in reversed(zs)], 'y', a, b, CAMO, .0015)
    face(.934, .983, -.800, -.671); face(.856, .888, -.800, -.671); face(.880, .942, -.800, -.786); face(.880, .942, -.685, -.671); face(.938, .980, -.739, -.731, .0, 3); face(.858, .886, -.739, -.731, .0, 3)
    M.prism([(-.668, .752), (-.590, .668), (-.560, .656), (-.560, .520), (-.668, .520)], 'x', -.722, -.710, CAMO, .002)
    M.prism([(-.795, -.585), (-.795, -.940), (-.785, -.952), (-.615, -.952), (-.605, -.940), (-.605, -.585)], 'z', .5135, .5255, CAMO, .002)
    for x, y in ((-.782, -.600), (-.782, -.692), (-.782, -.768), (-.782, -.862), (-.782, -.932), (-.752, -.900), (-.712, -.930)): M.bolt((x, y, .5255), (0, 0, 1), .0110, .012, .006)
    # springs, the seat of the outer one is an oval cup bolted to the bracket
    SY = -.902
    spring(M, (-.690, SY, .690), .204, .0445, .0072, 8.6, 16)
    spring(M, (-.700, -.736, .660), .195, .034, .0078, 8.5, 12)
    cup = lambda r, y0: [(-.690 + r * math.cos(t), SY + r * math.sin(t)) for t in np.linspace(math.pi, math.tau, 13)] + [(-.690 + r, y0), (-.690 - r, y0)]
    M.prism(cup(.064, -.806), 'z', .652, .686, CAMO, .004); o, i = cup(.064, -.806), cup(.055, -.815); m = len(o)
    M.solid([(x, y, z) for z in (.684, .702) for l in (o, i) for x, y in l], [q for k in range(m) for j in [(k + 1) % m] for q in ((k, j, m + j, m + k), (2 * m + k, 3 * m + k, 3 * m + j, 2 * m + j), (k, 2 * m + k, 2 * m + j, j), (m + k, m + j, 3 * m + j, 3 * m + k))], CAMO, .002)
    M.lathe([(0, 0), (.030, 0), (.030, .24)], (-.690, SY, .680), (0, 0, 1), 14, DARK)
    M.lathe([(0, 0), (.044, 0), (.047, .01), (.044, .03), (0, .03)], (-.700, -.736, .636), (0, 0, 1), 14)
    M.lathe([(.030, 0), (.052, 0), (.054, .004), (.054, .040), (.050, .050)], (-.690, SY, .890), (0, 0, 1), 20)
    # spring head: the forked casting that carries the first roller and the end of the girder
    hd = [(-.816, .992), (-.821, 1.006), (-.834, 1.013), (-.900, 1.024), (-.954, 1.034), (-.980, 1.030), (-1.000, 1.012), (-1.004, .990), (-.992, .968), (-.974, .950), (-.958, .920), (-.846, .920), (-.824, .944)]
    for x, t in ((-.806, .013), (-.625, .016)): M.prism(hd, 'x', x, x + t, CAMO, .004)
    M.box((-.70, -.905, .925), (.19, .118, .026), CAMO, .005)
    M.solid([(x, y, z) for y in (-.9215, -.9105) for x, z in ((-.798, 1.026), (-.826, 1.012), (-.828, .940), (-.800, .905), (-.745, .892), (-.745, .915), (-.798, .930))], [tuple(range(7)), tuple(range(7, 14))] + [(k, (k + 1) % 7, 7 + (k + 1) % 7, 7 + k) for k in range(7)], CAMO, .003)
    M.lathe([(.034, 0), (.034, .010), (.028, .013), (.0265, .024), (.021, .026), (.021, .044), (.018, .047), (0, .047)], (-.804, *GIRD[0]), (-1, 0, 0), 20)
    M.bolt((-.806, -.850, .980), (-1, 0, 0), .0195, .016, .003, washer=False)
    M.cyl((-.80, *GIRD[0]), (-.62, *GIRD[0]), .018, 10)
    # track tensioner: screw, fork round the idler, axle bearing
    M.cyl((-.700, -.520, .622), (-.700, -.780, .620), .0325, 20, ch=.004); M.cyl((-.700, -.78, .616), (-.700, -.99, .606), .0150, 14)
    M.lathe([(.020, 0), (.020, .05)], (-.700, -.852, .613), (0, 1, 0), 12)
    half = .098; pu = [(half, -1.415), (half, -1.30), (half, -1.20), (half, -1.11), (half * .985, -1.075)] + [(half * math.cos(t), -1.060 + .078 * math.sin(t)) for t in np.linspace(.15, math.pi / 2, 9)]
    pu = pu + [(-a, b) for a, b in pu[-2::-1]]; pz = lambda y: .588 + .026 * min(1, max(0, (y + 1.36) / .36))
    def strap(h0, h1, z0, z1, bev):
        n = len(pu); vs = []
        for i, (a, b) in enumerate(pu):
            p, q = pu[max(i - 1, 0)], pu[min(i + 1, n - 1)]; d = Vector((q[0] - p[0], q[1] - p[1])).normalized(); u = (d.y, -d.x)
            for h, z in ((h0, z0), (h1, z0), (h1, z1), (h0, z1)): vs.append((CX + a + u[0] * h, b + u[1] * h, pz(b) + z))
        fs = [(0, 1, 2, 3), tuple(4 * (n - 1) + k for k in (3, 2, 1, 0))]
        for i in range(n - 1): fs += [(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k) for k in range(4)]
        M.solid(vs, fs, CAMO, bev)
    strap(-.007, .007, -.030, .034, .002); strap(.006, .017, -.031, .002, .003)
    M.box((-.700, -.985, .606), (.060, .040, .050), CAMO, .008)
    for sg in (-1, 1):
        xx = -.805 if sg < 0 else -.600
        M.box((xx, YI - .005, .535), (.055, .120, .020), CAMO, .004)
        M.box((xx, YI, .560), (.040, .060, .060), CAMO, .006)
        for y in (YI + .078, YI - .062): M.cyl((xx, y, .520), (xx, y, .600 if y > YI else .555), .013, 10); M.bolt((xx, y, .600 if y > YI else .555), (0, 0, 1), .013, .012, .010, washer=False)
    M.lathe([(.040, 0), (.040, .055), (.036, .06), (.030, .06)], (-.772, YI, ZI), (-1, 0, 0), 18)
    M.lathe([(.026, 0), (.026, .016), (.022, .018), (.014, .018), (.014, .028), (0, .028)], (-.830, YI, ZI), (-1, 0, 0), 6)
    M.cyl((-.62, YI, ZI), (-.555, YI, ZI), .034, 14); M.bolt((-.556, YI, ZI), (1, 0, 0), .020, .016, .010)
    # roller bogies under the beam
    for a, b in ((-1.10, -.70), (-.66, -.28), (-.24, .14), (.18, .74)):
        for x in (-.788, -.617):
            o = [(a, .172), (a + .012, .148), (a + .045, .130), (b - .045, .130), (b - .012, .148), (b, .172), (b, .182), (a, .182)]
            M.prism(o, 'x', x - .005, x + .005, CAMO, .002)
            if x < -.7:
                for q in (.18, .5, .82): M.rivet((x - .005, a + (b - a) * q, .155), (-1, 0, 0), .010, .006, 6)
    M.M = Matrix()


def spring(M, p, H, R, r, turns, seg=11):
    n = int(turns * seg); p = V(p)
    M.tube([p + V(R * math.cos(math.tau * i / seg), R * math.sin(math.tau * i / seg), H * i / n) for i in range(n + 1)], r, 6)


# ---------------------------------------------------------------- running gear
NSHOE = 32
BOTTOM = [(-1.02, .084), (.62, .084), (.80, .092), (.96, .112), (1.12, .150)]
R_ROAD, R_TOP = .0946, .0615
ROAD_Y = [-1.03 + .212 * k for k in range(9)]


def track_path(n=3200):
    """Closed curve of the pins, (y,z), over the top to the front, down and back. Returns points at equal arc steps, length, wheel radii."""
    Ri, Rs = .413, .271
    for _ in range(25):
        top = [(y, z + R_TOP + .031) for y, z in reversed(GIRD)]
        pts = []
        # sprocket: from the bottom tangent round the back to the top tangent
        pts += arc((YS, ZS), Rs, -58, 97, 40)
        t = top[:]
        for (y0, z0), (y1, z1) in zip(t, t[1:]):
            pts += [(y0 + (y1 - y0) * k / 12, z0 + (z1 - z0) * k / 12 - .009 * math.sin(math.pi * k / 12)) for k in range(12)]
        pts.append(t[-1])
        pts += arc((YI, ZI), Ri, 83, 247 + 0, 60) if False else [(YI + Ri * math.cos(a), ZI + Ri * math.sin(a)) for a in np.linspace(math.radians(84), math.radians(246), 60)]
        pts += BOTTOM
        P = np.array(pts); P = np.vstack([P, P[:1]])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; s = np.linspace(0, d[-1], n, endpoint=False)
        Q = np.stack([np.interp(s, d, P[:, k]) for k in (0, 1)], 1)
        for _ in range(60): Q = (np.roll(Q, 1, 0) + 2 * Q + np.roll(Q, -1, 0)) / 4
        d = np.r_[0, np.cumsum(np.hypot(*(np.roll(Q, -1, 0) - Q).T))]; L = d[-1]; QQ = np.vstack([Q, Q[:1]])
        s = np.linspace(0, L, n, endpoint=False); Q = np.stack([np.interp(s, d, QQ[:, k]) for k in (0, 1)], 1)
        a = L / NSHOE
        Ri = NSHOE * a / (3 * math.tau); Rs = 7 * a / math.tau      # three idler turns per lap, seven sprocket teeth
    return Q, L, Ri, Rs


HOLES = (.066, .172)                       # lightening holes of the link plates, along the pitch


def shoe(M, var, pitch):
    """One shoe in its own frame: x across, y along the travel, z outwards from the pin."""
    p = pitch; H = .078
    K = .0710                              # radius of the hinge roll round the next pin
    roll = [(p + K * math.sin(math.radians(t)), K * math.cos(math.radians(t))) for t in (-14, 4, 24, 42)]
    prof = [(-.018, .072), (-.0165, .096), (-.010, .101), (-.003, .098), (.003, .087), (.014, H + .005), (.060, H + .007), (.110, H + .007), (.166, H + .006), (.179, H - .001), (.191, H - .009)] + roll
    inn = [(.016, H - .008), (.060, H - .005), (.110, H - .005), (.160, H - .006), (.176, H - .012), (.190, H - .021)] + [(p + (K - .008) * math.sin(math.radians(t)), (K - .008) * math.cos(math.radians(t))) for t in (-14, 4, 24, 42)]
    low = [(-.004, .066)] + inn
    n = len(prof)
    w = .170
    top = [(y, z) for y, z in prof]; bot = list(reversed(low))
    poly = top + bot
    wob = lambda s: 0
    M.prism(poly, 'x', -w, w, TRACK, .0022)
    for s in (-1, 1):
        # link plates
        x = s * .066
        rail = [(-.026, -.020), (-.014, -.032), (.255, -.032), (.266, -.020), (.262, .030), (.236, .058), (.190, .056), (.160, .076), (.02, .076), (-.018, .050)]
        rail = [(y * p / .2415, z) for y, z in rail]
        n = len(rail); sk = lambda y: x + .0075 * (y / p - .5)      # set askew, so that one end laps the next shoe's plate
        holes = [[(hy + .0155 * math.cos(k * math.pi / 4 + .39), .006 + .0155 * math.sin(k * math.pi / 4 + .39)) for k in range(8)] for hy in HOLES]
        loops = [rail] + holes; flat = [q for l in loops for q in l]; m = len(flat); walls = []; i0 = 0
        for l in loops: walls += [(i0 + i, i0 + (i + 1) % len(l), m + i0 + (i + 1) % len(l), m + i0 + i) for i in range(len(l))]; i0 += len(l)
        caps = [tuple(t) for t in tessellate_polygon([[Vector((y, z, 0)) for y, z in l] for l in loops])]
        M.solid([(sk(y) + h, y, z) for h in (-.006, .006) for y, z in flat], caps + [tuple(m + i for i in t) for t in caps] + walls, TRACK, 0)
        M.box((x, p * .5, -.029), (.024, p * .84, .007), TRACK, 0)
        # ribs to the outer edge of the shoe
        for y in (.118,):
            t = .0045
            vs = []
            for yy in (y - t, y + t): vs += [(s * .070, yy, -.022), (s * .080, yy, -.020), (s * .104, yy, .012), (s * .134, yy, .046), (s * .163, yy, .073), (s * .070, yy, .078)]
            M.solid(vs, [(0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)] + [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)], TRACK, 0)
        # pin end
        M.lathe([(.024, 0), (.024, .008), (.020, .012), (.0145, .012), (.0145, .024), (.012, .026), (0, .026)], (s * .074, 0, 0), (s, 0, 0), 8, TRACK)
        M.box((s * .092, .0, .0), (.007, .006, .044), TRACK, 0)
    M.cyl((-.062, 0, 0), (.062, 0, 0), .017, 8, TRACK)


def wheel_road(M):
    M.lathe([(0, -.060), (.03, -.060), (.03, -.045), (.075, -.040), (R_ROAD - .006, -.050), (R_ROAD, -.046), (R_ROAD, .046), (R_ROAD - .006, .050), (.075, .040), (.03, .045), (.03, .060), (0, .060)], (0, 0, 0), (1, 0, 0), 18, TRACK)


def wheel_top(M):
    M.lathe([(0, -.052), (.022, -.052), (.022, -.045), (R_TOP - .004, -.044), (R_TOP, -.040), (R_TOP, .040), (R_TOP - .004, .044), (.022, .045), (.022, .052), (0, .052)], (0, 0, 0), (1, 0, 0), 16, TRACK)


def wheel_idler(M):
    """Front wheel: riveted sheet disc outside (-x), six spokes and a back plate inside."""
    R = .383
    M.lathe([(R - .022, .055), (R - .004, .055), (R, .050), (R, -.050), (R - .003, -.055), (R - .020, -.056), (R - .024, -.052), (.20, -.0555), (.070, -.058), (.067, -.064), (.050, -.066), (.050, -.075), (0, -.075)][::-1], (0, 0, 0), (1, 0, 0), 48)
    M.lathe([(R - .022, .055), (R - .022, -.010), (.06, -.022)], (0, 0, 0), (1, 0, 0), 48)
    M.lathe([(.060, -.022), (.060, .070), (.054, .076), (0, .076)], (0, 0, 0), (1, 0, 0), 20)
    for k in range(6):
        t = math.tau * (k + .5) / 6; u = V(0, math.cos(t), math.sin(t)); w = V(0, -math.sin(t), math.cos(t))
        a, b = u * .05, u * (R - .02)
        M.solid([a + w * .030 + V(.058, 0, 0), a - w * .030 + V(.058, 0, 0), b - w * .042 + V(.050, 0, 0), b + w * .042 + V(.050, 0, 0),
                 a + w * .030 + V(.046, 0, 0), a - w * .030 + V(.046, 0, 0), b - w * .042 + V(.038, 0, 0), b + w * .042 + V(.038, 0, 0)],
                [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .002)
        M.solid([a + w * .006 + V(.046, 0, 0), a - w * .006 + V(.046, 0, 0), b - w * .006 + V(.038, 0, 0), b + w * .006 + V(.038, 0, 0),
                 a + w * .006 + V(-.02, 0, 0), a - w * .006 + V(-.02, 0, 0), b - w * .006 + V(-.01, 0, 0), b + w * .006 + V(-.01, 0, 0)],
                [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, 0)
    for k in range(18): t = math.tau * k / 18; M.rivet((-.0535, (R - .038) * math.cos(t), (R - .038) * math.sin(t)), (-1, 0, 0), .0075, .005, 6)
    for k in range(8): t = math.tau * k / 8 + .2; M.rivet((-.0575, .083 * math.cos(t), .083 * math.sin(t)), (-1, 0, 0), .0075, .006, 6)


def wheel_sprocket_sector(M, Rs):
    """One seventh of the drive sprocket; the seven sectors share one piece of texture."""
    a = math.tau / 7
    g = lambda r, t: (r * math.cos(t), r * math.sin(t))
    # toothed disc: a pocket for the pin at t=0, tooth halves on both sides
    o = [g(Rs - .030, -.0), g(Rs - .026, .07), g(Rs - .006, .125), g(Rs + .022, .17), g(Rs + .040, .25), g(Rs + .046, a / 2)]
    edge = [g(r, 0) for r in ()] + [(x, -y) for x, y in reversed(o)][:-1] + o
    poly = [g(.055, -a / 2)] + edge + [g(.055, a / 2)]
    n = len(poly)
    vs = [(x, u, v) for x in (-.050, -.030) for u, v in poly]
    fs = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))] + [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)]
    M.add(vs, fs, CAMO, flip=True)
    vs = [(x, u, v) for x in (.030, .050) for u, v in poly]
    M.add(vs, fs, CAMO, flip=True)
    # rib with a boss
    u = V(0, 1, 0)
    M.solid([(-.050, .05, -.007), (-.050, Rs - .05, -.004), (-.050, Rs - .05, .004), (-.050, .05, .007), (-.075, .05, -.007), (-.056, Rs - .05, -.004), (-.056, Rs - .05, .004), (-.075, .05, .007)],
            [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .0015)
    M.lathe([(.100, -.045), (.094, .045)], (0, 0, 0), (1, 0, 0), 4, CAMO, a0=-a / 2, a1=a / 2, up=(0, 1, 0))
    M.lathe([(.055, -.05), (.070, -.055), (.070, -.085), (.045, -.088)], (0, 0, 0), (-1, 0, 0), 4, CAMO, a0=-a / 2, a1=a / 2, up=(0, 1, 0))
