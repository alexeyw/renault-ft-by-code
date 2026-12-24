"""Rear of the tank: radiator box, flap, crank, filler cap, lugs, and the tail.
Corners were triangulated from two photos (from above and from the right side); see FACTS.txt."""
import math
import numpy as np
from mathutils import Vector, Matrix
from geo import *

W, ZT = .461, 1.438


def deck_z(x, y=.6):
    """Top of the engine deck, sheet included."""
    a = abs(x); return float(np.interp(a, [0, .05, .09, .12, .17, .24], [1.5811, 1.5744, 1.5691, 1.5651, 1.5576, 1.5459])) - (y - .79) * float(np.interp(a, [0, .24], [.0151, .0059])) if a < .24 else ZT + .0045 + (.461 - a) / .221 * .105


def hatch(M):
    """Box over the radiator with its swivel cover, the long sloping flap, filler cap, lugs and the crank (corners triangulated from two photos)."""
    y0, y1, hw, ht, ze, zc = .806, 1.066, .185, .168, 1.612, 1.640
    # walls: open to the front, where the duct leaves
    for s in (1, -1):
        M.solid([(s * a, y, z) for y in (y0, y1) for a, z in ((hw, 1.52), (hw, ze), (hw - .007, ze), (hw - .007, 1.52))], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .0015)
        for y in (.862, 1.012): M.rivet((s * hw, y, 1.573), (s, 0, 0), .0125, .010)
    M.prism([(-hw + .004, 1.52), (-hw + .004, ze - .004), (0, zc - .006), (hw - .004, ze - .004), (hw - .004, 1.52)], 'y', .842, .852, DARK, 0)
    M.prism([(-hw + .004, 1.52), (-hw + .004, ze - .004), (0, zc - .006), (hw - .004, ze - .004), (hw - .004, 1.52)], 'y', y1 - .008, y1 - .002, CAMO, .001)
    # lid: a low gable with a round hole on the ridge
    hc, hr = V(0, .903, 0), .041; m = 28; T = lambda x, h=0: ze + (zc - ze) * (1 - min(1, abs(x) / ht)) + h
    ring = [(hc.x + hr * math.cos(math.tau * k / m), hc.y + hr * math.sin(math.tau * k / m)) for k in range(m)]
    def out(k):
        c, d = math.cos(math.tau * k / m), math.sin(math.tau * k / m); t = min((ht / abs(c)) if abs(c) > 1e-6 else 9, ((y1 - hc.y) if d > 0 else (hc.y - y0)) / abs(d) if abs(d) > 1e-6 else 9); return (hc.x + c * t, hc.y + d * t)
    o = [out(k) for k in range(m)]
    for cx, cy in ((ht, y1), (ht, y0), (-ht, y0), (-ht, y1)):                       # give the fan its four corners
        k = min(range(m), key=lambda k: (o[k][0] - cx) ** 2 + (o[k][1] - cy) ** 2); o[k] = (cx, cy)
    vs = [(x, y, T(x, h)) for h in (0, .007) for l in (o, ring) for x, y in l]; fs = []
    for k in range(m):
        j = (k + 1) % m; fs += [(k, j, m + j, m + k), (2 * m + k, 3 * m + k, 3 * m + j, 2 * m + j), (k, 2 * m + k, 2 * m + j, j), (m + k, m + j, 3 * m + j, 3 * m + k)]
    M.solid(vs, fs, CAMO, .0012, angle=50)
    M.lathe([(hr + .010, .0), (hr + .009, .004), (hr, .005), (hr - .001, -.05), (.026, -.052), (.024, -.052)], (hc.x, hc.y, T(0) + .004), (0, 0, 1), 28)
    M.lathe([(.040, -.060), (0, -.060)], (hc.x, hc.y, T(0)), (0, 0, 1), 20, BORE)
    # swivel cover, turned aside
    c = (.0, .793); r = .062; z = zc + .010
    P = [(c[0] + r * math.cos(t), c[1] - r * math.sin(t)) for t in np.linspace(math.radians(-8), math.radians(188), 18)] + [(-.058, .846), (-.030, .857), (-.018, .846), (.018, .846), (.030, .857), (.058, .846)]
    M.prism(P, 'z', z, z + .006, CAMO, .0012)
    for x in (-.044, .044): M.rivet((x, .846, z + .006), (0, 0, 1), .0095, .008)
    M.cyl((.046, .757, z), (.046, .757, z + .022), .006, 8)
    for x in (-.130, -.088, .088, .130):
        for y in (.838, 1.03): M.rivet((x, y, T(x, .006)), (math.copysign(.16, x), 0, 1), .0100, .008)
    for x in (-.125, .125):
        for y in (.955,): M.rivet((x, y, T(x, .006)), (math.copysign(.16, x), 0, 1), .0085, .007)
    # duct in front of the box: a slot in the deck with a sloping floor and a grille
    for xa, xb in ((-.096, 0), (0, .236)):                                   # follows the gable of the deck
        q = [(xa, .734), (xb, .734), (xb, .842), (xa, .842)]; M.solid([(x, y, deck_z(x, y) + .0035) for x, y in q] + [(x, y, deck_z(x, y) - .02) for x, y in q], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], BORE, 0)
        q = [(xa, .728), (xb, .728), (xb, .736), (xa, .736)]; M.solid([(x, y, deck_z(x, y) - .004) for x, y in q] + [(x, y, deck_z(x, y) + .009) for x, y in q], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .001)
    for k in range(9): M.box((.120 + .013 * k, .775, deck_z(.120 + .013 * k, .775) + .0055), (.0035, .074, .004), GUN, 0)
    M.solid([(x, y, z) for x in (.118, .176) for y, z in ((.806, 1.612), (.785, 1.604), (.764, 1.585), (.748, 1.560), (.748, 1.545), (.806, 1.545))], [(0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)] + [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)], CAMO, .002)
    M.box((-.128, .768, deck_z(.128) + .004), (.062, .074, .005), rot=Matrix.Rotation(-.165, 3, 'Y'))
    # hinge between the box and the flap
    for s in (1,):
        M.cyl((-.072, y1 + .006, zc + .009), (.072, y1 + .006, zc + .009), .0115, 12)
        for x in (-.024, .024): M.cyl((x - .001, y1 + .006, zc + .009), (x + .001, y1 + .006, zc + .009), .0122, 12, DARK)
        M.box((0, y1 - .030, zc + .008), (.150, .056, .005)); M.bar((0, y1 + .010, zc + .001), (0, y1 + .066, zc - .024), .005, .150)
        for x in (-.05, 0, .05): M.rivet((x, y1 - .036, zc + .010), (0, 0, 1), .0095, .008); M.rivet((x, y1 + .046, zc - .010), (0, .42, .9), .0095, .008)
    # --- long armoured flap sloping down to the stern, standing clear of the deck
    a, b = V(0, 1.070, 1.630), V(0, 1.757, 1.338); fn = V(0, .392, .920); w, dz = .173, .026
    for s in (1, -1):
        M.plate([a, a + V(w * s, 0, -dz), b + V(w * s, 0, -dz + .006), b], .008, n=fn)
        M.plate([a + V((w - .022) * s, .01, -dz), b + V((w - .022) * s, -.01, -dz), b + V((w - .022) * s, -.01, -.085), a + V((w - .022) * s, .01, -.12)], .005, DARK, n=(s, 0, 0))
        M.solid([b + q for q in (V(0, 0, 0), V(w * s, 0, -dz + .006), V(w * s, -.010, -.078), V(0, -.010, -.066))] + [b + V(0, -.007, 0) + q for q in (V(0, 0, 0), V(w * s, 0, -dz + .006), V(w * s, -.010, -.078), V(0, -.010, -.066))], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .001)
        M.rivet(b + V(.150 * s, -.020, .000), fn, .0095, .008)
    # crank that locks the flap: bracket on the flap, spindle in the deck, handle
    d = (b - a).normalized()
    for x in (-.013, .013):
        q = b - d * .10 + V(x, 0, .012); M.bar(q, b - d * .012 + V(x, 0, .012), .006, .018); M.tube([b - d * .02 + V(x, 0, .013), b + V(x, .012, .018), b + V(x, .030, .036), b + V(x, .062, .044)], .0065, 6)
        for t in (.092, .064, .036): M.rivet(b - d * t + V(x, 0, .014), fn, .0070, .006, 6)
    M.cyl((0, 1.788, 1.27), (0, 1.788, 1.425), .009, 10); M.cyl((0, 1.788, 1.384), (0, 1.788, 1.400), .024, 12)
    M.tube([(0, 1.788, 1.404), (0, 1.840, 1.408), (0, 1.868, 1.416), (0, 1.882, 1.440), (0, 1.886, 1.462)], .0062, 7); M.lathe([(0, -.012), (.009, -.008), (.012, 0), (.009, .008), (0, .012)], (0, 1.886, 1.470), (0, 0, 1), 10)
    M.box((-.055, 1.795, 1.284), (.070, .030, .006), rot=Matrix.Rotation(-.40, 3, 'X')); M.rivet((-.072, 1.795, 1.287), (0, .39, .92), .010, .009)
    M.tube([(.03 + .026 * math.cos(t), 1.752 + .030 * math.sin(t), 1.356 + .004 * math.sin(2 * t)) for t in [k * math.pi / 7 for k in range(14)]], .0028, 5, CHAIN, closed=True)
    # --- filler cap, lugs
    M.lathe([(.091, -.018), (.091, .001), (.088, .004), (0, .005)], (.006, .502, 1.588), (0, 0, 1), 32)
    for x, y in ((-.036, .604), (.040, .400)): M.box((x, y, deck_z(x, y) + .003), (.034, .040, .012), CAMO, .003); M.rivet((x, y, deck_z(x, y) + .008), (0, 0, 1), .0090, .008)
    M.tube([(.012, .572, 1.588), (.012, .572, 1.612)], .0045, 7)
    for x, y in ((-.045, .640), (.045, .640), (-.045, .388), (.050, .380)): M.rivet((x, y, deck_z(x, y) - .001), (math.copysign(.16, x), 0, 1), .0100, .008)
    for x, y in ((.275, .414), (.196, .424), (.250, .930), (.330, .932)):
        z = deck_z(x, y) - .005; M.box((x, y, z + .030), (.030, .006, .058), bevel=.002); M.box((x, y + .016, z + .005), (.030, .034, .007), bevel=.001); M.box((x, y - .0032, z + .040), (.014, .001, .016), DARK, 0); M.rivet((x, y + .020, z + .008), (0, 0, 1), .0080, .007)


# ---------------------------------------------------------------- tail
SKID = [(1.925, .432), (2.02, .464), (2.13, .522), (2.25, .592), (2.365, .666), (2.475, .740), (2.575, .818), (2.655, .898), (2.712, .978), (2.745, 1.046), (2.760, 1.108)]
def skid_z(y): return float(np.interp(y, [a for a, _ in SKID], [b for _, b in SKID]))


def tail(M, chain):
    n = len(SKID); nr = []
    hw = lambda y: .250 + .017 * min(1, max(0, (y - 1.925) / .8))
    for i in range(n):
        a, b = SKID[max(i - 1, 0)], SKID[min(i + 1, n - 1)]; d = Vector((b[0] - a[0], b[1] - a[1])).normalized(); nr.append((-d.y, d.x))
    at = lambda i, h: (SKID[i][0] + nr[i][0] * h, SKID[i][1] + nr[i][1] * h)
    def ribbon(xs, h0, h1, i0=0, i1=n, bevel=0.):
        """strip that follows the skid: xs = (left, right) as functions of the station"""
        vs = []; m = i1 - i0
        for i in range(i0, i1):
            for x, h in ((xs[0](SKID[i][0]), h0), (xs[1](SKID[i][0]), h0), (xs[1](SKID[i][0]), h1), (xs[0](SKID[i][0]), h1)): vs.append((x, *at(i, h)))
        fs = [(0, 1, 2, 3), tuple(4 * (m - 1) + k for k in (3, 2, 1, 0))]
        for i in range(m - 1): fs += [(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k) for k in range(4)]
        M.solid(vs, fs, CAMO, bevel)
    ribbon((lambda y: -hw(y), lambda y: hw(y)), 0, .007)
    RX = lambda y: .188 + .012 * min(1, max(0, (y - 1.925) / .8))
    for s in (1, -1):
        # angle iron along each side: foot outwards, web up
        ribbon((lambda y: s * RX(y), lambda y: s * (RX(y) + .034)), .007, .0125, 0, n - 1, .001)
        ribbon((lambda y: s * RX(y), lambda y: s * (RX(y) + .006)), .007, .054, 0, n - 1, .001)
        for i in range(n - 2):
            for t in (.2, .7):
                q = lambda h: [at(i, h)[k] + (at(i + 1, h)[k] - at(i, h)[k]) * t for k in (0, 1)]
                y, z = q(.0125); M.rivet((s * (RX(y) + .022), y, z), (0, *nr[i]), .0068, .0055, 6)
                y, z = q(.034); M.rivet((s * (RX(y) + .006), y, z), (s, 0, 0), .0060, .0045, 6)
        # frame: one plate with the strut, its gusset and the brace down to the skid; flanges turned inwards
        X = lambda y, z: s * (.176 - .040 * (y - 1.949) - .068 * max(0, 1.10 - z))
        poly = [(1.952, 1.172), (2.608, .963), (2.602, .904), (2.560, .915), (2.215, 1.024), (2.190, 1.008), (2.133, .940), (2.128, .915), (2.198, .800), (2.215, .778), (2.364, .728), (2.364, .700), (2.262, .640), (2.236, .640), (1.966, 1.102)]
        m = len(poly); vs = [(X(y, z) - s * h, y, z) for h in (0, .007) for y, z in poly]; M.solid(vs, [tuple(range(m)), tuple(range(m, 2 * m))] + [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], CAMO, .0010)
        def flange(p, q, inn, thick=.006, w=.045):
            a, b = V(X(*p), *p), V(X(*q), *q); u = V(-s, 0, 0); k = V(0, *inn) * thick
            M.solid([a, b, b + u * w, a + u * w, a + k, b + k, b + u * w + k, a + u * w + k], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .001)
        flange((2.020, 1.1507), (2.608, .9633), (.30, .95)); flange((1.966, 1.102), (2.236, .642), (-.86, -.51))
        for y, z in ((2.00, 1.130), (2.06, 1.108), (2.13, 1.082), (2.21, 1.054), (2.52, .955), (2.575, .935), (2.075, 1.03), (2.050, .985), (2.105, .960), (2.090, .915), (2.215, .748), (2.250, .700), (2.310, .722)): M.rivet((X(y, z), y, z), (s, 0, 0), .0078, .0062, 6)
        # web at the end of the strut, down to the skid
        vs = [(s * a, y, z) for h in (0, .006) for a, y, z in ((.150 - h, 2.598, .945), (.146 - h, 2.480, .975), (.146 - h, 2.385, .690), (.150 - h, 2.560, .800))]; M.solid(vs, [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], CAMO, .001)
        # joint with the hull
        M.box((s * .176, 1.930, 1.186), (.030, .050, .030), CAMO, .004); M.cyl((s * .150, 1.948, 1.180), (s * .200, 1.948, 1.180), .0125, 12); M.bolt((s * .200, 1.948, 1.180), (s, 0, 0), .013, .010, .006, washer=False)
        M.box((s * .120, 1.862, .470), (.10, .10, .030), CAMO, .004); M.cyl((s * .206, 1.905, .487), (s * .262, 1.905, .487), .012, 10)
    # crossed brace on top of the struts
    pl = lambda x, y, h=0: V(x, y, 1.172 - (y - 1.952) * .3186 + .0065 + h)
    for (xa, ya), (xb, yb), h in (((.136, 2.578), (-.128, 2.040), 0), ((-.136, 2.578), (.128, 2.040), .0065)):
        a, b = pl(xa, ya, h), pl(xb, yb, h); M.solid(*strip(a, b, .041, .006), CAMO, .001)
        for t in (.04, .96): M.rivet(a.lerp(b, t) + V(0, .0, .003), (0, .30, .95), .0085, .007)
    M.rivet(pl(0, 2.309, .0095), (0, .30, .95), .0085, .007)
    # stiffener across the scoop
    M.bar((-.200, 2.250, .628), (.200, 2.250, .628), .045, .006)
    # tow chain: from the near strut down to the hull; the spare end lies across the scoop
    chain(M, [(-.205, 2.545, 1.000), (-.245, 2.560, 1.035), (-.292, 2.562, 1.030), (-.318, 2.556, .965), (-.330, 2.545, .880), (-.335, 2.534, .790), (-.34, 2.50, .650), (-.35, 2.437, .525), (-.36, 2.372, .405), (-.365, 2.301, .296),
              (-.37, 2.192, .215), (-.375, 2.064, .163), (-.375, 1.957, .166), (-.37, 1.857, .225), (-.355, 1.785, .305), (-.31, 1.735, .40), (-.26, 1.72, .47)], .080, .058, .0096)
    chain(M, [(-.215, 2.545, .985), (-.200, 2.630, .972), (-.150, 2.655, .955), (-.080, 2.660, .945), (.000, 2.650, .940), (.080, 2.648, .950), (.150, 2.640, .985), (.176, 2.590, 1.004), (.184, 2.520, 1.010), (.176, 2.470, .985), (.160, 2.450, .900), (.120, 2.460, .800), (.060, 2.470, .770), (-.020, 2.440, .745), (-.080, 2.390, .712)], .080, .058, .0096)
    chain(M, [(.20, 1.93, 1.14), (.205, 1.955, 1.05), (.20, 1.965, .96), (.195, 1.96, .88)], .035, .020, .0032)


def strip(a, b, w, t):
    """flat strip from a to b lying on the plane of the struts"""
    d = (b - a).normalized(); n = V(0, .3036, .9528); s = d.cross(n).normalized() * w / 2; k = n * t / 2
    return [a + s + k, a - s + k, a - s - k, a + s - k, b + s + k, b - s + k, b - s - k, b + s - k], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
