"""Roof of the turret, cupola and rear door. The roof is not a body of revolution: it runs straight from the shoulder of the drum
to the ring of the cupola, which stands behind and to the left of the turret's axis (fitted on five photos)."""
import math
import numpy as np
from mathutils import Vector, Matrix
from geo import *

RING_Z, RING_R, SEAM = 1.958, .250, 1.843                 # plane of the cupola ring, its radius, height of the seam on the drum
WALL = lambda z: float(np.interp(z, [1.502, 1.567, 1.702, 1.837, 1.96], [.505, .491, .462, .434, .408]))     # radius of the conical drum


def section(t, tur, cup, n=11):
    """Points of the roof in the direction t (radians, from the turret's axis), from the seam to the ring."""
    u = np.array([math.cos(t), math.sin(t)]); c = np.array([cup[0] - tur[0], cup[1] - tur[1]])
    b = float(u @ c); far = b + math.sqrt(max(RING_R ** 2 - float(c @ c) + b * b, 1e-9))           # the ring seen from the axis
    zk = max(SEAM + .010, RING_Z - .345 * (WALL(1.88) - far)); zk = min(zk, RING_Z - .010); rk = WALL(zk)
    A, K, B = np.array([WALL(SEAM), SEAM]), np.array([rk, zk]), np.array([far, RING_Z])
    r0 = min(.030, .8 * np.linalg.norm(K - A)); r1 = min(.045, .55 * np.linalg.norm(B - K)); p = K + (A - K) / np.linalg.norm(A - K) * r0; q = K + (B - K) / np.linalg.norm(B - K) * r1
    pts = [A] + [(1 - s) ** 2 * p + 2 * s * (1 - s) * K + s * s * q for s in np.linspace(0, 1, 6)] + [q + (B - q) * s for s in np.linspace(0, 1, n - 6)[1:]]
    return [(tur[0] + u[0] * r, tur[1] + u[1] * r, z) for r, z in pts]


def on_roof(p, tur, cup):
    """Move a rivet that was measured above the seam onto the roof; returns point and normal."""
    t = math.atan2(p[1] - tur[1], p[0] - tur[0]); S = section(t, tur, cup, 26); k = min(range(1, len(S) - 1), key=lambda i: abs(S[i][2] - p[2]))
    a, b = V(S[k - 1]), V(S[k + 1]); d = (b - a).normalized(); n = V(-math.sin(t), math.cos(t), 0).cross(d); n = n if n.z > 0 or n.dot(V(math.cos(t), math.sin(t), 0)) > 0 else -n
    return S[k], n.normalized()


def roof(M, tur, cup, seg=72):
    rows = [section(math.tau * k / seg + math.pi / 2, tur, cup) for k in range(seg)]; m = len(rows[0]); vs = [p for r in rows for p in r]
    fs = [(k * m + i, ((k + 1) % seg) * m + i, ((k + 1) % seg) * m + i + 1, k * m + i + 1) for k in range(seg) for i in range(m - 1)]
    vs.append((cup[0], cup[1], RING_Z)); fs += [(k * m + m - 1, ((k + 1) % seg) * m + m - 1, len(vs) - 1) for k in range(seg)]; M.add(vs, fs)


def cupola(M, cup, boxat):
    c = V(cup[0], cup[1], RING_Z)
    M.lathe([(.243, -.004), (.243, .0055), (.240, .0075), (.200, .0085), (.196, .0100), (.194, .014), (.194, .110)], c, (0, 0, 1), 56)
    M.lathe([(.201, .120), (.2290, .0795), (.2340, .0765), (.2390, .0765), (.2412, .0790), (.2405, .0865), (.2375, .1060), (.2320, .1280), (.2225, .1485), (.2055, .1680), (.1800, .1830), (.1400, .1965), (.0900, .2065), (.0400, .2115), (0, .2125)], c, (0, 0, 1), 64)
    for k in range(16): t = k * math.tau / 16 + .1; M.rivet(c + V(.221 * math.cos(t), .221 * math.sin(t), .008), (0, 0, 1), .0082, .007)
    for k in range(10): t = k * math.tau / 10 + .34; M.rivet(c + V(.194 * math.cos(t), .194 * math.sin(t), .024), (math.cos(t), math.sin(t), 0), .0085, .008)
    for k in range(4):   # sight slits: a raised frame at the foot of the neck
        t = math.radians(170 + 90 * k); n = V(math.cos(t), math.sin(t), 0); R = frame(n); o = c + n * .1955 + V(0, 0, .028)
        for dz, h in ((.0105, .0035), (-.0105, .0035)): M.solid(*boxat(o + V(0, 0, dz) - n * .0012, R, (.078, h, .006)), CAMO, .001)
        for q in (-1, 1): M.solid(*boxat(o + V(-n.y, n.x, 0) * q * .0372, R, (.0035, .0245, .006)), CAMO, .001)
        M.solid(*boxat(o + n * -.0010 + V(0, 0, -.001), R, (.060, .0055, .0014)), BORE, 0)
    # top of the dome: a slot between two screws and two studs
    T = lambda x, y: V(c.x + x, c.y + y, c.z + float(np.interp(math.hypot(x, y), [0, .04, .09, .14, .18, .208, .227], [.2125, .2115, .2065, .1965, .183, .167, .145])))
    M.box(T(0, 0) + V(0, 0, .0008), (.042, .010, .0022), BORE, 0, Matrix.Rotation(math.radians(-14.5), 3, 'Z'))      # across the tank (two photos)
    for x, y in ((.033, -.0085), (-.033, .0085), (.030, -.144), (-.091, -.119)): M.rivet(T(x, y), (x * 1.2, y * 1.2, 1), .0075, .0085)
    for t in (1.75, 5.0): M.rivet(c + V(.2375 * math.cos(t), .2375 * math.sin(t), .106), (math.cos(t), math.sin(t), .1), .0080, .010)


def door(M, tur, boxat):
    """Thick curved door at the rear, a little to the left, hung on two knuckles on its right edge."""
    R = WALL; a0, a1, z0, z1, rc, hh = math.radians(42), math.radians(102), 1.512, 1.922, .055, .020; na = 14
    zs = [z0, z0 + .006, z0 + .018, z0 + .036, z0 + rc, 1.65, 1.72, 1.79, z1 - rc, z1 - .036, z1 - .018, z1 - .006, z1]; vs, fs = [], []; m, nz = na + 1, len(zs); G = m * nz
    def inset(z): d = min(z - z0, z1 - z); return 0 if d >= rc else (rc - math.sqrt(max(0, rc * rc - (rc - d) ** 2))) / .46
    for h in (.001, hh):
        for z in zs:
            q = inset(z); b0, b1 = a0 + q, a1 - q
            for k in range(m): t = b0 + (b1 - b0) * k / na; vs.append((tur[0] + (R(z) + h) * math.cos(t), tur[1] + (R(z) + h) * math.sin(t), z))
    for i in range(nz - 1):
        for k in range(na): q = i * m + k; fs += [(q, q + 1, q + m + 1, q + m), (G + q, G + q + m, G + q + m + 1, G + q + 1)]
        q = i * m; fs += [(q, q + m, G + q + m, G + q)]; q += na; fs += [(q, G + q, G + q + m, q + m)]
    for k in range(na): fs += [(k, G + k, G + k + 1, k + 1)]; q = (nz - 1) * m + k; fs += [(q, q + 1, G + q + 1, G + q)]
    M.solid(vs, fs, CAMO, .0025, angle=42)
    P = lambda t, z, h: V(tur[0] + (R(z) + h) * math.cos(t), tur[1] + (R(z) + h) * math.sin(t), z)
    for z in (1.622, 1.834):
        t = a1 + .040; M.cyl(P(t, z - .044, .016), P(t, z + .044, .016), .0165, 14)
        for dz in (-.017, .017): M.cyl(P(t, z + dz - .0012, .016), P(t, z + dz + .0012, .016), .0172, 14, DARK)
        for dz, sg in ((.030, -1), (-.030, -1)):                         # bands that hold the knuckles on the door
            q = t + sg * .085; n = V(math.cos(q), math.sin(q), 0); M.solid(*boxat(P(q, z + dz, (hh if sg < 0 else 0) + .004), frame(n), (.066, .024, .007)), CAMO, .0015)
    t = a1 + .105; M.cyl(P(t, 1.652, .004), P(t, 1.758, .004), .0070, 8)
    q = math.radians(55); n = V(math.cos(q), math.sin(q), 0); u = V(-n.y, n.x, 0)
    M.lathe([(.026, 0), (.024, .010), (.012, .013), (0, .013)], P(q, 1.70, hh), n, 14); M.tube([P(q, 1.70, hh + .010), P(q, 1.70, hh + .026) + u * .02, P(q, 1.695, hh + .028) + u * .10], .0075, 8)
    for a in (50, 60, 72, 84, 94):
        for z in (1.545, 1.890): q = math.radians(a); M.rivet(P(q, z, hh), (math.cos(q), math.sin(q), 0), .0100, .009)
