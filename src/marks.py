"""Single marks drawn one by one: rain runs, scratches, specks. They live on flat sheets (1 mm per pixel) laid against the sides,
the ends, the top and round the turret; the paint looks its texels up there. Seeded, so every build draws the same marks."""
import math
import numpy as np

PX = 1000.                                 # sheet pixels per metre
KINDS = ('run', 'soil', 'light', 'dark', 'lime')   # pale run, dark run, bright scratch, dark scratch, whitewash that ran down the wall


class Sheet:
    def __init__(s, u0, u1, v0, v1):
        s.u0, s.v0 = u0, v0; s.w, s.h = int((u1 - u0) * PX) + 2, int((v1 - v0) * PX) + 2; s.c = {k: np.zeros((s.h, s.w), np.float32) for k in KINDS}

    def stroke(s, kind, u, v, w, a):
        """Points along a line (metres), half width in pixels and strength per point."""
        c = s.c[kind]; x = (np.asarray(u) - s.u0) * PX; y = (np.asarray(v) - s.v0) * PX; w = np.broadcast_to(np.asarray(w, np.float32), x.shape); a = np.broadcast_to(np.asarray(a, np.float32), x.shape)
        R = int(math.ceil(float(w.max()) + 1)); o = np.arange(-R, R + 1); ox, oy = np.meshgrid(o, o); ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        jx = ix[:, None] + ox.ravel(); jy = iy[:, None] + oy.ravel(); d = np.hypot(jx + .5 - x[:, None], jy + .5 - y[:, None]); q = np.clip(w[:, None] - d + .5, 0, 1) * a[:, None]
        ok = (q > 0) & (jx >= 0) & (jx < s.w) & (jy >= 0) & (jy < s.h); np.maximum.at(c, (jy[ok], jx[ok]), q[ok])

    def look(s, kind, u, v):
        c = s.c[kind]; x = np.clip((u - s.u0) * PX - .5, 0, s.w - 2.001); y = np.clip((v - s.v0) * PX - .5, 0, s.h - 2.001); i, j = x.astype(np.int32), y.astype(np.int32); f, g = (x - i).astype(np.float32), (y - j).astype(np.float32)
        return (c[j, i] * (1 - f) + c[j, i + 1] * f) * (1 - g) + (c[j + 1, i] * (1 - f) + c[j + 1, i + 1] * f) * g


def run(s, rng, kind, u, v, L, w, a, wob=.004):
    """A drop that ran down from (u, v): wobbles, thins out, and sometimes ends in a bead."""
    n = max(4, int(L * PX * 1.4)); t = np.linspace(0, 1, n); k = max(3, int(L / .035) + 2); du = np.interp(t, np.linspace(0, 1, k), np.r_[0, np.cumsum(rng.normal(0, wob, k - 1)) * .45])
    broken = np.interp(t, np.linspace(0, 1, 3 * k), rng.uniform(.35, 1, 3 * k)); s.stroke(kind, u + du, v - L * t, w * (1 - .45 * t) * (.8 + .3 * broken), a * broken * (1 - .55 * t ** 2))


def lime(s, rng, u, v, L, w):
    """Whitewash from the ceiling: a solid crooked run that swells where it stopped, gaps where it has worn off."""
    n = max(6, int(L * PX * 1.4)); t = np.linspace(0, 1, n); k = max(4, int(L / .018) + 2); du = np.interp(t, np.linspace(0, 1, k), np.r_[0, np.cumsum(rng.normal(0, .0015, k - 1))])
    m = max(4, int(L / .012)); worn = np.clip(np.interp(t, np.linspace(0, 1, m), rng.uniform(-.35, 1, m)), 0, 1) ** .8 * rng.uniform(.45, 1); fat = np.interp(t, np.linspace(0, 1, m), rng.uniform(.6, 1.15, m)); bead = 1 + .7 * np.exp(-((t - 1) * L / .010) ** 2)
    s.stroke('lime', u + du, v - L * t, w * fat * bead * (1 - .25 * t), worn * (1 - .25 * t))


def scratch(s, rng, kind, u, v, ang, L, w, a):
    n = max(3, int(L * PX * 1.4)); t = np.linspace(0, 1, n); b = rng.normal(0, .10) * L; press = np.interp(t, np.linspace(0, 1, 7), rng.uniform(.25, 1, 7)); x, y = (t - .5) * L, 4 * b * t * (1 - t)
    s.stroke(kind, u + x * math.cos(ang) - y * math.sin(ang), v + x * math.sin(ang) + y * math.cos(ang), w * (.6 + .5 * press), a * press * np.minimum(1, 8 * np.minimum(t, 1 - t) + .2))


def draw(rivets, tur, zt):
    """All sheets of the tank. rivets: (x, y, z, nx, ny, nz, r)."""
    S = dict(R=Sheet(-1.95, 2.85, 0, 2.25), L=Sheet(-1.95, 2.85, 0, 2.25), F=Sheet(-.95, .95, 0, 2.25), B=Sheet(-.95, .95, 0, 2.25), T=Sheet(-.95, .95, -1.95, 2.85), C=Sheet(-1.5, 1.5, 1.4, 2.2)); rng = np.random.default_rng(1918)
    for x, y, z, nx, ny, nz, r in rivets:
        if abs(nz) > .75: continue
        rad = math.hypot(x - tur[0], y - tur[1])
        if z > 1.47 and rad < .56: k, u = 'C', math.atan2(x - tur[0], -(y - tur[1])) * .47
        elif abs(nx) > abs(ny): k, u = ('L' if nx > 0 else 'R'), y
        else: k, u = ('B' if ny > 0 else 'F'), x
        big = min(1, r / .0115)
        for _ in range(2):
            if rng.random() < .75: run(S[k], rng, 'soil', u + rng.normal(0, .3 * r), z - .5 * r, rng.uniform(.012, .055) * big, r * PX * rng.uniform(.25, .55), rng.uniform(.25, .7), .0015)
        if rng.random() < (.11 if k != 'C' else .05) * big: run(S[k], rng, 'run', u + rng.uniform(-.7, .7) * r, z - .6 * r, min(.36, rng.lognormal(-2.2, .6)), rng.uniform(.9, 1.7), rng.uniform(.35, .9))
        if rng.random() < .5: scratch(S[k], rng, 'light', u + rng.normal(0, .3 * r), z + rng.normal(0, .3 * r), rng.uniform(0, 3.14), rng.uniform(.5, 1.2) * r, .9, rng.uniform(.4, .9))
    for k, a, b, n in (('R', -.50, 1.85, 19), ('L', -.50, 1.85, 17), ('F', -.40, .40, 8), ('B', -.30, .30, 8)):       # from the edge of the deck down the walls
        for _ in range(n): run(S[k], rng, 'run', rng.uniform(a, b), zt - rng.exponential(.03) - (.0 if k in 'RL' else .1), min(.75, rng.lognormal(-1.7, .75)), rng.uniform(.8, 2.0), rng.uniform(.25, 1.0))
        for _ in range(2 * n): run(S[k], rng, 'soil', rng.uniform(a, b), zt - rng.exponential(.05), min(.8, rng.lognormal(-1.5, .7)), rng.uniform(1.5, 5), rng.uniform(.10, .4), .003)
    for _ in range(16): run(S['C'], rng, 'run', rng.uniform(-1.45, 1.45), rng.uniform(1.62, 1.86), min(.25, rng.lognormal(-2.4, .6)), rng.uniform(.8, 1.5), rng.uniform(.2, .6))
    for _ in range(40): run(S['C'], rng, 'soil', rng.uniform(-1.45, 1.45), rng.uniform(1.60, 1.95), min(.3, rng.lognormal(-2.2, .6)), rng.uniform(1.5, 6), rng.uniform(.08, .3), .003)
    # scratches come in drifts, mostly along the way the tank moves; a few are long
    for k, (u0, u1, v0, v1), n in (('R', (-1.6, 1.9, .2, 1.45), 420), ('L', (-1.6, 1.9, .2, 1.45), 420), ('F', (-.45, .45, .5, 1.4), 90), ('B', (-.45, .45, .4, 1.3), 110), ('T', (-.8, .8, -1.6, 2.7), 700), ('C', (-1.45, 1.45, 1.5, 1.95), 260)):
        for _ in range(n // 6):
            cu, cv, sp = rng.uniform(u0, u1), rng.uniform(v0, v1), rng.uniform(.02, .16); base = rng.normal(0, .35) if k != 'T' else rng.uniform(0, 3.14)
            for _ in range(rng.poisson(6)): scratch(S[k], rng, 'light' if rng.random() < .55 else 'dark', cu + rng.normal(0, sp), cv + rng.normal(0, sp * .6), base + rng.normal(0, .25), min(.22, rng.lognormal(-3.6, .7)), rng.uniform(.55, 1.15), rng.uniform(.25, .95))
    # whitewash, as on the photo of the right side: thick behind, thinner towards the turret, a few on the left
    w = np.random.default_rng(73523)
    for k, c, sp, n, z0, long in (('R', 1.62, .05, 6, zt, .62), ('R', 1.40, .035, 7, zt, .72), ('R', 1.10, .022, 4, zt, .66), ('R', .70, .02, 3, zt, .52), ('R', .53, .012, 2, zt, .40), ('L', 1.30, .06, 5, zt, .45), ('B', .05, .06, 3, zt - .1, .35)):
        for _ in range(n): lime(S[k], w, c + w.normal(0, sp), z0 - w.exponential(.012), long * w.uniform(.25, 1.25), w.uniform(.7, 2.3))
    for k in 'RLFBTC':                                                              # specks of old whitewash
        s = S[k]; n = int(s.w * s.h / PX ** 2 * 26); u, v = rng.uniform(s.u0, s.u0 + s.w / PX, n), rng.uniform(s.v0, s.v0 + s.h / PX, n)
        for a, b in zip(u, v): s.stroke('run', [a], [b], rng.uniform(.5, 1.6), rng.uniform(.3, 1))
    return S


def shoes(n=8):
    """Sheets for the treads of the track, one per painted shoe: scraped along the travel."""
    rng = np.random.default_rng(73); out = []
    for i in range(n):
        s = Sheet(-.18, .18, -.04, .26)
        for _ in range(26): scratch(s, rng, 'light' if rng.random() < .6 else 'dark', rng.uniform(-.17, .17), rng.uniform(0, .24), 1.57 + rng.normal(0, .5), min(.12, rng.lognormal(-3.5, .6)), rng.uniform(.5, 1.0), rng.uniform(.3, .9))
        out.append(s)
    return out
