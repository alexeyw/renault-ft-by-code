"""The three clips: idle, drive, fire. Times are frames at 30 fps; every clip keys every moving part."""
import bpy, math
import numpy as np
from mathutils import Vector, Quaternion


def curves(ob, clip, chans, nframes):
    """chans: {(data_path, index): [(frame, value), ...]}. One action per object and clip, laid on an NLA track with the clip's name."""
    act = bpy.data.actions.new('%s_%s' % (ob.name, clip)); slot = act.slots.new('OBJECT', ob.name)
    strip = act.layers.new('base').strips.new(type='KEYFRAME'); bag = strip.channelbag(slot, ensure=True)
    for (path, idx), keys in chans.items():
        fc = bag.fcurves.new(path, index=idx); fc.keyframe_points.add(len(keys))
        fc.keyframe_points.foreach_set('co', np.array(keys, dtype=np.float32).ravel())
        fc.keyframe_points.foreach_set('interpolation', [1] * len(keys)); fc.update()
    ad = ob.animation_data or ob.animation_data_create()
    tr = ad.nla_tracks.new(); tr.name = clip; st = tr.strips.new(clip, 0, act); st.action_slot = slot; st.action_frame_start = 0; st.action_frame_end = nframes; st.frame_start = 0; st.frame_end = nframes
    st.extrapolation = 'NOTHING'; tr.mute = clip != 'idle'


def smoothstep(a, b, x): t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)


def make(OB, RIG, C):
    D = lambda a: math.radians(a)
    base = {k: OB[k].location.copy() for k in ('hull', 'turret', 'gun', 'barrel')}
    def put(clip, n, f):
        """f(frame) -> dict of offsets: hull (dy, dz, pitch, roll), turret yaw, gun elevation, barrel recoil, flash size."""
        ch = {k: {} for k in ('hull', 'turret', 'gun', 'barrel', 'flash')}
        def add(k, path, i, fr, v): ch[k].setdefault((path, i), []).append((fr, v))
        for fr in range(n + 1):
            o = f(fr); h = o.get('hull', (0, 0, 0, 0))
            for i, v in enumerate((0, h[0], h[1])): add('hull', 'location', i, fr, base['hull'][i] + v)
            for k, eul in (('hull', (h[2], h[3], 0)), ('turret', (0, 0, o.get('yaw', 0))), ('gun', (o.get('elev', 0), 0, 0))):
                for i, v in enumerate(eul): add(k, 'rotation_euler', i, fr, v)
            add('barrel', 'location', 1, fr, base['barrel'][1] + o.get('recoil', 0))
            for i in range(3): add('flash', 'scale', i, fr, max(.001, o.get('flash', 0) * (1, 1, 1)[i]))
        for k, c in ch.items(): curves(OB[k], clip, c, n)

    # engine tremble: whole numbers of waves per clip, so that it loops
    def shake(fr, n, amp, waves):
        t = fr / n * math.tau
        return (0, amp * .0006 * math.sin(waves * t) + amp * .0004 * math.sin((waves + 7) * t + 1), D(.045) * amp * math.sin((waves - 3) * t + .5), D(.07) * amp * math.sin(waves * t + 2) + D(.03) * amp * math.sin(3 * t))

    N = 60
    put('idle', N, lambda fr: dict(hull=shake(fr, N, 1.0, 17)))

    N = C['drive']
    def drive(fr):
        t = fr / N * math.tau; s = shake(fr, N, 1.2, 37)
        return dict(hull=(0, s[1] + .003 * math.sin(3 * t), s[2] + D(.35) * math.sin(2 * t) + D(.18) * math.sin(5 * t + 1), s[3] + D(.25) * math.sin(3 * t + .6)), yaw=D(.35) * math.sin(2 * t + 1), elev=D(.25) * math.sin(3 * t))
    put('drive', N, drive)

    # fire: 0.3-1.7 s turret to the left, 1.8-2.2 s the gun is laid, 2.5 s shot, 3.6-5.0 s back
    N, SHOT, YAW, ELEV, REC = 156, 75, D(50), D(-4), .13
    def fire(fr):
        yaw = YAW * (smoothstep(9, 51, fr) - smoothstep(108, 150, fr)); elev = ELEV * (smoothstep(52, 66, fr) - smoothstep(96, 110, fr))
        k = fr - SHOT; rec = 0 if k < 0 else REC * (1 if k in (1, 2) else .62 if k == 0 else (1 - smoothstep(2, 22, k)))
        rock = 0 if k < 0 else math.exp(-k / 9) * math.sin(k * .62 + .55)
        flash = {0: 1.0, 1: .8, 2: .35}.get(k, 0); s = shake(fr, N, .8, 44)
        # the shot pushes the hull away from the muzzle: pitch and roll by where the gun looks
        return dict(hull=(0, s[1], s[2] - D(1.1) * rock * math.cos(yaw), s[3] - D(1.2) * rock * math.sin(yaw)), yaw=yaw, elev=elev, recoil=rec, flash=flash)
    put('fire', N, fire)

    # running gear
    for side, (rig, rest) in RIG.items():
        for pb in rig.pose.bones: pb.rotation_mode = 'QUATERNION'
        for clip, n, moving in (('idle', 60, False), ('drive', C['drive'], True), ('fire', 156, False)):
            ch = {}
            for nm, R in rest.items():
                inv = R.inverted(); last = Quaternion((1, 0, 0, 0)); L, Q = [[], [], []], [[], [], [], []]
                for fr in (range(n + 1) if moving else (0, n)):
                    if moving:
                        u = fr / n; m = C['shoe'](int(nm[5:]) - 1, u) if nm.startswith('shoe') else C['wheel'](nm, u)
                        if side == 'L': m = C['S'] @ m @ C['S']
                        b = inv @ m; l, q = b.to_translation(), b.to_quaternion()
                        if q.dot(last) < 0: q = -q
                        last = q
                    else: l, q = Vector(), last
                    for i in range(3): L[i].append((fr, l[i]))
                    for i in range(4): Q[i].append((fr, q[i]))
                for i in range(3): ch[('pose.bones["%s"].location' % nm, i)] = L[i]
                for i in range(4): ch[('pose.bones["%s"].rotation_quaternion' % nm, i)] = Q[i]
            curves(rig, clip, ch, n)
