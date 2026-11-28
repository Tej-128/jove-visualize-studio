"""Fly climbing assay family: behaviour templates for the 3D engine (negative geotaxis, single tube and the
countercurrent apparatus).

Each template builds its props and animation in the shared world (world.py), sets the camera and returns
dict(frames=design length, meta=per-frame facts for the overlays). Choreography is authored at a fixed design length
(DESIGN, which includes 6-frame handles at both ends); the engine time-scales it to the narration. Fly behaviour is
simulated deterministically, so consecutive shots continue exactly where the previous one ended.

Template parameters come from the scene plan (p); `st` is the continuity state of the family at this step (fly count,
taps, mark height, trials), carried forward from earlier steps by plan.validate.
"""
import math
import random

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

import world as W

FPS = W.FPS
DESIGN = dict(sort_specimens=257, mark_container=240, transfer_specimens=207, tap_down=204, climb=160, record_climb=221,
              countercurrent_transfer=210, repeat_trials=253, count_score=228)
NEXT_START = dict(tap_down=193, climb=149)   # frame of a shot at which the next shot's frame 1 happens (dissolve overlap)
CLIMB_FRAMES = 149 - 1 + 221                 # one climb simulation covers the climb and record shots
TAPS = ((24, 40, 47), (53, 64, 70), (76, 86, 92), (99, 109, 115))   # (lift starts, top reached, contact) per tap
RIN = W.TUBE_R - W.TUBE_WALL
LIFT = 0.00062 * W.FLY_SCALE          # fly centre height above the surface it stands on
FLOOR = 0.0015 + LIFT                 # fly centre height on a tube's base
TOP = 0.172                           # highest a fly can climb in a plugged climbing tube
GRIP = {'grip': Vector((0.088, 0.0, -0.030))}             # centre of the closed fist in the hand's frame
SIDE_GRIP = Matrix(((-1, 0, 0), (0, 0, 1), (0, 1, 0)))    # hand from the right, thumb up, fingers round the front


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def wall_point(theta, z, rin=RIN):
    n = Vector((math.cos(theta), math.sin(theta), 0.0))
    return n * (rin - LIFT) + Vector((0.0, 0.0, z))


def wall_rot(theta, phi, down=False):
    """Fly on the inner wall, back toward the tube axis, head tilted phi from straight up (or down)."""
    n = Vector((math.cos(theta), math.sin(theta), 0.0))
    tangent = Vector((-math.sin(theta), math.cos(theta), 0.0))
    forward = Vector((0, 0, -1 if down else 1)) * math.cos(phi) + tangent * math.sin(phi)
    return W.fly_pose(None, forward, -n)


def floor_rot(psi, upside=False, tilt=None):
    up = Vector(tilt) if tilt else Vector((0, 0, -1 if upside else 1))
    return W.fly_pose(None, (math.cos(psi), math.sin(psi), 0.0), up)


def key_object(obj, frame, loc=None, rot=None, scale=None):
    if loc is not None:
        obj.location = loc
        obj.keyframe_insert('location', frame=frame)
    if rot is not None:
        obj.rotation_quaternion = rot
        obj.keyframe_insert('rotation_quaternion', frame=frame)
    if scale is not None:
        obj.scale = scale
        obj.keyframe_insert('scale', frame=frame)


def animate(obj, track, first=1):
    """track: list of (location, quaternion) per frame. Keeps quaternions on one hemisphere for smooth slerps."""
    prev = None
    for i, (loc, rot) in enumerate(track):
        if prev is not None and prev.dot(rot) < 0:
            rot = -rot
        key_object(obj, first + i, loc, rot)
        prev = rot


def camera_move(start, end, frames, lens=50.0, fstop=5.6, focus=None):
    """Smooth push between two (camera location, aim point) pairs over the whole shot."""
    cam, aim = W.camera(lens=lens, fstop=fstop, focus=focus)
    for frame, (loc, target) in ((1, start), (frames, end)):
        key_object(cam, frame, loc)
        key_object(aim, frame, target)
    return cam


def camera_keys(keys, lens=50.0, fstop=5.6, focus='aim'):
    """Keyframe the camera through {frame: (location, aim)}. focus='aim' keeps the aim point sharp."""
    cam, aim = W.camera(lens=lens, fstop=fstop)
    cam.data.dof.focus_object = aim if focus == 'aim' else focus
    for f, (loc, target) in sorted(keys.items()):
        key_object(cam, f, Vector(loc))
        key_object(aim, f, Vector(target))
    return cam, aim


def orbit(center, r0, r1, height, a0, a1, frames, every=8):
    """Camera keys circling `center` from angle a0 to a1 (degrees; -90 is straight in front) while the radius eases
    from r0 to r1 and the camera stays `height` above the centre."""
    c, keys = Vector(center), {}
    for f in sorted(set(list(range(1, frames + 1, every)) + [frames])):
        t = smooth((f - 1) / (frames - 1))
        a, r = math.radians(a0 + (a1 - a0) * t), r0 + (r1 - r0) * t
        keys[f] = (c + Vector((r * math.cos(a), r * math.sin(a), height)), c.copy())
    return keys


def focus_on(parent, location):
    f = W.link(bpy.data.objects.new('focus', None), parent)
    f.location = location
    return f


def backdrop(mats):
    """A rack of the series of climbing tubes behind the action, softly out of focus."""
    W.tube_rack('rack', mats, 7, location=(-0.19, 0.22, 0.0))


def hand_on(hand, frame_points):
    """Keyframe a hand root (rotation fixed) so its fist centre follows world points: {frame: point}."""
    r = hand.rotation_quaternion
    for f, p in frame_points.items():
        key_object(hand, f, Vector(p) - r @ GRIP['grip'])


def screen_track(points, frames):
    """Normalised screen positions (x right, y up) of world points for every frame, for overlay labels."""
    sc = bpy.context.scene
    out = []
    for f in range(1, frames + 1):
        sc.frame_set(f)
        out.append([[round(c, 4) for c in world_to_camera_view(sc, sc.camera, p() if callable(p) else p)[:2]] for p in points])
    return out


# ---------------------------------------------------------------- fly behaviour

def wander(rnd, p0, yaw0, frames, radius, still=False, speed=0.006):
    """Slow random walk on a tube floor (or lying still with small twitches)."""
    p, yaw, track = Vector(p0), yaw0, []
    phase = rnd.uniform(0, 6.28)
    for f in range(frames):
        if not still and (f // 20) % 3 != 2:
            yaw += 0.06 * math.sin(f / 7 + phase)
            step = Vector((math.cos(yaw), math.sin(yaw), 0)) * (speed / FPS)
            q = p + step
            if q.xy.length > radius:
                yaw += math.pi * 0.7
            else:
                p = q
        twitch = 0.08 * math.sin(f / 3 + phase) if still else 0.0
        track.append((p.copy(), floor_rot(yaw + twitch)))
    return track


def sim_tap(n=20, taps=3, seed=4):
    """Tap-down shot: flies scattered on the walls; gentle taps knock them all to the base. Returns per-fly tracks in
    tube coordinates (design frames of tap_down) and each fly's resting state at the frame the climb shot starts from."""
    rnd = random.Random(seed)
    frames = DESIGN['tap_down']
    taps = tuple(t[2] for t in TAPS[:taps])
    tracks, finals = [], []
    for i in range(n):
        theta, z0 = rnd.uniform(0, 2 * math.pi), rnd.uniform(0.03, 0.165)
        phi, v = rnd.uniform(-0.5, 0.5), rnd.uniform(0.002, 0.006)
        falls_at = rnd.choices(range(len(taps)), weights=(55, 30, 15, 8)[:len(taps)])[0]
        start = taps[falls_at] + rnd.randint(0, 2)
        slips = [rnd.uniform(0.002, 0.008) for _ in taps]
        land_r, land_a = math.sqrt(rnd.random()) * (RIN - 0.0035), rnd.uniform(0, 2 * math.pi)
        psi, upside = rnd.uniform(0, 2 * math.pi), rnd.random() < 0.3
        tumble = Quaternion(Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized(), rnd.uniform(2, 4))
        rights_at, wiggle = rnd.randint(16, 34), rnd.uniform(0, 6.28)

        def wall_z(f):
            z = z0 + v * (f - 1) / FPS
            for k, t in enumerate(taps[:falls_at]):
                z -= slips[k] * smooth((f - t) / 2.0)
            return min(TOP, z)

        p_start = wall_point(theta, wall_z(start))
        p_land = Vector((land_r * math.cos(land_a), land_r * math.sin(land_a), FLOOR))
        fall = int(min(13, max(5, round(FPS * math.sqrt(2 * max(0.0, p_start.z - FLOOR) / 3.0)))))
        land = start + fall
        r_wall, r_land = wall_rot(theta, phi), floor_rot(psi, upside)
        track = []
        for f in range(1, frames + 1):
            if f < start:
                track.append((wall_point(theta, wall_z(f)), wall_rot(theta, phi + 0.15 * math.sin(f / 9 + wiggle))))
            elif f < land:
                t = (f - start) / fall
                xy = p_start.lerp(p_land, smooth(t))
                loc = Vector((xy.x, xy.y, p_start.z - (p_start.z - FLOOR) * t * t))
                rot = r_wall.slerp(tumble, min(1, 2 * t)) if t < 0.5 else tumble.slerp(r_land, 2 * t - 1)
                track.append((loc, rot))
            else:
                k = f - land
                bounce = 0.0012 * abs(math.sin(math.pi * k / 3)) * 0.5 ** k if k < 6 else 0.0
                yaw = psi + (0.25 * math.sin((f - land) / 11 + wiggle) if f > 140 else 0.0)
                upright = smooth((f - land - rights_at) / 8.0) if upside else 1.0
                rot = floor_rot(yaw, True).slerp(floor_rot(yaw, False), upright) if upside else floor_rot(yaw)
                track.append((p_land + Vector((0, 0, bounce)), rot))
        tracks.append(track)
        f = NEXT_START['tap_down']
        finals.append(dict(pos=p_land.copy(), yaw=psi + (0.25 * math.sin((f - land) / 11 + wiggle) if f > 140 else 0.0)))
    return tracks, finals


def sim_climb(n=20, taps=3, seed=5, frames=CLIMB_FRAMES):
    """Climb and record shots: from where the tap-down left them, flies walk to the wall and climb freely."""
    _, finals = sim_tap(n, taps)
    rnd = random.Random(seed)
    lazy = set(rnd.sample(range(n), 2))          # two flies stay near the bottom
    tracks = []
    for i, s in enumerate(finals):
        p0, yaw0 = s['pos'], s['yaw']
        a = math.atan2(p0.y, p0.x) if p0.xy.length > 1e-4 else rnd.uniform(0, 2 * math.pi)
        if i in lazy:
            tracks.append(wander(rnd, p0, yaw0, frames, RIN - 0.0035, speed=0.003))
            continue
        track = []
        wait = rnd.randint(2, 18)
        walk = int(min(15, max(4, round((RIN - p0.xy.length) / 0.02 * FPS))))
        flip = 5
        v = rnd.uniform(0.010, 0.028)
        pauses = sorted(rnd.sample(range(wait + walk + flip + 8, frames - 10), rnd.randint(0, 3)))
        pause_len = [rnd.randint(6, 16) for _ in pauses]
        drift = rnd.uniform(0, 6.28)
        edge = Vector((math.cos(a), math.sin(a), 0.0)) * (RIN - 0.0028) + Vector((0, 0, FLOOR))
        z, theta, phi = FLOOR + 0.002, a, 0.0
        for f in range(1, frames + 1):
            if f <= wait:
                track.append((p0.copy(), floor_rot(yaw0)))
            elif f <= wait + walk:
                t = smooth((f - wait) / walk)
                track.append((p0.lerp(edge, t), floor_rot(yaw0).slerp(floor_rot(a), smooth((f - wait) / 4.0))))
            elif f <= wait + walk + flip:
                t = smooth((f - wait - walk) / flip)
                track.append((edge.lerp(wall_point(a, FLOOR + 0.002), t), floor_rot(a).slerp(wall_rot(a, 0.0), t)))
            else:
                paused = any(p <= f < p + L for p, L in zip(pauses, pause_len))
                if not paused and z < TOP:
                    phi = 0.45 * math.sin(f / 13 + drift) + 0.2 * math.sin(f / 5.3 + 2 * drift)
                    step = v / FPS
                    z = min(TOP, z + step * math.cos(phi))
                    theta += step * math.sin(phi) / RIN
                bob = 0.00007 * math.sin(f * 2.6) if not paused else 0.0
                track.append((wall_point(theta, z) + Vector((0, 0, bob)), wall_rot(theta, phi)))
        tracks.append(track)
    return tracks


# ---------------------------------------------------------------- shots 1-6: one group of flies, one climbing tube

def sort_specimens(mats, p, st):
    """Group flies: a gloved hand with a fine brush sorts anesthetized flies on a CO2 pad into p['groups'] groups."""
    frames = DESIGN['sort_specimens']
    rnd = random.Random(1)
    pad, top = W.fly_pad('pad', mats)
    z = top + LIFT * 0.8
    count, per = p['groups'], p['per_group']
    groups = [Vector((x, 0.002)) for x in {1: (0.0,), 2: (-0.031, 0.031), 3: (-0.041, 0.0, 0.041)}[count]]
    n = per * count
    order = list(range(n))
    rnd.shuffle(order)
    golden = math.pi * (3 - math.sqrt(5))
    strokes = []
    n_strokes = 6 if count > 1 else 4
    for k in range(n_strokes):
        g = k % count
        y = (-0.008, 0.008, 0.0, -0.004)[k // count]
        side = groups[g].x if abs(groups[g].x) > 1e-6 else (-0.02 if k % 2 == 0 else 0.02)   # sweep toward the group
        push = Vector((0.012 if side < 0 else -0.012, y))
        strokes.append(dict(g=g, start=30 + k * (31 if n_strokes == 6 else 46), a=push,
                            b=groups[g] + Vector((push.x, y * 0.5))))
    slot = [0] * count
    spread = 0.0105 * math.sqrt(per / 20)
    for i, fi in enumerate(order):
        k = i * n_strokes // n
        s = strokes[k]
        g = s['g']
        r, ang = spread * math.sqrt((slot[g] + 0.5) / per), slot[g] * golden
        slot[g] += 1
        target = groups[g] + Vector((r * math.cos(ang), r * math.sin(ang)))
        p0 = Vector((rnd.gauss(0, 0.0075), rnd.gauss(0, 0.0065)))
        tilt = (rnd.uniform(-0.8, 0.8), rnd.uniform(-0.8, 0.8), rnd.choice((1, 1, 1, -1)))
        yaw0, yaw1 = rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)
        go = s['start'] + 6 + int(10 * max(0.0, min(1.0, (abs(p0.x - s['a'].x)) / 0.024)))
        fly = W.fly(f'fly{fi:02}', mats)
        track = []
        for f in range(1, frames + 1):
            t = smooth((f - go) / 9.0)
            xy = p0.lerp(target, t)
            yaw = yaw0 + (yaw1 - yaw0) * t + 0.05 * math.sin(f / 4 + fi)
            track.append((Vector((xy.x, xy.y, z)), floor_rot(yaw, tilt=tilt)))
        animate(fly, track)
    # brush in the gloved hand: the hand moves so the bristle tip follows each stroke
    hand = W.hand('handR', mats, 'pinch', 1)
    hand.rotation_mode = 'QUATERNION'
    x_dir = Vector((-0.958, 0.287, 0.0))
    r = Matrix((x_dir, Vector((0, 0, 1)).cross(x_dir), (0, 0, 1))).transposed().to_quaternion()
    hand.rotation_quaternion = r
    tip_local = Vector((0.155, 0.032, -0.105))       # bristle tip in the hand's frame
    br = W.brush('brush', mats, hand)
    br.location = tip_local
    handle_dir = Vector((-0.62, 0.0, 0.78)).normalized()
    br.rotation_mode = 'QUATERNION'
    br.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(handle_dir)
    path = {1: Vector((0.09, -0.02, top + 0.05))}
    for s in strokes:
        a3, b3 = Vector((s['a'].x, s['a'].y, top + 0.012)), Vector((s['b'].x, s['b'].y, top + 0.012))
        path[s['start']] = a3
        path[s['start'] + 5] = a3 - Vector((0, 0, 0.0115))
        path[s['start'] + 21] = b3 - Vector((0, 0, 0.0115))
        path[s['start'] + 26] = b3
    path[frames - 20] = Vector((0.11, -0.03, top + 0.07))
    for f, point in path.items():
        key_object(hand, f, point - r @ tip_local)
    camera_keys(orbit((0.0, 0.004, top), 0.13, 0.10, 0.17, -122, -62, frames), lens=45.0, fstop=8.0)
    return dict(frames=frames, meta=dict(label_xy=screen_track([Vector((gp.x, gp.y, top)) for gp in groups], frames),
                                         labels=list(p['labels'][:count]), per_group=per))


def mat_sweep(name, color, start=-math.pi / 2):
    """Marker ink revealed round the tube from angle start, counterclockwise, as node 'reveal' goes 0..1."""
    m = W.mat(name, color, 0.55)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    coord, sep = nodes.new('ShaderNodeTexCoord'), nodes.new('ShaderNodeSeparateXYZ')
    links.new(coord.outputs['Object'], sep.inputs[0])

    def op(kind, a, b=None, value=None):
        n = nodes.new('ShaderNodeMath')
        n.operation = kind
        links.new(a, n.inputs[0])
        if b is not None:
            links.new(b, n.inputs[1])
        elif value is not None:
            n.inputs[1].default_value = value
        return n.outputs[0]

    angle = op('ARCTAN2', sep.outputs['Y'], sep.outputs['X'])
    frac = op('DIVIDE', op('FLOORED_MODULO', op('SUBTRACT', angle, value=start), value=2 * math.pi), value=2 * math.pi)
    reveal = nodes.new('ShaderNodeValue')
    reveal.name = reveal.label = 'reveal'
    shown = op('LESS_THAN', frac, reveal.outputs[0])
    hide = nodes.new('ShaderNodeBsdfTransparent')
    mix = nodes.new('ShaderNodeMixShader')
    links.new(shown, mix.inputs['Fac'])
    links.new(hide.outputs[0], mix.inputs[1])
    links.new(nodes['Principled BSDF'].outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes['Material Output'].inputs['Surface'])
    return m


def mark_container(mats, p, st):
    """Mark the scoring region: the clean tube is stood upright, then a marker draws the line W.MARK_Z above the base
    (the engine sets W.MARK_Z from the plan before any template runs)."""
    frames = DESIGN['mark_container']
    M = W.MARK_Z
    tube = W.tube('tube', mats, plug=False)
    ink = mat_sweep('ink', W.MARK)
    tube.children[0].data.materials[0] = ink              # the scoring line appears exactly where the marker tip passes
    reveal = ink.node_tree.nodes['reveal'].outputs[0]
    d0, d1 = 112, 172                                     # one turn round the tube
    for f in range(1, frames + 1):
        if f in (1, frames) or d0 - 1 <= f <= d1 + 1:
            reveal.default_value = smooth((f - d0) / (d1 - d0))
            reveal.keyframe_insert('default_value', frame=f)
    held = Vector((0.05, -0.03, 0.045))
    for f in range(1, frames + 1):
        t = smooth((f - 8) / 50.0)
        key_object(tube, f, held.lerp(Vector((0, 0, 0)), t))
    hand = W.hand('handR', mats, 'grip', 1)
    hand.rotation_mode = 'QUATERNION'
    hand.rotation_quaternion = Quaternion((0, 0, 1), math.radians(-20)) @ SIDE_GRIP.to_quaternion()
    grip_z = Vector((0, 0, 0.15))
    hold = {f: held.lerp(Vector((0, 0, 0)), smooth((f - 8) / 50.0)) + grip_z for f in range(1, 65)}
    hold[92] = grip_z + Vector((0.16, -0.05, 0.08))
    hand_on(hand, hold)
    # the marker comes in, circles the tube once at 8 cm drawing the scoring line, and leaves
    pen = W.marker('marker', mats)
    pen.rotation_mode = 'QUATERNION'
    away = Vector((0.20, -0.16, 0.17))
    for f in range(1, frames + 1):
        ang = -math.pi / 2 + 2 * math.pi * smooth((f - d0) / (d1 - d0))
        out = Vector((math.cos(ang), math.sin(ang), 0.0))
        on_tube = out * (W.TUBE_R + 0.0004) + Vector((0, 0, W.MARK_Z))
        come, go = smooth((f - 92) / 18.0), smooth((f - 175) / 20.0)
        tip = away.lerp(on_tube, come).lerp(away, go)
        body = (out * 0.72 + Vector((0.0, 0.0, 0.70))).normalized()     # pen leans out and up from the tube
        key_object(pen, f, tip, Vector((0, 0, 1)).rotation_difference(body))
    dim = W.dimension('dim', W.MARK_Z, location=(0.024, -0.004, 0.0))
    for f in range(1, frames + 1):
        grow = smooth((f - 176) / 20.0)
        key_object(dim, f, scale=(1.0, 1.0, max(1e-3, grow)) if f >= 176 else (1e-4, 1e-4, 1e-4))
    camera_keys({1: ((0.11, -0.40, 0.09), (0.02, 0.0, 0.115)), 70: ((0.09, -0.37, 0.085), (0.01, 0.0, 0.10)),
                 d0: ((0.06, -0.30, M + 0.01), (0.006, 0.0, M - 0.002)), d1: ((0.055, -0.29, M + 0.005), (0.008, 0.0, M - 0.008)),
                 frames: ((0.05, -0.27, max(0.05, M - 0.005)), (0.014, 0.0, M - 0.02))}, lens=35.0, fstop=5.6)
    return dict(frames=frames, meta=dict(label_xy=screen_track([Vector((0.03, -0.004, M / 2))], frames),
                                         mark_cm=round(M * 100, 1)))


def transfer_specimens(mats, p, st):
    """Transfer flies into the tube: a vial is tapped over a funnel, the flies drop in, the plug goes in, they settle."""
    frames = DESIGN['transfer_specimens']
    n = p['count']
    rnd = random.Random(3)
    tube = W.tube('tube', mats, plug=False)
    fun = W.funnel('funnel', mats, location=(0, 0, W.TUBE_L - 0.014))
    for f, z in ((1, W.TUBE_L - 0.014), (118, W.TUBE_L - 0.014), (132, W.TUBE_L + 0.06), (138, W.TUBE_L + 0.09)):
        key_object(fun, f, (0.0 if f < 132 else 0.06 * smooth((f - 118) / 20), 0.0, z))
    key_object(fun, 158, (0.14, 0.0, W.TUBE_L + 0.20))       # well out of shot
    plug = W.foam_plug('plug', mats, tube, W.TUBE_L)
    for f, z in ((1, W.TUBE_L + 0.22), (124, W.TUBE_L + 0.22), (142, W.TUBE_L + 0.045), (148, W.TUBE_L + 0.04),
                 (158, W.TUBE_L - 0.018)):                      # above the shot until needed, then in
        key_object(plug, f, (0, 0, z))
    vial = W.vial('vial', mats, food=True, plug=False)
    vial.rotation_mode = 'QUATERNION'
    flip = Quaternion((1, 0, 0), math.pi)                 # upside down, mouth over the funnel
    vial.rotation_quaternion = flip
    hover = W.TUBE_L + 0.03 + 0.095
    taps = (44, 62, 80)
    vial_at = {}
    for f in range(1, frames + 1):
        pos = Vector((0.0, 0.0, hover)).lerp(Vector((0.07, -0.02, hover + 0.06)), 1 - smooth((f - 2) / 26.0))
        for t in taps:
            if t - 4 <= f <= t + 3:
                pos.z -= 0.006 * (1 - abs(f - t) / 4)
        if f > 98:
            pos = pos.lerp(Vector((0.09, -0.04, hover + 0.08)), smooth((f - 98) / 22.0))
        vial_at[f] = pos
        key_object(vial, f, pos)
    hand = W.hand('handR', mats, 'grip', 1)
    hand.parent = vial
    hand.rotation_mode = 'QUATERNION'
    hr = flip.inverted() @ Quaternion((0, 0, 1), math.radians(-20)) @ SIDE_GRIP.to_quaternion()
    hand.rotation_quaternion = hr
    hand.location = Vector((0, 0, 0.03)) - hr @ GRIP['grip']          # held by the food end: flies show near the mouth
    for i in range(n):
        fly = W.fly(f'fly{i:02}', mats, tube)
        theta, zl, phi = rnd.uniform(0, 6.28), rnd.uniform(0.062, 0.088), rnd.uniform(-0.6, 0.6)
        tap = taps[min(2, int(rnd.random() ** 1.6 * 3))]
        go = tap + rnd.randint(0, 6)
        land_r, land_a = math.sqrt(rnd.random()) * (RIN - 0.0035), rnd.uniform(0, 6.28)
        p_land = Vector((land_r * math.cos(land_a), land_r * math.sin(land_a), FLOOR))
        tumble = Quaternion(Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), 1)).normalized(), rnd.uniform(2, 4))
        track = []
        for f in range(1, frames + 1):
            if f < go:
                local = wall_point(theta, zl)
                track.append((vial_at[f] + flip @ local, flip @ wall_rot(theta, phi)))
            else:
                start = vial_at[go] + flip @ wall_point(theta, zl)
                fall = 14
                t = (f - go) / fall
                if t < 1:
                    funnel_mouth = Vector((0.0, 0.0, W.TUBE_L - 0.004))
                    xy = start.xy.lerp(funnel_mouth.xy, smooth(t * 2)) if t < 0.5 else funnel_mouth.xy.lerp(p_land.xy, smooth(t * 2 - 1))
                    zz = start.z - (start.z - FLOOR) * t * t
                    track.append((Vector((xy.x, xy.y, zz)), tumble))
                else:
                    break
        landed = len(track)
        track.extend(wander(rnd, p_land, rnd.uniform(0, 6.28), frames - landed, RIN - 0.0035, speed=0.005))
        animate(fly, track)
    backdrop(mats)
    camera_keys({1: ((0.19, -0.36, 0.38), (0.01, 0.0, 0.245)), 96: ((0.15, -0.33, 0.27), (0.0, 0.0, 0.17)),
                 150: ((0.12, -0.42, 0.17), (0.0, 0.0, 0.105)),                 # whole tube: funnel out, plug in
                 frames: ((0.07, -0.27, 0.08), (0.0, 0.0, 0.04))}, lens=40.0, fstop=6.3)   # flies settle at the bottom
    return dict(frames=frames, meta=dict(count=n))


def tap_down(mats, p, st):
    """Tap down: a gloved hand gently taps the tube on the bench p['taps'] times, so the flies drop."""
    frames = DESIGN['tap_down']
    tube = W.tube('tube', mats)
    lift = 0.026
    taps = TAPS[:p['taps']]
    for f in range(1, frames + 1):
        z = 0.0
        for k, (up0, top, hit) in enumerate(taps):
            if up0 <= f <= top:
                z = lift * smooth((f - up0) / (top - up0))
            elif top < f <= hit:
                t = (f - top) / (hit - top)
                z = lift * (1 - t * t)                 # accelerate down into the tap
            elif hit < f <= hit + 6 and (k == len(taps) - 1 or f < taps[k + 1][0]):
                z = 0.0025 * abs(math.sin(math.pi * (f - hit) / 6)) * (0.5 ** ((f - hit) // 3))
        key_object(tube, f, (0.0, 0.0, z))
    tracks, _ = sim_tap(st['count'], p['taps'])
    for i, track in enumerate(tracks):
        animate(W.fly(f'fly{i:02}', mats, tube), track)
    hand = W.hand('handR', mats, 'grip', 1)
    hand.parent = tube
    hand.rotation_mode = 'QUATERNION'
    r = Quaternion((0, 0, 1), math.radians(-20)) @ SIDE_GRIP.to_quaternion()
    hand.rotation_quaternion = r
    hand.location = Vector((0.0, 0.0, 0.150)) - r @ GRIP['grip']
    keys = {}
    for f in range(1, frames + 1):
        t = smooth((f - 1) / (frames - 1))
        loc = Vector((0.11, -0.30, 0.10)).lerp(Vector((0.055, -0.19, 0.05)), t)
        target = Vector((0.0, 0.0, 0.09)).lerp(Vector((0.0, 0.0, 0.035)), t)
        jolt = sum(0.0016 * math.exp(-(f - hit) / 3.0) * math.sin((f - hit) * 2.4) for *_, hit in taps if f >= hit)
        keys[f] = (loc + Vector((0, 0, jolt)), target + Vector((0, 0, 0.6 * jolt)))
    camera_keys(keys, lens=50.0, fstop=5.6, focus=focus_on(tube, (0, 0, 0.05)))
    return dict(frames=frames, meta=dict(taps=len(taps)))


def climb(mats, p, st):
    """Let the flies climb: close on the tube and its scoring line while the flies climb freely."""
    frames = DESIGN['climb']
    tube = W.tube('tube', mats)
    tracks = sim_climb(st['count'], st['taps'])
    flies = []
    for i, track in enumerate(tracks):
        flies.append(W.fly(f'fly{i:02}', mats, tube))
        animate(flies[-1], track[:frames])
    view = math.radians(-70)                                    # camera azimuth round the tube
    far = lambda loc: math.cos(math.atan2(loc.y, loc.x) - view - math.pi)   # 1 = on the far wall, facing the camera
    lead = max(range(len(tracks)), key=lambda i: tracks[i][frames - 1][0].z + 0.04 * far(tracks[i][frames - 1][0]))
    keys, zs = {}, None
    for f in range(1, frames + 1):
        loc = tracks[lead][f - 1][0]
        zs = loc.z if zs is None else zs + 0.12 * (loc.z - zs)  # smoothed follow
        target = Vector((loc.x * 0.4, loc.y * 0.4, max(0.012, zs)))
        keys[f] = (target + Vector((0.165 * math.cos(view), 0.165 * math.sin(view), 0.006)), target)
    camera_keys({f: k for f, k in keys.items() if f % 2 == 1 or f == frames}, lens=85.0, fstop=8.0, focus=flies[lead])
    return dict(frames=frames, meta={})


def record_climb(mats, p, st):
    """Record climbing: wider on the tube and a stopwatch while the climb continues; overlays count flies above the
    scoring line."""
    frames = DESIGN['record_climb']
    offset = NEXT_START['climb'] - 1
    tube = W.tube('tube', mats)
    tracks = sim_climb(st['count'], st['taps'])
    above = [0] * frames
    for i, track in enumerate(tracks):
        part = track[offset:offset + frames]
        animate(W.fly(f'fly{i:02}', mats, tube), part)
        for f, (loc, _) in enumerate(part):
            above[f] += loc.z > W.MARK_Z
    watch = stopwatch(mats, (-0.074, 0.03, 0.024), frames)
    # matte recording card behind the tube, as used when filming climbing assays: the flies stand out against it
    W.box('card', (0.17, 0.006, 0.25), 0.004, [W.mat('card', (0.07, 0.09, 0.19), 0.8)], None, (0.012, 0.075, 0.125))
    backdrop(mats)
    camera_keys(orbit((-0.022, 0.0, 0.104), 0.37, 0.33, 0.04, -108, -86, frames), lens=40.0, fstop=6.3,
                focus=focus_on(tube, (0, 0, 0.11)))
    return dict(frames=frames, meta=dict(above=above, total=len(tracks), mark_cm=round(W.MARK_Z * 100, 1),
                                         seconds=[round(5.0 + f / FPS, 2) for f in range(frames)]))


def stopwatch(mats, location, frames):
    """Bench stopwatch whose hand sweeps through the observation period."""
    root = W.link(bpy.data.objects.new('stopwatch', None))
    root.location = location
    root.rotation_euler = (math.radians(78), 0, math.radians(14))
    body = W.mesh_object('watch_body', W.lathe('watch_body', [(0.0, 0.0), (0.024, 0.0)] + W.arc(0.024, 0.004, 0.004, -math.pi / 2, math.pi / 2, 4)[1:] + [(0.0, 0.008)], 48),
                         [W.mat('tool', W.PURPLE, 0.35, coat=0.4)], root)
    face = W.mesh_object('watch_face', W.lathe('watch_face', [(0.0, 0.0081), (0.020, 0.0081), (0.0, 0.0082)], 48), [W.mat('watch_face', (0.97, 0.97, 0.97), 0.3)], root)
    button = W.rod('watch_button', 0.003, 0.006, W.mat('metal', (0.8, 0.82, 0.85), 0.25, metal=1.0), root)
    button.rotation_euler = (math.radians(90), 0, 0)
    button.location = (0, -0.024, 0.004)
    hand = W.box('watch_hand', (0.0012, 0.017, 0.0006), 0, [W.mat('marker_black', (0.06, 0.06, 0.07), 0.4)], root, (0, 0, 0.0086))
    hand.data.transform(Matrix.Translation((0, 0.0075, 0)))
    for f, a in ((1, 0.0), (frames, -2 * math.pi * frames / FPS / 10.0)):
        hand.rotation_euler = (0, 0, a)
        hand.keyframe_insert('rotation_euler', frame=f)
    for fc in getattr(hand.animation_data.action, 'fcurves', []):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
    return root


# ---------------------------------------------------------------- shots 7-9: the countercurrent series of tubes

TRIALS = 7
SPACING, SHORT = 0.05, 0.10
PHASES = dict(climb=0.45, slide=0.2, tap=0.2, back=0.15)      # share of each trial


def counter_sim(n=20, seed=9):
    """Per-fly tube index after each trial (0..7). Better climbers reach the distal tube more often."""
    rnd = random.Random(seed)
    ability = sorted((min(0.92, max(0.08, rnd.betavariate(2.2, 1.8))) for _ in range(n)), reverse=True)
    index = [[0] for _ in range(n)]
    success = [[] for _ in range(n)]
    for t in range(TRIALS):
        for i in range(n):
            ok = rnd.random() < ability[i]
            success[i].append(ok)
            index[i].append(index[i][-1] + ok)
    return index, success


def trial_frames(first, length):
    """Frame ranges of the four phases of one trial."""
    out, f = {}, first
    for name, share in PHASES.items():
        n = max(3, round(length * share))
        out[name] = (f, f + n)
        f += n
    return out


def countercurrent(mats, schedule, frames, done_before, seed=11, still=None, n=20):
    """Animate the apparatus and the flies through the trials in `schedule` [(trial, first frame, length)], after
    `done_before` trials already happened. Returns (apparatus root, geometry, each fly's tube at the end)."""
    rnd = random.Random(seed)
    root, carriage, lower, upper, g = W.apparatus('series', mats, 8, SPACING, SHORT)
    xs, base, top = g['xs'], g['base'], g['top']
    index, success = counter_sim(n)
    floor_z = base + FLOOR
    spots = []
    for i in range(n):
        r, a = math.sqrt(rnd.random()) * (RIN - 0.004), rnd.uniform(0, 6.28)
        spots.append(Vector((r * math.cos(a), r * math.sin(a), floor_z)))
    phases = [(trial, trial_frames(start, length)) for trial, start, length in schedule]
    tracks = [[] for _ in range(n)]
    occupancy = []
    for f in range(1, frames + 1):
        cx, lift, active = 0.0, 0.0, None
        for trial, ph in phases:
            if ph['climb'][0] <= f < ph['back'][1]:
                active = (trial, ph)
            s0, s1 = ph['slide']
            b0, b1 = ph['back']
            if s0 <= f < b0:
                cx = SPACING * smooth((f - s0) / (s1 - s0))
            elif b0 <= f < b1:
                cx = SPACING * (1 - smooth((f - b0) / (b1 - b0)))
            t0, t1 = ph['tap']
            hit = (t0 + t1) // 2
            if t0 <= f < hit:
                lift = 0.012 * math.sin(math.pi / 2 * (f - t0) / (hit - t0))
            elif hit <= f < hit + 3:
                lift = 0.012 * (1 - (f - hit + 1) / 3)
        key_object(carriage, f, (cx, 0.0, 0.0))
        key_object(root, f, (0.0, 0.0, max(0.0, lift)))
        done = sum(1 for _, ph in phases if f >= ph['back'][1])
        counts = [0] * 8
        for i in range(n):
            tube_i = index[i][done_before + done]
            if active is not None:
                trial, ph = active
                landed = f >= (ph['tap'][0] + ph['tap'][1]) // 2 + 3
                tube_i = index[i][trial - 1] + (success[i][trial - 1] if landed else 0)
            counts[tube_i] += 1
        occupancy.append(counts)
        for i in range(n):
            if active is None:
                home = spots[i] + Vector((xs[index[i][done_before + done]], 0, 0))
                tracks[i].append((home, floor_rot(1.3 * i + 0.02 * (f if still is None else min(f, still)))))
                continue
            trial, ph = active
            ok = success[i][trial - 1]
            j = index[i][trial - 1]
            theta = 1.7 * i + 0.4 * trial
            reach = (base + SHORT + 0.016 + 0.03 * ((i * 53 % 10) / 10)) if ok else base + 0.025 + 0.05 * ((i * 37 % 10) / 10)
            c0, c1 = ph['climb']
            t0, t1 = ph['tap']
            hit = (t0 + t1) // 2
            here = Vector((xs[j], 0, 0))
            if f < c1:
                t = smooth((f - c0) / max(1, c1 - c0 - 4))
                tracks[i].append((wall_point(theta, floor_z + (reach - floor_z) * t) + here, wall_rot(theta, 0.2 * math.sin(f / 7 + i))))
            elif f < hit:
                shift = Vector((cx if ok else 0.0, 0, 0))
                tracks[i].append((wall_point(theta, reach) + here + shift, wall_rot(theta, 0.0)))
            elif f < t1:
                t = (f - hit) / max(1, t1 - hit)
                start = wall_point(theta, reach) + here + Vector((SPACING if ok else 0.0, 0, 0))
                dest = spots[i] + Vector((xs[j + ok], 0, 0))
                xy = start.xy.lerp(dest.xy, smooth(t))
                tracks[i].append((Vector((xy.x, xy.y, start.z - (start.z - floor_z) * t * t)), wall_rot(theta, 2.5 * t)))
            else:
                tracks[i].append((spots[i] + Vector((xs[j + ok], 0, 0)), floor_rot(1.3 * i + 0.02 * f)))
    for i, track in enumerate(tracks):
        animate(W.fly(f'fly{i:02}', mats, root), track)
    finals = [index[i][done_before + len(schedule)] for i in range(n)]
    g['occupancy'] = occupancy
    g['phases'] = [dict(trial=t, **{k: list(v) for k, v in ph.items()}) for t, ph in phases]
    return root, g, finals


def countercurrent_transfer(mats, p, st):
    """Countercurrent transfer: trial 1 close up. Flies that reach the distal tube ride the carriage over to
    tube 2 and are tapped down into it."""
    frames = DESIGN['countercurrent_transfer']
    root, g, _ = countercurrent(mats, [(1, 12, 188)], frames, 0, n=st['count'])
    x0 = g['xs'][0] + SPACING / 2                      # between tubes 1 and 2, at the junction where flies cross
    ph = g['phases'][0]                                   # follow the flies: up the tube, across, and down into tube 2
    keys = {1: ((x0 + 0.085, -0.30, 0.15), (x0 - 0.012, 0.0, 0.068)),
            ph['climb'][1] - 5: ((x0 + 0.08, -0.295, 0.205), (x0 - 0.005, 0.0, 0.13)),
            ph['tap'][0] + 5: ((x0 + 0.075, -0.29, 0.205), (x0 + 0.012, 0.0, 0.13)),
            ph['tap'][1] + 5: ((x0 + 0.07, -0.28, 0.15), (x0 + 0.01, 0.0, 0.068)),
            frames: ((x0 + 0.065, -0.275, 0.145), (x0 + 0.012, 0.0, 0.064))}
    camera_keys(keys, lens=50.0, fstop=11.0)
    return dict(frames=frames, meta=dict(trial=[1] * frames, total=st['trials'], phases=g['phases'],
                                         occupancy=g['occupancy']))


def repeat_trials(mats, p, st):
    """Repeat the trials: the whole series, trials 2..N in quick succession; flies spread out along the tubes."""
    frames = DESIGN['repeat_trials']
    trials = p['trials']
    per = min(60, (frames - 13) // max(1, trials - 1))
    schedule = [(t, 8 + (t - 2) * per, per) for t in range(2, trials + 1)]
    root, g, _ = countercurrent(mats, schedule, frames, 1, n=st['count'])
    trial = []
    for f in range(1, frames + 1):
        trial.append(min(trials, 2 + max(0, (f - 8)) // per))
    camera_keys({1: ((-0.075, -0.31, 0.19), (-0.105, 0.0, 0.09)), frames: ((0.165, -0.29, 0.175), (0.105, 0.0, 0.086))},
                lens=40.0, fstop=9.0)
    return dict(frames=frames, meta=dict(trial=trial, total=trials, occupancy=g['occupancy']))


def count_score(mats, p, st):
    """Freeze, count and score: frost covers the series, flies are still; overlays count each tube and give its score."""
    frames = DESIGN['count_score']
    root, g, finals = countercurrent(mats, [], frames, st['trials'], still=45, n=st['count'])   # frozen flies stop moving
    carriage = bpy.data.objects['series_carriage']
    for f in range(1, frames + 1):                     # the distal row is lifted off so each tube can be counted
        key_object(carriage, f, (0.0, 0.0, 0.26 * smooth((f - 6) / 34.0)))
    frost = W.mat('frost', (0.88, 0.94, 1.0), 0.6, alpha=0.0, bump=(1800.0, 0.6))
    alpha = frost.node_tree.nodes['Principled BSDF'].inputs['Alpha']
    for f, a in ((1, 0.0), (20, 0.0), (70, 0.18)):
        alpha.default_value = a
        alpha.keyframe_insert('default_value', frame=f)
    for i, x in enumerate(g['xs']):
        shell = W.mesh_object(f'frost{i}', W.lathe(f'frost{i}', [(0.0, 0.0), (W.TUBE_R + 0.0006, 0.0), (W.TUBE_R + 0.0006, SHORT), (0.0, SHORT)], 32), [frost], root)
        shell.location = (x, 0, g['base'])
    counts = [finals.count(i) for i in range(8)]
    wide = ((0.0, -0.60, 0.19), (0.0, 0.0, 0.095))
    camera_keys({1: ((0.0, -0.62, 0.20), (0.0, 0.0, 0.10)), 30: wide,                 # carriage off, frost sets in
                 55: ((-0.15, -0.24, 0.10), (-0.135, 0.0, 0.045)),                  # close on tube 1 ...
                 135: ((0.15, -0.24, 0.10), (0.135, 0.0, 0.045)),                   # ... counting along to tube 8
                 172: ((0.0, -0.58, 0.18), (0.0, 0.0, 0.09)), frames: ((0.0, -0.56, 0.17), (0.0, 0.0, 0.09))},
                lens=45.0, fstop=8.0)
    labels = screen_track([Vector((x, -W.TUBE_R, g['base'] + 0.06)) for x in g['xs']], frames)
    return dict(frames=frames, meta=dict(counts=counts, label_xy=labels))


TEMPLATES = dict(sort_specimens=sort_specimens, mark_container=mark_container, transfer_specimens=transfer_specimens,
                 tap_down=tap_down, climb=climb, record_climb=record_climb, countercurrent_transfer=countercurrent_transfer,
                 repeat_trials=repeat_trials, count_score=count_score)
