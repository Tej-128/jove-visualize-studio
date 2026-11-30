"""Plate assay family (ELISA and other 96-well protocols): behaviour templates for the 3D engine.

Templates are length-agnostic: they schedule their actions as shares of the shot (st['frames']), so no time scaling is
needed. Each returns dict(frames, meta) like the other families. Continuity across shots (what is in the wells, which
colour, sealed or not) arrives in `st` from plan.continuity.
"""
import math
import random

import bpy
from mathutils import Matrix, Quaternion, Vector

import lab_props as L
import world as W
from fly_assay import GRIP, SIDE_GRIP, camera_keys, key_object, screen_track, smooth

H = L.PLATE[2]


def at(frames, share):
    return max(1, min(frames, round(1 + (frames - 1) * share)))


def ease_keys(obj, keys, attr='location'):
    """keys: {frame: value}; keyframes with smooth (Bezier) easing between them."""
    for f, v in sorted(keys.items()):
        setattr(obj, attr, v)
        obj.keyframe_insert(attr, frame=f)


def level(obj, keys):
    """Animate a liquid object's fill (Z scale): {frame: 0..1}."""
    for f, v in sorted(keys.items()):
        obj.scale = (1.0, 1.0, max(0.0001, v))
        obj.keyframe_insert('scale', frame=f)
        obj.hide_render = v < 0.01                       # an empty well shows no liquid at all
        obj.keyframe_insert('hide_render', frame=f)


def held_radius(obj, grip_point, half_width=0.03):
    """Radius of obj (and its parts) round its vertical axis through grip_point, the widest across the height the hand
    covers (grip height +- half_width, obj space). Measured where mesh edges cross each height, so a long smooth
    handle with vertices only at its ends is measured correctly."""
    bpy.context.view_layer.update()
    inv = obj.matrix_world.inverted()
    g = Vector(grip_point)
    heights = [g.z + half_width * k / 2 for k in (-2, -1, 0, 1, 2)]
    r = 0.0
    for o in [obj] + list(obj.children_recursive):
        if o.type != 'MESH' or o.hide_render:
            continue
        m = inv @ o.matrix_world
        pts = [m @ v.co for v in o.data.vertices]
        for e in o.data.edges:
            a, b = pts[e.vertices[0]], pts[e.vertices[1]]
            for z in heights:
                if min(a.z, b.z) <= z <= max(a.z, b.z):
                    p = a if abs(b.z - a.z) < 1e-9 else a.lerp(b, (z - a.z) / (b.z - a.z))
                    r = max(r, math.hypot(p.x - g.x, p.y - g.y))
    return r


def hand_holding(obj, mats, grip_point, pose='grip', turn=-20.0):
    """A gloved right hand parented to obj, its fist round grip_point (obj space), thumb up (as for a vertical tube).
    A handle (8 mm radius or more) is measured, and the fingers close round its surface instead of sinking into it."""
    centre = GRIP['grip']
    if pose == 'grip':
        radius = held_radius(obj, grip_point)
        if radius > 0.025:                              # too wide for a handle (a blade or body nearby): measure only
            radius = held_radius(obj, grip_point, 0.0)  # at the grip height itself
        if 0.008 <= radius <= 0.025:
            pose, centre = W.wrap(radius)
    hand = W.hand('handR', mats, pose, 1)
    hand.parent = obj
    hand.rotation_mode = 'QUATERNION'
    r = Quaternion((0, 0, 1), math.radians(turn)) @ SIDE_GRIP.to_quaternion()
    hand.rotation_quaternion = r
    hand.location = Vector(grip_point) - r @ centre
    return hand


def press(plunger, frames_down, depth=0.006):
    """Plunger presses: [(start, end)] frame pairs, each a press and release."""
    base = plunger.location.copy()
    keys = {1: base.copy()}
    for a, b in frames_down:
        mid = (a + b) // 2
        keys[a] = base.copy()
        keys[mid] = base - Vector((0, 0, depth))
        keys[b] = base.copy()
    ease_keys(plunger, keys)


def plate_with_state(mats, st, location=(0, 0, 0), name='plate'):
    """The plate as the previous shot left it: filled columns in the carried colour."""
    root, cols = L.plate96(name, mats, location)
    filled = int(st.get('plate_cols', 0))
    for c, col in enumerate(cols):
        L.set_liquid(col, st.get('plate_color', 'clear'))
        col.scale = (1, 1, visible_fill(0.5) if c < filled else 0.0001)
        col.hide_render = c >= filled
    return root, cols


def tracked(points, frames):
    return screen_track([Vector(p) if not callable(p) else p for p in points], frames)


def fit(points, azimuth=-90.0, elevation=35.0, lens=40.0, margin=1.3, aim=None):
    """Camera (location, aim) that keeps all world points in frame. azimuth -90 = camera in front (-Y), elevation in
    degrees above the bench. Points are fitted against a 16:9 frame on a 36 mm sensor."""
    pts = [Vector(p) for p in points]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    c = Vector(aim) if aim is not None else (lo + hi) / 2
    a, e = math.radians(azimuth), math.radians(elevation)
    d = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    right = Vector((0, 0, 1)).cross(d).normalized()
    up = d.cross(right).normalized()
    th = 18.0 / lens
    tv = th / (16 / 9)
    dist = 0.05
    for p in pts:
        q = p - c
        x, y, z = q.dot(right), q.dot(up), q.dot(d)
        dist = max(dist, z + abs(x) * margin / th, z + abs(y) * margin / tv)
    return (tuple(c + d * dist), tuple(c))


PLATE_CORNERS = [(sx * L.PLATE[0] / 2, sy * L.PLATE[1] / 2, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, H)]


def timer_text(duration):
    """What a lab timer shows for a duration like '1 h', '30 min', '90 s'."""
    import re
    m = re.match(r'\s*(\d+(?:\.\d+)?)\s*(h|hr|hours?|min|minutes?|s|sec|seconds?)\b', duration or '', re.I)
    if not m:
        return '00:00'
    value, unit = float(m.group(1)), m.group(2).lower()
    seconds = value * (3600 if unit.startswith('h') else 60 if unit.startswith('m') else 1)
    h, rest = divmod(int(seconds), 3600)
    return f'{h}:{rest // 60:02d}:{rest % 60:02d}' if h else f'{rest // 60:02d}:{rest % 60:02d}'


def visible_fill(fill):
    """How full the wells look: real volumes sit deep in the wells, so the picture lifts them to stay readable."""
    return 0.4 + 0.55 * max(0.0, min(1.0, fill))


# ---------------------------------------------------------------- templates

def prepare_solution(mats, p, st):
    """Dilute a stock into buffer: a pipette takes stock from a microtube, dispenses it into a conical tube of buffer and
    mixes by pipetting; the buffer takes the stock's colour."""
    frames = st['frames']
    tube, cap, liq = L.conical('conical', mats, cap='cap_blue', color=p['buffer_color'], level=0.55, location=(0.03, 0.0, 0.0))
    cap.parent = None                          # the cap is already off: upside down on the bench beside the tube
    cap.location = (0.075, -0.015, 0.0165)
    cap.rotation_euler = (math.pi, 0, 0)
    mix = W.mat('mix_liquid', L.REAGENT.get(p['buffer_color'], L.REAGENT['clear']), 0.08, coat=0.6, alpha=0.85)
    liq.data.materials.clear()
    liq.data.materials.append(mix)
    color = mix.node_tree.nodes['Principled BSDF'].inputs['Base Color']
    stock = L.microtube('stock', mats, color=p['stock_color'], location=(-0.045, -0.02, 0.0))
    pip, plunger = L.single_pipette('pipette')
    pip.rotation_mode = 'XYZ'
    hand_holding(pip, mats, (0.0, 0.0, 0.17))
    top_tube = Vector((0.03, 0.0, 0.118))      # tube mouth
    top_stock = Vector((-0.045, -0.02, 0.012))
    f = lambda s: at(frames, s)
    ease_keys(pip, {1: top_stock + Vector((0.05, -0.04, 0.12)), f(0.10): top_stock + Vector((0, 0, 0.03)),
                    f(0.17): top_stock, f(0.27): top_stock, f(0.36): top_stock + Vector((0, 0, 0.06)),
                    f(0.47): top_tube + Vector((0, 0, 0.02)), f(0.53): top_tube - Vector((0, 0, 0.035)),
                    f(0.80): top_tube - Vector((0, 0, 0.035)), f(0.88): top_tube + Vector((0.04, -0.05, 0.10)),
                    frames: top_tube + Vector((0.08, -0.09, 0.16))})
    press(plunger, [(f(0.14), f(0.26)), (f(0.55), f(0.63)), (f(0.66), f(0.72)), (f(0.73), f(0.79))])
    start = L.REAGENT.get(p['buffer_color'], L.REAGENT['clear'])
    end = L.REAGENT.get(p['stock_color'], L.REAGENT['blue'])
    blend = [s + (e - s) * 0.6 for s, e in zip(start, end)]          # diluted: lighter than the stock
    for frame, c in ((1, start), (f(0.56), start), (f(0.78), blend), (frames, blend)):
        color.default_value = W.lin(c)
        color.keyframe_insert('default_value', frame=frame)
    wide = fit([(-0.06, -0.035, 0.0), (0.06, 0.02, 0.0), (-0.045, -0.02, 0.22), (0.03, 0.0, 0.26)], -100, 22, 40.0, 1.15)
    close = fit([(0.005, -0.02, 0.0), (0.055, 0.02, 0.0), (0.03, 0.0, 0.20)], -95, 20, 40.0, 1.2)
    camera_keys({1: wide, f(0.40): wide, f(0.60): close, frames: close}, lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.03 + 0.016, -0.016, 0.07)], frames),
                                         anchor2_xy=tracked([(-0.045, -0.026, 0.02)], frames)))


def fill_plate(mats, p, st):
    """Add a reagent to every well: an 8-channel pipette takes it from a reservoir, dispenses into column 1, then moves
    along the plate column by column while the wells fill."""
    frames = st['frames']
    rnd = random.Random(21)
    plate, cols = plate_with_state(mats, st)
    for c, col in enumerate(cols):
        if c >= int(st.get('plate_cols', 0)):
            L.set_liquid(col, p['color'])
        else:
            col.scale = (1, 1, visible_fill(0.5))
    res, rliq = L.reservoir('reservoir', p['color'], (0.17, 0.0, 0.0))
    pip, plunger = L.multichannel('multichannel')
    hand_holding(pip, mats, (0.0, 0.0, 0.15))
    f = lambda s: at(frames, s)
    ncols = p['columns']
    over = lambda c: Vector((L.well_xy(0, c)[0], 0.0, H + 0.004))
    res_in = Vector((0.17, 0.0, 0.006))
    keys = {1: res_in + Vector((0, 0, 0.09)), f(0.07): res_in + Vector((0, 0, 0.02)), f(0.11): res_in,
            f(0.17): res_in, f(0.22): res_in + Vector((0, 0, 0.05)), f(0.31): over(0) + Vector((0, 0, 0.03)),
            f(0.35): over(0)}
    press(plunger, [(f(0.08), f(0.16))])
    level(rliq, {1: 1.0, f(0.11): 1.0, f(0.17): 0.82})
    first, last = 0.37, 0.88
    span = (last - first) / max(1, ncols)
    fills = []
    for c in range(ncols):
        a = first + c * span
        keys[f(a)] = over(c)
        keys[f(a + span * 0.55)] = over(c)
        if c + 1 < ncols:
            keys[f(a + span * 0.8)] = over(c) + Vector((L.PITCH * 0.5, 0, 0.012))
        fills.append((f(a + span * 0.1), f(a + span * 0.5)))
        level(cols[c], {1: 0.0001, f(a + span * 0.1): 0.0001, f(a + span * 0.5): visible_fill(p['fill'])})
    keys[f(min(0.94, last + 0.03))] = over(ncols - 1) + Vector((0.0, 0, 0.05))
    keys[frames] = over(ncols - 1) + Vector((0.07, -0.05, 0.14))
    ease_keys(pip, keys)
    press(plunger, [(a, b + 2) for a, b in fills])
    mid = Vector((0.0, 0.0, H))
    start = fit(PLATE_CORNERS + [(0.24, 0.04, 0.0), (0.17, 0.0, 0.25)], -100, 30, 40.0, 1.1)
    middle = fit(PLATE_CORNERS + [(0.0, 0.0, 0.22)], -95, 40, 40.0, 1.15)
    end = fit(PLATE_CORNERS, -92, 58, 40.0, 1.25)
    camera_keys({1: start, f(0.30): start, f(0.55): middle, f(0.85): end, frames: end}, lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([mid + Vector((0.0, -0.045, 0.0))], frames),
                                         volume_ul=p['volume_ul']))


def seal_plate(mats, p, st):
    """Seal the plate: an adhesive film is laid across the plate and pressed down with a flat gloved hand."""
    frames = st['frames']
    plate, cols = plate_with_state(mats, st)
    root, film, tab = L.seal_film('seal')
    root.location = (-L.PLATE[0] / 2 - 0.002, 0.0, H + 0.0003)
    f = lambda s: at(frames, s)
    for frame, sx in ((1, 0.02), (f(0.12), 0.02), (f(0.60), 1.0), (frames, 1.0)):
        film.scale = (sx, 1.0, 1.0)
        film.keyframe_insert('scale', frame=frame)
        tab.location = (-(1 - sx) * (L.PLATE[0] + 0.004), 0, 0)
        tab.keyframe_insert('location', frame=frame)
    paddle = L.seal_paddle('paddle')                     # an applicator presses the film down as it goes on
    paddle.rotation_mode = 'XYZ'
    edge = lambda share, lift=0.0: Vector((-L.PLATE[0] / 2 + (L.PLATE[0] + 0.004) * share, 0.0, H + 0.0006 + lift))
    ease_keys(paddle, {1: edge(0.0, 0.06) + Vector((0, 0.04, 0)), f(0.10): edge(0.0, 0.004), f(0.14): edge(0.02),
                       f(0.60): edge(1.0), f(0.64): edge(1.0, 0.004), f(0.82): edge(0.05), f(0.88): edge(0.03, 0.03),
                       frames: edge(0.0, 0.08) + Vector((-0.04, 0.06, 0))})
    for frame, tilt in ((1, 20), (f(0.14), 28), (f(0.60), 28), (f(0.64), -28), (f(0.82), -28), (frames, 0)):
        paddle.rotation_euler = (0, math.radians(tilt), 0)
        paddle.keyframe_insert('rotation_euler', frame=frame)
    hand_holding(paddle, mats, (0.004, 0.0, 0.06), turn=70.0)          # the hand at the back holds the grip
    a = fit(PLATE_CORNERS + [(0.0, 0.0, 0.07)], -105, 42, 40.0, 1.3)
    b = fit(PLATE_CORNERS, -95, 55, 40.0, 1.3)
    camera_keys({1: a, frames: b}, lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -0.045, H)], frames)))


def incubate(mats, p, st):
    """Incubate: into the fridge (door closes), into an incubator, or on the bench under a lid while time passes."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    if p['place'] in ('fridge', 'incubator'):
        box, hinge, shelf = L.fridge('fridge', (0.0, 0.18, 0.0))
        if p['place'] == 'incubator':
            for o in box.children_recursive:
                if o.type == 'MESH' and o.data.materials and o.data.materials[0].name == 'fridge_white':
                    o.data.materials[0] = W.mat('incubator_steel', (0.78, 0.80, 0.83), 0.3, metal=0.6)
            bpy.data.objects['fridge_light'].data.color = (1.0, 0.82, 0.6)
        plate, cols = plate_with_state(mats, st, (0.0, 0.0, 0.0))
        if st.get('sealed'):
            film_root, film, _ = L.seal_film('seal', plate)
            film_root.location = (-L.PLATE[0] / 2 - 0.002, 0.0, H + 0.0003)
        on_shelf = Vector((0.0, 0.18 - 0.02, shelf + 0.004))
        outside = Vector((0.16, -0.10, 0.10))
        ease_keys(plate, {1: outside, f(0.08): outside, f(0.40): on_shelf + Vector((0, -0.12, 0.02)), f(0.52): on_shelf,
                          frames: on_shelf})
        hand = W.hand('handR', mats, 'hold', 1)
        hand.rotation_mode = 'QUATERNION'
        hand.rotation_quaternion = Quaternion((0, 0, 1), math.radians(180))      # from the right, fingers to the plate
        grip = Vector((L.PLATE[0] / 2 + 0.075, 0.0, H + 0.012))
        ease_keys(hand, {1: outside + grip, f(0.08): outside + grip, f(0.40): on_shelf + Vector((0, -0.12, 0.02)) + grip,
                         f(0.52): on_shelf + grip, f(0.58): on_shelf + grip + Vector((0.02, -0.02, 0.01)),
                         f(0.68): on_shelf + grip + Vector((0.20, -0.30, 0.05)), frames: on_shelf + grip + Vector((0.3, -0.4, 0.05))})
        hinge.rotation_mode = 'XYZ'
        for frame, a in ((1, -100), (f(0.62), -100), (f(0.86), 0), (frames, 0)):
            hinge.rotation_euler = (0, 0, math.radians(a))
            hinge.keyframe_insert('rotation_euler', frame=frame)
        inside = fit([(-0.2, 0.0, 0.05), (0.25, -0.12, 0.05), (0.2, 0.18, 0.45), (-0.2, 0.18, 0.40)], -95, 14, 40.0, 1.05)
        closed = fit([(-0.25, -0.02, 0.0), (0.25, -0.02, 0.0), (0.25, 0.0, 0.58), (-0.25, 0.0, 0.58)], -100, 12, 40.0, 1.25)
        camera_keys({1: inside, f(0.58): inside, f(0.85): closed, frames: closed}, lens=40.0, fstop=8.0)
        anchor = [(0.0, -0.04, 0.48)]
    else:
        plate, cols = plate_with_state(mats, st)
        lid = L.lid('lid', plate)
        lid.location = (0, 0, H + 0.0005)
        timer, digits = L.lab_timer('timer', timer_text(p['duration']), (0.115, -0.01, 0.0))
        sweep =W.link(bpy.data.objects.new('time_light', bpy.data.lights.new('time_light', 'AREA')))
        sweep.data.energy, sweep.data.size, sweep.data.color = 60.0, 0.6, (1.0, 0.92, 0.80)
        for frame, x in ((1, -0.8), (frames, 0.8)):      # a warm light crosses the bench: time passing
            sweep.location = (x, -0.4, 0.9)
            sweep.keyframe_insert('location', frame=frame)
        c = sweep.constraints.new('TRACK_TO')
        c.target, c.track_axis, c.up_axis = plate, 'TRACK_NEGATIVE_Z', 'UP_Y'
        pts = PLATE_CORNERS + [(0.16, 0.01, 0.06), (0.08, -0.03, 0.0)]
        camera_keys({1: fit(pts, -120, 38, 40.0, 1.2), frames: fit(pts, -70, 34, 40.0, 1.2)}, lens=40.0, fstop=8.0)
        anchor = [(0.0, -0.045, H)]
    return dict(frames=frames, meta=dict(anchor_xy=tracked(anchor, frames), duration=p['duration'], temperature=p['temperature'],
                                         clock=[round(min(1.0, max(0.0, (i - frames * 0.15) / (frames * 0.7))), 3)
                                                for i in range(frames)]))


def discard_liquid(mats, p, st):
    """Discard the liquid: the plate is turned over above a waste basin with a firm flick; the wells empty."""
    frames = st['frames']
    rnd = random.Random(31)
    f = lambda s: at(frames, s)
    basin = L.waste_basin('basin', (0.0, 0.03, 0.0))
    pivot = W.link(bpy.data.objects.new('plate_pivot', None))
    plate, cols = plate_with_state(mats, st)
    plate.parent = pivot
    plate.location = (0, 0, -H / 2)
    pivot.rotation_mode = 'XYZ'
    above = Vector((0.0, 0.03, 0.11))
    ease_keys(pivot, {1: Vector((0.06, -0.08, H / 2)), f(0.10): Vector((0.06, -0.08, H / 2)), f(0.28): above,
                      f(0.62): above, f(0.66): above - Vector((0, 0, 0.03)), f(0.70): above, f(0.86): above + Vector((0.04, -0.06, 0)),
                      frames: Vector((0.06, -0.08, H / 2))})
    for frame, a in ((1, 0), (f(0.28), 0), (f(0.40), 180), (f(0.72), 180), (f(0.88), 0), (frames, 0)):
        pivot.rotation_euler = (math.radians(a), 0, 0)
        pivot.keyframe_insert('rotation_euler', frame=frame)
    for c, col in enumerate(cols):
        level(col, {1: col.scale.z, f(0.38): col.scale.z, f(0.47 + 0.005 * c): 0.0001})
    drop_mat = L.liquid_mat(st.get('plate_color', 'clear'), 0.9)
    for i in range(36):
        d = W.mesh_object(f'drop{i}', W.lathe(f'drop{i}', [(0.0, 0.0), (0.0016, 0.001), (0.0012, 0.0035), (0.0, 0.005)], 10), [drop_mat])
        x, y = rnd.uniform(-0.055, 0.055), rnd.uniform(-0.035, 0.035)
        t0 = f(0.40) + rnd.randint(0, 14)
        start = above + Vector((x, y, -0.012))
        for frame in range(1, frames + 1):
            if frame < t0:
                d.location = (0, 0, -1.0)
            else:
                t = (frame - t0) / 30.0
                z = start.z - 4.9 * t * t
                d.location = (start.x, start.y, max(0.012, z)) if z > 0.012 else (0, 0, -1.0)
            d.keyframe_insert('location', frame=frame)
    hand = W.hand('handR', mats, 'hold', 1)
    hand.parent = pivot
    hand.rotation_mode = 'QUATERNION'
    hand.rotation_quaternion = Quaternion((0, 0, 1), math.radians(180))
    hand.location = (L.PLATE[0] / 2 + 0.072, 0.0, 0.004)
    pts = [(-0.11, -0.05, 0.0), (0.11, 0.08, 0.0), (-0.08, 0.03, 0.17), (0.18, 0.03, 0.17), (0.06, -0.08, 0.0)]
    camera_keys({1: fit(pts, -110, 26, 40.0, 1.3), frames: fit(pts, -95, 24, 40.0, 1.3)}, lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -0.05, 0.02)], frames)))


def wash_plate(mats, p, st):
    """Wash the plate in an automated plate washer: the manifold sweeps the plate, dispensing wash buffer into each
    column and aspirating it again, for the given number of cycles."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    root, carriage, manifold, deck = L.washer('washer', (0.0, 0.0, 0.0))
    st = dict(st, plate_cols=0)
    plate, cols = plate_with_state(mats, st, name='plate')
    plate.parent = carriage
    plate.location = (0, 0, 0.006)
    for col in cols:
        L.set_liquid(col, 'wash')
    n = p['cycles']
    first, last = 0.10, 0.92
    per = (last - first) / n
    xs = [L.well_xy(0, c)[0] for c in range(L.COLS)]
    keys, cycle = {1: Vector((xs[0] - 0.03, -0.02, manifold.location.z))}, []
    for k in range(n):
        a = first + k * per
        for c in range(L.COLS):
            s0 = a + per * 0.5 * c / L.COLS
            s1 = a + per * 0.5 + per * 0.45 * (L.COLS - 1 - c) / L.COLS
            keys[f(s0)] = Vector((xs[c], -0.02, manifold.location.z))
            keys[f(s1)] = Vector((xs[c], -0.02, manifold.location.z))
            level(cols[c], {f(s0): 0.0001, f(s0 + per * 0.04): visible_fill(1.0), f(s1): visible_fill(1.0),
                            f(s1 + per * 0.03): 0.0001})
    keys[frames] = Vector((xs[-1] + 0.03, -0.02, manifold.location.z))
    ease_keys(manifold, keys)
    for i in range(frames):
        cycle.append(min(n, 1 + int(max(0.0, (i / max(1, frames - 1)) - first) / per)))
    pts = [(x, y, 0.076 + z) for x, y, z in PLATE_CORNERS] + [(0.0, 0.07, 0.25), (-0.18, -0.1, 0.0)]
    camera_keys({1: fit(pts, -110, 34, 40.0, 1.1), frames: fit([(x, y - 0.02, 0.076 + z) for x, y, z in PLATE_CORNERS], -95, 52, 40.0, 1.35)},
                lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(cycle=cycle, total=n, volume_ul=p['volume_ul'],
                                         anchor_xy=tracked([(0.0, -0.065, 0.09)], frames)))


def blot_plate(mats, p, st):
    """Blot the plate dry: the plate is turned over and tapped firmly on paper towels, leaving damp marks."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    towels, top = L.paper_towels('towels', (0.0, 0.0, 0.0))
    pivot = W.link(bpy.data.objects.new('plate_pivot', None))
    plate, cols = plate_with_state(mats, dict(st, plate_cols=0))
    plate.parent = pivot
    plate.location = (0, 0, -H / 2)
    pivot.rotation_mode = 'XYZ'
    down = Vector((0.0, 0.0, top + H / 2 + 0.0005))
    keys = {1: Vector((0.05, -0.10, 0.09)), f(0.12): Vector((0.02, -0.05, 0.10)), f(0.26): down + Vector((0, 0, 0.03))}
    taps = []
    for k in range(p['taps']):
        a = 0.30 + k * 0.16
        keys[f(a)] = down + Vector((0, 0, 0.03))
        keys[f(a + 0.05)] = down
        keys[f(a + 0.09)] = down + Vector((0, 0, 0.03))
        taps.append(f(a + 0.05))
    keys[f(0.86)] = Vector((0.03, -0.06, 0.10))
    keys[frames] = Vector((0.06, -0.10, 0.08))
    ease_keys(pivot, keys)
    for frame, a in ((1, 0), (f(0.12), 0), (f(0.24), 180), (f(0.82), 180), (f(0.94), 0), (frames, 0)):
        pivot.rotation_euler = (math.radians(a), 0, 0)
        pivot.keyframe_insert('rotation_euler', frame=frame)
    wet = W.mat('damp', (0.80, 0.84, 0.90), 0.6, alpha=0.0)
    alpha = wet.node_tree.nodes['Principled BSDF'].inputs['Alpha']
    for frame, a in ((1, 0.0), (taps[0], 0.0), (taps[0] + 2, 0.35), (taps[-1] + 2, 0.7), (frames, 0.7)):
        alpha.default_value = a
        alpha.keyframe_insert('default_value', frame=frame)
    for rw in range(L.ROWS):
        for c in range(L.COLS):
            x, y = L.well_xy(rw, c)
            spot = W.mesh_object(f'spot{rw}{c}', W.lathe('spot', [(0.0, 0.0), (0.0036, 0.0), (0.0, 0.0002)], 12), [wet])
            spot.location = (x, -y, top + 0.0002)                 # mirrored: the plate is face down
    hand = W.hand('handR', mats, 'hold', 1)
    hand.parent = pivot
    hand.rotation_mode = 'QUATERNION'
    hand.rotation_quaternion = Quaternion((0, 0, 1), math.radians(180))
    hand.location = (L.PLATE[0] / 2 + 0.072, 0.0, 0.004)
    pts = [(-0.11, -0.08, 0.0), (0.09, 0.08, 0.0), (-0.03, 0.0, 0.07)]
    camera_keys({1: fit(pts, -120, 30, 40.0, 1.25, aim=(-0.01, 0.0, 0.02)), frames: fit(pts, -105, 42, 40.0, 1.3, aim=(-0.01, 0.0, 0.01))},
                lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -0.08, 0.01)], frames)))


TEMPLATES = dict(prepare_solution=prepare_solution, fill_plate=fill_plate, seal_plate=seal_plate, incubate=incubate,
                 discard_liquid=discard_liquid, wash_plate=wash_plate, blot_plate=blot_plate)
