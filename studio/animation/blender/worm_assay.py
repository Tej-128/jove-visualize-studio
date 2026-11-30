"""Worm assay family (C. elegans on agar plates: washing, transfers, conditioning, chemotaxis): behaviour templates for
the 3D engine, built from the shared world (gloved hand, bench, pipettes, tubes, incubator) plus a 60 mm petri dish
with agar, worms, parafilm, a lint-free wipe, forceps and a stereo microscope.

Templates are length-agnostic (actions scheduled as shares of the shot). Continuity across shots arrives in `st`:
dish_marked (IA, T and S points drawn), dish_square (parafilm square at IA), worms_at ('spread', 'S', 'none').
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

import lab_props as L
import world as W
from fly_assay import camera_keys
from plate_assay import at, ease_keys, fit, hand_holding, press, tracked

R_DISH, H_DISH = 0.030, 0.012           # 60 mm dish
AGAR_TOP = 0.0075
POINTS = {'IA': (-0.018, 0.0), 'T': (0.018, 0.0), 'S': (0.0, 0.0)}


# ---------------------------------------------------------------- materials and props

def agar_mat():
    return W.mat('agar', (0.93, 0.89, 0.76), 0.32, sss=0.12, coat=0.45)


def ink_mat():
    return W.mat('marker_ink', (0.07, 0.08, 0.12), 0.5)


def worm_mat():
    return W.mat('worm', (0.60, 0.55, 0.47), 0.35, sss=0.25, coat=0.3)


def worm_mesh():
    me = bpy.data.meshes.get('worm_mesh')
    if me:
        return me
    bm = bmesh.new()
    n, rings = 14, 8
    length, radius = 0.0046, 0.00026
    prev = None
    for i in range(n + 1):
        t = i / n
        x = (t - 0.5) * length
        y = 0.00045 * math.sin(t * math.pi * 2.2)
        dy = 0.00045 * math.cos(t * math.pi * 2.2) * math.pi * 2.2 / length
        tangent = Vector((1.0, dy, 0.0)).normalized()
        side = Vector((-tangent.y, tangent.x, 0.0))
        r = radius * (0.35 + 0.65 * math.sin(math.pi * min(1.0, max(0.0, t * 1.02))) ** 0.5)
        ring = [bm.verts.new(Vector((x, y, radius)) + side * r * math.cos(a) + Vector((0, 0, 1)) * r * math.sin(a))
                for a in (k * 2 * math.pi / rings for k in range(rings))]
        if prev:
            for k in range(rings):
                bm.faces.new((prev[k], prev[(k + 1) % rings], ring[(k + 1) % rings], ring[k]))
        prev = ring
    me = bpy.data.meshes.new('worm_mesh')
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(worm_mat())
    return me


def worms(name, parent, centers, frames, seed=3, z=AGAR_TOP + 0.00005, scale=1.0):
    """Worms lying on the agar at the given (x, y, spread) centres; each one wriggles a little."""
    rnd = random.Random(seed)
    me = worm_mesh()
    out = []
    for c, (cx, cy, spread, count) in enumerate(centers):
        for i in range(count):
            a, d = rnd.uniform(0, 2 * math.pi), spread * math.sqrt(rnd.random())
            w = W.link(bpy.data.objects.new(f'{name}_{c}_{i}', me), parent)
            w.location = (cx + d * math.cos(a), cy + d * math.sin(a), z)
            w.scale = (scale, scale, scale)
            base, phase, amp = rnd.uniform(0, 2 * math.pi), rnd.uniform(0, 6.28), rnd.uniform(0.25, 0.55)
            for f in range(1, frames + 1, 8):
                w.rotation_euler = (0, 0, base + amp * math.sin(phase + f * 0.12))
                w.keyframe_insert('rotation_euler', frame=f)
            out.append(w)
    return out


def dish(name, mats, location=(0, 0, 0), lid=True, st=None, frames=1, worms_at=None, parent=None):
    """60 mm petri dish with agar; marks, parafilm square and worms as the protocol has left it. Returns dict."""
    st = st or {}
    root = W.link(bpy.data.objects.new(name, None), parent)
    root.location = location
    wall = [(0.0, 0.0), (R_DISH, 0.0), (R_DISH, H_DISH), (R_DISH - 0.0008, H_DISH), (R_DISH - 0.0008, 0.001), (0.0, 0.001)]
    W.mesh_object(name + '_base', W.lathe(name + '_base', wall, 72), [mats['clear']], root)
    W.mesh_object(name + '_agar', W.lathe(name + '_agar', [(0.0, 0.001), (R_DISH - 0.0009, 0.001),
                                                           (R_DISH - 0.0009, AGAR_TOP), (0.0, AGAR_TOP)], 72),
                  [agar_mat()], root)
    out = dict(root=root, lid=None, marks=[], square=None, worms=[])
    if lid:
        lp = [(0.0, H_DISH + 0.0012), (R_DISH + 0.0012, H_DISH + 0.0012), (R_DISH + 0.0012, H_DISH - 0.0068),
              (R_DISH + 0.0004, H_DISH - 0.0068), (R_DISH + 0.0004, H_DISH + 0.0004), (0.0, H_DISH + 0.0004)]
        out['lid'] = W.mesh_object(name + '_lid', W.lathe(name + '_lid', lp, 72), [mats['clear']], root)
    if st.get('dish_marked'):
        out['marks'] = marks(name, root)
    if st.get('dish_square'):
        out['square'] = square(name, root, POINTS['IA'])
    where = worms_at if worms_at is not None else st.get('worms_at', 'none')
    if where == 'spread':
        out['worms'] = worms(name + '_worm', root, [(0, 0, R_DISH - 0.006, 34)], frames)
    elif where == 'S':
        out['worms'] = worms(name + '_worm', root, [(0, 0, 0.0035, 26)], frames)
    elif where == 'chemotaxis':
        out['worms'] = worms(name + '_worm', root, [(*POINTS['IA'], 0.007, 30), (*POINTS['T'], 0.007, 7),
                                                    (0.0, 0.0, 0.004, 6), (0.0, 0.012, 0.01, 6)], frames)
    return out


def marks(name, parent):
    """Marker points on the plate: a ring for S at the centre, dots for IA and T, a line between them."""
    ink, z = ink_mat(), AGAR_TOP + 0.00003
    out = []
    ring = W.mesh_object(name + '_S', W.lathe(name + '_S', [(0.0036, z), (0.0042, z), (0.0042, z + 0.00004),
                                                            (0.0036, z + 0.00004)], 48), [ink], parent)
    out.append(ring)
    for key in ('IA', 'T'):
        x, y = POINTS[key]
        dot = W.mesh_object(f'{name}_{key}', W.lathe(f'{name}_{key}', [(0.0, z), (0.0013, z), (0.0013, z + 0.00004),
                                                                       (0.0, z + 0.00004)], 24), [ink], parent)
        dot.location = (x, y, 0)
        out.append(dot)
    for k, (sx, sy) in enumerate(((0.052, 0.0003), (0.0003, 0.052))):
        out.append(W.box(f'{name}_cross{k}', (sx, sy, 0.00003), 0.0, [ink], parent, (0, 0, z)))
    return out


def square(name, parent, xy):
    film = W.mat('parafilm', (0.95, 0.95, 0.93), 0.35, alpha=0.75, coat=0.4)
    return W.box(name + '_square', (0.007, 0.007, 0.0002), 0.0, [film], parent, (xy[0], xy[1], AGAR_TOP + 0.0001))


def droplet(name, parent, location, color='clear', r=0.0018):
    """A drop of liquid on a surface: a flattened sphere, origin at its base so scaling makes it grow."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=r)
    bmesh.ops.scale(bm, vec=(1, 1, 0.45), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0, 0, r * 0.3), verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    d = W.mesh_object(name, me, [L.liquid_mat(color, 0.6)], parent)
    d.location = location
    return d


def grow(obj, keys, flat=False):
    """{frame: size} scale keys (0 hides the object). flat: a liquid spreading out grows wider but thinner, not taller."""
    for f, s in sorted(keys.items()):
        s = max(s, 0.0001)
        obj.scale = (s, s, s ** -0.5) if flat and s > 1.0 else (s, s, s)
        obj.keyframe_insert('scale', frame=f)
        obj.hide_render = s < 0.01
        obj.keyframe_insert('hide_render', frame=f)


def wipe(name):
    """A small folded lint-free wipe."""
    tissue = W.mat('wipe', (0.97, 0.97, 0.96), 0.9, sheen=0.5, bump=(700.0, 0.3))
    root = W.link(bpy.data.objects.new(name, None))
    W.box(name + '_a', (0.018, 0.012, 0.0006), 0.0006, [tissue], root, (0, 0.006, 0))
    tip = W.box(name + '_tip', (0.006, 0.004, 0.0006), 0.0004, [tissue], root, (0, -0.002, -0.004))
    tip.rotation_euler = (math.radians(-55), 0, 0)
    return root


def forceps(name):
    steel = W.mat('steel', (0.80, 0.81, 0.83), 0.25, metal=0.9)
    root = W.link(bpy.data.objects.new(name, None))
    for s in (-1, 1):
        arm = W.box(f'{name}_{s}', (0.0012, 0.0025, 0.10), 0.0004, [steel], root, (s * 0.0012, 0, 0.05))
        arm.rotation_euler = (0, math.radians(-s * 1.2), 0)
    return root


def microscope(name, location=(0, 0, 0)):
    """Stereo microscope: base with a lit stage, pillar, focus arm, head with two eyepieces. Returns (root, stage_z)."""
    # a grey body and the black side of the stage plate, so a white dish on the stage stands out
    body = W.mat('scope_white', (0.42, 0.44, 0.48), 0.35, coat=0.3)
    dark = W.mat('scope_dark', (0.12, 0.13, 0.15), 0.4)
    glow = W.mat('scope_light', (0.08, 0.08, 0.09), 0.25, coat=0.5)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_base', (0.15, 0.17, 0.028), 0.004, [body], root, (0, 0.01, 0.014))
    W.mesh_object(name + '_stage', W.lathe(name + '_stage', [(0.0, 0.028), (0.045, 0.028), (0.045, 0.0295), (0.0, 0.0295)], 48),
                  [glow], root)
    W.rod(name + '_pillar', 0.009, 0.26, dark, root).location = (0, 0.08, 0.028)
    W.box(name + '_arm', (0.05, 0.10, 0.04), 0.004, [body], root, (0, 0.035, 0.20))
    head = W.box(name + '_head', (0.07, 0.07, 0.05), 0.006, [body], root, (0, 0.0, 0.235))
    W.rod(name + '_obj', 0.016, 0.03, dark, root).location = (0, 0.0, 0.18)
    for s in (-1, 1):
        ep = W.rod(f'{name}_eye{s}', 0.008, 0.07, dark, head)
        ep.location = (s * 0.016, 0.01, 0.02)
        ep.rotation_euler = (math.radians(-35), 0, 0)
    return root, 0.0295


def pipette(mats, grip=0.17):
    pip, plunger = L.single_pipette('pipette')
    pip.rotation_mode = 'XYZ'
    hand_holding(pip, mats, (0.0, 0.0, grip))
    return pip, plunger


def tube(mats, location, level=0.6, pellet=0, name='tube', open_cap=True):
    """1.5 mL tube; liquid level 0..1 (scale), an optional worm pellet at the bottom, lid hinged open."""
    root = L.microtube(name, mats, 'clear', location)
    liq = bpy.data.objects[name + '_liq']
    liq.scale = (1, 1, max(0.0001, level))
    if open_cap:
        bpy.data.objects.remove(bpy.data.objects[name + '_cap'], do_unlink=True)
    if pellet:
        worms(name + '_pellet', root, [(0, 0, 0.0011, pellet)], 1, z=0.0016, scale=0.45)
    return root, liq


def tube_level(liq, keys):
    for f, v in sorted(keys.items()):
        liq.scale = (1, 1, max(0.0001, v))
        liq.keyframe_insert('scale', frame=f)


def dish_shot(dish_points, azimuth=-95, elevation=48, lens=50.0, margin=1.25):
    return fit(dish_points, azimuth, elevation, lens, margin)


DISH_CORNERS = [(sx * R_DISH, sy * R_DISH, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, H_DISH)]


def labels(points, frames, keys=('IA', 'T', 'S')):
    return dict(label_xy=tracked([(POINTS[k][0], POINTS[k][1], AGAR_TOP) for k in keys], frames), labels=list(keys))


# ---------------------------------------------------------------- templates

def wash_off_plate(mats, p, st):
    """Wash worms off a culture plate: buffer is pipetted onto the agar, swirled over the worms, then drawn back up."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    d = dish('plate', mats, lid=False, st=dict(st, dish_marked=False, dish_square=False), frames=frames, worms_at='spread')
    pool = droplet('buffer_pool', d['root'], (0, 0, AGAR_TOP), 'clear', r=0.012)
    grow(pool, {1: 0.0, f(0.18): 0.0, f(0.38): 1.5, f(0.70): 1.5, f(0.88): 0.5, frames: 0.4})
    pip, plunger = pipette(mats)
    above = Vector((0.012, -0.004, AGAR_TOP + 0.003))
    ease_keys(pip, {1: above + Vector((0.05, -0.05, 0.10)), f(0.12): above + Vector((0, 0, 0.02)), f(0.18): above,
                    f(0.40): above, f(0.48): above + Vector((-0.010, 0.006, 0)), f(0.58): above + Vector((0.004, 0.010, 0)),
                    f(0.66): above + Vector((-0.004, -0.006, 0)), f(0.90): above, frames: above + Vector((0.04, -0.05, 0.10))})
    press(plunger, [(f(0.20), f(0.36)), (f(0.72), f(0.88))])
    for i, w in enumerate(d['worms'][::2]):                 # worms lift into the buffer and are drawn up
        w.keyframe_insert('location', frame=f(0.70))
        w.location = above + Vector((0, 0, 0.001))
        w.keyframe_insert('location', frame=f(0.84 + 0.002 * (i % 10)))
        w.hide_render = False
        w.keyframe_insert('hide_render', frame=f(0.84))
        w.hide_render = True
        w.keyframe_insert('hide_render', frame=f(0.86 + 0.002 * (i % 10)))
    a = dish_shot(DISH_CORNERS + [(0.02, -0.01, 0.12)], -100, 38, 45.0, 1.15)
    b = dish_shot(DISH_CORNERS, -92, 58, 50.0, 1.25)
    camera_keys({1: a, f(0.30): a, f(0.55): b, frames: b}, lens=50.0, fstop=6.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -R_DISH, 0.0)], frames)))


def transfer_to_tube(mats, p, st):
    """Transfer worms in buffer from the plate into a 1.5 mL tube with a pipette."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    d = dish('plate', mats, lid=False, st=dict(st, dish_marked=False, dish_square=False), frames=frames, worms_at='spread')
    pool = droplet('buffer_pool', d['root'], (0, 0, AGAR_TOP), 'clear', r=0.012)
    grow(pool, {1: 1.3, f(0.25): 1.3, f(0.35): 0.3, frames: 0.3})
    t_root, liq = tube(mats, (0.085, 0.01, 0.0), level=0.05, name='tube')
    rack = W.mat('rack_white', (0.95, 0.95, 0.94), 0.5)
    W.box('rack', (0.03, 0.03, 0.008), 0.002, [rack], None, (0.085, 0.01, 0.004))
    t_root.location = (0.085, 0.01, 0.004)
    pip, plunger = pipette(mats)
    in_dish = Vector((0.006, 0.0, AGAR_TOP + 0.002))
    mouth = Vector((0.085, 0.01, 0.004 + 0.036))
    ease_keys(pip, {1: in_dish + Vector((0.03, -0.04, 0.08)), f(0.12): in_dish + Vector((0, 0, 0.02)), f(0.18): in_dish,
                    f(0.34): in_dish, f(0.42): in_dish + Vector((0, 0, 0.05)), f(0.58): mouth + Vector((0, 0, 0.02)),
                    f(0.64): mouth - Vector((0, 0, 0.012)), f(0.86): mouth - Vector((0, 0, 0.012)),
                    frames: mouth + Vector((0.03, -0.05, 0.08))})
    press(plunger, [(f(0.18), f(0.34)), (f(0.66), f(0.82))])
    tube_level(liq, {1: 0.05, f(0.66): 0.05, f(0.82): 0.75, frames: 0.75})
    specks = worms('tube_worms', t_root, [(0, 0, 0.0022, 14)], frames, z=0.008, scale=0.45)
    for w in specks:
        for frame, hidden in ((1, True), (f(0.70), True), (f(0.74), False)):
            w.hide_render = hidden
            w.keyframe_insert('hide_render', frame=frame)
    pts = DISH_CORNERS + [(0.10, 0.02, 0.0), (0.085, 0.01, 0.06)]
    camera_keys({1: fit(pts, -100, 30, 40.0, 1.1), f(0.45): fit(pts, -100, 30, 40.0, 1.1),
                 f(0.62): fit([(0.07, -0.005, 0.0), (0.10, 0.025, 0.06)], -95, 22, 50.0, 1.3),
                 frames: fit([(0.07, -0.005, 0.0), (0.10, 0.025, 0.06)], -95, 22, 50.0, 1.3)}, lens=50.0, fstop=6.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.085, 0.0, 0.03)], frames)))


def wash_pellet(mats, p, st):
    """Worms settle to a pellet; the buffer above is drawn off and replaced, `cycles` times (and finally left low)."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    cycles, keep = int(p['cycles']), float(p['keep'])
    t_root, liq = tube(mats, (0, 0, 0.004), level=0.85, pellet=18, name='tube')
    rack = W.mat('rack_white', (0.95, 0.95, 0.94), 0.5)
    W.box('rack', (0.03, 0.03, 0.008), 0.002, [rack], None, (0, 0, 0.004))
    pip, plunger = pipette(mats)
    mouth = Vector((0, 0, 0.004 + 0.036))
    keys, levels, presses, cyc = {1: mouth + Vector((0.03, -0.04, 0.08))}, {1: 0.85}, [], []
    span = 0.86 / max(1, cycles)
    for c in range(cycles):
        a = 0.06 + c * span
        down, low = mouth - Vector((0, 0, 0.022)), keep if c == cycles - 1 else 0.18
        keys.update({f(a): mouth + Vector((0, 0, 0.01)), f(a + span * 0.15): down, f(a + span * 0.45): down,
                     f(a + span * 0.55): mouth + Vector((0, 0, 0.01))})
        presses.append((f(a + span * 0.1), f(a + span * 0.45)))
        levels.update({f(a + span * 0.15): 0.85 if c == 0 else 0.8, f(a + span * 0.45): low})
        if c < cycles - 1:
            keys[f(a + span * 0.75)] = mouth - Vector((0, 0, 0.004))
            presses.append((f(a + span * 0.62), f(a + span * 0.85)))
            levels[f(a + span * 0.85)] = 0.8
        cyc += [c + 1] * (f(a + span) - len(cyc))
    keys[frames] = mouth + Vector((0.03, -0.05, 0.08))
    ease_keys(pip, keys)
    press(plunger, presses)
    tube_level(liq, levels)
    cyc += [cycles] * (frames - len(cyc))
    shot = fit([(-0.02, -0.02, 0.0), (0.02, 0.02, 0.0), (0.0, 0.0, 0.07)], -95, 18, 50.0, 1.25)
    close = fit([(-0.012, -0.012, 0.01), (0.012, 0.012, 0.01), (0.0, 0.0, 0.05)], -92, 14, 60.0, 1.3)
    camera_keys({1: shot, f(0.2): close, frames: close}, lens=60.0, fstop=5.6)
    return dict(frames=frames, meta=dict(cycle=cyc[:frames], total=cycles, anchor_xy=tracked([(0.0, -0.01, 0.02)], frames)))


def spot_plate(mats, p, st):
    """Pipette drops onto the agar at named points (S, IA, T or the centre): worms in buffer, a reagent, or a drop on
    the parafilm square."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    d = dish('plate', mats, lid=False, st=st, frames=frames, worms_at='none' if p['content'] == 'worms' else None)
    targets = [t for t in p['points'] if t in POINTS] or ['S']
    pip, plunger = pipette(mats)
    keys, presses = {1: Vector((0.05, -0.06, 0.10))}, []
    span = 0.8 / len(targets)
    new_worms = []
    for i, name in enumerate(targets):
        x, y = POINTS[name]
        z = AGAR_TOP + (0.0004 if st.get('dish_square') and name == 'IA' else 0.0)
        a = 0.08 + i * span
        spot = Vector((x, y, z + 0.0025))
        keys.update({f(a): spot + Vector((0, 0, 0.02)), f(a + span * 0.25): spot, f(a + span * 0.6): spot,
                     f(a + span * 0.85): spot + Vector((0, 0, 0.02))})
        presses.append((f(a + span * 0.28), f(a + span * 0.58)))
        drop = droplet(f'drop_{name}', d['root'], (x, y, z), p['color'], r=0.0016)
        grow(drop, {1: 0.0, f(a + span * 0.3): 0.0, f(a + span * 0.55): 1.0, frames: 1.0})
        if p['content'] == 'worms':
            for w in worms(f'w_{name}', d['root'], [(x, y, 0.0018, 14)], frames, seed=7 + i):
                w.hide_render = True
                w.keyframe_insert('hide_render', frame=1)
                w.keyframe_insert('hide_render', frame=f(a + span * 0.4))
                w.hide_render = False
                w.keyframe_insert('hide_render', frame=f(a + span * 0.5))
                new_worms.append(w)
    keys[frames] = Vector((0.05, -0.06, 0.10))
    ease_keys(pip, keys)
    press(plunger, presses)
    a = dish_shot(DISH_CORNERS + [(0.0, 0.0, 0.08)], -100, 42, 45.0, 1.15)
    b = dish_shot(DISH_CORNERS, -90, 62, 50.0, 1.2)
    camera_keys({1: a, f(0.25): a, f(0.6): b, frames: b}, lens=50.0, fstop=6.0)
    meta = dict(anchor_xy=tracked([(POINTS[targets[0]][0], POINTS[targets[0]][1] - 0.004, AGAR_TOP)], frames))
    if st.get('dish_marked'):
        meta.update(labels(None, frames))
    return dict(frames=frames, meta=meta)


def wick_buffer(mats, p, st):
    """Dry off excess buffer: the corner of a lint-free wipe touches the drop and draws it up; the worms stay."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    where = st.get('worms_at') if st.get('worms_at') in ('S', 'spread') else 'S'
    base = 0.0
    if p['microscope']:                 # the microscope stands on the bench and the plate sits on its lit stage
        _, base = microscope('scope', (0.0, 0.0, 0.0))
    d = dish('plate', mats, lid=False, st=st, frames=frames, worms_at=where, location=(0, 0, base))
    x, y = POINTS['S'] if where == 'S' else (0.004, 0.0)
    drop = droplet('excess', d['root'], (x, y, AGAR_TOP), 'clear', r=0.0028)
    grow(drop, {1: 1.0, f(0.40): 1.0, f(0.62): 0.25, frames: 0.2})
    tissue = wipe('wipe')
    tool = forceps('wipe_forceps')
    tool.parent = tissue
    tool.location = (0.0, 0.010, 0.0)
    tool.rotation_euler = (math.radians(-60), 0, 0)
    touch = Vector((x + 0.0035, y - 0.001, base + AGAR_TOP + 0.004))
    ease_keys(tissue, {1: touch + Vector((0.04, -0.03, 0.06)), f(0.25): touch + Vector((0, 0, 0.01)), f(0.35): touch,
                       f(0.65): touch, f(0.78): touch + Vector((0.02, -0.02, 0.04)), frames: touch + Vector((0.05, -0.05, 0.08))})
    corners = [(cx, cy, cz + base) for cx, cy, cz in DISH_CORNERS]
    pts = corners + [(x + 0.03, y - 0.02, base + 0.05)]
    camera_keys({1: fit(pts, -110, 40, 45.0, 1.15), frames: fit(corners, -95, 55, 55.0, 1.1)}, lens=55.0, fstop=5.6)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(x, y - 0.006, base + AGAR_TOP)], frames)))


def seal_and_flip(mats, p, st):
    """Seal the plate with a stretch of parafilm wrapped round its rim, then turn it upside down onto the bench."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    pivot = W.link(bpy.data.objects.new('dish_pivot', None))
    pivot.location = (0, 0, H_DISH / 2)
    d = dish('plate', mats, lid=True, st=st, frames=frames, parent=pivot)
    d['root'].location = (0, 0, -H_DISH / 2)
    film = W.mat('parafilm', (0.95, 0.95, 0.93), 0.35, alpha=0.75, coat=0.4)
    band = W.mesh_object('parafilm_band', W.lathe('parafilm_band', [(R_DISH + 0.0015, H_DISH - 0.007), (R_DISH + 0.0015, H_DISH + 0.0005)], 72),
                         [film], d['root'])
    for frame, s in ((1, 0.0001), (f(0.12), 0.0001), (f(0.50), 1.0), (frames, 1.0)):
        band.scale = (1.0, 1.0, s)
        band.keyframe_insert('scale', frame=frame)
    strip = W.box('parafilm_strip', (0.006, 0.0004, 0.012), 0.0, [film], None, (0, 0, 0))   # band height, on the rim
    for i, frame in enumerate(range(f(0.12), f(0.52) + 1, max(1, (f(0.52) - f(0.12)) // 8))):
        a = math.radians(-90 + i * 45)
        strip.location = (math.cos(a) * (R_DISH + 0.004), math.sin(a) * (R_DISH + 0.004), H_DISH - 0.003)
        strip.rotation_euler = (0, 0, a + math.pi / 2)
        strip.keyframe_insert('location', frame=frame)
        strip.keyframe_insert('rotation_euler', frame=frame)
    for frame, hidden in ((1, True), (f(0.12), False), (f(0.52) + 1, True)):     # shown only while it is wrapped on
        strip.hide_render = hidden
        strip.keyframe_insert('hide_render', frame=frame)
    pivot.rotation_mode = 'XYZ'
    for frame, a, z in ((1, 0, H_DISH / 2), (f(0.62), 0, H_DISH / 2), (f(0.72), 90, 0.045), (f(0.84), 180, H_DISH / 2 + 0.001),
                        (frames, 180, H_DISH / 2 + 0.001)):
        pivot.rotation_euler = (math.radians(a), 0, 0)
        pivot.location = (0, 0, z)
        pivot.keyframe_insert('rotation_euler', frame=frame)
        pivot.keyframe_insert('location', frame=frame)
    pts = DISH_CORNERS + [(0.0, 0.0, 0.06)]
    camera_keys({1: fit(pts, -105, 30, 45.0, 1.2), f(0.55): fit(pts, -95, 24, 45.0, 1.2), frames: fit(pts, -80, 26, 45.0, 1.25)},
                lens=45.0, fstop=6.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -R_DISH, 0.0)], frames)))


def drop_on_lid(mats, p, st):
    """A drop of odorant is pipetted onto the inside of the plate's lid, then spread by tilting and turning the lid."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    d = dish('plate', mats, lid=False, st=st, frames=frames, location=(-0.045, 0.02, 0))
    lp = [(0.0, 0.0), (R_DISH + 0.0012, 0.0), (R_DISH + 0.0012, 0.008), (R_DISH + 0.0004, 0.008), (R_DISH + 0.0004, 0.0008),
          (0.0, 0.0008)]
    lid_root = W.link(bpy.data.objects.new('lid_pivot', None))
    lid_root.location = (0.03, -0.01, 0.0)
    W.mesh_object('lid_up', W.lathe('lid_up', lp, 72), [mats['clear']], lid_root)
    drop = droplet('odorant', lid_root, (0, 0, 0.0008), p['color'], r=0.0022)
    grow(drop, {1: 0.0, f(0.25): 0.0, f(0.40): 1.0, f(0.55): 1.0, f(0.85): 4.2, frames: 4.2}, flat=True)
    pip, plunger = pipette(mats)
    spot = Vector((0.03, -0.01, 0.004))
    ease_keys(pip, {1: spot + Vector((0.04, -0.05, 0.09)), f(0.15): spot + Vector((0, 0, 0.02)), f(0.25): spot,
                    f(0.42): spot, f(0.52): spot + Vector((0.05, -0.06, 0.10)), frames: spot + Vector((0.06, -0.08, 0.14))})
    press(plunger, [(f(0.26), f(0.40))])
    lid_root.rotation_mode = 'XYZ'
    for frame, tx, rz in ((1, 0, 0), (f(0.55), 0, 0), (f(0.65), 12, 60), (f(0.75), -10, 140), (f(0.85), 8, 220), (frames, 0, 250)):
        lid_root.rotation_euler = (math.radians(tx), 0, math.radians(rz))
        lid_root.location.z = (R_DISH + 0.0012) * math.sin(math.radians(abs(tx)))   # the low rim stays on the bench
        lid_root.keyframe_insert('rotation_euler', frame=frame)
        lid_root.keyframe_insert('location', frame=frame)
    pts = [(-0.08, -0.01, 0.0), (0.065, -0.045, 0.0), (0.065, 0.05, 0.0), (0.03, -0.01, 0.06)]
    camera_keys({1: fit(pts, -100, 40, 45.0, 1.1), f(0.45): fit([(0.0, -0.045, 0.0), (0.06, 0.025, 0.0)], -95, 50, 55.0, 1.2),
                 frames: fit([(0.0, -0.045, 0.0), (0.06, 0.025, 0.0)], -95, 50, 55.0, 1.2)}, lens=55.0, fstop=6.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.03, -0.045, 0.0)], frames)))


def incubate_plates(mats, p, st):
    """A stack of sealed, upside-down plates goes into the incubator; the door closes while time passes."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    box, hinge, shelf = L.fridge('incubator', (0.0, 0.18, 0.0))
    for o in box.children_recursive:
        if o.type == 'MESH' and o.data.materials and o.data.materials[0].name == 'fridge_white':
            o.data.materials[0] = W.mat('incubator_steel', (0.78, 0.80, 0.83), 0.3, metal=0.6)
    if bpy.data.objects.get('fridge_light'):
        bpy.data.objects['fridge_light'].data.color = (1.0, 0.85, 0.65)
    stack = W.link(bpy.data.objects.new('stack', None))
    for i in range(int(p['plates'])):
        d = dish(f'plate{i}', mats, lid=True, st=dict(st, worms_at='none'), frames=frames, parent=stack)
        d['root'].location = (0, 0, i * (H_DISH + 0.0015) + H_DISH + 0.0012)
        d['root'].rotation_euler = (math.pi, 0, 0)
    on_shelf = Vector((0.0, 0.16, shelf + 0.002))
    outside = Vector((0.16, -0.10, 0.10))
    ease_keys(stack, {1: outside, f(0.08): outside, f(0.40): on_shelf + Vector((0, -0.12, 0.02)), f(0.52): on_shelf, frames: on_shelf})
    hand = W.hand('handR', mats, 'hold', 1)
    hand.rotation_mode = 'QUATERNION'
    hand.rotation_quaternion = Quaternion((0, 0, 1), math.radians(180))
    grip = Vector((R_DISH + 0.06, 0.0, 0.02))
    ease_keys(hand, {1: outside + grip, f(0.08): outside + grip, f(0.40): on_shelf + Vector((0, -0.12, 0.02)) + grip,
                     f(0.52): on_shelf + grip, f(0.66): on_shelf + grip + Vector((0.2, -0.3, 0.05)), frames: on_shelf + grip + Vector((0.3, -0.4, 0.05))})
    hinge.rotation_mode = 'XYZ'
    for frame, a in ((1, -100), (f(0.62), -100), (f(0.86), 0), (frames, 0)):
        hinge.rotation_euler = (0, 0, math.radians(a))
        hinge.keyframe_insert('rotation_euler', frame=frame)
    near = fit([outside + Vector((-0.05, -0.05, -0.02)), outside + Vector((0.05, 0.05, 0.06)), on_shelf + Vector((-0.06, -0.04, 0.0)),
                on_shelf + Vector((0.06, 0.04, 0.06))], -100, 22, 40.0, 1.1)
    closed = fit([(-0.25, -0.02, 0.0), (0.25, -0.02, 0.0), (0.25, 0.0, 0.58), (-0.25, 0.0, 0.58)], -100, 12, 40.0, 1.25)
    camera_keys({1: near, f(0.58): near, f(0.85): closed, frames: closed}, lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -0.04, 0.48)], frames), duration=p['duration'],
                                         temperature=p['temperature'],
                                         clock=[round(min(1.0, max(0.0, (i - frames * 0.15) / (frames * 0.7))), 3) for i in range(frames)]))


def mark_plate(mats, p, st):
    """Mark the assay plate: a marker draws the start ring S at the centre and the IA and T points either side."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    d = dish('plate', mats, lid=False, st=dict(st, dish_marked=False), frames=frames)
    drawn = marks('plate', d['root'])
    pen = W.marker('pen', mats)
    order = [('S', drawn[0]), ('IA', drawn[1]), ('T', drawn[2]), ('line', drawn[3])]
    keys = {1: Vector((0.05, -0.06, 0.08))}
    for i, (name, obj) in enumerate(order):
        a = 0.08 + i * 0.2
        x, y = POINTS.get(name, (0.0, -0.010))
        tip = Vector((x, y, AGAR_TOP + 0.0006))
        keys.update({f(a): tip + Vector((0, 0, 0.01)), f(a + 0.05): tip, f(a + 0.13): tip + Vector((0.001, 0.001, 0)),
                     f(a + 0.18): tip + Vector((0, 0, 0.012))})
        grow(obj, {1: 0.0, f(a + 0.05): 0.0, f(a + 0.13): 1.0, frames: 1.0})
    keys[frames] = Vector((0.06, -0.07, 0.09))
    ease_keys(pen, keys)
    camera_keys({1: dish_shot(DISH_CORNERS + [(0, 0, 0.06)], -100, 45, 45.0, 1.15), frames: dish_shot(DISH_CORNERS, -90, 65, 50.0, 1.15)},
                lens=50.0, fstop=6.0)
    return dict(frames=frames, meta=labels(None, frames))


def place_square(mats, p, st):
    """Forceps lay a small square of parafilm on the agar at the IA point."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    d = dish('plate', mats, lid=False, st=dict(st, dish_square=False), frames=frames)
    sq = square('plate', None, (0, 0))
    tool = forceps('forceps')
    target = Vector((POINTS['IA'][0], POINTS['IA'][1], AGAR_TOP + 0.0001))
    start = Vector((0.06, -0.05, 0.05))
    for frame, pos in ((1, start), (f(0.15), start), (f(0.45), target + Vector((0, 0, 0.006))), (f(0.55), target), (frames, target)):
        sq.location = pos
        sq.keyframe_insert('location', frame=frame)
    ease_keys(tool, {1: start + Vector((0, 0, 0.002)), f(0.15): start + Vector((0, 0, 0.002)), f(0.45): target + Vector((0, 0, 0.008)),
                     f(0.55): target + Vector((0, 0, 0.002)), f(0.70): target + Vector((0.02, -0.02, 0.04)), frames: start + Vector((0.03, -0.02, 0.06))})
    camera_keys({1: fit(DISH_CORNERS + [(0.06, -0.05, 0.05)], -100, 40, 45.0, 1.15), frames: dish_shot(DISH_CORNERS, -90, 60, 50.0, 1.15)},
                lens=50.0, fstop=6.0)
    meta = dict(anchor_xy=tracked([(POINTS['IA'][0], POINTS['IA'][1] - 0.006, AGAR_TOP)], frames))
    if st.get('dish_marked'):
        meta.update(labels(None, frames))
    return dict(frames=frames, meta=meta)


def count_worms(mats, p, st):
    """Count under the microscope: the plate sits on the lit stage, then the view through the eyepiece shows where the
    worms went; each point is labelled for counting."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    scope, stage = microscope('scope', (0.0, 0.0, 0.0))
    d = dish('plate', mats, lid=False, st=dict(st, dish_marked=True), frames=frames, worms_at='chemotaxis',
             location=(0, 0, stage))
    wide = fit([(-0.08, -0.08, 0.0), (0.08, 0.1, 0.0), (0.0, 0.05, 0.30)], -105, 22, 40.0, 1.1)
    top = (( 0.0, -0.002, stage + 0.13), (0.0, 0.0, stage))
    camera_keys({1: wide, f(0.28): wide, f(0.42): top, frames: top}, lens=50.0, fstop=8.0)
    pts = [(POINTS[k][0], POINTS[k][1], stage + AGAR_TOP) for k in ('IA', 'T', 'S')]
    return dict(frames=frames, meta=dict(label_xy=tracked(pts, frames), labels=['IA', 'T', 'S']))


TEMPLATES = dict(wash_off_plate=wash_off_plate, transfer_to_tube=transfer_to_tube, wash_pellet=wash_pellet,
                 spot_plate=spot_plate, wick_buffer=wick_buffer, seal_and_flip=seal_and_flip, drop_on_lid=drop_on_lid,
                 incubate_plates=incubate_plates, mark_plate=mark_plate, place_square=place_square,
                 count_worms=count_worms)
