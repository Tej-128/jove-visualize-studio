"""Tube chemistry family (antibody conjugation, chelator coupling, radiolabelling, purification): behaviour templates for
the 3D engine, built from the shared world (gloved hand, bench, pipettes, microtubes) plus a vortex mixer, an ultrasonic
bath, a heated shaker, a desalting column on a stand, a UV-vis spectrophotometer, a centrifuge with a centrifugal filter,
a freezer, pH strips, and radiation shielding (lead L-block, lead pig, dose calibrator).

Templates are length-agnostic (actions scheduled as shares of the shot). Continuity across shots arrives in `st`:
tube_color and tube_level (what the reaction tube holds at the start of the shot) and radio (once a radioisotope is in
the tube, the work happens in front of a lead shield).
"""
import math
import random
import re

import bmesh
import bpy
from mathutils import Quaternion, Vector

import lab_props as L
import world as W
from fly_assay import camera_keys
from plate_assay import at, ease_keys, fit, hand_holding, press, tracked
from worm_assay import droplet, grow, pipette

RIM = 0.038                 # microtube rim above its base
RACK_Z = 0.012              # top of a tube rack
SEAT = 0.002                # a tube's base inside a rack hole
LIQ_H = 0.016               # microtube liquid height at scale 1
BUFFERS = ('clear', 'wash', 'white')


# ---------------------------------------------------------------- small helpers

def rgb(name):
    return L.REAGENT.get(name, L.REAGENT['clear'])


def colour_name(value, fallback='clear'):
    v = str(value or '').strip().lower()
    return v if v in L.REAGENT else fallback


def mixed(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def key_colour(material, keys):
    socket = material.node_tree.nodes['Principled BSDF'].inputs['Base Color']
    for f, c in sorted(keys.items()):
        socket.default_value = W.lin(c)
        socket.keyframe_insert('default_value', frame=f)


def fill(liq, keys):
    """Liquid level (Z scale) keys {frame: level}; an empty container shows no liquid."""
    for f, v in sorted(keys.items()):
        liq.scale = (1.0, 1.0, max(0.0001, v))
        liq.keyframe_insert('scale', frame=f)
        liq.hide_render = v < 0.01
        liq.keyframe_insert('hide_render', frame=f)


def visible(root, keys):
    """Show or hide an object and everything under it: {frame: True/False}."""
    objs = [root] + list(root.children_recursive)
    for f, on in sorted(keys.items()):
        for o in objs:
            if o.type in ('MESH', 'FONT', 'CURVE'):
                o.hide_render = not on
                o.keyframe_insert('hide_render', frame=f)


def glow_mat(name, color, strength=1.5):
    m = W.mat(name, color, 0.4)
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Emission Color'].default_value = W.lin(color)
    b.inputs['Emission Strength'].default_value = strength
    return m


def label(name, body, size, parent=None, location=(0, 0, 0), color=(0.06, 0.06, 0.07), glow=0.0, align='CENTER',
          rotation=(math.radians(90), 0, 0)):
    """Flat text standing up and facing the camera (-Y) by default."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body, cu.size, cu.align_x, cu.align_y = body, size, align, 'CENTER'
    ob = W.link(bpy.data.objects.new(name, cu), parent)
    ob.data.materials.append(glow_mat(f'ink_{name}', color, glow) if glow else W.mat(f'ink_{name}', color, 0.4))
    ob.location, ob.rotation_euler = location, rotation
    return ob


def disc(name, r, z, material, parent=None, location=(0, 0, 0), segments=32):
    d = W.mesh_object(name, W.lathe(name, [(0.0, z), (r, z)], segments), [material], parent)
    d.location = location
    return d


def shake(obj, start, end, amp=0.0008, period=4):
    """Orbital shaking: a small fast circle from frame start to end, then back to rest."""
    base = obj.location.copy()
    obj.keyframe_insert('location', frame=start)
    for fr in range(start + 1, end):
        a = 2 * math.pi * (fr - start) / period
        obj.location = base + Vector((amp * math.cos(a), amp * math.sin(a), 0.0))
        obj.keyframe_insert('location', frame=fr)
    obj.location = base
    obj.keyframe_insert('location', frame=end)


def parse_ph(text, default=7.0):
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)', str(text or ''))
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.search(r'(\d+(?:\.\d+)?)', str(text or ''))
    return float(m.group(1)) if m else default


PH_SCALE = [(4, (0.95, 0.42, 0.18)), (5, (0.98, 0.62, 0.18)), (6, (0.96, 0.84, 0.22)), (7, (0.62, 0.80, 0.28)),
            (8, (0.30, 0.68, 0.38)), (9, (0.18, 0.55, 0.58)), (10, (0.22, 0.36, 0.72))]


def ph_colour(ph):
    ph = min(10.0, max(4.0, ph))
    for (a, ca), (b, cb) in zip(PH_SCALE, PH_SCALE[1:]):
        if a <= ph <= b:
            return mixed(ca, cb, (ph - a) / (b - a))
    return PH_SCALE[-1][1]


# ---------------------------------------------------------------- props

def rack(name, location, holes=4, pitch=0.016):
    """White microtube rack. Returns (root, x positions of its holes)."""
    white = W.mat('rack_white', (0.95, 0.95, 0.94), 0.5)
    dark = W.mat('rack_hole', (0.30, 0.32, 0.36), 0.6)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_body', (pitch * holes + 0.012, 0.03, RACK_Z), 0.002, [white], root, (0, 0, RACK_Z / 2))
    xs = [(k - (holes - 1) / 2) * pitch for k in range(holes)]
    for k, x in enumerate(xs):
        disc(f'{name}_hole{k}', 0.0056, RACK_Z + 0.0002, dark, root, (x, 0, 0), 24)
    return root, xs


def rxn_tube(name, mats, location, color='clear', level=0.6, lid='open', parent=None):
    """1.5 mL tube with its own liquid colour (keyable) and a hinged lid ('open' hangs back, 'closed', or 'none').
    Returns dict(root, liq, mat, hinge)."""
    root = L.microtube(name, mats, 'clear', location)
    if parent is not None:
        root.parent = parent
    liq = bpy.data.objects[name + '_liq']
    m = W.mat(f'{name}_mix', rgb(color), 0.08, coat=0.6, alpha=0.85)
    liq.data.materials.clear()
    liq.data.materials.append(m)
    liq.scale = (1, 1, max(0.0001, level))
    liq.hide_render = level < 0.01
    cap = bpy.data.objects[name + '_cap']
    hinge = None
    if lid == 'none':
        bpy.data.objects.remove(cap, do_unlink=True)
    else:
        hinge = W.link(bpy.data.objects.new(name + '_hinge', None), root)
        hinge.location = (0, 0.0062, 0.039)
        cap.parent = hinge
        cap.location = (0, -0.0062, -0.002)
        hinge.rotation_euler = (math.radians(115 if lid == 'open' else 0), 0, 0)
    return dict(root=root, liq=liq, mat=m, hinge=hinge)


def lid_keys(hinge, keys):
    """{frame: 'open'/'closed'} for a tube lid hinge."""
    for f, state in sorted(keys.items()):
        hinge.rotation_euler = (math.radians(115 if state == 'open' else 0), 0, 0)
        hinge.keyframe_insert('rotation_euler', frame=f)


def source(name, mats, color, location):
    """Where a liquid is taken from: a 15 mL tube for buffers, an open microtube in a little stand for anything else.
    Returns (root, mouth point the pipette dips to)."""
    loc = Vector(location)
    if color in BUFFERS:
        root, cap, liq = L.conical(name, mats, cap='cap_blue', color=color, level=0.65, location=tuple(loc), size=0.035)
        cap.parent = None
        cap.location = loc + Vector((0.026, -0.012, 0.0115))
        cap.rotation_euler = (math.pi, 0, 0)
        return root, loc + Vector((0, 0, 0.115 * 0.7 - 0.02))
    stand = W.mat('rack_white', (0.95, 0.95, 0.94), 0.5)
    W.box(name + '_stand', (0.022, 0.022, RACK_Z), 0.002, [stand], None, tuple(loc + Vector((0, 0, RACK_Z / 2))))
    t = rxn_tube(name, mats, tuple(loc + Vector((0, 0, SEAT))), color, level=0.9, lid='open')
    return t['root'], loc + Vector((0, 0, SEAT + 0.012))


def trefoil(name, size, parent=None, location=(0, 0, 0), rotation=(math.radians(90), 0, 0)):
    """Radiation warning sign: magenta trefoil on a yellow square."""
    root = W.link(bpy.data.objects.new(name, None), parent)
    root.location, root.rotation_euler = location, rotation
    W.box(name + '_plate', (size, size, 0.0006), 0.0, [W.mat('rad_yellow', (0.98, 0.82, 0.10), 0.45)], root, (0, 0, 0))
    bm = bmesh.new()
    z = 0.00035
    centre = [bm.verts.new((0.09 * size * math.cos(a), 0.09 * size * math.sin(a), z))
              for a in (2 * math.pi * k / 16 for k in range(16))]
    bm.faces.new(centre)
    for blade in (90, 210, 330):
        a0, a1 = math.radians(blade - 30), math.radians(blade + 30)
        steps = 8
        inner = [bm.verts.new((0.14 * size * math.cos(a), 0.14 * size * math.sin(a), z))
                 for a in (a0 + (a1 - a0) * i / steps for i in range(steps + 1))]
        outer = [bm.verts.new((0.42 * size * math.cos(a), 0.42 * size * math.sin(a), z))
                 for a in (a0 + (a1 - a0) * i / steps for i in range(steps + 1))]
        for i in range(steps):
            bm.faces.new((inner[i], inner[i + 1], outer[i + 1], outer[i]))
    me = bpy.data.meshes.new(name + '_sym')
    bm.to_mesh(me)
    bm.free()
    W.mesh_object(name + '_sym', me, [W.mat('rad_magenta', (0.50, 0.05, 0.42), 0.45)], root)
    return root


def lead_shield(name, location):
    """Lead L-block: a lead base and a wall with a yellowish lead-glass window, a radiation sign on the wall."""
    lead = W.mat('lead', (0.40, 0.41, 0.44), 0.5, metal=0.35)
    glass = W.mat('lead_glass', (0.86, 0.78, 0.48), 0.04, coat=0.9, alpha=0.30)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_base', (0.40, 0.22, 0.016), 0.003, [lead], root, (0, 0.0, 0.008))
    y, t = 0.10, 0.05
    W.box(name + '_low', (0.40, t, 0.12), 0.004, [lead], root, (0, y, 0.016 + 0.06))
    W.box(name + '_high', (0.40, t, 0.05), 0.004, [lead], root, (0, y, 0.016 + 0.12 + 0.15 + 0.025))
    for s in (-1, 1):
        W.box(f'{name}_post{s}', (0.05, t, 0.15), 0.004, [lead], root, (s * 0.175, y, 0.016 + 0.12 + 0.075))
    W.box(name + '_window', (0.30, 0.025, 0.15), 0.002, [glass], root, (0, y, 0.016 + 0.12 + 0.075))
    trefoil(name + '_sign', 0.05, root, (-0.12, y - t / 2 - 0.0008, 0.016 + 0.06))
    return root


def lead_pig(name, mats, location, color='clear'):
    """Open lead container with the isotope vial inside and its lid set beside it. Returns (root, vial mouth)."""
    lead = W.mat('lead', (0.40, 0.41, 0.44), 0.5, metal=0.35)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    r, h, cav = 0.026, 0.055, 0.010
    prof = [(0.0, 0.0), (r, 0.0), (r, h), (cav, h), (cav, 0.016), (0.0, 0.016)]
    W.mesh_object(name + '_body', W.lathe(name + '_body', prof, 48), [lead], root)
    lid = W.mesh_object(name + '_lid', W.lathe(name + '_lid', [(0.0, 0.0), (r, 0.0), (r, 0.02), (0.0, 0.02)], 48), [lead], root)
    lid.location = (0.065, 0.02, 0.0)
    vial_p = [(0.0, 0.0), (0.0075, 0.0), (0.0075, 0.032), (0.0045, 0.036), (0.0045, 0.041)]
    W.mesh_object(name + '_vial', W.lathe(name + '_vial', vial_p, 32), [mats['clear']], root).location = (0, 0, 0.016)
    W.mesh_object(name + '_vliq', W.lathe(name + '_vliq', [(0.0, 0.0008), (0.0068, 0.0008), (0.0068, 0.010), (0.0, 0.010)], 32),
                  [L.liquid_mat(color)], root).location = (0, 0, 0.016)
    trefoil(name + '_sign', 0.022, root, (0.0, -r - 0.0006, 0.032))
    return root, Vector(location) + Vector((0, 0, 0.016 + 0.006))


def dose_calibrator(name, location, reading):
    """Ionisation-chamber dose calibrator with its readout box; the reading glows on the display. Returns (root, text)."""
    body = W.mat('dc_body', (0.88, 0.86, 0.80), 0.45, coat=0.2)
    dark = W.mat('rack_hole', (0.30, 0.32, 0.36), 0.6)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.rod(name + '_chamber', 0.045, 0.19, body, root, 48)
    disc(name + '_well', 0.016, 0.1902, dark, root)
    W.box(name + '_unit', (0.15, 0.09, 0.075), 0.008, [body], root, (0.14, -0.01, 0.0375))
    W.box(name + '_lcd', (0.11, 0.004, 0.032), 0.002, [W.mat('lcd_dark', (0.05, 0.10, 0.12), 0.3)], root, (0.14, -0.0565, 0.045))
    text = label(name + '_reading', reading or '0.0 MBq', 0.011, root, (0.14, -0.0588, 0.045), color=(0.55, 1.0, 0.75), glow=3.0)
    trefoil(name + '_sign', 0.03, root, (0.0, -0.0456, 0.12))
    return root, text


def vortex_mixer(name, location):
    """Vortex mixer with a rubber cup on top. Returns (root, cup top point)."""
    body = W.mat('vortex_body', (0.90, 0.91, 0.93), 0.35, coat=0.3)
    rubber = W.mat('rubber', (0.10, 0.10, 0.11), 0.7)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_base', (0.11, 0.13, 0.065), 0.014, [body], root, (0, 0, 0.0325))
    W.box(name + '_stripe', (0.111, 0.04, 0.012), 0.002, [W.mat('tool', W.PURPLE, 0.35, coat=0.4)], root, (0, -0.045, 0.02))
    cup = [(0.0, 0.004), (0.006, 0.006), (0.014, 0.009), (0.015, 0.0), (0.0, 0.0)]
    W.mesh_object(name + '_cup', W.lathe(name + '_cup', cup, 40), [rubber], root).location = (0, 0, 0.065)
    W.rod(name + '_knob', 0.008, 0.012, rubber, root).location = (0.035, -0.066, 0.03)
    bpy.data.objects[name + '_knob'].rotation_euler = (math.radians(90), 0, 0)
    return root, Vector(location) + Vector((0, 0, 0.071))


def sonicator(name, location):
    """Ultrasonic bath: steel tank with water, a floating rack and a control panel. Returns (root, water level z)."""
    steel = W.mat('steel', (0.80, 0.81, 0.83), 0.25, metal=0.9)
    water = W.mat('bath_water', (0.70, 0.86, 0.96), 0.05, coat=0.8, alpha=0.45)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    Wd, D, H = 0.24, 0.15, 0.11
    W.box(name + '_floor', (Wd, D, 0.01), 0.002, [steel], root, (0, 0, 0.005))
    for sx, sy, cx, cy in ((Wd, 0.008, 0, D / 2), (Wd, 0.008, 0, -D / 2), (0.008, D, Wd / 2, 0), (0.008, D, -Wd / 2, 0)):
        W.box(name + '_wall', (sx, sy, H), 0.002, [steel], root, (cx, cy, H / 2))
    level = H - 0.02
    W.box(name + '_water', (Wd - 0.01, D - 0.01, level - 0.01), 0.0, [water], root, (0, 0, 0.01 + (level - 0.01) / 2))
    W.box(name + '_panel', (Wd, 0.05, 0.05), 0.006, [W.mat('vortex_body', (0.90, 0.91, 0.93), 0.35, coat=0.3)], root,
          (0, -D / 2 - 0.025, 0.025))
    label(name + '_lcd', 'SONIC', 0.012, root, (0.05, -D / 2 - 0.0505, 0.03), color=(0.55, 1.0, 0.75), glow=2.5)
    return root, level


def ripples(name, parent, centre, z, frames, start, end, count=5, seed=5):
    """Rings spreading on the water and fine bubbles rising: the bath is sonicating."""
    rnd = random.Random(seed)
    ring_mat = W.mat('ripple', (0.92, 0.97, 1.0), 0.05, alpha=0.55)
    period = max(8, (end - start) // 6)
    for k in range(count):
        ring = W.mesh_object(f'{name}_ring{k}', W.lathe(f'{name}_ring{k}', [(0.010, 0.0), (0.0115, 0.0)], 48), [ring_mat], parent)
        ring.location = (centre[0], centre[1], z + 0.0004)
        for c in range(start + k * period // count, end, period):
            for fr, s, show in ((c, 0.3, True), (c + period - 1, 2.4, False)):
                if fr > end:
                    continue
                ring.scale = (s, s, 1)
                ring.keyframe_insert('scale', frame=fr)
                ring.hide_render = not show
                ring.keyframe_insert('hide_render', frame=fr)
        ring.hide_render = True
        ring.keyframe_insert('hide_render', frame=1)
        ring.keyframe_insert('hide_render', frame=max(1, start - 1))
    me = bpy.data.meshes.new(name + '_bubble')
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.0007)
    bm.to_mesh(me)
    bm.free()
    bubble_mat = W.mat('bubble', (0.96, 0.99, 1.0), 0.05, alpha=0.6)
    for k in range(18):
        b = W.mesh_object(f'{name}_bubble{k}', me, [bubble_mat] if k == 0 else [], parent)
        x, y = centre[0] + rnd.uniform(-0.05, 0.05), centre[1] + rnd.uniform(-0.03, 0.03)
        b.hide_render = True
        b.keyframe_insert('hide_render', frame=1)
        t0 = start + rnd.randint(0, max(1, (end - start) // 2))
        while t0 < end - 6:
            dur = rnd.randint(10, 20)
            for fr, zz, show in ((t0, 0.012, True), (min(end, t0 + dur), z - 0.002, False)):
                b.location = (x, y, zz)
                b.keyframe_insert('location', frame=fr)
                b.hide_render = not show
                b.keyframe_insert('hide_render', frame=fr)
            t0 += dur + rnd.randint(4, 12)


def thermo_shaker(name, location, temperature, rpm, duration):
    """Heated shaker: aluminium block (on a mount that shakes) on a grey base with a display. Returns (root, mount,
    hole positions on the block, block top z relative to the mount)."""
    body = W.mat('shaker_body', (0.86, 0.87, 0.90), 0.35, coat=0.3)
    alu = W.mat('alu_block', (0.78, 0.79, 0.81), 0.3, metal=0.8)
    dark = W.mat('rack_hole', (0.30, 0.32, 0.36), 0.6)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_base', (0.20, 0.24, 0.085), 0.012, [body], root, (0, 0.01, 0.0425))
    W.box(name + '_stripe', (0.201, 0.01, 0.085), 0.002, [W.mat('tool', W.PURPLE, 0.35, coat=0.4)], root, (0, -0.109, 0.0425))
    W.box(name + '_lcd', (0.12, 0.004, 0.045), 0.002, [W.mat('lcd_dark', (0.05, 0.10, 0.12), 0.3)], root, (0, -0.1125, 0.045))
    for k, (body_text, size) in enumerate(((temperature or '', 0.013), (f'{rpm} rpm' if rpm else '', 0.009),
                                           (duration or '', 0.009))):
        if body_text:
            label(f'{name}_t{k}', body_text, size, root, (0, -0.1148, 0.058 - k * 0.0135), color=(0.55, 1.0, 0.75), glow=3.0)
    mount = W.link(bpy.data.objects.new(name + '_mount', None), root)
    mount.location = (0, 0.02, 0.085)
    W.box(name + '_block', (0.13, 0.09, 0.03), 0.004, [alu], mount, (0, 0, 0.015))
    holes = []
    for i in range(6):
        for j in range(4):
            x, y = (i - 2.5) * 0.019, (1.5 - j) * 0.019
            disc(f'{name}_hole{i}{j}', 0.0055, 0.0302, dark, mount, (x, y, 0), 20)
            holes.append((x, y))
    return root, mount, holes, 0.030


def column_stand(name, mats, location, band_color):
    """Size-exclusion desalting column clamped to a stand above a collection tube. Returns dict of the parts."""
    plastic = W.mat('column_plastic', (0.86, 0.92, 1.0), 0.1, coat=0.8, alpha=0.16)
    resin = W.mat('resin', (0.86, 0.84, 0.78), 0.8, bump=(2600.0, 0.4), sss=0.1)
    frit = W.mat('frit', (0.98, 0.98, 0.97), 0.7)
    dark = W.mat('stand_dark', (0.25, 0.27, 0.30), 0.4, metal=0.4)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_foot', (0.12, 0.16, 0.008), 0.003, [dark], root, (0, 0.03, 0.004))
    W.rod(name + '_rod', 0.005, 0.34, dark, root).location = (0, 0.085, 0.008)
    W.box(name + '_clamp', (0.012, 0.08, 0.012), 0.002, [dark], root, (0, 0.045, 0.165))
    tip, bed0, bed1, top, res = 0.068, 0.082, 0.148, 0.160, 0.205
    outer = [(0.0012, tip), (0.0075, bed0 - 0.004), (0.0078, bed1 + 0.002), (0.0125, top), (0.0125, res), (0.0118, res),
             (0.0118, top + 0.001), (0.0071, bed1 + 0.002), (0.0071, bed0 - 0.003), (0.0009, tip + 0.001)]
    W.mesh_object(name + '_body', W.lathe(name + '_body', outer, 48), [plastic], root)
    W.mesh_object(name + '_bed', W.lathe(name + '_bed', [(0.0, bed0), (0.0069, bed0), (0.0069, bed1), (0.0, bed1)], 40),
                  [resin], root)
    for z in (bed0 - 0.0015, bed1 + 0.0008):
        W.mesh_object(f'{name}_frit{z:.3f}', W.lathe(f'{name}_frit{z:.3f}', [(0.0, z), (0.0070, z), (0.0070, z + 0.0012),
                                                                              (0.0, z + 0.0012)], 40), [frit], root)
    band_m = W.mat(name + '_band_mix', mixed(rgb(band_color), (0.22, 0.06, 0.42), 0.55), 0.35)
    band = W.mesh_object(name + '_band', W.lathe(name + '_band', [(0.0, 0.0), (0.0072, 0.0), (0.0072, 0.010), (0.0, 0.010)], 40),
                         [band_m], root)
    band.location = (0, 0, bed1 - 0.010)
    W.mesh_object(name + '_lip', W.lathe(name + '_lip', [(0.0118, res - 0.004), (0.0135, res - 0.004), (0.0135, res + 0.001),
                                                         (0.0118, res + 0.001), (0.0118, res - 0.004)], 40),
                  [mats['cap_blue']], root)
    W.mesh_object(name + '_scale', W.lathe(name + '_scale', [(0.0079, bed0 + 0.012), (0.0081, bed0 + 0.012),
                                                             (0.0081, bed0 + 0.016), (0.0079, bed0 + 0.016)], 40),
                  [W.mat('column_label', (0.97, 0.97, 0.97), 0.6)], root)
    pool = W.mesh_object(name + '_pool', W.lathe(name + '_pool', [(0.0, 0.0), (0.0116, 0.0), (0.0116, 0.035), (0.0, 0.035)], 40),
                         [L.liquid_mat('clear', 0.5)], root)
    pool.location = (0, 0, top - 0.008)
    fill(pool, {1: 0.0})
    rk, xs = rack(name + '_rack', Vector(location) + Vector((0.0, 0.0, 0.0)), holes=1)
    coll = rxn_tube(name + '_coll', mats, (0.0, 0.0, SEAT), band_color, level=0.0, lid='open', parent=rk)
    drop_m = W.mat(name + '_drop_mix', rgb(band_color), 0.08, coat=0.6, alpha=0.85)
    return dict(root=root, band=band, band_mat=band_m, pool=pool, coll=coll, drop_mat=drop_m,
                tip=Vector(location) + Vector((0, 0, tip)), top=Vector(location) + Vector((0, 0, bed1 + 0.002)),
                bed=(bed0, bed1), mouth=Vector(location) + Vector((0, 0, res - 0.01)))


def drops(name, start, end, colour_mat, frames, every=10, top=Vector((0, 0, 0.068)), bottom=0.03):
    """Drops falling from a column tip into the tube below, one every `every` frames between start and end."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.0016)
    bmesh.ops.scale(bm, vec=(1, 1, 1.3), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    out = []
    for k, t0 in enumerate(range(start, max(start + 1, end - 6), every)):
        d = W.mesh_object(f'{name}{k}', me, [colour_mat] if k == 0 else [], None)
        d.hide_render = True
        d.keyframe_insert('hide_render', frame=1)
        for fr, z, show in ((t0, top.z - 0.002, True), (t0 + 6, bottom, False)):
            d.location = (top.x, top.y, z)
            d.keyframe_insert('location', frame=fr)
            d.hide_render = not show
            d.keyframe_insert('hide_render', frame=fr)
        out.append(d)
    return out


def spectrophotometer(name, location):
    """Micro-volume UV-vis spectrophotometer with a hinged arm, and a monitor showing the absorbance spectrum.
    Returns dict(root, hinge, pedestal, plot (scale X 0..1 reveals the curve), reading anchor)."""
    white = W.mat('spec_white', (0.95, 0.95, 0.96), 0.35, coat=0.3)
    steel = W.mat('steel', (0.80, 0.81, 0.83), 0.25, metal=0.9)
    dark = W.mat('lcd_dark', (0.05, 0.10, 0.12), 0.3)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_body', (0.11, 0.19, 0.055), 0.012, [white], root, (0, 0, 0.0275))
    W.box(name + '_stripe', (0.111, 0.006, 0.055), 0.002, [W.mat('tool', W.PURPLE, 0.35, coat=0.4)], root, (0, -0.0955, 0.0275))
    W.rod(name + '_pedestal', 0.0032, 0.003, steel, root).location = (0, -0.05, 0.055)
    hinge = W.link(bpy.data.objects.new(name + '_hinge', None), root)
    hinge.location = (0, 0.03, 0.062)
    W.box(name + '_arm', (0.034, 0.10, 0.014), 0.004, [white], hinge, (0, -0.045, 0.0))
    W.rod(name + '_upper', 0.0032, 0.003, steel, hinge).location = (0, -0.08, -0.0085)
    hinge.rotation_euler = (math.radians(-75), 0, 0)
    mon = W.link(bpy.data.objects.new(name + '_monitor', None), root)
    mon.location = (0.21, 0.07, 0.0)
    W.box(name + '_mstand', (0.05, 0.05, 0.008), 0.003, [white], mon, (0, 0, 0.004))
    W.box(name + '_mneck', (0.012, 0.012, 0.06), 0.003, [white], mon, (0, 0.006, 0.035))
    W.box(name + '_mframe', (0.25, 0.012, 0.16), 0.005, [white], mon, (0, 0, 0.14))
    W.box(name + '_screen', (0.235, 0.004, 0.145), 0.002, [dark], mon, (0, -0.0062, 0.14))
    axis = glow_mat('axis_ink', (0.70, 0.78, 0.85), 1.2)
    plot_origin = Vector((-0.09, -0.0088, 0.085))
    W.box(name + '_xaxis', (0.19, 0.0008, 0.0012), 0.0, [axis], mon, tuple(plot_origin + Vector((0.095, 0, 0))))
    W.box(name + '_yaxis', (0.0012, 0.0008, 0.10), 0.0, [axis], mon, tuple(plot_origin + Vector((0, 0, 0.05))))
    plot = W.link(bpy.data.objects.new(name + '_plot', None), mon)
    plot.location = plot_origin
    pts = []
    for i in range(61):
        x = i / 60                                    # 220..350 nm
        nm = 220 + 130 * x
        a = 0.95 * math.exp(-((nm - 220) / 14) ** 2) + 0.42 * math.exp(-((nm - 278) / 13) ** 2) + 0.05
        pts.append((x * 0.185, a * 0.09))
    bm = bmesh.new()
    w = 0.0011
    prev = None
    for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
        dx, dz = x1 - x0, z1 - z0
        n = math.hypot(dx, dz) or 1.0
        ox, oz = -dz / n * w, dx / n * w
        quad = [bm.verts.new((x0 + ox, 0, z0 + oz)), bm.verts.new((x0 - ox, 0, z0 - oz)),
                bm.verts.new((x1 - ox, 0, z1 - oz)), bm.verts.new((x1 + ox, 0, z1 + oz))]
        bm.faces.new(quad)
    me = bpy.data.meshes.new(name + '_curve')
    bm.to_mesh(me)
    bm.free()
    W.mesh_object(name + '_curve', me, [glow_mat('curve_ink', (0.45, 0.85, 1.0), 3.0)], plot)
    peak = plot_origin + Vector((pts[angle_index(pts)][0], -0.0008, pts[angle_index(pts)][1] + 0.016))
    nm_label = label(name + '_nm', '280 nm', 0.013, mon, tuple(peak), color=(0.85, 0.9, 1.0), glow=2.5)
    return dict(root=root, hinge=hinge, pedestal=Vector(location) + Vector((0, -0.05, 0.058)), plot=plot, monitor=mon,
                nm_label=nm_label, screen_centre=Vector(location) + Vector((0.21, 0.07 - 0.009, 0.14)))


def angle_index(pts):
    """Index of the 280 nm shoulder in the spectrum points (the local maximum after the steep UV edge)."""
    best, idx = -1.0, 0
    for i in range(20, len(pts) - 1):
        if pts[i][1] > best:
            best, idx = pts[i][1], i
    return idx


def centrifuge(name, location):
    """Benchtop centrifuge: body, rotor in the bowl, hinged lid with a window, display. Returns dict."""
    white = W.mat('cfg_white', (0.94, 0.94, 0.95), 0.35, coat=0.3)
    grey = W.mat('cfg_grey', (0.55, 0.57, 0.62), 0.4, metal=0.5)
    dark = W.mat('cfg_bowl', (0.18, 0.19, 0.22), 0.5)
    tint = W.mat('cfg_window', (0.35, 0.40, 0.55), 0.05, coat=0.8, alpha=0.35)
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    H = 0.14
    W.box(name + '_body', (0.28, 0.32, H), 0.02, [white], root, (0, 0, H / 2))
    disc(name + '_bowl', 0.105, H + 0.0004, dark, root)
    rotor = W.link(bpy.data.objects.new(name + '_rotor', None), root)
    rotor.location = (0, 0, H - 0.03)
    W.rod(name + '_hub', 0.02, 0.03, grey, rotor)
    slots = []
    for k in range(6):
        a = 2 * math.pi * k / 6
        x, y = 0.06 * math.cos(a), 0.06 * math.sin(a)
        arm = W.box(f'{name}_bucket{k}', (0.03, 0.03, 0.035), 0.006, [grey], rotor, (x, y, 0.0175))
        arm.rotation_euler = (0, 0, a)
        slots.append(Vector((x, y, 0.035)))
    hinge = W.link(bpy.data.objects.new(name + '_hinge', None), root)
    hinge.location = (0, 0.15, H)
    lid = W.box(name + '_lid', (0.26, 0.28, 0.02), 0.008, [white], hinge, (0, -0.14, 0.01))
    W.mesh_object(name + '_window', W.lathe(name + '_window', [(0.0, 0.0201), (0.06, 0.0201)], 40), [tint], lid).location = (0, 0, 0.0)
    W.box(name + '_panel', (0.20, 0.004, 0.05), 0.002, [W.mat('lcd_dark', (0.05, 0.10, 0.12), 0.3)], root, (0, -0.161, 0.07))
    hinge.rotation_euler = (math.radians(-95), 0, 0)
    return dict(root=root, rotor=rotor, hinge=hinge, slots=slots, top=Vector(location) + Vector((0, 0, H)))


def filter_unit(name, mats, location, color, retentate=0.0, filtrate=0.0, parent=None):
    """Centrifugal filter: a clear outer tube with a filter insert (two membrane panels) and a cap.
    retentate/filtrate are liquid levels 0..1. Returns dict(root, ret, fil, ret_mat, cap)."""
    root = W.link(bpy.data.objects.new(name, None), parent)
    root.location = location
    outer = [(0.0, 0.0), (0.003, 0.002), (0.0085, 0.018), (0.0085, 0.11)]
    W.mesh_object(name + '_outer', W.lathe(name + '_outer', outer, 40), [mats['clear']], root)
    insert_m = W.mat('filter_insert', (0.93, 0.95, 0.98), 0.2, coat=0.5, alpha=0.55)
    ins = [(0.0, 0.035), (0.0068, 0.035), (0.0068, 0.112), (0.0090, 0.114), (0.0090, 0.118)]
    W.mesh_object(name + '_insert', W.lathe(name + '_insert', ins, 40), [insert_m], root)
    membrane = W.mat('membrane', (0.97, 0.97, 0.96), 0.7)
    for s in (-1, 1):
        W.box(f'{name}_membrane{s}', (0.0004, 0.006, 0.05), 0.0, [membrane], root, (s * 0.0066, 0, 0.065))
    ret_m = W.mat(name + '_ret_mix', rgb(color), 0.08, coat=0.6, alpha=0.85)
    ret = W.mesh_object(name + '_ret', W.lathe(name + '_ret', [(0.0, 0.0), (0.0064, 0.0), (0.0064, 0.07), (0.0, 0.07)], 40),
                        [ret_m], root)
    ret.location = (0, 0, 0.036)
    fil = W.mesh_object(name + '_fil', W.lathe(name + '_fil', [(0.0, 0.002), (0.0028, 0.003), (0.0080, 0.018), (0.0080, 0.03),
                                                               (0.0, 0.03)], 40), [L.liquid_mat('wash', 0.7)], root)
    for obj, v in ((ret, retentate), (fil, filtrate)):
        obj.scale = (1, 1, max(0.0001, v))
        obj.hide_render = v < 0.01
    cap = W.mesh_object(name + '_cap', W.lathe(name + '_cap', [(0.0, 0.0), (0.0102, 0.0), (0.0102, 0.014), (0.0, 0.0145)], 40),
                        [mats['cap_white']], root)
    cap.location = (0.03, -0.01, -location[2]) if parent is None else (0, 0, 0.118)
    return dict(root=root, ret=ret, fil=fil, ret_mat=ret_m, cap=cap)


def cryo_box(name, location):
    """Cardboard freezer box with a grid; the lid set beside it. Returns (root, lid, slot for one tube)."""
    card = W.mat('cardboard', (0.80, 0.68, 0.50), 0.85, bump=(900.0, 0.2))
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_floor', (0.075, 0.075, 0.004), 0.001, [card], root, (0, 0, 0.002))
    for sx, sy, cx, cy in ((0.075, 0.003, 0, 0.036), (0.075, 0.003, 0, -0.036), (0.003, 0.075, 0.036, 0), (0.003, 0.075, -0.036, 0)):
        W.box(name + '_wall', (sx, sy, 0.045), 0.001, [card], root, (cx, cy, 0.0225))
    for k in range(1, 5):
        W.box(f'{name}_gx{k}', (0.0015, 0.07, 0.035), 0.0, [card], root, (-0.036 + k * 0.0144, 0, 0.0175))
        W.box(f'{name}_gy{k}', (0.07, 0.0015, 0.035), 0.0, [card], root, (0, -0.036 + k * 0.0144, 0.0175))
    lid = W.box(name + '_lid', (0.078, 0.078, 0.012), 0.002, [card], None, (0, 0, 0))
    return root, lid, Vector((-0.0072, -0.0072, 0.004))


def foil(name, parent, height=0.040):
    """Aluminium foil wrapped round a tube (kept in the dark)."""
    m = W.mat('foil', (0.86, 0.87, 0.89), 0.3, metal=1.0, bump=(500.0, 0.6))
    prof = [(0.0, -0.001), (0.0052, 0.0), (0.0058, height * 0.5), (0.0062, height), (0.0, height + 0.003)]
    return W.mesh_object(name, W.lathe(name, prof, 24), [m], parent)


def ph_strip(name, location, pads=4):
    """pH indicator strip lying on the bench, pads at the -X end. Returns (root, pad materials)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_strip', (0.08, 0.006, 0.0005), 0.0, [W.mat('strip_white', (0.97, 0.97, 0.96), 0.6)], root, (0, 0, 0.00025))
    mats = []
    for k in range(pads):
        m = W.mat(f'{name}_pad{k}', (0.95, 0.78, 0.35), 0.8)
        W.box(f'{name}_pad{k}', (0.0055, 0.0055, 0.0006), 0.0, [m], root, (-0.036 + k * 0.0075, 0, 0.0008))
        mats.append(m)
    return root, mats


def ph_chart(name, location):
    """Reference colour card for the pH strip, numbers 4 to 10 under the swatches."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    W.box(name + '_card', (0.085, 0.035, 0.0008), 0.0, [W.mat('card_white', (0.98, 0.98, 0.97), 0.7)], root, (0, 0, 0.0004))
    for k, (ph, c) in enumerate(PH_SCALE):
        x = -0.036 + k * 0.012
        W.box(f'{name}_sw{k}', (0.009, 0.009, 0.0006), 0.0, [W.mat(f'{name}_sw{k}', c, 0.7)], root, (x, 0.005, 0.0009))
        label(f'{name}_n{k}', str(ph), 0.005, root, (x, -0.009, 0.0009), rotation=(0, 0, 0))
    return root


def lead_backdrop(st):
    """Behind radioactive work: the lead L-block wall in the background."""
    if st.get('radio'):
        lead_shield('shield', (0.0, 0.14, 0.0))


# ---------------------------------------------------------------- templates

def add_to_tube(mats, p, st):
    """Add liquids to the reaction tube one after another with a pipette; the level rises and the contents take the
    colour of what was added (a buffer only thins it). Optionally mix by pipetting up and down."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    adds = [colour_name(c) for c in (p.get('additions') or ['clear'])][:3] or ['clear']
    fresh = p.get('new_tube') == 'yes' or float(st.get('tube_level', 0.0)) < 0.01
    start = 0.0 if fresh else float(st.get('tube_level', 0.0))
    col0 = rgb(adds[0]) if fresh else rgb(colour_name(st.get('tube_color')))
    lead_backdrop(st)
    rk, xs = rack('rack', (0.0, 0.0, 0.0), holes=4)
    tube = rxn_tube('rxn', mats, (xs[1], 0.0, SEAT), level=start)
    mouth = Vector((xs[1], 0.0, SEAT + RIM))
    srcs = []
    for i, c in enumerate(adds):
        x = -0.075 + i * 0.05 if len(adds) > 1 else -0.06
        _, top = source(f'src{i}', mats, c, (x, 0.055, 0.0))
        srcs.append(top)
    pip, plunger = pipette(mats)
    keys, presses = {1: mouth + Vector((0.05, -0.06, 0.12))}, []
    levels, colours = {1: start}, {1: col0}
    mix = p.get('mix') == 'yes'
    span = (0.78 if mix else 0.9) / len(adds)
    level, colour = start, col0
    tinted = (adds[0] not in BUFFERS) if fresh else colour_name(st.get('tube_color')) not in BUFFERS
    for i, (c, top) in enumerate(zip(adds, srcs)):
        a = 0.04 + i * span
        keys.update({f(a): top + Vector((0, 0, 0.03)), f(a + span * 0.12): top, f(a + span * 0.30): top,
                     f(a + span * 0.42): top + Vector((0, 0, 0.05)), f(a + span * 0.58): mouth + Vector((0, 0, 0.01)),
                     f(a + span * 0.66): mouth - Vector((0, 0, 0.016)), f(a + span * 0.86): mouth - Vector((0, 0, 0.016)),
                     f(a + span * 0.97): mouth + Vector((0, 0, 0.02))})
        presses += [(f(a + span * 0.08), f(a + span * 0.26)), (f(a + span * 0.68), f(a + span * 0.84))]
        levels[f(a + span * 0.68)] = level
        level = min(1.8, level + (0.9 if level < 0.01 else 0.35))
        levels[f(a + span * 0.84)] = level
        colours[f(a + span * 0.68)] = colour
        if fresh and i == 0:
            colour = rgb(c)
        elif c in BUFFERS:
            colour = mixed(colour, (0.95, 0.97, 1.0), 0.25)          # a buffer only thins it
        elif not tinted:
            colour, tinted = mixed(colour, rgb(c), 0.85), True     # the first coloured liquid shows
        else:
            colour = mixed(colour, rgb(c), 0.2)                     # a little reagent into a coloured solution
        colours[f(a + span * 0.84)] = colour
    if mix:
        down = mouth - Vector((0, 0, 0.022))
        keys.update({f(0.84): down, f(0.95): down})
        presses += [(f(0.84), f(0.88)), (f(0.885), f(0.92)), (f(0.925), f(0.955))]
    keys[frames] = mouth + Vector((0.06, -0.07, 0.13))
    ease_keys(pip, keys)
    press(plunger, presses)
    fill(tube['liq'], levels)
    key_colour(tube['mat'], colours)
    wide_pts = [(-0.10, -0.02, 0.0), (0.04, 0.03, 0.0), (-0.09, 0.06, 0.09), (xs[1], 0.0, 0.11)]
    close_pts = [(xs[1] - 0.025, -0.012, 0.0), (xs[1] + 0.025, 0.012, 0.0), (xs[1], 0.0, 0.065)]
    wide = fit(wide_pts, -100, 16, 45.0, 1.1)
    close = fit(close_pts, -95, 16, 45.0, 1.15)
    last = 0.04 + (len(adds) - 1) * span
    camera_keys({1: wide, f(max(0.3, last + span * 0.45)): wide, f(min(0.92, last + span * 0.75)): close,
                 frames: close}, lens=45.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(xs[1] + 0.012, -0.012, 0.03)], frames)))


def adjust_ph(mats, p, st):
    """Bring the tube to a target pH: small aliquots of base go in one at a time, the tube is mixed, and a drop on a
    pH strip is compared with the colour chart."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    n = int(p.get('aliquots', 3))
    ph = parse_ph(p.get('target'))
    lead_backdrop(st)
    level = max(0.4, float(st.get('tube_level', 0.0)) or 0.9)
    col = rgb(colour_name(st.get('tube_color')))
    rk, xs = rack('rack', (0.0, 0.0, 0.0), holes=3)
    tube = rxn_tube('rxn', mats, (xs[1], 0.0, SEAT), level=level)
    key_colour(tube['mat'], {1: col})
    mouth = Vector((xs[1], 0.0, SEAT + RIM))
    _, base_top = source('base', mats, 'clear', (-0.06, 0.05, 0.0))
    strip, pads = ph_strip('strip', (0.075, -0.035, 0.0))
    ph_chart('chart', (0.075, 0.01, 0.0))
    pad_xy = Vector((0.075 - 0.036 + 0.0075, -0.035, 0.0035))
    pip, plunger = pipette(mats)
    keys, presses, levels = {1: mouth + Vector((0.05, -0.07, 0.12))}, [], {1: level}
    end_add = 0.45 if n else 0.04
    span = (end_add - 0.04) / max(1, n)
    for i in range(n):
        a = 0.04 + i * span
        keys.update({f(a + span * 0.05): base_top + Vector((0, 0, 0.02)), f(a + span * 0.2): base_top,
                     f(a + span * 0.35): base_top, f(a + span * 0.5): mouth + Vector((0, 0, 0.012)),
                     f(a + span * 0.6): mouth - Vector((0, 0, 0.012)), f(a + span * 0.8): mouth - Vector((0, 0, 0.012)),
                     f(a + span * 0.95): mouth + Vector((0, 0, 0.012))})
        presses += [(f(a + span * 0.18), f(a + span * 0.34)), (f(a + span * 0.62), f(a + span * 0.78))]
        level += 0.04
        levels[f(a + span * 0.78)] = level
    mix_a = end_add + 0.02
    down = mouth - Vector((0, 0, 0.02))
    keys.update({f(mix_a): mouth + Vector((0, 0, 0.01)), f(mix_a + 0.04): down, f(mix_a + 0.17): down,
                 f(mix_a + 0.21): mouth + Vector((0, 0, 0.01))})
    presses += [(f(mix_a + 0.05), f(mix_a + 0.09)), (f(mix_a + 0.095), f(mix_a + 0.13)), (f(mix_a + 0.135), f(mix_a + 0.165))]
    dab = mix_a + 0.25
    keys.update({f(dab): pad_xy + Vector((0, 0, 0.03)), f(dab + 0.06): pad_xy, f(dab + 0.12): pad_xy,
                 f(dab + 0.18): pad_xy + Vector((0.03, -0.04, 0.10)), frames: pad_xy + Vector((0.05, -0.07, 0.14))})
    presses.append((f(dab + 0.065), f(dab + 0.11)))
    ease_keys(pip, keys)
    press(plunger, presses)
    fill(tube['liq'], levels)
    target = ph_colour(ph)
    for k, m in enumerate(pads):
        c = mixed(target, (0.95, 0.95, 0.9), 0.08 * k)
        key_colour(m, {1: (0.95, 0.78, 0.35), f(dab + 0.09): (0.95, 0.78, 0.35), f(dab + 0.16): c, frames: c})
    tube_shot = fit([(xs[1] - 0.03, -0.015, 0.0), (xs[1] + 0.03, 0.015, 0.0), (-0.06, 0.05, 0.08), (xs[1], 0.0, 0.07)],
                    -100, 12, 50.0, 1.2)
    strip_shot = fit([(0.03, -0.045, 0.0), (0.12, 0.03, 0.0), (0.075, -0.01, 0.02)], -90, 50, 50.0, 1.15)
    camera_keys({1: tube_shot, f(dab - 0.06): tube_shot, f(dab + 0.04): strip_shot, frames: strip_shot},
                lens=50.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.075, -0.045, 0.0)], frames)))


def vortex_sonicate(mats, p, st):
    """Dissolve completely: the closed tube floats in an ultrasonic bath (rings and bubbles), then is held on a vortex
    mixer while the liquid swirls (mode sonicate, vortex or both)."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    mode = p.get('mode', 'both')
    col = colour_name(st.get('tube_color'), 'yellow') if float(st.get('tube_level', 0.0)) > 0.01 else 'yellow'
    lead_backdrop(st)
    split = 0.5 if mode == 'both' else (1.0 if mode == 'sonicate' else 0.0)
    shots = {}
    if mode in ('sonicate', 'both'):
        bath, water = sonicator('bath', (-0.15, 0.0, 0.0))
        float_m = W.mat('float_foam', (0.30, 0.55, 0.95), 0.9)
        W.mesh_object('float', W.lathe('float', [(0.0058, water - 0.002), (0.022, water - 0.002), (0.022, water + 0.003),
                                                  (0.0058, water + 0.003), (0.0058, water - 0.002)], 40), [float_m], bath)
        t1 = rxn_tube('tube_bath', mats, (-0.15, 0.0, water - 0.008), col, level=0.9, lid='closed')
        bob = t1['root']
        for fr in range(1, f(split) + 1, 6):
            bob.location = (-0.15, 0.0, water - 0.008 + 0.0007 * math.sin(fr * 0.5))
            bob.keyframe_insert('location', frame=fr)
        ripples('sonic', bath, (0.0, 0.0), water, frames, 2, f(split))
        pts = [(-0.27, -0.09, 0.0), (-0.03, 0.08, 0.0), (-0.15, 0.0, 0.14)]
        shots['bath'] = (fit(pts, -105, 30, 45.0, 1.1), fit([(-0.18, -0.025, 0.08), (-0.12, 0.025, 0.08), (-0.15, 0.0, 0.125)],
                                                          -100, 24, 45.0, 1.15))
    if mode in ('vortex', 'both'):
        vx, cup = vortex_mixer('vortex', (0.12, 0.0, 0.0))
        t2 = rxn_tube('tube_vx', mats, tuple(cup + Vector((0, 0, 0.001))), col, level=0.9, lid='closed')
        hand_holding(t2['root'], mats, (0.0, 0.0, 0.036), turn=-35.0)
        t2['root'].rotation_mode = 'XYZ'
        start = f(split + (1 - split) * 0.12)
        above = cup + Vector((0.0, -0.05, 0.08))
        ease_keys(t2['root'], {1: above, start: cup, frames: cup})
        liq = t2['liq']
        swirl_end = f(split + (1 - split) * 0.92)
        shake(t2['root'], start + 2, swirl_end, amp=0.0012, period=3)
        liq.rotation_mode = 'XYZ'
        for fr in range(start, swirl_end, 2):
            liq.rotation_euler = (math.radians(9 * math.sin(fr * 1.7)), math.radians(9 * math.cos(fr * 1.7)), 0)
            liq.keyframe_insert('rotation_euler', frame=fr)
        liq.rotation_euler = (0, 0, 0)
        liq.keyframe_insert('rotation_euler', frame=swirl_end + 2)
        if mode == 'both':
            visible(t2['root'], {1: False, f(split) - 1: False, f(split): True})
            visible(t1['root'], {1: True, f(split) - 1: True, f(split): False})
        pts = [(0.05, -0.07, 0.0), (0.19, 0.07, 0.0), (0.12, 0.0, 0.16)]
        shots['vortex'] = (fit(pts, -125, 20, 45.0, 1.15), fit([(0.10, -0.025, 0.06), (0.14, 0.025, 0.06), (0.12, 0.0, 0.12)],
                                                             -150, 12, 45.0, 1.15))
    keys = {}
    if 'bath' in shots:
        a, b = shots['bath']
        keys.update({1: a, f(split * 0.35): b, f(max(0.05, split - 0.04)): b})
    if 'vortex' in shots:
        a, b = shots['vortex']
        s0 = split if 'bath' in shots else 0.0
        keys.update({f(s0) if s0 else 1: a, f(s0 + (1 - s0) * 0.3): b, frames: b})
    camera_keys(keys, lens=45.0, fstop=6.3)
    anchor = (0.12, -0.02, 0.09) if mode != 'sonicate' else (-0.15, -0.02, 0.12)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([anchor], frames)))


def heat_shake(mats, p, st):
    """Incubate on a heated shaker: the tube is pressed into the block, the display shows temperature, speed and time,
    and the block shakes while the time passes."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    lead_backdrop(st)
    col = colour_name(st.get('tube_color'), 'purple')
    level = max(0.5, float(st.get('tube_level', 0.0)) or 0.9)
    root, mount, holes, top = thermo_shaker('shaker', (0.0, 0.0, 0.0), p.get('temperature', ''), p.get('rpm', 0),
                                            p.get('duration', ''))
    hx, hy = holes[9]
    tube = rxn_tube('rxn', mats, (hx, hy, top - 0.016), col, level=level, lid='closed', parent=mount)
    hand_holding(tube['root'], mats, (0.0, 0.0, 0.03), turn=-30.0)
    hand_mesh = bpy.data.objects['handR']
    seat = Vector((hx, hy, top - 0.016))
    ease_keys(tube['root'], {1: seat + Vector((0.04, -0.06, 0.10)), f(0.10): seat + Vector((0, 0, 0.03)),
                             f(0.18): seat, frames: seat})
    ease_keys(hand_mesh, {1: hand_mesh.location.copy(), f(0.20): hand_mesh.location.copy(),
                          f(0.30): hand_mesh.location + Vector((0.12, -0.15, 0.10))})
    visible(hand_mesh, {1: True, f(0.30): True, f(0.31): False})
    shake(mount, f(0.34), frames, amp=0.0009, period=4)
    others = [holes[k] for k in (8, 10, 14, 15)]
    for k, (x, y) in enumerate(others):
        rxn_tube(f'other{k}', mats, (x, y, top - 0.016), col, level=level, lid='closed', parent=mount)
    pts = [(-0.11, -0.12, 0.0), (0.11, 0.13, 0.0), (0.0, 0.02, 0.16)]
    a = fit(pts, -110, 30, 50.0, 1.08)
    close = fit([(-0.05, -0.11, 0.05), (0.05, 0.06, 0.10), (0.0, 0.02, 0.145)], -95, 28, 50.0, 1.08)
    camera_keys({1: a, f(0.28): a, f(0.5): close, frames: close}, lens=50.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, -0.12, 0.06)], frames), duration=p.get('duration', ''),
                                         temperature=p.get('temperature', ''),
                                         clock=[round(min(1.0, max(0.0, (i - frames * 0.34) / (frames * 0.6))), 3)
                                                for i in range(frames)]))


def desalt_column(mats, p, st):
    """Purify on a size-exclusion desalting column: the reaction mixture is loaded onto the resin (a coloured band
    forms at the top), buffer is added and the band travels down and drips into the collection tube."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    phase = p.get('phase', 'both')
    col = colour_name(p.get('color'), colour_name(st.get('tube_color'), 'purple'))
    if col in BUFFERS:
        col = 'purple'
    c = column_stand('column', mats, (0.0, 0.0, 0.0), col)
    band, pool, coll = c['band'], c['pool'], c['coll']
    bed0, bed1 = c['bed']
    load_end = 0.45 if phase == 'both' else (1.0 if phase == 'load' else 0.0)
    pip, plunger = pipette(mats)
    keys, presses = {1: c['mouth'] + Vector((0.06, -0.07, 0.10))}, []
    band_top = bed1 - 0.010
    if phase in ('load', 'both'):
        rk, xs = rack('src_rack', (0.09, -0.01, 0.0), holes=2)
        src = rxn_tube('src', mats, (0.09 + xs[0], -0.01, SEAT), col, level=0.9)
        s_top = Vector((0.09 + xs[0], -0.01, SEAT + 0.012))
        L_ = lambda s: f(load_end * s)
        keys.update({L_(0.08): s_top + Vector((0, 0, 0.03)), L_(0.18): s_top, L_(0.32): s_top,
                     L_(0.45): c['mouth'] + Vector((0, 0, 0.02)), L_(0.55): c['top'] + Vector((0, 0, 0.012)),
                     L_(0.80): c['top'] + Vector((0, 0, 0.012)), L_(0.92): c['mouth'] + Vector((0.05, -0.06, 0.08))})
        presses += [(L_(0.16), L_(0.30)), (L_(0.58), L_(0.78))]
        fill(src['liq'], {1: 0.9, L_(0.30): 0.15})
        grow(band, {1: 0.0, L_(0.60): 0.0, L_(0.80): 1.0})
        ease_keys(band, {1: Vector((0, 0, band_top)), L_(0.80): Vector((0, 0, band_top)),
                         f(max(0.05, load_end)): Vector((0, 0, band_top - 0.004))})
        band_top -= 0.004
    else:
        band.location = (0, 0, band_top - 0.006)
        band_top -= 0.006
    if phase in ('elute', 'both'):
        e = load_end
        E = lambda s: f(e + (1 - e) * s)
        bottle = W.bottle('hepes', mats, 'cap_blue', 0.13, 0.03, (-0.10, 0.04, 0.0))
        keys.update({E(0.04): Vector((-0.10, 0.04, 0.16)), E(0.12): Vector((-0.10, 0.04, 0.09)),
                     E(0.20): Vector((-0.10, 0.04, 0.09)), E(0.30): c['mouth'] + Vector((0, 0, 0.012)),
                     E(0.40): c['mouth'] + Vector((0, 0, 0.012)), E(0.50): c['mouth'] + Vector((0.06, -0.07, 0.10))})
        presses += [(E(0.10), E(0.19)), (E(0.31), E(0.39))]
        fill(pool, {1: 0.0, E(0.31): 0.0, E(0.40): 0.9, E(0.95): 0.15})
        exit_z = bed0 - 0.006
        ease_keys(band, {E(0.40): Vector((0, 0, band_top)), E(0.78): Vector((0, 0, exit_z + 0.004)),
                         E(0.92): Vector((0, 0, exit_z))})
        band.scale = (1, 1, 1)
        band.keyframe_insert('scale', frame=E(0.40))
        band.scale = (1, 1, 1.6)
        band.keyframe_insert('scale', frame=E(0.78))
        band.scale = (1, 1, 0.0001)
        band.keyframe_insert('scale', frame=E(0.95))
        drops('drop', E(0.74), E(0.97), c['drop_mat'], frames, every=7, top=c['tip'], bottom=SEAT + 0.012)
        fill(coll['liq'], {1: 0.0, E(0.76): 0.0, E(0.98): 0.9, frames: 0.9})
        key_colour(coll['mat'], {1: rgb(col)})
    keys[frames] = keys.get(frames, c['mouth'] + Vector((0.07, -0.08, 0.12)))
    ease_keys(pip, keys)
    press(plunger, presses)
    wide_pts = [(-0.035, -0.03, 0.0), (0.035, 0.03, 0.0), (0.0, 0.0, 0.225)]
    if phase in ('load', 'both'):
        wide_pts += [(0.11, -0.03, 0.0)]
    else:
        wide_pts += [(-0.12, 0.04, 0.0)]
    wide = fit(wide_pts, -100, 12, 50.0, 1.08)
    bed = fit([(-0.016, -0.016, bed0 - 0.01), (0.016, 0.016, bed0 - 0.01), (0.0, 0.0, bed1 + 0.03)], -95, 6, 50.0, 1.1)
    tipshot = fit([(-0.018, -0.018, 0.0), (0.018, 0.018, 0.0), (0.0, 0.0, bed0 + 0.01)], -95, 8, 50.0, 1.15)
    if phase == 'load':
        cam = {1: wide, f(0.45): wide, f(0.65): bed, frames: bed}
    elif phase == 'elute':
        cam = {1: wide, f(0.35): wide, f(0.55): bed, f(0.72): tipshot, frames: tipshot}
    else:
        cam = {1: wide, f(0.25): wide, f(0.38): bed, f(0.70): bed, f(0.82): tipshot, frames: tipshot}
    camera_keys(cam, lens=50.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.012, -0.01, (bed0 + bed1) / 2)], frames)))


def measure_uv(mats, p, st):
    """Measure the concentration by UV-vis: a 2 uL drop goes on the pedestal, the arm closes, the absorbance spectrum is
    drawn on the screen with its 280 nm peak, and the reading appears."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    col = colour_name(st.get('tube_color'), 'purple')
    s = spectrophotometer('uv', (0.0, 0.0, 0.0))
    rk, xs = rack('rack', (-0.10, -0.03, 0.0), holes=2)
    tube = rxn_tube('rxn', mats, (-0.10 + xs[0], -0.03, SEAT), col, level=0.9)
    t_top = Vector((-0.10 + xs[0], -0.03, SEAT + 0.012))
    pip, plunger = pipette(mats)
    ped = s['pedestal']
    ease_keys(pip, {1: t_top + Vector((0.05, -0.06, 0.10)), f(0.06): t_top + Vector((0, 0, 0.02)), f(0.12): t_top,
                    f(0.20): t_top, f(0.28): ped + Vector((0, 0, 0.02)), f(0.32): ped + Vector((0, 0, 0.0015)),
                    f(0.38): ped + Vector((0, 0, 0.0015)), f(0.44): ped + Vector((0.05, -0.06, 0.10)),
                    frames: ped + Vector((0.08, -0.10, 0.14))})
    press(plunger, [(f(0.12), f(0.19)), (f(0.33), f(0.37))])
    drop = droplet('sample', None, tuple(ped - Vector((0, 0, 0.0005))), col, r=0.0017)
    grow(drop, {1: 0.0, f(0.33): 0.0, f(0.37): 1.0, frames: 1.0})
    h = s['hinge']
    for fr, a in ((1, -75), (f(0.44), -75), (f(0.52), 0), (frames, 0)):
        h.rotation_euler = (math.radians(a), 0, 0)
        h.keyframe_insert('rotation_euler', frame=fr)
    plot = s['plot']
    for fr, sx in ((1, 0.0001), (f(0.56), 0.0001), (f(0.80), 1.0), (frames, 1.0)):
        plot.scale = (sx, 1, 1)
        plot.keyframe_insert('scale', frame=fr)
    visible(s['nm_label'], {1: False, f(0.80): False, f(0.82): True})
    reading = (p.get('reading') or '').strip()
    if reading:
        r = label('uv_reading', reading, 0.012, s['monitor'], (0.045, -0.0088, 0.19), color=(0.95, 0.95, 1.0), glow=3.0)
        visible(r, {1: False, f(0.84): False, f(0.86): True})
    near = fit([(-0.13, -0.06, 0.0), (0.05, 0.05, 0.0), (-0.05, -0.04, 0.12)], -100, 30, 45.0, 1.1)
    ped_shot = fit([(-0.03, -0.08, 0.04), (0.03, -0.02, 0.07), (0.0, -0.05, 0.09)], -95, 30, 45.0, 1.15)
    screen = fit([(0.08, 0.05, 0.06), (0.34, 0.07, 0.22), (0.0, -0.05, 0.06)], -80, 12, 45.0, 1.08)
    camera_keys({1: near, f(0.24): near, f(0.34): ped_shot, f(0.48): ped_shot, f(0.62): screen, frames: screen},
                lens=45.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([s['screen_centre'] + Vector((0.0, 0.0, 0.09))], frames)))


def spin_filter(mats, p, st):
    """Concentrate or purify in a centrifugal filter: the sample goes into the filter insert, the unit spins in the
    centrifuge, and afterwards clear filtrate sits below the membrane while the coloured product stays above."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    col = colour_name(p.get('color'), colour_name(st.get('tube_color'), 'purple'))
    if col in BUFFERS:
        col = 'purple'
    lead_backdrop(st)
    cf = centrifuge('cfg', (0.20, 0.06, 0.0))
    unit = filter_unit('unit', mats, (0.0, 0.0, 0.0), col)
    stand = W.mat('rack_white', (0.95, 0.95, 0.94), 0.5)
    W.box('unit_stand', (0.03, 0.03, 0.03), 0.003, [stand], None, (0.0, 0.0, 0.015))
    unit['root'].location = (0.0, 0.0, 0.002)
    rk, xs = rack('rack', (-0.08, -0.01, 0.0), holes=2)
    src = rxn_tube('src', mats, (-0.08 + xs[0], -0.01, SEAT), col, level=0.9)
    s_top = Vector((-0.08 + xs[0], -0.01, SEAT + 0.012))
    mouth = Vector((0.0, 0.0, 0.002 + 0.118))
    pip, plunger = pipette(mats)
    ease_keys(pip, {1: s_top + Vector((0.05, -0.06, 0.10)), f(0.05): s_top + Vector((0, 0, 0.02)), f(0.10): s_top,
                    f(0.16): s_top, f(0.22): mouth + Vector((0, 0, 0.01)), f(0.25): mouth - Vector((0, 0, 0.03)),
                    f(0.31): mouth - Vector((0, 0, 0.03)), f(0.36): mouth + Vector((-0.06, -0.08, 0.10)),
                    frames: mouth + Vector((-0.10, -0.12, 0.14))})
    press(plunger, [(f(0.10), f(0.16)), (f(0.26), f(0.31))])
    fill(src['liq'], {1: 0.9, f(0.16): 0.1})
    fill(unit['ret'], {1: 0.0, f(0.26): 0.0, f(0.31): 0.8, f(0.56): 0.8, f(0.72): 0.22, frames: 0.22})
    fill(unit['fil'], {1: 0.0, f(0.56): 0.0, f(0.72): 0.85, frames: 0.85})
    dark = mixed(rgb(col), (0.15, 0.08, 0.25), 0.35)
    key_colour(unit['ret_mat'], {1: rgb(col), f(0.56): rgb(col), f(0.72): dark})
    cap = unit['cap']
    cap.parent = unit['root']
    ease_keys(cap, {1: Vector((0.03, -0.01, -0.002)), f(0.33): Vector((0.03, -0.01, -0.002)),
                    f(0.37): Vector((0.0, 0.0, 0.14)), f(0.40): Vector((0.0, 0.0, 0.118))})
    slot = cf['slots'][4]
    rotor = cf['rotor']
    inside = Vector((0.20, 0.06, 0.0)) + Vector((0, 0, 0.14 - 0.03)) + slot - Vector((0, 0, 0.02))
    home = Vector((0.0, 0.0, 0.002))
    ease_keys(unit['root'], {1: home, f(0.40): home, f(0.44): home + Vector((0, 0, 0.08)), f(0.48): inside + Vector((0, 0, 0.12)),
                             f(0.51): inside, f(0.76): inside, f(0.80): inside + Vector((0, 0, 0.14)),
                             f(0.85): home + Vector((0.0, -0.02, 0.0)), frames: home + Vector((0.0, -0.02, 0.0))})
    h = cf['hinge']
    for fr, a in ((1, -95), (f(0.52), -95), (f(0.56), 0), (f(0.72), 0), (f(0.76), -95), (frames, -95)):
        h.rotation_euler = (math.radians(a), 0, 0)
        h.keyframe_insert('rotation_euler', frame=fr)
    rotor.rotation_mode = 'XYZ'
    spin_a, spin_b = f(0.57), f(0.71)
    for fr in range(1, frames + 1):
        t = 0.0 if fr <= spin_a else (min(fr, spin_b) - spin_a) * math.radians(47)
        if fr in (1, spin_a) or spin_a < fr <= spin_b + 1:
            rotor.rotation_euler = (0, 0, t)
            rotor.keyframe_insert('rotation_euler', frame=fr)
    visible(unit['root'], {1: True, f(0.52): True, f(0.53): False, f(0.75): False, f(0.76): True})
    disp = label('cfg_speed', '4,000 × g', 0.012, cf['root'], (-0.04, -0.1635, 0.075), color=(0.55, 1.0, 0.75), glow=3.0)
    cut = label('cfg_cutoff', p.get('cutoff') or '', 0.012, cf['root'], (0.05, -0.1635, 0.075), color=(0.55, 1.0, 0.75), glow=3.0)
    for o in (disp, cut):
        visible(o, {1: False, f(0.55): False, f(0.57): True, f(0.72): True, f(0.73): False})
    bench = fit([(-0.11, -0.04, 0.0), (0.06, 0.04, 0.0), (0.0, 0.0, 0.20)], -100, 24, 50.0, 1.12)
    machine = fit([(-0.05, -0.12, 0.0), (0.36, 0.22, 0.0), (0.20, 0.06, 0.26)], -110, 30, 50.0, 1.05)
    close = fit([(-0.016, -0.03, 0.01), (0.016, -0.01, 0.01), (0.0, -0.02, 0.125)], -95, 6, 50.0, 1.1)
    camera_keys({1: bench, f(0.34): bench, f(0.46): machine, f(0.80): machine, f(0.88): close, frames: close},
                lens=50.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.012, -0.02, 0.07)], frames)))


def store_cold(mats, p, st):
    """Store the tube cold: wrapped in foil if it must stay dark, set into a freezer box, and the box goes into the
    freezer; the door closes."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    col = colour_name(st.get('tube_color'), 'purple')
    box, hinge, shelf = L.fridge('freezer', (0.0, 0.22, 0.0))
    frost = W.mat('frost', (0.93, 0.96, 1.0), 0.7, bump=(1800.0, 0.5), sheen=0.6)
    for o in box.children_recursive:
        if o.type == 'MESH' and o.data.materials and o.data.materials[0].name == 'fridge_inner':
            o.data.materials[0] = frost
    door = bpy.data.objects['freezer_door']
    W.box('freezer_panel', (0.13, 0.004, 0.06), 0.004, [W.mat('lcd_dark', (0.05, 0.10, 0.12), 0.3)], door, (0.24, -0.017, 0.17))
    label('freezer_temp', p.get('temperature') or '-20 °C', 0.035, door, (0.24, -0.0195, 0.17), color=(0.55, 0.85, 1.0),
          glow=3.0)
    cb, lid, slot = cryo_box('cbox', (0.0, 0.0, 0.0))
    lid.location = (0.08, -0.02, 0.006)
    tube = rxn_tube('rxn', mats, (0.0, 0.0, 0.0), col, level=0.9, lid='closed', parent=cb)
    if p.get('dark', 'yes') == 'yes':
        foil('foil', tube['root'])
    in_slot = slot
    lifted = slot + Vector((0.02, -0.05, 0.10))
    ease_keys(tube['root'], {1: lifted, f(0.08): lifted, f(0.22): in_slot + Vector((0, 0, 0.02)), f(0.28): in_slot,
                             frames: in_slot})
    hand_holding(tube['root'], mats, (0.0, 0.0, 0.03), turn=-30.0)
    th = bpy.data.objects['handR']
    th.name = 'hand_tube'
    ease_keys(th, {1: th.location.copy(), f(0.29): th.location.copy(), f(0.36): th.location + Vector((0.10, -0.15, 0.10))})
    visible(th, {1: True, f(0.36): True, f(0.37): False})
    lid.parent = cb
    ease_keys(lid, {1: Vector((0.08, -0.02, 0.006)), f(0.36): Vector((0.08, -0.02, 0.006)), f(0.42): Vector((0, 0, 0.06)),
                    f(0.46): Vector((0, 0, 0.051))})
    on_shelf = Vector((0.0, 0.22 - 0.02, shelf + 0.004))
    start = Vector((0.0, 0.0, 0.0))
    ease_keys(cb, {1: start, f(0.48): start, f(0.56): start + Vector((0, -0.02, 0.10)), f(0.66): on_shelf + Vector((0, -0.10, 0.02)),
                   f(0.72): on_shelf, frames: on_shelf})
    hand = W.hand('hand_box', mats, 'hold', 1)
    hand.rotation_mode = 'QUATERNION'
    hand.rotation_quaternion = Quaternion((0, 0, 1), math.radians(180))
    grip = Vector((0.04 + 0.075, 0.0, 0.03))
    ease_keys(hand, {1: start + grip + Vector((0.15, -0.1, 0.05)), f(0.44): start + grip + Vector((0.15, -0.1, 0.05)),
                     f(0.48): start + grip, f(0.56): start + Vector((0, -0.02, 0.10)) + grip,
                     f(0.66): on_shelf + Vector((0, -0.10, 0.02)) + grip, f(0.72): on_shelf + grip,
                     f(0.78): on_shelf + grip + Vector((0.25, -0.35, 0.05)), frames: on_shelf + grip + Vector((0.3, -0.4, 0.05))})
    visible(hand, {1: False, f(0.43): False, f(0.44): True, f(0.80): True, f(0.81): False})
    hinge.rotation_mode = 'XYZ'
    for fr, a in ((1, -100), (f(0.76), -100), (f(0.92), 0), (frames, 0)):
        hinge.rotation_euler = (0, 0, math.radians(a))
        hinge.keyframe_insert('rotation_euler', frame=fr)
    bench = fit([(-0.06, -0.06, 0.0), (0.12, 0.05, 0.0), (0.0, 0.0, 0.12)], -100, 32, 40.0, 1.15)
    inside = fit([(-0.22, 0.02, 0.05), (0.25, -0.10, 0.05), (0.2, 0.22, 0.42), (-0.2, 0.22, 0.38)], -95, 14, 40.0, 1.05)
    closed = fit([(-0.25, 0.0, 0.0), (0.25, 0.0, 0.0), (0.25, 0.02, 0.58), (-0.25, 0.02, 0.58)], -100, 12, 40.0, 1.22)
    camera_keys({1: bench, f(0.44): bench, f(0.58): inside, f(0.78): inside, f(0.92): closed, frames: closed},
                lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.0, 0.02, 0.45)], frames), duration=p.get('duration', ''),
                                         temperature=p.get('temperature', '-20 °C'),
                                         clock=[round(min(1.0, max(0.0, (i - frames * 0.8) / (frames * 0.2))), 3)
                                                for i in range(frames)]))


def radio_dispense(mats, p, st):
    """Dispense a radioisotope behind lead shielding: the vial sits in its open lead pig, a pipette draws the solution
    and adds it to the reaction tube, and the dose calibrator shows the activity."""
    frames = st['frames']
    f = lambda s: at(frames, s)
    lead_shield('shield', (0.0, 0.14, 0.0))
    pig, vial_top = lead_pig('pig', mats, (-0.07, 0.03, 0.0))
    dc, reading = dose_calibrator('dose', (0.16, 0.06, 0.0), p.get('activity') or '')
    lead = W.mat('lead', (0.40, 0.41, 0.44), 0.5, metal=0.35)
    holder = W.mesh_object('holder', W.lathe('holder', [(0.0, 0.0), (0.012, 0.0), (0.012, 0.026), (0.0062, 0.026),
                                                        (0.0062, 0.004), (0.0, 0.004)], 40), [lead], None)
    holder.location = (0.04, -0.01, 0.0)
    tube = rxn_tube('rxn', mats, (0.04, -0.01, 0.004), 'clear', level=0.0)
    mouth = Vector((0.04, -0.01, 0.004 + RIM))
    pip, plunger = pipette(mats)
    ease_keys(pip, {1: vial_top + Vector((0.05, -0.07, 0.14)), f(0.10): vial_top + Vector((0, 0, 0.04)),
                    f(0.18): vial_top, f(0.32): vial_top, f(0.40): vial_top + Vector((0, 0, 0.06)),
                    f(0.52): mouth + Vector((0, 0, 0.015)), f(0.58): mouth - Vector((0, 0, 0.018)),
                    f(0.72): mouth - Vector((0, 0, 0.018)), f(0.80): mouth + Vector((0.05, -0.07, 0.12)),
                    frames: mouth + Vector((0.08, -0.10, 0.16))})
    press(plunger, [(f(0.16), f(0.31)), (f(0.60), f(0.71))])
    fill(tube['liq'], {1: 0.0, f(0.60): 0.0, f(0.71): 0.35, frames: 0.35})
    visible(reading, {1: False, f(0.80): False, f(0.83): True})
    work = fit([(-0.10, -0.03, 0.0), (0.07, 0.05, 0.0), (-0.07, 0.03, 0.10), (0.04, -0.01, 0.07)], -100, 26, 45.0, 1.15)
    close = fit([(0.015, -0.03, 0.0), (0.065, 0.01, 0.0), (0.04, -0.01, 0.06)], -95, 22, 45.0, 1.15)
    meter = fit([(0.08, -0.06, 0.0), (0.24, 0.09, 0.0), (0.12, 0.0, 0.20)], -95, 20, 45.0, 1.12)
    camera_keys({1: work, f(0.45): work, f(0.56): close, f(0.74): close, f(0.84): meter, frames: meter},
                lens=45.0, fstop=7.1)
    return dict(frames=frames, meta=dict(anchor_xy=tracked([(0.30, -0.06, 0.06)], frames)))


def bench_overview(mats, p, st):
    """Opening view of the bench: the antibody and chelator tubes in a rack, buffers, the desalting column, the heated
    shaker, and (for radiolabelling) the lead shield with the isotope in its lead pig; the camera glides along."""
    frames = st['frames']
    rk, xs = rack('rack', (-0.16, -0.02, 0.0), holes=4)
    for k, c in enumerate(('purple', 'yellow', 'clear', 'clear')):
        rxn_tube(f'tube{k}', mats, (-0.16 + xs[k], -0.02, SEAT), c, level=0.9, lid='closed')
    source('buffer', mats, 'clear', (-0.26, 0.04, 0.0))
    column_stand('column', mats, (-0.03, 0.05, 0.0), 'purple')
    thermo_shaker('shaker', (0.16, 0.06, 0.0), '37 °C', 350, '30:00')
    if p.get('radio', 'yes') == 'yes':
        lead_shield('shield', (0.42, 0.10, 0.0))
        lead_pig('pig', mats, (0.42, 0.06, 0.0))
    far = 0.62 if p.get('radio', 'yes') == 'yes' else 0.30
    start = fit([(-0.30, -0.05, 0.0), (0.08, 0.12, 0.0), (-0.03, 0.05, 0.24)], -112, 18, 40.0, 1.1)
    end = fit([(far - 0.40, -0.05, 0.0), (far, 0.22, 0.0), (far - 0.2, 0.10, 0.30)], -78, 18, 40.0, 1.1)
    camera_keys({1: start, frames: end}, lens=40.0, fstop=8.0)
    return dict(frames=frames, meta=dict())


TEMPLATES = dict(add_to_tube=add_to_tube, adjust_ph=adjust_ph, vortex_sonicate=vortex_sonicate, heat_shake=heat_shake,
                 desalt_column=desalt_column, measure_uv=measure_uv, spin_filter=spin_filter, store_cold=store_cold,
                 radio_dispense=radio_dispense, bench_overview=bench_overview)
