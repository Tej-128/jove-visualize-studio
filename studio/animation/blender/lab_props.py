"""Lab props for liquid-handling protocols (plate assays, solutions): 96-well plate with per-well liquid, pipettes,
reservoir, tubes, plate seal, fridge, plate washer, paper towels and a waste basin.

Same world as every other shot (world.py materials and palette), units metres, bench at z = 0. Each builder returns its
root object; liquids are separate objects whose origin sits at the bottom of the space they fill, so a liquid level
animates by keying its Z scale.
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

import world as W

PITCH, WELL_R, WELL_DEPTH = 0.009, 0.0034, 0.0107          # SBS 96-well geometry
PLATE = (0.1278, 0.0855, 0.0144)
ROWS, COLS = 8, 12
REAGENT = {   # reagent colour names the planner can use -> sRGB
    'clear': (0.80, 0.90, 1.00), 'blue': (0.25, 0.50, 0.95), 'pink': (0.95, 0.45, 0.70), 'yellow': (0.98, 0.84, 0.25),
    'green': (0.35, 0.80, 0.55), 'purple': (0.55, 0.40, 0.90), 'orange': (0.98, 0.60, 0.25), 'red': (0.90, 0.25, 0.25),
    'white': (0.95, 0.95, 0.95), 'amber': (0.90, 0.62, 0.20), 'wash': (0.55, 0.78, 1.00),
}


def liquid_mat(color_name, alpha=0.85):
    color = REAGENT.get(color_name, REAGENT['clear'])
    return W.mat(f'liquid_{color_name}', color, 0.08, coat=0.6, alpha=alpha)


def plastic():
    return W.mat('plate_plastic', (0.90, 0.93, 0.97), 0.22, coat=0.5)


def well_xy(row, col):
    """Centre of well (row 0..7 = A..H, col 0..11) in plate coordinates (plate centred on its origin)."""
    return ((col - (COLS - 1) / 2) * PITCH, ((ROWS - 1) / 2 - row) * PITCH)


def deck_with_holes(name, cols, rows, pitch, r, z, mats, parent, segs=16):
    """Flat deck of cols x rows square cells, each with a round hole (quads from circle to square)."""
    bm = bmesh.new()
    for c in range(cols):
        for rw in range(rows):
            cx, cy = (c - (cols - 1) / 2) * pitch, ((rows - 1) / 2 - rw) * pitch
            inner, outer = [], []
            for k in range(segs):
                a = 2 * math.pi * k / segs + math.pi / segs
                inner.append(bm.verts.new((cx + r * math.cos(a), cy + r * math.sin(a), z)))
                d = max(abs(math.cos(a)), abs(math.sin(a)))
                outer.append(bm.verts.new((cx + pitch / 2 * math.cos(a) / d, cy + pitch / 2 * math.sin(a) / d, z)))
            for k in range(segs):
                bm.faces.new((inner[k], outer[k], outer[(k + 1) % segs], inner[(k + 1) % segs]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return W.mesh_object(name, me, mats, parent)


def plate96(name, mats, location=(0, 0, 0)):
    """96-well plate: frosted plastic skirt and deck with real holes, 96 wells, and per-column liquid objects
    (name_liq_C, origin at the well bottom, Z scale 0 = empty, 1 = full). Returns (root, columns)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    pl = plastic()
    L, Wd, H = PLATE
    gw, gh = COLS * PITCH, ROWS * PITCH
    deck = deck_with_holes(name + '_deck', COLS, ROWS, PITCH, WELL_R, H, [pl], root)
    # deck border between the well grid and the skirt
    for sx, sy, cx, cy in (((L - gw) / 2, Wd, -(gw + (L - gw) / 2) / 2, 0), ((L - gw) / 2, Wd, (gw + (L - gw) / 2) / 2, 0),
                           (gw, (Wd - gh) / 2, 0, -(gh + (Wd - gh) / 2) / 2), (gw, (Wd - gh) / 2, 0, (gh + (Wd - gh) / 2) / 2)):
        W.box(name + '_rim', (sx, sy, 0.0012), 0.0, [pl], root, (cx, cy, H - 0.0006))
    t, h = 0.0015, H - 0.0012                       # the skirt is a hollow wall round the plate, open underneath
    for sx, sy, cx, cy in ((L, t, 0, -Wd / 2 + t / 2), (L, t, 0, Wd / 2 - t / 2), (t, Wd, -L / 2 + t / 2, 0), (t, Wd, L / 2 - t / 2, 0)):
        W.box(name + '_skirt', (sx, sy, h), 0.0005, [pl], root, (cx, cy, h / 2))
    # wells: open-topped cups hanging from the deck (one mesh, bottom + wall, no lid)
    bm = bmesh.new()
    segs = 16
    for rw in range(ROWS):
        for c in range(COLS):
            x, y = well_xy(rw, c)
            z0, z1 = H - WELL_DEPTH, H + 0.0001
            bottom = [bm.verts.new((x + WELL_R * 0.92 * math.cos(2 * math.pi * k / segs + math.pi / segs),
                                    y + WELL_R * 0.92 * math.sin(2 * math.pi * k / segs + math.pi / segs), z0)) for k in range(segs)]
            top = [bm.verts.new((x + WELL_R * math.cos(2 * math.pi * k / segs + math.pi / segs),
                                 y + WELL_R * math.sin(2 * math.pi * k / segs + math.pi / segs), z1)) for k in range(segs)]
            bm.faces.new(bottom[::-1])
            for k in range(segs):
                bm.faces.new((bottom[k], bottom[(k + 1) % segs], top[(k + 1) % segs], top[k]))
    me = bpy.data.meshes.new(name + '_wells')
    bm.to_mesh(me)
    bm.free()
    # clear polystyrene: the coloured liquid shows through the well walls, as on a real ELISA plate
    W.mesh_object(name + '_wells', me, [W.mat('well_wall', (0.86, 0.90, 0.96), 0.15, coat=0.6, alpha=0.4)], root)
    W.box(name + '_a1', (0.004, 0.004, 0.0004), 0.0, [W.mat('annotation', W.PURPLE, 0.4)], root,
          (-L / 2 + 0.006, Wd / 2 - 0.006, H + 0.0002))          # A1 corner mark: orientation reads at a glance
    columns = []
    for c in range(COLS):
        bm = bmesh.new()
        x0 = well_xy(0, c)[0]
        for rw in range(ROWS):
            _, y = well_xy(rw, c)
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=WELL_R * 0.88, radius2=WELL_R * 0.9,
                                  depth=WELL_DEPTH * 0.82, matrix=Matrix.Translation((0, y, WELL_DEPTH * 0.41)))
        me = bpy.data.meshes.new(f'{name}_liq_{c}')
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        liq = W.mesh_object(f'{name}_liq_{c}', me, [liquid_mat('clear')], root)
        liq.location = (x0, 0, H - WELL_DEPTH + 0.0004)
        liq.scale = (1, 1, 0.0001)
        columns.append(liq)
    return root, columns


def set_liquid(obj, color_name):
    obj.data.materials.clear()
    obj.data.materials.append(liquid_mat(color_name))


def multichannel(name, channels=8, parent=None):
    """8-channel pipette, tips pointing down. Origin at the ends of the tips (centre), handle up +Z, nozzles along Y."""
    root = W.link(bpy.data.objects.new(name, None), parent)
    body = W.mat('pipette_body', (0.93, 0.94, 0.96), 0.3, coat=0.4)
    dark = W.mat('pipette_dark', (0.30, 0.32, 0.38), 0.35)
    accent = W.mat('tool', W.PURPLE, 0.35, coat=0.4)
    tip = W.mat('tip', (0.95, 0.97, 1.0), 0.15, coat=0.6, alpha=0.75)
    span = PITCH * (channels - 1)
    tip_len = 0.05
    for k in range(channels):
        y = (k - (channels - 1) / 2) * PITCH
        t = W.mesh_object(f'{name}_tip{k}', W.lathe(f'{name}_tip', [(0.0, 0.0), (0.0006, 0.0), (0.0029, tip_len),
                                                                     (0.0, tip_len)], 16), [tip], root)
        t.location = (0, y, 0)
        n = W.rod(f'{name}_nozzle{k}', 0.0024, 0.012, dark, root, 16)
        n.location = (0, y, tip_len - 0.003)
    W.box(name + '_manifold', (0.016, span + 0.016, 0.02), 0.004, [body], root, (0, 0, tip_len + 0.018))
    W.box(name + '_neck', (0.014, 0.022, 0.03), 0.004, [body], root, (0, 0, tip_len + 0.04))
    handle = W.mesh_object(name + '_handle', W.lathe(name + '_handle', [(0.0, 0.0), (0.012, 0.0), (0.014, 0.03), (0.013, 0.09),
                                                                         (0.0105, 0.11), (0.0, 0.11)], 32), [body], root)
    handle.location = (0, 0, tip_len + 0.05)
    hook = W.box(name + '_hook', (0.008, 0.012, 0.03), 0.003, [dark], root, (-0.014, 0, tip_len + 0.14))
    hook.rotation_euler = (0, math.radians(-25), 0)
    W.rod(name + '_plunger_rod', 0.003, 0.03, body, root).location = (0, 0, tip_len + 0.16)
    plunger = W.mesh_object(name + '_plunger', W.lathe(name + '_plunger', [(0.0, 0.0), (0.009, 0.0), (0.009, 0.008),
                                                                            (0.0, 0.009)], 24), [accent], root)
    plunger.location = (0, 0, tip_len + 0.186)
    W.box(name + '_display', (0.0012, 0.012, 0.018), 0.0005, [W.mat('lcd', (0.75, 0.86, 0.80), 0.2)], root,
          (0.0135, 0, tip_len + 0.075))
    return root, plunger


def single_pipette(name, parent=None):
    """Single-channel pipette with a tip, origin at the tip end, handle up +Z. Returns (root, plunger)."""
    root = W.link(bpy.data.objects.new(name, None), parent)
    body = W.mat('pipette_body', (0.93, 0.94, 0.96), 0.3, coat=0.4)
    accent = W.mat('tool', W.PURPLE, 0.35, coat=0.4)
    tip = W.mat('tip', (0.95, 0.97, 1.0), 0.15, coat=0.6, alpha=0.75)
    W.mesh_object(name + '_tip', W.lathe(name + '_tip', [(0.0, 0.0), (0.0005, 0.0), (0.0032, 0.055), (0.0, 0.055)], 16), [tip], root)
    W.mesh_object(name + '_shaft', W.lathe(name + '_shaft', [(0.0, 0.05), (0.0026, 0.05), (0.0045, 0.11), (0.0, 0.11)], 24), [body], root)
    W.mesh_object(name + '_handle', W.lathe(name + '_handle', [(0.0, 0.105), (0.011, 0.11), (0.013, 0.15), (0.012, 0.21),
                                                               (0.009, 0.225), (0.0, 0.225)], 32), [body], root)
    W.rod(name + '_plunger_rod', 0.003, 0.03, body, root).location = (0, 0, 0.22)
    plunger = W.mesh_object(name + '_plunger', W.lathe(name + '_plunger', [(0.0, 0.0), (0.008, 0.0), (0.008, 0.008),
                                                                            (0.0, 0.009)], 24), [accent], root)
    plunger.location = (0, 0, 0.245)
    return root, plunger


def reservoir(name, color='blue', location=(0, 0, 0)):
    """Reagent reservoir (trough) with liquid. Returns (root, liquid)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    L, Wd, H = 0.12, 0.075, 0.03
    wall = W.mat('reservoir', (0.94, 0.95, 0.97), 0.25, coat=0.4)
    W.box(name + '_floor', (L, Wd, 0.003), 0.001, [wall], root, (0, 0, 0.0015))
    for sx, sy, cx, cy in ((L, 0.003, 0, Wd / 2), (L, 0.003, 0, -Wd / 2), (0.003, Wd, L / 2, 0), (0.003, Wd, -L / 2, 0)):
        W.box(name + '_wall', (sx, sy, H), 0.001, [wall], root, (cx, cy, H / 2))
    liq = W.box(name + '_liq', (L - 0.006, Wd - 0.006, 0.014), 0.0005, [liquid_mat(color, 0.9)], root, (0, 0, 0.0))
    liq.data.transform(Matrix.Translation((0, 0, 0.007)))      # origin at the floor: scale Z = level
    liq.location = (0, 0, 0.003)
    return root, liq


def conical(name, mats, cap='cap_blue', color='clear', level=0.6, location=(0, 0, 0), size=0.05):
    """Conical centrifuge tube (50 mL by default) with screw cap and liquid. Returns (root, cap object, liquid)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    s = size / 0.05
    r, h = 0.0145 * s, 0.115 * s
    profile = [(0.0, 0.0), (0.004 * s, 0.002 * s), (r, 0.02 * s), (r, h)]
    W.mesh_object(name, W.lathe(name, profile, 48), [mats['clear']], root)
    liq_h = (h - 0.02 * s) * level + 0.02 * s
    lp = [(0.0, 0.0025 * s), (0.0035 * s, 0.0035 * s), (r - 0.001, 0.0205 * s), (r - 0.001, liq_h), (0.0, liq_h)]
    liq = W.mesh_object(name + '_liq', W.lathe(name + '_liq', lp, 48), [liquid_mat(color)], root)
    c = W.mesh_object(name + '_cap', W.lathe(name + '_cap', [(0.0, 0.0), (r + 0.0018, 0.0), (r + 0.0018, 0.016 * s),
                                                              (0.0, 0.0165 * s)], 48), [mats[cap]], root)
    c.location = (0, 0, h - 0.004 * s)
    holder = W.mat('tube_rack_foam', (0.96, 0.96, 0.95), 0.6)          # conical tubes stand in a rack block
    W.box(name + '_rack', (0.045 * s, 0.045 * s, 0.035 * s), 0.003, [holder], root, (0, 0, 0.0175 * s))
    return root, c, liq


def microtube(name, mats, color='clear', location=(0, 0, 0), cap='cap_white'):
    """1.5 mL microcentrifuge tube with closed lid and liquid. Returns root."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    profile = [(0.0, 0.0), (0.002, 0.001), (0.0045, 0.018), (0.0052, 0.038)]
    W.mesh_object(name, W.lathe(name, profile, 32), [mats['clear']], root)
    W.mesh_object(name + '_liq', W.lathe(name + '_liq', [(0.0, 0.0012), (0.0019, 0.0018), (0.0042, 0.016), (0.0, 0.016)], 32),
                  [liquid_mat(color)], root)
    W.mesh_object(name + '_cap', W.lathe(name + '_cap', [(0.0, 0.0), (0.0062, 0.0), (0.0062, 0.004), (0.0, 0.0045)], 32),
                  [mats[cap]], root).location = (0, 0, 0.037)
    return root


def seal_film(name, parent=None):
    """Adhesive plate seal: a thin clear film with a white tab, origin at the A1 edge (unrolls along +X)."""
    film = W.mat('seal_film', (0.80, 0.88, 1.0), 0.1, coat=0.8, alpha=0.62)
    root = W.link(bpy.data.objects.new(name, None), parent)
    f = W.box(name + '_film', (PLATE[0] + 0.004, PLATE[1] + 0.004, 0.0003), 0.0, [film], root, (0, 0, 0))
    f.data.transform(Matrix.Translation(((PLATE[0] + 0.004) / 2, 0, 0)))
    f.location = (0, 0, 0)
    tab = W.box(name + '_tab', (0.012, PLATE[1] + 0.004, 0.0004), 0.0, [W.mat('seal_tab', (0.97, 0.97, 0.97), 0.5)], root, (0, 0, 0))
    tab.data.transform(Matrix.Translation((PLATE[0] + 0.01, 0, 0)))
    return root, f, tab


def fridge(name, location=(0, 0, 0)):
    """Lab refrigerator interior seen from the front: white cabinet, wire shelf, cold light, and a door hinged on the
    left (door rotates about Z; 0 = open towards the camera). Returns (root, door, shelf height)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    white = W.mat('fridge_white', (0.95, 0.96, 0.97), 0.35, coat=0.2)
    inner = W.mat('fridge_inner', W.IDENTITY['inner'], 0.5)     # tinted inside, so white labware stands out in it
    Wd, D, H = 0.46, 0.40, 0.55
    W.box(name + '_back', (Wd, 0.02, H), 0.004, [inner], root, (0, D / 2, H / 2))
    for sx in (-1, 1):
        W.box(name + '_side', (0.02, D, H), 0.004, [inner], root, (sx * Wd / 2, 0, H / 2))
    W.box(name + '_top', (Wd + 0.02, D, 0.02), 0.004, [white], root, (0, 0, H))
    W.box(name + '_floor', (Wd, D, 0.02), 0.004, [inner], root, (0, 0, 0.01))
    shelf_z = 0.16
    wire = W.mat('metal', (0.80, 0.82, 0.85), 0.25, metal=1.0)
    for k in range(13):
        r = W.rod(f'{name}_wire{k}', 0.0012, D - 0.03, wire, root, 8)
        r.rotation_euler = (math.radians(-90), 0, 0)
        r.location = (-Wd / 2 + 0.02 + k * (Wd - 0.04) / 12, -(D - 0.03) / 2, shelf_z)
    W.box(name + '_shelf_rail', (Wd - 0.02, 0.006, 0.006), 0.001, [wire], root, (0, -(D - 0.03) / 2, shelf_z))
    hinge = W.link(bpy.data.objects.new(name + '_hinge', None), root)
    hinge.location = (-Wd / 2 - 0.01, -D / 2 - 0.01, 0)
    door = W.box(name + '_door', (Wd + 0.02, 0.03, H + 0.02), 0.006, [white], hinge, (0, 0, (H + 0.02) / 2))
    door.data.transform(Matrix.Translation(((Wd + 0.02) / 2, 0, 0)))
    door.location = (0, 0, (H + 0.02) / 2)
    handle = W.box(name + '_handle', (0.012, 0.02, 0.16), 0.004, [W.mat('pipette_dark', (0.30, 0.32, 0.38), 0.35)], door,
                   (Wd - 0.03, -0.025, 0.0))
    light = bpy.data.lights.new(name + '_light', 'AREA')
    light.energy, light.size, light.color = 25.0, 0.3, (0.80, 0.90, 1.0)
    lo = W.link(bpy.data.objects.new(name + '_light', light), root)
    lo.location = (0, 0, H - 0.03)
    return root, hinge, shelf_z


def washer(name, location=(0, 0, 0)):
    """Automated plate washer: grey instrument with a plate carrier and an 8-needle manifold that moves over the
    plate. Returns (root, carriage (plate goes here, slides along Y), manifold (moves along X and Z), deck height)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    grey = W.mat('instrument', (0.80, 0.82, 0.86), 0.4, coat=0.3)
    dark = W.mat('pipette_dark', (0.30, 0.32, 0.38), 0.35)
    W.box(name + '_base', (0.36, 0.34, 0.07), 0.01, [grey], root, (0, 0.02, 0.035))
    W.box(name + '_tower', (0.36, 0.12, 0.20), 0.01, [grey], root, (0, 0.13, 0.17))
    W.box(name + '_panel', (0.10, 0.004, 0.05), 0.002, [W.mat('lcd', (0.75, 0.86, 0.80), 0.2)], root, (0.11, 0.068, 0.20))
    W.box(name + '_stripe', (0.36, 0.004, 0.012), 0.001, [W.mat('tool', W.PURPLE, 0.35, coat=0.4)], root, (0, 0.068, 0.12))
    carriage = W.link(bpy.data.objects.new(name + '_carriage', None), root)
    carriage.location = (0, -0.02, 0.07)
    W.box(name + '_tray', (0.14, 0.095, 0.006), 0.002, [dark], carriage, (0, 0, 0.003))
    manifold = W.link(bpy.data.objects.new(name + '_manifold', None), root)
    manifold.location = (0, -0.02, 0.07 + 0.006 + PLATE[2] + 0.03)
    W.box(name + '_head', (0.012, 0.085, 0.016), 0.003, [dark], manifold, (0, 0, 0.012))
    for k in range(ROWS):
        n = W.rod(f'{name}_needle{k}', 0.0007, 0.012, W.mat('metal', (0.80, 0.82, 0.85), 0.25, metal=1.0), manifold, 8)
        n.location = (0, ((ROWS - 1) / 2 - k) * PITCH, 0.0)
    W.box(name + '_arm', (0.01, 0.02, 0.08), 0.002, [grey], manifold, (0, 0.06, 0.05))
    return root, carriage, manifold, 0.07 + 0.006


def paper_towels(name, location=(0, 0, 0)):
    """A small stack of paper towels. Returns (root, top height)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    paper = W.mat('paper', (0.97, 0.97, 0.95), 0.95, bump=(1600.0, 0.5))
    for k in range(4):
        b = W.box(f'{name}_{k}', (0.20, 0.15, 0.0025), 0.0008, [paper], root, (0.002 * (k % 2), -0.002 * (k % 3), 0.00125 + k * 0.0025))
        b.rotation_euler = (0, 0, math.radians(1.5 * (k - 1.5)))
    return root, 0.01


def waste_basin(name, location=(0, 0, 0)):
    """Waste basin (sink stand-in) the plate is emptied into. Returns root."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    steel = W.mat('basin_steel', (0.78, 0.80, 0.83), 0.25, metal=0.9)
    prof = [(0.0, 0.0), (0.06, 0.0)] + W.arc(0.06, 0.01, 0.01, -math.pi / 2, 0.0, 3)[1:] + [(0.075, 0.05), (0.077, 0.052)]
    b = W.mesh_object(name, W.lathe(name, prof, 48), [steel], root)
    b.modifiers.new('solid', 'SOLIDIFY').thickness = 0.002
    b.scale = (1.35, 1.0, 1.0)
    return root


def lab_timer(name, text='60:00', location=(0, 0, 0)):
    """Digital lab timer standing on the bench, its display facing -Y. Returns (root, text object)."""
    root = W.link(bpy.data.objects.new(name, None))
    root.location = location
    body = W.box(name + '_body', (0.075, 0.03, 0.055), 0.008, [W.mat('tool', W.PURPLE, 0.35, coat=0.4)], root, (0, 0, 0.0275))
    body.rotation_euler = (math.radians(-12), 0, 0)
    W.box(name + '_screen', (0.058, 0.004, 0.028), 0.002, [W.mat('lcd', (0.75, 0.86, 0.80), 0.2)], body, (0, -0.0145, 0.004))
    cu = bpy.data.curves.new(name + '_digits', 'FONT')
    cu.body, cu.size, cu.align_x, cu.align_y = text, 0.016, 'CENTER', 'CENTER'
    digits = W.link(bpy.data.objects.new(name + '_digits', cu), body)
    digits.data.materials.append(W.mat('marker_black', (0.06, 0.06, 0.07), 0.4))
    digits.location, digits.rotation_euler = (0, -0.0168, 0.004), (math.radians(90), 0, 0)
    return root, digits


def seal_paddle(name):
    """Plate-seal applicator: a flat purple blade with a short grip; origin at the middle of the blade's lower edge,
    blade across Y (spans the plate's width), grip up +Z."""
    root = W.link(bpy.data.objects.new(name, None))
    tool = W.mat('tool', W.PURPLE, 0.35, coat=0.4)
    blade = W.box(name + '_blade', (0.004, 0.095, 0.035), 0.0012, [tool], root, (0, 0, 0.0175))
    W.box(name + '_grip', (0.012, 0.03, 0.05), 0.004, [tool], root, (0.004, 0.0, 0.055))
    return root


def lid(name, parent=None):
    """Plate lid (clear), origin at its bottom centre."""
    m = W.mat('plate_lid', (0.93, 0.96, 1.0), 0.12, coat=0.6, alpha=0.4)
    return W.box(name, (PLATE[0] + 0.003, PLATE[1] + 0.003, 0.008), 0.002, [m], parent, (0, 0, 0.004))
