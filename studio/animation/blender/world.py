"""JoVE 3D pilot: the shared lab world.

Every shot builds its scene from these functions, so colours, materials, proportions and lighting are identical across
the whole film (continuity by construction). Units are metres and the bench top is at z = 0.
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

FPS = 30

# One palette for the whole film (sRGB).
GLOVE = (0.10, 0.36, 0.90)      # blue nitrile gloves
COAT = (0.58, 0.45, 0.86)       # lavender lab coat
CUFF = (0.96, 0.96, 0.97)       # white knit cuff
BENCH = (0.94, 0.93, 0.91)      # white benchtop
WALL = (0.70, 0.76, 0.84)       # light gray walls
FOAM = (0.20, 0.42, 0.95)       # blue foam plugs
FOOD = (0.55, 0.32, 0.12)       # fly food
MARK = (0.05, 0.05, 0.06)       # marker line
FLY_BODY = (0.80, 0.60, 0.34)
FLY_DARK = (0.30, 0.19, 0.10)
FLY_EYE = (0.80, 0.06, 0.04)

# Per-video visual identity: each video gets its own set (bench, walls, background panel, presentation stage, the
# inside of fridges and incubators, the shelf arrangement), so two videos never look like repeats of each other. Every
# bench is a mid-to-dark resin tone, so white and clear labware always stands out against it; gloves and lab coat stay the house style.
# plan.choose_identity() picks one per video (plan['identity']); the engine sets IDENTITY before it builds a shot.
# stage: (backdrop bottom, backdrop top, floor) of the dark presentation stage.
IDENTITIES = {
    'slate': dict(bench=(0.36, 0.40, 0.46), wall=(0.72, 0.77, 0.84), panel=(0.80, 0.75, 0.94), inner=(0.34, 0.42, 0.55),
                  stage=((0.05, 0.05, 0.14), (0.25, 0.19, 0.48), (0.07, 0.07, 0.14)), seed=7),
    'sage': dict(bench=(0.36, 0.44, 0.39), wall=(0.78, 0.83, 0.78), panel=(0.66, 0.84, 0.76), inner=(0.32, 0.45, 0.41),
                 stage=((0.03, 0.08, 0.07), (0.10, 0.32, 0.28), (0.04, 0.09, 0.08)), seed=11),
    'sand': dict(bench=(0.46, 0.41, 0.35), wall=(0.85, 0.81, 0.75), panel=(0.95, 0.80, 0.66), inner=(0.48, 0.42, 0.36),
                 stage=((0.08, 0.05, 0.04), (0.38, 0.22, 0.16), (0.10, 0.07, 0.06)), seed=23),
    'steel': dict(bench=(0.30, 0.33, 0.37), wall=(0.66, 0.71, 0.78), panel=(0.64, 0.77, 0.95), inner=(0.30, 0.36, 0.46),
                  stage=((0.03, 0.05, 0.10), (0.10, 0.22, 0.42), (0.05, 0.06, 0.10)), seed=31),
    'plum': dict(bench=(0.40, 0.36, 0.44), wall=(0.80, 0.76, 0.84), panel=(0.86, 0.70, 0.86), inner=(0.40, 0.34, 0.46),
                 stage=((0.07, 0.03, 0.08), (0.32, 0.14, 0.36), (0.09, 0.05, 0.10)), seed=43),
    'teal': dict(bench=(0.31, 0.42, 0.44), wall=(0.75, 0.83, 0.85), panel=(0.98, 0.84, 0.60), inner=(0.28, 0.42, 0.46),
                 stage=((0.02, 0.07, 0.09), (0.06, 0.30, 0.36), (0.03, 0.08, 0.10)), seed=59),
}
IDENTITY = IDENTITIES['slate']

TUBE_R, TUBE_WALL, TUBE_L = 0.0125, 0.0012, 0.20   # climbing tube: 25 mm wide, 20 cm tall
MARK_Z = 0.08                                       # scoring line 8 cm above the base
FLY_SCALE = 1.8                                     # flies drawn larger than life so they read on screen


def lin(c, a=1.0):
    f = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return (f(c[0]), f(c[1]), f(c[2]), a)


# ---------------------------------------------------------------- materials

def mat(name, color, rough=0.5, **kw):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = lin(color)
    b.inputs['Roughness'].default_value = rough
    for key, socket in (('metal', 'Metallic'), ('trans', 'Transmission Weight'), ('ior', 'IOR'), ('coat', 'Coat Weight'),
                        ('sheen', 'Sheen Weight'), ('sss', 'Subsurface Weight'), ('alpha', 'Alpha'),
                        ('spec', 'Specular IOR Level')):
        if key in kw:
            b.inputs[socket].default_value = kw[key]
    if kw.get('trans'):
        for attr, value in (('use_raytrace_refraction', True), ('thickness_mode', 'SLAB')):
            if hasattr(m, attr):
                setattr(m, attr, value)
    if kw.get('alpha', 1.0) < 1.0 and hasattr(m, 'surface_render_method'):
        m.surface_render_method = 'BLENDED'
    if kw.get('bump'):
        scale, strength = kw['bump']
        tex = nodes.new('ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = scale
        tex.inputs['Detail'].default_value = 8.0
        bump = nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = strength
        bump.inputs['Distance'].default_value = 0.0004
        links.new(tex.outputs['Fac'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], b.inputs['Normal'])
    m.diffuse_color = lin(color)
    return m


def mat_bands(name, light, dark, period, rough=0.45):
    """Dark stripes across the fly's abdomen (along its local X axis)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = mat(name, light, rough)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    coord = nodes.new('ShaderNodeTexCoord')
    wave = nodes.new('ShaderNodeTexWave')
    wave.wave_type, wave.bands_direction = 'BANDS', 'X'
    wave.inputs['Scale'].default_value = 0.314 / period
    wave.inputs['Distortion'].default_value = 0.0
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.55, 0.75
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = lin(light), lin(dark)
    links.new(coord.outputs['Object'], wave.inputs['Vector'])
    links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], nodes['Principled BSDF'].inputs['Base Color'])
    return m


def mat_glass(name, tint=(0.97, 0.985, 1.0), edge=0.7, gloss=0.03):
    """Stylized animation glass: see-through without refraction (contents stay crisp), reflections and a soft bright
    rim at grazing angles so the tube's outline always reads."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    out = nodes.new('ShaderNodeOutputMaterial')
    clear = nodes.new('ShaderNodeBsdfTransparent')
    clear.inputs['Color'].default_value = lin(tint)
    try:
        gl = nodes.new('ShaderNodeBsdfGlossy')
    except RuntimeError:
        gl = nodes.new('ShaderNodeBsdfAnisotropic')
    gl.inputs['Roughness'].default_value = gloss
    rim_diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    rim_diffuse.inputs['Color'].default_value = lin((0.93, 0.96, 1.0))
    rim_glow = nodes.new('ShaderNodeEmission')
    rim_glow.inputs['Color'].default_value = lin((0.93, 0.96, 1.0))
    rim_glow.inputs['Strength'].default_value = 0.6        # keeps the outline bright on the shadow side too
    rim = nodes.new('ShaderNodeAddShader')
    links.new(rim_diffuse.outputs[0], rim.inputs[0])
    links.new(rim_glow.outputs[0], rim.inputs[1])
    fresnel = nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.5
    soften = nodes.new('ShaderNodeMath')
    soften.operation = 'MULTIPLY'
    soften.inputs[1].default_value = 0.45                  # gentler reflections: no dark metallic edges
    weight = nodes.new('ShaderNodeLayerWeight')
    weight.inputs['Blend'].default_value = 0.3
    power = nodes.new('ShaderNodeMath')
    power.operation = 'POWER'
    power.inputs[1].default_value = 2.0
    scale = nodes.new('ShaderNodeMath')
    scale.operation = 'MULTIPLY'
    scale.inputs[1].default_value = edge
    reflect = nodes.new('ShaderNodeMixShader')
    outline = nodes.new('ShaderNodeMixShader')
    links.new(fresnel.outputs['Fac'], soften.inputs[0])
    links.new(soften.outputs[0], reflect.inputs['Fac'])
    links.new(clear.outputs[0], reflect.inputs[1])
    links.new(gl.outputs[0], reflect.inputs[2])
    links.new(weight.outputs['Facing'], power.inputs[0])
    links.new(power.outputs[0], scale.inputs[0])
    links.new(scale.outputs[0], outline.inputs['Fac'])
    links.new(reflect.outputs[0], outline.inputs[1])
    links.new(rim.outputs[0], outline.inputs[2])
    links.new(outline.outputs[0], out.inputs['Surface'])
    m.diffuse_color = lin(tint, 0.2)
    return m


def materials():
    return dict(
        glove=mat('glove', GLOVE, 0.46, coat=0.08, sheen=0.25, sss=0.02),
        coat=mat('coat', COAT, 0.85, sheen=0.4, bump=(900.0, 0.15)),
        cuff=mat('cuff', CUFF, 0.9, sheen=0.3, bump=(1400.0, 0.25)),
        bench=mat('bench', IDENTITY['bench'], 0.28, coat=0.3),
        wall=mat('wall', IDENTITY['wall'], 0.85),
        shelf=mat('shelf', (0.90, 0.91, 0.92), 0.4),
        clear=mat_glass('clear'),
        glass=mat_glass('glass', (0.95, 0.975, 1.0), 0.45),
        glass_far=mat('glass_far', (0.84, 0.89, 0.95), 0.12, coat=0.6),
        foam=mat('foam', FOAM, 0.95, bump=(1500.0, 0.6)),
        food=mat('food', FOOD, 0.75, bump=(700.0, 0.5)),
        mark=mat('mark', MARK, 0.6),
        fly_body=mat('fly_body', FLY_BODY, 0.45, sheen=0.3),
        fly_eye=mat('fly_eye', FLY_EYE, 0.22, coat=0.6),
        fly_abdomen=mat_bands('fly_abdomen', FLY_BODY, FLY_DARK, 0.00042 * FLY_SCALE),
        fly_wing=mat('fly_wing', (0.85, 0.9, 1.0), 0.08, alpha=0.28, coat=0.5),
        fly_leg=mat('fly_leg', (0.22, 0.14, 0.08), 0.5),
        cap_orange=mat('cap_orange', (0.95, 0.45, 0.12), 0.4),
        cap_blue=mat('cap_blue', (0.20, 0.45, 0.85), 0.4),
        cap_white=mat('cap_white', (0.94, 0.94, 0.94), 0.4),
        liquid=mat('liquid', (0.92, 0.96, 1.0), 0.02, trans=1.0, ior=1.33),
    )


# ---------------------------------------------------------------- mesh helpers

def link(obj, parent=None, collection=None):
    (collection or bpy.context.scene.collection).objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def mesh_object(name, me, mats=(), parent=None):
    for m in mats:
        me.materials.append(m)
    return link(bpy.data.objects.new(name, me), parent)


def arc(cx, cz, r, a0, a1, n=6):
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in (a0 + (a1 - a0) * i / n for i in range(n + 1))]


def lathe(name, profile, segments=64):
    """Revolve a (radius, z) profile around Z into a smooth closed or open surface."""
    bm = bmesh.new()
    verts = [bm.verts.new((r, 0.0, z)) for r, z in profile]
    edges = [bm.edges.new((a, b)) for a, b in zip(verts, verts[1:])]
    bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=segments,
                   use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    return me


def box(name, size, bevel=0.0, mats=(), parent=None, location=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = mesh_object(name, me, mats, parent)
    obj.location = location
    if bevel:
        mod = obj.modifiers.new('bevel', 'BEVEL')
        mod.width, mod.segments, mod.limit_method = bevel, 4, 'ANGLE'
        me.shade_smooth()
        obj.modifiers.new('smooth', 'WEIGHTED_NORMAL')
    return obj


# ---------------------------------------------------------------- lab equipment

def tube_profile(r, length, wall, bottom=0.0015, corner=0.003):
    rin = r - wall
    outer = [(0.0, 0.0)] + arc(r - corner, corner, corner, -math.pi / 2, 0.0) + [(r, length - wall / 2)]
    rim = arc(r - wall / 2, length - wall / 2, wall / 2, 0.0, math.pi, 4)
    inner = [(rin, bottom + corner - wall)] + arc(rin - (corner - wall), bottom + corner - wall, corner - wall, 0.0, -math.pi / 2)
    return outer + rim[1:] + inner + [(0.0, bottom)]


def tube(name, mats, parent=None, location=(0, 0, 0), length=TUBE_L, mark=True, plug=True, simple=False):
    """Clear climbing tube with a rounded closed base, optional scoring line and blue foam plug.
    simple=True draws only the outer surface (half the see-through layers) for out-of-focus background tubes."""
    if simple:
        profile = [(0.0, 0.0)] + arc(TUBE_R - 0.003, 0.003, 0.003, -math.pi / 2, 0.0) + [(TUBE_R, length)]
    else:
        profile = tube_profile(TUBE_R, length, TUBE_WALL)
    obj = mesh_object(name, lathe(name, profile, 32 if simple else 64), [mats['clear']], parent)
    obj.location = location
    if mark:
        band = lathe(name + '_mark', [(TUBE_R + 0.00012, MARK_Z - 0.0007), (TUBE_R + 0.00022, MARK_Z - 0.0006),
                                      (TUBE_R + 0.00022, MARK_Z + 0.0006), (TUBE_R + 0.00012, MARK_Z + 0.0007)])
        mesh_object(name + '_mark', band, [mats['mark']], obj)
    if plug:
        foam_plug(name + '_plug', mats, obj, length)
    return obj


def foam_plug(name, mats, parent, top):
    rp, h = TUBE_R - TUBE_WALL + 0.0003, 0.026
    profile = [(0.0, 0.0)] + arc(rp - 0.002, 0.002, 0.002, -math.pi / 2, 0.0) + arc(rp - 0.005, h - 0.005, 0.005, 0.0, math.pi / 2) + [(0.0, h)]
    obj = mesh_object(name, lathe(name, profile, 48), [mats['foam']], parent)
    obj.location = (0, 0, top - 0.018)
    return obj


def vial(name, mats, parent=None, location=(0, 0, 0), food=True, plug=True, far=False):
    """far=True: solid frosted look for blurred background vials (much cheaper to render than see-through)."""
    obj = mesh_object(name, lathe(name, tube_profile(TUBE_R, 0.095, TUBE_WALL), 32 if far else 64), [mats['glass_far' if far else 'clear']], parent)
    obj.location = location
    if food:
        rin = TUBE_R - TUBE_WALL - 0.0002
        mesh_object(name + '_food', lathe(name + '_food', [(0.0, 0.0016), (rin, 0.0016), (rin, 0.020), (rin * 0.6, 0.0215), (0.0, 0.0218)], 48),
                    [mats['food']], obj)
    if plug:
        foam_plug(name + '_plug', mats, obj, 0.095)
    return obj


def funnel(name, mats, parent=None, location=(0, 0, 0)):
    profile = [(0.0042, 0.0), (0.0042, 0.016)] + [(0.0042 + (0.019 - 0.0042) * t, 0.016 + 0.022 * t) for t in (0.25, 0.5, 0.75, 1.0)] + [(0.0195, 0.0385)]
    me = lathe(name, profile, 48)
    obj = mesh_object(name, me, [mat('funnel', (0.95, 0.95, 0.96), 0.3, sss=0.15)], parent)
    obj.modifiers.new('solid', 'SOLIDIFY').thickness = 0.0008
    obj.location = location
    return obj


PURPLE = (0.45, 0.24, 0.72)          # JoVE accent for tools and annotations


def rod(name, radius, length, material, parent=None, segments=24):
    """Cylinder along +Z from 0 to length (origin at its base)."""
    return mesh_object(name, lathe(name, [(0.0, 0.0), (radius, 0.0), (radius, length), (0.0, length)], segments), [material], parent)


def fly_pad(name, mats, location=(0, 0, 0)):
    """CO2 fly pad: white porous pad on a gray tray with its gas line. Returns (root, pad surface height)."""
    root = link(bpy.data.objects.new(name, None))
    root.location = location
    box(name + '_tray', (0.13, 0.095, 0.010), 0.003, [mat('pad_tray', (0.55, 0.58, 0.62), 0.45)], root, (0, 0, 0.005))
    box(name + '_pad', (0.115, 0.08, 0.006), 0.002, [mat('pad', (0.97, 0.97, 0.96), 0.95, bump=(2500.0, 0.35))], root, (0, 0, 0.013))
    line = rod(name + '_gas', 0.0028, 0.25, mat('gas_line', (0.85, 0.88, 0.92), 0.2, trans=0.0, coat=0.5), root)
    line.rotation_euler = (math.radians(-90), 0, 0)
    line.location = (0.045, 0.047, 0.006)
    return root, 0.016


def brush(name, mats, parent=None):
    """Fine paintbrush with the origin at the bristle tip; the handle runs along +Z."""
    root = link(bpy.data.objects.new(name, None), parent)
    mesh_object(name + '_bristle', lathe(name + '_bristle', [(0.0, 0.0), (0.0009, 0.002), (0.0022, 0.009), (0.0024, 0.013), (0.0, 0.013)], 24),
                [mat('bristle', (0.22, 0.15, 0.10), 0.6)], root)
    mesh_object(name + '_ferrule', lathe(name + '_ferrule', [(0.0, 0.012), (0.0026, 0.012), (0.0029, 0.026), (0.0, 0.026)], 24),
                [mat('metal', (0.80, 0.82, 0.85), 0.25, metal=1.0)], root)
    mesh_object(name + '_handle', lathe(name + '_handle', [(0.0, 0.025), (0.0034, 0.025), (0.0040, 0.06), (0.0028, 0.165)]
                                        + arc(0.0, 0.165, 0.0028, 0.0, math.pi / 2, 3)[1:], 24), [mat('tool', PURPLE, 0.35, coat=0.4)], root)
    return root


def marker(name, mats, parent=None):
    """Lab marker with the origin at the felt tip; the body runs along +Z."""
    root = link(bpy.data.objects.new(name, None), parent)
    black = mat('marker_black', (0.06, 0.06, 0.07), 0.4)
    mesh_object(name + '_tip', lathe(name + '_tip', [(0.0, 0.0), (0.0009, 0.0006), (0.0016, 0.004), (0.0016, 0.006), (0.0, 0.006)], 16), [black], root)
    mesh_object(name + '_nose', lathe(name + '_nose', [(0.0, 0.005), (0.0040, 0.008), (0.0056, 0.015), (0.0, 0.015)], 24), [black], root)
    mesh_object(name + '_body', lathe(name + '_body', [(0.0, 0.014), (0.0058, 0.014), (0.0058, 0.105), (0.0, 0.105)], 24),
                [mat('marker_body', (0.96, 0.96, 0.97), 0.35)], root)
    mesh_object(name + '_end', lathe(name + '_end', [(0.0, 0.104), (0.0060, 0.104), (0.0060, 0.128)] + arc(0.0, 0.128, 0.0060, 0.0, math.pi / 2, 3)[1:], 24),
                [mat('tool', PURPLE, 0.35, coat=0.4)], root)
    return root


def mat_reveal(name, color):
    """Marker ink that appears around the tube as `reveal` (node 'reveal', 0..1) grows, starting at the front (-Y)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = mat(name, color, 0.55)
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
    from_front = op('DIVIDE', op('ABSOLUTE', op('SUBTRACT', op('FLOORED_MODULO', op('ADD', angle, value=1.5 * math.pi), value=2 * math.pi), value=math.pi)), value=math.pi)
    reveal = nodes.new('ShaderNodeValue')
    reveal.name = reveal.label = 'reveal'
    reveal.outputs[0].default_value = 1.0
    shown = op('LESS_THAN', from_front, reveal.outputs[0])
    hide = nodes.new('ShaderNodeBsdfTransparent')
    mix = nodes.new('ShaderNodeMixShader')
    links.new(shown, mix.inputs['Fac'])
    links.new(hide.outputs[0], mix.inputs[1])
    links.new(nodes['Principled BSDF'].outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes['Material Output'].inputs['Surface'])
    return m


def dimension(name, height, parent=None, location=(0, 0, 0)):
    """Vertical dimension line with arrowheads and end ticks, from z=0 to z=height."""
    root = link(bpy.data.objects.new(name, None), parent)
    root.location = location
    ink = mat('annotation', PURPLE, 0.4)
    rod(name + '_line', 0.0007, height, ink, root, 12)
    for z, flip in ((0.0, False), (height, True)):
        cone = mesh_object(name + f'_arrow{int(flip)}', lathe(name + '_arrow', [(0.0, 0.0), (0.0028, 0.0), (0.0, 0.008)], 16), [ink], root)
        cone.location = (0, 0, z)
        if flip:
            cone.rotation_euler = (math.pi, 0, 0)
        tick = rod(name + f'_tick{int(flip)}', 0.0006, 0.012, ink, root, 8)
        tick.rotation_euler = (0, math.radians(90), 0)
        tick.location = (-0.006, 0, z)
    return root


def apparatus(name, mats, count=8, spacing=0.05, length=0.10):
    """Countercurrent apparatus: a fixed lower row of `count` open climbing tubes, numbered 1..count, and a sliding upper
    carriage of count-1 'distal' tubes mounted mouth-down above them. Returns (root, carriage, lower, upper, geometry)."""
    root = link(bpy.data.objects.new(name, None))
    white = mats['cap_white']
    width = spacing * (count - 1) + 0.06
    xs = [(i - (count - 1) / 2) * spacing for i in range(count)]
    box(name + '_base', (width, 0.07, 0.014), 0.003, [white], root, (0, 0, 0.007))
    frame = mat('frame_bar', (0.20, 0.22, 0.28), 0.4)
    box(name + '_lower_bar', (width, 0.014, 0.022), 0.003, [frame], root, (0, 0.022, 0.06))       # frame bars sit behind
    lower = [tube(f'{name}_low{i + 1}', mats, root, (xs[i], 0, 0.014), length, mark=False, plug=False) for i in range(count)]
    collar = mat('collar', PURPLE, 0.4, coat=0.3)
    for i in range(count):                                    # purple collars mark where the two rows meet
        c = mesh_object(f'{name}_collar{i + 1}', lathe(f'{name}_collar{i + 1}', [(TUBE_R + 0.0002, 0.0), (TUBE_R + 0.0016, 0.0),
                                                                              (TUBE_R + 0.0016, 0.006), (TUBE_R + 0.0002, 0.006)], 48), [collar], root)
        c.location = (xs[i], 0, 0.014 + length - 0.006)
    carriage = link(bpy.data.objects.new(name + '_carriage', None), root)
    gap = 0.004
    top = 0.014 + length * 2 + gap
    box(name + '_upper_bar', (width + spacing, 0.014, 0.022), 0.003, [frame], carriage, (spacing / 2, 0.022, top - 0.04))
    upper = []
    for i in range(count - 1):
        u = tube(f'{name}_up{i + 1}', mats, carriage, (xs[i], 0, top), length, mark=False, plug=False)
        u.rotation_euler = (math.pi, 0, 0)          # mouth down, closed end on top
        upper.append(u)
    for i, x in enumerate(xs):                       # tube numbers on the base
        cu = bpy.data.curves.new(f'{name}_n{i + 1}', 'FONT')
        cu.body, cu.size, cu.extrude, cu.align_x = str(i + 1), 0.016, 0.0008, 'CENTER'
        t = link(bpy.data.objects.new(f'{name}_n{i + 1}', cu), root)
        t.data.materials.append(mat('annotation', PURPLE, 0.4))
        t.location, t.rotation_euler = (x, -0.0352, 0.002), (math.radians(90), 0, 0)
    return root, carriage, lower, upper, dict(xs=xs, spacing=spacing, base=0.014, length=length, top=top)


def bottle(name, mats, cap, height, radius, location, parent=None):
    neck = radius * 0.45
    profile = ([(0.0, 0.0)] + arc(radius - 0.004, 0.004, 0.004, -math.pi / 2, 0.0) + [(radius, height * 0.72)]
               + arc(neck, height * 0.72, radius - neck, 0.0, math.pi / 2, 5)[1:] + [(neck, height * 0.88), (0.0, height * 0.88)])
    obj = mesh_object(name, lathe(name, profile, 40), [mats['glass_far']], parent)        # background only: solid frosted look
    obj.location = location
    cap_profile = [(0.0, 0.0), (neck * 1.25, 0.0), (neck * 1.25, height * 0.14)] + arc(neck * 1.25 - 0.002, height * 0.14, 0.002, 0.0, math.pi / 2, 3) + [(0.0, height * 0.14 + 0.002)]
    c = mesh_object(name + '_cap', lathe(name + '_cap', cap_profile, 32), [mats[cap]], obj)
    c.location = (0, 0, height * 0.86)
    return obj


# ---------------------------------------------------------------- flies

def fly_mesh(mats):
    me = bpy.data.meshes.get('fly')
    if me:
        return me
    S = 0.001 * FLY_SCALE
    bm = bmesh.new()

    def part(res, index):
        for f in {f for v in res['verts'] for f in v.link_faces}:
            f.material_index = index

    def ellipsoid(center, radii, index, rot=None, segs=(16, 10)):
        m = (Matrix.Translation(Vector(center) * S) @ (rot.to_matrix().to_4x4() if rot else Matrix.Identity(4))
             @ Matrix.Diagonal((radii[0] * S, radii[1] * S, radii[2] * S, 1.0)))
        part(bmesh.ops.create_uvsphere(bm, u_segments=segs[0], v_segments=segs[1], radius=1.0, matrix=m), index)

    def leg(start, direction, length, radius, index=4):
        d = Vector(direction).normalized()
        rot = Vector((0, 0, 1)).rotation_difference(d).to_matrix().to_4x4()
        center = Vector(start) * S + d * (length * S / 2)
        m = Matrix.Translation(center) @ rot
        part(bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=radius * S, radius2=radius * S * 0.75,
                                   depth=length * S, matrix=m), index)
        return Vector(start) + d * length

    ellipsoid((0.0, 0.0, 0.0), (0.55, 0.45, 0.42), 0)                       # thorax
    ellipsoid((0.62, 0.0, 0.04), (0.26, 0.34, 0.30), 0)                     # head
    for s in (1, -1):
        ellipsoid((0.60, 0.27 * s, 0.10), (0.22, 0.15, 0.25), 1)            # red eyes on the sides of the head
        rot = Quaternion((0, 0, 1), math.radians(-14 * s)) @ Quaternion((1, 0, 0), math.radians(8 * s))
        ellipsoid((-0.62, 0.30 * s, 0.40), (0.95, 0.38, 0.015), 3, rot)     # wings
        for x, dx in ((0.25, 0.7), (0.0, 0.05), (-0.25, -0.7)):
            knee = leg((x, 0.25 * s, -0.22), (dx, 0.75 * s, 0.35), 0.65, 0.05)
            leg(knee, (dx * 1.2, 0.35 * s, -0.95), 0.85, 0.04)
    ellipsoid((-0.82, 0.0, -0.03), (0.74, 0.47, 0.41), 2)                   # striped abdomen
    me = bpy.data.meshes.new('fly')
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    for key in ('fly_body', 'fly_eye', 'fly_abdomen', 'fly_wing', 'fly_leg'):
        me.materials.append(mats[key])
    return me


def fly(name, mats, parent=None):
    obj = link(bpy.data.objects.new(name, fly_mesh(mats)), parent)
    obj.rotation_mode = 'QUATERNION'
    return obj


def fly_pose(p, forward, up):
    """Quaternion that points a fly's head along `forward` with its back along `up`."""
    x = Vector(forward).normalized()
    z = (Vector(up) - Vector(up).dot(x) * x).normalized()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed().to_quaternion()


# ---------------------------------------------------------------- gloved hand (subdivided glove mesh, lavender sleeve)
# Right hand in its own frame: fingers point +X, the palm faces -Z, the thumb is on +Y, the wrist is at the origin.

PALM_X = (0.0, 0.045)                                   # wrist and mid-palm sections; knuckles are per finger
PALM_Y = ((0.028, 0.014, 0.0, -0.014, -0.027),          # column boundaries (thumb side first) at each section
          (0.036, 0.018, 0.0, -0.018, -0.034),
          (0.037, 0.0185, 0.0, -0.0185, -0.035))
PALM_Z = ((0.010, -0.012), (0.013, -0.015), (0.010, -0.011))   # (back, palm) surface height per section
KNUCKLE_X = (0.080, 0.085, 0.087, 0.083, 0.074)
FINGER_LEN = ((0.040, 0.024, 0.020), (0.044, 0.027, 0.021), (0.041, 0.025, 0.020), (0.032, 0.020, 0.017))
FINGER_W = ((0.0172, 0.0160, 0.0146), (0.0178, 0.0165, 0.0150), (0.0170, 0.0158, 0.0144), (0.0150, 0.0140, 0.0128))
FINGER_SPREAD = (5.0, 1.0, -3.0, -8.0)
THUMB_LEN, THUMB_W = (0.032, 0.030, 0.024), (0.0215, 0.0190, 0.0170)
POSES = {   # finger bends per joint (deg); thumb: (swing across the palm, bend, bend)
    'open': ((10, 14, 8), (10, 10, 10)),
    'grip': ((58, 82, 55), (40, 35, 30)),
    'pinch': ((38, 55, 35), (32, 25, 20)),
    'hold': ((26, 34, 20), (26, 18, 12)),          # relaxed, slightly curled: holding a plate or a box by its edge
}
_wraps = {}


def wrap(radius, clearance=0.0010):
    """Finger bends that close the glove round a handle of `radius` (m) without cutting into it, and the handle's
    axis point in the hand's frame (the axis runs along the hand's Y, across the palm). The full 'grip' fist closes
    almost to nothing, which sank every finger about a centimetre into a pipette handle."""
    key = round(radius, 5)
    if key not in _wraps:
        (cg, tg), (co, to) = POSES['grip'], POSES['open']
        best = (0.0, 'grip', Vector((0.088, 0.0, -0.030)))
        for i in range(13):                     # the handle lies across the palm, on the wrist side of the knuckles
            cx = 0.045 + 0.0025 * i
            t = min(1.0, (cx - PALM_X[1]) / (min(KNUCKLE_X) - PALM_X[1]))
            cz = PALM_Z[1][1] + (PALM_Z[2][1] - PALM_Z[1][1]) * t - radius - clearance
            for k in range(60, 0, -1):                               # most closed first
                s = k / 60
                if s <= best[0]:
                    break
                pose = (tuple(o + (c - o) * s for o, c in zip(co, cg)), tuple(o + (c - o) * s for o, c in zip(to, tg)))
                cage, _ = glove_cage(pose)
                inner = min(math.hypot(v.x - cx, v.z - cz) for v in cage if v.x > 0.02 and abs(v.y) < 0.05)
                if inner >= radius + clearance:
                    if inner <= radius + clearance + 0.0025:             # and the fingers touch it: a grip, not a fist
                        best = (s, pose, Vector((cx, 0.0, cz)))
                    break
        _wraps[key] = best[1:]
    return _wraps[key]


def glove_cage(pose):
    """Low-poly glove cage posed by forward kinematics; a subdivision modifier makes it smooth. pose: a POSES name or
    (finger bends, thumb) as from wrap()."""
    curls, thumb = POSES[pose] if isinstance(pose, str) else pose
    V, F = [], []

    def add(p):
        V.append(Vector(p))
        return len(V) - 1

    def quad(a, b, c, d):
        F.append((a, b, c, d))

    sec = []
    for i in range(3):
        top = [add((PALM_X[i] if i < 2 else KNUCKLE_X[j], PALM_Y[i][j], PALM_Z[i][0])) for j in range(5)]
        bot = [add((PALM_X[i] if i < 2 else KNUCKLE_X[j], PALM_Y[i][j], PALM_Z[i][1])) for j in range(5)]
        sec.append((top, bot))
    for i in range(2):
        (t0, b0), (t1, b1) = sec[i], sec[i + 1]
        for j in range(4):
            quad(t0[j], t1[j], t1[j + 1], t0[j + 1])
            quad(b0[j + 1], b1[j + 1], b1[j], b0[j])
        quad(t0[4], t1[4], b1[4], b0[4])
        if i == 1:
            quad(t1[0], t0[0], b0[0], b1[0])

    def ring(c, d, up, w, h):
        lat = up.cross(d).normalized()
        return [add(c + lat * w / 2 + up * h / 2), add(c - lat * w / 2 + up * h / 2),
                add(c - lat * w / 2 - up * h / 2), add(c + lat * w / 2 - up * h / 2)]

    def bridge(a, b):
        for k in range(4):
            quad(a[k], b[k], b[(k + 1) % 4], a[(k + 1) % 4])

    def chain(base, d, up, lengths, widths, bends):
        prev = base
        p = sum((V[i] for i in base), Vector()) / 4
        for L, w, a in zip(lengths, widths, bends):
            axis = up.cross(d).normalized()
            half, full = Quaternion(axis, math.radians(a / 2)), Quaternion(axis, math.radians(a))
            r = ring(p + (half @ d) * 0.004, half @ d, half @ up, w * 1.03, w * 0.99)   # knuckle, half-bent
            bridge(prev, r)
            prev = r
            d, up = full @ d, full @ up
            r = ring(p + d * (L * 0.55), d, up, w, w * 0.94)
            bridge(prev, r)
            prev = r
            p = p + d * L
        r = ring(p - d * 0.003, d, up, widths[-1] * 0.9, widths[-1] * 0.84)
        bridge(prev, r)
        tip = ring(p + d * 0.003, d, up, widths[-1] * 0.5, widths[-1] * 0.45)
        bridge(r, tip)
        quad(*tip)

    top, bot = sec[2]
    for k in range(4):
        d = Quaternion((0, 0, 1), math.radians(FINGER_SPREAD[k])) @ Vector((1, 0, 0))
        chain([top[k], top[k + 1], bot[k + 1], bot[k]], d, Vector((0, 0, 1)), FINGER_LEN[k], FINGER_W[k], curls)
    (t0, b0), (t1, b1) = sec[0], sec[1]
    base = [t0[0], t1[0], b1[0], b0[0]]
    d = Quaternion((1, 0, 0), math.radians(-thumb[0])) @ Vector((0.55, 0.78, -0.30)).normalized()
    up = Vector((0.0, 0.55, 0.85))
    up = (up - up.dot(d) * d).normalized()
    c = sum((V[i] for i in base), Vector()) / 4
    lat = up.cross(d).normalized()
    base.sort(key=lambda i: (math.atan2((V[i] - c).dot(up), (V[i] - c).dot(lat)) - math.pi / 4) % (2 * math.pi))
    chain(base, d, up, THUMB_LEN, THUMB_W, (0,) + tuple(thumb[1:]))
    t0, b0 = sec[0]
    prev = t0 + b0[::-1]                                     # the open wrist section, all the way round
    for x, grow in ((-0.012, 1.06), (-0.030, 1.12)):         # glove cuff
        cur = [add((x, V[i].y * grow, V[i].z * grow - 0.001)) for i in prev]
        n = len(cur)
        for k in range(n):
            quad(prev[k], prev[(k + 1) % n], cur[(k + 1) % n], cur[k])
        prev = cur
    F.append(tuple(prev))
    return V, F


def hand(name, mats, pose='grip', side=1, sleeve=True):
    """Stylized gloved right (side=1) or left (side=-1) hand with a white knit cuff and lavender sleeve along -X.
    Returns the root empty at the wrist."""
    root = link(bpy.data.objects.new(name, None))
    root.empty_display_size = 0.03
    V, F = glove_cage(pose)
    if side < 0:
        V = [Vector((v.x, -v.y, v.z)) for v in V]
    me = bpy.data.meshes.new(name + '_glove')
    me.from_pydata([tuple(v) for v in V], [], F)
    me.validate()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    glove = mesh_object(name + '_glove', me, [mats['glove']], root)
    sub = glove.modifiers.new('smooth', 'SUBSURF')
    sub.levels, sub.render_levels = 2, 3
    if sleeve:
        cuff_profile = ([(0.0, 0.0), (0.027, 0.0)] + arc(0.027, 0.003, 0.003, -math.pi / 2, math.pi / 2, 4)[1:]
                        + [(0.029, 0.032), (0.0, 0.032)])
        cuff = mesh_object(name + '_cuff', lathe(name + '_cuff', cuff_profile, 48), [mats['cuff']], root)
        cuff.rotation_euler = (0, -math.pi / 2, 0)
        cuff.location = (-0.022, 0, -0.001)
        cuff.scale = (0.62, 1.12, 1.0)
        sleeve_profile = [(0.0, 0.0), (0.030, 0.0), (0.033, 0.05), (0.038, 0.18), (0.041, 0.32), (0.0, 0.32)]
        sl = mesh_object(name + '_sleeve', lathe(name + '_sleeve', sleeve_profile, 48), [mats['coat']], root)
        sl.rotation_euler = (0, -math.pi / 2, 0)
        sl.location = (-0.050, 0, -0.001)
        sl.scale = (0.78, 1.0, 1.0)
    return root


# ---------------------------------------------------------------- the lab set, lights, camera, render settings

def tube_rack(name, mats, count=7, location=(0, 0, 0), spacing=0.034, marked=True, simple=True):
    """White stand holding a row of plugged climbing tubes (the series used across the trials)."""
    root = link(bpy.data.objects.new(name, None))
    root.location = location
    width = spacing * (count - 1) + 0.04
    box(name + '_base', (width, 0.05, 0.012), 0.003, [mats['cap_white']], root, (0, 0, 0.006))
    box(name + '_bar', (width, 0.012, 0.03), 0.003, [mats['cap_white']], root, (0, -0.019, 0.1))
    tubes = []
    for i in range(count):
        tubes.append(tube(f'{name}_tube{i}', mats, root, (-(count - 1) * spacing / 2 + i * spacing, 0, 0.012), mark=marked,
                          simple=simple))
    return root, tubes


def lab_set(mats, seed=None):
    """The video's bench and walls (IDENTITY), a shelf of reagent bottles and a rack of vials, softly out of focus."""
    rnd = random.Random(IDENTITY['seed'] if seed is None else seed)
    box('bench', (3.2, 1.1, 0.04), 0.006, [mats['bench']], location=(0, 0.2, -0.02))
    box('bench_front', (3.2, 0.02, 0.85), 0.004, [mat('cabinet', (0.88, 0.89, 0.91), 0.5)], location=(0, -0.36, -0.47))
    wall = box('wall', (4.0, 0.04, 2.0), 0, [mats['wall']], location=(0, 0.78, 0.6))
    box('shelf', (3.0, 0.24, 0.018), 0.004, [mats['shelf']], location=(0, 0.64, 0.36))
    box('shelf2', (3.0, 0.24, 0.018), 0.004, [mats['shelf']], location=(0, 0.64, 0.72))
    caps = ('cap_orange', 'cap_blue', 'cap_green', 'cap_yellow', 'cap_white', 'cap_teal')
    for key, color in (('cap_green', (0.25, 0.70, 0.45)), ('cap_yellow', (0.98, 0.78, 0.20)), ('cap_teal', (0.15, 0.65, 0.70))):
        mats.setdefault(key, mat(key, color, 0.4))
    # a soft lavender wall panel and a teal tip box add colour behind the action (always out of focus)
    box('wall_panel', (2.2, 0.01, 0.55), 0.004, [mat('wall_panel', IDENTITY['panel'], 0.8)], location=(0.1, 0.755, 0.30))
    box('tip_box', (0.12, 0.08, 0.05), 0.004, [mat('tip_box', (0.15, 0.62, 0.68), 0.35)], location=(-0.30, 0.40, 0.025))
    box('tip_tray', (0.11, 0.07, 0.006), 0.002, [mat('tip_tray', (0.98, 0.80, 0.22), 0.5)], location=(-0.30, 0.40, 0.053))
    x = -1.2
    while x < 1.2:
        for z in (0.369, 0.729):
            h = rnd.uniform(0.12, 0.22)
            bottle(f'bottle{len(bpy.data.objects)}', mats, rnd.choice(caps), h, h * rnd.uniform(0.22, 0.3), (x + rnd.uniform(-0.02, 0.02), 0.62 + rnd.uniform(-0.04, 0.04), z))
        x += rnd.uniform(0.09, 0.16)
    # back-bench clutter for depth: a rack of plugged vials and a few bottles
    for i in range(6):
        for j in range(2):
            vial(f'rack_vial{i}{j}', mats, location=(0.47 + i * 0.03, 0.42 + j * 0.03, 0.0), far=True)
    box('rack', (0.2, 0.08, 0.03), 0.003, [mats['cap_white']], location=(0.545, 0.435, 0.015))
    for i, (x, h) in enumerate(((-0.45, 0.2), (-0.36, 0.14), (0.62, 0.17))):
        bottle(f'bench_bottle{i}', mats, caps[i], h, h * 0.27, (x, 0.48, 0.0))
    return wall


def mat_gradient(name, bottom, top):
    """Unlit vertical colour gradient for the studio backdrop."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    out, em = nodes.new('ShaderNodeOutputMaterial'), nodes.new('ShaderNodeEmission')
    coord, sep, ramp = nodes.new('ShaderNodeTexCoord'), nodes.new('ShaderNodeSeparateXYZ'), nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = lin(bottom), lin(top)
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.25, 0.75
    links.new(coord.outputs['Generated'], sep.inputs[0])
    links.new(sep.outputs['Z'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], em.inputs['Color'])
    links.new(em.outputs[0], out.inputs['Surface'])
    return m


def studio_set(mats, cold=False):
    """Dark presentation stage for close-ups: a glossy navy floor, a navy-to-indigo gradient backdrop, and purple and
    cyan rim lights. The film alternates between this and the bright lab without changing any object, so it stays
    consistent but never looks the same shot after shot. cold=True is the icy variant for freezing."""
    if cold:
        top, bottom, floor = (0.12, 0.34, 0.46), (0.03, 0.09, 0.14), (0.05, 0.09, 0.12)
    else:                                           # the video's own stage colours (IDENTITY)
        bottom, top, floor = IDENTITY['stage']
    box('stage', (4.0, 3.0, 0.04), 0, [mat('stage_cold' if cold else 'stage', floor, 0.32, coat=0.45)], location=(0, 0.6, -0.02))
    box('backdrop', (6.0, 0.04, 3.0), 0, [mat_gradient('backdrop_cold' if cold else 'backdrop', bottom, top)], location=(0, 1.4, 1.0))
    world = bpy.data.worlds.new('studio')
    world.use_nodes = True
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = lin(bottom)
    bg.inputs['Strength'].default_value = 0.35
    bpy.context.scene.world = world
    target = Vector((0, 0.0, 0.10))
    rim_a = (0.55, 0.82, 1.0) if cold else (0.66, 0.44, 1.0)
    for name, loc, energy, size, color in (('key', (-0.9, -1.0, 1.1), 170.0, 1.2, (1.0, 0.96, 0.92)),
                                           ('fill', (1.2, -1.1, 0.4), 35.0, 2.0, (0.80, 0.88, 1.0)),
                                           ('rim_a', (-0.9, 0.9, 0.5), 230.0, 0.6, rim_a),
                                           ('rim_b', (1.0, 0.8, 0.45), 190.0, 0.6, (0.35, 0.85, 1.0))):
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy, ld.size, ld.color = energy, size, color
        obj = link(bpy.data.objects.new(name, ld))
        obj.location = loc
        obj.rotation_euler = (target - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        if name.startswith('rim'):
            obj.visible_glossy = False            # rim light on objects, but no blown-out glare in the glossy floor


def set_look(mats, look):
    """'lab' (bright lab), 'studio' (dark stage) or 'cold' (icy dark stage)."""
    if look == 'lab':
        lab_set(mats)
        world_and_lights()
    else:
        studio_set(mats, cold=(look == 'cold'))


def world_and_lights(strength=0.4):
    world = bpy.data.worlds.new('lab')
    world.use_nodes = True
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = lin((0.80, 0.83, 0.88))
    bg.inputs['Strength'].default_value = strength
    bpy.context.scene.world = world
    target = Vector((0, 0.1, 0.08))
    for name, loc, energy, size, color in (('key', (-1.3, -0.9, 1.3), 200.0, 1.4, (1.0, 0.95, 0.88)),
                                           ('fill', (1.5, -1.3, 0.7), 90.0, 2.2, (0.90, 0.94, 1.0)),
                                           ('rim', (0.4, 1.2, 1.1), 90.0, 1.0, (1.0, 1.0, 1.0))):
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy, ld.size, ld.color = energy, size, color
        obj = link(bpy.data.objects.new(name, ld))
        obj.location = loc
        obj.rotation_euler = (target - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


def camera(name='cam', lens=60.0, fstop=2.8, focus=None):
    cd = bpy.data.cameras.new(name)
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.004, 30.0
    cd.sensor_width = 36.0
    cd.dof.use_dof, cd.dof.aperture_fstop = True, fstop
    if isinstance(focus, bpy.types.Object):
        cd.dof.focus_object = focus
    elif focus:
        cd.dof.focus_distance = focus
    cam = link(bpy.data.objects.new(name, cd))
    aim = link(bpy.data.objects.new(name + '_aim', None))
    c = cam.constraints.new('TRACK_TO')
    c.target, c.track_axis, c.up_axis = aim, 'TRACK_NEGATIVE_Z', 'UP_Y'
    bpy.context.scene.camera = cam
    return cam, aim


def render_settings(engine='cycles', res=(1920, 1080), samples=32, motion_blur=False):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = res[0], res[1], 100
    sc.render.fps = FPS
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.use_motion_blur = motion_blur
    sc.render.motion_blur_shutter = 0.35
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.exposure = -0.35
    for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            pass
    if engine == 'eevee':
        sc.render.engine = 'BLENDER_EEVEE_NEXT'
        sc.eevee.taa_render_samples = samples
        for attr, value in (('use_raytracing', True), ('use_shadows', True), ('use_gtao', True)):
            if hasattr(sc.eevee, attr):
                setattr(sc.eevee, attr, value)
    else:
        sc.render.engine = 'CYCLES'
        cy = sc.cycles
        cy.device = 'CPU'
        cy.samples = samples
        cy.use_adaptive_sampling, cy.adaptive_threshold = True, 0.05
        cy.use_denoising = True
        cy.denoiser = 'OPENIMAGEDENOISE'
        cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 4, 2, 1
        cy.transmission_bounces, cy.transparent_max_bounces, cy.volume_bounces = 2, 10, 0
        cy.caustics_reflective = cy.caustics_refractive = False
        cy.blur_glossy = 1.0
        cy.sample_clamp_indirect = 8.0


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return materials()
