"""Quality checks the engine runs on every shot before rendering, plus the one repair it makes by itself.

- crossings: a gloved hand, its cuff or its sleeve cutting through another object (two surfaces overlapping). More
  than FACES hand faces is a pass-through; fewer is a fingertip resting on a surface.
- sunk: a prop cut by the bench or stage top (partly above it, partly more than SINK below).
- sleeve ends: the end of a sleeve visible in the picture, which reads as a floating arm. Repaired here by
  lengthening that sleeve until its end leaves the frame.
- contrast: the subject (the shot's overlay anchor, else the middle of the picture) washed out or lost in the dark,
  measured on small test renders.
The engine writes the result into the shot's meta.json under 'qa', and the Studio's review reads it from there.
"""
import os
import tempfile

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

PARTS = ('_glove', '_cuff', '_sleeve')
SET = ('bench', 'bench_front', 'stage', 'backdrop')      # surfaces and set walls, not props
FACES = 10
SINK = 0.001


def part(obj):
    return next((p[1:] for p in PARTS if obj.name.endswith(p)), None)


def owner(obj):
    p = part(obj)
    return obj.name[:-len(p) - 1] if p else None


def frames_of(design, every):
    return sorted(set(range(1, design + 1, max(1, every))) | {design})


def world_box(eo):
    pts = [eo.matrix_world @ Vector(c) for c in eo.bound_box]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])


def near(a, b, pad=0.002):
    return all(a[0][i] - pad <= b[1][i] and b[0][i] - pad <= a[1][i] for i in range(3))


def world_mesh(eo):
    me = eo.to_mesh()
    mw = eo.matrix_world
    verts, polys = [mw @ v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons]
    eo.to_mesh_clear()
    return verts, polys


def tree(eo):
    verts, polys = world_mesh(eo)
    return BVHTree.FromPolygons(verts, polys) if polys else None


def runs(frames, step):
    out = []
    for f in sorted(set(frames)):
        if out and f - out[-1][1] <= step:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def meshes(sc):
    return [o for o in sc.objects if o.type == 'MESH' and not o.hide_render]


def crossings(design, every=4):
    """[{hand, object, faces (worst frame), first, last, frames}] for every hand part cutting through an object."""
    sc = bpy.context.scene
    found = {}
    for f in frames_of(design, every):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        objs = meshes(sc)
        ev = {o.name: o.evaluated_get(dg) for o in objs}
        boxes = {name: world_box(eo) for name, eo in ev.items()}
        trees = {}

        def get(name):
            if name not in trees:
                trees[name] = tree(ev[name])
            return trees[name]
        for h in (o for o in objs if part(o)):
            others = [o for o in objs if o is not h and owner(o) != owner(h) and near(boxes[h.name], boxes[o.name])]
            if not others or get(h.name) is None:
                continue
            for o in others:
                t = get(o.name)
                pairs = t and get(h.name).overlap(t)
                if pairs:
                    rec = found.setdefault((h.name, o.name), dict(frames=[], faces=0))
                    rec['frames'].append(f)
                    rec['faces'] = max(rec['faces'], len({a for a, _ in pairs}))
    return [dict(hand=h, object=o, faces=r['faces'], first=r['frames'][0], last=r['frames'][-1], frames=len(r['frames']))
            for (h, o), r in sorted(found.items(), key=lambda kv: -kv[1]['faces'])]


def sunk(design, every=6):
    """[{object, depth_mm, first, last}] for props the bench or stage top cuts through. Objects entirely below it
    (parked out of sight) are not counted: nothing of them shows."""
    sc = bpy.context.scene
    found = {}
    for f in frames_of(design, every):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for o in meshes(sc):
            if o.name.split('.')[0] in SET or o.name.startswith(('wall', 'shelf', 'floor')) or part(o):
                continue
            lo, hi = world_box(o.evaluated_get(dg))
            if lo.z < -SINK and hi.z > -0.002:          # cut by the surface, or its top flush with it (z-fighting)
                verts, _ = world_mesh(o.evaluated_get(dg))
                low = min(v.z for v in verts) if verts else lo.z
                if low < -SINK:
                    r = found.setdefault(o.name, [f, f, low])
                    r[1], r[2] = f, min(r[2], low)
    return [dict(object=n, depth_mm=round(-v[2] * 1000, 1), first=v[0], last=v[1])
            for n, v in sorted(found.items(), key=lambda kv: kv[1][2])]


def _visible(sc, dg, cam_loc, p, name, tol):
    d = p - cam_loc
    hit, loc, _n, _i, ob, _m = sc.ray_cast(dg, cam_loc, d.normalized(), distance=d.length + 0.01)
    return bool(hit and ob is not None and ob.name == name and (loc - p).length < tol)


def sleeve_ends(design, every=4):
    """{sleeve name: [frames]} where the far end of a sleeve shows inside the picture."""
    sc = bpy.context.scene
    cam = sc.camera
    out = {}
    for f in frames_of(design, every):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ce = cam.evaluated_get(dg)
        cam_loc = ce.matrix_world.translation.copy()
        for o in meshes(sc):
            if not o.name.endswith('_sleeve'):
                continue
            eo = o.evaluated_get(dg)
            me = eo.to_mesh()
            mw = eo.matrix_world
            far = max(v.co.z for v in me.vertices)
            ends = [mw @ v.co for v in me.vertices if v.co.z > far - 0.004]
            eo.to_mesh_clear()
            for w in ends:
                c = world_to_camera_view(sc, ce, w)
                if c.z > 0 and 0.0 <= c.x <= 1.0 and 0.0 <= c.y <= 1.0 and _visible(sc, dg, cam_loc, w, o.name, 0.006):
                    out.setdefault(o.name, []).append(f)
                    break
    return out


def lengthen_sleeves(design, every=4, rounds=3):
    """Lengthen any sleeve whose end shows until it leaves the frame. Returns {sleeve: final length factor}."""
    done = {}
    for _ in range(rounds):
        showing = sleeve_ends(design, every)
        if not showing:
            break
        for name in showing:
            o = bpy.data.objects[name]
            o.scale.z *= 2.0
            done[name] = round(o.scale.z, 2)
    return done


def contrast(meta, design, size=(256, 144), samples=4):
    """Brightness of the subject's surroundings on small test renders at 1/4, 1/2 and 3/4 of the shot.
    Flags 'washed out' (bright and flat, e.g. a white plate in a white fridge) and 'too dark'."""
    sc = bpy.context.scene
    r = sc.render
    keep = (r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath, r.image_settings.file_format,
            getattr(sc.cycles, 'samples', None) if hasattr(sc, 'cycles') else None)
    r.resolution_x, r.resolution_y, r.resolution_percentage = size[0], size[1], 100
    r.image_settings.file_format = 'PNG'
    if hasattr(sc, 'cycles'):
        sc.cycles.samples = samples
    results = []
    anchors = meta.get('anchor_xy') or []
    try:
        for share in (0.25, 0.5, 0.75):
            f = max(1, min(design, round(design * share)))
            sc.frame_set(f)
            path = os.path.join(tempfile.gettempdir(), f'qa_contrast_{os.getpid()}_{f}.png')
            r.filepath = path
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(path)
            w, h = img.size
            px = list(img.pixels)
            bpy.data.images.remove(img)
            os.remove(path)
            ax, ay = 0.5, 0.5
            if f - 1 < len(anchors) and anchors[f - 1]:
                ax, ay = anchors[f - 1][0][0], anchors[f - 1][0][1]
            if not (0.0 <= ax <= 1.0 and 0.0 <= ay <= 1.0):     # subject off screen: judge the middle of the picture
                ax, ay = 0.5, 0.5
            ax, ay = min(0.88, max(0.12, ax)), min(0.85, max(0.15, ay))
            inner, outer = [], []                   # the subject, and a ring of what surrounds it
            for y in range(h):
                for x in range(w):
                    dx, dy = abs(x / w - ax), abs(y / h - ay)
                    if dx <= 0.12 and dy <= 0.15:
                        part_ = inner
                    elif dx <= 0.30 and dy <= 0.35:
                        part_ = outer
                    else:
                        continue
                    i = 4 * (y * w + x)
                    part_.append(0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2])
            mean = sum(inner) / len(inner)
            around = sum(outer) / len(outer) if outer else mean
            std = (sum((v - mean) ** 2 for v in inner) / len(inner)) ** 0.5
            gap = abs(mean - around)
            pale = mean > 0.72 and around > 0.68 and gap < 0.08
            flag = ('washed out' if pale and std < 0.05 else 'too dark' if mean < 0.08 and around < 0.08 else '')
            hint = 'possibly washed out' if pale and not flag and std < 0.10 else ''   # for the AI reviewer to judge
            results.append(dict(frame=f, subject=round(mean, 3), around=round(around, 3), spread=round(std, 3),
                                problem=flag, warning=hint))
    finally:
        r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath, r.image_settings.file_format = keep[:5]
        if keep[5] is not None:
            sc.cycles.samples = keep[5]
    return results


def review(design, meta=None, every=4, render_contrast=False):
    """All checks for the shot as built (after the sleeve repair). Returns the 'qa' record for meta.json."""
    repaired = lengthen_sleeves(design, every)
    cross = crossings(design, every)
    out = dict(crossings=cross, sunk=sunk(design, every + 2), sleeve_ends_showing=sleeve_ends(design, every),
               sleeves_lengthened=repaired)
    if render_contrast:
        out['contrast'] = contrast(meta or {}, design)
    problems = [f"{c['hand']} through {c['object']} ({c['faces']} faces, frames {c['first']}-{c['last']})"
                for c in cross if c['faces'] > FACES]
    problems += [f"{s['object']} sunk {s['depth_mm']} mm into the surface (frames {s['first']}-{s['last']})"
                 for s in out['sunk']]
    problems += [f"{n}: sleeve end in the picture (frames {v[0]}-{v[-1]})" for n, v in out['sleeve_ends_showing'].items()]
    problems += [f"subject {c['problem']} at frame {c['frame']}" for c in out.get('contrast', []) if c['problem']]
    out['problems'] = problems
    out['warnings'] = [f"subject {c['warning']} at frame {c['frame']}" for c in out.get('contrast', []) if c.get('warning')]
    out['passed'] = not problems
    return out
