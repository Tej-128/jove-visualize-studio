"""3D engine entry point: build one step of a scene plan in Blender and render it.

usage: blender -b --factory-startup -P engine.py -- --plan plan.json --step 3 --out DIR
       [--res 1280x720] [--engine cycles|eevee] [--samples 8] [--device auto|cpu|gpu] [--every 1] [--jpeg]
       [--frames 1,60,120]   (render only these shot frames, for quick checks)

--device gpu is for rented GPU machines: if Blender finds no graphics card it stops at once with exit code 3 instead of
crawling through the shot on the processor.

Writes DIR/f_####.png (or .jpg) and DIR/meta.json (per-frame facts for the overlays, already fitted to the shot).
Behaviour templates are authored at a design length; the shot is time-scaled to the plan's length (0.6x to 1.6x) and
any remainder holds the last design frame.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NO_GPU_EXIT = 3                                             # --device gpu on a machine without a usable graphics card
sys.path.insert(0, str(HERE))
import bpy  # noqa: E402

import fly_assay  # noqa: E402
import general  # noqa: E402
import plate_assay  # noqa: E402
import qa  # noqa: E402
import tube_chem  # noqa: E402
import worm_assay  # noqa: E402
import world as W  # noqa: E402

TEMPLATES = {**fly_assay.TEMPLATES, **plate_assay.TEMPLATES, **worm_assay.TEMPLATES, **tube_chem.TEMPLATES,
             **general.TEMPLATES}


def gpu_device(kind_order=('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL')):
    """Switch Cycles to a GPU if one exists; returns a description."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for kind in kind_order:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            return f"{kind}: {', '.join(d.name for d in gpus)}"
    return ''


def fit_meta(meta, design, frames, scale):
    """Per-frame lists authored over `design` frames -> `frames` shot frames under the time scale."""
    out = {}
    for key, value in meta.items():
        if isinstance(value, list) and design and len(value) == design:
            out[key] = [value[min(design - 1, int(j / scale))] for j in range(frames)]
        elif key == 'phases':
            out[key] = [{k: ([round(x * scale) for x in v] if isinstance(v, list) else v) for k, v in ph.items()}
                        for ph in value]
        else:
            out[key] = value
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--step', required=True, help="shot id from the plan, e.g. 3 or 03b")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--res', default='1280x720')
    p.add_argument('--engine', default='cycles', choices=('cycles', 'eevee'))
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--device', default='auto', choices=('auto', 'cpu', 'gpu'))
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--frames', default='', help='comma list of shot frames to render instead of the animation')
    p.add_argument('--jpeg', action='store_true')
    p.add_argument('--meta-only', action='store_true', help='build the scene and write meta.json, no rendering')
    p.add_argument('--no-qa', action='store_true', help='skip the quality checks (qa.py) before rendering')
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])

    plan = json.loads(a.plan.read_text(encoding='utf-8'))
    want = a.step if not a.step.isdigit() else f'{int(a.step):02d}'
    step = next(s for s in plan['steps'] if s.get('id', f"{s['step']:02d}") in (want, a.step))
    t0 = time.time()
    W.IDENTITY = W.IDENTITIES.get(plan.get('identity'), W.IDENTITIES['slate'])     # the video's own look
    mats = W.reset()
    w, h = (int(x) for x in a.res.split('x'))
    W.render_settings(a.engine, (w, h), a.samples, motion_blur=bool(step.get('motion_blur')))
    state = dict(step.get('state') or {})
    state['frames'] = step['frames']
    W.MARK_Z = float(state.get('mark_cm', 8.0)) / 100.0
    W.set_look(mats, step['look'])
    built = TEMPLATES[step['template']](mats, step['params'], state)
    design, frames = built['frames'], step['frames']
    sc = bpy.context.scene
    device = 'EEVEE'
    if a.engine == 'cycles':
        found = gpu_device() if a.device != 'cpu' else ''
        if a.device == 'gpu' and not found:
            print(f'NO GPU: Blender found no graphics card for step {a.step}; not rendering on the processor', flush=True)
            sys.exit(NO_GPU_EXIT)
        if found:
            sc.cycles.device = 'GPU'
            if hasattr(sc.cycles, 'denoising_use_gpu'):
                sc.cycles.denoising_use_gpu = True
        device = found or 'CPU'
        sc.render.use_persistent_data = True
    record = None
    if not a.no_qa:                     # quality checks (and the sleeve repair) on the scene as built, before time scaling
        t = time.time()
        record = qa.review(design, built.get('meta'), every=4, render_contrast=a.engine == 'cycles')
        print(f"QA step {a.step}: {'passed' if record['passed'] else 'PROBLEMS: ' + '; '.join(record['problems'])} "
              f"({time.time() - t:.1f}s)", flush=True)
    scale = 1.0
    if design and design != frames:
        target = max(0.6, min(1.6, frames / design))
        sc.render.frame_map_old = design
        sc.render.frame_map_new = max(1, round(design * target))
        scale = sc.render.frame_map_new / design
    sc.frame_start, sc.frame_end, sc.frame_step = 1, frames, max(1, a.every)
    if a.jpeg:
        sc.render.image_settings.file_format = 'JPEG'
        sc.render.image_settings.quality = 92
    a.out.mkdir(parents=True, exist_ok=True)
    meta = fit_meta(built['meta'], design, frames, scale)
    (a.out / 'meta.json').write_text(json.dumps(dict(step=step['step'], id=step.get('id'), template=step['template'], frames=frames, design=design,
                                                     scale=round(scale, 4), qa=record, **meta)), encoding='utf-8')
    print(f'BUILT step {a.step} ({step["template"]}): {frames} frames, design {design}, scale {scale:.3f}, '
          f'{time.time() - t0:.1f}s, {device}', flush=True)
    if a.meta_only:
        return
    t = time.time()
    ext = 'jpg' if a.jpeg else 'png'
    if a.frames:
        picks = [int(x) for x in a.frames.split(',') if x.strip()]
        for f in picks:
            sc.frame_set(f)
            sc.render.filepath = str(a.out / f'f_{f:04d}.{ext}')
            bpy.ops.render.render(write_still=True)
        n = len(picks)
    else:
        sc.render.filepath = str(a.out / 'f_')
        bpy.ops.render.render(animation=True)
        n = len(range(1, frames + 1, max(1, a.every)))
    print(f'RENDERED step {a.step}: {n} frames in {time.time() - t:.1f}s ({(time.time() - t) / max(1, n):.2f}s per frame)',
          flush=True)


if __name__ == '__main__':                                  # Blender runs -P scripts as __main__; check_hands imports
    main()
