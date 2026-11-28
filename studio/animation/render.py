"""Render backends for scene plans.

local  : Blender 4.5 on this machine, one process per shot, several shots in parallel.
kaggle : free GPUs; see kaggle_backend.py (renders and assembles remotely, returns the package).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENGINE = Path(__file__).resolve().parent / 'blender' / 'engine.py'
QUALITY = {   # name -> (engine, samples, resolution)
    'draft': ('eevee', 8, '640x360'),
    'preview': ('eevee', 16, '1280x720'),
    'final': ('cycles', 8, '1280x720'),
    'final_hd': ('cycles', 16, '1920x1080'),
}


def find_blender():
    """BLENDER_BIN, then blender on PATH, then a Blender 4.5 unpacked under ~/blender."""
    candidates = [os.environ.get('BLENDER_BIN'), shutil.which('blender')]
    for exe in ('blender.exe', 'blender'):
        candidates += sorted(map(str, Path.home().glob(f'blender/blender-4.5*/{exe}')), reverse=True)
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise FileNotFoundError('Blender 4.5 not found; set BLENDER_BIN.')


def render_shot(blender, plan_path, shot_id, out, quality='final', every=1, log=None):
    engine, samples, res = QUALITY[quality]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [blender, '-b', '--factory-startup', '-P', str(ENGINE), '--', '--plan', str(plan_path), '--step', shot_id,
           '--out', str(out), '--res', res, '--engine', engine, '--samples', str(samples), '--every', str(every)]
    started = time.monotonic()
    with open(out / 'render.log', 'w', encoding='utf-8', errors='replace') as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    text = (out / 'render.log').read_text(encoding='utf-8', errors='replace')
    frames = len(list(out.glob('f_*.png'))) + len(list(out.glob('f_*.jpg')))
    result = dict(id=shot_id, code=code, frames=frames, seconds=round(time.monotonic() - started, 1),
                  error=next((l for l in text.splitlines() if 'Error' in l or 'Traceback' in l), None))
    if log:
        log(result)
    return result


def render_local(plan, plan_path, renders, quality='final', workers=None, log=None, only=None):
    """Render every shot of the plan into renders/step-<id>. Returns per-shot results."""
    blender = find_blender()
    renders = Path(renders)
    shots = [s for s in plan['steps'] if not only or s['id'] in only]
    workers = workers or max(1, min(len(shots), (os.cpu_count() or 4) // 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda s: render_shot(blender, plan_path, s['id'], renders / f"step-{s['id']}",
                                                      quality, log=log), shots))
    (renders / 'render-results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results
