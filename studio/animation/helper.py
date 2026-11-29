"""Render helper: any computer with a graphics card renders Studio's 3D shots, through a queue folder in the Studio's
Shared Drive. Tonight that is a free Google Colab GPU; later a JoVE virtual machine runs the same helper unchanged.

Studio side (`submit`, `wait`): a job folder `render-queue/<name>/` gets request.json (quality, shot ids and frame
counts), plan.json (the engine plan: no script text) and code.zip (the exact 3D engine). Studio then waits for the
helper's results and downloads them.

Helper side (`work`): watches `render-queue/` in a synced or mounted copy of the Shared Drive, claims the oldest
waiting job (claim.json, refreshed every minute so a dead helper's job is picked up again), renders every shot across
the machine's GPUs, and writes one `step-<id>.zip` per shot as soon as it is done, then results.json.

    python -m animation.helper --root "<Shared drive>/<outputs folder>" [--blender PATH] [--name colab]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import queue as queues
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

QUEUE = 'render-queue'
ENGINE_DIR = Path(__file__).resolve().parent / 'blender'
QUALITY = {'test': ('cycles', 1, '320x180'), 'draft': ('eevee', 8, '640x360'), 'preview': ('eevee', 16, '1280x720'),
           'final': ('cycles', 8, '1280x720'), 'final_hd': ('cycles', 16, '1920x1080')}
STALE = 180                           # seconds without a heartbeat before another helper may take the job over


def code_zip(plan):
    """The 3D engine and the engine plan (no script text) as one zip."""
    from .kaggle_backend import engine_plan
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(ENGINE_DIR.glob('*.py')):
            z.write(path, path.name)
        z.writestr('plan.json', json.dumps(engine_plan(plan)))
    return buf.getvalue()


# ---------------------------------------------------------------- Studio side

def find_folder(store, parent_id, name):
    for f in store.children(parent_id):
        if f['name'] == name and f.get('mimeType') == 'application/vnd.google-apps.folder':
            return f['id']
    return store.folder(parent_id, name)


def submit(store, outputs_id, name, plan, quality, work_dir):
    """Put a render job in the queue. Returns the job folder id."""
    queue_id = find_folder(store, outputs_id, QUEUE)
    folder_id = store.folder(queue_id, name)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    shots = sorted(((s['id'], s['frames']) for s in plan['steps']), key=lambda x: -x[1])
    (work / 'code.zip').write_bytes(code_zip(plan))
    (work / 'request.json').write_text(json.dumps(dict(schema='jove-render-request/1', name=name, quality=quality,
                                                       shots=shots, created=time.time()), indent=2), encoding='utf-8')
    store.upload(work / 'code.zip', folder_id)
    store.upload(work / 'request.json', folder_id)         # last: a helper only takes a complete job
    return folder_id


def wait(store, folder_id, plan, renders, log=print, poll=20, timeout=6 * 3600, nudge=300):
    """Wait for the helper; unpack every shot into renders/step-<id>. Returns per-shot results."""
    renders = Path(renders)
    renders.mkdir(parents=True, exist_ok=True)
    started, got, last = time.monotonic(), set(), ''
    total = len(plan['steps'])
    while True:
        files = {f['name']: f for f in store.children(folder_id)}
        for name, f in files.items():
            if name.startswith('step-') and name.endswith('.zip') and name not in got:
                local = renders / name
                store.download(f['id'], local)
                with zipfile.ZipFile(local) as z:
                    z.extractall(renders)
                local.unlink()
                got.add(name)
        if 'results.json' in files:
            local = renders / 'helper-results.json'
            store.download(files['results.json']['id'], local)
            results = json.loads(local.read_text(encoding='utf-8'))
            break
        waited = time.monotonic() - started
        if waited > timeout:
            raise TimeoutError(f'No render helper finished this job in {timeout // 3600} hours.')
        if 'claim.json' in files:
            note = f'Rendering on the GPU helper: {len(got)} of {total} shots done ({int(waited // 60)} min)'
        elif waited > nudge:
            note = (f'Waiting for a render helper ({int(waited // 60)} min): open the Colab render notebook '
                    f'(or start the helper on the GPU computer)')
        else:
            note = 'Waiting for the render helper to pick up the job'
        if note != last:
            log(note)
            last = note
        time.sleep(poll)
    for s in plan['steps']:
        if not any(r.get('id') == s['id'] for r in results):
            results.append(dict(id=s['id'], code='missing', frames=0, seconds=0, error='the helper returned no frames'))
    (renders / 'render-results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


def renderer(store, outputs_id, name, work_dir, log=print, **kw):
    """A job.build renderer that renders through the helper queue."""
    def render(plan, plan_path, renders, quality, _log):
        folder_id = submit(store, outputs_id, name, plan, quality, work_dir)
        log(f'Render job queued for the GPU helper ({len(plan["steps"])} shots, {quality})')
        return wait(store, folder_id, plan, renders, log, **kw)
    return render


# ---------------------------------------------------------------- helper side

def gpus():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=20).stdout
        return [g.strip() for g in out.splitlines() if g.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def pending(queue_dir):
    """Job folders waiting for a helper, oldest first (a job whose helper stopped sending heartbeats counts)."""
    jobs = []
    for request in Path(queue_dir).glob('*/request.json'):
        job = request.parent
        if (job / 'results.json').exists() or not (job / 'code.zip').exists():
            continue
        claim = job / 'claim.json'
        if claim.exists():
            try:
                beat = json.loads(claim.read_text(encoding='utf-8')).get('heartbeat', 0)
            except (OSError, ValueError):
                beat = 0
            if time.time() - beat < STALE:
                continue
        jobs.append((request.stat().st_mtime, job))
    return [job for _, job in sorted(jobs)]


def _write_json(path, data):
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _pack_shot(out, dest):
    """frames + meta.json + render.log of one shot -> dest zip (written next to it first, then renamed)."""
    part = dest.with_name(dest.name + '.part')
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_STORED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():
                z.write(p, f'{out.name}/{p.name}')
    os.replace(part, dest)


def render_job(job, blender, name, log=print, run=subprocess.run):
    """Render one queued job folder. Returns the per-shot results it wrote to results.json."""
    request = json.loads((job / 'request.json').read_text(encoding='utf-8'))
    engine, samples, res = QUALITY.get(request.get('quality'), QUALITY['final'])
    cards = gpus()
    claim = dict(worker=name, host=socket.gethostname(), gpus=cards, started=time.time(), heartbeat=time.time())
    _write_json(job / 'claim.json', claim)
    stop = threading.Event()

    def beat():
        while not stop.wait(60):
            claim['heartbeat'] = time.time()
            _write_json(job / 'claim.json', claim)
    threading.Thread(target=beat, daemon=True).start()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        code = Path(tmp) / 'engine'
        with zipfile.ZipFile(job / 'code.zip') as z:
            z.extractall(code)
        todo = queues.Queue()
        for sid, frames in request['shots']:
            todo.put((sid, frames))

        def lane(gpu):
            while True:
                try:
                    sid, frames = todo.get_nowait()
                except queues.Empty:
                    return
                out = Path(tmp) / f'step-{sid}'
                start = time.time()
                cmd = [blender, '-b', '--factory-startup', '-P', str(code / 'engine.py'), '--', '--plan',
                       str(code / 'plan.json'), '--step', sid, '--out', str(out), '--res', res, '--engine', engine,
                       '--samples', str(samples), '--jpeg']
                env = dict(os.environ, **({'CUDA_VISIBLE_DEVICES': str(gpu)} if cards else {}))
                out.mkdir(parents=True, exist_ok=True)
                with open(out / 'render.log', 'w', encoding='utf-8', errors='replace') as f:
                    code_ = run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
                n = len(list(out.glob('f_*')))
                _pack_shot(out, job / f'step-{sid}.zip')
                results.append(dict(id=sid, code=code_, frames=n, seconds=round(time.time() - start, 1), gpu=gpu))
                log(f'{job.name} shot {sid}: exit {code_}, {n}/{frames} frames, {time.time() - start:.0f} s')
        lanes = [threading.Thread(target=lane, args=(g,)) for g in range(max(1, len(cards)))]
        [t.start() for t in lanes]
        [t.join() for t in lanes]
    stop.set()
    _write_json(job / 'results.json', results)
    return results


def work(root, blender, name=None, poll=20, once=False, log=print):
    """Keep rendering queued jobs until stopped (or, with once, until the queue is empty)."""
    queue_dir = Path(root) / QUEUE
    queue_dir.mkdir(parents=True, exist_ok=True)
    name = name or socket.gethostname()
    log(f'Render helper {name} watching {queue_dir}; GPUs: {gpus() or "none (CPU only, slow)"}')
    while True:
        jobs = pending(queue_dir)
        if jobs:
            log(f'Rendering {jobs[0].name}')
            render_job(jobs[0], blender, name, log)
            log(f'Finished {jobs[0].name}')
        elif once:
            return
        else:
            time.sleep(poll)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='the Studio output folder (synced or mounted Shared Drive)')
    p.add_argument('--blender', default=os.environ.get('BLENDER_BIN') or shutil.which('blender') or 'blender')
    p.add_argument('--name', default=None)
    p.add_argument('--once', action='store_true', help='stop when the queue is empty')
    a = p.parse_args()
    work(a.root, a.blender, a.name, once=a.once, log=lambda *m: print(time.strftime('%H:%M:%S'), *m, flush=True))


if __name__ == '__main__':
    main()
