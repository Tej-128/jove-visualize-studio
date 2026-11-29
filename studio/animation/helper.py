"""Render helper: any computer with Blender (ideally a graphics card) renders Studio's 3D shots, through a queue folder
in the Studio's Shared Drive. Several helpers can work at once (this laptop, a free Colab GPU, later a JoVE virtual
machine): each takes the next shot nobody is rendering, so one video is spread over every available machine.

Studio side (`submit`, `wait`): a job folder `render-queue/<name>/` gets request.json (quality, shot ids and frame
counts), plan.json is inside code.zip together with the exact 3D engine (the engine plan: no script text). Studio
waits until every shot is back and downloads each one as it lands.

Helper side (`work`): watches `render-queue/` in a synced or mounted copy of the Shared Drive. For one shot at a time
(one per GPU) it writes `claim-<shot>.json` (refreshed every minute, so a stopped helper's shot is taken over after
three minutes), renders it, and writes `step-<shot>.zip` plus `result-<shot>.json`.

    python -m animation.helper --root "<Shared drive>/<outputs folder>" [--blender PATH] [--name colab]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from .race import Cancelled

QUEUE = 'render-queue'
ENGINE_DIR = Path(__file__).resolve().parent / 'blender'
QUALITY = {'test': ('cycles', 1, '320x180'), 'draft': ('eevee', 8, '640x360'), 'preview': ('eevee', 16, '1280x720'),
           'final': ('cycles', 8, '1280x720'), 'final_hd': ('cycles', 16, '1920x1080')}
STALE = 180                           # seconds without a heartbeat before another helper may take a shot over
SETTLE = 8                            # seconds to wait after claiming, then check nobody else claimed the same shot
CANCELLED = 'cancelled.json'          # Studio withdrew the job (another GPU source finished it first)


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
    (work / 'request.json').write_text(json.dumps(dict(schema='jove-render-request/2', name=name, quality=quality,
                                                       shots=shots, created=time.time()), indent=2), encoding='utf-8')
    store.upload(work / 'code.zip', folder_id)
    store.upload(work / 'request.json', folder_id)         # last: a helper only takes a complete job
    return folder_id


def cancel(store, folder_id, renders):
    """Tell the helpers to leave this job: another GPU source finished it first."""
    marker = Path(renders) / CANCELLED
    marker.write_text(json.dumps(dict(cancelled=time.time())), encoding='utf-8')
    store.upload(marker, folder_id)


def wait(store, folder_id, plan, renders, log=print, poll=20, timeout=8 * 3600, nudge=300, stop=None):
    """Wait until every shot is back; unpack each into renders/step-<id> as it lands. Returns per-shot results.
    If `stop` is set (another GPU source finished first), the job is withdrawn from the helpers and Cancelled raised."""
    renders = Path(renders)
    renders.mkdir(parents=True, exist_ok=True)
    ids = [s['id'] for s in plan['steps']]
    started, results, last = time.monotonic(), {}, ''
    while True:
        if stop is not None and stop.is_set():
            cancel(store, folder_id, renders)
            raise Cancelled('another GPU source finished this video first')
        files = {f['name']: f for f in store.children(folder_id)}
        for sid in ids:
            if sid in results or f'result-{sid}.json' not in files or f'step-{sid}.zip' not in files:
                continue
            local = renders / f'step-{sid}.zip'
            store.download(files[f'step-{sid}.zip']['id'], local)
            with zipfile.ZipFile(local) as z:
                z.extractall(renders)
            local.unlink()
            got = renders / f'result-{sid}.json'
            store.download(files[f'result-{sid}.json']['id'], got)
            results[sid] = json.loads(got.read_text(encoding='utf-8'))
            got.unlink()
        if len(results) == len(ids):
            break
        waited = time.monotonic() - started
        if waited > timeout:
            raise TimeoutError(f'The render helpers did not finish this job in {timeout // 3600} hours.')
        working = sorted({n for n in files if n.startswith('claim-')} - {f'claim-{s}.json' for s in results})
        if working:
            note = (f'Rendering 3D shots: {len(results)} of {len(ids)} done, {len(working)} in progress '
                    f'({int(waited // 60)} min)')
        elif waited > nudge and not results:
            note = (f'Waiting for a render helper ({int(waited // 60)} min): start the helper on this laptop or open '
                    f'the Colab render notebook')
        else:
            note = f'Waiting for a render helper: {len(results)} of {len(ids)} shots done'
        if note != last:
            log(note)
            last = note
        if stop is None:
            time.sleep(poll)
        else:
            stop.wait(poll)
    out = [results[s] for s in ids]
    (renders / 'render-results.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    return out


def renderer(store, outputs_id, name, work_dir, log=print, **kw):
    """A job.build renderer that renders through the helper queue."""
    def render(plan, plan_path, renders, quality, _log, stop=None):
        folder_id = submit(store, outputs_id, name, plan, quality, work_dir)
        log(f'Render job sent to the render helpers ({len(plan["steps"])} shots, {quality})')
        return wait(store, folder_id, plan, renders, log, stop=stop, **kw)
    return render


# ---------------------------------------------------------------- helper side

def gpus():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=20).stdout
        return [g.strip() for g in out.splitlines() if g.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _write_json(path, data):
    tmp = path.with_name(f'{path.name}.{os.getpid()}-{threading.get_ident()}-{os.urandom(3).hex()}.part')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def free_shots(queue_dir, gpu=False):
    """(job folder, shot id, frames) nobody is rendering, oldest job first and longest shot first within it. A helper
    with a GPU also gets, after those, shots that a CPU-only helper is still on: it will finish them far sooner."""
    out, slow = [], []
    for request in sorted(Path(queue_dir).glob('*/request.json'), key=lambda p: p.stat().st_mtime):
        job = request.parent
        req = _read(request)
        if not req or not (job / 'code.zip').exists() or (job / CANCELLED).exists():
            continue
        for sid, frames in req.get('shots', []):
            if (job / f'result-{sid}.json').exists():
                continue
            claim = _read(job / f'claim-{sid}.json')
            if claim and time.time() - claim.get('heartbeat', 0) < STALE:
                if gpu and not claim.get('gpus'):
                    slow.append((job, sid, frames))
                continue
            out.append((job, sid, frames))
    return out + slow


def claim_shot(job, sid, me):
    """Claim a shot; after a short wait, check that this helper's claim is the one that stuck."""
    path = job / f'claim-{sid}.json'
    try:
        _write_json(path, dict(me, heartbeat=time.time(), shot=sid))
    except OSError:                                         # another helper is writing it right now: let it have it
        return False
    time.sleep(SETTLE)
    now = _read(path)
    return bool(now and now.get('id') == me['id'])


def render_shot(job, sid, frames, blender, me, gpu, log=print, run=subprocess.run, workdir=None):
    """Render one claimed shot; write step-<sid>.zip and result-<sid>.json. Returns the result."""
    request = _read(job / 'request.json') or {}
    engine, samples, res = QUALITY.get(request.get('quality'), QUALITY['final'])
    stop = threading.Event()

    def beat():
        while not stop.wait(60):
            now = _read(job / f'claim-{sid}.json')
            if now and now.get('id') != me['id']:           # a helper with a GPU took this shot over
                return
            _write_json(job / f'claim-{sid}.json', dict(me, heartbeat=time.time(), shot=sid))
    threading.Thread(target=beat, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(dir=workdir) as tmp:
            code = Path(tmp) / 'engine'
            with zipfile.ZipFile(job / 'code.zip') as z:
                z.extractall(code)
            out = Path(tmp) / f'step-{sid}'
            out.mkdir(parents=True)
            start = time.time()
            cmd = [blender, '-b', '--factory-startup', '-P', str(code / 'engine.py'), '--', '--plan',
                   str(code / 'plan.json'), '--step', sid, '--out', str(out), '--res', res, '--engine', engine,
                   '--samples', str(samples), '--jpeg']
            env = dict(os.environ, **({'CUDA_VISIBLE_DEVICES': str(gpu)} if me.get('gpus') else {}))
            with open(out / 'render.log', 'w', encoding='utf-8', errors='replace') as f:
                exit_code = run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            n = len(list(out.glob('f_*')))
            done = _read(job / f'result-{sid}.json')
            if done:                                         # another helper finished this shot first: keep theirs
                log(f'{job.name} shot {sid}: already rendered by {done.get("helper")}; discarding this copy')
                return done
            part = job / f'step-{sid}.zip.part'
            with zipfile.ZipFile(part, 'w', zipfile.ZIP_STORED) as z:
                for p in sorted(out.iterdir()):
                    z.write(p, f'{out.name}/{p.name}')
            os.replace(part, job / f'step-{sid}.zip')
            result = dict(id=sid, code=exit_code, frames=n, seconds=round(time.time() - start, 1),
                          helper=me['name'], gpu=(me.get('gpus') or ['cpu'])[min(gpu, len(me.get('gpus') or ['cpu']) - 1)])
            _write_json(job / f'result-{sid}.json', result)
            log(f'{job.name} shot {sid}: exit {exit_code}, {n}/{frames} frames, {time.time() - start:.0f} s')
            return result
    finally:
        stop.set()


def work(root, blender, name=None, poll=20, once=False, log=print, run=subprocess.run, workdir=None):
    """Render shots until stopped (or, with once, until no free shot is left), one shot per GPU at a time."""
    queue_dir = Path(root) / QUEUE
    queue_dir.mkdir(parents=True, exist_ok=True)
    cards = gpus()
    me = dict(name=name or socket.gethostname(), host=socket.gethostname(), gpus=cards, id=os.urandom(6).hex())
    log(f'Render helper {me["name"]} watching {queue_dir}; GPUs: {cards or "none (CPU only, slower)"}')
    lock, idle = threading.Lock(), threading.Event()

    def lane(gpu):
        while True:
            try:
                with lock:                                   # one claim at a time from this helper
                    found = None
                    for job, sid, frames in free_shots(queue_dir, gpu=bool(cards)):
                        if claim_shot(job, sid, me):
                            found = (job, sid, frames)
                            break
                if found:
                    render_shot(*found, blender, me, gpu, log, run, workdir)
                    continue
            except Exception as problem:                     # a hiccup with the shared drive must not stop the helper
                log(f'Render helper problem, retrying: {problem}')
            if once and not found:
                return
            time.sleep(poll)

    lanes = [threading.Thread(target=lane, args=(g,), daemon=True) for g in range(max(1, len(cards)))]
    [t.start() for t in lanes]
    [t.join() for t in lanes]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='the Studio output folder (synced or mounted Shared Drive)')
    p.add_argument('--blender', default=os.environ.get('BLENDER_BIN') or shutil.which('blender') or 'blender')
    p.add_argument('--name', default=None)
    p.add_argument('--once', action='store_true', help='stop when no shot is left')
    p.add_argument('--workdir', default=None, help='local folder for temporary frames (default: system temp)')
    a = p.parse_args()
    work(a.root, a.blender, a.name, once=a.once, workdir=a.workdir,
         log=lambda *m: print(time.strftime('%H:%M:%S'), *m, flush=True))


if __name__ == '__main__':
    main()
