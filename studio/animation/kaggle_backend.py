"""Kaggle render backend: render a scene plan on Kaggle's free GPUs (T4 x2) and bring the frames back.

The engine code and the plan travel inside one private notebook (a base64 zip), so no dataset upload is needed. The
notebook downloads Blender 4.5 LTS, renders the shots across both GPUs (longest first), and leaves one zip per shot in
its output. Every job pushes its own notebook, deleted once its frames are back, so jobs never overwrite each other.

Credentials come from the app's secure settings: KAGGLE_API_TOKEN (Kaggle > Settings > API Tokens), or the legacy
KAGGLE_USERNAME + KAGGLE_KEY pair, or ~/.kaggle on a developer machine. They stay in the worker's memory and are never
written to the plan, the notebook or the job record. The notebook gets only what the 3D engine needs: no script text,
titles or captions.
"""
from __future__ import annotations

import base64
import importlib
import importlib.metadata as metadata
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from .race import Cancelled

ENGINE_DIR = Path(__file__).resolve().parent / 'blender'
QUALITY = {'draft': ('eevee', 8, '640x360'), 'preview': ('eevee', 16, '1280x720'), 'final': ('cycles', 8, '1280x720'),
           'final_hd': ('cycles', 16, '1920x1080')}
MACHINE = 'NvidiaTeslaT4'                                   # Kaggle's "GPU T4 x2"
PRIVATE_FIELDS = ('text', 'title', 'overlays', 'reason')    # script words stay in the app

NO_GPU = 'no-gpu.json'                                      # left in a run's output when its machine had no usable GPU

NOTEBOOK = r'''"""JoVE 3D render job: renders every shot of the embedded scene plan on the GPUs; one zip per shot in the output.
A machine without a usable graphics card stops at once and leaves no-gpu.json, so Studio can try another GPU type
instead of waiting hours for a render on the processor."""
import base64, io, json, os, queue, shutil, subprocess, threading, time, zipfile
from pathlib import Path
T0 = time.time()
CODE = __CODE__
SHOTS = __SHOTS__            # [(id, frames)] longest first
ENGINE, SAMPLES, RES = __QUALITY__
BLENDER_URL = 'https://download.blender.org/release/Blender4.5/blender-4.5.17-linux-x64.tar.xz'
WORK, TMP = Path('/kaggle/working'), Path('/kaggle/tmp')
NO_GPU_EXIT = 3              # the engine's exit code when Blender finds no graphics card
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
def no_gpu(reason, detail=''):
    (WORK / 'no-gpu.json').write_text(json.dumps(dict(reason=reason, gpus=gpus, detail=detail[-2000:])))
    log('NO GPU:', reason)
def device_of(path):
    for line in open(path, errors='replace'):
        if line.startswith('BUILT step'):
            return line.rsplit(', ', 1)[-1].strip()
    return ''
TMP.mkdir(parents=True, exist_ok=True)
code = TMP / 'engine'
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(code)
gpus = [g for g in sh('nvidia-smi --query-gpu=name --format=csv,noheader').splitlines() if g.strip()]
log('GPUs:', gpus or 'none')
results, blocked = [], []
def lane(gpu, jobs, blender):
    while True:
        try:
            sid, frames = jobs.get_nowait()
        except queue.Empty:
            return
        out = TMP / f'step-{sid}'
        start = time.time()
        cmd = [blender, '-b', '--factory-startup', '-P', str(code / 'engine.py'), '--', '--plan', str(code / 'plan.json'),
               '--step', sid, '--out', str(out), '--res', RES, '--engine', ENGINE, '--samples', str(SAMPLES),
               '--device', 'gpu', '--jpeg']
        with open(WORK / f'step-{sid}.log', 'w') as f:
            rc = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=f, stderr=subprocess.STDOUT).returncode
        if rc == NO_GPU_EXIT:                # this card is unusable: leave the shot to the other cards
            blocked.append(open(WORK / f'step-{sid}.log', errors='replace').read())
            jobs.put((sid, frames))
            log(f'GPU {gpu} unusable for Blender; step {sid} left to the other cards')
            return
        n = len(list(out.glob('f_*')))
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(WORK / f'step-{sid}.log', out / 'render.log')
        shutil.make_archive(str(WORK / f'step-{sid}'), 'zip', TMP, out.name)
        device = device_of(WORK / f'step-{sid}.log')
        results.append(dict(id=sid, code=rc, frames=n, seconds=round(time.time() - start, 1), gpu=gpu, device=device))
        log(f'step {sid} on GPU {gpu} ({device or "?"}): exit {rc}, {n}/{frames} frames, {time.time() - start:.0f}s')
def render_all():
    sh('apt-get -qq update && apt-get -qq install -y libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 libxxf86vm1 '
       'libxfixes3 libxkbcommon-x11-0 libwayland-client0 > /dev/null 2>&1')
    subprocess.run(f'curl -sSL {BLENDER_URL} | tar -xJ -C {TMP}', shell=True, check=True)
    blender = str(next(TMP.glob('blender-4.5*/blender')))
    log('Blender ready')
    jobs = queue.Queue()
    for shot in SHOTS:
        jobs.put(shot)
    threads = [threading.Thread(target=lane, args=(g, jobs, blender)) for g in range(max(1, len(gpus)))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if len(blocked) == len(threads):
        no_gpu('Blender could not use any graphics card', blocked[0])
    (WORK / 'results.json').write_text(json.dumps(results, indent=2))
if gpus:
    render_all()
else:
    no_gpu('this Kaggle machine has no graphics card')
log('ALL DONE')
'''


def engine_plan(plan):
    """The plan as the 3D engine needs it: without the script text, titles and on-screen captions."""
    out = {k: v for k, v in plan.items() if k not in ('title', 'steps')}
    out['steps'] = [{k: v for k, v in s.items() if k not in PRIVATE_FIELDS} for s in plan['steps']]
    return out


def notebook_source(plan, quality='final'):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(ENGINE_DIR.glob('*.py')):
            z.write(path, path.name)
        z.writestr('plan.json', json.dumps(engine_plan(plan)))
    shots = sorted(((s['id'], s['frames']) for s in plan['steps']), key=lambda x: -x[1])
    return (NOTEBOOK.replace('__CODE__', repr(base64.b64encode(buf.getvalue()).decode()))
            .replace('__SHOTS__', repr(shots)).replace('__QUALITY__', repr(QUALITY[quality])))


def installed(*names):
    """'kaggle 2.2.5, kagglesdk missing, ...': what the server really has, for error messages."""
    found = []
    for name in names:
        try:
            found.append(f'{name} {metadata.version(name)}')
        except metadata.PackageNotFoundError:
            found.append(f'{name} missing')
    return ', '.join(found)


# Modules the Kaggle client imports, with the package that provides each. kaggle 2.2.5 imports six without declaring
# it, so a server can have the client installed and still lack six. Only these are ever installed automatically.
HELPERS = {'kaggle': 'kaggle>=2.2,<3', 'six': 'six', 'kagglesdk': 'kagglesdk', 'bleach': 'bleach',
           'slugify': 'python-slugify', 'dotenv': 'python-dotenv', 'dateutil': 'python-dateutil', 'tqdm': 'tqdm',
           'jupytext': 'jupytext', 'packaging': 'packaging', 'certifi': 'certifi', 'urllib3': 'urllib3',
           'requests': 'requests', 'google': 'protobuf', 'webencodings': 'webencodings',
           'text_unidecode': 'text-unidecode', 'yaml': 'pyyaml'}


def installer(run):
    """The command that installs packages for this Python: uv when the host has it, otherwise pip (set up if needed)."""
    uv = shutil.which('uv')
    if uv:
        return [uv, 'pip', 'install', '--python', sys.executable]
    if run([sys.executable, '-m', 'pip', '--version'], capture_output=True, text=True, timeout=60).returncode != 0:
        run([sys.executable, '-m', 'ensurepip', '--upgrade'], capture_output=True, text=True, timeout=300)
    return [sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--upgrade']


def load_kaggle(log=print, target=None, run=subprocess.run):
    """The KaggleApi class. Whatever the server lacks (the client itself, or a helper it imports such as six) is
    installed once into a temporary folder; any other import problem is reported with the versions the server has."""
    target = Path(target or Path(tempfile.gettempdir()) / 'studio-kaggle')
    added = []
    while True:
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            return KaggleApi
        except ImportError as error:
            problem = error
        missing = (getattr(problem, 'name', None) or '').split('.')[0]
        package = HELPERS.get(missing) if isinstance(problem, ModuleNotFoundError) else None
        if not package or missing in added:
            raise RuntimeError(f'Kaggle tool failed to load: {problem} '
                               f'({installed("kaggle", "kagglesdk", "protobuf", "requests")})') from problem
        log(f'Installing {package} for the Kaggle tool on this server (first 3D job on a fresh host)')
        done = run(installer(run) + ['--target', str(target), package], capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            tail = ' '.join((done.stderr or done.stdout or '').split())[-300:]
            raise RuntimeError(f'The Kaggle tool needs {package}, which could not be installed here: {tail}') from problem
        if str(target) not in sys.path:
            sys.path.insert(0, str(target))
        importlib.invalidate_caches()
        for name in [n for n in sys.modules if n.split('.')[0] == 'kaggle']:     # retry the import from scratch
            del sys.modules[name]
        added.append(missing)


def api(config=None, log=print):
    """Signed-in KaggleApi. Credentials from the job settings go into this process's environment only."""
    config = config or {}
    token = str(config.get('KAGGLE_API_TOKEN') or '').strip()
    if token:
        os.environ['KAGGLE_API_TOKEN'] = token
    elif config.get('KAGGLE_USERNAME') and config.get('KAGGLE_KEY'):
        os.environ['KAGGLE_USERNAME'] = str(config['KAGGLE_USERNAME']).strip()
        os.environ['KAGGLE_KEY'] = str(config['KAGGLE_KEY']).strip()
    KaggleApi = load_kaggle(log)
    k = KaggleApi()
    try:
        k.authenticate()
    except SystemExit as error:                             # the Kaggle client exits when no credentials work
        raise RuntimeError('Kaggle sign-in failed. Check KAGGLE_API_TOKEN in the app secrets.') from error
    return k


def job_slug():
    """A new notebook name for every job, so two jobs never overwrite each other."""
    return f"jove-3d-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.urandom(3).hex()}"


def status_of(reply):
    """Lower-case status name ('queued', 'running', 'complete', 'error', ...) from the Kaggle client's reply."""
    value = reply.get('status') if isinstance(reply, dict) else getattr(reply, 'status', reply)
    return str(getattr(value, 'name', None) or value or '').lower()


def failure_of(reply):
    if isinstance(reply, dict):
        return reply.get('failureMessage') or reply.get('failure_message') or ''
    return getattr(reply, 'failure_message', '') or ''


def download_output(k, ref, folder, pages=50):
    """Every output file of the finished notebook (the client hands them over a page at a time)."""
    token = None
    for _ in range(pages):
        reply = k.kernels_output(ref, str(folder), force=True, page_token=token)
        token = reply[1] if isinstance(reply, tuple) and len(reply) > 1 else None
        if not token:
            return


MACHINES = ('NvidiaTeslaT4', 'NvidiaL4X1', 'NvidiaL4')     # tried in turn when Kaggle cannot start a GPU
GPU_NAMES = {'NvidiaTeslaT4': 'T4 x2', 'NvidiaL4X1': 'L4', 'NvidiaL4': 'L4 (multi-GPU)'}
WAITING = ('queued', 'new_script', '')                       # Kaggle has not given the job a GPU yet


def gpu_name(machine):
    return GPU_NAMES.get(machine, machine)


STALE = ('queued', 'new_script', 'running')                  # an earlier job's run that has not ended


def clear_stale(k, log):
    """Studio runs one job at a time, so a jove-3d notebook still waiting or running on Kaggle belongs to a job that was
    stopped (an app restart) or gave up on it (time limit). Delete it, so it neither holds the GPU slot nor uses GPU
    hours for nobody."""
    try:
        listed = k.kernels_list(search='jove-3d', mine=True, page_size=50) or []
    except Exception as problem:                            # cleanup only
        log(f'Could not check for earlier Kaggle renders ({problem})')
        return
    for kernel in listed:
        ref = str(getattr(kernel, 'ref', '') or '')
        if not ref.split('/')[-1].startswith('jove-3d-'):
            continue
        try:
            state = status_of(k.kernels_status(ref))
            if state in STALE:
                k.kernels_delete(ref, no_confirm=True)
                log(f'Removed an earlier render still {"running" if state == "running" else "waiting"} on Kaggle '
                    f'({ref.split("/")[-1]})')
        except Exception as problem:
            log(f'Could not remove the earlier Kaggle render {ref} ({problem})')


def no_gpu_reason(output):
    """Why the run's machine could not render, if it left no-gpu.json; '' when it rendered."""
    marker = Path(output) / NO_GPU
    if not marker.exists():
        return ''
    try:
        return str(json.loads(marker.read_text(encoding='utf-8')).get('reason') or 'no graphics card')
    except (OSError, ValueError, AttributeError):
        return 'no graphics card'


def delete_run(k, ref, slug, log):
    try:
        k.kernels_delete(ref, no_confirm=True)
    except Exception as problem:                            # best effort: the run ends by itself at Kaggle's limit
        log(f'Could not cancel {slug} ({problem})')


def call_off(k, ref, slug, log):
    try:
        k.kernels_delete(ref, no_confirm=True)
    except Exception as problem:                            # best effort: the run ends by itself at its time limit
        log(f'Could not cancel the Kaggle job {slug} ({problem})')
    raise Cancelled(f'Kaggle job {slug} called off: another GPU source finished first')


def wait_for(k, ref, slug, machine, started, timeout, poll, patience, log, stop=None):
    """Follow one Kaggle run. Returns (status, reply) once it ends, or ('stalled', None) when it waited in the GPU queue
    longer than `patience` seconds (Kaggle staff advise cancelling and retrying then). If `stop` is set (another GPU
    source finished first), the run is cancelled and Cancelled raised."""
    pushed, last_log, misses, status, reply = time.monotonic(), -1e9, 0, '', None
    while True:
        if stop is None:
            time.sleep(poll)
        elif stop.wait(poll):
            call_off(k, ref, slug, log)
        try:
            reply = k.kernels_status(ref)
        except Exception as problem:                        # a dropped connection should not end a long render
            misses += 1
            if misses >= 10:
                raise RuntimeError(f'Lost contact with the Kaggle job {slug}: {problem}') from problem
            continue
        misses, previous, status = 0, status, status_of(reply)
        if any(x in status for x in ('complete', 'error', 'cancel')):
            return status, reply
        now = time.monotonic()
        if now - started > timeout:
            raise TimeoutError(f'The Kaggle render {slug} did not finish in {int(timeout // 60)} minutes.')
        waiting = status in WAITING
        if waiting and now - pushed >= patience and now - started + 600 < timeout:
            return 'stalled', None
        if status != previous or now - last_log >= 60:
            last_log = now
            minutes = int((now - pushed) // 60)
            log(f'Waiting for a free Kaggle GPU ({gpu_name(machine)}): {minutes} min' if waiting else
                f'Kaggle is rendering on {gpu_name(machine)}: {minutes} min')


def render_kaggle(plan, plan_path, renders, quality='final', log=print, config=None, slug=None, poll=20,
                  timeout=3 * 3600, client=None, machines=MACHINES, patience=None, stop=None):
    """Render every shot on Kaggle; frames land in renders/step-<id>. Returns per-shot results like render_local.

    Kaggle's free GPUs sometimes sit in a queue for hours. A run that has not started after `patience` seconds
    (KAGGLE_QUEUE_MINUTES, default 15) is cancelled and pushed again on the next GPU type; types the account may not use
    are skipped, and so are types whose machine came without a usable graphics card. A run still going when this stops
    (time limit, lost contact) is cancelled on Kaggle, so it does not keep using GPU hours."""
    config = config or {}
    k = client or api(config, log)
    user = (getattr(k, 'config_values', None) or {}).get('username') or config.get('KAGGLE_USERNAME')
    if not user:
        raise RuntimeError('Kaggle sign-in gave no username. Add KAGGLE_USERNAME to the app secrets.')
    patience = 60 * float(patience if patience is not None else config.get('KAGGLE_QUEUE_MINUTES') or 15)
    base = slug or job_slug()
    renders = Path(renders)
    folder = renders / 'kaggle-job'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'render_job.py').write_text(notebook_source(plan, quality), encoding='utf-8')
    clear_stale(k, log)
    choices, refused, unusable, started = list(machines), [], [], time.monotonic()
    attempt, turn = 0, 0                                    # runs pushed (for their names); which GPU type is next
    live = None                                             # (ref, slug) of a run that may still be on Kaggle
    try:
        while True:
            if stop is not None and stop.is_set():
                raise Cancelled('another GPU source finished first')
            if not choices:
                if unusable:
                    raise RuntimeError('Kaggle gave no working GPU: ' + '; '.join(refused + unusable))
                raise RuntimeError('Kaggle accepted none of the GPU types: ' + '; '.join(refused))
            machine = choices[turn % len(choices)]
            attempt += 1
            slug = base if attempt == 1 else f'{base}-{attempt}'
            ref = f'{user}/{slug}'
            (folder / 'kernel-metadata.json').write_text(json.dumps({
                'id': ref, 'title': slug, 'code_file': 'render_job.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True,
                'machine_shape': machine, 'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [],
                'model_sources': []}), encoding='utf-8')
            pushed = k.kernels_push(str(folder))
            error = pushed.get('error') if isinstance(pushed, dict) else getattr(pushed, 'error', None)
            if error:
                refused.append(f'{gpu_name(machine)}: {error}')
                log(f'Kaggle did not accept {gpu_name(machine)} ({error})')
                choices.remove(machine)
                attempt -= 1
                continue
            live = (ref, slug)
            log(f'Kaggle job {slug} started on {gpu_name(machine)} ({len(plan["steps"])} shots, {quality})')
            status, reply = wait_for(k, ref, slug, machine, started, timeout, poll, patience, log, stop)
            if status == 'stalled':
                turn += 1
                following = choices[turn % len(choices)]
                log(f'No {gpu_name(machine)} GPU free on Kaggle after {int(patience // 60)} min; '
                    f'cancelling and trying {gpu_name(following)}')
                delete_run(k, ref, slug, log)
                live = None
                continue
            live = None                                     # the run has ended on Kaggle
            output = folder / f'output-{attempt}'
            output.mkdir(parents=True, exist_ok=True)
            download_output(k, ref, output)
            reason = no_gpu_reason(output)
            if not reason:
                break
            unusable.append(f'{gpu_name(machine)}: {reason}')
            choices.remove(machine)                         # the next type in order moves up to this turn
            log(f'Kaggle gave {gpu_name(machine)} without a working graphics card ({reason}); ' +
                (f'trying {gpu_name(choices[turn % len(choices)])}' if choices else 'no other GPU type left'))
            delete_run(k, ref, slug, log)
    except Cancelled:
        raise                                               # call_off has already cancelled the run
    except BaseException:
        if live:
            log(f'Cancelling the Kaggle job {live[1]} so it stops using GPU time')
            delete_run(k, *live, log)
        raise
    failure = failure_of(reply)
    results = json.loads((output / 'results.json').read_text()) if (output / 'results.json').exists() else []
    for z in sorted(output.glob('step-*.zip')):
        with zipfile.ZipFile(z) as archive:
            archive.extractall(renders)
    for s in plan['steps']:
        if not any(r['id'] == s['id'] for r in results):
            results.append(dict(id=s['id'], code='missing', frames=0, seconds=0,
                                error=f'Kaggle job ended: {status}' + (f' ({failure})' if failure else '')))
    (renders / 'render-results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    if all(r.get('code') == 0 for r in results):
        try:
            k.kernels_delete(ref, no_confirm=True)
        except Exception as problem:                        # cleanup only; the frames are already here
            log(f'Kaggle notebook {slug} was kept ({problem})')
    log(f"Kaggle render {status}: {sum(int(r.get('frames') or 0) for r in results)} frames")
    return results


def renderer(config, log=print):
    """A job.build renderer that renders on Kaggle with the job's credentials."""
    return lambda plan, plan_path, renders, quality, _log: render_kaggle(plan, plan_path, renders, quality, log, config)
