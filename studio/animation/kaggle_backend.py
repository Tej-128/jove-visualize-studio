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

ENGINE_DIR = Path(__file__).resolve().parent / 'blender'
QUALITY = {'draft': ('eevee', 8, '640x360'), 'preview': ('eevee', 16, '1280x720'), 'final': ('cycles', 8, '1280x720'),
           'final_hd': ('cycles', 16, '1920x1080')}
MACHINE = 'NvidiaTeslaT4'                                   # Kaggle's "GPU T4 x2"
PRIVATE_FIELDS = ('text', 'title', 'overlays', 'reason')    # script words stay in the app

NOTEBOOK = r'''"""JoVE 3D render job: renders every shot of the embedded scene plan on the GPUs; one zip per shot in the output."""
import base64, io, json, os, queue, shutil, subprocess, threading, time, zipfile
from pathlib import Path
T0 = time.time()
CODE = __CODE__
SHOTS = __SHOTS__            # [(id, frames)] longest first
ENGINE, SAMPLES, RES = __QUALITY__
BLENDER_URL = 'https://download.blender.org/release/Blender4.5/blender-4.5.17-linux-x64.tar.xz'
WORK, TMP = Path('/kaggle/working'), Path('/kaggle/tmp')
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
TMP.mkdir(parents=True, exist_ok=True)
code = TMP / 'engine'
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(code)
gpus = [g for g in sh('nvidia-smi --query-gpu=name --format=csv,noheader').splitlines() if g.strip()]
log('GPUs:', gpus or 'none')
sh('apt-get -qq update && apt-get -qq install -y libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 libxxf86vm1 '
   'libxfixes3 libxkbcommon-x11-0 libwayland-client0 > /dev/null 2>&1')
subprocess.run(f'curl -sSL {BLENDER_URL} | tar -xJ -C {TMP}', shell=True, check=True)
blender = str(next(TMP.glob('blender-4.5*/blender')))
log('Blender ready')
jobs = queue.Queue()
for shot in SHOTS:
    jobs.put(shot)
results = []
def lane(gpu):
    while True:
        try:
            sid, frames = jobs.get_nowait()
        except queue.Empty:
            return
        out = TMP / f'step-{sid}'
        start = time.time()
        cmd = [blender, '-b', '--factory-startup', '-P', str(code / 'engine.py'), '--', '--plan', str(code / 'plan.json'),
               '--step', sid, '--out', str(out), '--res', RES, '--engine', ENGINE, '--samples', str(SAMPLES), '--jpeg']
        with open(WORK / f'step-{sid}.log', 'w') as f:
            rc = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=f, stderr=subprocess.STDOUT).returncode
        n = len(list(out.glob('f_*')))
        shutil.copy(WORK / f'step-{sid}.log', out / 'render.log')
        shutil.make_archive(str(WORK / f'step-{sid}'), 'zip', TMP, out.name)
        results.append(dict(id=sid, code=rc, frames=n, seconds=round(time.time() - start, 1)))
        log(f'step {sid} on GPU {gpu}: exit {rc}, {n}/{frames} frames, {time.time() - start:.0f}s')
threads = [threading.Thread(target=lane, args=(g,)) for g in range(max(1, len(gpus)))]
[t.start() for t in threads]
[t.join() for t in threads]
(WORK / 'results.json').write_text(json.dumps(results, indent=2))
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


def render_kaggle(plan, plan_path, renders, quality='final', log=print, config=None, slug=None, poll=20,
                  timeout=3 * 3600, client=None):
    """Render every shot on Kaggle; frames land in renders/step-<id>. Returns per-shot results like render_local."""
    config = config or {}
    k = client or api(config, log)
    user = (getattr(k, 'config_values', None) or {}).get('username') or config.get('KAGGLE_USERNAME')
    if not user:
        raise RuntimeError('Kaggle sign-in gave no username. Add KAGGLE_USERNAME to the app secrets.')
    slug = slug or job_slug()
    ref = f'{user}/{slug}'
    renders = Path(renders)
    folder = renders / 'kaggle-job'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'render_job.py').write_text(notebook_source(plan, quality), encoding='utf-8')
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': ref, 'title': slug, 'code_file': 'render_job.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True, 'machine_shape': MACHINE,
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}), encoding='utf-8')
    pushed = k.kernels_push(str(folder))
    error = pushed.get('error') if isinstance(pushed, dict) else getattr(pushed, 'error', None)
    if error:
        raise RuntimeError(f'Kaggle did not accept the render job: {error}')
    log(f'Kaggle job {slug} started ({len(plan["steps"])} shots, {quality})')
    started, last_log, misses, status, reply = time.monotonic(), 0.0, 0, '', None
    while True:
        time.sleep(poll)
        try:
            reply = k.kernels_status(ref)
        except Exception as problem:                        # a dropped connection should not end a long render
            misses += 1
            if misses >= 10:
                raise RuntimeError(f'Lost contact with the Kaggle job {slug}: {problem}') from problem
            continue
        misses, previous, status = 0, status, status_of(reply)
        if any(x in status for x in ('complete', 'error', 'cancel')):
            break
        elapsed = time.monotonic() - started
        if elapsed > timeout:
            raise TimeoutError(f'The Kaggle render {slug} did not finish in {timeout // 60} minutes.')
        if status != previous or elapsed - last_log >= 60:
            last_log = elapsed
            log(f'Kaggle rendering ({status or "queued"}, {int(elapsed)} s)')
    failure = failure_of(reply)
    download_output(k, ref, folder)
    results = json.loads((folder / 'results.json').read_text()) if (folder / 'results.json').exists() else []
    for z in sorted(folder.glob('step-*.zip')):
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
