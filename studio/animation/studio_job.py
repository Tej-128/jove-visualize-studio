"""Studio worker stage for OUTPUT_STYLE = animation_3d: script -> narration (ElevenLabs, per step) -> 3D video package.

Called from pipeline.runner.run() once the job folder and Drive output folder exist. Footage matching is skipped: the
3D shots are planned from the script, so the job is shorter. Outputs keep the Studio names (preview.mp4,
editable-package.zip, report.json) so downloads and the status page work unchanged.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import job as J
from .library import video_key

IDENTITIES_FILE = '3d-identities.json'              # {video key: look} in the Studio's output folder, newest last


def video_identities(store, folder_id, cache):
    """The look (plan.IDENTITY_NAMES) each earlier video used; empty when there is no record yet or it can't be read."""
    try:
        item = next((f for f in store.children(folder_id) if f['name'] == IDENTITIES_FILE), None)
        if item is None:
            return {}
        store.download(item['id'], Path(cache) / IDENTITIES_FILE)
        return json.loads((Path(cache) / IDENTITIES_FILE).read_text(encoding='utf-8'))
    except Exception:
        return {}


def remember_identity(store, folder_id, cache, key, plan_path):
    """Record this video's look, so the next videos pick different ones and a re-run of this script keeps it."""
    chosen = json.loads(Path(plan_path).read_text(encoding='utf-8')).get('identity')
    if not chosen:
        return
    known = video_identities(store, folder_id, cache)
    known.pop(key, None)
    known[key] = chosen
    path = Path(cache) / IDENTITIES_FILE
    path.write_text(json.dumps(known, indent=1), encoding='utf-8')
    store.upload(path, folder_id)


def head_of_animation(out, folder, config, store, gateway_class, checkpoint, progress):
    """The Head of Animation review of every shot (review.py). Writes review.json; None if it could not run."""
    try:
        from . import review as RV
        checkpoint('rendering', detail='Head of Animation review: checking every shot.')
        plan = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
        feedback = RV.read_feedback(store, config['OUTPUT_FOLDER_ID'], folder)
        gateway = gateway_class(config['OPENAI_API_KEY'], config.get('VISION_MODEL', 'gpt-4.1-mini'),
                                len(plan['steps']) + 4, cache_dir=folder / 'review-cache')
        result = RV.review_video(plan, out / 'renders', gateway, feedback, progress)
        (folder / 'review.json').write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')
        return result
    except Exception as problem:                            # the video is still delivered, marked as not reviewed
        progress(f'Head of Animation review could not run ({type(problem).__name__}: {str(problem)[:200]}).')
        return None


def clear_intermediates(out, folder):
    """Free disk once the video, package, plan and reports are uploaded: loose frames, the package's working copies
    and downloaded render results. Never the job's own outputs (preview.mp4, editable-package.zip, *.json, *.md)."""
    for junk in (Path(out) / 'renders', Path(out) / 'package', Path(folder) / 'helper-job', Path(folder) / 'review-cache'):
        shutil.rmtree(junk, ignore_errors=True)


def run_animation(folder, text, config, checkpoint, store, remote):
    from jove_visualizer.script_parser import parse_steps_from_text
    from pipeline.providers import ModelGateway
    from pipeline.runner import prepare_narration, write_json

    folder = Path(folder)
    steps = parse_steps_from_text(text)
    if not steps:
        raise ValueError('No numbered script steps found')
    if len(steps) > 20:
        raise ValueError('Pilot limit: 20 script steps')
    checkpoint('narration', detail=f'Generating narration for {len(steps)} steps.', output_style='animation_3d')
    voice = config['voice']
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda a: prepare_narration(folder, a[1], a[0], voice, config['ELEVENLABS_API_KEY']),
                                enumerate(steps)))
    for _, path, _, generated in results:
        if generated:
            store.upload(path, remote)
    wavs = [path for _, path, _, _ in sorted(results)]
    checkpoint('scene_plan', detail='Planning the 3D scenes from the script.')
    gateway = ModelGateway(config['OPENAI_API_KEY'], config.get('VISION_MODEL', 'gpt-4.1-mini'), 6,
                           cache_dir=folder / 'planner-cache')
    out = folder / 'animation'
    # race (the default when Kaggle is set up): Kaggle and the render helpers (Colab, this laptop, later a JoVE VM) all
    # start on the video and the first to finish is used. kaggle or helper: only that one.
    kaggle_ready = bool(config.get('KAGGLE_API_TOKEN') or config.get('KAGGLE_KEY'))
    backend = config.get('RENDER_BACKEND') or ('race' if kaggle_ready else 'helper')
    quality = config.get('RENDER_QUALITY', 'final')
    progress = lambda m: checkpoint('rendering', detail=m)
    if backend in ('kaggle', 'helper', 'race'):
        from . import helper, kaggle_backend
        from .race import race
        job_name = f"{folder.name}-{int(time.time())}"

        def on_kaggle(plan, plan_path, renders, quality, log, stop=None):
            return kaggle_backend.render_kaggle(plan, plan_path, renders, quality, log, config, stop=stop)

        def on_helpers(plan, plan_path, renders, quality, log, stop=None, drive=None):
            queued = helper.renderer(drive or store, config['OUTPUT_FOLDER_ID'], job_name, folder / 'helper-job', log)
            return queued(plan, plan_path, renders, quality, log, stop=stop)

        def on_helpers_own_drive(plan, plan_path, renders, quality, log, stop=None):
            try:                                            # its own Drive connection: it runs beside the progress updates
                from pipeline.storage import DriveStore
                drive = DriveStore(config['google_service_account'])
            except Exception:
                drive = None
            return on_helpers(plan, plan_path, renders, quality, log, stop, drive)

        def render(plan, plan_path, renders, quality, _log):
            store.upload(plan_path, remote)                 # the scene plan can be reviewed while the shots render
            try:
                remember_identity(store, config['OUTPUT_FOLDER_ID'], folder, key, plan_path)
            except Exception as problem:                    # the video still renders; only the record is missing
                progress(f'Could not record this video\'s look ({str(problem)[:120]}); continuing.')
            if backend == 'kaggle':
                return on_kaggle(plan, plan_path, renders, quality, progress)
            if backend == 'helper':
                return on_helpers(plan, plan_path, renders, quality, progress)
            return race([('Kaggle', on_kaggle), ('Helpers', on_helpers_own_drive)], plan, plan_path, renders, quality,
                        progress)
    else:
        render = None
    library = None
    try:                                                    # shared scene library in the Studio's Shared Drive
        from .library import DriveLibrary
        library = DriveLibrary(store, config['OUTPUT_FOLDER_ID'], folder.parent / '3d-library-cache')
    except Exception as problem:                            # still works without it, only slower
        checkpoint('rendering', detail=f'Scene library unavailable ({str(problem)[:200]}); rendering every shot.')
    checkpoint('rendering', detail=f'Preparing the 3D shots ({quality}).')
    title = (text.strip().splitlines() or ['Protocol'])[0][:80]
    key = video_key(text)
    known = video_identities(store, config['OUTPUT_FOLDER_ID'], folder)      # each video gets its own look
    recent = [look for k, look in list(known.items())[-5:] if k != key]
    try:
        report = J.build([(s.number, s.text) for s in steps], out, title, narration_files=wavs, gateway=gateway,
                         quality=quality, backend=backend, log=progress, renderer=render, library=library,
                         preset=config.get('VIDEO_PRESET') or 'faster', library_key=key,
                         identity=known.get(key), avoid_identities=recent)
    except (RuntimeError, TimeoutError) as error:           # render-stage messages are ours: they say what to fix
        checkpoint('rendering', detail=f'Stopped: {str(error)[:400]}')
        raise
    package = out / 'package'
    shutil.copyfile(package / 'preview.mp4', folder / 'preview.mp4')
    shutil.copyfile(package / 'editable-package.zip', folder / 'editable-package.zip')
    verdict = head_of_animation(out, folder, config, store, ModelGateway, checkpoint, progress)
    if verdict:
        report['review'] = dict(verdict=verdict['verdict'], counts=verdict['counts'])
    write_json(folder / 'report.json', report)
    review = ['# 3D animation review', '', 'Publication is not approved. A scientist must review every shot.', '']
    for i in report['issues']:
        review.append(f"- Step {i['step']}: {i['issue']}" if i.get('step') else f"- {i['issue']}")
    if not report['issues']:
        review.append('- No technical issues found. Scientific review is still required.')
    if verdict:
        from .review import markdown
        review += ['', markdown(verdict)]
    (folder / 'review.md').write_text('\n'.join(review) + '\n', encoding='utf-8')
    for name in ('preview.mp4', 'editable-package.zip', 'report.json', 'review.md', 'review.json'):
        if (folder / name).exists():
            store.upload(folder / name, remote)
    store.upload(out / 'plan.json', remote)
    clear_intermediates(out, folder)
    said = (f" Head of Animation review: {verdict['verdict']} ({verdict['counts']['BLOCKER']} blockers, "
            f"{verdict['counts']['MAJOR']} majors); see review.md." if verdict else
            ' The Head of Animation review could not run; check every shot by eye.')
    checkpoint('review', 'needs_review', output_style='animation_3d', verification=report['outputs'],
               detail=f"3D video rendered: {report['shots']} shots, {report['video_seconds']} s, "
                      f"{report['total_seconds'] / 60:.1f} min.{said} Scientific review is required before use.",
               issues=report['issues'], processing_status='complete', technical_status='rendered',
               scientific_status='human_review_required')
