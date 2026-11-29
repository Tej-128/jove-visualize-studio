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
    backend = config.get('RENDER_BACKEND', 'helper')
    quality = config.get('RENDER_QUALITY', 'final')
    progress = lambda m: checkpoint('rendering', detail=m)
    if backend == 'kaggle':
        from . import kaggle_backend

        def render(plan, plan_path, renders, quality, _log):
            store.upload(plan_path, remote)                 # the scene plan can be reviewed while the shots render
            return kaggle_backend.render_kaggle(plan, plan_path, renders, quality, progress, config)
    elif backend == 'helper':                               # any GPU computer running animation.helper (Colab, a VM)
        from . import helper
        queued = helper.renderer(store, config['OUTPUT_FOLDER_ID'], f"{folder.name}-{int(time.time())}",
                                 folder / 'helper-job', progress)

        def render(plan, plan_path, renders, quality, _log):
            store.upload(plan_path, remote)
            return queued(plan, plan_path, renders, quality, _log)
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
    try:
        report = J.build([(s.number, s.text) for s in steps], out, title, narration_files=wavs, gateway=gateway,
                         quality=quality, backend=backend, log=progress, renderer=render, library=library,
                         preset=config.get('VIDEO_PRESET') or 'faster', library_key=video_key(text))
    except (RuntimeError, TimeoutError) as error:           # render-stage messages are ours: they say what to fix
        checkpoint('rendering', detail=f'Stopped: {str(error)[:400]}')
        raise
    package = out / 'package'
    shutil.copyfile(package / 'preview.mp4', folder / 'preview.mp4')
    shutil.copyfile(package / 'editable-package.zip', folder / 'editable-package.zip')
    write_json(folder / 'report.json', report)
    review = ['# 3D animation review', '', 'Publication is not approved. A scientist must review every shot.', '']
    for i in report['issues']:
        review.append(f"- Step {i['step']}: {i['issue']}" if i.get('step') else f"- {i['issue']}")
    if not report['issues']:
        review.append('- No technical issues found. Scientific review is still required.')
    (folder / 'review.md').write_text('\n'.join(review) + '\n', encoding='utf-8')
    for name in ('preview.mp4', 'editable-package.zip', 'report.json', 'review.md'):
        store.upload(folder / name, remote)
    store.upload(out / 'plan.json', remote)
    checkpoint('review', 'needs_review', output_style='animation_3d', verification=report['outputs'],
               detail=f"3D video rendered: {report['shots']} shots, {report['video_seconds']} s, "
                      f"{report['total_seconds'] / 60:.1f} min. Scientific review is required before use.",
               issues=report['issues'], processing_status='complete', technical_status='rendered',
               scientific_status='human_review_required')
