"""Script -> 3D video package: narration clock, scene plan, render, assembly and checks, with stage timings.

Used by the Studio worker (OUTPUT_STYLE = animation_3d) and by the command line:

  python -m animation.job --script script.txt --narration-dir DIR --out OUT [--plan plan.json] [--quality final]
  (--narration-dir: one WAV per step, in order; or --narration FILE: one voice-over split at its pauses)

Without --plan the AI planner writes the plan (needs OPENAI_API_KEY in the environment).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from . import assemble as A
from . import narration as N
from . import plan as P
from . import planner as PL
from . import render as R


def technical_checks(plan, results, summary):
    """Plain checks on the finished package; anything here goes into the review report."""
    issues = []
    for r in results:
        shot = next(s for s in plan['steps'] if s['id'] == r['id'])
        if r['code'] != 0 or r['frames'] == 0:
            issues.append({'step': shot['step'], 'issue': f"shot {r['id']} did not render ({r.get('error') or 'no frames'})"})
        elif r['frames'] < shot['frames']:
            issues.append({'step': shot['step'], 'issue': f"shot {r['id']} rendered {r['frames']} of {shot['frames']} frames"})
    if summary and abs(summary['frames'] - plan['frames']) > 1:
        issues.append({'step': None, 'issue': f"video has {summary['frames']} frames, plan {plan['frames']}"})
    return issues


def build(steps, out, title, narration_files=None, narration_file=None, plan_raw=None, gateway=None, references=None,
          quality='final', backend='local', log=print, render_results=None, renderer=None):
    """steps: [(number, text)]. Returns the job report (also written to out/report.json)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, timings = time.monotonic(), {}

    def stage(name, started):
        timings[name] = round(time.monotonic() - started, 1)
        log(f'{name}: {timings[name]} s')

    t = time.monotonic()
    ff = N.ffmpeg_exe()
    track = out / 'narration.wav'
    if narration_files:
        spans, total = N.join_steps(ff, narration_files, track)
    else:
        import shutil
        shutil.copyfile(narration_file, track)
        spans, total = N.split_by_pauses(ff, track, len(steps))
    durations = [b - a for a, b in spans]
    stage('narration', t)

    t = time.monotonic()
    reasons = {}
    if plan_raw is None:
        if gateway is None:
            raise ValueError('No scene plan and no planner model configured.')
        plan_raw, reasons = PL.plan_script([(n, text, d) for (n, text), d in zip(steps, durations)], gateway, title, references)
    plan, issues = P.validate(plan_raw)
    P.assign_frames(plan, spans)
    plan_path = out / 'plan.json'
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding='utf-8')
    stage('plan', t)

    t = time.monotonic()
    renders = out / 'renders'
    if render_results is None and renderer is not None:
        render_results = renderer(plan, plan_path, renders, quality, log)
    if render_results is None:
        if backend == 'local':
            render_results = R.render_local(plan, plan_path, renders, quality, log=lambda r: log(f"rendered {r['id']}: {r['frames']} frames in {r['seconds']} s"))
        else:
            raise ValueError(f'Unknown render backend {backend!r}')
    stage('render', t)

    t = time.monotonic()
    package = out / 'package'
    summary = A.assemble(plan, renders, package, track, ff, preset='veryfast' if quality == 'draft' else 'medium')
    stage('assembly', t)

    issues += technical_checks(plan, render_results, summary)
    report = dict(schema='jove-3d-report/1', title=title, publication_approved=False, human_review_required=True,
                  narration_seconds=round(total, 2), video_seconds=summary['seconds'], shots=len(plan['steps']),
                  issues=issues, planner_reasons=reasons, stage_seconds=timings,
                  total_seconds=round(time.monotonic() - t0, 1), quality=quality, backend=backend,
                  outputs={k: v for k, v in summary.items() if k in ('video', 'named_video', 'premiere', 'package')})
    (out / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def read_script(path):
    """Numbered steps from a plain text script ('1. Do this.')."""
    steps = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        m = re.match(r'\s*(\d+)[.)]\s+(.*\S)', line)
        if m:
            steps.append((int(m.group(1)), m.group(2)))
    if not steps:
        raise ValueError('No numbered steps found in the script.')
    return steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--script', type=Path, required=True)
    p.add_argument('--title', default='')
    p.add_argument('--narration-dir', type=Path)
    p.add_argument('--narration', type=Path)
    p.add_argument('--plan', type=Path, help='a scene plan to use instead of the AI planner')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--quality', default='final', choices=sorted(R.QUALITY))
    a = p.parse_args()
    steps = read_script(a.script)
    files = sorted(a.narration_dir.glob('*.wav')) if a.narration_dir else None
    gateway = None
    if not a.plan:
        import os
        import sys
        import tomllib
        studio = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(studio))
        from pipeline.providers import ModelGateway
        key = os.environ.get('OPENAI_API_KEY')
        secrets = studio / '.streamlit' / 'secrets.toml'          # git-ignored local settings; the key is never printed
        if not key and secrets.exists():
            key = tomllib.loads(secrets.read_text(encoding='utf-8')).get('OPENAI_API_KEY')
        if not key:
            raise SystemExit('No OpenAI key: set OPENAI_API_KEY or add it to studio/.streamlit/secrets.toml')
        gateway = ModelGateway(key, os.environ.get('VISION_MODEL', 'gpt-4.1-mini'), 6, cache_dir=a.out / 'planner-cache')
    plan_raw = json.loads(a.plan.read_text(encoding='utf-8')) if a.plan else None
    report = build(steps, a.out, a.title or a.script.stem, files, a.narration, plan_raw, gateway, quality=a.quality)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
