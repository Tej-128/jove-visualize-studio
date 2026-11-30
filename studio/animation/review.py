"""Head of Animation review in the Studio: every 3D video is checked before it is sent.

For each shot: the engine's own checks (qa.py results in the shot's meta.json) plus a look at four of its frames by the
vision model, briefed with review_rules.md (checklist and mistakes log) and the team's feedback file. Every note has a
severity; a video passes only with no blockers and no majors. Team feedback from the Studio's feedback box is kept in
FEEDBACK_FILE in the Studio's output folder and read on every review, so each comment is checked on every later video.
"""
from __future__ import annotations

import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from PIL import Image

RULES = Path(__file__).with_name('review_rules.md')
FEEDBACK_FILE = '3d-review-feedback.md'
SEVERITIES = ('BLOCKER', 'MAJOR', 'MINOR')

INSTRUCTIONS = """You are the Head of Animation for JoVE's 3D protocol videos: a demanding head of an animation studio who
also understands laboratory science. You review one shot of a video before it is sent to the team. You get the step the
shot must show, the engine's automatic check results, and four frames from the shot (start to end: top left, top
right, bottom left, bottom right). Titles and information cards are added later; do not review text.

Judge every area of the checklist below that the frames let you judge: science and fidelity to the step, clarity of
the action, animation (anything passing through anything, floating or sunk objects, natural grips, sleeves running out
of the frame), look and contrast (the main object must stand out; no white on white), continuity, and overall quality.
Treat every automatic check problem as a BLOCKER, and look closely at any automatic warning. A mistake from the
mistakes log that appears again is a BLOCKER.

Report only problems you can actually see or that the checks found; say which frame. Severity: BLOCKER (wrong
science, a broken rule, or a repeated mistake), MAJOR (clearly below the pilot's quality), MINOR (polish). For each,
give the general fix (in the engine, a scene template, the planner or the plan rules) that would prevent it in every
script, never a one-off tweak. verdict is PASS only if there is no BLOCKER and no MAJOR.

Rules, checklist and mistakes log:
{rules}

Team feedback (newest last; each comment applies to every video):
{feedback}
"""


def schema():
    note = {'type': 'object', 'additionalProperties': False, 'required': ['severity', 'area', 'note', 'fix'],
            'properties': {'severity': {'type': 'string', 'enum': list(SEVERITIES)}, 'area': {'type': 'string'},
                           'note': {'type': 'string'}, 'fix': {'type': 'string'}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['verdict', 'notes'],
            'properties': {'verdict': {'type': 'string', 'enum': ['PASS', 'FAIL']},
                           'notes': {'type': 'array', 'items': note}}}


def frame_files(folder):
    folder = Path(folder)
    return sorted(folder.glob('f_*.jpg')) or sorted(folder.glob('f_*.png'))


def sheet(folder, width=1024):
    """Four evenly spaced frames of a shot in a 2x2 JPEG, as a data URL; None when the shot has no frames."""
    files = frame_files(folder)
    if not files:
        return None
    picks = sorted({round(i * (len(files) - 1) / 3) for i in range(4)})
    tiles = [Image.open(files[i]).convert('RGB') for i in picks]
    tw = width // 2
    th = round(tw * tiles[0].height / tiles[0].width)
    out = Image.new('RGB', (tw * 2, th * 2), (16, 16, 24))
    for k, im in enumerate(tiles):
        out.paste(im.resize((tw, th)), ((k % 2) * tw, (k // 2) * th))
    buf = io.BytesIO()
    out.save(buf, 'JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def machine_qa(folder):
    try:
        meta = json.loads((Path(folder) / 'meta.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return meta.get('qa') or {}


def review_shot(step, folder, gateway, instructions):
    qa = machine_qa(folder)
    notes = [dict(severity='BLOCKER', area='Animation (automatic check)', note=p,
                  fix='Fix the scene template so the check passes for every script.') for p in qa.get('problems', [])]
    info = dict(id=step['id'], step=step['step'], title=step.get('title', ''), template=step['template'])
    image = sheet(folder)
    if image is None:
        notes.append(dict(severity='BLOCKER', area='Technical delivery', note='The shot has no rendered frames.',
                          fix='Render the shot.'))
        return dict(info, verdict='FAIL', notes=notes)
    payload = dict(step=step['step'], shot=step['id'], title=step.get('title', ''), step_text=step.get('text', ''),
                   template=step['template'], look=step.get('look'),
                   automatic_checks=dict(problems=qa.get('problems', []), warnings=qa.get('warnings', [])))
    answer = gateway.ask(instructions, payload, [dict(data=image, time=0, detail='high',
                                                      label=f"Shot {step['id']}: four frames, start to end")], schema())
    notes += [n for n in answer.get('notes', []) if isinstance(n, dict) and n.get('severity') in SEVERITIES]
    failed = any(n['severity'] in ('BLOCKER', 'MAJOR') for n in notes)
    return dict(info, verdict='FAIL' if failed else 'PASS', notes=notes)


def review_video(plan, renders, gateway, feedback='', log=print, workers=4):
    """{verdict, counts, shots: [{id, step, title, template, verdict, notes}]} for every shot of the plan."""
    instructions = INSTRUCTIONS.format(rules=RULES.read_text(encoding='utf-8'),
                                       feedback=feedback.strip() or '(none yet)')
    renders = Path(renders)

    def one(step):
        try:
            return review_shot(step, renders / f"step-{step['id']}", gateway, instructions)
        except Exception as problem:                 # a failed review is reported, never silently passed
            return dict(id=step['id'], step=step['step'], title=step.get('title', ''), template=step['template'],
                        verdict='FAIL', notes=[dict(severity='MAJOR', area='Review',
                                                    note=f'The AI review of this shot failed ({type(problem).__name__}).',
                                                    fix='Check the shot by eye, or run the review again.')])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        shots = list(pool.map(one, plan['steps']))
    counts = {s: sum(1 for sh in shots for n in sh['notes'] if n['severity'] == s) for s in SEVERITIES}
    verdict = 'PASS' if not counts['BLOCKER'] and not counts['MAJOR'] else 'FAIL'
    log(f"Head of Animation review: {verdict} ({counts['BLOCKER']} blockers, {counts['MAJOR']} majors, "
        f"{counts['MINOR']} minor notes)")
    return dict(verdict=verdict, counts=counts, shots=shots)


def markdown(result):
    c = result['counts']
    lines = ['# Head of Animation review', '',
             f"**Verdict: {result['verdict']}** ({c['BLOCKER']} blockers, {c['MAJOR']} majors, {c['MINOR']} minor notes)."
             ' A video passes only with no blockers and no majors.', '']
    for sh in result['shots']:
        lines += [f"## Step {sh['step']} (shot {sh['id']}, {sh['template']}): {sh['verdict']}", '']
        lines += [f"- **{n['severity']}**, {n['area']}: {n['note']} General fix: {n['fix']}" for n in sh['notes']]
        lines += ['- No problems found.'] if not sh['notes'] else []
        lines.append('')
    return '\n'.join(lines)


def read_feedback(store, folder_id, cache):
    """The team feedback file's text, or '' when there is none yet or it can't be read."""
    try:
        item = next((f for f in store.children(folder_id) if f['name'] == FEEDBACK_FILE), None)
        if item is None:
            return ''
        store.download(item['id'], Path(cache) / FEEDBACK_FILE)
        return (Path(cache) / FEEDBACK_FILE).read_text(encoding='utf-8')
    except Exception:
        return ''


def add_feedback(store, folder_id, cache, video, text, today=None):
    """Append one comment (one line) to the shared feedback file in the Studio's output folder."""
    text = ' '.join(str(text).split())[:2000]
    if not text:
        raise ValueError('Write the feedback first.')
    current = read_feedback(store, folder_id, cache)
    head = current.rstrip() + '\n' if current.strip() else '# 3D review feedback (newest last)\n\n'
    path = Path(cache) / FEEDBACK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + f"- {(today or date.today()).isoformat()}, {' '.join(str(video).split())[:80]}: {text}\n",
                    encoding='utf-8')
    store.upload(path, folder_id)
