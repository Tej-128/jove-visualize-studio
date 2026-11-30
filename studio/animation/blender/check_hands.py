"""Quality checks for steps of a scene plan without rendering them: the same checks engine.py runs on every shot
(qa.py), for the reviewer and for checking scene code before anything is rendered.

usage: blender -b --factory-startup -P check_hands.py -- --plan plan.json --out report.json [--steps 03b,04]
       [--every 3] [--contrast]
For each shot it reports hands, cuffs or sleeves cutting through objects ('crossings': more than 10 hand faces is a
pass-through, fewer is a fingertip touch), props sunk into the bench or stage, sleeve ends left in the picture (after
the engine's automatic lengthening), and with --contrast a washed-out or too-dark subject.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine  # noqa: E402  (its main() runs only as a script)
import qa  # noqa: E402
import world as W  # noqa: E402


def build(step):
    """The scene of one step at its design length, exactly as engine.py builds it before rendering."""
    mats = W.reset()
    W.render_settings('cycles', (1280, 720), 8)
    state = dict(step.get('state') or {})
    state['frames'] = step['frames']
    W.MARK_Z = float(state.get('mark_cm', 8.0)) / 100.0
    W.set_look(mats, step['look'])
    return engine.TEMPLATES[step['template']](mats, step['params'], state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', default='', help='comma list of shot ids; all steps when empty')
    p.add_argument('--every', type=int, default=4)
    p.add_argument('--contrast', action='store_true', help='also render small test frames to check contrast')
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    plan = json.loads(a.plan.read_text(encoding='utf-8'))
    W.IDENTITY = W.IDENTITIES.get(plan.get('identity'), W.IDENTITIES['slate'])
    want = {s.strip() for s in a.steps.split(',') if s.strip()}
    report = []
    for step in plan['steps']:
        sid = step.get('id') or f"{step['step']:02d}"
        if want and sid not in want:
            continue
        t0 = time.time()
        built = build(step)
        rec = qa.review(built['frames'], built.get('meta'), a.every, render_contrast=a.contrast)
        report.append(dict(id=sid, template=step['template'], design=built['frames'], crossings=rec['crossings'], qa=rec))
        print(f"CHECK {sid} {step['template']}: {'PASS' if rec['passed'] else 'FAIL'} in {time.time() - t0:.0f}s"
              + ''.join(f'\n    {line}' for line in rec['problems']), flush=True)
    a.out.write_text(json.dumps(report, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
