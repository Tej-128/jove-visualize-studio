"""Render one video on several GPU sources at once and keep the first that brings back every shot.

Free GPUs come and go: Kaggle's queue can stall for hours, a Colab session or a laptop helper may or may not be running.
Studio starts the render on all of them together; whichever finishes first is used and the others are called off, so a
video never waits on one provider."""
import json
import queue
import shutil
import threading
from pathlib import Path


class Cancelled(Exception):
    """Raised inside a renderer that was called off because another GPU source finished first."""


def complete(results, plan):
    good = {r.get('id') for r in results or [] if r.get('code') == 0}
    return all(s['id'] in good for s in plan['steps'])


def race(entrants, plan, plan_path, renders, quality, log=print, poll=2.0):
    """entrants: [(label, render)] with render(plan, plan_path, renders, quality, log, stop). Each renders every shot
    into its own folder and raises Cancelled soon after `stop` is set. The first to bring back every shot wins and the
    others are stopped; its frames move to renders/step-<id>. If none brings back every shot, the one with the most
    good shots is used. Progress from all of them is merged into one line for `log` (called from this thread only)."""
    renders = Path(renders)
    renders.mkdir(parents=True, exist_ok=True)
    stop, messages, finished = threading.Event(), queue.Queue(), {}
    notes = {label: 'starting' for label, _ in entrants}

    def run(i, label, render):
        try:
            finished[label] = (i, render(plan, plan_path, renders / f'race-{i}', quality,
                                         lambda m, label=label: messages.put((label, m)), stop), None)
        except Cancelled:
            finished[label] = (i, None, None)
        except Exception as problem:                        # this source failed; the others carry on
            finished[label] = (i, None, problem)
        messages.put((label, None))

    for i, (label, render) in enumerate(entrants):
        threading.Thread(target=run, args=(i, label, render), daemon=True, name=f'render-{label}').start()
    winner, last = None, ''
    while True:
        try:
            label, message = messages.get(timeout=poll)
        except queue.Empty:
            label, message = None, None
        if label is not None:
            if message is None:
                problem = finished[label][2]
                if problem is not None:
                    message = f'stopped ({str(problem)[:200]})'
                elif not complete(finished[label][1], plan):
                    message = 'finished with missing shots'
                else:
                    message = 'finished'
            notes[label] = message
            line = ' | '.join(f'{name}: {note}' for name, note in notes.items())
            if line != last:
                log(line)
                last = line
        done = dict(finished)
        winner = next((name for name, (_, results, _) in done.items() if results and complete(results, plan)), None)
        if winner or len(done) == len(entrants):
            break
    running = [name for name, _ in entrants if name not in finished]
    stop.set()
    if winner is None:
        tried = [(name, results) for name, (_, results, _) in finished.items() if results]
        if not tried:
            raise RuntimeError('No GPU source rendered this video. ' +
                               '; '.join(f'{name}: {finished[name][2]}' for name in finished))
        winner = max(tried, key=lambda x: sum(r.get('code') == 0 for r in x[1]))[0]
    i, results, _ = finished[winner]
    source = renders / f'race-{i}'
    for s in plan['steps']:
        got, dest = source / f"step-{s['id']}", renders / f"step-{s['id']}"
        if got.exists():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(got), str(dest))
    (renders / 'render-results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    log(f'{winner} rendered the shots' + (f'; {", ".join(running)} called off' if running else ''))
    return results
