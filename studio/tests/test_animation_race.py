"""Racing GPU sources: Studio starts a video on Kaggle and on the render helpers at once, keeps the first that brings
back every shot and calls the others off. Kaggle, Drive and Blender are stand-ins."""
import json
import threading
import time
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from animation import helper as H
from animation import kaggle_backend as K
from animation.race import Cancelled, race
from tests.test_animation_helper import FakeBlender, FolderStore, small_plan


def frames_for(plan, renders, ok=None):
    results = []
    for s in plan['steps']:
        good = ok is None or s['id'] in ok
        d = Path(renders) / f"step-{s['id']}"
        d.mkdir(parents=True, exist_ok=True)
        if good:
            (d / 'f_0001.jpg').write_bytes(b'jpeg')
        results.append(dict(id=s['id'], code=0 if good else 1, frames=1 if good else 0, seconds=1.0))
    return results


class Racer:
    """A GPU source that finishes after `delay` seconds (or never), fails, or brings back only some shots."""

    def __init__(self, delay=0.0, error=None, ok=None):
        self.delay, self.error, self.ok, self.cancelled = delay, error, ok, False

    def __call__(self, plan, plan_path, renders, quality, log, stop):
        log('working')
        if self.error:
            raise self.error
        if self.delay is None or stop.wait(self.delay):
            while not stop.wait(0.01):
                pass
            self.cancelled = True
            raise Cancelled('called off')
        return frames_for(plan, renders, self.ok)


class Race(unittest.TestCase):
    def run_race(self, entrants):
        plan, lines = small_plan(), []
        with TemporaryDirectory() as tmp:
            renders = Path(tmp) / 'renders'
            results = race(entrants, plan, None, renders, 'final', lines.append, poll=0.01)
            frames = sorted(p.relative_to(renders).as_posix() for p in renders.glob('step-*/f_*'))
            saved = json.loads((renders / 'render-results.json').read_text(encoding='utf-8'))
        return results, frames, saved, lines

    def test_the_first_source_to_finish_wins_and_the_other_is_called_off(self):
        slow, fast = Racer(delay=None), Racer(delay=0.05)
        results, frames, saved, lines = self.run_race([('Kaggle', slow), ('Helpers', fast)])
        self.assertEqual(frames, ['step-01/f_0001.jpg', 'step-02/f_0001.jpg', 'step-03/f_0001.jpg'])
        self.assertEqual(saved, results)
        self.assertTrue(all(r['code'] == 0 for r in results))
        self.assertEqual(lines[-1], 'Helpers rendered the shots; Kaggle called off')
        for _ in range(100):                                 # the loser notices the stop on its next check
            if slow.cancelled:
                break
            time.sleep(0.01)
        self.assertTrue(slow.cancelled)
        self.assertTrue(any('Kaggle: working' in line and 'Helpers: working' in line for line in lines))

    def test_a_failing_source_does_not_stop_the_others(self):
        results, frames, _, lines = self.run_race([('Kaggle', Racer(error=RuntimeError('Kaggle sign-in failed'))),
                                                   ('Helpers', Racer(delay=0.05))])
        self.assertEqual(len(frames), 3)
        self.assertTrue(any('Kaggle: stopped (Kaggle sign-in failed)' in line for line in lines))
        self.assertEqual(lines[-1], 'Helpers rendered the shots')

    def test_when_every_source_fails_the_error_names_each_reason(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_race([('Kaggle', Racer(error=RuntimeError('no GPU'))), ('Helpers', Racer(error=TimeoutError('8 h')))])
        self.assertIn('Kaggle: no GPU', str(caught.exception))
        self.assertIn('Helpers: 8 h', str(caught.exception))

    def test_without_a_complete_render_the_one_with_most_good_shots_is_used(self):
        results, frames, _, _ = self.run_race([('Kaggle', Racer(ok={'01'})), ('Helpers', Racer(delay=0.05, ok={'01', '02'}))])
        self.assertEqual([r['code'] for r in results], [0, 0, 1])
        self.assertEqual(frames, ['step-01/f_0001.jpg', 'step-02/f_0001.jpg'])


class ForeverQueued:
    """Kaggle whose GPU queue never moves."""

    def __init__(self, plan):
        self.plan, self.config_values, self.deleted = plan, {'username': 'someone'}, []

    def kernels_list(self, **kwargs):
        return []

    def kernels_push(self, folder):
        self.ref = json.loads((Path(folder) / 'kernel-metadata.json').read_text(encoding='utf-8'))['id']
        return types.SimpleNamespace(error=None)

    def kernels_status(self, ref):
        return types.SimpleNamespace(status=types.SimpleNamespace(name='QUEUED'), failure_message='')

    def kernels_delete(self, ref, no_confirm=False):
        self.deleted.append(ref)


@mock.patch.object(H, 'SETTLE', 0.01)
class RealSources(unittest.TestCase):
    def test_a_called_off_kaggle_run_is_cancelled(self):
        client, stop = ForeverQueued(small_plan()), threading.Event()
        threading.Timer(0.1, stop.set).start()
        with TemporaryDirectory() as tmp, self.assertRaises(Cancelled):
            K.render_kaggle(client.plan, None, Path(tmp), 'final', lambda m: None, poll=0.01, client=client,
                            patience=3600, stop=stop)
        self.assertEqual(client.deleted, [client.ref])

    def test_a_called_off_helper_job_is_withdrawn_from_the_helpers(self):
        plan, stop = small_plan(), threading.Event()
        with TemporaryDirectory() as tmp:
            tmp, store = Path(tmp), FolderStore()
            (tmp / 'outputs').mkdir()
            folder_id = H.submit(store, str(tmp / 'outputs'), 'job-1', plan, 'final', tmp / 'work')
            self.assertEqual(len(H.free_shots(tmp / 'outputs' / H.QUEUE)), 3)
            stop.set()
            with self.assertRaises(Cancelled):
                H.wait(store, folder_id, plan, tmp / 'renders', log=lambda m: None, poll=0, stop=stop)
            self.assertTrue((Path(folder_id) / H.CANCELLED).exists())
            self.assertEqual(H.free_shots(tmp / 'outputs' / H.QUEUE), [])         # helpers leave it alone

    def test_helpers_beat_a_stuck_kaggle_queue(self):
        plan, blender = small_plan(), FakeBlender()
        with TemporaryDirectory() as tmp:
            tmp, store = Path(tmp), FolderStore()
            outputs = tmp / 'outputs'
            outputs.mkdir()
            client = ForeverQueued(plan)

            def on_kaggle(plan, plan_path, renders, quality, log, stop):
                return K.render_kaggle(plan, plan_path, renders, quality, log, poll=0.01, client=client,
                                       patience=3600, stop=stop)

            helpers = []

            def on_helpers(plan, plan_path, renders, quality, log, stop):
                folder_id = H.submit(store, str(outputs), 'job-race', plan, quality, tmp / 'work')
                helpers.append(threading.Thread(target=H.work, args=(outputs, 'blender', 'colab'), daemon=True,
                                                kwargs=dict(poll=0, once=True, log=lambda *a: None, run=blender)))
                helpers[0].start()                           # a Colab helper picks the job up
                return H.wait(store, folder_id, plan, renders, log, poll=0.01, stop=stop)

            lines = []
            results = race([('Kaggle', on_kaggle), ('Helpers', on_helpers)], plan, None, tmp / 'renders', 'final',
                           lines.append, poll=0.01)
            self.assertTrue(all(r['code'] == 0 and r['helper'] == 'colab' for r in results))
            for sid in ('01', '02', '03'):
                self.assertEqual(len(list((tmp / 'renders' / f'step-{sid}').glob('f_*.jpg'))), 3)
            self.assertEqual(lines[-1], 'Helpers rendered the shots; Kaggle called off')
            for _ in range(200):
                if client.deleted:
                    break
                time.sleep(0.01)
            self.assertEqual(client.deleted, [client.ref])                         # the queued Kaggle run is cancelled
            helpers[0].join(5)


if __name__ == '__main__':
    unittest.main()
