"""Render helper queue: Studio submits a job, helpers on any computers claim and render its shots (several helpers
share one job), Studio collects the shots. Blender is replaced by a stand-in that writes frames."""
import json
import shutil
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from animation import helper as H
from animation import plan as P


class FolderStore:
    """The Drive store's calls over a local folder (ids are paths), as the helper sees a synced or mounted drive."""

    def children(self, folder_id):
        return [dict(id=str(p), name=p.name, mimeType='application/vnd.google-apps.folder' if p.is_dir() else 'file')
                for p in Path(folder_id).iterdir()]

    def folder(self, parent_id, name):
        path = Path(parent_id) / name
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def upload(self, path, folder_id):
        shutil.copyfile(path, Path(folder_id) / Path(path).name)

    def download(self, file_id, dest):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file_id, dest)


def small_plan():
    plan, _ = P.validate({'title': 'Test', 'steps': [
        {'step': 1, 'text': 'Add 100 uL to each well.', 'template': 'fill_plate'},
        {'step': 2, 'text': 'Seal and incubate.', 'template': 'seal_plate'},
        {'step': 3, 'text': 'Wash.', 'template': 'wash_plate'}]})
    return P.assign_frames(plan, [(0.0, 2.0), (2.0, 3.0), (3.0, 4.0)])


class FakeBlender:
    """Writes a few frames and a meta.json where the engine would; counts the shots it rendered."""

    def __init__(self):
        self.shots, self.lock = [], threading.Lock()

    def __call__(self, cmd, env=None, stdout=None, stderr=None):
        out = Path(cmd[cmd.index('--out') + 1])
        with self.lock:
            self.shots.append(cmd[cmd.index('--step') + 1])
        for i in range(3):
            (out / f'f_{i + 1:04d}.jpg').write_bytes(b'jpeg')
        (out / 'meta.json').write_text(json.dumps({'frames': 3}), encoding='utf-8')
        return types.SimpleNamespace(returncode=0)


@mock.patch.object(H, 'SETTLE', 0.01)
class Queue(unittest.TestCase):
    def test_submit_render_and_collect(self):
        plan = small_plan()
        with TemporaryDirectory() as tmp:
            tmp, store, blender = Path(tmp), FolderStore(), FakeBlender()
            outputs = tmp / 'outputs'
            outputs.mkdir()
            folder_id = H.submit(store, str(outputs), 'job-abc-1', plan, 'final', tmp / 'work')
            job = Path(folder_id)
            request = json.loads((job / 'request.json').read_text(encoding='utf-8'))
            self.assertEqual(request['quality'], 'final')
            with zipfile.ZipFile(job / 'code.zip') as z:
                sent = json.loads(z.read('plan.json'))
                self.assertIn('engine.py', z.namelist())
            self.assertNotIn('Add 100 uL', json.dumps(sent))                      # no script text leaves Studio
            self.assertEqual(len(H.free_shots(outputs / H.QUEUE)), 3)

            H.work(outputs, 'blender', 'laptop', poll=0, once=True, log=lambda *a: None, run=blender)
            self.assertEqual(sorted(blender.shots), ['01', '02', '03'])
            self.assertEqual(H.free_shots(outputs / H.QUEUE), [])                  # done shots are not taken again

            got = H.wait(store, folder_id, plan, tmp / 'renders', log=lambda m: None, poll=0)
            self.assertEqual([r['id'] for r in got], ['01', '02', '03'])
            self.assertTrue(all(r['code'] == 0 and r['helper'] == 'laptop' for r in got))
            for sid in ('01', '02', '03'):
                self.assertEqual(len(list((tmp / 'renders' / f'step-{sid}').glob('f_*.jpg'))), 3)

    def test_two_helpers_share_one_job_and_render_each_shot_once(self):
        plan = small_plan()
        with TemporaryDirectory() as tmp:
            tmp, store, blender = Path(tmp), FolderStore(), FakeBlender()
            outputs = tmp / 'outputs'
            outputs.mkdir()
            H.submit(store, str(outputs), 'job-shared', plan, 'final', tmp / 'work')
            helpers = [threading.Thread(target=H.work, args=(outputs, 'blender', name),
                                        kwargs=dict(poll=0, once=True, log=lambda *a: None, run=blender))
                       for name in ('laptop', 'colab')]
            [t.start() for t in helpers]
            [t.join() for t in helpers]
            self.assertEqual(sorted(set(blender.shots)), ['01', '02', '03'])
            self.assertEqual(H.free_shots(outputs / H.QUEUE), [])

    def test_a_helper_that_stopped_hands_its_shot_to_the_next_one(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp) / H.QUEUE / 'job-x'
            job.mkdir(parents=True)
            (job / 'request.json').write_text(json.dumps({'shots': [['01', 10]]}), encoding='utf-8')
            (job / 'code.zip').write_bytes(b'zip')
            (job / 'claim-01.json').write_text(json.dumps({'heartbeat': time.time()}), encoding='utf-8')
            self.assertEqual(H.free_shots(Path(tmp) / H.QUEUE), [])                # someone is on it
            (job / 'claim-01.json').write_text(json.dumps({'heartbeat': time.time() - H.STALE - 5}), encoding='utf-8')
            self.assertEqual(H.free_shots(Path(tmp) / H.QUEUE), [(job, '01', 10)])  # silent too long: free again

    def test_a_gpu_helper_takes_over_a_shot_a_cpu_helper_is_slow_on(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp) / H.QUEUE / 'job-y'
            job.mkdir(parents=True)
            (job / 'request.json').write_text(json.dumps({'shots': [['01', 300], ['02', 100]]}), encoding='utf-8')
            (job / 'code.zip').write_bytes(b'zip')
            (job / 'claim-01.json').write_text(json.dumps({'heartbeat': time.time(), 'gpus': []}), encoding='utf-8')
            queue = Path(tmp) / H.QUEUE
            self.assertEqual(H.free_shots(queue), [(job, '02', 100)])                       # CPU helpers wait
            self.assertEqual(H.free_shots(queue, gpu=True), [(job, '02', 100), (job, '01', 300)])   # free ones first
            (job / 'claim-01.json').write_text(json.dumps({'heartbeat': time.time(), 'gpus': ['T4']}), encoding='utf-8')
            self.assertEqual(H.free_shots(queue, gpu=True), [(job, '02', 100)])             # never take a GPU's shot

    def test_waiting_says_what_to_do_when_no_helper_is_running(self):
        plan = small_plan()
        with TemporaryDirectory() as tmp:
            store, seen = FolderStore(), []
            folder = Path(tmp) / 'job'
            folder.mkdir()
            with self.assertRaises(TimeoutError):
                H.wait(store, str(folder), plan, Path(tmp) / 'r', log=seen.append, poll=0, timeout=0.05, nudge=0)
            self.assertTrue(any('Colab' in m for m in seen))


if __name__ == '__main__':
    unittest.main()
