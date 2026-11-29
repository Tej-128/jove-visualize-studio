"""Render helper queue: Studio submits a job, a helper on a GPU computer claims and renders it, Studio collects the
shots. Blender is replaced by a stand-in that writes frames."""
import json
import shutil
import time
import types
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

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
        {'step': 2, 'text': 'Seal and incubate.', 'template': 'seal_plate'}]})
    return P.assign_frames(plan, [(0.0, 2.0), (2.0, 3.0)])


def fake_blender(cmd, env=None, stdout=None, stderr=None):
    """Writes a few JPEG-named frames and a meta.json where the engine would."""
    out = Path(cmd[cmd.index('--out') + 1])
    for i in range(3):
        (out / f'f_{i + 1:04d}.jpg').write_bytes(b'jpeg')
    (out / 'meta.json').write_text(json.dumps({'frames': 3}), encoding='utf-8')
    return types.SimpleNamespace(returncode=0)


class Queue(unittest.TestCase):
    def test_submit_render_and_collect(self):
        plan = small_plan()
        with TemporaryDirectory() as tmp:
            tmp, store = Path(tmp), FolderStore()
            outputs = tmp / 'outputs'
            outputs.mkdir()
            folder_id = H.submit(store, str(outputs), 'job-abc-1', plan, 'final', tmp / 'work')
            job = Path(folder_id)
            request = json.loads((job / 'request.json').read_text(encoding='utf-8'))
            self.assertEqual(request['quality'], 'final')
            self.assertEqual(sorted(s for s, _ in request['shots']), ['01', '02'])
            with zipfile.ZipFile(job / 'code.zip') as z:
                sent = json.loads(z.read('plan.json'))
                self.assertIn('engine.py', z.namelist())
            self.assertNotIn('Add 100 uL', json.dumps(sent))                      # no script text leaves Studio

            self.assertEqual(H.pending(outputs / H.QUEUE), [job])
            results = H.render_job(job, 'blender', 'test-helper', log=lambda *a: None, run=fake_blender)
            self.assertEqual(sorted(r['id'] for r in results), ['01', '02'])
            self.assertEqual(H.pending(outputs / H.QUEUE), [])                     # done jobs are not taken again
            claim = json.loads((job / 'claim.json').read_text(encoding='utf-8'))
            self.assertEqual(claim['worker'], 'test-helper')

            seen = []
            got = H.wait(store, folder_id, plan, tmp / 'renders', log=seen.append, poll=0)
            self.assertTrue(all(r['code'] == 0 for r in got))
            for sid in ('01', '02'):
                self.assertEqual(len(list((tmp / 'renders' / f'step-{sid}').glob('f_*.jpg'))), 3)

    def test_a_helper_that_stopped_hands_the_job_to_the_next_one(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp) / H.QUEUE / 'job-x'
            job.mkdir(parents=True)
            for name in ('request.json', 'code.zip'):
                (job / name).write_text('{}', encoding='utf-8')
            (job / 'claim.json').write_text(json.dumps({'heartbeat': time.time()}), encoding='utf-8')
            self.assertEqual(H.pending(Path(tmp) / H.QUEUE), [])                   # someone is on it
            (job / 'claim.json').write_text(json.dumps({'heartbeat': time.time() - H.STALE - 5}), encoding='utf-8')
            self.assertEqual(H.pending(Path(tmp) / H.QUEUE), [job])                # silent too long: free again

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
