"""Head of Animation review: automatic-check problems are blockers, the AI's notes are kept with their severity, a video
passes only with no blockers and no majors, team feedback is saved and read back, and cleanup never removes outputs."""
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from animation import review as RV
from animation import studio_job as S


def shot(folder, qa=None, frames=6):
    folder.mkdir(parents=True)
    for i in range(frames):
        Image.new('RGB', (64, 36), (90, 90 + i, 120)).save(folder / f'f_{i + 1:04d}.jpg')
    (folder / 'meta.json').write_text(json.dumps({'frames': frames, 'qa': qa or {'problems': [], 'warnings': []}}))


class Gateway:
    """Stands in for the vision model: notes per shot id, and records what it was shown."""
    def __init__(self, notes):
        self.notes, self.seen = notes, []

    def ask(self, instructions, payload, images, schema):
        self.seen.append((payload['shot'], len(images), 'Team feedback' in instructions))
        return {'verdict': 'PASS', 'notes': self.notes.get(payload['shot'], [])}


PLAN = {'steps': [{'id': '01', 'step': 1, 'title': 'Spot worms', 'text': 'Spot the worms.', 'template': 'spot_plate'},
                  {'id': '02', 'step': 2, 'title': 'Count', 'text': 'Count the worms.', 'template': 'count_worms'}]}


class Verdict(unittest.TestCase):
    def test_minor_notes_pass_and_every_shot_is_looked_at(self):
        with TemporaryDirectory() as tmp:
            shot(Path(tmp) / 'step-01')
            shot(Path(tmp) / 'step-02')
            gw = Gateway({'02': [{'severity': 'MINOR', 'area': 'Look', 'note': 'a little dark', 'fix': 'lift the fill'}]})
            result = RV.review_video(PLAN, tmp, gw, feedback='- keep plates visible', log=lambda m: None)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(result['counts'], {'BLOCKER': 0, 'MAJOR': 0, 'MINOR': 1})
        self.assertEqual(sorted(gw.seen), [('01', 1, True), ('02', 1, True)])

    def test_check_problems_and_major_notes_fail_and_missing_frames_block(self):
        with TemporaryDirectory() as tmp:
            shot(Path(tmp) / 'step-01', qa={'problems': ['handR_glove through plate (200 faces, frames 1-60)']})
            gw = Gateway({'01': [{'severity': 'MAJOR', 'area': 'Clarity', 'note': 'action unclear', 'fix': 'show it'}]})
            result = RV.review_video(PLAN, tmp, gw, log=lambda m: None)           # step-02 has no frames at all
        first, second = result['shots']
        self.assertEqual((result['verdict'], first['verdict'], second['verdict']), ('FAIL', 'FAIL', 'FAIL'))
        self.assertEqual([n['severity'] for n in first['notes']], ['BLOCKER', 'MAJOR'])
        self.assertIn('no rendered frames', second['notes'][0]['note'])
        text = RV.markdown(result)
        self.assertIn('**Verdict: FAIL**', text)
        self.assertIn('200 faces', text)

    def test_a_failed_ai_call_is_reported_never_passed(self):
        class Broken:
            def ask(self, *a):
                raise TimeoutError('slow')
        with TemporaryDirectory() as tmp:
            shot(Path(tmp) / 'step-01')
            shot(Path(tmp) / 'step-02')
            result = RV.review_video(PLAN, tmp, Broken(), log=lambda m: None)
        self.assertEqual(result['verdict'], 'FAIL')
        self.assertTrue(all('failed' in sh['notes'][0]['note'] for sh in result['shots']))


class Feedback(unittest.TestCase):
    def test_comments_are_appended_and_read_back(self):
        class Store:
            def __init__(self):
                self.files = {}

            def children(self, folder_id):
                return [{'id': n, 'name': n} for n in self.files]

            def download(self, file_id, dest):
                Path(dest).write_bytes(self.files[file_id])

            def upload(self, path, folder_id):
                self.files[Path(path).name] = Path(path).read_bytes()
        store = Store()
        with TemporaryDirectory() as tmp:
            RV.add_feedback(store, 'out', tmp, 'ELISA', 'white plate on a white shelf', today=date(2026, 11, 30))
            RV.add_feedback(store, 'out', tmp, 'C. elegans', 'hand\nthrough the lid', today=date(2026, 12, 1))
            text = RV.read_feedback(store, 'out', tmp)
            with self.assertRaises(ValueError):
                RV.add_feedback(store, 'out', tmp, 'x', '   ')
        self.assertEqual(text.splitlines()[-2:], ['- 2026-11-30, ELISA: white plate on a white shelf',
                                                  '- 2026-12-01, C. elegans: hand through the lid'])


class Cleanup(unittest.TestCase):
    def test_intermediates_go_and_outputs_stay(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / 'animation'
            for d in (out / 'renders' / 'step-01', out / 'package' / 'shots', folder / 'helper-job'):
                d.mkdir(parents=True)
                (d / 'x.bin').write_bytes(b'0' * 10)
            for name in ('preview.mp4', 'editable-package.zip', 'report.json', 'review.md', 'review.json'):
                (folder / name).write_text('keep')
            (out / 'plan.json').write_text('{}')
            S.clear_intermediates(out, folder)
            self.assertFalse(any((out / d).exists() for d in ('renders', 'package')))
            self.assertFalse((folder / 'helper-job').exists())
            for name in ('preview.mp4', 'editable-package.zip', 'report.json', 'review.md', 'review.json'):
                self.assertTrue((folder / name).exists(), name)
            self.assertTrue((out / 'plan.json').exists())


if __name__ == '__main__':
    unittest.main()
