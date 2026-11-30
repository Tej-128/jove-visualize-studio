"""Scene library: what makes two shots the same scene, choosing and retiming clips, storing them, and a job that
reuses library clips and renders only the rest."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from animation import job as J
from animation import library as L
from animation import plan as P


def plate_plan():
    plan, _ = P.validate({'title': 'Test', 'steps': [
        {'step': 1, 'text': 'Add 100 uL.', 'template': 'fill_plate', 'look': 'studio',
         'params': {'volume_ul': 100, 'color': 'purple'}},
        {'step': 2, 'text': 'Seal.', 'template': 'seal_plate', 'look': 'lab'},
        {'step': 3, 'text': 'Wash.', 'template': 'wash_plate', 'look': 'studio', 'params': {'cycles': 3}}]})
    return P.assign_frames(plan, [(0.0, 3.0), (3.0, 5.0), (5.0, 9.0)])


def fake_render(shot, folder, frames=None, color=(40, 80, 160)):
    """A rendered shot: numbered frames plus a meta.json with one per-frame list and a phase."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = frames or shot['frames']
    for i in range(n):
        Image.new('RGB', (64, 36), (color[0], color[1], (color[2] + i) % 256)).save(folder / f'f_{i + 1:04d}.png')
    (folder / 'meta.json').write_text(json.dumps({'frames': n, 'scale': 1.0, 'anchor_xy': [[[i, i]] for i in range(n)],
                                                  'phases': [{'tap': [10, 20]}], 'volume_ul': 100}), encoding='utf-8')
    return folder


class Signature(unittest.TestCase):
    def test_overlay_only_values_do_not_make_a_new_scene_but_visible_ones_do(self):
        fill = plate_plan()['steps'][0]
        other_volume_label = dict(fill, params=dict(fill['params'], volume_ul=101))     # same fill level after rounding
        self.assertEqual(L.sig_hash(fill), L.sig_hash(other_volume_label))
        self.assertNotEqual(L.sig_hash(fill), L.sig_hash(dict(fill, params=dict(fill['params'], color='green'))))
        self.assertNotEqual(L.sig_hash(fill), L.sig_hash(dict(fill, state=dict(fill['state'], plate_cols=12))))
        self.assertEqual(L.sig_hash(fill), L.sig_hash(dict(fill, look='lab')))          # the look is chosen separately
        name = L.clip_name(fill, 'final', 90)
        rec = L.parse(name)
        self.assertEqual((rec['template'], rec['look'], rec['quality'], rec['frames']), ('fill_plate', 'studio', 'final', 90))


class Choosing(unittest.TestCase):
    def records(self, shot, *variants):
        return [L.parse(L.clip_name(dict(shot, look=look), quality, frames)) for look, quality, frames in variants]

    def test_exact_look_first_then_the_same_scene_in_another_look_never_lower_quality(self):
        shot = plate_plan()['steps'][0]
        recs = self.records(shot, ('lab', 'final', shot['frames']), ('studio', 'final', 400), ('studio', 'draft', shot['frames']))
        best, match = L.choose(shot, recs, 'final')
        self.assertEqual((best['look'], best['quality'], match), ('studio', 'final', 'exact'))
        best, match = L.choose(shot, recs[:1], 'final')
        self.assertEqual(match, 'same scene, lab look')
        self.assertEqual(L.choose(shot, recs[2:], 'final'), (None, 'not in the library'))
        other = dict(shot, params=dict(shot['params'], color='green'))
        self.assertIsNone(L.choose(other, recs, 'final')[0])                       # never another colour

    def test_a_close_scene_with_the_same_colours_is_used_and_reported_as_approximate(self):
        shot = plate_plan()['steps'][2]                                            # wash, 3 cycles
        recs = self.records(dict(shot, params=dict(shot['params'], cycles=4)), ('studio', 'final', shot['frames']))
        best, match = L.choose(shot, recs, 'final')
        self.assertTrue(match.startswith('approximate'))
        self.assertIsNone(L.choose(shot, recs, 'final', approximate=False)[0])
        empty = dict(shot, state=dict(shot['state'], plate_cols=0, plate_color='purple'))
        cleared = dict(shot, state=dict(shot['state'], plate_cols=0, plate_color='green'))
        self.assertEqual(L.sig_hash(empty), L.sig_hash(cleared))                 # an empty plate is an empty plate

    def test_the_length_closest_to_the_narration_wins_and_unused_clips_are_preferred(self):
        shot = plate_plan()['steps'][0]
        recs = self.records(shot, ('studio', 'final', shot['frames'] * 3), ('studio', 'final', shot['frames'] + 2))
        best, _ = L.choose(shot, recs, 'final')
        self.assertEqual(best['frames'], shot['frames'] + 2)
        best, _ = L.choose(shot, recs, 'final', used={recs[1]['name']})
        self.assertEqual(best['frames'], shot['frames'] * 3)


class Retiming(unittest.TestCase):
    def test_frame_map_speeds_up_slows_down_and_holds_the_last_frame(self):
        mapping, play = L.frame_map(100, 50)                 # twice as fast: every other frame
        self.assertEqual((len(mapping), play, mapping[:3], mapping[-1]), (50, 50, [0, 2, 4], 98))
        mapping, play = L.frame_map(100, 140)                # 1.4x slower: plays through
        self.assertEqual((len(mapping), play, mapping[-1]), (140, 140, 99))
        mapping, play = L.frame_map(100, 300)                # too slow: 1.6x, then hold
        self.assertEqual((len(mapping), play), (300, 160))
        self.assertTrue(all(i == 99 for i in mapping[160:]))
        self.assertEqual(mapping, sorted(mapping))

    def test_meta_follows_the_frames(self):
        meta = {'frames': 100, 'scale': 1.0, 'anchor_xy': list(range(100)), 'phases': [{'tap': [10, 50], 'n': 2}],
                'volume_ul': 100}
        mapping, play = L.frame_map(100, 50)
        out = L.retime_meta(meta, 100, 50, mapping, play)
        self.assertEqual(len(out['anchor_xy']), 50)
        self.assertEqual(out['anchor_xy'][:3], [0, 2, 4])
        self.assertEqual(out['phases'], [{'tap': [5, 25], 'n': 2}])
        self.assertEqual((out['scale'], out['frames'], out['volume_ul']), (0.5, 50, 100))

    def test_place_writes_exactly_the_shot_frames(self):
        shot = plate_plan()['steps'][2]
        with TemporaryDirectory() as tmp:
            clip = fake_render(shot, Path(tmp) / 'clip', frames=40)
            info = L.place(clip, shot, Path(tmp) / 'renders' / 'step-03')
            dest = Path(tmp) / 'renders' / 'step-03'
            self.assertEqual(len(list(dest.glob('f_*.png'))), shot['frames'])
            meta = json.loads((dest / 'meta.json').read_text(encoding='utf-8'))
            self.assertEqual((meta['frames'], meta['id'], len(meta['anchor_xy'])), (shot['frames'], '03', shot['frames']))
            self.assertEqual(info['clip_frames'], 40)
            self.assertGreater(info['held'], 0)                # a 40-frame clip under a 4 s step is held at the end


class Storage(unittest.TestCase):
    def test_pack_and_fetch_round_trip_without_script_text(self):
        shot = plate_plan()['steps'][0]
        with TemporaryDirectory() as tmp:
            lib = L.FolderLibrary(Path(tmp) / 'lib')
            lib.put(L.pack(shot, fake_render(shot, Path(tmp) / 'r'), 'final', Path(tmp) / 'out'))
            (rec,) = lib.records()
            self.assertEqual((rec['template'], rec['frames']), ('fill_plate', shot['frames']))
            clip = lib.fetch(rec, Path(tmp) / 'got')
            self.assertEqual(len(list(clip.glob('f_*.jpg'))), shot['frames'])
            info = json.loads((clip / 'clip.json').read_text(encoding='utf-8'))
            self.assertNotIn('Add 100 uL', json.dumps(info))
            self.assertEqual(info['quality'], 'final')


class SameScript(unittest.TestCase):
    def test_clips_of_one_script_are_placed_without_mixing_their_frames(self):
        plan = plate_plan()
        colours = {'01': (200, 20, 20), '02': (20, 200, 20), '03': (20, 20, 200)}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lib = L.FolderLibrary(tmp / 'lib')
            for s in plan['steps']:                                    # every clip carries the same script key
                lib.put(L.pack(s, fake_render(s, tmp / f"r{s['id']}", color=colours[s['id']]), 'final', tmp / 'z',
                               uid='abcd1234'))
            placed = L.fill(lib, plan, tmp / 'renders', 'final', log=lambda m: None, key='abcd1234')
            self.assertEqual(sorted(placed), ['01', '02', '03'])
            for s in plan['steps']:
                frames = sorted((tmp / 'renders' / f"step-{s['id']}").glob('f_*.jpg'))
                self.assertEqual(len(frames), s['frames'])
                for f in (frames[0], frames[len(frames) // 2], frames[-1]):
                    r, g, _ = Image.open(f).convert('RGB').getpixel((5, 5))
                    want = colours[s['id']]
                    self.assertLess(abs(r - want[0]) + abs(g - want[1]), 60, (s['id'], f.name, (r, g)))


class JobWithLibrary(unittest.TestCase):
    def test_library_shots_are_reused_only_the_rest_rendered_and_then_added(self):
        plan = plate_plan()
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lib = L.FolderLibrary(tmp / 'lib')
            fill, seal, wash = plan['steps']
            lib.put(L.pack(fill, fake_render(fill, tmp / 'r1'), 'final', tmp / 'z'))
            lib.put(L.pack(seal, fake_render(seal, tmp / 'r2', frames=seal['frames'] + 15), 'final', tmp / 'z'))
            rendered = []

            def renderer(todo, plan_path, renders, quality, log):
                for s in todo['steps']:
                    rendered.append(s['id'])
                    fake_render(s, Path(renders) / f"step-{s['id']}", color=(200, 60, 60))
                return [dict(id=s['id'], code=0, frames=s['frames'], seconds=1) for s in todo['steps']]

            wavs = []
            for i, seconds in enumerate((3.0, 2.0, 4.0)):
                path = tmp / f'n{i}.wav'
                import wave
                with wave.open(str(path), 'wb') as w:
                    w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                    w.writeframes(b'\x00\x10' * int(16000 * seconds))
                wavs.append(path)
            raw = {'title': 'Test', 'steps': [dict(s, frames=None) for s in plan['steps']]}
            report = J.build([(1, 'Add 100 uL.'), (2, 'Seal.'), (3, 'Wash.')], tmp / 'job', 'Test', narration_files=wavs,
                             plan_raw=raw, renderer=renderer, library=lib, preset='ultrafast')
            self.assertEqual(rendered, ['03'])                             # only the wash was missing
            self.assertEqual(report['library']['used'], 2)
            self.assertEqual(report['library']['rendered'], 1)
            self.assertEqual(report['issues'], [])
            self.assertTrue(Path(report['outputs']['video']).exists())
            names = [r['template'] for r in lib.records()]
            self.assertEqual(sorted(names), ['fill_plate', 'seal_plate', 'wash_plate'])  # the new render was kept


if __name__ == '__main__':
    unittest.main()
