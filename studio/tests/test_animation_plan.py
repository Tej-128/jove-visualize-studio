"""3D animation plans: catalogue, validation, continuity, narration clock, planner contract and overlay drawing.
No provider calls and no Blender: the engine side is covered by the Blender smoke run in the job."""
import json
import math
import re
import struct
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from animation import assemble as A
from animation import narration
from animation import plan as P
from animation import planner

ENGINE = Path(__file__).resolve().parents[1] / 'animation' / 'blender'


def tone_wav(path, pattern, rate=44100):
    """pattern: [(seconds, loud)] -> a mono 16-bit WAV of tone and silence blocks."""
    frames = bytearray()
    for seconds, loud in pattern:
        for i in range(int(seconds * rate)):
            v = int(9000 * math.sin(2 * math.pi * 440 * i / rate)) if loud else 0
            frames += struct.pack('<h', v)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


class Catalogue(unittest.TestCase):
    def test_design_lengths_match_the_engine(self):
        src = (ENGINE / 'fly_assay.py').read_text(encoding='utf-8')
        design = eval(re.search(r'DESIGN = (dict\(.*?\))\n', src, re.S).group(1))
        for name, frames in design.items():
            self.assertEqual(P.CATALOGUE[name]['design_frames'], frames, name)
        engine = ''.join((ENGINE / name).read_text(encoding='utf-8')
                         for name in ('fly_assay.py', 'plate_assay.py', 'worm_assay.py', 'tube_chem.py', 'general.py'))
        for name in P.CATALOGUE:
            self.assertIn(f'{name}=', engine, f'{name} has no engine template')

    def test_prompt_lists_every_template_and_parameter(self):
        text = P.catalogue_for_prompt()
        for name, t in P.CATALOGUE.items():
            self.assertIn(name, text)
            for param in t['params']:
                self.assertIn(param, text)


class Validation(unittest.TestCase):
    def test_unknown_template_becomes_labelled_fallback(self):
        plan, issues = P.validate({'steps': [{'step': 1, 'text': 'Centrifuge the lysate at 12,000 x g.', 'template': 'spin'}]})
        self.assertEqual(plan['steps'][0]['template'], 'show')
        self.assertTrue(any('fallback' in i['issue'] for i in issues))

    def test_parameters_are_coerced_clamped_and_defaulted(self):
        plan, _ = P.validate({'steps': [
            {'text': 'Sort flies.', 'template': 'sort_specimens', 'params': {'groups': '7', 'per_group': 'twenty', 'labels': 'Wild type; Mutant'}},
            {'text': 'Mark the tube.', 'template': 'mark_container', 'params': {'mark_cm': 'nan'}}]})
        a, b = plan['steps']
        self.assertEqual(a['params']['groups'], 3)
        self.assertEqual(a['params']['per_group'], 20)
        self.assertEqual(a['params']['labels'], ['Wild type', 'Mutant'])
        self.assertEqual(b['params']['mark_cm'], 8.0)

    def test_no_three_identical_looks_in_a_row(self):
        plan, _ = P.validate({'steps': [{'text': f'Step {i}', 'template': 'climb', 'look': 'studio'} for i in range(5)]})
        looks = [s['look'] for s in plan['steps']]
        for i in range(2, len(looks)):
            self.assertFalse(looks[i] == looks[i - 1] == looks[i - 2], looks)
        self.assertEqual(looks[:2], ['studio', 'studio'])          # a continuous action may keep its look

    def test_titles_and_default_overlays(self):
        plan, _ = P.validate({'steps': [{'text': 'To begin, gently tap the tube on the bench, then wait.', 'template': 'tap_down'},
                                        {'text': 'Record climbing.', 'template': 'record_climb', 'title': 'Record climbing'}]})
        self.assertEqual(plan['steps'][0]['title'], 'Gently tap the tube on the bench')
        self.assertEqual(plan['steps'][1]['overlays'], [{'kind': 'counter_graph'}])

    def test_overlays_outside_the_template_are_dropped(self):
        plan, _ = P.validate({'steps': [{'text': 'x', 'template': 'climb', 'overlays': [{'kind': 'score_counts'}, {'kind': 'note', 'text': 'Wait 10 s'}]}]})
        self.assertEqual(plan['steps'][0]['overlays'], [{'kind': 'note', 'text': 'Wait 10 s'}])

    def test_continuity_carries_counts_heights_and_trials(self):
        plan, _ = P.validate({'steps': [
            {'text': 'a', 'template': 'sort_specimens', 'params': {'per_group': 15}},
            {'text': 'b', 'template': 'mark_container', 'params': {'mark_cm': 6}},
            {'text': 'c', 'template': 'tap_down', 'params': {'taps': 2}},
            {'text': 'd', 'template': 'countercurrent_transfer'},
            {'text': 'e', 'template': 'repeat_trials', 'params': {'trials': 5}}]})
        first, _, third, fourth, _ = plan['steps']
        self.assertEqual(first['state']['mark_cm'], 6)              # a protocol-wide fact applies from the start
        self.assertEqual(third['state']['count'], 15)
        self.assertEqual(third['state']['taps'], 3)                 # state is what the shot starts from ...
        self.assertEqual(fourth['state']['taps'], 2)                # ... so the taps carry into the next shot
        self.assertEqual(fourth['state']['trials'], 5)

    def test_plate_contents_carry_between_shots(self):
        plan, _ = P.validate({'steps': [
            {'text': 'Add 100 uL antigen.', 'template': 'fill_plate', 'params': {'volume_ul': 100, 'color': 'purple'}},
            {'text': 'Seal and incubate.', 'shots': [{'template': 'seal_plate'}, {'template': 'incubate', 'params': {'place': 'fridge'}}]},
            {'text': 'Discard.', 'template': 'discard_liquid'},
            {'text': 'Block.', 'template': 'fill_plate', 'params': {'volume_ul': 360, 'color': 'green'}}]})
        fill, seal, incubate, discard, block = plan['steps']
        self.assertEqual((fill['state']['plate_cols'], fill['params']['fill']), (0, round(100 / 360, 3)))
        self.assertEqual((seal['state']['plate_color'], seal['state']['plate_cols']), ('purple', 12))
        self.assertTrue(incubate['state']['sealed'])
        self.assertEqual(discard['state']['plate_cols'], 12)
        self.assertEqual((block['state']['plate_cols'], block['state']['sealed']), (0, False))

    def test_worm_plates_carry_marks_square_and_worms_between_shots(self):
        plan, issues = P.validate({'steps': [
            {'text': 'Wash the worms off the plate.', 'template': 'wash_off_plate'},
            {'text': 'Put the worms on the plate.', 'template': 'spot_plate', 'params': {'points': ['S'], 'content': 'worms'}},
            {'text': 'Seal and flip.', 'template': 'seal_and_flip'},
            {'text': 'Mark the assay plate.', 'template': 'mark_plate'},
            {'text': 'Add azide at IA and T.', 'template': 'spot_plate', 'params': {'points': ['IA', 'T'], 'content': 'liquid'}},
            {'text': 'Collect worms from the conditioning plate.', 'template': 'wash_off_plate'},
            {'text': 'Worms to S.', 'template': 'spot_plate', 'params': {'points': ['S'], 'content': 'worms'}},
            {'text': 'Square at IA.', 'template': 'place_square'},
            {'text': 'Count the worms.', 'template': 'count_worms'}]})
        st = [s['state'] for s in plan['steps']]
        self.assertEqual([s['template'] for s in plan['steps']][3], 'mark_plate')
        self.assertEqual(st[2]['worms_at'], 'S')                          # worms put down at S stay there
        self.assertEqual((st[4]['dish_marked'], st[4]['worms_at']), (True, 'none'))   # a fresh, marked assay plate
        self.assertEqual((st[6]['dish_marked'], st[6]['worms_at']), (True, 'none'))   # still clean when worms arrive
        self.assertEqual((st[7]['worms_at'], st[7]['dish_marked']), ('S', True))
        self.assertTrue(st[8]['dish_square'])
        self.assertEqual({P.CATALOGUE[s['template']]['family'] for s in plan['steps']}, {'worm_assay'})
        self.assertEqual(plan['steps'][4]['overlays'], [{'kind': 'value_label'}, {'kind': 'point_labels'}])

    def test_two_action_steps_get_two_shots_sharing_the_narration(self):
        plan, _ = P.validate({'steps': [
            {'step': 1, 'text': 'Fill.', 'template': 'fill_plate'},
            {'step': 2, 'text': 'Cover the wells with film, then keep the plate cold overnight.', 'title': 'Seal and incubate',
             'shots': [{'template': 'seal_plate', 'share': 0.3}, {'template': 'incubate', 'share': 0.7},
                       {'template': 'climb'}]}]})
        ids = [s['id'] for s in plan['steps']]
        self.assertEqual(ids, ['01', '02a', '02b'])                 # at most two shots per step
        self.assertEqual(plan['steps'][1]['title'], plan['steps'][2]['title'])
        P.assign_frames(plan, [(0.0, 4.0), (4.0, 14.0)])
        a, b, c = plan['steps']
        self.assertEqual(b['start'], 120)
        self.assertEqual(c['start'], 120 + 90)                       # 30 % of the 10 s step
        self.assertEqual(c['end'], 420 + P.END_HOLD)
        self.assertEqual((b['left'], b['right'], c['left'], c['right']), (P.HANDLE, P.HANDLE, P.HANDLE, 0))

    def test_no_steps_is_an_error(self):
        with self.assertRaises(ValueError):
            P.validate({'steps': []})

    def test_liquids_the_viewer_follows_are_always_visible(self):
        # what the AI planner returned on its first real run: a colourless coating solution, wells that looked empty
        raw = {'steps': [
            {'step': 1, 'template': 'prepare_solution', 'params': {'stock_color': 'clear', 'buffer_color': 'clear'}},
            {'step': 2, 'template': 'fill_plate', 'params': {'volume_ul': 100, 'color': 'clear'}},
            {'step': 3, 'template': 'discard_liquid'},
            {'step': 4, 'template': 'fill_plate', 'params': {'volume_ul': 360, 'color': 'blue'}},
            {'step': 5, 'template': 'fill_plate', 'params': {'volume_ul': 50, 'color': 'white'}}]}
        plan, _ = P.validate(raw)
        prep, coat, discard, block, extra = plan['steps']
        self.assertEqual(prep['params']['stock_color'], 'purple')    # a visible colour no other reagent uses
        self.assertEqual(prep['params']['buffer_color'], 'clear')    # a plain buffer may stay clear
        self.assertEqual(coat['params']['color'], 'purple')          # the plate gets the solution just prepared
        self.assertEqual(discard['state']['plate_color'], 'purple')
        self.assertEqual(block['params']['color'], 'blue')           # deliberate visible choices are kept
        self.assertEqual(extra['params']['color'], 'green')          # white vanishes in a white plate
        again, _ = P.validate(plan)                                  # stable when validated twice
        self.assertEqual([s['params'] for s in again['steps']], [s['params'] for s in plan['steps']])

    def test_the_planner_is_told_to_use_visible_colours_in_a_fixed_order(self):
        self.assertIn('clearly visible colour', planner.INSTRUCTIONS)
        self.assertIn('same reagent', planner.INSTRUCTIONS)
        order = ', '.join(P.VISIBLE)                                 # the same order as the safety net uses
        self.assertIn(order, ' '.join(planner.INSTRUCTIONS.split()))


class Timing(unittest.TestCase):
    def test_frames_handles_and_end_hold(self):
        plan, _ = P.validate({'steps': [{'text': 'a', 'template': 'climb'}, {'text': 'b', 'template': 'climb'},
                                        {'text': 'c', 'template': 'count_score'}]})
        P.assign_frames(plan, [(0.2, 5.0), (5.0, 9.0), (9.0, 15.0)])
        a, b, c = plan['steps']
        self.assertEqual((a['start'], a['left'], a['right']), (0, 0, P.HANDLE))
        self.assertEqual((b['left'], b['right']), (P.HANDLE, P.HANDLE))
        self.assertEqual(c['hold'], P.END_HOLD)
        self.assertEqual(c['end'], round(15.0 * P.FPS) + P.END_HOLD)
        self.assertEqual(plan['narration_frames'], 450)
        self.assertEqual(a['frames'], 150 + P.HANDLE)
        self.assertEqual(c['frames'], 180 + P.HANDLE)
        self.assertEqual(P.time_scale('climb', 320), (1.6, 160))
        self.assertEqual(P.time_scale('show', 99), (1.0, 99))


class Narration(unittest.TestCase):
    def test_join_steps_and_split_by_pauses_agree(self):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        with TemporaryDirectory() as tmp:
            parts = []
            for i, seconds in enumerate((1.2, 0.8, 1.5)):
                parts.append(Path(tmp) / f'{i}.wav')
                tone_wav(parts[-1], [(seconds, True)])
            spans, total = narration.join_steps(ff, parts, Path(tmp) / 'all.wav')
            self.assertAlmostEqual(total, 0.35 + 1.2 + 0.5 + 0.8 + 0.5 + 1.5 + 0.3, places=2)
            self.assertEqual(spans[0][0], 0.0)
            self.assertAlmostEqual(spans[-1][1], total, places=3)
            for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
                self.assertAlmostEqual(a1, b0, places=6)
            split, total2 = narration.split_by_pauses(ff, Path(tmp) / 'all.wav', 3)
            self.assertAlmostEqual(total2, total, places=1)
            for (s0, s1), (t0, t1) in zip(spans, split):
                self.assertLess(abs(s1 - t1), 0.1)


class FakeGateway:
    def __init__(self, answer):
        self.answer, self.seen = answer, None

    def ask(self, instructions, payload, images=(), schema=None):
        self.seen = dict(instructions=instructions, payload=payload, images=list(images), schema=schema)
        return self.answer


class Planner(unittest.TestCase):
    def test_schema_is_strict_and_uses_the_catalogue(self):
        s = planner.schema()
        item = s['properties']['steps']['items']
        shot = item['properties']['shots']['items']
        for obj in (item, shot, shot['properties']['overlays']['items'], shot['properties']['params']['items']):
            self.assertEqual(set(obj['required']), set(obj['properties']))      # strict structured output
            self.assertFalse(obj['additionalProperties'])
        self.assertEqual(sorted(shot['properties']['template']['enum']), sorted(P.CATALOGUE))
        self.assertIn('sort_specimens', planner.INSTRUCTIONS)

    def test_answers_map_to_a_valid_plan_and_gaps_fall_back(self):
        answer = {'steps': [{'step': 1, 'title': 'Sort the flies', 'reason': 'sorting on a pad', 'shots': [
            {'template': 'sort_specimens', 'look': 'lab', 'share': 1.0,
             'params': [{'name': 'per_group', 'value': '15'}, {'name': 'labels', 'value': 'WT, Mutant'}],
             'overlays': [{'kind': 'group_labels', 'text': '', 'sub': ''}]}]}]}
        gw = FakeGateway(answer)
        raw, reasons = planner.plan_script([(1, 'Sort flies into groups of 15.', 4.0), (2, 'Spin the tubes.', 3.0)], gw,
                                           'Test protocol', {1: [{'time': 3.0, 'data': 'data:image/jpeg;base64,AA=='}]})
        plan, issues = P.validate(raw)
        self.assertEqual(plan['steps'][0]['params']['per_group'], 15)
        self.assertEqual(plan['steps'][0]['params']['labels'], ['WT', 'Mutant'])
        self.assertEqual(plan['steps'][1]['template'], 'show')
        self.assertEqual(reasons[1], 'sorting on a pad')
        self.assertEqual(gw.seen['images'][0]['label'], 'Step 1 reference footage')
        self.assertEqual(gw.seen['payload']['steps'][1]['text'], 'Spin the tubes.')


class Overlays(unittest.TestCase):
    def test_every_overlay_kind_draws(self):
        meta = dict(label_xy=[[[0.3, 0.4], [0.7, 0.4]]] * 50, labels=['A', 'B'], per_group=20, mark_cm=6,
                    above=list(range(50)), seconds=[5 + i / 30 for i in range(50)], total=20,
                    phases=[dict(trial=1, climb=[1, 10], slide=[10, 20], tap=[20, 30], back=[30, 40])],
                    trial=[2] * 50, occupancy=[[10, 10, 0, 0, 0, 0, 0, 0]] * 50, counts=[2, 2, 2, 1, 5, 2, 3, 3], scale=1.0,
                    anchor_xy=[[[0.5, 0.5]]] * 50, volume_ul=100, cycle=[2] * 50, duration='Overnight', temperature='4 C',
                    clock=[0.5] * 50)
        for kind in A.OVERLAYS:
            step = dict(overlays=[{'kind': kind, 'text': 'Label'}])
            if kind == 'score_counts':           # the score chart appears late in its shot
                layer = A.overlay_frame(step, 190, 250, {**meta, 'label_xy': [[[0.1 * i, 0.4] for i in range(8)]] * 250}, 0)
            else:
                layer = A.overlay_frame(step, 40, 50, meta, 0)
            self.assertEqual(layer.size, (A.W, A.H))
            self.assertIsNotNone(layer.getbbox(), kind)

    def test_bar_numbers_stay_clear_of_the_caption(self):
        from PIL import Image
        layer = A.tube_bars(Image.new('RGBA', (A.W, A.H), (0, 0, 0, 0)), [10, 10, 0, 0, 0, 0, 0, 0], 'Trial 2 of 7',
                            'Flies in each tube', 1.0)
        x, y = A.W - 600, 160
        caption_bottom = y + 68 + A.font(22, bold=False).getbbox('Flies in each tube')[3]
        number_top = y + 142 - 8 - (A.font(22).getbbox('10')[3] - A.font(22).getbbox('10')[1])
        self.assertGreater(number_top - caption_bottom, 8)


class Identity(unittest.TestCase):
    def test_every_identity_exists_in_the_engine(self):
        src = (ENGINE / 'world.py').read_text(encoding='utf-8')
        block = src[src.index('IDENTITIES = {'):src.index('IDENTITY = IDENTITIES')]
        self.assertEqual(set(re.findall(r"^    '(\w+)': dict\(", block, re.M)), set(P.IDENTITY_NAMES))

    def test_the_same_video_keeps_its_look_and_recent_looks_are_avoided(self):
        first = P.choose_identity('video-a')
        self.assertEqual(first, P.choose_identity('video-a'))                     # re-runs match
        self.assertNotEqual(P.choose_identity('video-a', avoid=[first]), first)
        recent = list(P.IDENTITY_NAMES[:5])
        self.assertEqual(P.choose_identity('video-b', avoid=recent), P.IDENTITY_NAMES[5])
        self.assertIn(P.choose_identity('video-c', avoid=P.IDENTITY_NAMES), P.IDENTITY_NAMES)   # all used: still one
        looks = {P.choose_identity(f'video-{i}') for i in range(40)}
        self.assertEqual(looks, set(P.IDENTITY_NAMES))                            # keys spread over every look


class IdentityRecord(unittest.TestCase):
    def test_a_video_look_is_recorded_and_read_back_newest_last(self):
        from animation import studio_job as S

        class Store:
            def __init__(self):
                self.files = {}

            def children(self, folder_id):
                return [{'id': name, 'name': name} for name in self.files]

            def download(self, file_id, dest):
                Path(dest).write_bytes(self.files[file_id])

            def upload(self, path, folder_id):
                self.files[Path(path).name] = Path(path).read_bytes()

        store = Store()
        with TemporaryDirectory() as tmp:
            self.assertEqual(S.video_identities(store, 'out', tmp), {})
            for key, look in (('k1', 'sand'), ('k2', 'teal'), ('k1', 'sand')):
                plan = Path(tmp) / 'plan.json'
                plan.write_text(json.dumps({'identity': look}), encoding='utf-8')
                S.remember_identity(store, 'out', tmp, key, plan)
            self.assertEqual(list(S.video_identities(store, 'out', tmp).items()), [('k2', 'teal'), ('k1', 'sand')])


if __name__ == '__main__':
    unittest.main()
