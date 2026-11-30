"""Assembly: information cards fit their text, and ffmpeg's threads (and so its memory) stay small on a hosted app."""
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from animation import assemble as A


class ConditionCard(unittest.TestCase):
    def card(self, text, sub):
        layer = Image.new('RGBA', (A.W, A.H), (0, 0, 0, 0))
        layer = A.ov_condition(layer, {'kind': 'condition', 'text': text, 'sub': sub}, {}, 60, 100, 60, {})
        a = np.asarray(layer)
        opaque = a[..., 3] > 200
        dark = np.where((opaque & (a[..., :3].max(axis=2) < 90)).any(axis=0))[0]      # the words
        white = np.where((opaque & (a[..., :3].min(axis=2) > 230)).any(axis=0))[0]    # the card behind them
        return dark, white

    def test_the_card_grows_to_fit_its_text_and_stays_inside_the_frame(self):
        for text, sub in (('Overnight incubation', '4 °C'), ('1 hour', 'Room temperature'),
                          ('Incubate 1 h at 37 °C while shaking at 600 rpm', '37 °C')):
            dark, white = self.card(text, sub)
            self.assertLess(dark.max(), white.max(), text)          # no word runs past the card's right edge
            self.assertGreater(dark.min(), white.min(), text)
            self.assertLess(white.max(), A.W - 40, text)            # and the card keeps clear of the frame edge


class Threads(unittest.TestCase):
    def test_every_ffmpeg_input_and_the_encoder_use_a_few_threads(self):
        self.assertLessEqual(int(A.THREADS), 4)
        timeline = [dict(shot='shots/a.mp4', graphic='graphics/a.mov', overlay='overlays/a.mov', start=0, end=60,
                         length=66)]
        with mock.patch.object(A.subprocess, 'run') as run:
            A.preview(Path('out'), 'ffmpeg', timeline, Path('vo.wav'), 60, Path('out/preview.mp4'))
        args = run.call_args[0][0]
        video_inputs = [i for i, a in enumerate(args) if a == '-i'][:-1]           # the last input is the narration
        self.assertEqual(len(video_inputs), 3)
        for i in video_inputs:
            self.assertEqual(args[i - 2:i], ['-threads', A.THREADS])
        self.assertEqual(args[args.index('-c:v') - 2:args.index('-c:v')], ['-threads', A.THREADS])
        self.assertIn('-filter_complex_threads', args)


if __name__ == '__main__':
    unittest.main()
