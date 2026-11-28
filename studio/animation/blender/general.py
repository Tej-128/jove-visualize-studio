"""General templates that work for any protocol. `show` is the fallback: the step's main objects on the bench, a slow
camera move and a label, so a full video is always produced (the step is flagged for review)."""
import math

import world as W
from fly_assay import camera_keys, orbit

PROPS = {   # name -> builder(mats, location) -> (object, height)
    'tube': lambda m, loc: (W.tube('show_tube', m, location=loc), W.TUBE_L),
    'vial': lambda m, loc: (W.vial('show_vial', m, location=loc), 0.095),
    'bottle': lambda m, loc: (W.bottle('show_bottle', m, 'cap_blue', 0.16, 0.042, loc), 0.16),
    'funnel': lambda m, loc: (W.funnel('show_funnel', m, location=loc), 0.04),
    'rack': lambda m, loc: (W.tube_rack('show_rack', m, 5, location=loc, simple=False)[0], W.TUBE_L),
    'pad': lambda m, loc: (W.fly_pad('show_pad', m, location=loc)[0], 0.02),
}
ALIASES = {'tubes': 'tube', 'vials': 'vial', 'bottles': 'bottle', 'reagent': 'bottle', 'flask': 'bottle',
           'test tube': 'tube', 'climbing tube': 'tube', 'fly pad': 'pad', 'co2 pad': 'pad', 'tube rack': 'rack'}


def show(mats, p, st):
    frames = st['frames']
    names = []
    for raw in p['objects'] or ['tube']:
        key = ALIASES.get(raw.lower().strip(), raw.lower().strip())
        names.append(key if key in PROPS else 'bottle')
    names = names[:4]
    spacing = 0.09
    tallest = 0.05
    for i, key in enumerate(names):
        x = (i - (len(names) - 1) / 2) * spacing
        _, h = PROPS[key](mats, (x, 0.0, 0.0))
        tallest = max(tallest, h)
    width = max(0.12, spacing * len(names))
    radius = 0.32 * max(width, tallest * 1.4) / 0.2
    camera_keys(orbit((0.0, 0.0, tallest * 0.45), radius * 1.08, radius * 0.92, tallest * 0.35, -112, -72, frames),
                lens=50.0, fstop=8.0)
    return dict(frames=frames, meta=dict(label=p.get('label') or ''))


TEMPLATES = dict(show=show)
