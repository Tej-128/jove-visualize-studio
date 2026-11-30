"""Scene plans for 3D animation: the template catalogue, validation with defaults, and frame timing.

A plan (schema `jove-3d-plan/1`) is the only input of the 3D engine. The planner writes it from a script; people can
also write or correct it by hand. Everything here is plain Python (no Blender), so the Studio worker can validate plans
before any rendering starts.
"""
from __future__ import annotations

import copy
import math
import re

SCHEMA = 'jove-3d-plan/1'
FPS = 30
HANDLE = 6                 # frames each side of a cut, for 12-frame dissolves
END_HOLD = 90              # the last image stays up 3 s after the narration (results stay readable)
LOOKS = ('lab', 'studio', 'cold')
# Per-video visual identities (blender/world.py IDENTITIES): bench, walls, stage and fridge interiors. Each video gets
# its own, never one a recent video used, so different videos don't look like repeats.
IDENTITY_NAMES = ('slate', 'sage', 'sand', 'steel', 'plum', 'teal')


def choose_identity(key, avoid=()):
    """The video's identity: the same for the same key (so re-runs and reused shots match), and never one of `avoid`
    (the identities of recent videos) while another is free."""
    import hashlib
    start = int(hashlib.sha256(str(key).encode('utf-8')).hexdigest(), 16) % len(IDENTITY_NAMES)
    order = IDENTITY_NAMES[start:] + IDENTITY_NAMES[:start]
    return next((name for name in order if name not in set(avoid)), order[0])
REAGENTS = ('clear', 'blue', 'pink', 'yellow', 'green', 'purple', 'orange', 'red', 'white', 'amber', 'wash')   # lab_props.REAGENT


class Param:
    """One template parameter: type, default and allowed range. `coerce` never raises; it falls back to the default."""

    def __init__(self, kind, default, lo=None, hi=None, choices=None, max_items=None, help=''):
        self.kind, self.default, self.lo, self.hi = kind, default, lo, hi
        self.choices, self.max_items, self.help = choices, max_items, help

    def coerce(self, value):
        try:
            if value is None:
                return copy.deepcopy(self.default)
            if self.kind == 'int':
                v = int(round(float(value)))
                return max(self.lo, min(self.hi, v)) if self.lo is not None else v
            if self.kind == 'float':
                v = float(value)
                if not math.isfinite(v):
                    return self.default
                return max(self.lo, min(self.hi, v)) if self.lo is not None else v
            if self.kind == 'choice':
                v = str(value).strip().lower()
                return v if v in self.choices else self.default
            if self.kind == 'text':
                v = re.sub(r'\s+', ' ', str(value)).strip()
                return v[:60] if v else self.default
            if self.kind == 'texts':
                items = value if isinstance(value, (list, tuple)) else re.split(r'[;,]', str(value))
                items = [re.sub(r'\s+', ' ', str(x)).strip()[:28] for x in items if str(x).strip()]
                return items[:self.max_items] if items else copy.deepcopy(self.default)
        except (TypeError, ValueError):
            pass
        return copy.deepcopy(self.default)

    def describe(self):
        rng = f' ({self.lo} to {self.hi})' if self.lo is not None else ''
        opts = f' one of {", ".join(self.choices)}' if self.choices else ''
        return f'{self.kind}{rng}{opts}, default {self.default!r}. {self.help}'.strip()


def P(kind, default, *args, **kw):
    return Param(kind, default, *args, **kw)


# ---------------------------------------------------------------- catalogue
# design_frames: the length the choreography was authored at. The engine time-scales it to the narration
# (0.6x to 1.6x), then trims or holds. overlays: the overlay kinds the template feeds with per-frame facts.

CATALOGUE = {
    # ---- fly climbing assay family (negative geotaxis): one tube, then the countercurrent apparatus
    'sort_specimens': dict(
        family='fly_assay', design_frames=257, look='lab', motion_blur=False,
        summary='Anesthetized flies lie on a CO2 pad; a gloved hand with a fine brush sorts them into groups.',
        params=dict(groups=P('int', 2, 1, 3, help='number of groups'),
                    per_group=P('int', 20, 5, 30, help='flies per group'),
                    labels=P('texts', ['Control', 'Exposed'], max_items=3, help='one short name per group')),
        overlays=('group_labels',)),
    'mark_container': dict(
        family='fly_assay', design_frames=240, look='studio', motion_blur=False,
        summary='A clean climbing tube is stood upright and a marker draws a line around it at a set height; a '
                'dimension arrow shows the height.',
        params=dict(mark_cm=P('float', 8.0, 2.0, 15.0, help='height of the line above the base, in cm')),
        overlays=('measure_label',)),
    'transfer_specimens': dict(
        family='fly_assay', design_frames=207, look='lab', motion_blur=True,
        summary='A vial of flies is tipped over a funnel; the flies drop into the climbing tube, the funnel comes out '
                'and a foam plug closes the tube.',
        params=dict(count=P('int', 20, 5, 30, help='flies transferred')),
        overlays=('note',)),
    'tap_down': dict(
        family='fly_assay', design_frames=204, look='studio', motion_blur=True,
        summary='A gloved hand taps the plugged tube on the bench so all flies fall to the bottom.',
        params=dict(taps=P('int', 3, 1, 4, help='number of taps')),
        overlays=()),
    'climb': dict(
        family='fly_assay', design_frames=160, look='studio', motion_blur=False,
        summary='Close-up: flies walk to the wall and climb up the tube (negative geotaxis).',
        params=dict(),
        overlays=()),
    'record_climb': dict(
        family='fly_assay', design_frames=221, look='lab', motion_blur=False,
        summary='Wider view of the tube against a dark card with a stopwatch while flies keep climbing; a live panel '
                'counts flies above the line.',
        params=dict(),
        overlays=('counter_graph',)),
    'countercurrent_transfer': dict(
        family='fly_assay', design_frames=210, look='studio', motion_blur=True,
        summary='Countercurrent apparatus: climbers reach the upper tubes, the upper row slides one position, flies are '
                'tapped down into the next tube.',
        params=dict(),
        overlays=('step_guide',)),
    'repeat_trials': dict(
        family='fly_assay', design_frames=253, look='lab', motion_blur=True,
        summary='The camera pans along the apparatus while the trials repeat; a chart shows flies per tube after each '
                'trial.',
        params=dict(trials=P('int', 7, 2, 7, help='number of trials')),
        overlays=('distribution_bars',)),
    'count_score': dict(
        family='fly_assay', design_frames=228, look='cold', motion_blur=False,
        summary='Flies are frozen and counted in each numbered tube; a chart shows the score distribution.',
        params=dict(),
        overlays=('score_counts',)),
    # ---- plate assay family (ELISA and other 96-well protocols)
    'prepare_solution': dict(
        family='plate_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Prepare or dilute a solution: a pipette takes stock from a small tube, dispenses it into a conical tube '
                'of buffer and mixes by pipetting up and down; the buffer takes the stock colour.',
        params=dict(stock_color=P('choice', 'blue', choices=REAGENTS,
                                  help='colour of the stock; the mixed solution takes it, so pick a visible colour, '
                                       'not clear or white'),
                    buffer_color=P('choice', 'clear', choices=REAGENTS, help='colour of the buffer')),
        overlays=('value_label',)),
    'fill_plate': dict(
        family='plate_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Add a reagent to the wells of a 96-well plate: an 8-channel pipette takes it from a reservoir and '
                'dispenses column by column while the wells fill.',
        params=dict(volume_ul=P('int', 100, 1, 400, help='volume per well in microlitres'),
                    color=P('choice', 'blue', choices=REAGENTS,
                            help='reagent colour, visible in a white plate (not clear or white); a new colour per '
                                 'reagent, the same colour as the solution it was prepared from'),
                    columns=P('int', 12, 1, 12, help='columns filled')),
        overlays=('value_label',)),
    'seal_plate': dict(
        family='plate_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Seal the plate: an adhesive film is laid across it and pressed down with a flat gloved hand.',
        params=dict(), overlays=()),
    'incubate': dict(
        family='plate_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Incubate the plate: carried into a refrigerator or incubator and the door closes, or left on the bench '
                'under a lid while time passes; a card shows the time and temperature.',
        params=dict(place=P('choice', 'bench', choices=('fridge', 'incubator', 'bench'),
                            help='fridge for 4 C, incubator for warm, bench for room temperature'),
                    duration=P('text', '', help='e.g. Overnight, 1 h'),
                    temperature=P('text', '', help='e.g. 4 \u00b0C, 37 \u00b0C, Room temperature')),
        overlays=('condition',)),
    'discard_liquid': dict(
        family='plate_assay', design_frames=0, look='lab', motion_blur=True,
        summary='Discard the liquid from the plate: it is turned over above a waste basin with a firm flick and the '
                'wells empty.',
        params=dict(), overlays=()),
    'wash_plate': dict(
        family='plate_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Wash the plate in an automated plate washer: the manifold dispenses wash buffer into every column and '
                'aspirates it again, cycle after cycle.',
        params=dict(cycles=P('int', 3, 1, 6, help='number of washes'),
                    volume_ul=P('int', 300, 50, 400, help='wash volume per well in microlitres')),
        overlays=('counter',)),
    'blot_plate': dict(
        family='plate_assay', design_frames=0, look='lab', motion_blur=True,
        summary='Blot the plate dry: turned over and tapped firmly on paper towels, which show damp marks.',
        params=dict(taps=P('int', 3, 1, 4, help='number of taps')),
        overlays=()),
    # ---- always available
    # ---- worm assay family (C. elegans on 60 mm agar plates: washing, transfers, conditioning, chemotaxis)
    'wash_off_plate': dict(
        family='worm_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Wash worms off a culture plate: buffer is pipetted onto the agar, swirled over the worms and drawn back up.',
        params=dict(volume_ml=P('float', 1.5, 0.1, 10.0, help='buffer volume in millilitres')),
        overlays=('value_label',)),
    'transfer_to_tube': dict(
        family='worm_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Transfer worms in buffer from the plate into a 1.5 mL tube with a pipette.',
        params=dict(),
        overlays=('value_label',)),
    'wash_pellet': dict(
        family='worm_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Worms settle to a pellet in a tube; the buffer above is drawn off and replaced, repeated cycles times; '
                'keep (0.05 to 0.9) is how much buffer stays at the end (low to discard most of it).',
        params=dict(cycles=P('int', 3, 1, 6, help='washes'), keep=P('float', 0.6, 0.05, 0.9, help='buffer left at the end')),
        overlays=('counter',)),
    'spot_plate': dict(
        family='worm_assay', design_frames=0, look='studio', motion_blur=False,
        summary='A pipette puts drops on the agar of a plate at named points: S (start, centre), IA or T; content worms '
                '(worms in buffer) or liquid (a reagent such as sodium azide or odorant, on the parafilm square at IA if '
                'one was placed).',
        params=dict(points=P('texts', ['S'], max_items=3, help='points: S, IA, T'),
                    content=P('choice', 'worms', choices=('worms', 'liquid')),
                    color=P('choice', 'clear', choices=REAGENTS, help='colour of the liquid')),
        overlays=('value_label', 'point_labels')),
    'wick_buffer': dict(
        family='worm_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Dry off excess buffer around the worms with the corner of a lint-free wipe (optionally under a microscope).',
        params=dict(microscope=P('choice', 'no', choices=('yes', 'no'))),
        overlays=()),
    'seal_and_flip': dict(
        family='worm_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Seal a plate with parafilm wrapped around its rim, then turn it upside down.',
        params=dict(),
        overlays=()),
    'drop_on_lid': dict(
        family='worm_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Pipette a drop of odorant onto the inner face of a dish lid, then tilt and turn the lid so it coats it evenly.',
        params=dict(color=P('choice', 'clear', choices=REAGENTS)),
        overlays=('value_label',)),
    'incubate_plates': dict(
        family='worm_assay', design_frames=0, look='cold', motion_blur=False,
        summary='A stack of sealed, upside-down plates goes into an incubator; the door closes while time passes.',
        params=dict(duration=P('text', '90 min'), temperature=P('text', '20-22 °C'), plates=P('int', 3, 1, 5)),
        overlays=('condition',)),
    'mark_plate': dict(
        family='worm_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Mark an assay plate with a marker: the start ring S at the centre and the IA and T points either side.',
        params=dict(),
        overlays=('point_labels',)),
    'place_square': dict(
        family='worm_assay', design_frames=0, look='studio', motion_blur=False,
        summary='Forceps lay a small square of parafilm on the agar at the IA point.',
        params=dict(),
        overlays=('point_labels',)),
    'count_worms': dict(
        family='worm_assay', design_frames=0, look='lab', motion_blur=False,
        summary='Count worms under a stereo microscope: the plate on the lit stage, then the view showing worms at IA, T and S.',
        params=dict(),
        overlays=('point_labels',)),
    # ---- tube chemistry family (antibody conjugation, chelators, radiolabelling, purification in microtubes)
    'bench_overview': dict(
        family='tube_chem', design_frames=0, look='lab', motion_blur=False,
        summary='Opening view of the bench for a conjugation or radiolabelling protocol: antibody and chelator tubes in a '
                'rack, buffer, a desalting column, a heated shaker and, for radiolabelling, the lead shield with the '
                'isotope in its lead pig; the camera glides along. For a purpose or overview statement.',
        params=dict(radio=P('choice', 'yes', choices=('yes', 'no'), help='yes when the protocol uses a radioisotope')),
        overlays=()),
    'add_to_tube': dict(
        family='tube_chem', design_frames=0, look='studio', motion_blur=False,
        summary='Add one to three liquids to a 1.5 mL reaction tube in a rack with a pipette, one after another; the level '
                'rises and the contents take the colour of a coloured addition (a buffer only thins it); optionally mix '
                'by pipetting. Also for preparing a solution in a tube or dissolving a reagent in a solvent.',
        params=dict(additions=P('texts', ['clear'], max_items=3,
                                help=f'colour of each liquid added, in order, from: {", ".join(REAGENTS)}; clear for '
                                     'buffers and water, a visible colour for an antibody, protein or chelator'),
                    new_tube=P('choice', 'no', choices=('yes', 'no'), help='yes when the step starts with an empty tube'),
                    mix=P('choice', 'no', choices=('yes', 'no'), help='mix by pipetting up and down at the end')),
        overlays=('value_label',)),
    'adjust_ph': dict(
        family='tube_chem', design_frames=0, look='studio', motion_blur=False,
        summary='Bring the tube to a target pH: small aliquots of base or acid are added one at a time, the tube is mixed, '
                'and a drop on a pH strip is compared with the colour chart. With aliquots 0, only mix and check the pH.',
        params=dict(target=P('text', '7', help='target pH or range, e.g. 8.8-9 or 6.8-7.5'),
                    aliquots=P('int', 3, 0, 5, help='small additions; 0 when the step only mixes and checks the pH')),
        overlays=('value_label',)),
    'vortex_sonicate': dict(
        family='tube_chem', design_frames=0, look='studio', motion_blur=False,
        summary='Dissolve or mix thoroughly: the closed tube floats in an ultrasonic bath (rings and bubbles) and/or is '
                'held on a vortex mixer while the liquid swirls.',
        params=dict(mode=P('choice', 'both', choices=('vortex', 'sonicate', 'both'))),
        overlays=()),
    'heat_shake': dict(
        family='tube_chem', design_frames=0, look='studio', motion_blur=False,
        summary='Incubate a tube on an agitating heating block (thermomixer): the tube is pressed into the block, the '
                'display shows temperature, speed and time, and the block shakes while time passes.',
        params=dict(temperature=P('text', '37 °C'), rpm=P('int', 350, 0, 2000, help='shaking speed'),
                    duration=P('text', '30 min')),
        overlays=('condition',)),
    'desalt_column': dict(
        family='tube_chem', design_frames=0, look='studio', motion_blur=False,
        summary='Purify on a size-exclusion desalting column (e.g. PD-10) on a stand: load the reaction mixture onto the '
                'resin (a coloured band forms) and/or elute it with buffer (the band travels down and drips into the '
                'collection tube).',
        params=dict(phase=P('choice', 'both', choices=('load', 'elute', 'both')),
                    color=P('choice', 'purple', choices=REAGENTS, help='colour of the product band (a visible colour)')),
        overlays=('value_label',)),
    'measure_uv': dict(
        family='tube_chem', design_frames=0, look='lab', motion_blur=False,
        summary='Measure the concentration with a UV-vis spectrophotometer: a small drop on the pedestal, the arm closes '
                'and the absorbance spectrum with its 280 nm peak appears on the screen.',
        params=dict(reading=P('text', '', help='value shown on the screen if the script gives one, else empty')),
        overlays=('value_label',)),
    'spin_filter': dict(
        family='tube_chem', design_frames=0, look='lab', motion_blur=False,
        summary='Concentrate or purify in a centrifugal filter unit (e.g. Amicon): the sample goes into the filter insert, '
                'the unit spins in a centrifuge, and afterwards clear filtrate sits below while the coloured product '
                'stays above the membrane.',
        params=dict(cutoff=P('text', '10 kDa', help='molecular weight cut-off'),
                    color=P('choice', 'purple', choices=REAGENTS, help='colour of the product (a visible colour)')),
        overlays=('value_label',)),
    'store_cold': dict(
        family='tube_chem', design_frames=0, look='cold', motion_blur=False,
        summary='Store a tube cold: wrapped in foil if it must stay in the dark, set in a freezer box, and the box goes '
                'into the freezer; the door closes.',
        params=dict(temperature=P('text', '-20 °C'), dark=P('choice', 'yes', choices=('yes', 'no')),
                    duration=P('text', '', help='e.g. until use, overnight')),
        overlays=('condition',)),
    'radio_dispense': dict(
        family='tube_chem', design_frames=0, look='studio', motion_blur=False,
        summary='Dispense a radioisotope behind lead shielding: the vial sits in an open lead pig, a pipette transfers the '
                'solution into the reaction tube, and the dose calibrator shows the activity.',
        params=dict(activity=P('text', '', help='activity shown on the dose calibrator, e.g. 74-111 MBq')),
        overlays=('value_label',)),
    'show': dict(
        family='general', design_frames=0, look='studio', motion_blur=False,
        summary='Fallback: the step\'s main objects on the bench with a slow camera move and a label. Used when no '
                'other template fits; flagged for review.',
        params=dict(objects=P('texts', ['tube'], max_items=4, help='props to show'),
                    label=P('text', '', help='short on-screen label')),
        overlays=('note',)),
}

OVERLAY_KINDS = ('group_labels', 'measure_label', 'note', 'counter_graph', 'step_guide', 'distribution_bars',
                 'score_counts', 'value_label', 'counter', 'condition', 'point_labels')


def catalogue_for_prompt():
    """Plain-text catalogue the planner sees."""
    lines = []
    for name, t in CATALOGUE.items():
        params = '; '.join(f'{k}: {p.describe()}' for k, p in t['params'].items()) or 'none'
        lines.append(f'- {name} [{t["family"]}]: {t["summary"]} Parameters: {params}. Overlays: '
                     f'{", ".join(t["overlays"]) or "none"}.')
    return '\n'.join(lines)


# ---------------------------------------------------------------- validation

def short_title(text, limit=40):
    """Fallback step title from the step text: first clause, imperative, trimmed."""
    t = re.sub(r'^(to begin|first|next|then|finally|now|after that|afterwards)[, ]+', '', text.strip(), flags=re.I)
    t = re.split(r'[,.;:]', t)[0].strip()
    t = t[:1].upper() + t[1:]
    if len(t) > limit:
        t = t[:limit].rsplit(' ', 1)[0]
    return t


FAMILY_STATE = dict(count=20, taps=3, mark_cm=8.0, trials=7,                  # fly assay
                    plate_cols=0, plate_color='clear', sealed=False,            # plate assay
                    dish_marked=False, dish_square=False, worms_at='spread',    # worm assay
                    tube_color='clear', tube_level=0.0, radio=False)            # tube chemistry


def continuity(steps):
    """What each shot starts from, carried across shots: whole-protocol facts first (scoring height, number of trials),
    then facts that change as the protocol goes (fly count, taps, what is in the plate). s['state'] is the state at the
    start of the step; the step's own choices are in s['params']."""
    now = dict(FAMILY_STATE)
    for s in steps:
        if s['template'] == 'mark_container':
            now['mark_cm'] = s['params']['mark_cm']
        if s['template'] == 'repeat_trials':
            now['trials'] = s['params']['trials']
    for s in steps:
        s['state'] = dict(now)
        t, p = s['template'], s['params']
        if t == 'sort_specimens':
            now['count'] = p['per_group']
        elif t == 'transfer_specimens':
            now['count'] = p['count']
        elif t == 'tap_down':
            now['taps'] = p['taps']
        elif t == 'fill_plate':
            now.update(plate_cols=p['columns'], plate_color=p['color'], sealed=False)
        elif t == 'seal_plate':
            now['sealed'] = True
        elif t in ('discard_liquid', 'wash_plate', 'blot_plate'):
            now.update(plate_cols=0, sealed=False)
        elif t == 'mark_plate':
            now.update(dish_marked=True, worms_at='none', dish_square=False)
        elif t == 'place_square':
            now['dish_square'] = True
        elif t == 'spot_plate' and p.get('content') == 'worms':
            now['worms_at'] = 'S'
        elif t == 'add_to_tube':
            adds = [a for a in p['additions'] if a in REAGENTS] or ['clear']
            level = 0.0 if p['new_tube'] == 'yes' else now['tube_level']
            colour = now['tube_color'] if level > 0.01 else adds[0]
            for a in adds:
                level = min(1.8, level + (0.9 if level < 0.01 else 0.35))
                if a not in FAINT and colour in FAINT + ('wash',):
                    colour = a                              # the first coloured liquid shows; later ones only tint it
            now.update(tube_level=round(level, 2), tube_color=colour)
        elif t == 'adjust_ph':
            now['tube_level'] = round(min(1.8, max(0.4, now['tube_level'] or 0.9) + 0.04 * p['aliquots']), 2)
        elif t == 'radio_dispense':
            now.update(radio=True, tube_level=0.35, tube_color='clear')
        elif t == 'desalt_column' and p['phase'] in ('elute', 'both'):
            now.update(tube_level=0.9, tube_color=p['color'] if p['color'] not in FAINT else 'purple')
        elif t == 'spin_filter':
            now['tube_level'] = 0.6


VISIBLE = ('purple', 'blue', 'green', 'pink', 'orange', 'yellow', 'amber', 'red')   # stand out in a white plate
FAINT = ('clear', 'white')                                                          # vanish in wells and tubes


def visible_colours(shots):
    """Liquids the viewer follows must be seen. A clear or white stock, or a clear or white reagent going into the
    plate, gets a colour no other reagent uses; a plate filled after a solution was prepared gets that solution's
    colour, so the two shots match. Deliberate visible choices are kept. Returns the ids of the shots changed."""
    used = {s['params'][k] for s in shots for k in ('stock_color', 'color') if s['params'].get(k) not in (None, *FAINT)}
    spare = [c for c in VISIBLE if c not in used]
    changed, solution = [], None
    for s in shots:
        t, p = s['template'], s['params']
        if t == 'prepare_solution':
            if p['stock_color'] in FAINT:
                p['stock_color'] = spare.pop(0) if spare else VISIBLE[0]
                changed.append(s['id'])
            solution = p['stock_color']
        elif t == 'fill_plate':
            if p['color'] in FAINT:
                p['color'] = solution or (spare.pop(0) if spare else VISIBLE[0])
                changed.append(s['id'])
            solution = None
    return changed


MAX_SHOTS = 2          # a step with two distinct actions ("cover the wells, then keep the plate cold") gets two shots


def shot_id(step, part, parts):
    return f'{step:02d}' if parts == 1 else f'{step:02d}{"abcdefgh"[part - 1]}'


def validate(plan):
    """Return (clean plan, issues). plan['steps'] in the result is the list of shots in film order (a step with two
    actions has two entries, part 1 and 2, sharing its narration). Unknown templates become `show`; parameters, looks,
    overlays and titles get defaults. Never raises on content problems; raises ValueError only when there are no
    steps at all."""
    issues = []
    steps = plan.get('steps') if isinstance(plan, dict) else None
    if not isinstance(steps, list) or not steps:
        raise ValueError('The scene plan has no steps.')
    if any(isinstance(s, dict) and 'part' in s for s in steps):        # an already validated plan: regroup its shots
        grouped = []
        for s in steps:
            if grouped and s.get('part', 1) > 1 and grouped[-1]['step'] == s.get('step'):
                grouped[-1]['shots'].append(s)
            else:
                grouped.append({k: s.get(k) for k in ('step', 'text', 'title', 'seconds')} | {'shots': [s]})
        steps = grouped
    out = {'schema': SCHEMA, 'title': str(plan.get('title') or 'Untitled protocol')[:120], 'fps': FPS, 'steps': []}
    previous_look, run = None, 0
    for i, raw in enumerate(steps):
        raw = raw if isinstance(raw, dict) else {}
        number = int(raw.get('step') or i + 1)
        text = str(raw.get('text') or '').strip()
        title = (str(raw.get('title') or '').strip() or short_title(text))[:48]
        shots = [x for x in raw.get('shots') or [] if isinstance(x, dict)][:MAX_SHOTS] or [raw]
        shares = [max(0.05, float(x.get('share') or 0) or 1.0 / len(shots)) for x in shots]
        shares = [x / sum(shares) for x in shares]
        if len(shares) == 2:                                   # neither action gets less than a quarter of the step
            shares[0] = max(0.25, min(0.75, shares[0]))
            shares[1] = 1 - shares[0]
        for j, shot in enumerate(shots):
            name = shot.get('template')
            if name not in CATALOGUE:
                issues.append({'step': number, 'issue': f'unknown template {name!r}; shown as a labelled fallback'})
                name = 'show'
            spec = CATALOGUE[name]
            given = shot.get('params') if isinstance(shot.get('params'), dict) else {}
            params = {k: p.coerce(given.get(k)) for k, p in spec['params'].items()}
            if name == 'fill_plate':                            # how full the wells look follows the volume
                params['fill'] = round(max(0.2, min(0.95, params['volume_ul'] / 360)), 3)
            look = shot.get('look') if shot.get('look') in LOOKS else spec['look']
            run = run + 1 if look == previous_look else 1
            if run > 2:                                        # never three identical looks in a row (pilot feedback)
                look, run = ('studio' if look == 'lab' else 'lab'), 1
            previous_look = look
            overlays = []
            for o in shot.get('overlays') or []:
                if isinstance(o, dict) and o.get('kind') in spec['overlays'] + ('note', 'value_label'):
                    overlays.append({k: v for k, v in o.items() if k in ('kind', 'text', 'sub', 'at')})
            if not overlays:
                overlays = [{'kind': k} for k in spec['overlays'] if k != 'note']
            if name == 'show':
                issues.append({'step': number, 'issue': 'no template fits this step; it is shown as a labelled fallback'})
            out['steps'].append({
                'step': number, 'part': j + 1, 'parts': len(shots), 'id': shot_id(number, j + 1, len(shots)),
                'share': round(shares[j], 4), 'text': text, 'title': title,
                'seconds': float(raw.get('seconds') or 0.0),
                'template': name, 'params': params, 'look': look,
                'motion_blur': bool(spec['motion_blur']), 'overlays': overlays,
            })
    visible_colours(out['steps'])
    continuity(out['steps'])
    return out, issues


# ---------------------------------------------------------------- timing

def assign_frames(plan, spans):
    """Put every shot on the narration clock. spans: [(start_s, end_s)] per script step (from the narration); a step
    with two shots splits its span by their shares. Adds visible span (start/end frames), handles, the shot length to
    render, and the end hold for the last shot."""
    steps = plan['steps']
    numbers = list(dict.fromkeys(s['step'] for s in steps))
    if len(spans) != len(numbers):
        raise ValueError(f'{len(spans)} narration spans for {len(numbers)} steps')
    starts = []
    for number, (a, b) in zip(numbers, spans):
        t = a
        for s in (x for x in steps if x['step'] == number):
            starts.append(t)
            t += (b - a) * s.get('share', 1.0)
    bounds = [round(t * FPS) for t in starts] + [round(spans[-1][1] * FPS) + END_HOLD]
    bounds[0] = 0
    for i, s in enumerate(steps):
        s['start'], s['end'] = bounds[i], bounds[i + 1]
        s['left'] = HANDLE if i > 0 else 0
        s['right'] = HANDLE if i < len(steps) - 1 else 0
        hold = END_HOLD if i == len(steps) - 1 else 0
        s['hold'] = hold                                       # cloned at assembly; not rendered
        s['frames'] = s['end'] - s['start'] + s['left'] + s['right'] - hold
        s['seconds'] = round((s['end'] - s['start'] - hold) / FPS, 3)
    plan['frames'] = bounds[-1]
    plan['narration_frames'] = bounds[-1] - END_HOLD
    return plan


def time_scale(template, frames):
    """How the engine fits a behaviour template's choreography to `frames`: (scale, design_frames). Scale is clamped to
    0.6..1.6; anything left over is trimmed (shorter) or held on the last frame (longer)."""
    design = CATALOGUE[template]['design_frames']
    if not design:
        return 1.0, frames
    return max(0.6, min(1.6, frames / design)), design
