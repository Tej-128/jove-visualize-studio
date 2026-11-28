# 3D animation output: design

Goal: a plain numbered script goes in, and a JoVE-style 3D animated video (MP4 + Premiere project) comes out, at the
quality of the first pilot video (fly climbing assay). Target: about 30 minutes per video and at most $1 per video, so
rendering runs on free GPUs (Kaggle). No per-script hand work, and anyone with access to the hosted Studio can use it:
the app holds the only credentials.

## Pipeline

```
script ─► steps + narration (existing Studio stages: parse, ElevenLabs per step)
       ─► reference frames (existing footage picks, optional)
       ─► planner (AI)    : scene plan JSON, built only from the catalogue below      animation/planner.py
       ─► plan validation : defaults, timing from narration, continuity state         animation/plan.py
       ─► 3D engine       : Blender builds and animates each step from the plan       animation/blender/engine.py
       ─► render          : Kaggle GPUs (parallel shots) or local Blender             animation/render.py
       ─► assembly        : titles, overlays, dissolves, MP4, Premiere XML, package    animation/assemble.py
       ─► checks          : technical checks (an AI look at every step is next)       animation/job.py
```

## Scene plan (`jove-3d-plan/1`)

One JSON file drives everything after the planner, so a plan can also be written or corrected by hand.

```json
{
  "schema": "jove-3d-plan/1",
  "title": "Example plate assay",
  "fps": 30,
  "steps": [
    {
      "step": 2,
      "text": "Pipette the diluted capture solution into all 96 wells.",
      "title": "Coat the plate",
      "seconds": 7.4,
      "template": "fill_plate",
      "params": {"volume_ul": 100, "color": "purple", "columns": 12},
      "look": "lab",
      "overlays": [{"kind": "value_label", "text": "100 µL"}]
    }
  ]
}
```

* `template` is one entry of the catalogue (`plan.CATALOGUE`). Parameters are validated and defaulted there; the
  planner never writes Blender code.
* `look` is `lab`, `studio` or `cold`. Looks alternate so consecutive shots never look the same (pilot feedback).
* Frames come from the narration: each step's visible span is its narration span; shots carry 6-frame handles for
  12-frame dissolves; the last step holds 3 s after the narration and fades to black.
* Continuity: every template builds from one shared world (`blender/world.py`): same glove, coat, bench, palette and
  props in every shot. Templates of one family share deterministic simulations, so state carries across shots.

## Catalogue

Two kinds of templates:

1. **Behaviour templates.** Complete, choreographed scenes for a protocol family, with parameters, for example the fly
   climbing assay family (sort, mark, transfer, tap down, climb, record, countercurrent transfer, repeat trials, count
   and score). They give the best quality for that family.
2. **General actions.** Hand and prop actions (pick up, place, pipette, pour, mix, tap, insert, cover, incubate,
   wash, read, show) on a library of lab props (tubes, racks, pipettes, plates, bottles, instruments). A step is a
   short list of actions on named props; the engine lays out the bench, animates the gloved hand and frames the camera.
   New protocol families mostly need new props, not new code paths.

Anything the planner cannot express becomes a `show` shot (the step's props, a slow camera move and a label), and it is
flagged for review. A full video is always produced.

## Overlays

Overlays are drawn at assembly time from per-frame facts the engine writes to `meta.json` (screen positions of labelled
objects, counts, timers). Kinds: `group_labels`, `measure_label`, `note`, `counter_graph`, `step_guide`,
`distribution_bars`, `score_counts`, `value_label`, `counter`, `condition`. Layout rules learnt in the pilot: numbers
never touch captions, charts never overlap the title or props, a result chart stays readable for at least 3 s.

## Rendering

* GPU: one private Kaggle notebook per job (GPU T4 x2; the free weekly GPU quota is shared by everyone using the app).
  The notebook gets the engine code and the plan without script text, titles or captions, renders the shots across
  both GPUs (longest first) and is deleted once the frames are back. Hosted settings: `KAGGLE_API_TOKEN` (Kaggle >
  Settings > API Tokens) and `KAGGLE_USERNAME`, optionally `RENDER_QUALITY` (`draft`, `preview`, `final`, `final_hd`).
* Local: Blender 4.5 LTS for development (`python -m animation.job ... --quality draft`). A laptop CPU needs hours to
  days per video, so local rendering is for testing only.

## Steps with two actions

A step like "Cover the wells with film, then keep the plate cold overnight" gets two shots (one per action), sharing the step's narration
by their `share` and joined by a dissolve; the title stays on screen across the cut. Shot ids are `03a`, `03b`.

## Continuity state

`plan.continuity` gives every shot the state it starts from: fly count, taps, scoring height and number of trials for
the fly family; filled columns, liquid colour and seal for the plate family. Templates read their own choices from
`params` and the starting state from `state`.

## Status (28 Nov 2026)

* Done: plan format and validation, narration clock, fly assay family (reproduces the first pilot video exactly from a
  plan), plate assay family (prepare solution, fill plate, seal, incubate, discard, wash, blot; an 8-step plate assay
  ran end to end from a plan with no hand-made scenes), general fallback, plan-driven assembly with all overlay kinds,
  AI planner (strict schema, one or two shots per step), local render backend, Kaggle backend (new API tokens, one
  notebook per job), Studio hook (`OUTPUT_STYLE = animation_3d`), tests.
* Next: first hosted run (the planner on a real script, Kaggle GPU timing), AI frame review in the checks, more
  families (centrifuge, microscopy, gels, cell culture), better hand grips on plates, EEVEE look tuning for GPU speed.
