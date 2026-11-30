# 3D video review rules

Every 3D video is checked against everything in this file before it is sent: by the Studio's Head of Animation review
(`animation/review.py`, after every render) and by the reviewer agent used during development. A video passes only
with no blockers and no majors.

**Adding feedback:** in the Studio, use the feedback box on a 3D project. It is saved in the shared feedback file in
the Studio's output folder (`3d-review-feedback.md`), which the review reads with these rules for every future video.
Recurring feedback becomes a rule here.

## Checklist: every shot, every video

### 1. Science and script fidelity
- The shot shows exactly what its step says: the right action, equipment, reagent, volume, count, order, time and
  temperature.
- Correct lab practice: gloves, technique (pipette angle, tips, plate orientation), and safety (for example, shielding
  for radioactive work).
- Numbers and units on screen match the script.
- Where JoVE reference frames exist, the equipment and action look like the real protocol.

### 2. Storytelling and clarity
- Every action reads at a glance, and the key moment is visible, not hidden by a hand or the camera angle. For
  example, discarding means the plate is turned upside down over a waste container and the liquid visibly leaves it.
- The action happens while the narration describes it.
- Within a video, shots in a row may share a look, camera move and object. That is allowed and is not a failure.
- Continuity: a plate, tube or liquid carried from the previous step looks the same: colour, fill, seal, lid and
  position.

### 3. Animation and motion
- **Nothing passes through anything.** Hands, fingers and sleeves never cut into the object they hold, the bench,
  walls, shelves, racks, containers or other props. Checked automatically by `studio/animation/blender/check_hands.py`:
  more than 10 hand faces crossing fails.
- Objects rest on surfaces: no floating, no sinking.
- **No floating arms:** a sleeve always runs out of the frame.
- Hands hold things the way a person would: a pipette in the fist with the thumb on the plunger, a tube pinched near
  the top, and a plate by its edge with the thumb on top and fingers under.
- Motion is believable: eased, well timed, with no jitter, pops or jumps. Liquids and drops behave plausibly.
- The camera is smooth and purposeful, with the subject framed and in focus.

### 4. Look and lighting
- **The main object stands out:** no white on white, no blown highlights, no crushed shadows. Liquids are visible.
- JoVE house style: blue gloves, a lavender sleeve, and consistent colours across the video.
- Believable materials and true scale (hand vs tube vs plate). No render noise, flicker or artifacts.

### 5. Text and graphics
- Titles, labels and cards are correct, spelled right and readable. They fit their card, stay inside the frame,
  don't cover the action, and appear and disappear on time.

### 6. Sound
- The narration is complete and in sync, with even volume, no clipping and natural pauses.

### 7. Technical delivery
- 1920×1080 at 30 fps, the expected duration, audio present, and the file plays.
- The Premiere package is complete, and the files are named correctly.
- Every shot shows its own step's scene. A shot showing another step's scene is a pipeline fault.

### 8. Overall
- At or above the Drosophila pilot's quality. A viewer could follow the protocol from the video alone.
- **No repetitive videos.** Compared with earlier videos, this one must not look like a copy of another. A scene type
  may be reused when it is the best fit, but each video has its own visual identity: set, bench, background,
  lighting, colours and camera style.

## How failures are fixed, and how the system learns

1. Every failure is fixed **generally**, in the engine, a template, the planner or the plan rules, so that it cannot
   happen in any future script. Never by tuning one shot by hand.
2. Every mistake, whether the reviewer or the user found it, is written into the **Mistakes log** below: what
   happened, the cause, and the general fix.
3. Every new kind of mistake gets a **rule** in the checklist above, and wherever possible an **automatic check or
   test** (like the overlap checker and the label-fit test) so the machine catches it next time.
4. Before any new video is planned or built, this file is read. A logged mistake that appears again is a **REPEAT**,
   which is always a blocker.

## Workflow rules

- **Clear space as we go.** Once frames are joined into a video, delete the loose frames; the shots stay as compressed
  clips in the scene library. Delete temporary downloads and test renders when they're done. After a video is
  approved, keep only its final MP4, its editable package and its library clips. Ask before deleting anything that
  isn't clearly temporary.
- **Reference frames.** Plan and review with frames from the protocol's own JoVE video, or its best matches when there
  is none.

## Mistakes log (the system's memory of past mistakes)

| Date | Video | Mistake | Cause | General fix |
|---|---|---|---|---|
| 2026-11-30 | ELISA | Fingers sank about 1 cm into pipette handles | The fist pose closes to a fixed size whatever is held | Fingers close to the measured size of the held object |
| 2026-11-30 | ELISA | Hand through the plate in the fridge, discard and blot shots | A relaxed pose placed over the plate's top | Plate grips with the thumb on top and fingers under, checked by the overlap checker |
| 2026-11-30 | ELISA | Arm through the fridge wall | The arm's direction was never checked against the scene | Overlap check on sleeves; the arm enters through openings |
| 2026-11-30 | ELISA | Sleeve ends inside the picture (floating arm) | Sleeve only 32 cm long | Sleeves long enough to leave the frame |
| 2026-11-30 | ELISA | White plate on white shelf in a white fridge | No contrast check | Contrast check before rendering |
| 2026-11-30 | ELISA | Discard (tray) shot didn't read | The plate's inversion and the liquid leaving weren't shown clearly | Every action must read at a glance (checklist 2) |
| 2026-11-30 | ELISA | "Overnight incubation" ran past its card | Fixed card width | Cards size to their text (fixed, with a test) |
| 2026-11-30 | ELISA | Shots showed other steps' scenes (first assembly) | Reused clips unpacked into one shared folder | One folder per clip (fixed, with a test) |
| 2026-11-30 | ELISA | The Studio crashed making the final video | ffmpeg used about 2.3 GB on the free host | ffmpeg limited to 4 threads, about 1.3 GB (fix ready, not pushed) |
| 2026-11-29 | Pilot runs | Kaggle crawled for 2½ hours on a machine with no GPU | Rendered on the processor when no GPU was found | GPU check, then try the next machine type (pushed) |

## Feedback log

- 2026-11-30, ELISA:
  - In the fridge shot, white merges into white: the fridge, tray and plate have no colour.
  - The hand passes through the fridge's surface.
  - "Is it just a hand without a human?"
  - The tray (discard) shot is unclear, and the hand goes through the plate again and again.
  - Overlap happens consistently, so it must not happen for any future script.
- 2026-11-30, ELISA: the "Overnight incubation" label ran past its card.
- 2026-11-30: the reviewer acts as Head of Animation and covers every area. The system learns from every past mistake
  and doesn't repeat it. Clear space as we go. Plan from reference frames.
- 2026-11-30, variety, as the user clarified: "a same video can have two shots in a row with the same look camera
  move and object, what I meant is we cannot have repetitive videos across different videos. We can still pick the
  same area if it's the best fit for another video."
- Earlier: avoid samey frames, and keep continuity.
