"""Scene library: rendered shots are kept and reused, so a video is assembled from finished final-quality scenes in
minutes instead of waiting for a GPU.

A clip is one rendered shot: its frames (JPEG), its meta.json (per-frame facts the overlays need) and clip.json
(template, look, the parameters and starting state that change the picture, frame count, render quality). A plan's
shot reuses a clip that shows exactly the same thing at the same or better quality; the clip is retimed to the shot's
narration. Shots no clip shows are rendered and then added, so the library grows with every video and later videos of
the same kind need no GPU at all.

One clip is one zip named `template~look~signature~quality~frames~uid.zip`, so a folder listing is the whole index (no
shared index file to keep in sync). Backends: FolderLibrary (a folder: development, tests, or a synced Drive folder)
and DriveLibrary (the Studio's Shared Drive output folder, shared by everyone who uses the hosted app).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from . import plan as P

VERSION = 1                       # bump when the engine changes how a template looks; older clips stop being reused
FOLDER = '3d-library'
QUALITY_RANK = {'draft': 0, 'preview': 1, 'final': 2, 'final_hd': 3}
OVERLAY_ONLY = {'fill_plate': {'volume_ul'}, 'wash_plate': {'volume_ul'}, 'incubate': {'temperature'}}
STATE_KEYS = {'fly_assay': ('count', 'taps', 'mark_cm', 'trials'), 'plate_assay': ('plate_cols', 'plate_color', 'sealed'),
              'worm_assay': ('dish_marked', 'dish_square', 'worms_at'),
              'tube_chem': ('tube_color', 'tube_level', 'radio')}
SLOWEST = 1.6                     # a clip plays at most this much slower; past that its last frame is held
NAME = re.compile(r'^(?P<template>[a-z_]+)~(?P<look>[a-z]+)~(?P<sig>[0-9a-f]{12})~(?P<colors>[a-z+]+)~(?P<quality>[a-z_]+)~'
                  r'(?P<frames>\d+)~(?P<uid>[0-9a-f]{8})\.zip$')


# ---------------------------------------------------------------- what a shot shows

def _plain(value):
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def signature(shot):
    """The parameters and starting state that change the picture (not overlay-only values such as volumes)."""
    template = shot['template']
    family = P.CATALOGUE[template].get('family')
    skip = OVERLAY_ONLY.get(template, set())
    params = {k: _plain(v) for k, v in sorted((shot.get('params') or {}).items()) if k not in skip}
    state = {k: _plain((shot.get('state') or {}).get(k)) for k in STATE_KEYS.get(family, ())}
    if 'plate_cols' in state and not state['plate_cols']:
        state['plate_color'] = None                         # an empty plate looks the same whatever it held before
    return {'version': VERSION, 'template': template, 'params': params, 'state': state}


def sig_hash(shot):
    return hashlib.sha1(json.dumps(signature(shot), sort_keys=True).encode()).hexdigest()[:12]


def colours(shot):
    """The liquid colours on screen ('none' for scenes without liquids): never substituted, they carry continuity."""
    p, st = shot.get('params') or {}, shot.get('state') or {}
    found = {p[k] for k in ('stock_color', 'buffer_color', 'color') if p.get(k)}
    if st.get('plate_cols') and st.get('plate_color'):
        found.add(st['plate_color'])
    return '+'.join(sorted(found)) or 'none'


def clip_name(shot, quality, frames, uid=None):
    uid = uid or os.urandom(4).hex()
    return f"{shot['template']}~{shot['look']}~{sig_hash(shot)}~{colours(shot)}~{quality}~{frames}~{uid}.zip"


def parse(name):
    m = NAME.match(name)
    if not m:
        return None
    rec = m.groupdict()
    rec['frames'] = int(rec['frames'])
    rec['name'] = name
    return rec


# ---------------------------------------------------------------- choosing and retiming

def choose(shot, records, quality, used=(), approximate=True):
    """Best clip for a shot, or (None, reason).

    1. The same scene: same template, same picture-changing parameters and starting state; the shot's look first,
       then the same scene in another look.
    2. With `approximate`: the same template with the same liquid colours, other details differing (a count, a
       number of taps); reported as approximate so the exact scene can be rendered for the next version.
    Never a clip of lower quality, never other colours. Among equals: not used yet in this video, then the length
    closest to the shot's."""
    need = QUALITY_RANK.get(quality, 2)
    sig, frames = sig_hash(shot), shot['frames']
    usable = [r for r in records if r['template'] == shot['template'] and QUALITY_RANK.get(r['quality'], -1) >= need]

    def rank(r):
        return (r['look'] != shot['look'], r['name'] in used, abs(r['frames'] - frames) / max(1, frames),
                -QUALITY_RANK.get(r['quality'], 0))
    same = [r for r in usable if r['sig'] == sig]
    if same:
        best = min(same, key=rank)
        return best, ('exact' if best['look'] == shot['look'] else f"same scene, {best['look']} look")
    close = [r for r in usable if r.get('colors') == colours(shot)] if approximate else []
    if close:
        return min(close, key=rank), 'approximate: same kind of scene, some details differ'
    return None, 'not in the library'


def frame_map(have, need, slowest=SLOWEST):
    """Source frame (0-based) for each of `need` output frames: the clip sped up or slowed down to fit, slowed by at most
    `slowest`, then holding its last frame. Returns (mapping, frames that play before the hold)."""
    play = need if need <= have * slowest else round(have * slowest)
    mapping = [min(have - 1, int(j * have / play)) for j in range(play)]
    return mapping + [have - 1] * (need - play), play


def retime_meta(meta, have, need, mapping, play):
    """meta.json of a `have`-frame clip -> the same facts on the `need`-frame timeline."""
    out = {}
    for key, value in meta.items():
        if isinstance(value, list) and len(value) == have and key not in ('phases',):
            out[key] = [value[i] for i in mapping]
        elif key == 'phases':
            out[key] = [{k: ([min(need, round(x * play / have)) for x in v] if isinstance(v, list) else v)
                         for k, v in ph.items()} for ph in value]
        else:
            out[key] = value
    out['scale'] = round(float(meta.get('scale', 1.0)) * play / have, 4)
    out['frames'] = need
    return out


def place(clip_dir, shot, dest):
    """Retime a clip folder (f_####.jpg|png + meta.json) into dest as exactly shot['frames'] frames."""
    frames = sorted(p for p in Path(clip_dir).iterdir() if re.match(r'f_\d+\.(jpg|png)$', p.name))
    if not frames:
        raise FileNotFoundError(f'No frames in clip {clip_dir}')
    have, need = len(frames), shot['frames']
    mapping, play = frame_map(have, need)
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for j, i in enumerate(mapping):
        target = dest / f'f_{j + 1:04d}{frames[i].suffix}'
        try:
            os.link(frames[i], target)                  # same disk: no copy
        except OSError:
            shutil.copyfile(frames[i], target)
    meta_path = Path(clip_dir) / 'meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
    meta = retime_meta(meta, have, need, mapping, play)
    meta.update(step=shot['step'], id=shot['id'], template=shot['template'])
    (dest / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return {'clip_frames': have, 'speed': round(have / play, 3), 'held': need - play}


# ---------------------------------------------------------------- storage

def video_key(text):
    """8 hex characters identifying one script: clips made for it are reused only when that script is made again,
    so a new script never looks like an old video."""
    return hashlib.sha1(' '.join(str(text).split()).encode('utf-8')).hexdigest()[:8]


def pack(shot, frames_dir, quality, dest_folder, jpeg_quality=95, uid=None):
    """Zip a rendered shot as a clip (frames as JPEG, meta.json, clip.json). Returns the zip path."""
    frames_dir = Path(frames_dir)
    frames = sorted(p for p in frames_dir.iterdir() if re.match(r'f_\d+\.(jpg|png)$', p.name))
    name = clip_name(shot, quality, len(frames), uid)
    path = Path(dest_folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:          # JPEG frames do not compress further
        for j, f in enumerate(frames):
            target = f'f_{j + 1:04d}.jpg'
            if f.suffix == '.jpg':
                z.write(f, target)
            else:
                from PIL import Image
                buf = io.BytesIO()
                with Image.open(f) as im:
                    im.convert('RGB').save(buf, 'JPEG', quality=jpeg_quality, subsampling=0)
                z.writestr(target, buf.getvalue())
        meta = frames_dir / 'meta.json'
        if meta.exists():
            z.write(meta, 'meta.json')
        z.writestr('clip.json', json.dumps(dict(signature(shot), look=shot['look'], quality=quality,   # no script text
                                                frames=len(frames), created=time.strftime('%Y-%m-%d %H:%M:%S')),
                                           indent=2))
    return path


def unpack(zip_path, dest):
    dest = Path(dest)
    if dest.exists():                                       # never mix a clip's frames with an earlier clip's
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if not re.match(r'^(f_\d+\.jpg|meta\.json|clip\.json)$', info.filename):
                raise ValueError(f'Unexpected file in clip {zip_path}: {info.filename}')
        z.extractall(dest)
    return dest


class FolderLibrary:
    """Clips as zips in one folder (a local folder, or a Google Drive folder synced to this computer)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def records(self):
        return [r for r in (parse(p.name) for p in self.folder.glob('*.zip')) if r]

    def fetch(self, record, dest):
        return unpack(self.folder / record['name'], dest)

    def put(self, zip_path):
        target = self.folder / Path(zip_path).name
        if Path(zip_path).resolve() != target.resolve():
            shutil.copyfile(zip_path, target)


class DriveLibrary:
    """Clips in FOLDER under the Studio's Shared Drive output folder, with a local download cache."""

    def __init__(self, store, parent_id, cache):
        self.store, self.cache = store, Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        found = [f for f in store.children(parent_id)
                 if f['name'] == FOLDER and f.get('mimeType') == 'application/vnd.google-apps.folder']
        self.folder_id = found[0]['id'] if found else store.folder(parent_id, FOLDER)
        self.ids = {}

    def records(self):
        out = []
        for f in self.store.children(self.folder_id):
            rec = parse(f['name'])
            if rec:
                self.ids[rec['name']] = f['id']
                out.append(rec)
        return out

    def fetch(self, record, dest, keep_bytes=3 * 1024 ** 3):
        local = self.cache / record['name']
        if not local.exists():
            part = local.with_suffix('.part')
            self.store.download(self.ids[record['name']], part)
            part.replace(local)
            cached = sorted(self.cache.glob('*.zip'), key=lambda p: p.stat().st_mtime, reverse=True)
            total = 0
            for p in cached:                                # keep the server's disk in check: newest clips stay
                total += p.stat().st_size
                if total > keep_bytes and p != local:
                    p.unlink(missing_ok=True)
        else:
            local.touch()
        return unpack(local, dest)

    def put(self, zip_path):
        self.store.upload(zip_path, self.folder_id)


# ---------------------------------------------------------------- using it in a job

def fill(library, plan, renders, quality, log=print, key=None):
    """Place a library clip for every shot that has one. Returns {shot id: details}; shots not in the result need
    rendering. With `key` (video_key of the script), only clips made for that same script are used, exactly."""
    records = library.records()
    if key:
        records = [r for r in records if r['uid'] == key]
    log(f'Saved scenes for this script: {len(records)}' if key else f'Scene library: {len(records)} clips')
    renders, placed, used = Path(renders), {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for shot in plan['steps']:
            record, match = choose(shot, records, quality, used, approximate=not key)
            if not record:
                continue
            # One folder per clip: clips of one script share their uid, and placed frames are hard links into it.
            clip_dir = library.fetch(record, Path(tmp) / Path(record['name']).stem)
            info = place(clip_dir, shot, renders / f"step-{shot['id']}")
            used.add(record['name'])
            placed[shot['id']] = dict(info, clip=record['name'], match=match)
    log(f"Scene library: {len(placed)} of {len(plan['steps'])} shots ready"
        + (f", {len(plan['steps']) - len(placed)} to render" if len(placed) < len(plan['steps']) else ''))
    return placed


def add(library, plan, renders, quality, results, log=print, key=None):
    """Store every fully rendered shot as a clip, so the next video that needs it is assembled without a GPU."""
    added = []
    done = {r['id'] for r in results if r.get('code') == 0}
    with tempfile.TemporaryDirectory() as tmp:
        for shot in plan['steps']:
            frames_dir = Path(renders) / f"step-{shot['id']}"
            if shot['id'] not in done or not frames_dir.exists():
                continue
            n = len([p for p in frames_dir.iterdir() if re.match(r'f_\d+\.(jpg|png)$', p.name)])
            if n < shot['frames']:
                continue
            try:
                library.put(pack(shot, frames_dir, quality, tmp, uid=key))
                added.append(shot['id'])
            except Exception as problem:                     # the video is fine without it; next time renders again
                log(f"Could not add shot {shot['id']} to the scene library ({problem})")
    if added:
        log(f'Scene library: added {len(added)} new clips')
    return added
