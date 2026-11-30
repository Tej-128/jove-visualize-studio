"""Assemble rendered 3D shots into the narrated video: MP4 + Premiere project (FCP7 XML) + editable package.

Inputs: a validated scene plan with frames assigned (plan.py), RENDERS/step-NN/f_####.(png|jpg) + meta.json from the
engine, and the narration track. Tracks: V1 shots with 12-frame cross dissolves and a fade to black, V2 step titles,
V3 information overlays (drawn here from the plan's overlay list and the engine's per-frame facts), A1 narration.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as E
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS, W, H = 30, 1920, 1080
FADE_OUT = 15
PURPLE, INK = (104, 76, 222), (24, 24, 48)
FONTS = {True: ('C:/Windows/Fonts/segoeuib.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf', 'DejaVuSans-Bold.ttf'),
         False: ('C:/Windows/Fonts/segoeui.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', 'DejaVuSans.ttf')}
_font_cache = {}


def cpu_budget():
    """Cores this process can really use: a hosted app sees every core of its machine but its container quota allows
    only a few, and ffmpeg sizes its threads, and with them its frame buffers, by the cores it sees."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                                  # Windows and macOS
        n = os.cpu_count() or 2
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()[:2]
        if quota != 'max':
            n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


# The final video decodes every shot, title and overlay at once: with a thread per core it took 2.3 GB on a 16-core
# laptop, with two threads 1.2 GB. The free Studio host allows about 2.7 GB for everything, so ffmpeg stays at four.
THREADS = str(max(1, min(4, cpu_budget())))


def font(size, bold=True):
    key = (size, bold)
    if key not in _font_cache:
        for path in FONTS[bold]:
            try:
                _font_cache[key] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        else:
            _font_cache[key] = ImageFont.load_default(size)
    return _font_cache[key]


# ---------------------------------------------------------------- drawing primitives

def shadowed(layer, box, radius, alpha, fill):
    """Rounded box with a soft drop shadow. Only a small patch around the box is blurred (fast)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    m = 28
    patch = Image.new('RGBA', (x1 - x0 + 2 * m, y1 - y0 + 2 * m), (0, 0, 0, 0))
    ImageDraw.Draw(patch).rounded_rectangle((m + 3, m + 7, m + 3 + x1 - x0, m + 7 + y1 - y0), radius=radius,
                                            fill=(10, 10, 40, int(60 * alpha)))
    patch = patch.filter(ImageFilter.GaussianBlur(9))
    dx, dy = x0 - m, y0 - m
    left, top = max(0, -dx), max(0, -dy)
    right, bottom = min(patch.width, W - dx), min(patch.height, H - dy)
    if right > left and bottom > top:
        layer.alpha_composite(patch.crop((left, top, right, bottom)), (dx + left, dy + top))
    ImageDraw.Draw(layer).rounded_rectangle(box, radius=radius, fill=fill[:3] + (int(fill[3] * alpha),))
    return layer


def title_card(layer, step, text, alpha=1.0, rise=0.0):
    """JoVE-style rounded title card: purple step badge and dark title on white, soft shadow, top left."""
    f, bf = font(44), font(34)
    pad, badge = 28, 64
    cw, ch = pad + badge + 22 + int(f.getlength(text)) + pad + 8, badge + 40
    x, y = 72, int(64 + rise)
    layer = shadowed(layer, (x, y, x + cw, y + ch), 26, alpha, (255, 255, 255, 242))
    d = ImageDraw.Draw(layer)
    bx, by = x + pad, y + 20
    d.ellipse((bx, by, bx + badge, by + badge), fill=PURPLE + (int(255 * alpha),))
    d.text((bx + badge / 2, by + badge / 2), str(step), font=bf, fill=(255, 255, 255, int(255 * alpha)), anchor='mm')
    d.text((bx + badge + 22, y + ch / 2), text, font=f, fill=INK + (int(255 * alpha),), anchor='lm')
    return layer


def pill_size(text, size=34, sub=None):
    f, sf = font(size), font(int(size * 0.62), bold=False)
    tw = max(int(f.getlength(text)), int(sf.getlength(sub)) if sub else 0)
    return tw + int(size * 1.2), int(size * 1.55) + (int(size * 0.8) if sub else 0)


def pill(layer, cx, cy, text, alpha=1.0, size=34, accent=False, sub=None):
    """Rounded label centred at (cx, cy) in pixels; accent = purple fill with white text. Kept inside the frame."""
    if alpha <= 0.01 or not text:
        return layer
    w, h = pill_size(text, size, sub)
    cx = max(40 + w / 2, min(W - 40 - w / 2, cx))
    cy = max(40 + h / 2, min(H - 40 - h / 2, cy))
    box = (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))
    fill = PURPLE + (240,) if accent else (255, 255, 255, 240)
    layer = shadowed(layer, box, int(min(h, size * 1.55) / 2), alpha, fill)
    d = ImageDraw.Draw(layer)
    ink = (255, 255, 255) if accent else PURPLE
    ty = cy - (size * 0.4 if sub else 0)
    d.text((cx, ty), text, font=font(size), fill=ink + (int(255 * alpha),), anchor='mm')
    if sub:
        d.text((cx, cy + size * 0.55), sub, font=font(int(size * 0.62), bold=False),
               fill=(INK if not accent else (255, 255, 255)) + (int(230 * alpha),), anchor='mm')
    return layer


def fade(f, n, start=0, length=None, ramp=10):
    end = n if length is None else start + length
    return max(0.0, min(1.0, (f - start) / ramp, (end - f) / ramp))


def card(layer, x, y, w, h, alpha):
    return shadowed(layer, (x, y, x + w, y + h), 26, alpha, (255, 255, 255, 238))


def screen(p):
    return p[0] * W, (1 - p[1]) * H


def at(meta, key, k):
    seq = meta.get(key) or []
    return seq[min(k, len(seq) - 1)] if seq else None


# ---------------------------------------------------------------- panels

def climb_graph(layer, meta, i, alpha):
    """Live panel: observation timer, flies above the line, and the count drawn as a rising line graph."""
    if alpha <= 0.01:
        return layer
    x, y, w, h = W - 520, 170, 448, 400
    total = meta.get('total', 20)
    layer = card(layer, x, y, w, h, alpha)
    d = ImageDraw.Draw(layer)
    ink = lambda c, a=255: c + (int(a * alpha),)
    d.text((x + 28, y + 26), f"Flies above {meta.get('mark_cm', 8):g} cm", font=font(30), fill=ink(INK))
    d.text((x + 28, y + 66), f"{meta['above'][i]} / {total}", font=font(64), fill=ink(PURPLE))
    secs = meta['seconds'][i]
    d.text((x + w - 28, y + 40), f'0:{int(secs):02d}', font=font(40), fill=ink(INK), anchor='ra')
    d.text((x + w - 28, y + 88), 'seconds', font=font(22, bold=False), fill=ink(INK, 170), anchor='ra')
    gx, gy, gw, gh = x + 34, y + 170, w - 68, h - 205
    d.line((gx, gy + gh, gx + gw, gy + gh), fill=ink(INK, 120), width=2)
    d.line((gx, gy, gx, gy + gh), fill=ink(INK, 120), width=2)
    s0, s1 = meta['seconds'][0], meta['seconds'][-1]
    pts = [(gx + gw * (meta['seconds'][j] - s0) / max(1e-6, s1 - s0), gy + gh - gh * meta['above'][j] / max(1, total))
           for j in range(0, i + 1)]
    if len(pts) > 1:
        d.line(pts, fill=ink(PURPLE), width=5, joint='curve')
    if pts:
        px, py = pts[-1]
        d.ellipse((px - 8, py - 8, px + 8, py + 8), fill=ink(PURPLE))
    return layer


def step_guide(layer, ph, frame, alpha, heading, rows):
    """Numbered guide for a multi-part action; the part happening now is highlighted. rows: (key, text) with ph[key] =
    (first, last) frame of that part."""
    if alpha <= 0.01:
        return layer
    x, y, w, rh = W - 640, 170, 568, 92
    layer = card(layer, x, y, w, 62 + rh * len(rows), alpha)
    d = ImageDraw.Draw(layer)
    d.text((x + 28, y + 22), heading, font=font(30), fill=PURPLE + (int(255 * alpha),))
    for r, (key, text) in enumerate(rows):
        a0, a1 = ph[key]
        extra = (ph['back'][1] - ph['back'][0]) if (key == rows[-1][0] and 'back' in ph) else 0
        on = a0 <= frame < a1 + extra
        done = frame >= a1 and not on
        ry = y + 66 + r * rh
        if on:
            d.rounded_rectangle((x + 14, ry, x + w - 14, ry + rh - 10), radius=20, fill=PURPLE + (int(235 * alpha),))
        cx, cy = x + 58, ry + (rh - 10) / 2
        d.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=((255, 255, 255) if on else PURPLE) + (int(255 * alpha),))
        d.text((cx, cy), str(r + 1), font=font(28), fill=(PURPLE if on else (255, 255, 255)) + (int(255 * alpha),), anchor='mm')
        col = (255, 255, 255) if on else (INK if not done else (130, 130, 150))
        d.text((x + 100, cy), text, font=font(30), fill=col + (int(255 * alpha),), anchor='lm')
    return layer


def tube_bars(layer, counts, heading, caption, alpha, heading_accent=False, at_xy=(W - 600, 160), h=380):
    """Mini bar chart of counts per tube (1..n); `at_xy` is the card's top-left corner, h its height."""
    if alpha <= 0.01:
        return layer
    (x, y), w = at_xy, 528
    layer = card(layer, x, y, w, h, alpha)
    d = ImageDraw.Draw(layer)
    d.text((x + 28, y + 22), heading, font=font(34), fill=(PURPLE if heading_accent else INK) + (int(255 * alpha),))
    d.text((x + 28, y + 68), caption, font=font(22, bold=False), fill=INK + (int(170 * alpha),))
    bx, by, bw, bh = x + 36, y + 142, w - 72, h - 202   # the top 24 px stay free for the tallest bar's number
    top = max(6, max(counts) if counts else 1)
    slot = bw / max(1, len(counts))
    for i, c in enumerate(counts):
        hgt = bh * c / top
        x0, x1 = bx + i * slot + slot * 0.18, bx + (i + 1) * slot - slot * 0.18
        if hgt > 0.5:
            d.rounded_rectangle((x0, by + bh - hgt, x1, by + bh), radius=8, fill=PURPLE + (int(230 * alpha),))
        if c >= 0.5:
            d.text(((x0 + x1) / 2, by + bh - hgt - 8), str(int(round(c))), font=font(22), fill=INK + (int(255 * alpha),), anchor='md')
        d.text(((x0 + x1) / 2, by + bh + 12), str(i + 1), font=font(24), fill=INK + (int(200 * alpha),), anchor='ma')
    d.line((bx, by + bh, bx + bw, by + bh), fill=INK + (int(110 * alpha),), width=2)
    return layer


# ---------------------------------------------------------------- overlay kinds (plan-driven)

def ov_group_labels(layer, o, step, f, n, k, meta):
    pts = at(meta, 'label_xy', k)
    if not pts:
        return layer
    names = meta.get('labels') or []
    text = o.get('text') or f"{meta.get('per_group', '')} flies".strip()
    a = fade(f, n, int(n * 0.72))
    for g, p in enumerate(pts):
        x, y = screen(p)
        layer = pill(layer, x, y + 175, text, a, 30, sub=names[g] if g < len(names) else None)
    return layer


def ov_measure_label(layer, o, step, f, n, k, meta):
    pts = at(meta, 'label_xy', k)
    if not pts:
        return layer
    x, y = screen(pts[0])
    return pill(layer, x + 95, y, o.get('text') or f"{meta.get('mark_cm', 8):g} cm", fade(f, n, int(n * 0.76)), 34, accent=True)


def ov_note(layer, o, step, f, n, k, meta):
    text = o.get('text') or meta.get('label') or ''
    if not text:
        return layer
    w, _ = pill_size(text, 30)
    return pill(layer, W - 72 - w / 2, H - 130, text, fade(f, n, int(n * 0.68)), 30)


def ov_counter_graph(layer, o, step, f, n, k, meta):
    if not meta.get('above'):
        return layer
    return climb_graph(layer, meta, min(k, len(meta['above']) - 1), fade(f, n, 4))


def ov_step_guide(layer, o, step, f, n, k, meta):
    if not meta.get('phases'):
        return layer
    rows = (('climb', 'Climbers reach the distal tube'), ('slide', 'Slide them over the next tube'),
            ('tap', 'Tap them down into it'))
    return step_guide(layer, meta['phases'][0], k + 1, fade(f, n, 4), f"Trial 1 of {meta.get('total', 7)}", rows)


def ov_distribution_bars(layer, o, step, f, n, k, meta):
    occ = at(meta, 'occupancy', k)
    if occ is None:
        return layer
    trial = at(meta, 'trial', k)
    return tube_bars(layer, occ, f"Trial {trial} of {meta.get('total', 7)}", o.get('text') or 'Flies in each tube',
                     fade(f, n, 4))


def ov_score_counts(layer, o, step, f, n, k, meta):
    if not meta.get('counts'):
        return layer
    s = float(meta.get('scale', 1.0))
    pts = at(meta, 'label_xy', k)
    for i, (p, c) in enumerate(zip(pts, meta['counts'])):
        x, y = screen(p)
        start = round((41 + 13 * i) * s)                     # each count appears as the camera passes its tube
        layer = pill(layer, x, y - 40, str(c), fade(f, n, start, round(165 * s) - start), 30, sub=f'score {i + 1}')
    grow = min(1.0, max(0.0, (f - 165 * s) / (30 * s)))
    return tube_bars(layer, [c * grow for c in meta['counts']], o.get('text') or 'Locomotor score',
                     o.get('sub') or f"Score = tubes reached (1 to {len(meta['counts'])})", fade(f, n, round(160 * s)),
                     heading_accent=True, at_xy=(W - 600, 40), h=344)   # top right, clear of the title and the tubes


def ov_value_label(layer, o, step, f, n, k, meta):
    """A purple label under a tracked object (anchor_xy, or anchor2_xy with at='second'): volumes, concentrations."""
    pts = at(meta, 'anchor2_xy' if o.get('at') == 'second' else 'anchor_xy', k)
    text = o.get('text') or (f"{meta['volume_ul']:g} µL per well" if meta.get('volume_ul') else '')
    if not pts or not text:
        return layer
    x, y = screen(pts[0])
    return pill(layer, x, y + 90, text, fade(f, n, int(n * 0.3)), 32, accent=True, sub=o.get('sub') or None)


def ov_counter(layer, o, step, f, n, k, meta):
    """Repetition counter, top right: 'Wash 2 of 4' with the per-repeat volume underneath."""
    cyc = at(meta, 'cycle', k)
    if cyc is None:
        return layer
    alpha = fade(f, n, 4)
    if alpha <= 0.01:
        return layer
    total = meta.get('total', 1)
    x, y, w, h = W - 520, 170, 448, 200
    layer = card(layer, x, y, w, h, alpha)
    d = ImageDraw.Draw(layer)
    d.text((x + 28, y + 24), o.get('text') or 'Wash', font=font(30), fill=INK + (int(255 * alpha),))
    d.text((x + 28, y + 66), f'{cyc} of {total}', font=font(64), fill=PURPLE + (int(255 * alpha),))
    sub = o.get('sub') or (f"{meta['volume_ul']:g} µL per well" if meta.get('volume_ul') else '')
    d.text((x + 28, y + 150), sub, font=font(24, bold=False), fill=INK + (int(190 * alpha),))
    for i in range(total):                                   # progress dots
        cx = x + w - 40 - (total - 1 - i) * 30
        filled = i < cyc
        d.ellipse((cx - 9, y + 40 - 9, cx + 9, y + 40 + 9), fill=(PURPLE if filled else (220, 220, 232)) + (int(255 * alpha),))
    return layer


def ov_condition(layer, o, step, f, n, k, meta):
    """Time and temperature card, top right, with a clock whose hand sweeps while time passes."""
    duration = o.get('text') or meta.get('duration') or ''
    temperature = o.get('sub') or meta.get('temperature') or ''
    if not duration and not temperature:
        return layer
    alpha = fade(f, n, int(n * 0.2))
    if alpha <= 0.01:
        return layer
    rows = [r for r in (('clock', duration), ('thermo', temperature)) if r[1]]
    size = 40                                               # the card grows to fit its text ("Overnight incubation")
    widest = max(font(size).getlength(text) for _, text in rows)
    if widest > 640:                                        # and very long text gets smaller type, not a huge card
        size = max(28, int(size * 640 / widest))
        widest = max(font(size).getlength(text) for _, text in rows)
    w = max(488, int(widest) + 168)
    x, y = W - 72 - w, 170
    h = 40 + 96 * len(rows)
    layer = card(layer, x, y, w, h, alpha)
    d = ImageDraw.Draw(layer)
    ink = lambda c, a=255: c + (int(a * alpha),)
    sweep = at(meta, 'clock', k) or 0.0
    for r, (icon, text) in enumerate(rows):
        cy = y + 20 + 48 + r * 96
        cx = x + 64
        if icon == 'clock':
            d.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), outline=ink(PURPLE), width=6)
            a = -math.pi / 2 + 2 * math.pi * sweep * 3
            d.line((cx, cy, cx + 20 * math.cos(a), cy + 20 * math.sin(a)), fill=ink(PURPLE), width=5)
            d.line((cx, cy, cx, cy - 14), fill=ink(PURPLE), width=5)
        else:
            d.rounded_rectangle((cx - 9, cy - 32, cx + 9, cy + 12), radius=9, outline=ink(PURPLE), width=5)
            d.ellipse((cx - 17, cy + 6, cx + 17, cy + 40), fill=ink(PURPLE))
            d.rectangle((cx - 3, cy - 10, cx + 3, cy + 14), fill=ink(PURPLE))
        d.text((x + 120, cy), text, font=font(size), fill=ink(INK), anchor='lm')
    return layer


def ov_point_labels(layer, o, step, f, n, k, meta):
    """Short labels above marked points on a plate (IA, T, S), following them as the camera moves."""
    pts = at(meta, 'label_xy', k)
    names = meta.get('labels') or []
    if not pts or not names:
        return layer
    xy = [screen(p) for p in pts]
    gap = min((math.dist(a, b) for i, a in enumerate(xy) for b in xy[i + 1:]), default=W)
    alpha = fade(f, n, int(n * 0.15)) * min(1.0, max(0.0, (gap - 90) / 60))   # fade in as the camera closes in
    if alpha <= 0.01:
        return layer
    for p, (x, y), name in zip(pts, xy, names):
        if not (0.03 <= p[0] <= 0.97 and 0.08 <= p[1] <= 0.97):   # off screen or under the title
            continue
        layer = pill(layer, x, y - 62, name, alpha, 32, accent=name == o.get('at'))
    return layer


OVERLAYS = dict(group_labels=ov_group_labels, measure_label=ov_measure_label, note=ov_note,
                counter_graph=ov_counter_graph, step_guide=ov_step_guide, distribution_bars=ov_distribution_bars,
                score_counts=ov_score_counts, value_label=ov_value_label, counter=ov_counter, condition=ov_condition,
                point_labels=ov_point_labels)


def overlay_frame(step, f, n, meta, left):
    """Information overlay for frame f of the step's visible span (shot frame = f + left)."""
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    k = f + left
    for o in step.get('overlays') or []:
        draw = OVERLAYS.get(o.get('kind'))
        if draw:
            layer = draw(layer, o, step, f, n, k, meta)
    return layer


# ---------------------------------------------------------------- media

def encoder(ffmpeg, dest, alpha=False, preset='medium'):
    args = [ffmpeg, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba' if alpha else 'rgb24', '-s', f'{W}x{H}',
            '-r', str(FPS), '-i', '-']
    args += ['-threads', THREADS]
    args += ['-c:v', 'qtrle', '-pix_fmt', 'argb', str(dest)] if alpha else [
        '-c:v', 'libx264', '-preset', preset, '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)]
    return subprocess.Popen(args, stdin=subprocess.PIPE)


def frame_pattern(frames_dir):
    for ext in ('png', 'jpg'):
        if list(frames_dir.glob(f'f_*.{ext}')):
            return frames_dir / f'f_%04d.{ext}', len(list(frames_dir.glob(f'f_*.{ext}')))
    raise FileNotFoundError(f'No rendered frames in {frames_dir}')


def encode_shot(ffmpeg, frames_dir, dest, length, preset='medium'):
    """Frame sequence at render size -> 1080p H.264, padded (last frame held) or trimmed to exactly `length` frames."""
    pattern, have = frame_pattern(frames_dir)
    pad = max(0, length - have)
    vf = f'scale={W}:{H}:flags=lanczos,unsharp=5:5:0.35' + (f',tpad=stop_mode=clone:stop={pad}' if pad else '')
    subprocess.run([ffmpeg, '-v', 'error', '-y', '-threads', THREADS, '-framerate', str(FPS), '-i', str(pattern),
                    '-vf', vf, '-frames:v', str(length), '-threads', THREADS, '-c:v', 'libx264', '-preset', preset,
                    '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)], check=True)
    return have


def graphic(ffmpeg, dest, n, draw):
    proc = encoder(ffmpeg, dest, alpha=True)
    for f in range(n):
        proc.stdin.write(draw(f).tobytes())
    proc.stdin.close()
    proc.wait()


def preview(out, ffmpeg, timeline, vo, frames, dest, ending=True, preset='medium'):
    args = [ffmpeg, '-v', 'error', '-y', '-filter_complex_threads', THREADS]
    for key in ('shot', 'graphic', 'overlay'):
        for t in timeline:
            args += ['-threads', THREADS, '-i', str(out / t[key])]
    args += ['-i', str(vo)]
    n, d = len(timeline), 2 * 6 / FPS
    chain, prev, acc = [], '[0:v]', timeline[0]['length'] / FPS
    for i in range(1, n):
        chain.append(f"{prev}[{i}:v]xfade=transition=fade:duration={d:.4f}:offset={acc - d:.4f}[x{i}]")
        acc += timeline[i]['length'] / FPS - d
        prev = f'[x{i}]'
    for layer in (1, 2):
        for i, t in enumerate(timeline):
            g = layer * n + i
            chain.append(f"[{g}:v]setpts=PTS+{t['start'] / FPS:.4f}/TB[g{layer}{i}]")
            chain.append(f"{prev}[g{layer}{i}]overlay=0:0:eof_action=pass:enable='between(t,{t['start'] / FPS:.4f},"
                         f"{t['end'] / FPS:.4f})'[o{layer}{i}]")
            prev = f'[o{layer}{i}]'
    if ending:
        chain.append(f"{prev}fade=t=out:st={(frames - FADE_OUT) / FPS:.4f}:d={FADE_OUT / FPS:.4f}[vend]")
        prev = '[vend]'
    chain.append(f"[{3 * n}:a]apad=whole_dur={frames / FPS:.4f}[aend]")
    args += ['-filter_complex', ';'.join(chain), '-map', prev, '-map', '[aend]', '-frames:v', str(frames), '-r', str(FPS),
             '-threads', THREADS, '-c:v', 'libx264', '-preset', preset, '-crf', '17', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
             '-movflags', '+faststart', '-t', f'{frames / FPS:.4f}', str(dest)]
    subprocess.run(args, check=True)


def premiere_xml(out, timeline, vo, frames, name, vo_frames):
    def add(parent, tag, text=None, **attrs):
        node = E.SubElement(parent, tag, **attrs)
        if text is not None:
            node.text = str(text)
        return node

    def rate(parent):
        r = add(parent, 'rate')
        add(r, 'timebase', FPS)
        add(r, 'ntsc', 'FALSE')

    def file_el(fid, path, dur, video=True):
        f = E.Element('file', id=fid)
        add(f, 'name', Path(path).name)
        add(f, 'pathurl', Path(path).resolve().as_uri())
        rate(f)
        add(f, 'duration', dur)
        media = add(f, 'media')
        if video:
            v = add(media, 'video')
            add(v, 'duration', dur)
            sc = add(v, 'samplecharacteristics')
            rate(sc)
            for t, val in [('width', W), ('height', H), ('anamorphic', 'FALSE'), ('pixelaspectratio', 'square'),
                           ('fielddominance', 'none')]:
                add(sc, t, val)
        else:
            a = add(media, 'audio')
            sc = add(a, 'samplecharacteristics')
            add(sc, 'depth', 16)
            add(sc, 'samplerate', 44100)
            add(a, 'channelcount', 1)
        return f

    def dissolve(track, start, end, alignment):
        tr = add(track, 'transitionitem')
        add(tr, 'name', 'Cross Dissolve')
        rate(tr)
        add(tr, 'start', start)
        add(tr, 'end', end)
        add(tr, 'alignment', alignment)
        ef = add(tr, 'effect')
        for tag, val in [('name', 'Cross Dissolve'), ('effectid', 'Cross Dissolve'), ('effectcategory', 'Dissolve'),
                         ('effecttype', 'transition'), ('mediatype', 'video'), ('startratio', 0), ('endratio', 1),
                         ('reverse', 'FALSE')]:
            add(ef, tag, val)

    root = E.Element('xmeml', version='5')
    project = add(root, 'project')
    add(project, 'name', f'{name} - 3D')
    seq = add(add(add(add(project, 'children'), 'bin'), 'children'), 'sequence', id='sequence-3d')
    add(seq, 'name', f'{name} - 3D')
    add(seq, 'duration', frames)
    rate(seq)
    tc = add(seq, 'timecode')
    rate(tc)
    for t, val in [('string', '00:00:00:00'), ('frame', 0), ('displayformat', 'NDF')]:
        add(tc, t, val)
    media = add(seq, 'media')
    video = add(media, 'video')
    sc = add(add(video, 'format'), 'samplecharacteristics')
    rate(sc)
    for t, val in [('width', W), ('height', H), ('anamorphic', 'FALSE'), ('pixelaspectratio', 'square'),
                   ('fielddominance', 'none')]:
        add(sc, t, val)
    v1, v2, v3 = add(video, 'track'), add(video, 'track'), add(video, 'track')
    for t in timeline:
        ci = add(v1, 'clipitem', id=f"shot-{t['id']}")
        add(ci, 'name', f"{t['step']:02} - {t['title']}")
        add(ci, 'enabled', 'TRUE')
        rate(ci)
        for tag, val in [('duration', t['length']), ('start', -1 if t['left'] else t['start']),
                         ('end', -1 if t['right'] else t['end']), ('in', 0), ('out', t['length'])]:
            add(ci, tag, val)
        ci.append(file_el(f"f-shot-{t['id']}", out / t['shot'], t['length']))
        if t['right']:
            dissolve(v1, t['end'] - 6, t['end'] + 6, 'center')
        else:
            dissolve(v1, t['end'] - FADE_OUT, t['end'], 'end-black')
        n = t['end'] - t['start']
        for track, kind, label in ((v2, 'graphic', 'Title'), (v3, 'overlay', 'Info')):
            gi = add(track, 'clipitem', id=f"{kind}-{t['id']}")
            add(gi, 'name', f"{label} {t['id']}")
            add(gi, 'enabled', 'TRUE')
            rate(gi)
            for tag, val in [('duration', n), ('start', t['start']), ('end', t['end']), ('in', 0), ('out', n)]:
                add(gi, tag, val)
            gi.append(file_el(f"f-{kind}-{t['id']}", out / t[kind], n))
        if t['part'] > 1:
            continue
        marker = add(seq, 'marker')
        add(marker, 'name', f"{t['step']:02} {t['title']}")
        add(marker, 'comment', t['text'])
        add(marker, 'in', t['start'])
        add(marker, 'out', t['end'])
    audio = add(media, 'audio')
    add(audio, 'numOutputChannels', 2)
    asc = add(add(audio, 'format'), 'samplecharacteristics')
    add(asc, 'depth', 16)
    add(asc, 'samplerate', 48000)
    ai = add(add(audio, 'track'), 'clipitem', id='narration')
    add(ai, 'name', 'VO - narration')
    add(ai, 'enabled', 'TRUE')
    rate(ai)
    for tag, val in [('duration', vo_frames), ('start', 0), ('end', vo_frames), ('in', 0), ('out', vo_frames)]:
        add(ai, tag, val)
    ai.append(file_el('f-vo', vo, vo_frames, video=False))
    st = add(ai, 'sourcetrack')
    add(st, 'mediatype', 'audio')
    add(st, 'trackindex', 1)
    E.indent(root, space='  ')
    return b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + E.tostring(root, encoding='utf-8')


README = """{title} - 3D animation

{video}
  The finished video: 1920x1080, 30 fps, H.264 with AAC audio, {seconds:.1f} s
  (the narration plus a 3 s hold on the final image before the fade to black).

premiere.xml - the Premiere Pro project (Final Cut Pro 7 XML)
  In Premiere: File > Import > premiere.xml. Tracks:
    V1  3D shots, one per script step, joined by 12-frame cross dissolves, fade to black at the end   (shots/)
    V2  step titles, transparent                                                                       (graphics/)
    V3  information graphics (labels, counts, charts), transparent                                       (overlays/)
    A1  narration                                                                                       (narration.wav)
  Sequence markers hold each step's script text. If this folder is moved, Premiere asks to relink the media:
  point it at this folder.

plan.json - the scene plan the video was built from (edit it and rebuild to change a shot).
timeline.json - frame-accurate edit list.
"""


def assemble(plan, renders, out, narration, ffmpeg=None, preset='medium', only=None):
    """Build the package in `out`. plan: validated, with frames assigned. Returns a summary dict."""
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    renders, out = Path(renders), Path(out)
    for sub in ('shots', 'graphics', 'overlays'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    timeline = []
    steps = [s for s in plan['steps'] if not only or s['step'] in only]
    for s in steps:
        step, sid = s['step'], s.get('id') or f"{s['step']:02}"
        frames_dir = renders / f'step-{sid}'
        meta = json.loads((frames_dir / 'meta.json').read_text(encoding='utf-8')) if (frames_dir / 'meta.json').exists() else {}
        length = s['frames'] + s['hold']
        shot = f'shots/step-{sid}.mp4'
        have = encode_shot(ffmpeg, frames_dir, out / shot, length, preset)
        n = s['end'] - s['start']
        cache = {}

        first, last = s.get('part', 1) == 1, s.get('part', 1) == s.get('parts', 1)

        def title_frame(f, step=step, title=s['title'], n=n, cache=cache, first=first, last=last):
            fin = min(1.0, f / 12) if first else 1.0           # a two-shot step keeps its title on screen across the cut
            fout = min(1.0, max(0.0, (n - f) / 9)) if last else 1.0
            key = (round(fin * fout, 3), round((1 - fin) * 24, 1))
            if key not in cache:                    # only the fade-in and fade-out frames differ
                cache[key] = np.asarray(title_card(Image.new('RGBA', (W, H), (0, 0, 0, 0)), step, title, *key), dtype=np.uint8)
            return cache[key]

        graphic(ffmpeg, out / f'graphics/title-{sid}.mov', n, title_frame)
        graphic(ffmpeg, out / f'overlays/info-{sid}.mov', n,
                lambda f, s=s, n=n, meta=meta: np.asarray(overlay_frame(s, f, n, meta, s['left']), dtype=np.uint8))
        timeline.append(dict(step=step, id=sid, part=s.get('part', 1), parts=s.get('parts', 1), title=s['title'],
                             text=s['text'], template=s['template'], start=s['start'], end=s['end'], left=s['left'],
                             right=s['right'], length=length, rendered=have, shot=shot,
                             graphic=f'graphics/title-{sid}.mov', overlay=f'overlays/info-{sid}.mov'))
        print(f"step {step}: {n / FPS:.2f}s, shot {length} frames ({have} rendered), '{s['title']}'", flush=True)
    vo = out / 'narration.wav'
    if Path(narration).resolve() != vo.resolve():
        shutil.copyfile(narration, vo)
    if only:
        first = timeline[0]['start'] - timeline[0]['left']
        for t in timeline:
            t['start'] -= first
            t['end'] -= first
        frames = timeline[-1]['end'] + timeline[-1]['right']
        part = out / 'narration-part.wav'
        subprocess.run([ffmpeg, '-v', 'error', '-y', '-ss', f'{max(0, first) / FPS:.3f}', '-t', f'{frames / FPS:.3f}', '-i',
                        str(vo), '-af', 'apad', '-t', f'{frames / FPS:.3f}', str(part)], check=True)
        vo_used = part
    else:
        frames, vo_used = plan['frames'], vo
    name = plan.get('title') or 'Protocol'
    video_name = f"{safe_name(name)} - 3D.mp4"
    ending = timeline[-1]['step'] == plan['steps'][-1]['step']
    preview(out, ffmpeg, timeline, vo_used, frames, out / 'preview.mp4', ending, preset)
    (out / 'timeline.json').write_text(json.dumps({'fps': FPS, 'frames': frames, 'steps': timeline}, indent=2), encoding='utf-8')
    (out / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    summary = dict(frames=frames, seconds=round(frames / FPS, 2), steps=len(timeline), video=str(out / 'preview.mp4'))
    if not only:
        (out / 'premiere.xml').write_bytes(premiere_xml(out, timeline, vo, frames, name, plan['narration_frames']))
        shutil.copyfile(out / 'preview.mp4', out / video_name)
        (out / 'README.txt').write_text(README.format(title=name, video=video_name, seconds=frames / FPS), encoding='utf-8')
        package = out / 'editable-package.zip'
        with zipfile.ZipFile(package, 'w', zipfile.ZIP_STORED) as z:
            for path in sorted(out.rglob('*')):
                if path.is_file() and path.name not in ('editable-package.zip', 'preview.mp4', 'narration-part.wav'):
                    z.write(path, path.relative_to(out))
        summary.update(package=str(package), premiere=str(out / 'premiere.xml'), named_video=str(out / video_name))
    return summary


def safe_name(name):
    import re
    return re.sub(r'[^\w\- .]+', '', name).strip()[:80] or 'Protocol'


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('plan', type=Path, help='validated plan with frames (plan-final.json from the job)')
    p.add_argument('renders', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('narration', type=Path)
    p.add_argument('--ffmpeg')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--steps', default='')
    a = p.parse_args()
    only = {int(x) for x in a.steps.split(',') if x.strip()}
    result = assemble(json.loads(a.plan.read_text(encoding='utf-8')), a.renders, a.out, a.narration, a.ffmpeg,
                      'veryfast' if a.fast else 'medium', only or None)
    json.dump(result, sys.stdout, indent=2)
