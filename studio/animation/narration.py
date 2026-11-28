"""Narration clock for 3D videos: one span (start, end seconds) per script step.

Two sources:
* Studio's per-step narration files (ElevenLabs), joined into one track with short pauses between steps.
* One approved voice-over file, split at its longest pauses (as in the Drosophila pilot).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import wave
from pathlib import Path

RATE = 44100


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def duration(ffmpeg, path):
    err = subprocess.run([ffmpeg, '-hide_banner', '-i', str(path)], capture_output=True, text=True).stderr
    m = re.search(r'Duration: (\d+):(\d+):([\d.]+)', err)
    if not m:
        raise ValueError(f'Cannot read the length of {Path(path).name}')
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def split_by_pauses(ffmpeg, vo, count):
    """Split one narration file at its count-1 longest pauses. Returns (spans, total seconds)."""
    probe = subprocess.run([ffmpeg, '-hide_banner', '-i', str(vo), '-af', 'silencedetect=noise=-38dB:d=0.3', '-f', 'null',
                            '-'], capture_output=True, text=True).stderr
    total = duration(ffmpeg, vo)
    starts = [float(x) for x in re.findall(r'silence_start: ([\d.]+)', probe)]
    ends = [float(x) for x in re.findall(r'silence_end: ([\d.]+)', probe)]
    gaps = sorted(((e - s, (s + e) / 2) for s, e in zip(starts, ends) if 0.5 < s and e < total - 0.5), reverse=True)
    cuts = sorted(mid for _, mid in gaps[:count - 1])
    if len(cuts) != count - 1:
        raise ValueError(f'Found {len(cuts)} pauses for {count} steps; the narration cannot be split per step.')
    bounds = [0.0, *cuts, total]
    return [(bounds[i], bounds[i + 1]) for i in range(count)], total


def join_steps(ffmpeg, wavs, dest, lead=0.35, gap=0.5, tail=0.3):
    """Join per-step narration files into one 44.1 kHz mono track with pauses between steps. Each step's span runs
    from the middle of the pause before it to the middle of the pause after it (dissolves sit in the pauses).
    Returns (spans, total seconds)."""
    dest = Path(dest)
    chunks, spans, t = [], [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        def silence(seconds):
            return b'\x00\x00' * int(round(seconds * RATE))

        chunks.append(silence(lead))
        t = lead
        starts, ends = [], []
        for i, src in enumerate(wavs):
            norm = Path(tmp) / f'{i}.wav'
            subprocess.run([ffmpeg, '-v', 'error', '-y', '-i', str(src), '-ac', '1', '-ar', str(RATE), '-sample_fmt', 's16',
                            str(norm)], check=True)
            with wave.open(str(norm), 'rb') as w:
                pcm = w.readframes(w.getnframes())
            starts.append(t)
            chunks.append(pcm)
            t += len(pcm) / 2 / RATE
            ends.append(t)
            if i < len(wavs) - 1:
                chunks.append(silence(gap))
                t += gap
        chunks.append(silence(tail))
        t += tail
    with wave.open(str(dest), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b''.join(chunks))
    for i in range(len(wavs)):
        a = 0.0 if i == 0 else (ends[i - 1] + starts[i]) / 2
        b = t if i == len(wavs) - 1 else (ends[i] + starts[i + 1]) / 2
        spans.append((a, b))
    return spans, t
