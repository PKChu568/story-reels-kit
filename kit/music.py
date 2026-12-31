#!/usr/bin/env python3
"""Synthesise a story's background music and a voice-over test mix.

    .venv/bin/python kit/music.py <story-id>

Reads stories/<id>/{timing.json, music.json, audio/narration.{json,wav}}.
Writes stories/<id>/audio/music.wav and out/<id>/music/.
Needs numpy, soundfile and ffmpeg. No samples or soundfonts are used.

The music is built on a circular timeline exactly as long as the video: notes,
reverb and filters that run past the end wrap to the start, so it loops.
A film that must not loop sets "loop": false in music.json: nothing wraps, and
the last "endFade" seconds (default 0.3) fade out.
A cue may set its own "tempo", and a note may carry extra values after the
instrument (see the instrument, e.g. tuba: muffle, wonk).
Note and section choices belong in music.json, not here.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
ROOT = Path(__file__).resolve().parent.parent
NAMES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6,
         "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
TAU = 2 * np.pi


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


def amp(d):
    return 10 ** (np.asarray(d) / 20)


def midi(name):
    m = re.fullmatch(r"([A-G][#b]?)(-?\d)", name)
    return 12 * (int(m.group(2)) + 1) + NAMES[m.group(1)]


def freq(name):
    return 440.0 * 2 ** ((midi(name) - 69) / 12)


def fades(x, attack, release=0.02):
    a, r = max(1, int(attack * SR)), max(1, int(release * SR))
    shape = (-1,) + (1,) * (x.ndim - 1)
    x[:a] *= (np.sin(np.linspace(0, np.pi / 2, a)) ** 2).reshape(shape)
    x[-r:] *= (np.cos(np.linspace(0, np.pi / 2, r)) ** 2).reshape(shape)
    return x


def pan(mono, p):
    a = (p + 1) * np.pi / 4
    return np.stack([mono * np.cos(a), mono * np.sin(a)], axis=1)


# ---------- instruments (each returns a stereo array) ----------

def musicbox(f, dur, vel, rng):
    decay = 1.5 * (700 / f) ** 0.35
    t = np.arange(int(min(5.0, decay * 3.6) * SR)) / SR
    out = np.zeros_like(t)
    # ratio, level, decay factor: a tine with a few soft inharmonic overtones
    for ratio, level, d in [(1.0, 1.0, 1.0), (1.0017, 0.35, 0.9), (2.0, 0.16, 0.55),
                            (3.01, 0.07, 0.30), (5.4, 0.035 * vel, 0.10)]:
        if f * ratio < 9000:
            out += level * np.sin(TAU * f * ratio * t + rng.uniform(0, TAU)) * np.exp(-t / (decay * d))
    click = rng.standard_normal(int(0.006 * SR))
    click = np.convolve(click, np.ones(10) / 10, "same") * np.linspace(1, 0, len(click)) ** 2
    out[:len(click)] += 0.10 * vel * click
    return pan(fades(out * vel ** 1.3, 0.005, 0.2), np.clip((np.log2(f / 660)) * 0.35, -0.45, 0.45))


def piano(f, dur, vel, rng):
    hold = dur + 0.6
    t = np.arange(int((hold + 0.5) * SR)) / SR
    base = 2.0 * (260 / f) ** 0.45
    bright = 1.6 + 0.9 * (1 - vel)
    out = np.zeros((len(t), 2))
    for side, cents in enumerate((-1.3, 1.3)):  # two slightly detuned strings
        s = np.zeros_like(t)
        for n in range(1, 10):
            fn = f * n * np.sqrt(1 + 0.00025 * n * n) * 2 ** (cents / 1200)
            if fn > 6000:
                break
            d = base / (1 + 0.45 * (n - 1))
            env = 0.65 * np.exp(-t / (d * 0.35)) + 0.35 * np.exp(-t / (d * 1.8))
            s += n ** -bright * np.sin(TAU * fn * t + rng.uniform(0, 0.6)) * env
        out[:, side] += s
        out[:, 1 - side] += 0.45 * s
    thump = rng.standard_normal(int(0.025 * SR))
    thump = np.convolve(thump, np.ones(60) / 60, "same") * np.linspace(1, 0, len(thump)) ** 2
    out[:len(thump)] += (0.5 * vel * thump)[:, None]
    rel = np.where(t > hold, np.exp(-(t - hold) / 0.12), 1.0)
    out *= (rel * vel ** 1.4 * 0.6)[:, None]
    return fades(out, 0.012, 0.05)


def pad(f, dur, vel, rng, attack=1.0, release=1.2):
    t = np.arange(int((dur + release) * SR)) / SR
    out = np.zeros((len(t), 2))
    for cents, p in [(-6.0, -0.8), (0.0, 0.0), (6.0, 0.8)]:
        fd = f * 2 ** ((cents + rng.uniform(-1, 1)) / 1200)
        drift = 0.9 + 0.1 * np.sin(TAU * rng.uniform(0.12, 0.3) * t + rng.uniform(0, TAU))
        s = sum(lv * np.sin(TAU * fd * n * t + rng.uniform(0, TAU))
                for n, lv in [(1, 1.0), (2, 0.28), (3, 0.10), (4, 0.04)])
        out += pan(s * drift, p)
    env = np.ones_like(t)
    a = min(len(t), int(attack * SR))
    env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    tail = t > dur
    env[tail] *= np.cos(np.clip((t[tail] - dur) / release, 0, 1) * np.pi / 2) ** 2
    return out * (env * vel / 2.2)[:, None]


def bass(f, dur, vel, rng):
    t = np.arange(int((dur + 0.8) * SR)) / SR
    s = (np.sin(TAU * f * t) + 0.35 * np.sin(TAU * 2 * f * t) + 0.08 * np.sin(TAU * 3 * f * t))
    s *= np.exp(-t / 2.2) * np.where(t > dur, np.exp(-(t - dur) / 0.2), 1.0)
    return pan(fades(s * vel, 0.04, 0.1), 0.0)


def tick(f, dur, vel, rng):
    """A small wooden clock tick with a pitch: for a pulse, not a melody."""
    t = np.arange(int(0.16 * SR)) / SR
    out = np.sin(TAU * f * t) * np.exp(-t / 0.018) + 0.5 * np.sin(TAU * f * 0.51 * t) * np.exp(-t / 0.03)
    knock = np.convolve(rng.standard_normal(len(t)), np.ones(12) / 12, "same")
    out += 0.8 * knock * np.exp(-t / 0.004)
    return pan(fades(out * vel, 0.002, 0.03), 0.12)


def overtones(t, phase, f, levels, rng):
    """Sum of harmonics 1, 2, 3... of a tone whose running phase (radians) is given."""
    return sum(lv * np.sin(phase * n + rng.uniform(0, TAU))
               for n, lv in enumerate(levels, 1) if lv and f * n < 9000)


def pluck(f, dur, vel, rng):
    """A soft plucked string on a small wooden body."""
    ring = 0.75 * (262 / f) ** 0.4
    t = np.arange(int((min(dur, 3.0) + 0.5) * SR)) / SR
    out = np.zeros_like(t)
    for n in range(1, 12):
        fn = f * n * np.sqrt(1 + 0.00008 * n * n)
        if fn > 6500:
            break
        level = abs(np.sin(np.pi * n * 0.23)) / n ** (2.0 - 0.6 * vel)
        out += level * np.sin(TAU * fn * t + rng.uniform(0, 0.5)) * np.exp(-t / (ring / (1 + 0.55 * (n - 1))))
    wood = np.convolve(rng.standard_normal(len(t)), np.ones(24) / 24, "same")
    out += 0.5 * wood * np.exp(-t / 0.006) + 0.12 * np.sin(TAU * 190 * t) * np.exp(-t / 0.03)
    out *= np.where(t > dur, np.exp(-(t - dur) / 0.09), 1.0)
    return pan(fades(out * vel ** 1.3, 0.004, 0.05), np.clip(np.log2(f / 392) * 0.25, -0.35, 0.35))


def blown(f, dur, vel, rng, cents, scoop, vibrato, attack, release):
    """Running phase and envelope of a blown note: it scoops up to pitch and then wavers."""
    t = np.arange(int((dur + release) * SR)) / SR
    bend = cents - scoop * np.exp(-t / 0.035) + vibrato * np.clip((t - 0.18) / 0.3, 0, 1) * np.sin(TAU * 5.1 * t)
    phase = TAU * f * np.cumsum(2 ** (bend / 1200)) / SR
    env = np.clip(t / attack, 0, 1) ** 1.5 * (0.82 + 0.18 * np.exp(-t / 0.12))
    env *= np.where(t > dur, np.cos(np.clip((t - dur) / release, 0, 1) * np.pi / 2) ** 2, 1.0)
    return t, phase, env


def tuba(f, dur, vel, rng, muffle=0.0, wonk=0.0):
    """Warm low brass. muffle 0..1 is something stuffed down the bell."""
    t, phase, env = blown(f, dur, vel, rng, wonk * rng.uniform(-1, 1), 25 + wonk, 4, 0.05, 0.09)
    cutoff = (380 + 750 * vel) * (1 - 0.8 * muffle)
    levels = [(1 + (f * n / 330) ** 2) ** 0.15 / n ** 0.9 / np.sqrt(1 + (f * n / cutoff) ** 4)
              for n in range(1, 17)]
    out = overtones(t, phase, f, levels, rng)
    air = np.convolve(rng.standard_normal(len(t)), np.ones(40) / 40, "same")
    out += (0.12 + 0.8 * muffle) * air
    return pan(fades(out * env * vel * (1 - 0.45 * muffle), 0.008, 0.03), 0.2)


def brass(f, dur, vel, rng, wonk=8.0, where=0.0):
    """A small village band section: two players who do not quite agree. wonk is in cents."""
    out = None
    for player, side in enumerate((-0.35, 0.35)):
        cents = wonk * (rng.uniform(-0.5, 0.5) + (0.55 if player else -0.55))
        t, phase, env = blown(f, dur, vel, rng, cents, 20 + 2 * wonk, 6, 0.035 + 0.02 * player, 0.08)
        cutoff = 900 + 2400 * vel ** 2
        levels = [1 / n ** 0.75 / np.sqrt(1 + (f * n / cutoff) ** 4) for n in range(1, 15)]
        x = pan(overtones(t, phase, f, levels, rng) * env, np.clip(where + side, -1, 1))
        late = int(player * wonk * 0.0012 * SR)  # the second player comes in a hair late
        x = np.concatenate([np.zeros((late, 2)), x])
        if out is None:
            out = x
        else:
            size = max(len(out), len(x))
            out = sum(np.pad(y, ((0, size - len(y)), (0, 0))) for y in (out, x))
    return fades(out * vel ** 1.3 * 0.6, 0.006, 0.03)


def reed(f, dur, vel, rng, honk=0.0):
    """A woody reed pipe, mostly odd harmonics. honk 0..1 makes it goose-like."""
    t, phase, env = blown(f, dur, vel, rng, 0.0, 15 + 160 * honk, 7, 0.03, 0.07)
    levels = [1.0, 0.04 + 0.5 * honk, 0.45, 0.03 + 0.4 * honk, 0.2 + 0.2 * honk, 0.02 + 0.2 * honk, 0.09]
    out = overtones(t, phase, f, levels, rng)
    return pan(fades(out * env * vel ** 1.3 * 0.7, 0.008, 0.03), -0.2)


def drum(f, dur, vel, rng):
    """A soft hand drum, tuned to the note."""
    t = np.arange(int(0.45 * SR)) / SR
    phase = TAU * f * (t + 0.5 * 0.025 * (1 - np.exp(-t / 0.025)))
    out = np.sin(phase) * np.exp(-t / 0.13) + 0.3 * np.sin(1.59 * phase) * np.exp(-t / 0.06)
    skin = np.convolve(rng.standard_normal(len(t)), np.ones(14) / 14, "same")
    out += 0.9 * skin * np.exp(-t / 0.012)
    return pan(fades(out * vel ** 1.3, 0.002, 0.05), -0.1)


def shaker(f, dur, vel, rng):
    """A small seed shaker. The note only places it in the key."""
    t = np.arange(int(0.11 * SR)) / SR
    grain = np.diff(rng.standard_normal(len(t) + 1))
    grain = np.convolve(grain, np.ones(6) / 6, "same")
    env = np.clip(t / 0.018, 0, 1) * np.exp(-np.maximum(t - 0.018, 0) / 0.022)
    return pan(fades(grain * env * vel, 0.003, 0.02), 0.3)


def breath(f, dur, vel, rng):
    """A tuba player breathing in, and in: air that swells and climbs for the whole length."""
    t = np.arange(int((dur + 0.06) * SR)) / SR
    k = np.clip(t / dur, 0, 1)
    noise = rng.standard_normal(len(t))
    low = np.convolve(noise, np.ones(48) / 48, "same")
    high = np.convolve(noise, np.ones(14) / 14, "same")
    air = (1 - k) * low * 2.2 + k * high
    creak = np.sin(TAU * f * np.cumsum(2 ** (1.0 * k)) / SR)  # climbs an octave
    out = (air * 1.3 + 0.22 * creak) * (0.12 + 0.88 * k ** 1.6)
    return pan(fades(out * vel, 0.1, 0.05), 0.2)


def pop(f, dur, vel, rng):
    """Something stuck coming out of a tube all at once."""
    t = np.arange(int(0.35 * SR)) / SR
    phase = TAU * f * (t + 2.5 * 0.018 * (1 - np.exp(-t / 0.018)))
    out = np.sin(phase) * np.exp(-t / 0.07)
    puff = np.convolve(rng.standard_normal(len(t)), np.ones(8) / 8, "same")
    out += 1.2 * puff * np.exp(-t / 0.014)
    return pan(fades(out * vel, 0.001, 0.05), 0.2)


INSTRUMENTS = {"musicbox": musicbox, "piano": piano, "pad": pad, "bass": bass, "tick": tick,
               "pluck": pluck, "tuba": tuba, "brass": brass, "reed": reed, "drum": drum,
               "shaker": shaker, "breath": breath, "pop": pop}
# played exactly on the written time, with no human jitter: pads, the beat, and picture cues
EXACT = {"pad", "drum", "breath", "pop"}


# ---------- circular processing ----------

def add_wrapped(bus, x, start):
    idx = (int(round(start * SR)) + np.arange(len(x))) % len(bus)
    np.add.at(bus, idx, x)


def eq(x, curve):
    """Zero-phase circular filter; curve maps frequencies to linear gain."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    h = curve(f)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * (h[:, None] if x.ndim == 2 else h), len(x), axis=0)


def bell(f, centre, octaves, gain_db):
    return amp(gain_db * np.exp(-0.5 * (np.log2(np.maximum(f, 1) / centre) / octaves) ** 2))


def highpass(f, fc, order=2):
    r = (f / fc) ** order
    return r / np.sqrt(1 + r * r)


def lowpass(f, fc, order=1):
    return 1 / np.sqrt(1 + (f / fc) ** (2 * order))


def reverb(x, rt60, predelay, seed):
    n = len(x)
    length = int(rt60 * SR)
    t = np.arange(length) / SR
    wet = np.zeros_like(x)
    for ch in range(2):
        rng = np.random.default_rng([seed, 9000, ch])
        noise = rng.standard_normal(length)
        spec = np.fft.rfft(noise)
        f = np.fft.rfftfreq(length, 1 / SR)
        ir = np.zeros(length)
        for lo, hi, scale in [(150, 700, 1.0), (700, 2500, 0.8), (2500, 6000, 0.45)]:
            band = np.fft.irfft(spec * ((f >= lo) & (f < hi)), length)
            ir += band * 10 ** (-3 * t / (rt60 * scale))
        ir = fades(ir, 0.02, 0.1)
        ir /= np.sqrt(np.sum(ir ** 2))
        full = np.zeros(n)
        np.add.at(full, (np.arange(length) + int(predelay * SR)) % n, ir)
        # cross-feed the input so the two sides stay wide but connected
        src = 0.75 * x[:, ch] + 0.25 * x[:, 1 - ch]
        wet[:, ch] = np.fft.irfft(np.fft.rfft(src) * np.fft.rfft(full), n)
    return wet


def smooth_circular(x, seconds):
    k = max(1, int(seconds * SR))
    ext = np.concatenate([x[-k:], x, x[:k]])
    c = np.concatenate([[0.0], np.cumsum(ext)])
    start = k - k // 2
    return (c[start + k:start + k + len(x)] - c[start:start + len(x)]) / k


# ---------- loudness and peaks ----------

def lufs(path):
    log = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128=peak=true",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    summary = log[log.rindex("Summary:"):]
    return (float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary).group(1)),
            float(re.search(r"Peak:\s+(-?[\d.inf]+) dBFS", summary).group(1)))


def oversampled_peak(x, factor=4):
    """Per-sample peak over channels of the band-limited 4x signal."""
    n = len(x)
    peak = np.zeros(n)
    for ch in (x if x.ndim == 2 else x[:, None]).T:  # one at a time: a long video needs much less memory
        up = np.fft.irfft(np.fft.rfft(ch), n * factor) * factor
        np.maximum(peak, np.abs(up).reshape(n, factor).max(axis=1), out=peak)
    return peak


def limit(x, ceiling_db, look=0.004, release=0.08):
    need = np.minimum(1.0, amp(ceiling_db) / np.maximum(oversampled_peak(x), 1e-12))
    k = int(look * SR)
    low = need.copy()
    for s in range(-k, k + 1):
        low = np.minimum(low, np.roll(need, s))
    step = 1 - np.exp(-1 / (release * SR))
    held, g = np.empty_like(low), 1.0
    for i, v in enumerate(np.concatenate([low[-SR:], low])):
        g = v if v < g else g + (v - g) * step
        if i >= SR:
            held[i - SR] = g
    return x * smooth_circular(held, look)[:, None]


def envelope_gain(level, threshold_db, ratio, attack=0.005, release=0.12):
    """Compressor gain from a mono level signal (fast attack, slower release)."""
    a, r = np.exp(-1 / (attack * SR)), np.exp(-1 / (release * SR))
    env, e = np.empty_like(level), 0.0
    for i, v in enumerate(level):
        c = a if v > e else r
        e = c * e + (1 - c) * v
        env[i] = e
    return amp(-np.maximum(0, db(env) - threshold_db) * (1 - 1 / ratio))


# ---------- build ----------

def span(section, shots):
    """Start and end in seconds of a cue, which names one "shot" or a run of "shots": [first, last]."""
    first, last = section.get("shots") or [section["shot"]] * 2
    return shots[first]["start"], shots[last]["end"]


def cue_events(section, beats):
    """The cue's notes and chords as (beat, names, length, velocity, instrument, extra).

    A cue over a run of shots can "repeat" every so many beats, and is cut off at its end:
    nothing starts after it and held notes are released there.
    """
    # anything after the instrument in a note or chord is expression, passed on to the instrument
    events = [(b, [nm], d, v, ins, x) for b, nm, d, v, ins, *x in section.get("notes", [])]
    events += [(c[0], c[1], c[2], c[3], c[4], c[5:]) for c in section.get("chords", [])]
    if "shots" not in section:
        return events
    every = section.get("repeat")
    offsets = [k * every for k in range(int(np.ceil(beats / every)))] if every else [0]
    return [(at + b, names, min(d, beats - at - b), v, ins, extra)
            for at in offsets for b, names, d, v, ins, extra in events if at + b < beats - 1e-6]


def shot_gain(cfg, shots, n):
    loop = cfg.get("loop", True)
    gain = np.zeros(n)
    for s in cfg["shots"]:
        a, b = (int(round(t * SR)) for t in span(s, shots))
        gain[a:b] = s.get("gainDb", 0.0)
    # each boundary uses the ramp of the shot being entered
    out = gain.copy()
    for s in cfg["shots"]:
        ramp = s.get("gainRamp", 0.3)
        a = int(round(span(s, shots)[0] * SR))
        half = int(ramp * SR / 2)
        if not loop and (a < half or a + half >= n):
            continue
        idx = np.arange(a - half, a + half) % n
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, len(idx)))
        out[idx] = gain[(a - half - 1) % n] * (1 - w) + gain[(a + half) % n] * w
    return amp(out)


def build_music(cfg, timing):
    n = int(round(timing["duration"] * SR))
    shots = {s["shot"]: s for s in timing["shots"]}
    seed = cfg["seed"]
    scale = {(NAMES[cfg["key"]["tonic"]] + i) % 12 for i in SCALES[cfg["key"]["mode"]]}
    loop = cfg.get("loop", True)
    total = n if loop else n + 10 * SR  # spare room, so tails never wrap back to the start
    bus, count, i, used = np.zeros((total, 2)), 0, 0, []
    for section in cfg["shots"]:
        start, end = span(section, shots)
        beat = 60 / section.get("tempo", cfg["tempo"])  # a cue may set its own tempo
        for b, names, d, vel, ins, extra in cue_events(section, (end - start) / beat):
            for k, name in enumerate(names):
                i += 1
                rng = np.random.default_rng([seed, i])
                if midi(name) % 12 not in scale:
                    raise SystemExit(f"shot {section.get('shot') or section['shots']}: {name} is outside the key")
                when, v = start + b * beat, vel
                if ins not in EXACT:  # human timing and touch; the loop downbeat stays put
                    when += float(np.clip(rng.normal(0, 0.009), -0.018, 0.018)) if when > 0 else 0.0
                    v = float(np.clip(vel * rng.uniform(0.92, 1.08), 0, 1))
                args = (freq(name), d * beat, v, rng) + tuple(extra or ())
                x = INSTRUMENTS[ins](*args) * cfg["instruments"][ins]["gain"]
                if loop:
                    add_wrapped(bus, x, when)
                else:
                    at = max(0, int(round(when * SR)))
                    bus[at:at + len(x)] += x[:max(0, total - at)]
                used.append(name)
                count += 1
    rv = cfg["reverb"]
    mixed = bus + rv["wet"] * reverb(bus, rv["rt60"], rv["predelay"], seed)
    mixed = eq(mixed, lambda f: highpass(f, 45) * lowpass(f, 7500) * bell(f, 3200, 0.6, -3.0)
               * bell(f, 250, 0.7, -1.0))[:n]
    mixed *= shot_gain(cfg, shots, n)[:, None]
    mixed -= mixed.mean(axis=0)
    if not loop:
        fades(mixed, 0.01, cfg.get("endFade", 0.3))
    return mixed, used


def speech_gate(narration, n):
    """0..1 curve that is 1 while the narrator speaks, with soft edges."""
    gate = np.zeros(n)
    spans = []
    for line in narration["lines"]:
        for w in line["words"]:
            a, b = w["start"] - 0.12, w["end"] + 0.18
            if spans and a - spans[-1][1] < 0.45:
                spans[-1][1] = b
            else:
                spans.append([a, b])
    for a, b in spans:
        gate[max(0, int(a * SR)):min(n, int(b * SR))] = 1
    return smooth_circular(gate, 0.3)


def process_voice(path, n):
    v, sr = sf.read(path)
    if v.ndim == 2:
        v = v.mean(axis=1)
    if sr != SR:
        v = np.fft.irfft(np.fft.rfft(v), int(round(len(v) * SR / sr))) * (SR / sr)
    v = np.pad(v[:n], (0, max(0, n - len(v))))
    v = eq(v, lambda f: highpass(f, 75) * bell(f, 3000, 0.8, 1.0))
    v /= np.abs(v).max()
    v *= envelope_gain(np.abs(v), -19.0, 3.5)
    return np.stack([v, v], axis=1)


def rms_db(x, mask):
    return float(db(np.sqrt(np.mean(x[mask] ** 2))))


def write(path, x):
    sf.write(path, x, SR, subtype="PCM_24")


def build_mix(cfg, music, narration, voice_path, out):
    n, mx = len(music), cfg["mix"]
    voice = process_voice(voice_path, n)
    gate = speech_gate(narration, n)
    speech = gate > 0.9
    # set the bed relative to the voice on speech sections, then duck further while speaking
    base = amp(rms_db(voice, speech) - mx["musicBelowVoiceDb"] + mx["duckDb"] - rms_db(music, speech))
    bed = music * base
    dipped = eq(bed, lambda f: bell(f, 2200, 0.9, -4.0))  # extra room for consonants
    bed = bed + (dipped - bed) * gate[:, None]
    bed *= amp(-mx["duckDb"] * gate)[:, None]
    # a loud musical moment under a line gets pulled down further, for that line only. A line spoken in parts is
    # checked part by part, so that a whisper is not hidden in the average with a louder speaker
    extra = np.zeros(n)
    for line in (part for whole in narration["lines"] for part in whole.get("parts", [whole])):
        a, b = int(line["start"] * SR), min(n, int(line["end"] * SR))
        margin = rms_db(voice[a:b], slice(None)) - rms_db(bed[a:b], slice(None))
        extra[max(0, a - SR // 8):min(n, b + SR // 8)] = max(0.0, mx["minVoiceOverMusicDb"] - margin)
    bed *= amp(-smooth_circular(extra, 0.25))[:, None]
    gain = 1.0
    for _ in range(6):
        v, m = voice * gain, bed * gain
        total = v + m
        final = limit(total, mx["ceilingDbtp"])
        write(out, final)
        measured, _peak = lufs(out)
        if abs(measured - mx["targetLufs"]) < 0.15:
            break
        gain *= float(amp(mx["targetLufs"] - measured))
    reduction = np.sqrt(np.sum(final ** 2, axis=1) / np.maximum(np.sum(total ** 2, axis=1), 1e-20))
    used = reduction[np.abs(total).max(axis=1) > 0.05]
    return v, m, final, speech, float(-db(used.min()))


def picture(wav, png, stop=8000, size="1600x700"):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-lavfi",
                    f"showspectrumpic=s={size}:mode=combined:scale=log:fscale=lin:"
                    f"drange=90:stop={stop}:color=viridis:legend=1", str(png)], check=True)


def report(cfg, timing, narration, music, used, v, m, final, speech, gr, paths):
    n = len(music)
    mono = music.mean(axis=1)
    f = np.fft.rfftfreq(n, 1 / SR)
    power = np.abs(np.fft.rfft(mono)) ** 2

    def share(lo, hi):
        return round(float(10 * np.log10(power[(f >= lo) & (f < hi)].sum() / power.sum() + 1e-20)), 1)

    def short_band_peak(lo, hi):
        band = np.fft.irfft(np.fft.rfft(mono) * ((f >= lo) & (f < hi)), n)
        hop = SR // 10
        return round(max(float(db(np.sqrt(np.mean(band[i:i + hop] ** 2)))) for i in range(0, n - hop, hop)), 1)

    shots = []
    for s in timing["shots"]:
        a, b = (int(round(s[k] * SR)) for k in ("start", "end"))
        seg = music[a:b]
        mask = speech[a:b]
        row = {"shot": s["shot"], "start": s["start"], "end": s["end"],
               "rmsDb": round(float(db(np.sqrt(np.mean(seg ** 2)))), 1),
               "peakDb": round(float(db(np.abs(seg).max())), 1)}
        if mask.any():
            row["voiceMinusMusicDb"] = round(rms_db(v[a:b], mask) - rms_db(m[a:b], mask), 1)
        shots.append(row)

    diff = np.abs(np.diff(music, axis=0))
    seam = np.abs(music[0] - music[-1])
    music_lufs, music_tp = lufs(paths["music"])
    mix_lufs, mix_tp = lufs(paths["mix"])
    side, mid = (music[:, 0] - music[:, 1]) / 2, mono
    words = [w for l in narration["lines"] for w in l["words"]]
    spoken = np.zeros(n, bool)
    for w in words:
        spoken[int(w["start"] * SR):int(w["end"] * SR)] = True
    voice_band = lambda x: eq(x, lambda q: ((q >= 1000) & (q < 4000)).astype(float))
    result = {
        "seconds": n / SR, "samples": n, "sampleRate": SR,
        "key": f"{cfg['key']['tonic']} {cfg['key']['mode']}", "tempo": cfg["tempo"],
        "noteCount": len(used), "pitchNames": sorted({re.sub(r"-?\d", "", x) for x in used}),
        "music": {"lufs": music_lufs, "truePeakDbtp": music_tp,
                  "samplePeakDb": round(float(db(np.abs(music).max())), 2),
                  "clippedSamples": int((np.abs(music) >= 0.999).sum()),
                  "dc": [float(f"{x:.2e}") for x in music.mean(axis=0)],
                  "stereoSideBelowMidDb": round(float(db(np.std(mid)) - db(np.std(side))), 1)},
        "loop": {"seamStep": round(float(seam.max()), 6),
                 "p999Step": round(float(np.quantile(diff, 0.999)), 6),
                 "maxStep": round(float(diff.max()), 6),
                 "firstSampleDb": round(float(db(np.abs(music[0]).max())), 1),
                 "rms50msBeforeAfterDb": [round(float(db(np.sqrt(np.mean(x ** 2)))), 1)
                                          for x in (music[-SR // 20:], music[:SR // 20])]},
        "bandShareDb": {"45-250": share(45, 250), "250-1000": share(250, 1000),
                        "1000-2000": share(1000, 2000), "2000-5000": share(2000, 5000),
                        "5000-12000": share(5000, 12000)},
        "loudest100msDb": {"250-1000": short_band_peak(250, 1000), "2000-5000": short_band_peak(2000, 5000)},
        "mix": {"lufs": mix_lufs, "truePeakDbtp": mix_tp, "maxLimiterReductionDb": round(gr, 1),
                "voiceMinusMusicDbInSpeech": round(rms_db(v, speech) - rms_db(m, speech), 1),
                "voiceMinusMusicDb1to4kHzOnWords": round(rms_db(voice_band(v), spoken)
                                                         - rms_db(voice_band(m), spoken), 1)},
        "shots": shots,
    }
    (paths["dir"] / "measurements.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


def main(story):
    base = ROOT / "stories" / story
    outdir = ROOT / "out" / story / "music"
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((base / "music.json").read_text())
    timing = json.loads((base / "timing.json").read_text())
    narration = json.loads((base / "audio" / "narration.json").read_text())
    paths = {"dir": outdir, "music": base / "audio" / "music.wav",
             "mix": outdir / "music-with-voice.wav"}

    music, used = build_music(cfg, timing)
    write(paths["music"], music)
    for _ in range(2):
        music *= amp(cfg["targetLufs"] - lufs(paths["music"])[0])
        music *= min(1.0, amp(-3.0) / np.abs(music).max())
        write(paths["music"], music)
    music, _ = sf.read(paths["music"])

    v, m, final, speech, gr = build_mix(cfg, music, narration, base / "audio" / "narration.wav", paths["mix"])
    write(outdir / "loop-test.wav", np.concatenate([music, music]))
    picture(paths["music"], outdir / "spectrogram-music.png")
    picture(paths["mix"], outdir / "spectrogram-mix.png")
    picture(outdir / "loop-test.wav", outdir / "spectrogram-loop.png")
    report(cfg, timing, narration, music, used, v, m, final, speech, gr, paths)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: music.py <story-id>")
    main(sys.argv[1])
