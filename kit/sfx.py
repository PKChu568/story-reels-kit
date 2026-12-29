#!/usr/bin/env python3
"""Synthesise a story's sound effects and make the final audio mix.

    .venv/bin/python kit/sfx.py <story-id>

Reads stories/<id>/{events.json, sfx.json, music.json, audio/music.wav,
audio/narration.{json,wav}}. Writes stories/<id>/audio/{sfx.wav, mix.wav}
and out/<id>/sfx/. Run kit/music.py first. Every sound is synthesised here;
no samples. Story choices (levels, pitches, extra cues) belong in sfx.json.

The music keeps the balance and ducking of kit/music.py's build_mix; only the
voice compression and the final loudness stage differ. Everything sits on a
circular timeline as long as the video, so the result loops.

Optional, for long films (all off by default): "loop": false (nothing wraps round),
"beds" (rain, bus engine and a room tone per place, driven by the "rain" and "engine"
events), "strengthDb" and "usePan" (use an event's strength and pan), "ignore"
(event types that are deliberately silent). "wind" may then be left out.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import music as mu  # noqa: E402

SR, TAU, ROOT = mu.SR, mu.TAU, mu.ROOT
TRANSIENT = {"knock", "click", "handle", "step"}


# ---------- sounds (mono, starting exactly at sample 0; level is set later) ----------

def times(seconds):
    return np.arange(int(round(seconds * SR))) / SR


def band(x, lo, hi, order=2):
    """Causal-looking band filter for short sounds (minimum phase, so no pre-ring)."""
    n = 2 * len(x) + 4096
    f = np.fft.rfftfreq(n, 1 / SR)
    mag = mu.highpass(np.maximum(f, 1e-3), lo, order) * mu.lowpass(f, hi, order)
    cep = np.fft.irfft(np.log(np.maximum(mag, 1e-4)), n)
    cep[1:n // 2] *= 2
    cep[n // 2 + 1:] = 0
    h = np.exp(np.fft.rfft(cep))
    return np.fft.irfft(np.fft.rfft(x, n) * h, n)[:len(x)]


def edges(x, attack=0.001, release=0.02):
    return mu.fades(x, attack, release)


def modes(t, rng, table):
    return sum(lv * np.sin(TAU * f * t + rng.uniform(-0.2, 0.2)) * np.exp(-t / d) for f, lv, d in table)


def knock(p, ev, rng):
    t = times(0.3)
    k, b = p["pitch"] * rng.uniform(0.98, 1.02), p["brightness"]
    body = modes(t, rng, [(205 * k, 0.8, 0.045), (455 * k, 1.0, 0.030),
                          (830 * k, 0.45 * b, 0.018), (1420 * k, 0.22 * b, 0.009)])
    tick = band(rng.standard_normal(len(t)) * np.exp(-t / 0.0035), 500, 900 + 3000 * b)
    return edges(body + 0.9 * tick, 0.0008, 0.05)


def click(p, ev, rng):
    t = times(0.12)
    out = np.zeros_like(t)
    for at, level in [(0.0, 1.0), (0.045, 0.6)]:  # prongs, then seated
        i = int(at * SR)
        u = t[:len(t) - i]
        out[i:] += level * (modes(u, rng, [(1750, 0.6, 0.006), (3100, 0.25, 0.004), (520, 0.8, 0.012)])
                            + band(rng.standard_normal(len(u)) * np.exp(-u / 0.002), 1200, 5000))
    return edges(out, 0.0008)


def blip(p, ev, rng):
    f0 = mu.freq(p["notes"][ev["index"] % len(p["notes"])])
    t = times(0.24)
    f = f0 * (1 + 0.33 * np.clip(t / 0.13, 0, 1))  # each pulse bends upwards
    ph = TAU * np.cumsum(f) / SR
    return edges((np.sin(ph) + 0.18 * np.sin(2 * ph)) * np.exp(-t / 0.09), 0.012, 0.06)


def flutter(p, ev, rng):
    t = times(max(0.06, ev.get("length", 0.1)) + 0.03)
    buzz = sum(np.sin(TAU * 118 * n * t) / n for n in range(1, 24, 2))
    chop = np.repeat(rng.uniform(0.15, 1.0, len(t) // 400 + 1), 400)[:len(t)]
    chop = np.convolve(chop, np.ones(96) / 96, "same")
    spark = band(rng.standard_normal(len(t)), 1800, 4200)
    return edges(band(buzz * chop + 0.5 * spark * chop ** 3, 250, 3200), 0.004, 0.025)


def shimmer(p, ev, rng):
    t = times(p["length"])
    out = np.zeros_like(t)
    for i, name in enumerate(p["notes"]):
        u = np.clip(t - 0.09 * i, 0, None)
        env = np.sin(np.clip(u / 0.3, 0, 1) * np.pi / 2) ** 2 * np.exp(-u / 0.6)
        f = mu.freq(name)
        out += (np.sin(TAU * f * u) + np.sin(TAU * f * 1.004 * u)) * env / (1 + 0.5 * i)
    return edges(out * (0.85 + 0.15 * np.sin(TAU * 7 * t)), 0.02, 0.35)


def chirp(p, ev, rng):
    t = times(0.42)
    out = np.zeros_like(t)
    for i, name in enumerate(p["notes"]):
        start = int(0.11 * i * SR)
        u = t[:len(t) - start]
        f = mu.freq(name) * (0.92 + 0.08 * np.clip(u / 0.05, 0, 1))
        ph = TAU * np.cumsum(f) / SR
        out[start:] += (np.sin(ph) + 0.12 * np.sin(3 * ph)) * np.exp(-u / 0.11) * np.clip(u / 0.012, 0, 1)
    return edges(out, 0.008, 0.08)


def creak(p, ev, rng):
    t = times(ev.get("length", 1.0))
    x = t / t[-1]
    # stick-slip: irregular little catches whose rate rises and settles as the hinge turns
    rate = 34 + 46 * np.sin(np.pi * x) ** 2 + 7 * np.sin(TAU * 2.3 * x)
    phase = np.cumsum(rate * (1 + 0.12 * rng.standard_normal(len(t)).cumsum() / np.sqrt(SR))) / SR
    catches = np.concatenate([[0.0], (np.diff(np.floor(phase)) > 0).astype(float)])
    catches *= rng.uniform(0.6, 1.0, len(t))
    u = times(0.025)
    ring = modes(u, rng, [(610, 1.0, 0.006), (980, 0.6, 0.005), (1630, 0.25, 0.003)])
    out = np.convolve(catches, ring)[:len(t)]
    return edges(band(out * (0.35 + 0.65 * np.sin(np.pi * x)), 250, 3500), 0.05, 0.2)


def powerdown(p, ev, rng):
    t = times(p["length"])
    a, b = mu.freq(p["from"]), mu.freq(p["to"])
    ph = TAU * np.cumsum(a * (b / a) ** ((t / t[-1]) ** 0.8)) / SR
    wobble = 1 - 0.25 * (t / t[-1]) * (0.5 + 0.5 * np.sin(TAU * 11 * t))
    return edges((np.sin(ph) + 0.25 * np.sin(2 * ph)) * wobble * (1 - t / t[-1]) ** 0.7, 0.03, 0.1)


def sled(p, ev, rng):
    t = times(ev.get("length", 1.5) + 0.15)
    hiss = band(rng.standard_normal(len(t)), 500, 2200, 4)
    rumble = band(rng.standard_normal(len(t)), 90, 260)
    move = 0.75 + 0.25 * np.sin(TAU * 2.0 * t) ** 2  # tugs in time with her steps
    return edges((hiss + 1.3 * rumble) * move, 0.18, 0.4)


def step(p, ev, rng):
    t = times(0.11)
    env = np.exp(-t / 0.028) * np.clip(t / 0.003, 0, 1)
    grains = rng.standard_normal(len(t)) * (rng.uniform(0, 1, len(t)) < 0.12) * 2.5
    crunch = band((grains + 0.35 * rng.standard_normal(len(t))) * env, 600, 3800)
    thud = np.sin(TAU * 150 * t) * np.exp(-t / 0.018)
    return edges(crunch * rng.uniform(0.85, 1.1) + 0.35 * thud, 0.001, 0.03)


def handle(p, ev, rng):
    t = times(0.16)
    out = modes(t, rng, [(690, 0.8, 0.018), (1270, 0.4, 0.012), (2250, 0.18, 0.007)])
    out += band(rng.standard_normal(len(t)) * np.exp(-t / 0.006), 700, 4000)
    return edges(out, 0.001, 0.04)


def lift(p, ev, rng):
    t = times(ev.get("length", 0.6))
    x = t / t[-1]
    ph = TAU * np.cumsum(230 + 190 * x) / SR
    cloth = band(rng.standard_normal(len(t)), 350, 1800)
    return edges((0.5 * np.sin(ph) + cloth) * np.sin(np.pi * x) ** 2, 0.02, 0.05)


SOUNDS = {f.__name__: f for f in (knock, click, blip, flutter, shimmer, chirp, creak,
                                  powerdown, sled, step, handle, lift)}


# ---------- everyday sounds (street, bus, home) ----------

def noise(rng, n, lo, hi, order=2):
    return band(rng.standard_normal(n), lo, hi, order)


def bumps(t, rng, rate):
    """A slowly wandering 0..1 curve, `rate` new values a second."""
    k = int(t[-1] * rate) + 3
    return np.interp(t * rate, np.arange(k), rng.uniform(0, 1, k))


def add_at(out, at, x):
    i = int(at * SR)
    if i < len(out):
        out[i:i + len(x)] += x[:len(out) - i]


def thud(rng, f, decay, hiss=0.3, top=900):
    t = times(decay * 7)
    body = np.sin(TAU * f * t * (1 - 0.15 * np.clip(t / (decay * 3), 0, 1))) * np.exp(-t / decay)
    return edges(body + hiss * noise(rng, len(t), 80, top) * np.exp(-t / (decay * 0.5)), 0.004, decay)


def footfall(p, ev, rng):
    t = times(0.24)
    out = np.zeros_like(t)
    add_at(out, 0.0, 0.8 * thud(rng, rng.uniform(95, 130), 0.022, 0.5, 700))
    out += 0.35 * noise(rng, len(t), 350, 2600) * np.exp(-t / 0.035) * np.clip(t / 0.012, 0, 1)
    if ev.get("wet"):
        splash = noise(rng, len(t), 1400, 6000) * np.exp(-t / 0.06) * np.clip((t - 0.008) / 0.02, 0, 1)
        out += 0.7 * splash * (0.5 + bumps(t, rng, 140))
    return edges(out * rng.uniform(0.85, 1.1), 0.002, 0.05)


def buzz(p, ev, rng):
    t = times(ev.get("length", 0.55))
    f = 168 * rng.uniform(0.99, 1.01)
    tone = sum(np.sin(TAU * f * k * t) / k ** 1.3 for k in (1, 2, 3, 5, 7))
    rattle = 0.72 + 0.28 * np.sin(TAU * 31 * t)
    table = 0.12 * noise(rng, len(t), 500, 2500) * np.clip(np.sin(TAU * f * t), 0, 1)
    return edges(band(tone * rattle + table, 90, 1800), 0.035, 0.07)


def tap(p, ev, rng):
    out = np.zeros(int(0.2 * SR))
    add_at(out, 0.0, thud(rng, 190, 0.016, 0.9, 2500))
    add_at(out, 0.035, 0.35 * thud(rng, 260, 0.01, 0.8, 3000))
    return edges(out, 0.002, 0.04)


def cloth(p, ev, rng):
    t = times(ev.get("length", p.get("length", 0.55)))
    env = np.sin(np.pi * t / t[-1]) ** 1.5 * (0.25 + bumps(t, rng, 14) ** 2)
    return edges(noise(rng, len(t), 250, 2800) * env, 0.03, 0.08)


def crackle(t, rng, per_second, lo, hi, decay=0.0025):
    out = np.zeros_like(t)
    u = times(decay * 5)
    for at in np.sort(rng.uniform(0, t[-1], int(per_second * t[-1]))):
        add_at(out, at, rng.standard_normal(len(u)) * np.exp(-u / decay) * rng.uniform(0.15, 1.0) ** 2)
    return band(out, lo, hi)


def paper(p, ev, rng):
    t = times(p.get("length", 0.6))
    env = np.sin(np.pi * t / t[-1]) * (0.2 + bumps(t, rng, 9) ** 2)
    return edges((crackle(t, rng, 190, 900, 6500) + 0.12 * noise(rng, len(t), 1500, 5000)) * env, 0.015, 0.08)


def leaves(p, ev, rng):
    t = times(ev.get("length", 1.2))
    env = np.sin(np.pi * t / t[-1]) * (0.1 + bumps(t, rng, 6) ** 2)
    return edges((crackle(t, rng, 110, 700, 5000, 0.006) + 0.15 * noise(rng, len(t), 800, 3500)) * env, 0.05, 0.15)


def keys(p, ev, rng):
    out = np.zeros(int((ev.get("length", 0.7) + 0.08) * SR))
    at = 0.0
    while at < ev.get("length", 0.7):
        k = rng.uniform(0.6, 1.0)
        add_at(out, at, k * thud(rng, rng.uniform(260, 420), 0.006, 2.2, 4200))
        add_at(out, at + 0.045, 0.25 * k * thud(rng, rng.uniform(380, 520), 0.004, 2.0, 3800))
        at += rng.uniform(0.09, 0.19)
    return edges(out, 0.001, 0.02)


def cushion(p, ev, rng):
    t = times(0.55)
    out = np.zeros_like(t)
    add_at(out, 0.0, thud(rng, 82, 0.05, 0.6, 500))
    env = np.sin(np.pi * np.clip(t / 0.45, 0, 1)) ** 2
    squeak = np.sin(TAU * np.cumsum(rng.uniform(260, 330) * (1 + 0.12 * bumps(t, rng, 7))) / SR)
    out += env * (0.07 * squeak * bumps(t, rng, 40) + 0.25 * noise(rng, len(t), 200, 1400) * bumps(t, rng, 25))
    return edges(out, 0.004, 0.1)


def pole(p, ev, rng):
    t = times(0.45)
    out = 0.22 * modes(t, rng, [(540, 1.0, 0.09), (1310, 0.45, 0.05), (2480, 0.15, 0.025)])
    add_at(out, 0.0, thud(rng, 150, 0.018, 1.0, 1600))
    return edges(out, 0.004, 0.1)


def ding(p, ev, rng):
    t = times(1.3)
    f = p.get("pitch", 1318.5)
    one = modes(t, rng, [(f, 1.0, 0.42), (f * 2.0, 0.22, 0.2), (f * 2.98, 0.08, 0.1)])
    return edges(one, 0.003, 0.25)


def brake(p, ev, rng):
    t = times(1.5)
    x = t / t[-1]
    slow = noise(rng, len(t), 90, 500) * np.sin(np.pi * np.clip(x / 0.8, 0, 1)) ** 2
    squeal = np.sin(TAU * np.cumsum(1350 - 180 * x) / SR) * np.sin(np.pi * np.clip((x - 0.15) / 0.55, 0, 1)) ** 4
    u = np.clip(t - 0.95, 0, None)
    psh = noise(rng, len(t), 1400, 6500) * np.clip(u / 0.02, 0, 1) * np.exp(-u / 0.14)
    return edges(slow + 0.025 * squeal + 0.55 * psh, 0.08, 0.2)


def doors(p, ev, rng):
    move = ev.get("length", p.get("length", 0.9))
    t = times(move + 0.35)
    air = noise(rng, len(t), 1100, 6500) * np.clip(t / 0.015, 0, 1) * np.exp(-t / 0.22)
    slide = noise(rng, len(t), 160, 900) * np.sin(np.pi * np.clip(t / move, 0, 1)) ** 2 * (0.6 + 0.4 * bumps(t, rng, 18))
    out = 0.8 * air + 0.5 * slide
    add_at(out, move, p.get("thunk", 1.0) * thud(rng, 105, 0.035, 0.7, 1200))
    return edges(out, 0.008, 0.08)


def motor(t, f, rng):
    """Bus engine tone following the pitch curve f (Hz)."""
    ph = TAU * np.cumsum(f) / SR
    tone = sum(np.sin(k * ph + rng.uniform(0, TAU)) / k ** 0.9 for k in range(1, 9))
    return tone * (0.85 + 0.15 * np.sin(0.5 * ph))


def arrive(p, ev, rng):
    come = ev.get("length", 3.0)
    t = times(come + 2.2)
    near = np.clip(t / come, 0, 1)
    env = (0.08 + 0.92 * near ** 2) * np.where(t > come, np.exp(-(t - come) / 0.8), 1.0)
    f = 34 + 16 * np.sin(np.pi * near) - 4 * near
    tyres = noise(rng, len(t), 700, 5000) * np.sin(np.pi * np.clip(t / (come * 1.15), 0, 1)) ** 2 * near
    return edges((0.35 * motor(t, f, rng) + noise(rng, len(t), 50, 350) + 0.5 * tyres) * env, 0.4, 0.8)


def pullaway(p, ev, rng):
    t = times(ev.get("length", 2.5) + 0.6)
    x = t / t[-1]
    f = np.interp(x, [0, 0.45, 0.55, 1], [33, 58, 46, 62])
    env = np.sin(np.pi * np.clip(x, 0, 1) ** 0.6) ** 2
    return edges((0.45 * motor(t, f, rng) + noise(rng, len(t), 60, 600) * (0.6 + 0.6 * x)) * env, 0.15, 0.5)


def jolt(p, ev, rng):
    out = np.zeros(int(0.6 * SR))
    add_at(out, 0.0, thud(rng, 62, 0.07, 0.8, 400))
    for at, level in [(0.05, 0.3), (0.11, 0.2), (0.19, 0.12)]:
        add_at(out, at + rng.uniform(0, 0.015), level * thud(rng, rng.uniform(380, 700), 0.012, 1.0, 2600))
    return edges(out, 0.004, 0.1)


def slide(p, ev, rng):
    move = ev.get("length", 0.8)
    t = times(move + 0.3)
    env = np.sin(np.pi * np.clip(t / move, 0, 1)) ** 0.8 * (0.5 + 0.5 * bumps(t, rng, 30))
    out = noise(rng, len(t), 220, 1900) * env
    add_at(out, move * 0.93, 1.4 * thud(rng, 120, 0.025, 0.6, 900))
    return edges(out, 0.04, 0.08)


def formant(x, centres, widths=(90, 130, 220)):
    f = np.fft.rfftfreq(len(x) + 4096, 1 / SR)
    h = sum(g / (1 + ((f - c) / w) ** 2) for g, c, w in zip((1.0, 0.55, 0.2), centres, widths))
    h *= mu.highpass(np.maximum(f, 1e-3), 100, 2)
    return np.fft.irfft(np.fft.rfft(x, len(x) + 4096) * h, len(x) + 4096)[:len(x)]


def cough(p, ev, rng):
    out = np.zeros(int(0.5 * SR))
    for at, level in [(0.0, 1.0), (0.17, 0.55)]:
        t = times(0.22)
        env = np.clip(t / 0.012, 0, 1) * np.exp(-t / 0.045)
        puff = formant(rng.standard_normal(len(t)) * env, (rng.uniform(480, 620), 1150, 2500), (220, 300, 500))
        add_at(out, at, level * puff)
    return edges(band(out, 150, 3000), 0.004, 0.05)


def voiced_syllable(rng, seconds, f0, centres, breath):
    t = times(seconds)
    pitch = f0 * (1 - 0.12 * t / t[-1])
    ph = TAU * np.cumsum(pitch) / SR
    buzzing = sum(np.sin(k * ph) / k ** 1.6 for k in range(1, 16))
    src = (1 - breath) * buzzing + breath * 3.0 * rng.standard_normal(len(t))
    return formant(src, centres) * np.sin(np.pi * np.clip(t / t[-1], 0, 1)) ** 1.3


def chuckle(out, at, rng, f0, pulses, level, breath):
    centres = (rng.uniform(520, 720), rng.uniform(1050, 1350), 2500)
    for i in range(pulses):
        s = voiced_syllable(rng, rng.uniform(0.09, 0.13), f0 * (1 - 0.05 * i), centres, breath)
        add_at(out, at, level * (1 - 0.11 * i) * s / (np.abs(s).max() + 1e-9))
        at += rng.uniform(0.17, 0.22)


def laugh(p, ev, rng):
    out = np.zeros(int(1.5 * SR))
    chuckle(out, 0.0, rng, p.get("f0", 175) * rng.uniform(0.92, 1.08), 4, 1.0, p.get("breath", 0.75))
    return edges(band(out, 130, 2600), 0.02, 0.2)


def crowd_laugh(p, ev, rng):
    seconds = ev.get("length", 1.6)
    out = np.zeros(int((seconds + 0.5) * SR))
    for _ in range(p.get("people", 9)):
        chuckle(out, rng.uniform(0, seconds * 0.4), rng, rng.uniform(130, 290),
                int(rng.integers(3, 6)), rng.uniform(0.35, 1.0), p.get("breath", 0.7))
    t = np.arange(len(out)) / SR
    env = np.clip(t / 0.25, 0, 1) * np.clip((t[-1] - t) / 0.7, 0, 1)
    return edges(band(out, 150, 2400) * env, 0.05, 0.3)


def radio(p, ev, rng):
    """A talk station heard across a room: speech-like rise and fall, no words."""
    seconds = ev.get("length", 4.0)
    out = np.zeros(int((seconds + 0.3) * SR))
    at = 0.05
    while at < seconds - 0.25:
        for _ in range(int(rng.integers(3, 9))):
            d = rng.uniform(0.09, 0.2)
            if at + d > seconds:
                break
            centres = (rng.uniform(350, 750), rng.uniform(900, 2000), 2600)
            s = voiced_syllable(rng, d, rng.uniform(100, 135), centres, 0.12)
            add_at(out, at, rng.uniform(0.5, 1.0) * s / (np.abs(s).max() + 1e-9))
            at += d * rng.uniform(0.75, 0.95)
        at += rng.uniform(0.12, 0.45)
    t = np.arange(len(out)) / SR
    out = np.tanh(1.5 * band(out, 420, 2300, 3)) + 0.02 * noise(rng, len(out), 600, 4000)
    return edges(out * np.clip((seconds + 0.2 - t) / 0.3, 0, 1), 0.08, 0.2)


def telephone(p, ev, rng):
    """An old bell telephone; a length under a second is the ringing tone in a caller's ear."""
    seconds = ev.get("length", 2.0)
    if seconds < 1.0:
        t = times(seconds + 0.05)
        on = sum(np.clip((t - a) / 0.012, 0, 1) * np.clip((a + 0.25 - t) / 0.012, 0, 1) for a in (0.0, 0.35))
        return edges((np.sin(TAU * 400 * t) + np.sin(TAU * 450 * t)) * on, 0.002, 0.02)
    out = np.zeros(int((seconds + 0.9) * SR))
    u = times(0.7)
    starts = [c + a for c in np.arange(0, seconds - 0.8, 1.45) for a in (0.0, 0.55)]
    for start in starts or [0.0]:
        for i in range(9):  # the clapper, 22 strikes a second
            f = 1180 if i % 2 else 1010
            strike = modes(u, rng, [(f, 1.0, 0.16), (f * 2.41, 0.35, 0.07), (f * 3.9, 0.12, 0.035)])
            add_at(out, start + i / 22, strike * edges(np.ones_like(u), 0.001, 0.2))
    return edges(band(out, 500, 5000), 0.003, 0.3)


def handset(p, ev, rng):
    out = np.zeros(int(0.4 * SR))
    add_at(out, 0.0, thud(rng, 310, 0.012, 1.2, 3000))
    add_at(out, 0.11, 0.6 * thud(rng, 230, 0.016, 1.0, 2400))
    return edges(out, 0.001, 0.05)


def latch(p, ev, rng):
    t = times(0.9)
    out = np.zeros_like(t)
    add_at(out, 0.0, 0.5 * thud(rng, 620, 0.008, 1.8, 4000))
    add_at(out, 0.12, thud(rng, 92, 0.06, 0.7, 700))
    add_at(out, 0.2, 0.3 * thud(rng, 540, 0.01, 1.4, 3500))
    env = np.sin(np.pi * np.clip((t - 0.25) / 0.6, 0, 1)) ** 2
    out += 0.12 * noise(rng, len(t), 200, 1100) * env
    return edges(out, 0.002, 0.1)


def china(p, ev, rng):
    t = times(0.5)
    out = 0.5 * modes(t, rng, [(1870, 1.0, 0.07), (3020, 0.5, 0.045), (4650, 0.2, 0.02)])
    add_at(out, 0.0, 0.7 * thud(rng, 240, 0.012, 0.8, 2000))
    return edges(out, 0.001, 0.1)


def brush(p, ev, rng):
    t = times(ev.get("length", 1.0))
    strokes = np.abs(np.sin(TAU * 2.6 * t)) ** 1.5
    env = strokes * np.sin(np.pi * t / t[-1]) ** 0.4
    return edges(noise(rng, len(t), 700, 4200) * env * (0.7 + 0.3 * bumps(t, rng, 60)), 0.02, 0.06)


def cards(p, ev, rng):
    out = np.zeros(int(0.8 * SR))
    u = times(0.05)
    for i in range(5):
        flick = noise(rng, len(u), 1200, 6000) * np.exp(-u / 0.008) * np.clip(u / 0.002, 0, 1)
        add_at(out, 0.09 * i + rng.uniform(0, 0.02), rng.uniform(0.5, 1.0) * flick)
    add_at(out, 0.52, 0.5 * thud(rng, 170, 0.015, 1.0, 1800))
    return edges(out, 0.001, 0.05)


def pencil(p, ev, rng):
    t = times(1.1)
    env = (np.abs(np.sin(TAU * 3.7 * t + 2 * bumps(t, rng, 4))) ** 0.7) * (bumps(t, rng, 5) > 0.2) * np.sin(np.pi * t / t[-1])
    env = np.convolve(env, np.ones(480) / 480, "same")
    return edges(noise(rng, len(t), 1600, 5500) * env * (0.5 + bumps(t, rng, 220)), 0.02, 0.08)


def switch(p, ev, rng):
    out = np.zeros(int(0.25 * SR))
    add_at(out, 0.0, thud(rng, 900, 0.004, 1.5, 5000))
    add_at(out, 0.018, 0.6 * thud(rng, 210, 0.02, 0.6, 1500))
    return edges(out, 0.001, 0.05)


def relay(p, ev, rng):
    t = times(0.5)
    out = 0.1 * modes(t, rng, [(100, 1.0, 0.12), (200, 0.5, 0.08)])
    add_at(out, 0.0, thud(rng, 130, 0.025, 1.0, 2200))
    return edges(out, 0.002, 0.1)


def plink(p, ev, rng):
    t = times(0.16)
    f = rng.uniform(850, 1150) * (1 + 0.8 * np.clip(t / 0.06, 0, 1))
    return edges(np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / 0.028), 0.004, 0.04)


def dialtaps(p, ev, rng):
    out = np.zeros(int(0.45 * SR))
    for at in (0.0, 0.22):
        add_at(out, at, thud(rng, 330, 0.008, 0.7, 2500))
        u = times(0.07)
        add_at(out, at, 0.25 * np.sin(TAU * 1250 * u) * np.exp(-u / 0.018) * np.clip(u / 0.004, 0, 1))
    return edges(out, 0.001, 0.03)


def ticktock(p, ev, rng):
    seconds = ev.get("length", 3.0)
    out = np.zeros(int((seconds + 0.1) * SR))
    for i in range(int(seconds) + 1):
        add_at(out, float(i), thud(rng, 1500 if i % 2 else 1900, 0.006, 0.5, 4500) * (0.8 if i % 2 else 1.0))
    return edges(out, 0.001, 0.02)


def tick(p, ev, rng):
    return edges(thud(rng, 1100, 0.004, 0.8, 4000), 0.001, 0.008)


SOUNDS.update({f.__name__: f for f in (
    footfall, buzz, tap, cloth, paper, leaves, keys, cushion, pole, ding, brake, doors, arrive, pullaway,
    jolt, slide, cough, laugh, crowd_laugh, radio, telephone, handset, latch, china, brush, cards, pencil,
    switch, relay, plink, dialtaps, ticktock, tick)})


# ---------- beds: rain, bus engine and room tone ----------

def curve(n, points, cuts, fade, glide):
    """A level curve from (time, value) steps: a short crossfade on a cut, a slow glide mid-shot."""
    out = np.full(n, points[0][1], float)
    for t, value in points[1:]:
        cut = any(abs(t - c) < 0.05 for c in cuts)
        length = fade if cut else glide
        a = max(0, int((t - (length / 2 if cut else 0)) * SR))
        if a >= n:
            continue
        k = max(1, min(int(length * SR), n - a))
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
        out[a:a + k] = out[a] * (1 - w) + value * w
        out[a + k:] = value
    return out


def shaped(rng, n, lo, hi, tilt=0.5, order=2):
    """Unit-RMS noise, periodic over n, between lo and hi Hz, falling by 1/f**tilt."""
    f = np.fft.rfftfreq(n, 1 / SR)
    h = mu.highpass(np.maximum(f, 1e-3), lo, order) * mu.lowpass(f, hi, order)
    h /= (np.maximum(f, lo) / lo) ** tilt
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * h, n)
    x /= np.sqrt(np.mean(x ** 2))
    return x


def drops(rng, n, per_second, pitches, decay):
    """Unit-RMS scatter of single raindrops."""
    out = np.zeros(n)
    u = times(decay * 6)
    for low, high in pitches:
        impulses = np.zeros(n)
        k = int(per_second * n / SR / len(pitches))
        np.add.at(impulses, rng.integers(0, n, k), rng.uniform(0.05, 1.0, k) ** 3)
        f = rng.uniform(low, high)
        kernel = np.zeros(n)
        kernel[:len(u)] = np.sin(TAU * f * u) * np.exp(-u / decay) * np.clip(u / 0.0008, 0, 1)
        out += np.fft.irfft(np.fft.rfft(impulses) * np.fft.rfft(kernel), n)
    out /= np.sqrt(np.mean(out ** 2))
    return out


def build_beds(cfg, events, n, voice_level_db, gate):
    """Stereo rain, engine and room tone, following the picture's places and events."""
    b, seed = cfg["beds"], cfg["seed"]
    shots = {s["shot"]: s for s in events["shots"]}
    cuts = [s["start"] for s in events["shots"]]
    fade, glide = b.get("fade", 0.25), b.get("glide", 1.0)
    places = sorted((shots[s]["start"] + off, name) for s, off, name in b["places"])
    used = sorted({name for _, name in places})

    def along(value):  # one number per place, crossfaded where the place changes
        return curve(n, [(t, value(b["rooms"][name])) for t, name in places], cuts, fade, glide)

    def level(kind, default=0.0):  # the event's strength over time
        points = [(e["t"], e.get("strength", 1.0)) for e in events["events"] if e["type"] == kind]
        return curve(n, [(0.0, default)] + sorted(points, key=lambda p: p[0]), cuts, fade, glide)

    out = np.zeros((n, 2))
    opening = along(lambda r: r.get("open", 0.0))  # 0 behind walls or glass, 1 under the sky

    # room tone: air and a little hum, different for every place
    for name in used:
        room = b["rooms"][name]
        there = curve(n, [(t, float(p == name)) for t, p in places], cuts, fade, glide)
        hum = room.get("humHz")
        for ch in range(2):
            rng = np.random.default_rng([seed, 7100, used.index(name), ch])
            x = shaped(rng, n, room["lowHz"], room["highHz"], 0.6)
            if hum:
                x += 0.5 * np.sin(TAU * round(hum * n / SR) * np.arange(n) / n + ch)
            x *= there
            x *= mu.amp(voice_level_db + room["levelDb"])
            out[:, ch] += x

    rain = level("rain")
    r = b["rain"]
    slow = np.arange(n) / n
    for ch in range(2):
        rng = np.random.default_rng([seed, 7200, ch])
        swell = sum(np.sin(TAU * (k * slow + rng.uniform())) for k in (41, 97, 233)) / 3
        x = 0.8 * shaped(rng, n, 450, 6000, 0.35) + 0.45 * drops(rng, n, 140, [(1300, 2200), (2300, 3600), (3700, 5200)], 0.004)
        x *= mu.amp(voice_level_db + r["outsideDb"]) * opening
        y = 0.9 * shaped(rng, n, 180, 1100, 0.6) + 0.4 * drops(rng, n, 22, [(420, 640), (750, 1100), (1200, 1700)], 0.012)
        y *= mu.amp(voice_level_db + r["insideDb"]) * (1 - opening)
        x += y
        x *= mu.amp(1.2 * swell)
        x *= rain
        x *= mu.amp(-r["duckDb"] * gate)
        out[:, ch] += x

    drive = level("engine")
    e = b["engine"]
    # pitch follows the bus: up as it pulls away, down to an idle when it brakes
    points = [(0.0, 1.0)]
    for ev in sorted(events["events"], key=lambda c: c["t"]):
        if ev["type"] == "bus-pull-away":
            length = ev.get("length", 2.5)
            points += [(ev["t"], 0.75), (ev["t"] + 0.6 * length, 1.25), (ev["t"] + length, 1.0)]
        elif ev["type"] == "bus-brake":
            points += [(ev["t"] - 0.2, 1.0), (ev["t"] + 1.3, 0.75)]
    points.sort(key=lambda p: p[0])
    pitch = np.interp(np.arange(n) / SR, [p[0] for p in points], [p[1] for p in points])
    rng = np.random.default_rng([seed, 7300])
    wander = sum(np.sin(TAU * (k * slow + rng.uniform())) for k in (53, 131)) / 2
    phase = np.cumsum(e["hz"] * pitch * (1 + 0.012 * wander)) / SR
    del pitch
    tone = np.zeros(n)
    for k, lv in [(1, 1.0), (2, 0.8), (3, 0.45), (4, 0.3), (6, 0.14)]:
        tone += lv * np.sin(TAU * k * phase + rng.uniform(0, TAU))
    tone *= 0.8 + 0.2 * np.sin(TAU * 0.5 * phase)
    del phase
    tone /= np.sqrt(np.mean(tone ** 2))
    for ch in range(2):
        rng = np.random.default_rng([seed, 7310, ch])
        x = 0.6 * tone + 0.8 * shaped(rng, n, 45, 260, 0.6)
        x *= 1 - 0.45 * opening
        x += shaped(rng, n, 300, 3200, 0.5) * 0.5 * opening  # tyres on a wet road, outdoors
        x *= drive
        x *= mu.amp(voice_level_db + e["levelDb"] - e["duckDb"] * gate)
        out[:, ch] += x
    return out


def wet_steps(cfg, events, cues):
    """Mark footsteps splashed: in a place with "wet", while the rain is heavy."""
    b = cfg["beds"]
    shots = {s["shot"]: s for s in events["shots"]}
    places = sorted((shots[s]["start"] + off, name) for s, off, name in b["places"])
    rain = sorted((e["t"], e.get("strength", 1.0)) for e in events["events"] if e["type"] == "rain")
    for c in cues:
        if c["type"] == "footstep":
            place = [name for t, name in places if t <= c["t"] + 1e-3][-1]
            wet = [v for t, v in rain if t <= c["t"] + 1e-3]
            c["wet"] = bool(b["rooms"][place].get("wet") and wet and wet[-1] >= 0.5)



def wind(cfg, n, seed):
    """Stereo noise shaped in the frequency domain, so it is periodic over the video."""
    out = np.zeros((n, 2))
    x = np.arange(n) / n
    f = np.fft.rfftfreq(n, 1 / SR)
    shape = mu.highpass(np.maximum(f, 1e-3), cfg["lowHz"], 3) * mu.lowpass(f, cfg["highHz"], 2)
    shape /= np.sqrt(np.maximum(f, cfg["lowHz"]) / cfg["lowHz"])
    for ch in range(2):
        rng = np.random.default_rng([seed, 7000, ch])
        noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * shape, n)
        gust = sum(np.sin(TAU * (k * x + rng.uniform())) for k in cfg["gustCycles"]) / len(cfg["gustCycles"])
        out[:, ch] = noise * mu.amp(cfg["gustDb"] * gust)
    return out


# ---------- placement ----------

def cue_list(cfg, events):
    shots = {s["shot"]: s for s in events["shots"]}
    cues = [dict(e) for e in events["events"]]
    cues += [{**c, "t": round(shots[c["shot"]]["start"] + c["offset"], 4)} for c in cfg.get("extraCues", [])]
    for rep in cfg.get("repeats", []):
        for e in [c for c in cues if c["type"] == rep["during"]]:
            for k in np.arange(rep["first"], e["length"], rep["every"]):
                cues.append({"t": round(e["t"] + float(k), 4), "type": rep["type"]})
    cues.sort(key=lambda c: (c["t"], c["type"]))
    seen = {}
    for c in cues:
        c["index"] = seen.get(c["type"], 0)
        seen[c["type"]] = c["index"] + 1
    return cues


def loudest(x, window=0.05):
    w = int(window * SR)
    c = np.concatenate([[0.0], np.cumsum(np.pad(x, (0, w)) ** 2)])
    return float(np.sqrt(np.max(c[w:] - c[:-w]) / w))


def build_sfx(cfg, events, n, voice_level_db, gate):
    """Returns (stereo effects, cues, each cue's placed mono sound)."""
    seed, loop = cfg["seed"], cfg.get("loop", True)
    total = n if loop else n + 10 * SR  # spare room, so tails never wrap back to the start
    buses, placed = {}, []
    cues = cue_list(cfg, events)
    silent = set(cfg.get("ignore", []))
    if "beds" in cfg:
        silent |= {"rain", "engine"}  # these are levels for the beds, not single sounds
        wet_steps(cfg, events, cues)
    cues = [c for c in cues if c["type"] not in silent]
    missing = sorted({c["type"] for c in cues
                      if c["type"] not in cfg["events"] and f"{c['type']}:{c.get('by')}" not in cfg["events"]})
    if missing:
        raise SystemExit(f"sfx.json has no sound (or \"ignore\" entry) for: {', '.join(missing)}")
    for i, cue in enumerate(cues):
        key = f"{cue['type']}:{cue.get('by')}"
        p = cfg["events"].get(key) or cfg["events"].get(cue["type"])
        x = SOUNDS[p["sound"]](p, cue, np.random.default_rng([seed, i]))
        level = voice_level_db + p["levelDb"] + p.get("fadeStepDb", 0.0) * cue["index"]
        if cfg.get("strengthDb"):
            level += cfg["strengthDb"] * np.log10(max(cue.get("strength", 1.0), 0.05))
        x = x * (mu.amp(level) / loudest(x))
        duck = p.get("duckDb", 0.0)
        bus = buses.setdefault(duck, np.zeros((total, 2)))
        side = 0.7 * cue.get("pan", 0.0) if cfg.get("usePan") else 0.0
        stereo = mu.pan(x, side) * np.sqrt(2)
        if loop:
            mu.add_wrapped(bus, stereo, cue["t"])
        else:
            at = int(round(cue["t"] * SR))
            bus[at:at + len(stereo)] += stereo[:max(0, total - at)]
        placed.append({**cue, "sound": p["sound"], "audio": x})
    ducked = gate if loop else np.pad(gate, (0, total - n))
    dry = sum(bus * mu.amp(-d * ducked)[:, None] for d, bus in sorted(buses.items())) + np.zeros((total, 2))
    buses.clear()
    room = cfg["room"]
    dry = dry + room["wet"] * mu.reverb(dry, room["rt60"], room["predelay"], seed)
    dry = dry[:n]
    if "wind" in cfg:
        w = wind(cfg["wind"], n, seed)
        w *= mu.amp(voice_level_db + cfg["wind"]["levelDb"]) / np.sqrt(np.mean(w ** 2))
        w *= mu.amp(-cfg["wind"]["duckDb"] * gate)[:, None]
        dry = dry + w
    if "beds" in cfg:
        dry += build_beds(cfg, events, n, voice_level_db, gate)
    if not loop:
        mu.fades(dry, 0.02, cfg.get("endFade", 0.3))
    return dry, cues, placed


# ---------- mix ----------

def natural_voice(cfg, path, n):
    v, sr = sf.read(path)
    if v.ndim == 2:
        v = v.mean(axis=1)
    if sr != SR:
        v = np.fft.irfft(np.fft.rfft(v), int(round(len(v) * SR / sr))) * (SR / sr)
    v = np.pad(v[:n], (0, max(0, n - len(v))))
    v = mu.eq(v, lambda f: mu.highpass(f, 75) * mu.bell(f, 3000, 0.8, 1.0))
    # all-pass phase rotation: same tone, less lopsided peaks, so less limiting is needed
    f = np.fft.rfftfreq(n, 1 / SR)
    h = np.ones(len(f), complex)
    for fc in cfg.get("allpassHz", []):
        jw = 1j * f / fc
        h *= (jw * jw - jw / 0.7 + 1) / (jw * jw + jw / 0.7 + 1)
    v = np.fft.irfft(np.fft.rfft(v) * h, n)
    v /= np.abs(v).max()
    v *= mu.envelope_gain(np.abs(v), cfg["thresholdDb"], cfg["ratio"], cfg["attack"], cfg["release"])
    return np.stack([v, v], axis=1)


def master(cfg, total, path):
    gain, target = 1.0, cfg["targetLufs"]
    for _ in range(12):
        x = total * gain
        final = mu.limit(x, cfg["ceilingDbtp"])
        loud = np.abs(x).max(axis=1) > 0.02
        reduction = float(-mu.db((np.abs(final).max(axis=1)[loud] / np.abs(x).max(axis=1)[loud]).min()))
        mu.write(path, final)
        measured, peak = mu.lufs(path)
        if reduction > cfg["maxReductionDb"]:  # natural voice wins over loudness
            target = min(target, measured) - 0.3
        elif abs(measured - target) < 0.1:
            break
        gain *= float(mu.amp(target - measured))
    return gain, final, measured, peak, reduction


def report(n, narration, voice, bed, fx, placed, events, approved, final, stats, paths, lines=None):
    measured, peak, reduction = stats
    mono = lambda x: x.mean(axis=1)
    speech = mu.speech_gate(narration, n) > 0.9
    onsets = []
    for c in placed:
        if c["sound"] not in TRANSIENT:
            continue
        a = np.abs(c["audio"])
        onsets.append({"t": c["t"], "type": c["type"],
                       "onsetMs": round(float(np.argmax(a > 0.2 * a.max())) * 1000 / SR, 2),
                       "peakMs": round(float(np.argmax(a)) * 1000 / SR, 2)})
    # also detect each knock in the written effects file: first 2-4 ms energy jump near the event
    stem = mono(sf.read(paths["sfx"])[0])
    detected = []
    for c in (c for c in placed if c["sound"] == "knock"):
        at = int(round(c["t"] * SR))
        if at < SR // 10 or at > n - SR // 10:
            continue  # too close to the loop point to measure
        seg = mu.eq(stem[at - SR // 10: at + SR // 10], lambda f: (f > 300).astype(float))
        a = np.abs(seg)
        floor = np.quantile(a[:SR // 20], 0.99)
        hit = np.argmax(a > max(3 * floor, 0.2 * a.max()))
        detected.append(round(float(hit - SR // 10) * 1000 / SR, 2))
    k_band = lambda x: mu.eq(x, lambda f: ((f >= 1000) & (f < 4000)).astype(float))
    vb, fb = k_band(voice), k_band(fx)
    words = []
    for line in narration["lines"]:
        for w in line["words"]:
            a, b = int(w["start"] * SR), min(n, int(w["end"] * SR))
            words.append({"word": w["word"], "t": w["start"],
                          "voiceMinusSfxDb": round(mu.rms_db(voice[a:b], slice(None))
                                                   - mu.rms_db(fx[a:b], slice(None)), 1),
                          "voiceMinusSfxDb1to4k": round(mu.rms_db(vb[a:b], slice(None))
                                                        - mu.rms_db(fb[a:b], slice(None)), 1)})
    kinds = {}
    for c in placed:
        kinds.setdefault(c["type"], round(float(mu.db(loudest(c["audio"])) - mu.rms_db(voice, speech)), 1))
    diff = np.abs(np.diff(final, axis=0))
    result = {
        "seconds": n / SR, "samples": n, "sampleRate": SR, "events": len(events["events"]),
        "lufs": measured, "truePeakDbtp": peak, "maxLimiterReductionDb": round(reduction, 2),
        "clippedSamples": int((np.abs(final) >= 0.999).sum()),
        "loop": {"seamStep": round(float(np.abs(final[0] - final[-1]).max()), 6),
                 "p999Step": round(float(np.quantile(diff, 0.999)), 6),
                 "rms50msBeforeAfterDb": [round(mu.rms_db(x, slice(None)), 1)
                                          for x in (final[-SR // 20:], final[:SR // 20])]},
        "voiceMinusMusicDbInSpeech": round(mu.rms_db(voice, speech) - mu.rms_db(bed, speech), 1),
        "approvedVoiceMinusMusicDbInSpeech": approved,
        "voiceMinusSfxDbInSpeech": round(mu.rms_db(voice, speech) - mu.rms_db(fx, speech), 1),
        "minWordVoiceMinusSfxDb": min(w["voiceMinusSfxDb"] for w in words),
        "minWordVoiceMinusSfxDb1to4k": min(w["voiceMinusSfxDb1to4k"] for w in words),
        "worstWords": sorted(words, key=lambda w: w["voiceMinusSfxDb"])[:8],
        "loudest50msVsVoiceDb": kinds,
        "knockOnsetInFileMsAfterEvent": detected,
        "onsets": onsets,
    }
    if lines is not None:
        rows = []
        for i, line in enumerate(narration["lines"]):
            a, b = int(line["start"] * SR), min(n, int(line["end"] * SR))
            v = mu.rms_db(voice[a:b], slice(None))
            rows.append({"line": i + 1, "t": line["start"],
                         "text": " ".join(w["word"] for w in line["words"])[:60],
                         "voiceMinusMusicDb": round(v - mu.rms_db(bed[a:b], slice(None)), 1),
                         "voiceMinusSfxDb": round(v - mu.rms_db(fx[a:b], slice(None)), 1),
                         "voiceMinusBothDb": round(v - mu.rms_db(bed[a:b] + fx[a:b], slice(None)), 1),
                         "voiceMinusBothDb1to4k": round(mu.rms_db(vb[a:b], slice(None))
                                                        - mu.rms_db(k_band(bed[a:b] + fx[a:b]), slice(None)), 1)})
        result["worstLines"] = sorted(rows, key=lambda r: r["voiceMinusBothDb"])[:8]
        result["lines"] = rows
    (paths["dir"] / "measurements.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("onsets", "lines")}))
    print("max dry onset ms", max((o["onsetMs"] for o in onsets), default=0))


def main(story):
    base = ROOT / "stories" / story
    outdir = ROOT / "out" / story / "sfx"
    outdir.mkdir(parents=True, exist_ok=True)
    load = lambda p: json.loads((base / p).read_text())
    cfg, mcfg, events, narration = map(load, ("sfx.json", "music.json", "events.json", "audio/narration.json"))
    paths = {"dir": outdir, "sfx": base / "audio" / "sfx.wav", "mix": base / "audio" / "mix.wav"}
    voice_path = base / "audio" / "narration.wav"
    music, _ = sf.read(base / "audio" / "music.wav")
    n = int(round(events["duration"] * SR))
    if len(music) != n:
        raise SystemExit("music.wav and events.json differ in length: re-run kit/music.py")

    # the approved music-with-voice stems, straight from music.py
    with tempfile.TemporaryDirectory() as tmp:
        va, ma, _, speech, _ = mu.build_mix(mcfg, music, narration, voice_path, Path(tmp) / "ref.wav")
    voice = natural_voice(cfg["voice"], voice_path, n)
    bed = ma * mu.amp(mu.rms_db(voice, speech) - mu.rms_db(va, speech))  # same balance and ducking
    gate = mu.speech_gate(narration, n)
    fx, _, placed = build_sfx(cfg, events, n, mu.rms_db(voice, speech), gate)

    gain, final, measured, peak, reduction = master(cfg["master"], voice + bed + fx, paths["mix"])
    voice, bed, fx = voice * gain, bed * gain, fx * gain
    for c in placed:
        c["audio"] = c["audio"] * gain
    mu.write(paths["sfx"], fx)
    final, _ = sf.read(paths["mix"])

    sf.write(outdir / "loop-test.wav", np.concatenate([final, final]), SR, subtype="PCM_24")
    mu.picture(paths["sfx"], outdir / "spectrogram-sfx.png")
    mu.picture(paths["mix"], outdir / "spectrogram-mix.png")
    report(n, narration, voice, bed, fx, placed, events,
           round(mu.rms_db(va, speech) - mu.rms_db(ma, speech), 1), final,
           (measured, peak, reduction), paths, lines=True if "beds" in cfg else None)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: sfx.py <story-id>")
    main(sys.argv[1])
