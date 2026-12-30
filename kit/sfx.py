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
"layers" adds weather and room sound that follows the camera (wind, stove, room tone,
leaves, summer evening, rain, rumble): see build_layers.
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


# ---------- a winter railway: steam, snow, clocks, a village ----------

def air(x, lo, hi, tail=0.0, wet=0.0, rng=None):
    """Band limit a sound and, if asked, give it its own little echoing room."""
    x = band(np.pad(x, (0, int(tail * SR))), lo, hi)
    if wet:
        u = times(tail)
        ir = noise(rng, len(u), 250, 3500) * np.exp(-u / (tail / 5)) * np.clip((u - 0.012) / 0.01, 0, 1)
        ir /= np.sqrt(np.sum(ir ** 2))
        n = len(x) + len(ir)
        x = x + wet * np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)[:len(x)]
    return x


def clock_tick(p, ev, rng):
    out = np.zeros(int(0.45 * SR))
    add_at(out, 0.0, thud(rng, p.get("pitch", 1350) * rng.uniform(0.98, 1.02), 0.006, 0.8, 4500))
    u = times(0.4)
    add_at(out, 0.002, 0.45 * modes(u, rng, [(310, 1.0, 0.05), (742, 0.5, 0.035), (1180, 0.2, 0.02)])
           * np.clip(u / 0.002, 0, 1))
    return edges(out, 0.001, 0.08)


def clock_hand(p, ev, rng):
    """A heavy hand pushed one minute on: a short ratchet, then it drops into place."""
    out = np.zeros(int(0.4 * SR))
    for i in range(4):
        add_at(out, 0.028 * i, 0.3 * thud(rng, rng.uniform(1500, 2100), 0.003, 1.2, 4500))
    add_at(out, 0.13, thud(rng, 520, 0.012, 0.9, 3000))
    u = times(0.22)
    add_at(out, 0.13, 0.25 * modes(u, rng, [(980, 1.0, 0.05), (1530, 0.5, 0.035)]) * np.clip(u / 0.002, 0, 1))
    return edges(out, 0.002, 0.05)


def glass(p, ev, rng):
    out = np.zeros(int(0.7 * SR))
    add_at(out, 0.0, 0.6 * thud(rng, 700, 0.005, 1.5, 4000))  # the little catch
    u = times(0.45)
    ring = modes(u, rng, [(1620, 1.0, 0.09), (2710, 0.45, 0.06), (3980, 0.15, 0.03)]) * np.clip(u / 0.004, 0, 1)
    if p.get("shut"):
        add_at(out, 0.1, thud(rng, 330, 0.014, 0.8, 2500))
        add_at(out, 0.1, 0.22 * ring)
    else:
        add_at(out, 0.04, 0.12 * ring)
        v = times(0.35)
        add_at(out, 0.08, 0.2 * noise(rng, len(v), 600, 2400) * np.sin(np.pi * v / v[-1]) ** 2 * (0.4 + bumps(v, rng, 30)))
    return edges(out, 0.002, 0.08)


def wall_clocks(p, ev, rng):
    """Many clocks all showing one time: they tick together, not quite to the millisecond."""
    seconds = ev.get("length", p.get("length", 4.0))
    out = np.zeros(int((seconds + 0.2) * SR))
    voices = [(rng.uniform(800, 2300), rng.uniform(0.004, 0.008), rng.uniform(0, 0.022), rng.uniform(0.3, 1.0))
              for _ in range(11)]
    for i in range(int(seconds)):
        for f, d, late, level in voices:
            add_at(out, i + late, level * thud(rng, f * (1.0 if i % 2 == 0 else 0.86), d, 0.6, 4200))
    out = air(out, 200, 4500, 1.2, 0.5, rng)
    t = np.arange(len(out)) / SR
    return edges(out * np.clip(t / 0.3, 0.15, 1) * np.clip((t[-1] - t) / 1.2, 0, 1), 0.001, 0.1)


def watch(p, ev, rng):
    out = np.zeros(int(0.9 * SR))
    mode = p.get("move", "open")
    u = times(0.2)
    case = modes(u, rng, [(2350, 1.0, 0.03), (3720, 0.4, 0.018)]) * np.clip(u / 0.0015, 0, 1)
    if mode == "wind":
        for i in range(11):
            add_at(out, i * 0.055 + rng.uniform(0, 0.008), rng.uniform(0.5, 1.0) * thud(rng, 2400, 0.002, 1.2, 5000))
    elif mode == "close":
        add_at(out, 0.0, thud(rng, 900, 0.006, 1.2, 4500))
        add_at(out, 0.0, 0.5 * case)
    else:
        add_at(out, 0.0, thud(rng, 1400, 0.003, 1.2, 4500))
        add_at(out, 0.035, 0.6 * case)
        for i in range(3):  # and now you can hear it going
            add_at(out, 0.2 + 0.2 * i, 0.16 * thud(rng, 2600, 0.0025, 0.6, 5000))
    return edges(out, 0.001, 0.05)


def brass_whistle(p, ev, rng):
    """A guard's pea whistle: two close pipes and the pea rolling, softened for headphones."""
    seconds = ev.get("length", p.get("length", 1.3))
    t = times(seconds)
    roll = 0.5 + 0.5 * np.sin(TAU * np.cumsum(31 + 5 * bumps(t, rng, 6)) / SR)
    rise = 1 - 0.04 * np.exp(-t / 0.05)
    out = np.zeros_like(t)
    for f, level in [(2090, 1.0), (2230, 0.7), (4180, 0.06)]:
        out += level * np.sin(TAU * np.cumsum(f * rise * (1 + 0.012 * (roll - 0.5))) / SR)
    out = out * (0.55 + 0.45 * roll) + 0.45 * noise(rng, len(t), 1700, 3200)
    env = np.clip(t / 0.07, 0, 1) * np.clip((seconds - t) / 0.18, 0, 1)
    return edges(air(out * env, 900, 3800, 0.9, 0.3, rng), 0.02, 0.3)


def engine_whistle(p, ev, rng):
    """A small steam engine's soft chime: three low pipes and a lot of breath."""
    seconds = ev.get("length", p.get("length", 2.0))
    t = times(seconds)
    bend = 1 - 0.05 * np.exp(-t / 0.18) - 0.025 * np.clip((t - seconds + 0.5) / 0.5, 0, 1)
    out = np.zeros_like(t)
    for f, level in [(mu.freq("E4"), 1.0), (mu.freq("G4"), 0.75), (mu.freq("B4"), 0.55)]:
        ph = TAU * np.cumsum(f * bend * (1 + 0.003 * bumps(t, rng, 7))) / SR
        out += level * (np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.07 * np.sin(3 * ph))
    out += 1.2 * noise(rng, len(t), 280, 1800)
    env = np.sin(np.pi / 2 * np.clip(t / 0.25, 0, 1)) ** 2 * np.clip((seconds - t) / 0.6, 0, 1) ** 1.5
    return edges(air(out * env, 180, 2600, 1.4, 0.45, rng), 0.03, 0.4)


def chuff(rng, strength=1.0, seconds=0.3):
    t = times(seconds)
    env = np.clip(t / 0.018, 0, 1) * np.exp(-t / (seconds * 0.28))
    puff = noise(rng, len(t), 160, 1500) * env + 0.35 * noise(rng, len(t), 1500, 4000) * env ** 2
    puff /= np.abs(puff).max()
    puff += 0.45 * np.sin(TAU * 72 * t) * env
    return edges(strength * puff, 0.004, 0.05)


def chuffs(seconds, first, last, rng):
    """Chuffs whose gap goes from `first` to `last` seconds: pulling away, running or stopping."""
    out = np.zeros(int((seconds + 0.6) * SR))
    at, i = 0.0, 0
    while at < seconds:
        gap = first + (last - first) * (at / seconds) ** 0.7
        add_at(out, at, chuff(rng, (1.0, 0.7, 0.85, 0.65)[i % 4] * rng.uniform(0.9, 1.1), min(0.45, gap * 1.1)))
        at, i = at + gap, i + 1
    return out


def train_start(p, ev, rng):
    seconds = ev.get("length", p.get("length", 6.0))
    out = chuffs(seconds, 1.15, 0.27, rng)
    t = np.arange(len(out)) / SR
    hiss = noise(rng, len(t), 1200, 5000) * np.exp(-t / 0.9) * np.clip(t / 0.08, 0, 1)
    out += 0.22 * hiss + 0.16 * noise(rng, len(t), 45, 220) * np.clip(t / 2.0, 0, 1)
    return edges(out * np.clip((t[-1] - t) / (0.35 * seconds), 0, 1) ** 0.8, 0.03, 0.2)


def train_stop(p, ev, rng):
    seconds = ev.get("length", p.get("length", 4.0))
    come = 0.65 * seconds
    out = np.zeros(int((seconds + 1.0) * SR))
    add_at(out, 0.0, chuffs(come, 0.34, 0.8, rng))
    t = np.arange(len(out)) / SR
    roll = noise(rng, len(t), 60, 450) * np.clip(t / 0.8, 0, 1) * np.clip((come + 0.6 - t) / 0.9, 0, 1)
    squeal = np.sin(TAU * np.cumsum(1500 - 90 * t / t[-1]) / SR) * (0.5 + bumps(t, rng, 30))
    squeal *= np.sin(np.pi * np.clip((t - come * 0.55) / (come * 0.55), 0, 1)) ** 2
    u = np.clip(t - come - 0.35, 0, None)
    psh = noise(rng, len(t), 900, 4800) * np.clip(u / 0.05, 0, 1) * np.exp(-u / 0.35)
    out += 0.3 * roll + 0.018 * squeal + 0.55 * psh
    add_at(out, come + 0.25, 0.5 * thud(rng, 80, 0.06, 0.8, 500))
    return edges(out, 0.2, 0.4)


def train_run(p, ev, rng):
    seconds = ev.get("length", p.get("length", 6.0))
    out = chuffs(seconds, 0.27, 0.27, rng)
    t = np.arange(len(out)) / SR
    for at in np.arange(0.1, seconds, 1.08):
        for off, level in [(0.0, 0.35), (0.14, 0.28)]:
            add_at(out, at + off, level * thud(rng, 210, 0.014, 1.2, 1800))
    out += 0.25 * noise(rng, len(t), 50, 380)
    out = air(out, 45, p.get("toneHz", 2200), 1.0, 0.35, rng)  # far off across the snow
    t = np.arange(len(out)) / SR
    env = np.clip(t / 1.2, 0, 1) * np.clip((t[-1] - t) / 1.8, 0, 1)
    return edges(out * env, 0.1, 0.3)


def carriage(p, ev, rng):
    """Wheels over rail joints, heard from a seat inside: da-dum, da-dum."""
    seconds = ev.get("length", p.get("length", 8.0))
    out = np.zeros(int((seconds + 0.5) * SR))
    for at in np.arange(0.2, seconds - 0.3, 0.92):
        for off, level in [(0.0, 1.0), (0.13, 0.75), (0.40, 0.6), (0.53, 0.45)]:
            joint = thud(rng, rng.uniform(92, 118), 0.028, 0.9, 700)
            add_at(out, at + off + rng.uniform(-0.006, 0.006), level * joint)
    t = np.arange(len(out)) / SR
    out += 0.18 * noise(rng, len(t), 60, 420) * (0.8 + 0.2 * bumps(t, rng, 3))
    env = np.clip(t / 0.8, 0, 1) * np.clip((t[-1] - t) / 1.0, 0, 1)
    return edges(band(out, 40, 1100) * env, 0.05, 0.2)


def steam(p, ev, rng):
    seconds = ev.get("length", p.get("length", 2.0))
    t = times(seconds)
    env = np.clip(t / 0.15, 0, 1) * np.clip((seconds - t) / (0.6 * seconds), 0, 1) ** 1.6
    x = noise(rng, len(t), 1100, 5200) + 0.5 * noise(rng, len(t), 300, 1100)
    return edges(x * env * (0.75 + 0.25 * bumps(t, rng, 12)), 0.04, 0.1)


def carriage_door(p, ev, rng):
    out = np.zeros(int(0.9 * SR))
    if p.get("shut"):
        add_at(out, 0.0, thud(rng, 88, 0.055, 0.8, 900))
        add_at(out, 0.012, 0.45 * thud(rng, 430, 0.012, 1.3, 3000))
        add_at(out, 0.11, 0.25 * thud(rng, 700, 0.006, 1.5, 3500))
    else:
        add_at(out, 0.0, 0.7 * thud(rng, 600, 0.007, 1.5, 3500))
        add_at(out, 0.07, 0.5 * thud(rng, 170, 0.02, 1.0, 1400))
        add_at(out, 0.15, 0.16 * squeak(rng, 0.55, 250, 1800))
    return edges(out, 0.002, 0.1)


def squeak(rng, seconds, low, high):
    """A short wooden or hinge complaint, normalised to 1. The catches come at uneven moments, each
    with its own pitch, over a little dry friction, so it never sounds like a ratchet."""
    n = int(seconds * SR)
    out = np.zeros(n + int(0.03 * SR))
    u = times(0.025)
    base = rng.uniform(0.85, 1.15)
    at = 0.0
    while at < seconds:
        x = at / seconds
        k = base * (0.8 + 0.5 * np.sin(np.pi * x) + rng.uniform(-0.18, 0.18))
        ring = modes(u, rng, [(610 * k, 1.0, 0.005), (980 * k * rng.uniform(0.9, 1.1), 0.55, 0.004),
                              (1630 * k * rng.uniform(0.85, 1.15), 0.25, 0.003)])
        add_at(out, at, rng.uniform(0.15, 1.0) ** 1.5 * ring)
        at += np.exp(rng.normal(0, 0.55)) / (38 + 45 * np.sin(np.pi * x) ** 2)
    t = np.arange(len(out)) / SR
    out /= np.abs(out).max() + 1e-9
    out += 0.12 * noise(rng, len(t), 350, 2800) * (0.3 + bumps(t, rng, 30))
    out *= np.clip(np.sin(np.pi * np.clip(t / seconds, 0, 1)), 0, 1) ** 0.7 * (0.35 + 0.65 * bumps(t, rng, 11))
    out = band(out, low, high)
    return edges(out / (np.abs(out).max() + 1e-9), 0.02, 0.04)


def wood_door(p, ev, rng):
    mode = p.get("move", "open")
    out = np.zeros(int(1.3 * SR))
    if mode == "bang":
        add_at(out, 0.0, 0.7 * thud(rng, 85, 0.07, 1.0, 1600))
        add_at(out, 0.015, 0.45 * thud(rng, 240, 0.03, 1.2, 2600))
        u = times(0.5)  # the panel and the latch ring: what a small speaker can carry
        add_at(out, 0.004, 0.55 * modes(u, rng, [(390, 1.0, 0.07), (640, 0.8, 0.055), (1070, 0.45, 0.035)])
               * np.clip(u / 0.006, 0, 1))
        for at, level in [(0.13, 0.25), (0.22, 0.12), (0.3, 0.06)]:
            add_at(out, at, level * thud(rng, 620, 0.008, 1.5, 3500))
    elif mode == "close":
        add_at(out, 0.0, 0.14 * squeak(rng, 0.3, 300, 2000))
        add_at(out, 0.3, thud(rng, 105, 0.045, 0.7, 900))
        add_at(out, 0.37, 0.4 * thud(rng, 800, 0.006, 1.6, 3800))
    else:
        add_at(out, 0.0, 0.55 * thud(rng, 750, 0.006, 1.6, 3800))
        add_at(out, 0.09, 0.3 * thud(rng, 260, 0.015, 1.0, 1800))
        add_at(out, 0.14, 0.3 * squeak(rng, 0.7, 250, 2200))
    return edges(out, 0.002, 0.15)


def gate_swing(p, ev, rng):
    out = np.zeros(int(1.2 * SR))
    u = times(0.4)
    iron = modes(u, rng, [(430, 1.0, 0.07), (1130, 0.45, 0.045), (1890, 0.2, 0.025)]) * np.clip(u / 0.002, 0, 1)
    if p.get("bang"):
        for at, level in [(0.0, 1.0), (0.17, 0.4), (0.29, 0.18)]:
            add_at(out, at, 0.8 * level * iron)
            add_at(out, at, 0.7 * level * thud(rng, 130, 0.03, 1.0, 2200))
    else:
        add_at(out, 0.0, 0.22 * iron)
        add_at(out, 0.08, 0.5 * squeak(rng, 0.8, 500, 3200))
    return edges(out, 0.002, 0.15)


def step_snow(p, ev, rng):
    """Packed snow giving way: a soft heel, then a squeaky crunch as the weight comes on."""
    t = times(0.3)
    env = np.clip(t / 0.02, 0, 1) * np.exp(-np.clip(t - 0.06, 0, None) / 0.05)
    grains = crackle(t, rng, 520, 700, 4200, 0.0018)
    grains /= np.abs(grains).max() + 1e-9
    body = noise(rng, len(t), 300, 2200) * (0.4 + bumps(t, rng, 70))
    out = (grains + 0.16 * body) * env
    add_at(out, 0.0, 0.3 * thud(rng, rng.uniform(85, 110), 0.02, 0.3, 500))
    return edges(out * rng.uniform(0.85, 1.1), 0.003, 0.05)


def step_wood(p, ev, rng):
    out = np.zeros(int(0.3 * SR))
    k = rng.uniform(0.94, 1.06)
    add_at(out, 0.0, thud(rng, 120 * k, 0.025, 0.7, 1400))
    u = times(0.15)
    add_at(out, 0.0, 0.3 * modes(u, rng, [(265 * k, 1.0, 0.03), (610 * k, 0.5, 0.018)]) * np.clip(u / 0.002, 0, 1))
    add_at(out, 0.06, 0.2 * thud(rng, 420 * k, 0.008, 1.4, 2800))
    return edges(out, 0.002, 0.04)


def step_stone(p, ev, rng):
    out = np.zeros(int(0.35 * SR))
    add_at(out, 0.0, thud(rng, rng.uniform(150, 190), 0.012, 1.5, 3800))
    add_at(out, 0.07, 0.3 * thud(rng, rng.uniform(420, 520), 0.007, 1.8, 3500))
    return edges(air(out, 100, 4000, 0.6, 0.3, rng), 0.002, 0.1)


def stamp(p, ev, rng):
    out = np.zeros(int(0.8 * SR))
    for at, level in [(0.0, 1.0), (0.27, 0.8)]:
        add_at(out, at, level * thud(rng, 92, 0.04, 0.8, 900))
        add_at(out, at + 0.015, 0.35 * level * step_snow(p, ev, rng))
    return edges(out, 0.003, 0.08)


def ladder(p, ev, rng):
    out = np.zeros(int(0.7 * SR))
    u = times(0.2)
    k = rng.uniform(0.93, 1.07)
    ring = modes(u, rng, [(330 * k, 1.0, 0.04), (790 * k, 0.45, 0.022), (1340 * k, 0.15, 0.012)])
    ring = ring * np.clip(u / 0.002, 0, 1)
    if p.get("set"):  # both feet down, then the top meets the post
        add_at(out, 0.0, thud(rng, 110, 0.03, 0.9, 1500))
        add_at(out, 0.05, 0.6 * thud(rng, 130, 0.025, 0.9, 1500))
        add_at(out, 0.28, 0.45 * ring)
        add_at(out, 0.28, 0.6 * thud(rng, 240, 0.015, 1.0, 2000))
    else:
        add_at(out, 0.0, thud(rng, 175 * k, 0.015, 0.8, 1800))
        add_at(out, 0.0, 0.4 * ring)
        add_at(out, 0.05, 0.08 * squeak(rng, 0.22, 400, 2000))
    return edges(out, 0.002, 0.06)


def pour(p, ev, rng):
    """Tea into a tin cup: a thin stream and bubbles whose note climbs as it fills."""
    seconds = ev.get("length", p.get("length", 2.2))
    t = times(seconds + 0.15)
    x = np.clip(t / seconds, 0, 1)
    env = np.clip(t / 0.12, 0, 1) * np.clip((seconds - t) / 0.3, 0, 1)
    out = 0.3 * noise(rng, len(t), 900, 4200) * (0.6 + 0.4 * bumps(t, rng, 45))
    u = times(0.05)
    for at in np.sort(rng.uniform(0, seconds - 0.1, int(34 * seconds))):
        f = (520 + 900 * (at / seconds)) * rng.uniform(0.85, 1.18)
        drop = np.sin(TAU * np.cumsum(f * (1 + 0.6 * u / u[-1])) / SR) * np.sin(np.pi * u / u[-1]) ** 2
        add_at(out, at, rng.uniform(0.15, 0.55) * drop)
    out += 0.12 * np.sin(TAU * np.cumsum(420 + 640 * x) / SR) * bumps(t, rng, 25)
    return edges(out * env, 0.03, 0.08)


def scribble(p, ev, rng):
    t = times(ev.get("length", p.get("length", 1.4)))
    stroke = np.abs(np.sin(TAU * 4.1 * t + 3 * bumps(t, rng, 3))) ** 0.8
    words = np.convolve((bumps(t, rng, 4) > 0.22).astype(float), np.ones(960) / 960, "same")
    env = np.convolve(stroke * words, np.ones(360) / 360, "same") * np.clip(np.minimum(t, t[-1] - t) / 0.08, 0, 1)
    return edges(noise(rng, len(t), 1500, 5200) * env * (0.5 + bumps(t, rng, 260)), 0.02, 0.06)


def folder(p, ev, rng):
    out = np.zeros(int(0.8 * SR))
    add_at(out, 0.0, 0.8 * paper(p, {"length": 0.4}, rng))
    add_at(out, 0.42, 0.25 * thud(rng, 150, 0.02, 1.4, 1800))
    return edges(out, 0.005, 0.08)


def chair(p, ev, rng):
    out = np.zeros(int(0.9 * SR))
    add_at(out, 0.0, 0.5 * squeak(rng, p.get("length", 0.55), 180, p.get("toneHz", 1500)))
    add_at(out, 0.02, 0.4 * thud(rng, p.get("pitch", 130), 0.03, 0.6, 700))
    return edges(out, 0.004, 0.1)


def stove_door(p, ev, rng):
    out = np.zeros(int(1.0 * SR))
    u = times(0.45)
    iron = modes(u, rng, [(235, 1.0, 0.09), (590, 0.5, 0.06), (1370, 0.2, 0.03)]) * np.clip(u / 0.002, 0, 1)
    add_at(out, 0.0, 0.35 * iron)
    add_at(out, 0.0, thud(rng, 120, 0.025, 1.0, 1500))
    add_at(out, 0.1, 0.18 * squeak(rng, 0.45, 400, 2400))
    return edges(out, 0.002, 0.1)


def ember_pop(p, ev, rng):
    out = np.zeros(int(0.3 * SR))
    add_at(out, 0.0, thud(rng, rng.uniform(600, 900), 0.004, 2.0, 4200))
    add_at(out, rng.uniform(0.05, 0.11), 0.4 * thud(rng, rng.uniform(900, 1400), 0.003, 2.0, 4500))
    return edges(out, 0.001, 0.02)


def crowd(p, ev, rng):
    """Many friendly voices at once, no words."""
    seconds = ev.get("length", p.get("length", 6.0))
    out = np.zeros(int((seconds + 0.5) * SR))
    for _ in range(p.get("people", 7)):
        at, f0 = rng.uniform(0, 0.8), rng.uniform(105, 260)
        loud = rng.uniform(0.4, 1.0)
        while at < seconds - 0.3:
            for _ in range(int(rng.integers(3, 8))):
                d = rng.uniform(0.09, 0.22)
                centres = (rng.uniform(320, 720), rng.uniform(900, 1900), 2500)
                v = voiced_syllable(rng, d, f0 * rng.uniform(0.85, 1.25), centres, 0.15)
                add_at(out, at, loud * v / (np.abs(v).max() + 1e-9))
                at += d * rng.uniform(0.75, 1.0)
            at += rng.uniform(0.15, 0.8)
    out = air(out, 160, 1900, 0.7, 0.45, rng)
    t = np.arange(len(out)) / SR
    env = np.clip(t / 0.9, 0, 1) * np.clip((seconds + 0.2 - t) / 1.6, 0, 1)
    return edges(out * env, 0.08, 0.2)


def breath(p, ev, rng):
    seconds = ev.get("length", p.get("length", 2.0))
    out = np.zeros(int((seconds + 0.4) * SR))
    at, i = 0.0, 0
    while at < seconds:
        d = 0.28 if i % 2 == 0 else 0.22
        t = times(d)
        centres = (560, 1500, 2600) if i % 2 == 0 else (750, 1150, 2500)
        v = formant(rng.standard_normal(len(t)), centres, (260, 380, 600)) * np.sin(np.pi * t / t[-1]) ** 1.6
        add_at(out, at, (1.0 if i % 2 == 0 else 0.7) * v / (np.abs(v).max() + 1e-9))
        at, i = at + d + 0.07, i + 1
    return edges(band(out, 250, 3200), 0.02, 0.1)


def lantern(p, ev, rng):
    out = np.zeros(int(0.8 * SR))
    u = times(0.25)
    for at in (0.0, 0.09, 0.27, 0.36, 0.52):
        k = rng.uniform(0.92, 1.08)
        ting = modes(u, rng, [(1480 * k, 1.0, 0.035), (2390 * k, 0.5, 0.025), (3610 * k, 0.15, 0.012)])
        add_at(out, at + rng.uniform(0, 0.02), rng.uniform(0.3, 1.0) * ting * np.clip(u / 0.002, 0, 1))
    return edges(out, 0.002, 0.1)


def slip(p, ev, rng):
    out = np.zeros(int(0.8 * SR))
    t = times(0.35)
    skid = noise(rng, len(t), 900, 4200) * np.clip(np.sin(np.pi * t / t[-1]), 0, 1) ** 0.8 * (0.5 + bumps(t, rng, 90))
    add_at(out, 0.0, skid / np.abs(skid).max() * 0.6)
    add_at(out, 0.34, thud(rng, 90, 0.05, 0.9, 900))
    return edges(out, 0.01, 0.1)


def snow_fall(p, ev, rng):
    """A soft heavy landing in snow."""
    t = times(0.6)
    env = np.clip(t / 0.015, 0, 1) * np.exp(-t / 0.09)
    out = 0.6 * noise(rng, len(t), 150, 1800) * env * (0.5 + bumps(t, rng, 60))
    add_at(out, 0.0, thud(rng, 72, 0.06, 0.4, 500))
    return edges(out, 0.003, 0.15)


SOUNDS.update({f.__name__: f for f in (
    clock_tick, clock_hand, glass, wall_clocks, watch, brass_whistle, engine_whistle, train_start, train_stop,
    train_run, carriage, steam, carriage_door, wood_door, gate_swing, step_snow, step_wood, step_stone, stamp,
    ladder, pour, scribble, folder, chair, stove_door, ember_pop, crowd, breath, lantern, slip, snow_fall)})


# ---------- layers: weather and room sound that follows the camera ----------

def layer_wind(rng, n, p):
    """Wind with slow gusts: a low body, and a brighter edge that only comes with a gust."""
    t = np.arange(n) / SR

    def wander(period):
        k = int(t[-1] / period) + 3
        at = np.arange(k) * period
        return np.interp(t, at, rng.uniform(0, 1, k))

    gust = mu.smooth_circular(wander(p.get("gustSeconds", 4.5)), 2.5)
    low = shaped(rng, n, 90, p.get("lowTopHz", 550), 0.7)
    mid = shaped(rng, n, 300, p.get("topHz", 1300), 0.6)
    out = low * (0.55 + 0.7 * gust) + mid * p.get("edge", 0.8) * gust ** 2
    whistle_at = p.get("whistleHz")
    if whistle_at:
        out += p.get("whistle", 0.12) * shaped(rng, n, whistle_at * 0.96, whistle_at * 1.04, 0.0, 6) * gust ** 4
    return out


def layer_air(rng, n, p):
    """Room tone: soft low noise, with an optional hum."""
    x = shaped(rng, n, p.get("lowHz", 80), p.get("highHz", 700), 0.8)
    for f in p.get("ringHz", []):  # a big bare room rings faintly
        x += 0.35 * shaped(rng, n, f * 0.985, f * 1.015, 0.0, 6)
    return x


def scatter(rng, n, out, per_second, make):
    for at in np.sort(rng.uniform(0, n / SR - 1.0, int(per_second * n / SR))):
        add_at(out, at, make())


def layer_stove(rng, n, p):
    """A small iron stove: a low breathing roar, fine crackle and now and then a knot popping."""
    t = np.arange(n) / SR
    k = int(t[-1] * 3) + 3
    breathe = np.interp(t * 3, np.arange(k), rng.uniform(0, 1, k))
    out = shaped(rng, n, 70, 420, 0.8) * (0.75 + 0.5 * breathe)
    u = times(0.012)

    def spark(level, decay, lo):
        x = rng.standard_normal(len(u)) * np.exp(-u / decay) * np.clip(u / 0.0006, 0, 1)
        return level * rng.uniform(0.2, 1.0) ** 2 * np.diff(x, prepend=0.0) * lo

    fine, pops = np.zeros(n), np.zeros(n)
    scatter(rng, n, fine, p.get("crackle", 7.0), lambda: spark(3.0, 0.0012, 1.0))
    scatter(rng, n, pops, p.get("pops", 0.35), lambda: spark(9.0, 0.0030, 1.0))
    crack = fine + pops
    f = np.fft.rfftfreq(n, 1 / SR)
    crack = np.fft.irfft(np.fft.rfft(crack) * mu.highpass(np.maximum(f, 1e-3), 500, 2) * mu.lowpass(f, 4500, 2), n)
    return out + crack


def layer_leaves(rng, n, p):
    """A light autumn wind that stirs dry leaves now and then."""
    out = 0.8 * layer_wind(rng, n, {"gustSeconds": 3.5, "lowTopHz": 500, "topHz": 1500, "edge": 0.5})
    rustle = np.zeros(n)

    def one():
        t = times(rng.uniform(0.5, 1.4))
        x = crackle(t, rng, 130, 900, 5000, 0.004) * np.sin(np.pi * t / t[-1]) ** 2
        return rng.uniform(0.4, 1.0) * x / (np.abs(x).max() + 1e-9)

    scatter(rng, n, rustle, p.get("rustles", 0.55), one)
    return out + 5.0 * rustle


def layer_evening(rng, n, p):
    """A summer evening: a few soft crickets and, rarely, a bird settling."""
    t = np.arange(n) / SR
    out = 0.5 * shaped(rng, n, 150, 900, 0.8)
    for f, rate, level in [(3900, 1.7, 0.5), (4250, 2.1, 0.3), (3600, 1.35, 0.25)]:
        trill = np.clip(np.sin(TAU * 27 * t + rng.uniform(0, TAU)), 0, 1) ** 2
        song = np.clip(2.0 * np.sin(TAU * rate * t + rng.uniform(0, TAU)) - 0.6, 0, 1)
        out += level * np.sin(TAU * f * t + rng.uniform(0, TAU)) * trill * song
    birds = np.zeros(n)

    def call():
        x = np.zeros(int(0.7 * SR))
        u = times(0.11)
        for i in range(int(rng.integers(2, 5))):
            f = rng.uniform(2000, 2900) * (1 + 0.18 * np.sin(np.pi * u / u[-1]))
            add_at(x, 0.15 * i, np.sin(TAU * np.cumsum(f) / SR) * np.sin(np.pi * u / u[-1]) ** 2)
        return x

    scatter(rng, n, birds, p.get("birds", 0.18), call)
    return out + 0.9 * birds


def layer_rain(rng, n, p):
    return 0.8 * shaped(rng, n, 450, 5500, 0.45) + 0.45 * drops(rng, n, 120, [(1300, 2200), (2300, 3600)], 0.004)


def layer_rumble(rng, n, p):
    t = np.arange(n) / SR
    k = int(t[-1] * 2) + 3
    sway = np.interp(t * 2, np.arange(k), rng.uniform(0, 1, k))
    return shaped(rng, n, 40, 320, 0.8) * (0.8 + 0.4 * sway) + 0.12 * shaped(rng, n, 500, 2200, 0.8)


LAYERS = {"wind": layer_wind, "air": layer_air, "stove": layer_stove, "leaves": layer_leaves,
          "evening": layer_evening, "rain": layer_rain, "rumble": layer_rumble}


def build_layers(cfg, events, n, voice_level_db, gate):
    """Stereo weather and room sound. Each layer has a kind and a level; each place says how much of
    each layer is heard there ("places": [[shot, seconds into it, place]])."""
    c, seed = cfg["layers"], cfg["seed"]
    shots = {s["shot"]: s for s in events["shots"]}
    cuts = [s["start"] for s in events["shots"]]
    places = sorted((shots[s]["start"] + off, name) for s, off, name in c["places"])
    out = np.zeros((n, 2))
    for i, (name, p) in enumerate(c["sounds"].items()):
        # gains are linear multipliers; 0 where the place does not list the layer
        there = curve(n, [(t, float(c["rooms"][place].get(name, 0.0))) for t, place in places],
                      cuts, c.get("fade", 0.4), c.get("glide", 2.0))
        if not there.any():
            continue
        level = mu.amp(voice_level_db + p["levelDb"])
        duck = mu.amp(-p.get("duckDb", c.get("duckDb", 3.0)) * gate)
        for ch in range(2):
            x = LAYERS[p["kind"]](np.random.default_rng([seed, 7400, i, ch]), n, p)
            x *= level / np.sqrt(np.mean(x ** 2))
            out[:, ch] += x * there * duck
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
    if "layers" in cfg:
        dry += build_layers(cfg, events, n, voice_level_db, gate)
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
           (measured, peak, reduction), paths, lines=True if "beds" in cfg or "layers" in cfg else None)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: sfx.py <story-id>")
    main(sys.argv[1])
