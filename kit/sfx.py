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
    seed = cfg["seed"]
    buses, placed = {}, []
    cues = cue_list(cfg, events)
    for i, cue in enumerate(cues):
        key = f"{cue['type']}:{cue.get('by')}"
        p = cfg["events"].get(key) or cfg["events"].get(cue["type"])
        if p is None:
            raise SystemExit(f"sfx.json has no sound for event '{cue['type']}'")
        x = SOUNDS[p["sound"]](p, cue, np.random.default_rng([seed, i]))
        level = voice_level_db + p["levelDb"] + p.get("fadeStepDb", 0.0) * cue["index"]
        x = x * (mu.amp(level) / loudest(x))
        duck = p.get("duckDb", 0.0)
        bus = buses.setdefault(duck, np.zeros((n, 2)))
        mu.add_wrapped(bus, mu.pan(x, 0.0) * np.sqrt(2), cue["t"])
        placed.append({**cue, "sound": p["sound"], "audio": x})
    dry = sum(bus * mu.amp(-d * gate)[:, None] for d, bus in sorted(buses.items())) + np.zeros((n, 2))
    room = cfg["room"]
    dry = dry + room["wet"] * mu.reverb(dry, room["rt60"], room["predelay"], seed)
    w = wind(cfg["wind"], n, seed)
    w *= mu.amp(voice_level_db + cfg["wind"]["levelDb"]) / np.sqrt(np.mean(w ** 2))
    w *= mu.amp(-cfg["wind"]["duckDb"] * gate)[:, None]
    return dry + w, cues, placed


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


def report(n, narration, voice, bed, fx, placed, events, approved, final, stats, paths):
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
    (paths["dir"] / "measurements.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "onsets"}))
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
           (measured, peak, reduction), paths)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: sfx.py <story-id>")
    main(sys.argv[1])
