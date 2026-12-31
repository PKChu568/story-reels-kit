"""Narrate a story with Kokoro and derive the shot timings from the real audio.

usage: .venv/bin/python kit/voice.py <story-id> [--samples]

Writes stories/<id>/audio/narration.wav, narration.json and ../timing.json.
Word times are Kokoro's own predicted token durations (token.start_ts/end_ts).
There is deliberately no fallback voice: if Kokoro fails, this script fails.

Optional voice.lockStarts keeps lines where they already are: a list of start times in seconds for the
first lines of the story (give 6 decimals to be exact to the sample). Only the lines after them are
spread over the rest of the video, and the loudness is set from the locked lines, so adding lines at
the end leaves the earlier sound unchanged. Without it, nothing is different.

Optional voice.say fixes pronunciation: a map from a word as written (case matters) to Kokoro's phonemes
for it, such as {"Balaam": "bˈAləm"}. Only the voice changes; captions and word lists keep the spelling.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

SR = 24000
REPO = "hexgrad/Kokoro-82M"
OPENERS = {'"', "'", "\u201c", "\u2018", "(", "["}
MAX_PAUSE = 1.8  # longest natural pause between lines, unless voice.maxPause says otherwise


def spoken(text, say):
    """The text as given to Kokoro: listed whole words carry their phonemes, in misaki's link form."""
    if not say:
        return text
    words = "|".join(re.escape(w) for w in sorted(say, key=len, reverse=True))
    return re.sub(rf"(?<![\w'\u2019])(?:{words})(?![\w]|['\u2019]\w)",
                  lambda m: f"[{m[0]}](/{say[m[0]].strip('/')}/)", text)


def speak(pipe, text, voice, speed, seed, say=None):
    """Return (audio, words) for one line, silence trimmed from both ends."""
    torch.manual_seed(seed)  # per line, so results do not depend on what ran before
    chunks, words, offset = [], [], 0.0
    opening, spaced = "", True  # quote marks waiting for their word; was there a space before?
    for r in pipe(spoken(text, say), voice=voice, speed=speed, split_pattern=r"\n+"):
        audio = r.audio.detach().cpu().numpy().astype(np.float32)
        for tk in r.tokens:
            if not any(c.isalnum() for c in tk.text):
                if tk.text in OPENERS and spaced:
                    opening += tk.text
                elif words:
                    words[-1]["word"] += tk.text
            elif tk.start_ts is None or tk.end_ts is None:
                raise RuntimeError(f"Kokoro gave no timing for token {tk.text!r} in {text!r}")
            else:
                words.append({"word": opening + tk.text, "start": offset + tk.start_ts, "end": offset + tk.end_ts})
                opening = ""
            spaced = bool(tk.whitespace)
        chunks.append(audio)
        offset += len(audio) / SR
    audio = np.concatenate(chunks)

    # Trim by 10 ms RMS windows, keeping a small margin so consonants survive.
    hop = SR // 100
    rms = np.array([np.sqrt(np.mean(audio[i:i + hop] ** 2)) for i in range(0, len(audio), hop)])
    loud = np.where(rms > 0.004)[0]
    a = max(0, loud[0] * hop - int(0.02 * SR))
    b = min(len(audio), (loud[-1] + 1) * hop + int(0.08 * SR))
    audio = audio[a:b].copy()
    fade = int(0.008 * SR)
    audio[:fade] *= np.linspace(0, 1, fade)
    audio[-fade:] *= np.linspace(1, 0, fade)
    dur = len(audio) / SR
    for w in words:
        w["start"] = min(max(w["start"] - a / SR, 0.0), dur)
        w["end"] = min(max(w["end"] - a / SR, 0.0), dur)
    return audio, words


def narrate(pipe, story, voice):
    cfg = story["voice"]
    lines = [speak(pipe, s["text"], voice, cfg["speed"], story["seed"], cfg.get("say")) for s in story["shots"]]
    speech = sum(len(a) / SR for a, _ in lines)
    locks = cfg.get("lockStarts", [])
    first = max(len(locks) - 1, 0)  # pauses are spread from this line on
    begin = locks[first] if locks else cfg["leadIn"]
    weights = [s["pause"] for s in story["shots"][first:-1]]
    spare = cfg["duration"] - begin - cfg["tail"] - sum(len(a) / SR for a, _ in lines[first:])
    unit = spare / sum(weights) if weights else 0.0
    pauses = [w * unit for w in weights] + [cfg["tail"]]
    longest = cfg.get("maxPause", MAX_PAUSE)
    for i in range(1, len(locks)):
        if locks[i - 1] + len(lines[i - 1][0]) / SR > locks[i]:
            raise SystemExit(f"voice.lockStarts: line {i} now runs past the locked start of line {i + 1}.")
    if not weights and spare < 0:
        raise SystemExit("voice.lockStarts: the last line and the tail run past the end of the video.")
    if weights and (min(pauses[:-1]) < 0.25 or max(pauses[:-1]) > longest):
        raise SystemExit(
            f"The script does not fit the video length: the narration alone lasts {speech:.1f}s and the video is "
            f"{cfg['duration']}s, which would make pauses of {min(pauses[:-1]):.2f}-{max(pauses[:-1]):.2f}s "
            f"(0.25-{longest:g}s is allowed). In story.json, shorten or lengthen the script, or change "
            "voice.duration, voice.speed or voice.maxPause.")

    for shot, (_, words) in zip(story["shots"], lines):
        if len(words) != len(shot["text"].split()):
            print(f"WARNING: shot {shot['id']}: the voice counts {len(words)} words but the text has "
                  f"{len(shot['text'].split())}, so its captions may be out of step. Write numbers and symbols as words.")

    total = int(round(cfg["duration"] * SR))
    out = np.zeros(total, dtype=np.float32)
    meta, t = [], cfg["leadIn"]
    pauses = [0.0] * first + pauses
    locked_peak = 0.0
    for n, (shot, (audio, words), pause) in enumerate(zip(story["shots"], lines, pauses)):
        if n < len(locks):
            t = locks[n]
        i = int(round(t * SR))
        out[i:i + len(audio)] = audio[: total - i]
        meta.append({
            "shot": shot["id"], "text": shot["text"],
            "start": round(i / SR, 3), "end": round((i + len(audio)) / SR, 3),
            "words": [{"word": w["word"], "start": round(i / SR + w["start"], 3),
                       "end": round(i / SR + w["end"], 3)} for w in words],
        })
        t += len(audio) / SR + pause
        if n < len(locks):
            locked_peak = max(locked_peak, np.abs(audio).max())
    if locks:
        gain = 0.89 / max(locked_peak, 1e-9)
        for n in range(len(locks), len(lines)):  # a louder new line is turned down on its own
            i = int(round(meta[n]["start"] * SR))
            j = int(round(meta[n]["end"] * SR))
            top = np.abs(out[i:j]).max() * gain
            if top > 0.89:
                out[i:j] *= 0.89 / top
        out *= gain
    else:
        out *= 0.89 / max(np.abs(out).max(), 1e-9)  # peak -1 dBFS
    return out, meta, speech


def shot_times(story, meta):
    cfg, fps = story["voice"], story["fps"]
    starts = [0.0]
    for prev, line in zip(meta, meta[1:]):
        cut = max(line["start"] - cfg["shotPreroll"], (prev["end"] + line["start"]) / 2)
        starts.append(round(cut * fps) / fps)  # cuts land on whole frames
    ends = starts[1:] + [cfg["duration"]]
    return [{"shot": m["shot"], "start": round(a, 4), "end": round(b, 4)}
            for m, a, b in zip(meta, starts, ends)]


def main():
    story_dir = ROOT / "stories" / sys.argv[1]
    story = json.loads((story_dir / "story.json").read_text())
    cfg = story["voice"]
    pipe = KPipeline(lang_code=cfg["lang"], repo_id=REPO, device="cpu")

    if "--samples" in sys.argv:
        sample_dir = ROOT / "out" / story["id"] / "voice-samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        for v in cfg["samples"]:
            p = pipe if v[0] == cfg["lang"] else KPipeline(lang_code=v[0], repo_id=REPO, device="cpu")
            lines = [speak(p, s["text"], v, cfg["speed"], story["seed"], cfg.get("say")) for s in story["shots"]]
            gap = np.zeros(int(0.6 * SR), dtype=np.float32)
            audio = np.concatenate([x for a, _ in lines for x in (a, gap)])
            sf.write(sample_dir / f"{v}.wav", audio, SR)
            speech = sum(len(a) for a, _ in lines) / SR
            print(f"sample {v}: speech only {speech:.2f}s")

    audio, meta, speech = narrate(pipe, story, cfg["name"])
    audio_dir = story_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    sf.write(audio_dir / "narration.wav", audio, SR, subtype="PCM_16")
    (audio_dir / "narration.json").write_text(json.dumps({
        "voice": cfg["name"], "speed": cfg["speed"], "duration": len(audio) / SR,
        "timingMethod": "Kokoro predicted token timestamps, offset for silence trimming",
        "lines": meta}, indent=2) + "\n")
    shots = shot_times(story, meta)
    (story_dir / "timing.json").write_text(json.dumps(
        {"fps": story["fps"], "duration": cfg["duration"], "shots": shots}, indent=2) + "\n")
    print(f"voice {cfg['name']} speed {cfg['speed']}: speech {speech:.2f}s, "
          f"first word {meta[0]['start']:.2f}s, last word ends {meta[-1]['end']:.2f}s, file {len(audio)/SR:.2f}s")
    for s, m in zip(shots, meta):
        print(f"  shot {s['shot']}: {s['start']:6.3f}-{s['end']:6.3f}  line {m['start']:6.3f}-{m['end']:6.3f}")


if __name__ == "__main__":
    main()
