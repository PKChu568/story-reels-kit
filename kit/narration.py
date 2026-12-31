"""What both voice engines share: silence trimming, spreading the pauses, shot times and writing the files.

voice.py (Kokoro, .venv) and voice_vox.py (VoxCPM2, .venv-voice) import this, so it needs only numpy and
soundfile. A "line" here is (audio, words) for one shot, and each word is {"word", "start", "end"} in
seconds from the start of that audio.
"""
import json
import re

import numpy as np
import soundfile as sf

MAX_PAUSE = 1.8  # longest natural pause between lines, unless voice.maxPause says otherwise


def replace_words(text, words, render):
    """`text` with each listed whole word (case matters) replaced by render(word)."""
    if not words:
        return text
    pattern = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.sub(rf"(?<![\w'\u2019])(?:{pattern})(?![\w]|['\u2019]\w)", lambda m: render(m[0]), text)


def trim(audio, words, sr, floor=0.004):
    """Cut silence (10 ms windows quieter than `floor` RMS) from both ends, and move the words to match."""
    # Keep a small margin so consonants survive.
    hop = sr // 100
    rms = np.array([np.sqrt(np.mean(audio[i:i + hop] ** 2)) for i in range(0, len(audio), hop)])
    loud = np.where(rms > floor)[0]
    a = max(0, loud[0] * hop - int(0.02 * sr))
    b = min(len(audio), (loud[-1] + 1) * hop + int(0.08 * sr))
    audio = audio[a:b].copy()
    fade = int(0.008 * sr)
    audio[:fade] *= np.linspace(0, 1, fade)
    audio[-fade:] *= np.linspace(1, 0, fade)
    dur = len(audio) / sr
    for w in words:
        w["start"] = min(max(w["start"] - a / sr, 0.0), dur)
        w["end"] = min(max(w["end"] - a / sr, 0.0), dur)
    return audio, words


def assemble(story, lines, sr, knobs):
    """Place the lines on a track as long as the video. Returns (audio, narration lines, seconds of speech).

    `knobs` names the story.json settings that change how long the narration is, for the error message.
    """
    cfg = story["voice"]
    speech = sum(len(a) / sr for a, _ in lines)
    locks = cfg.get("lockStarts", [])
    first = max(len(locks) - 1, 0)  # pauses are spread from this line on
    begin = locks[first] if locks else cfg["leadIn"]
    weights = [s["pause"] for s in story["shots"][first:-1]]
    spare = cfg["duration"] - begin - cfg["tail"] - sum(len(a) / sr for a, _ in lines[first:])
    unit = spare / sum(weights) if weights else 0.0
    pauses = [w * unit for w in weights] + [cfg["tail"]]
    longest = cfg.get("maxPause", MAX_PAUSE)
    for i in range(1, len(locks)):
        if locks[i - 1] + len(lines[i - 1][0]) / sr > locks[i]:
            raise SystemExit(f"voice.lockStarts: line {i} now runs past the locked start of line {i + 1}.")
    if not weights and spare < 0:
        raise SystemExit("voice.lockStarts: the last line and the tail run past the end of the video.")
    if weights and (min(pauses[:-1]) < 0.25 or max(pauses[:-1]) > longest):
        raise SystemExit(
            f"The script does not fit the video length: the narration alone lasts {speech:.1f}s and the video is "
            f"{cfg['duration']}s, which would make pauses of {min(pauses[:-1]):.2f}-{max(pauses[:-1]):.2f}s "
            f"(0.25-{longest:g}s is allowed). In story.json, shorten or lengthen the script, or change {knobs}.")

    for shot, (_, words) in zip(story["shots"], lines):
        if len(words) != len(shot["text"].split()):
            print(f"WARNING: shot {shot['id']}: the voice counts {len(words)} words but the text has "
                  f"{len(shot['text'].split())}, so its captions may be out of step. Write numbers and symbols as words.")

    total = int(round(cfg["duration"] * sr))
    out = np.zeros(total, dtype=np.float32)
    meta, t = [], cfg["leadIn"]
    pauses = [0.0] * first + pauses
    locked_peak = 0.0
    for n, (shot, (audio, words), pause) in enumerate(zip(story["shots"], lines, pauses)):
        if n < len(locks):
            t = locks[n]
        i = int(round(t * sr))
        out[i:i + len(audio)] = audio[: total - i]
        meta.append({
            "shot": shot["id"], "text": shot["text"],
            "start": round(i / sr, 3), "end": round((i + len(audio)) / sr, 3),
            "words": [{"word": w["word"], "start": round(i / sr + w["start"], 3),
                       "end": round(i / sr + w["end"], 3)} for w in words],
        })
        t += len(audio) / sr + pause
        if n < len(locks):
            locked_peak = max(locked_peak, np.abs(audio).max())
    if locks:
        gain = 0.89 / max(locked_peak, 1e-9)
        for n in range(len(locks), len(lines)):  # a louder new line is turned down on its own
            i = int(round(meta[n]["start"] * sr))
            j = int(round(meta[n]["end"] * sr))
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


def write(story_dir, story, audio, sr, meta, speech, label, about, method):
    """Write narration.wav, narration.json and timing.json, and print where every line landed."""
    audio_dir = story_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    sf.write(audio_dir / "narration.wav", audio, sr, subtype="PCM_16")
    (audio_dir / "narration.json").write_text(json.dumps({
        **about, "duration": len(audio) / sr, "timingMethod": method, "lines": meta}, indent=2) + "\n")
    shots = shot_times(story, meta)
    (story_dir / "timing.json").write_text(json.dumps(
        {"fps": story["fps"], "duration": story["voice"]["duration"], "shots": shots}, indent=2) + "\n")
    print(f"voice {label}: speech {speech:.2f}s, "
          f"first word {meta[0]['start']:.2f}s, last word ends {meta[-1]['end']:.2f}s, file {len(audio)/sr:.2f}s")
    for s, m in zip(shots, meta):
        print(f"  shot {s['shot']}: {s['start']:6.3f}-{s['end']:6.3f}  line {m['start']:6.3f}-{m['end']:6.3f}")
