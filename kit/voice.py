"""Narrate a story with Kokoro and derive the shot timings from the real audio.

usage: .venv/bin/python kit/voice.py <story-id> [--samples]

This is the default engine. voice.engine "voxcpm2" uses voice_vox.py instead.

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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

from narration import assemble, replace_words, trim, write

SR = 24000
REPO = "hexgrad/Kokoro-82M"
OPENERS = {'"', "'", "\u201c", "\u2018", "(", "["}


def spoken(text, say):
    """The text as given to Kokoro: listed whole words carry their phonemes, in misaki's link form."""
    return replace_words(text, say, lambda word: f"[{word}](/{say[word].strip('/')}/)")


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
    return trim(np.concatenate(chunks), words, SR)


def narrate(pipe, story, voice):
    cfg = story["voice"]
    lines = [speak(pipe, s["text"], voice, cfg["speed"], story["seed"], cfg.get("say")) for s in story["shots"]]
    return assemble(story, lines, SR, "voice.duration, voice.speed or voice.maxPause")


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
    write(story_dir, story, audio, SR, meta, speech, f"{cfg['name']} speed {cfg['speed']}",
          {"voice": cfg["name"], "speed": cfg["speed"]},
          "Kokoro predicted token timestamps, offset for silence trimming")


if __name__ == "__main__":
    main()
