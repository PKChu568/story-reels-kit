"""Narrate a story with VoxCPM2 (voice.engine "voxcpm2") and derive the shot timings from the real audio.

usage: .venv-voice/bin/python kit/voice_vox.py <story-id>

Writes the same stories/<id>/audio/narration.wav, narration.json and ../timing.json as voice.py.
The voice is a saved one from kit/voices/ (voice.name). A shot with an "emotion" is spoken from the voice's clip
plus that style note; a shot without one from the clip plus its transcript, which is steadier. The two are never
combined, because the note is then read aloud.

The model reports no word times and sometimes drops or adds words, so each take is checked with a speech
recogniser and timed with a forced aligner. A bad take is made again with the next seed, in a fixed order.
Good takes are kept in audio/cache/, so only changed lines are recorded again. There is no fallback voice.

voice.say here is a plain spelling for the voice to read, such as {"Alder": "Allder"}; captions keep the word.
"""
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
# large model files stall part way with Hugging Face's newer transfer method, so plain downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import mlx.core as mx
import numpy as np
import soundfile as sf
from huggingface_hub import constants, snapshot_download

from narration import assemble, replace_words, trim, write
from wordcheck import matches, names, tokens

# pinned: another version of any of them can change the sound or the timings
VOICE_MODEL = ("mlx-community/VoxCPM2-bf16", "a7fb80d9056983135a54ca3f71fcc5a637ccddf5")
ALIGNER = ("mlx-community/Qwen3-ForcedAligner-0.6B-8bit", "0e1a68e91d815300c7c9754b2a7639378b23db15")
RECOGNISER = ("mlx-community/whisper-small.en-asr-fp16", "0184174e26a8143e8bc4289394006bd37aeed7c4")
VOICES = ROOT / "kit" / "voices"
SR = 48000
STEPS, CFG, MAX_PATCHES = 10, 2.0, 600
TRIES, SEED_STEP = 6, 101  # seeds tried for a line: the story's seed, then 101 more each time
VERSION = 1  # raise it when the way a take is made, trimmed, checked or timed changes: it empties the cache
TARGET_DB, WHISPER_DB = -23.0, -33.0


def parts_of(shot, voice):
    """What is said in a shot, as a list of parts. One speaker for now; each part is recorded on its own."""
    return [{"speaker": voice, "text": shot["text"], "emotion": shot.get("emotion")}]


def load_voice(name):
    clip = VOICES / f"{name}.flac"
    return clip, json.loads((VOICES / f"{name}.json").read_text())["transcript"]


def complete(folder):
    """All the weight files listed in the model's index are there."""
    index = folder / "model.safetensors.index.json"
    return index.exists() and all((folder / f).exists() for f in set(json.loads(index.read_text())["weight_map"].values()))


def fetch_models():
    """Download whichever of the three pinned models is missing, then forbid any other download."""
    for repo, revision in (VOICE_MODEL, ALIGNER, RECOGNISER):
        folder = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
        if not complete(folder):
            print(f"downloading {repo} (first time only)", flush=True)
            snapshot_download(repo, revision=revision)
    constants.HF_HUB_OFFLINE = True


class Models:
    """The three models, loaded on first use, so a fully cached story loads none."""

    def __init__(self):
        self.loaded = {}
        # MLX keeps freed buffers for reuse. Without a limit a long story peaks near 17 GB; with it, under 12 GB,
        # at the same speed
        mx.set_cache_limit(250 * 10 ** 6)

    def get(self, spec):
        if not self.loaded:
            fetch_models()
        if spec not in self.loaded:
            from mlx_audio.stt import load as load_stt
            from mlx_audio.tts.utils import load_model as load_tts
            load = load_tts if spec == VOICE_MODEL else load_stt
            self.loaded[spec] = load(spec[0], revision=spec[1])
        return self.loaded[spec]

    def speak(self, text, clip, transcript, emotion, seed):
        model = self.get(VOICE_MODEL)
        mode = {"instruct": emotion} if emotion else {"prompt_audio": str(clip), "prompt_text": transcript}
        mx.random.seed(seed)
        result = next(iter(model.generate(text=text, ref_audio=str(clip), inference_timesteps=STEPS, cfg_value=CFG,
                                          max_tokens=MAX_PATCHES, **mode)))
        return np.array(result.audio.astype(mx.float32))

    def hear(self, audio16k):
        # temperature 0 only: the usual fallback to random sampling would make the check differ between runs
        return self.get(RECOGNISER).generate(mx.array(audio16k), language="en", temperature=0.0,
                                             condition_on_previous_text=False, verbose=None).text.strip()

    def align(self, audio16k, text):
        return list(self.get(ALIGNER).generate(audio=mx.array(audio16k), text=text, language="English"))


def to_16k(audio):
    from mlx_audio.utils import resample_audio
    return np.asarray(resample_audio(audio, SR, 16000), dtype=np.float32)


def windows(audio, seconds):
    n = int(SR * seconds)
    return np.array([np.sqrt(np.mean(audio[i:i + n] ** 2)) for i in range(0, len(audio), n)])


def length_problem(text, seconds):
    """A take far longer or shorter than its words need has something added or lost, even if it reads well."""
    words = len(tokens(text))
    breaks = len(re.findall(r"[,.;:!?\u2026\u2014][\"'\u201d\u2019]?\s", text))  # pauses inside the line
    low, high = 0.14 * words, 0.55 * words + 1.2 + 0.5 * breaks
    if not low <= seconds <= high:
        return f"it is {seconds:.1f}s long, and {low:.1f}-{high:.1f}s is expected"
    return None


def word_times(models, audio16k, text, say, seconds):
    """A time for every word of `text` as written (what captions.js counts), from audio of the spoken form."""
    written = text.split()
    groups = []  # what the aligner is given for each written word: letters and digits only, hyphens split
    for word in written:
        pieces = re.split(r"[\s\-\u2013\u2014/]+", replace_words(word, say, say.get).replace("\u2019", "'"))
        cleaned = ["".join(c for c in p if c == "'" or unicodedata.category(c)[0] in "LN") for p in pieces]
        groups.append([p for p in cleaned if p])
    flat = [p for group in groups for p in group]
    items = models.align(audio16k, " ".join(flat))
    if len(items) != len(flat):
        raise RuntimeError(f"the aligner timed {len(items)} words, not {len(flat)}, in {text!r}")
    words, used, start, end = [], 0, -1.0, 0.0
    for word, group in zip(written, groups):
        mine = items[used:used + len(group)]
        used += len(group)
        # captions highlight by start time, so no two words may share one (the aligner works in 80 ms steps)
        start = min(max(mine[0].start_time if mine else end, start + 0.02), seconds)
        end = min(max(mine[-1].end_time if mine else start, start), seconds)
        words.append({"word": word, "start": start, "end": end})
    return words


def record(models, story, shot, part, known):
    """Return (audio, words, seed) for one part: the first seed whose take passes the checks."""
    say = story["voice"].get("say", {})
    text = part["text"]
    spoken = replace_words(text, say, say.get)
    clip, transcript = load_voice(part["speaker"])
    failures = []
    for n in range(TRIES):
        seed = story["seed"] + n * SEED_STEP
        audio = models.speak(spoken, clip, transcript, part["emotion"], seed)
        loud = windows(audio, 0.01).max()
        if loud < 1e-4:
            failures.append(f"seed {seed}: silence")
            continue
        audio, _ = trim(audio, [], SR, floor=0.01 * loud)  # relative, because a whisper is very quiet
        audio16k = to_16k(audio)
        heard = models.hear(audio16k)
        problem = length_problem(spoken, len(audio) / SR)
        if not problem and not (matches(text, heard, known) or matches(spoken, heard, known)):
            problem = "the words differ"
        if not problem:
            return audio, word_times(models, audio16k, text, say, len(audio) / SR), seed
        failures.append(f"seed {seed}: {problem}; heard \"{heard}\"")
        print(f"  shot {shot['id']}: trying another seed ({failures[-1]})", flush=True)
    raise SystemExit(
        f"\nshot {shot['id']}: none of {TRIES} takes of this line is right:\n  {text}\n  " + "\n  ".join(failures)
        + "\nWhat to do: reword the line; if a name is misheard, give voice.say a plain spelling of how it sounds; "
          "change or remove the shot's emotion; or change \"seed\" in story.json (records every line again).")


def cached_record(models, cache, story, shot, part, known):
    """record(), unless a take made from exactly the same ingredients is already in the story's audio/cache."""
    say = story["voice"].get("say", {})
    clip, transcript = load_voice(part["speaker"])
    key = hashlib.sha256(json.dumps([
        VERSION, VOICE_MODEL, ALIGNER, RECOGNISER, STEPS, CFG, MAX_PATCHES, TRIES, SEED_STEP, story["seed"],
        hashlib.sha256(clip.read_bytes()).hexdigest(), None if part["emotion"] else transcript,
        part["text"], replace_words(part["text"], say, say.get), part["emotion"],
        sorted(known & set(tokens(part["text"]))),
    ]).encode()).hexdigest()[:24]
    wav, info = cache / f"{key}.wav", cache / f"{key}.json"
    if info.exists() and wav.exists():
        saved = json.loads(info.read_text())
        audio, _ = sf.read(wav, dtype="float32")
        print(f"  shot {shot['id']}: kept from before (seed {saved['seed']})")
        return key, audio, saved["words"]
    audio, words, seed = record(models, story, shot, part, known)
    sf.write(wav, audio, SR, subtype="FLOAT")  # float, so a kept take is bit for bit the recorded one
    info.write_text(json.dumps({"seed": seed, "text": part["text"], "words": words}) + "\n")
    print(f"  shot {shot['id']}: recorded, seed {seed}, {len(audio) / SR:.2f}s", flush=True)
    return key, audio, words


def level(audio, emotion):
    """Bring a take to one speech level, because the model's own levels vary by about 12 dB between lines.

    The level is the average of the 20 ms windows within 30 dB of the loudest, so pauses do not count.
    Every line goes to TARGET_DB, except a whisper (its emotion says so), which goes 10 dB lower so that it
    stays a whisper. The music and effects steps compress the voice a little, which narrows that gap.
    """
    rms = windows(audio, 0.02)
    now = 10 * np.log10(np.mean(rms[rms > rms.max() * 10 ** (-30 / 20)] ** 2))
    target = WHISPER_DB if re.search(r"whisper|hushed", emotion or "", re.I) else TARGET_DB
    return audio * np.float32(10 ** ((target - now) / 20))


def join(takes):
    """The parts of one shot, one after another, with their word times moved along."""
    words, offset = [], 0.0
    for audio, part_words in takes:
        words += [{**w, "start": w["start"] + offset, "end": w["end"] + offset} for w in part_words]
        offset += len(audio) / SR
    return np.concatenate([audio for audio, _ in takes]), words


def main():
    story_dir = ROOT / "stories" / sys.argv[1]
    story = json.loads((story_dir / "story.json").read_text())
    cfg = story["voice"]
    voice = cfg.get("name", "narrator")
    cache = story_dir / "audio" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    known = names([s["text"] for s in story["shots"]], cfg.get("say", {}))

    models, lines, used = Models(), [], set()
    for shot in story["shots"]:
        takes = []
        for part in parts_of(shot, voice):
            key, audio, words = cached_record(models, cache, story, shot, part, known)
            used.add(key)
            takes.append((level(audio, part["emotion"]), words))
        lines.append(join(takes))
    for old in cache.iterdir():  # only after every line worked, so the cache holds this script and no more
        if old.stem not in used:
            old.unlink()

    audio, meta, speech = assemble(story, lines, SR, "voice.duration or voice.maxPause")
    write(story_dir, story, audio, SR, meta, speech, f"{voice} (VoxCPM2)", {"voice": voice, "engine": "voxcpm2"},
          "Qwen3-ForcedAligner word times on each trimmed line")


if __name__ == "__main__":
    main()
