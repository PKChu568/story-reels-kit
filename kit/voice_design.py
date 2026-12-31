"""Make candidate voices for a story from a written description.

usage: .venv-voice/bin/python kit/voice_design.py <story-id> <voice-name> "<description>"
       (npm run voice -- <story-id> <voice-name> "<description>", then ... --pick <n> to keep one)

The model invents the voice from the description; no recording of anyone is used. Never give the name or a
description of a real person. Each candidate reads the same sentence with another seed, is checked like any
other take, and is saved as a clip and its transcript in out/<story-id>/voice-candidates/.
"""
import json
import sys

import soundfile as sf

from narration import trim
from voice_vox import (CFG, MAX_PATCHES, ROOT, SR, STEPS, VOICE_MODEL, Models, length_problem, mx, np, to_16k,
                       windows)
from wordcheck import matches

# 7 to 10 seconds, with a fair spread of sounds; the clip and these words are what a saved voice is made of
SENTENCE = ("I saw a little bird on the garden wall this morning. It tipped its head to one side, looked at me "
            "for a long while, and then it sang as if it wanted to say hello.")
WANTED, TRIES = 4, 8


def main():
    story_id, name, description = sys.argv[1:4]
    if "(" in description or ")" in description:
        raise SystemExit("Write the description without brackets.")
    out = ROOT / "out" / story_id / "voice-candidates"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{name}-[0-9]*"):
        old.unlink()
    models, made = Models(), 0
    for n in range(TRIES):
        seed = 11 * (n + 1)
        mx.random.seed(seed)
        result = next(iter(models.get(VOICE_MODEL).generate(
            text=SENTENCE, instruct=description, inference_timesteps=STEPS, cfg_value=CFG, max_tokens=MAX_PATCHES)))
        audio = np.array(result.audio.astype(mx.float32))
        loud = windows(audio, 0.01).max()
        if loud < 1e-4:
            print(f"  seed {seed}: silence", flush=True)
            continue
        audio, _ = trim(audio, [], SR, floor=0.01 * loud)
        heard = models.hear(to_16k(audio))
        problem = length_problem(SENTENCE, len(audio) / SR)
        if not problem and not matches(SENTENCE, heard):
            problem = f"the words differ; heard \"{heard}\""
        if problem:
            print(f"  seed {seed}: left out, {problem}", flush=True)
            continue
        made += 1
        sf.write(out / f"{name}-{made}.flac", audio, SR, subtype="PCM_24")
        (out / f"{name}-{made}.json").write_text(json.dumps({
            "description": description, "transcript": SENTENCE, "model": VOICE_MODEL[0],
            "revision": VOICE_MODEL[1], "seed": seed}, indent=2) + "\n")
        print(f"  candidate {made}: seed {seed}, {len(audio) / SR:.2f}s -> {out / f'{name}-{made}.flac'}", flush=True)
        if made == WANTED:
            break
    if not made:
        raise SystemExit("No candidate read the sentence correctly. Change the description and run again.")
    print(f"\nListen to them, then keep one: npm run voice -- {story_id} {name} --pick <1-{made}>")


if __name__ == "__main__":
    main()
