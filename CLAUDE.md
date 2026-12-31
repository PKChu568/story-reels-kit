# Story reels kit

30-second portrait story videos for Instagram Reels and YouTube Shorts. Explain things in plain English. Commands, folders and settings are in `README.md`.

## Making a story

No "said X" tags: show who speaks in the picture and captions.

1. Agree the idea and script (about 70 words for 30s; one line per shot; a hook in the first 2 seconds;
   an ending that pays off or loops). Each story must be truly different: new premise, setting,
   characters, staging and music. A recolour of an earlier story is not a new story (platforms
   also demote repetitive or mass-produced content).
2. `npm run new -- <name>`, then write `story.json`, `cast.js`, `scene.js`, `music.json`, `sfx.json`.
3. `npm run preview -- <name>` and look at `out/<name>/stills/contact.png` yourself before showing it.
   Check every shot: subject in frame, nothing clipping or floating, caption not over a face, readable
   at phone size. Use `npm run stills` for details and moments of motion.
4. `npm run build -- <name>` and `npm run check -- <name>`.
5. Listen for mispronounced words (the word check can pass a similar-sounding name) and ask the user to watch on a phone with sound.
6. Write `out/<name>/POSTING.md` (caption, hashtags, label advice). The user does the posting.

## Rules learned the hard way

- `seek(t)` depends only on `t`. No `Math.random`, clocks, or state carried between frames. Use `rng(seed)`
  from `kit/web/util.js`, and reset at the start of `update` anything only some shots change.
- Voice: new stories use `voice.engine` `voxcpm2` with designed voices only, never a real person's.
  Never macOS `say` (no commercial licence) and no fallback voice. Old stories reuse their recording.
- Shot timings come from the recorded voice (`timing.json`). Write beats as seconds from a shot's start,
  and drive sound effects from the `events` that `scene.js` returns, never from hand-typed video times.
- Caption safe area: app buttons cover the top ~12%, the bottom ~20% and the right edge. Keep caption
  `y` between 0.15 and 0.77, `x` about 0.47, `maxWidth` at most 0.76.
- Music should follow the story's mood shot by shot and stay under the voice.
- `voice.duration` x 30 should be a whole number.
- A point light casts through walls unless it casts shadows: dim a robot's `eyeCast` behind walls.
- Tell the user to turn on the AI label when posting (AI narrator).

## Care

- `out/the-400th-night/`: the `-FINAL.mp4`, `cover.png` and `POSTING.md` are approved. Do not overwrite.
- A change in `kit/` affects every story. Keep new options' defaults equal to the old behaviour, and
  compare stills of existing stories before and after.
- Story-only settings (colours, layout, character presets) belong in the story folder, not in `kit/`.
- Outside assets: only with a commercial-use licence, recorded in `CREDITS.md`.
