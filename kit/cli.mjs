// One entry point for the whole kit. Run through npm:
//   npm run setup
//   npm run new     -- <story>
//   npm run preview -- <story>
//   npm run stills  -- <story> --at 1.5,9
//   npm run voice   -- <story> <voice-name> "<description>" | --pick <n>
//   npm run build   -- <story>
//   npm run check   -- <story>
// Uses only Node's own modules, so `setup` works before anything is installed.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdirSync, copyFileSync, readdirSync, renameSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PYTHON = path.join(ROOT, '.venv', 'bin', 'python');
// the voice has its own packages, apart from those for music and sound
const VOICE_PYTHON = path.join(ROOT, '.venv-voice', 'bin', 'python');
const [command, name, ...rest] = process.argv.slice(2);

class Problem extends Error {}
const fail = (message) => { throw new Problem(message); };
const rel = (file) => path.relative(ROOT, file);
const storyDir = (id) => path.join(ROOT, 'stories', id);
const stories = () => readdirSync(path.join(ROOT, 'stories'), { withFileTypes: true })
  .filter((d) => d.isDirectory()).map((d) => d.name);

function run(label, program, args) {
  console.log(`\n== ${label}`);
  const r = spawnSync(program, args, { cwd: ROOT, stdio: 'inherit', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
  if (r.error) fail(`${label}: could not start "${program}" (${r.error.message}). Run: npm run setup`);
  if (r.status !== 0) fail(`${label} failed. The reason is in the lines above.`);
}
const has = (program, args = ['-version']) => spawnSync(program, args, { stdio: 'ignore' }).status === 0;

function readJson(file) {
  if (!existsSync(file)) fail(`Missing file: ${rel(file)}`);
  try {
    return JSON.parse(readFileSync(file, 'utf8'));
  } catch (e) {
    return fail(`${rel(file)} is not valid JSON: ${e.message}`);
  }
}

/** Each music cue names one "shot", or a run of "shots": [first, last] that no other cue touches. */
function musicProblems(cues, shots) {
  const problems = [], ranges = [];
  for (const c of cues) {
    const run = c.shots;
    if (run !== undefined && (c.shot !== undefined || !Array.isArray(run) || run.length !== 2 || !(run[0] <= run[1]))) {
      problems.push(`music.json: "shots" must be [first, last] and is used instead of "shot": ${JSON.stringify(run)}`);
      continue;
    }
    for (const id of run ?? [c.shot]) {
      if (!shots.some((x) => x.id === id)) problems.push(`music.json: shot ${id} is not in story.json`);
    }
    if (c.repeat !== undefined && !(run && Number.isFinite(c.repeat) && c.repeat > 0)) {
      problems.push('music.json: "repeat" is a number of beats above 0, for cues with "shots"');
    }
    ranges.push({ first: run?.[0] ?? c.shot, last: run?.[1] ?? c.shot, run: !!run });
  }
  ranges.forEach((a, i) => ranges.slice(i + 1).forEach((b) => {
    if ((a.run || b.run) && a.first <= b.last && b.first <= a.last) {
      problems.push(`music.json: two cues overlap at shot ${Math.max(a.first, b.first)}`);
    }
  }));
  return problems;
}

/** The voices a story can use: its own (stories/<id>/voices) and the kit's. */
function savedVoices(id) {
  const found = [path.join(storyDir(id), 'voices'), path.join(ROOT, 'kit', 'voices')].flatMap((dir) => {
    if (!existsSync(dir)) return [];
    return readdirSync(dir).filter((f) => f.endsWith('.flac') && existsSync(path.join(dir, `${f.slice(0, -5)}.json`)))
      .map((f) => f.slice(0, -5));
  });
  return [...new Set(found)].sort();
}

const isObject = (x) => !!x && typeof x === 'object' && !Array.isArray(x);
const isNote = (x) => typeof x === 'string' && x.trim() && !/[()]/.test(x);
const PART_KEYS = ['speaker', 'text', 'emotion', 'pause', 'take'];

/** A shot's speaker, parts, emotion and take, for the voxcpm2 voice. */
function lineProblems(shot, cast) {
  const problems = [];
  const check = (line, where) => {
    if (line.speaker !== undefined && !Object.hasOwn(cast, line.speaker)) {
      problems.push(`story.json: ${where}: unknown speaker "${line.speaker}". Add it to "voice.cast" `
        + `(listed now: ${Object.keys(cast).join(', ') || 'nobody'}), or leave "speaker" out for the narrator`);
    }
    if (line.emotion !== undefined && !isNote(line.emotion)) {
      problems.push(`story.json: ${where}: "emotion" is a short style note in plain words, without brackets`);
    }
    if (line.take !== undefined && !(Number.isInteger(line.take) && line.take >= 1)) {
      problems.push(`story.json: ${where}: "take" is a whole number, 1 or more`);
    }
  };
  const { parts } = shot;
  if (parts === undefined) {
    check(shot, `shot ${shot.id}`);
    return problems;
  }
  for (const key of ['speaker', 'emotion', 'take']) {
    if (shot[key] !== undefined) problems.push(`story.json: shot ${shot.id} has "parts", so "${key}" goes on a part, not on the shot`);
  }
  if (!Array.isArray(parts) || !parts.length || !parts.every((p) => isObject(p) && typeof p.text === 'string' && p.text.trim())) {
    problems.push(`story.json: shot ${shot.id}: "parts" is a list of { "text": ... } objects`);
    return problems;
  }
  parts.forEach((part, i) => {
    const where = `shot ${shot.id}, part ${i + 1}`;
    for (const key of Object.keys(part)) {
      if (!PART_KEYS.includes(key)) problems.push(`story.json: ${where}: unknown setting "${key}" (a part has ${PART_KEYS.join(', ')})`);
    }
    check(part, where);
    if (part.pause !== undefined && i === parts.length - 1) {
      problems.push(`story.json: ${where}: the last part takes no "pause"; the shot's "pause" covers what follows`);
    } else if (part.pause !== undefined && !(Number.isFinite(part.pause) && part.pause >= 0.1)) {
      problems.push(`story.json: ${where}: "pause" is seconds of silence, 0.1 or more`);
    }
  });
  const joined = parts.map((p) => p.text).join(' ');
  if (joined !== shot.text) {
    problems.push(`story.json: shot ${shot.id}: the parts joined by one space must equal its "text".\n`
      + `      text:  ${shot.text}\n      parts: ${joined}`);
  }
  return problems;
}

/** A caption phrase has one colour per speaker, so it must not run from one speaker into the next. */
function chunkProblems(shot, chunks) {
  const who = (shot.parts ?? [shot]).flatMap((p) => p.text.split(' ').map(() => p.speaker ?? 'narrator'));
  let next = 0;
  return chunks.flatMap((phrase) => {
    const speakers = new Set(who.slice(next, next += phrase.split(' ').length));
    return speakers.size < 2 ? [] : [`story.json: captions.chunks for shot ${shot.id}: "${phrase}" mixes two speakers `
      + `(${[...speakers].join(' and ')}). Split the phrase where the speaker changes`];
  });
}

/** Settings that depend on voice.engine. Nothing is silently ignored: what an engine cannot do is an error. */
function voiceProblems(id, voice = {}, shots) {
  const engine = voice.engine ?? 'kokoro';
  const problems = [];
  const say = voice.say;
  const map = say && typeof say === 'object' && !Array.isArray(say)
    && Object.entries(say).every(([word, sound]) => word.trim() && typeof sound === 'string' && sound.trim());
  if (say !== undefined && !map) problems.push('story.json: "voice.say" must map written words to how they sound, both non-empty text');
  if (engine === 'kokoro') { // an old story: its recording is reused, so speed, lang and samples are not looked at
    if (voice.cast !== undefined) problems.push('story.json: "voice.cast" needs "voice.engine": "voxcpm2"');
    for (const s of shots) {
      for (const key of ['emotion', 'speaker', 'parts', 'take']) {
        if (s[key] !== undefined) problems.push(`story.json: shot ${s.id} has "${key}", which needs "voice.engine": "voxcpm2"`);
      }
    }
  } else if (engine === 'voxcpm2') {
    for (const key of ['speed', 'lang', 'samples']) {
      if (voice[key] !== undefined) problems.push(`story.json: the voxcpm2 voice has no "voice.${key}" setting: remove it`);
    }
    const saved = savedVoices(id);
    if (voice.name !== undefined && !saved.includes(voice.name)) {
      problems.push(`story.json: "voice.name" must be one of the saved voices: ${saved.join(', ')}`);
    }
    const cast = voice.cast ?? {};
    if (!isObject(cast)) problems.push('story.json: "voice.cast" maps a speaker\'s name to { "voice": ... }');
    for (const [who, member] of Object.entries(isObject(cast) ? cast : {})) {
      if (who === 'narrator') problems.push('story.json: "voice.cast": the narrator is "voice.name", not a cast member');
      if (!saved.includes(member?.voice)) {
        problems.push(`story.json: "voice.cast" "${who}": there is no saved voice "${member?.voice}". Saved voices: ${saved.join(', ')}. `
          + `Make one with: npm run voice -- ${id} <voice-name> "<description>"`);
      }
      for (const key of Object.keys(member ?? {})) {
        if (!['voice', 'color', 'highlight'].includes(key)) problems.push(`story.json: "voice.cast" "${who}": unknown setting "${key}"`);
      }
    }
    // Kokoro's phonemes would be read out as letters, so only plain spellings are taken
    if (map && !Object.entries(say).every(([word, sound]) => !/\s/.test(word.trim()) && /^[A-Za-z' -]+$/.test(sound))) {
      problems.push('story.json: for voxcpm2, "voice.say" maps one written word to a plain spelling of how it sounds '
        + '(letters, spaces, hyphens and apostrophes), not phonemes');
    }
    for (const shot of shots) problems.push(...lineProblems(shot, isObject(cast) ? cast : {}));
  } else {
    problems.push(`story.json: "voice.engine" is "${engine}"; use "voxcpm2" (leaving it out is only for old stories with a recording)`);
  }
  return problems;
}

/** Checks the hand-written story files before any slow work starts. */
function loadStory(id) {
  if (!id) fail(`Which story? Add its folder name, for example: npm run ${command} -- ${stories()[0] ?? 'template'}`);
  if (!existsSync(storyDir(id))) fail(`There is no story called "${id}". Stories: ${stories().join(', ')}`);
  const dir = storyDir(id);
  const story = readJson(path.join(dir, 'story.json'));
  const music = readJson(path.join(dir, 'music.json'));
  readJson(path.join(dir, 'sfx.json'));
  if (!existsSync(path.join(dir, 'scene.js'))) fail(`Missing file: stories/${id}/scene.js`);
  const problems = [];
  if (story.id !== id) problems.push(`story.json: "id" is "${story.id}" but the folder is "${id}"`);
  for (const key of ['fps', 'width', 'height', 'seed']) {
    if (!Number.isFinite(story[key])) problems.push(`story.json: "${key}" must be a number`);
  }
  for (const key of ['duration', 'leadIn', 'tail', 'shotPreroll']) {
    if (!Number.isFinite(story.voice?.[key])) problems.push(`story.json: "voice.${key}" must be a number`);
  }
  const maxPause = story.voice?.maxPause;
  if (maxPause !== undefined && !(Number.isFinite(maxPause) && maxPause >= 0.25)) {
    problems.push('story.json: "voice.maxPause" must be a number of seconds, 0.25 or more');
  }
  const shots = story.shots ?? [];
  if (shots.length < 2) problems.push('story.json: at least 2 shots are needed');
  const locks = story.voice?.lockStarts;
  if (locks !== undefined && !(Array.isArray(locks) && locks.length <= shots.length
    && locks.every((t, i) => Number.isFinite(t) && t >= 0 && t < story.voice.duration && (i === 0 || t > locks[i - 1])))) {
    problems.push('story.json: "voice.lockStarts" must be rising start times in seconds, at most one for each shot');
  }
  problems.push(...voiceProblems(id, story.voice, shots));
  shots.forEach((s, i) => {
    if (s.id !== i + 1) problems.push(`story.json: shot number ${i + 1} must have "id": ${i + 1}`);
    if (!s.text?.trim()) problems.push(`story.json: shot ${s.id} has no "text"`);
    const chunks = story.captions?.chunks?.[i];
    if (story.captions && chunks?.join(' ') !== s.text) {
      problems.push(`story.json: captions.chunks for shot ${s.id} must join back to exactly its text: "${s.text}"`);
    } else if (chunks && story.voice?.engine === 'voxcpm2' && !lineProblems(s, story.voice.cast ?? {}).length) {
      problems.push(...chunkProblems(s, chunks));
    }
  });
  problems.push(...musicProblems(music.shots ?? [], shots));
  if (problems.length) fail(`Please fix:\n  - ${problems.join('\n  - ')}`);
  return { id, dir, story };
}

function needTools() {
  if (!existsSync(PYTHON) || !existsSync(path.join(ROOT, 'node_modules', 'three'))) fail('The kit is not set up yet. Run: npm run setup');
  if (!has('ffmpeg') || !has('ffprobe')) fail('ffmpeg is not installed. Install it with: brew install ffmpeg');
}

const python = (label, script, id) => run(label, PYTHON, [`kit/${script}`, id]);
const render = (label, id, ...args) => run(label, process.execPath, ['kit/render.mjs', id, ...args]);

/** Old stories (no "voice.engine") were recorded with a voice the kit no longer has: reuse, never overwrite. */
function oldRecording({ id, dir, story }) {
  const missing = ['audio/narration.wav', 'audio/narration.json', 'timing.json'].filter((f) => !existsSync(path.join(dir, f)));
  let reason = missing.length && `stories/${id} has no ${missing.join(', ')}`;
  if (!reason) {
    const { lines } = readJson(path.join(dir, 'audio', 'narration.json'));
    if (lines.length !== story.shots.length || lines.some((l, i) => l.text !== story.shots[i].text)) {
      reason = 'the shot texts in story.json no longer match audio/narration.json';
    }
  }
  if (reason) {
    fail(`This is an old story and ${reason}. Its old voice can no longer record. To record it in the new voice, `
      + 'set "voice.engine": "voxcpm2" in story.json and remove "voice.speed", "voice.lang" and "voice.samples" '
      + '(also the old "voice.name" and any "voice.say"). This changes the timings.');
  }
  console.log(`\n== Voice: using the recorded narration in stories/${id}/audio`);
}

function voice(s) {
  if (s.story.voice.engine !== 'voxcpm2') return oldRecording(s);
  if (!existsSync(VOICE_PYTHON)) fail('The voice is not set up yet. Run: npm run setup');
  return run('Voice and timing', VOICE_PYTHON, ['kit/voice_vox.py', s.id]);
}

/** Records the voice only if it is missing, or story.json or one of the story's own voices changed since. */
function voiceIfStale(s) {
  const { dir } = s;
  if (s.story.voice.engine !== 'voxcpm2') return oldRecording(s);
  const made = ['audio/narration.json', 'audio/narration.wav', 'timing.json'].map((f) => path.join(dir, f));
  const own = path.join(dir, 'voices');
  const inputs = [path.join(dir, 'story.json'), ...(existsSync(own) ? readdirSync(own).map((f) => path.join(own, f)) : [])];
  const changed = Math.max(...inputs.map((f) => statSync(f).mtimeMs));
  if (made.every((f) => existsSync(f) && statSync(f).mtimeMs >= changed)) return;
  voice(s);
}

function probe(file, story) {
  const r = spawnSync('ffprobe', ['-v', 'error', '-show_entries',
    'stream=codec_type,codec_name,width,height,r_frame_rate:format=duration', '-of', 'json', file], { encoding: 'utf8' });
  if (r.status !== 0) fail(`Cannot read ${rel(file)}`);
  const info = JSON.parse(r.stdout);
  const video = info.streams.find((s) => s.codec_type === 'video');
  const audio = info.streams.find((s) => s.codec_type === 'audio');
  const seconds = Number(info.format.duration);
  const ok = video && audio && video.width === story.width && video.height === story.height
    && video.r_frame_rate === `${story.fps}/1` && Math.abs(seconds - story.voice.duration) < 0.1;
  console.log(`${rel(file)}: ${video?.width}x${video?.height}, ${video?.r_frame_rate} fps, `
    + `${video?.codec_name} video, ${audio?.codec_name ?? 'NO'} audio, ${seconds.toFixed(2)}s ${ok ? 'OK' : 'WRONG'}`);
  if (!ok) fail('The video does not match story.json. Build it again.');
}

const commands = {
  setup() {
    if (Number(process.versions.node.split('.')[0]) < 20) fail('Node.js 20 or newer is needed: https://nodejs.org');
    if (process.platform !== 'darwin' || process.arch !== 'arm64') fail('The voice needs an Apple Silicon Mac (MLX).');
    if (!has('ffmpeg') || !has('ffprobe')) fail('ffmpeg is not installed. Install it with: brew install ffmpeg');
    if (!existsSync('/Applications/Google Chrome.app')) fail('Google Chrome is needed: https://www.google.com/chrome');
    const notice = 'Note: the first voice recording downloads the voice models, about 6.7 GB, and recording needs about 12 GB of free memory.';
    console.log(notice);
    run('Node packages', 'npm', ['ci']);
    const uv = has('uv', ['--version']);
    // two environments, so that the voice's packages never change the ones music and sound are made with
    for (const [label, dir, python, requirements] of [
      ['music and sound', '.venv', PYTHON, 'requirements'],
      ['voice', '.venv-voice', VOICE_PYTHON, 'requirements-voice'],
    ]) {
      if (!existsSync(python)) {
        if (uv) run(`Python environment (${label})`, 'uv', ['venv', '--python', '3.12', dir]);
        else if (has('python3.12', ['--version'])) run(`Python environment (${label})`, 'python3.12', ['-m', 'venv', dir]);
        else fail('Python 3.12 is needed. Install uv (https://docs.astral.sh/uv/) or run: brew install python@3.12');
      }
      const packages = ['-r', `kit/${requirements}.txt`, '-c', `kit/${requirements}.lock.txt`];
      if (uv) run(`Python packages (${label})`, 'uv', ['pip', 'install', '--python', python, ...packages]);
      else run(`Python packages (${label})`, python, ['-m', 'pip', 'install', ...packages]);
    }
    console.log('\nSetup finished. Try: npm run build -- template');
    console.log(notice);
  },

  new() {
    if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(name ?? '')) {
      fail('Give the new story a short name in small letters with dashes, for example: npm run new -- the-paper-boat');
    }
    const to = storyDir(name), from = storyDir('template');
    if (existsSync(to)) fail(`stories/${name} already exists. Choose another name.`);
    mkdirSync(to, { recursive: true });
    for (const file of ['story.json', 'scene.js', 'cast.js', 'music.json', 'sfx.json']) {
      copyFileSync(path.join(from, file), path.join(to, file));
    }
    const title = name.split('-').map((w) => w[0].toUpperCase() + w.slice(1)).join(' ');
    const json = path.join(to, 'story.json'); // edited as text, to keep its easy-to-read layout
    writeFileSync(json, readFileSync(json, 'utf8')
      .replace(/"id": "template"/, `"id": "${name}"`).replace(/"title": "[^"]*"/, `"title": "${title}"`));
    console.log(`Created stories/${name}. It is a copy of the template: change the script, scene, cast, music and sounds `
      + 'so that it is a new story, then run: npm run preview -- ' + name);
  },

  preview() {
    const s = loadStory(name);
    needTools();
    voiceIfStale(s);
    render('Contact sheet (start, middle and end of every shot)', s.id, 'sheet');
  },

  voice() {
    const [voiceName, ...args] = rest;
    const usage = 'Make a voice for a story\'s character from a written description, then pick one of the candidates:\n'
      + '  npm run voice -- <story> <voice-name> "a gruff old man, slow, deep voice"\n'
      + '  npm run voice -- <story> <voice-name> --pick 2\n'
      + 'Describe an imagined voice (age, manner, accent). Never name or describe a real person.';
    if (!name || !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(voiceName ?? '') || !args.length) fail(usage);
    if (!existsSync(storyDir(name))) fail(`There is no story called "${name}". Stories: ${stories().join(', ')}`);
    const from = path.join(ROOT, 'out', name, 'voice-candidates');
    if (args[0] !== '--pick') {
      if (args.length !== 1 || args[0].trim().length < 10) fail(usage);
      if (!existsSync(VOICE_PYTHON)) fail('The voice is not set up yet. Run: npm run setup');
      run('Voice candidates (VoxCPM2)', VOICE_PYTHON, ['kit/voice_design.py', name, voiceName, args[0]]);
      return;
    }
    const files = ['flac', 'json'].map((ext) => path.join(from, `${voiceName}-${args[1]}.${ext}`));
    if (!files.every((f) => existsSync(f))) fail(`There is no candidate ${args[1]} for "${voiceName}" in ${rel(from)}`);
    const to = path.join(storyDir(name), 'voices');
    mkdirSync(to, { recursive: true });
    // written, not copied, so the files are new and the next preview records with this voice
    for (const file of files) writeFileSync(path.join(to, `${voiceName}${path.extname(file)}`), readFileSync(file));
    console.log(`Saved stories/${name}/voices/${voiceName}. Use "${voiceName}" as "voice.name" or as a cast member's "voice".`);
  },

  stills() {
    const s = loadStory(name);
    needTools();
    if (!rest.includes('--at')) fail(`Say which seconds, for example: npm run stills -- ${s.id} --at 1,5.5`);
    voiceIfStale(s);
    render('Stills', s.id, 'stills', ...rest);
  },

  build() {
    const s = loadStory(name);
    const { id, dir, story } = s;
    const workers = rest.includes('--workers') ? ['--workers', rest[rest.indexOf('--workers') + 1]] : [];
    if (workers.length && !/^[1-6]$/.test(workers[1] ?? '')) fail('--workers must be 1 to 6');
    needTools();
    const out = path.join(ROOT, 'out', id);
    voice(s);
    render('Event times for sound effects', id, 'events');
    python('Music', 'music.py', id);
    python('Sound effects and final mix', 'sfx.py', id);
    render('Picture (a few minutes)', id, 'clip', '--from', '0', '--to', String(story.voice.duration), '--name', 'video', ...workers);
    const file = path.join(out, `${id}.mp4`), part = path.join(out, `${id}.part.mp4`);
    run('Joining picture and sound', 'ffmpeg', ['-y', '-loglevel', 'error', '-i', path.join(out, 'clips', 'video.mp4'),
      '-i', path.join(dir, 'audio', 'mix.wav'), '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k',
      '-movflags', '+faststart', part]);
    renameSync(part, file);
    probe(file, story);
    console.log(`\nFinished video: ${file}`);
  },

  check() {
    const s = loadStory(name);
    needTools();
    console.log('Story files: OK');
    voiceIfStale(s);
    render('Same time gives the same picture', s.id, 'check');
    const file = path.join(ROOT, 'out', s.id, `${s.id}.mp4`);
    console.log('\n== Finished video');
    if (existsSync(file)) probe(file, s.story);
    else console.log(`Not built yet (npm run build -- ${s.id}).`);
  },
};

try {
  if (!Object.hasOwn(commands, command)) fail(`Commands: ${Object.keys(commands).join(', ')}. See README.md.`);
  commands[command]();
} catch (e) {
  if (!(e instanceof Problem)) throw e;
  console.error(`\nERROR: ${e.message}`);
  process.exit(1);
}
