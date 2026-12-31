// One entry point for the whole kit. Run through npm:
//   npm run setup
//   npm run new     -- <story>
//   npm run preview -- <story>
//   npm run stills  -- <story> --at 1.5,9
//   npm run build   -- <story>
//   npm run check   -- <story>
// Uses only Node's own modules, so `setup` works before anything is installed.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdirSync, copyFileSync, readdirSync, renameSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PYTHON = path.join(ROOT, '.venv', 'bin', 'python');
// the VoxCPM2 voice has its own packages, so that they never change the ones finished videos were made with
const VOICE_PYTHON = path.join(ROOT, '.venv-voice', 'bin', 'python');
const VOICE_SETUP = 'uv venv --python 3.12 .venv-voice\n  uv pip install --python .venv-voice/bin/python '
  + '-r kit/requirements-voice.txt -c kit/requirements-voice.lock.txt';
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

/** Settings that depend on voice.engine. Nothing is silently ignored: what an engine cannot do is an error. */
function voiceProblems(voice = {}, shots) {
  const engine = voice.engine ?? 'kokoro';
  const problems = [];
  const say = voice.say;
  const map = say && typeof say === 'object' && !Array.isArray(say)
    && Object.entries(say).every(([word, sound]) => word.trim() && typeof sound === 'string' && sound.trim());
  if (say !== undefined && !map) problems.push('story.json: "voice.say" must map written words to how they sound, both non-empty text');
  if (engine === 'kokoro') {
    if (!Number.isFinite(voice.speed)) problems.push('story.json: "voice.speed" must be a number');
    for (const s of shots) {
      if (s.emotion !== undefined) problems.push(`story.json: shot ${s.id} has "emotion", which needs "voice.engine": "voxcpm2"`);
    }
  } else if (engine === 'voxcpm2') {
    for (const key of ['speed', 'lang', 'samples']) {
      if (voice[key] !== undefined) problems.push(`story.json: the voxcpm2 voice has no "voice.${key}" setting: remove it`);
    }
    const saved = readdirSync(path.join(ROOT, 'kit', 'voices')).filter((f) => f.endsWith('.flac')).map((f) => f.slice(0, -5));
    if (voice.name !== undefined && !saved.includes(voice.name)) {
      problems.push(`story.json: "voice.name" must be one of the saved voices: ${saved.join(', ')}`);
    }
    // Kokoro's phonemes would be read out as letters, so only plain spellings are taken
    if (map && !Object.entries(say).every(([word, sound]) => !/\s/.test(word.trim()) && /^[A-Za-z' -]+$/.test(sound))) {
      problems.push('story.json: for voxcpm2, "voice.say" maps one written word to a plain spelling of how it sounds '
        + '(letters, spaces, hyphens and apostrophes), not phonemes');
    }
    for (const s of shots) {
      if (s.emotion !== undefined && !(typeof s.emotion === 'string' && s.emotion.trim() && !/[()]/.test(s.emotion))) {
        problems.push(`story.json: shot ${s.id}: "emotion" is a short style note in plain words, without brackets`);
      }
    }
  } else {
    problems.push(`story.json: "voice.engine" is "${engine}"; use "voxcpm2", or "kokoro" (the same as leaving it out)`);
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
  problems.push(...voiceProblems(story.voice, shots));
  shots.forEach((s, i) => {
    if (s.id !== i + 1) problems.push(`story.json: shot number ${i + 1} must have "id": ${i + 1}`);
    if (!s.text?.trim()) problems.push(`story.json: shot ${s.id} has no "text"`);
    const chunks = story.captions?.chunks?.[i];
    if (story.captions && chunks?.join(' ') !== s.text) {
      problems.push(`story.json: captions.chunks for shot ${s.id} must join back to exactly its text: "${s.text}"`);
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

function voice({ id, story }) {
  if (story.voice.engine !== 'voxcpm2') return python('Voice and timing', 'voice.py', id);
  if (!existsSync(VOICE_PYTHON)) fail(`The VoxCPM2 voice is not set up yet. Run:\n  ${VOICE_SETUP}`);
  return run('Voice and timing (VoxCPM2)', VOICE_PYTHON, ['kit/voice_vox.py', id]);
}

/** Records the voice only if it is missing or story.json changed since. */
function voiceIfStale(s) {
  const { dir } = s;
  const made = ['audio/narration.json', 'audio/narration.wav', 'timing.json'].map((f) => path.join(dir, f));
  const changed = statSync(path.join(dir, 'story.json')).mtimeMs;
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
    if (!has('ffmpeg') || !has('ffprobe')) fail('ffmpeg is not installed. Install it with: brew install ffmpeg');
    if (!existsSync('/Applications/Google Chrome.app')) fail('Google Chrome is needed: https://www.google.com/chrome');
    run('Node packages', 'npm', ['ci']);
    const uv = has('uv', ['--version']);
    if (!existsSync(PYTHON)) {
      if (uv) run('Python environment', 'uv', ['venv', '--python', '3.12', '.venv']);
      else if (has('python3.12', ['--version'])) run('Python environment', 'python3.12', ['-m', 'venv', '.venv']);
      else fail('Python 3.12 is needed. Install uv (https://docs.astral.sh/uv/) or run: brew install python@3.12');
    }
    const packages = ['-r', 'kit/requirements.txt', '-c', 'kit/requirements.lock.txt'];
    if (uv) run('Python packages (large download the first time)', 'uv', ['pip', 'install', '--python', PYTHON, ...packages]);
    else run('Python packages (large download the first time)', PYTHON, ['-m', 'pip', 'install', ...packages]);
    console.log('\nSetup finished. Try: npm run build -- template');
    console.log('The first voice recording also downloads the Kokoro voice model (about 330 MB).');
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
