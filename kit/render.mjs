// Frame renderer: drives headless Chrome, calls window.seek(t), captures the canvas.
//
//   node kit/render.mjs <story> stills --at 1.5,9,20 [--names a,b,c]
//   node kit/render.mjs <story> clip --from 0 --to 2 [--name clip] [--audio] [--workers 2] [--part-seconds 30]
//       (rendered in parts kept in out/<story>/clips/<name>-parts; a repeat run reuses the parts still valid)
//   node kit/render.mjs <story> check [--at ...] (determinism test; default: one time in every shot)
//   node kit/render.mjs <story> sheet [--at ...] [--cols 3] [--name contact]  (labelled contact sheet;
//       a long story is split into contact-1.png, contact-2.png, ...)
//   node kit/render.mjs <story> events           (write stories/<story>/events.json for the sound step)
import http from 'node:http';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { readFile, writeFile, mkdir, readdir, rename, rm, copyFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.woff2': 'font/woff2' };

const [storyId, command, ...rest] = process.argv.slice(2);
if (!storyId || !['stills', 'clip', 'check', 'sheet', 'events'].includes(command)) {
  console.error('usage: node kit/render.mjs <story> stills|clip|check|sheet|events [options]');
  process.exit(1);
}
// long clips are rendered in parts of this length, by this many browsers at once
const PART_SECONDS = 30;
const WORKERS = 2;

const opt = (name, fallback) => {
  const i = rest.indexOf(`--${name}`);
  return i < 0 ? fallback : rest[i + 1];
};

const story = JSON.parse(await readFile(path.join(ROOT, 'stories', storyId, 'story.json')));
const { width, height, fps } = story;
const outDir = path.join(ROOT, 'out', storyId);
const timing = JSON.parse(await readFile(path.join(ROOT, 'stories', storyId, 'timing.json')));

// every file the stage loads, with a hash of what it was given: this is what the picture depends on
const served = new Map();
let changedWhileLoading = false;

const server = http.createServer(async (req, res) => {
  const file = path.join(ROOT, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!file.startsWith(ROOT + path.sep)) return res.writeHead(403).end();
  try {
    const body = await readFile(file);
    const hash = sha(body);
    if (served.has(file) && served.get(file) !== hash) changedWhileLoading = true;
    served.set(file, hash);
    res.writeHead(200, { 'content-type': MIME[path.extname(file)] || 'application/octet-stream' }).end(body);
  } catch {
    res.writeHead(404).end();
  }
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');

async function openStage() {
  const browser = await chromium.launch({
    channel: 'chrome',
    args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
  });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/kit/web/stage.html?story=${storyId}`);
  try {
    await page.waitForFunction(() => window.stageReady, null, { timeout: 30000 });
  } catch {
    throw new Error(`stage did not start: ${errors.join('\n')}`);
  }
  const gpu = await page.evaluate(() => window.gpuName);
  console.log(`WebGL renderer: ${gpu}`);
  if (/swiftshader|llvmpipe|software/i.test(gpu)) throw new Error('software renderer; GPU not in use');
  return { browser, page, errors };
}

const grab = async (page, t) => {
  const url = await page.evaluate((time) => window.capture(time), t);
  return Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
};
const sha = (b) => createHash('sha256').update(b).digest('hex').slice(0, 16);

/** Renders one stretch of frames. The file gets its final name only when it is complete. */
async function renderPart({ page: stagePage, errors: stageErrors }, { first, count, file }, from, stop) {
  const temp = `${file.slice(0, -4)}.tmp.mp4`;
  const ffmpeg = spawn('ffmpeg', [
    '-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-i', '-',
    '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    '-movflags', '+faststart', temp,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = once(ffmpeg, 'close');
  ffmpeg.stdin.on('error', () => {}); // ffmpeg's exit code says what went wrong
  try {
    for (let f = first; f < first + count; f++) {
      if (stop()) throw new Error('stopped');
      const png = await grab(stagePage, from + f / fps);
      if (!ffmpeg.stdin.write(png)) await once(ffmpeg.stdin, 'drain');
    }
    if (stageErrors.length) throw new Error(stageErrors.join('\n'));
  } catch (e) {
    ffmpeg.kill();
    await done;
    throw e;
  }
  ffmpeg.stdin.end();
  const [code] = await done;
  if (code !== 0) throw new Error(`ffmpeg exited ${code}`);
  await rename(temp, file);
}

/** Puts the parts end to end without encoding the picture again, and counts the frames. */
async function joinParts(parts, partsDir, audio, file, frames) {
  const temp = `${file.slice(0, -4)}.tmp.mp4`;
  if (parts.length === 1 && !audio.length) {
    await copyFile(parts[0].file, temp);
  } else {
    const list = path.join(partsDir, 'list.txt');
    await writeFile(list, parts.map((p) => `file '${path.basename(p.file)}'\n`).join(''));
    await output('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list, ...audio,
      '-c:v', 'copy', ...(audio.length ? ['-c:a', 'aac', '-b:a', '192k'] : []), '-movflags', '+faststart', temp]);
    await rm(list);
  }
  const found = parseInt(await output('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-count_packets',
    '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', temp]), 10);
  if (found !== frames) throw new Error(`the joined video has ${found} frames, not ${frames}; delete ${partsDir} and run again`);
  await rename(temp, file);
}

async function output(program, args) {
  const child = spawn(program, args, { stdio: ['ignore', 'pipe', 'inherit'] });
  let text = '';
  child.stdout.on('data', (d) => { text += d; });
  const [code] = await once(child, 'close');
  if (code !== 0) throw new Error(`${program} exited ${code}`);
  return text.trim();
}

const { browser, page, errors } = await openStage();
try {
  if (command === 'stills') {
    const times = opt('at', '0').split(',').map(Number);
    const names = opt('names', '').split(',');
    await mkdir(path.join(outDir, 'stills'), { recursive: true });
    for (const [i, t] of times.entries()) {
      const file = path.join(outDir, 'stills', `${names[i] || `t${t.toFixed(2)}`}.png`);
      await writeFile(file, await grab(page, t));
      console.log(`t=${t} -> ${file}`);
    }
  }

  if (command === 'clip') {
    const from = Number(opt('from', 0));
    const to = Number(opt('to', from + 2));
    const frames = Math.round((to - from) * fps);
    const name = opt('name', `clip_${from}-${to}`);
    const file = path.join(outDir, 'clips', `${name}.mp4`);
    const partsDir = path.join(outDir, 'clips', `${name}-parts`);
    const partFrames = Math.round(Number(opt('part-seconds', PART_SECONDS)) * fps);
    const workers = Number(opt('workers', WORKERS));
    if (!(Number.isInteger(workers) && workers >= 1 && workers <= 6)) throw new Error('--workers must be 1 to 6');
    if (!(frames >= 1 && partFrames >= 1)) throw new Error('nothing to render: check --from, --to and --part-seconds');
    await mkdir(partsDir, { recursive: true });

    // A part is reused only if everything that shapes the picture or its encoding is unchanged.
    const key = sha(JSON.stringify([fps, width, height, from, browser.version(),
      sha(await readFile(fileURLToPath(import.meta.url))),
      [...served].map(([f, h]) => [path.relative(ROOT, f), h]).sort()]));
    const parts = Array.from({ length: Math.ceil(frames / partFrames) }, (_, i) => {
      const first = i * partFrames, count = Math.min(partFrames, frames - first);
      return { first, count, file: path.join(partsDir, `${key}-${first}-${count}.mp4`) };
    });
    const wanted = new Set(parts.map((p) => path.basename(p.file)));
    for (const old of await readdir(partsDir)) if (!wanted.has(old)) await rm(path.join(partsDir, old));
    const todo = parts.filter((p) => !existsSync(p.file));
    if (parts.length > 1 || !todo.length) console.log(`${parts.length} parts, ${parts.length - todo.length} already rendered`);

    const stages = [{ page, errors }];
    const extras = [];
    let failed = false, made = 0;
    const toMake = todo.reduce((n, p) => n + p.count, 0);
    let start;
    try {
      while (stages.length < Math.min(workers, todo.length)) {
        const stage = await openStage();
        extras.push(stage);
        stages.push(stage);
      }
      if (changedWhileLoading) throw new Error('a file changed while the stage was loading; run the command again');
      start = performance.now();
      const results = await Promise.allSettled(stages.map(async (stage) => {
        for (let part = todo.shift(); part && !failed; part = todo.shift()) {
          try {
            await renderPart(stage, part, from, () => failed);
          } catch (e) {
            if (!failed) { failed = true; throw e; }
            return; // stopped because another worker failed; that one reports why
          }
          made += part.count;
          const each = (performance.now() - start) / 1000 / made;
          if (parts.length > 1) console.log(`part done: ${made}/${toMake} frames, about ${Math.ceil(each * (toMake - made) / 60)} min left`);
        }
      }));
      const bad = results.find((r) => r.status === 'rejected');
      if (bad) throw bad.reason;
    } finally {
      for (const extra of extras) await extra.browser.close();
    }

    const each = made ? `, ${((performance.now() - start) / 1000 / made).toFixed(3)} s/frame` : '';
    const audio = rest.includes('--audio')
      ? ['-ss', String(from), '-t', String(to - from), '-i', path.join(ROOT, 'stories', storyId, 'audio', 'narration.wav')]
      : [];
    await joinParts(parts, partsDir, audio, file, frames);
    console.log(`${frames} frames${each} -> ${file}`);
  }

  if (command === 'events') {
    const file = path.join(ROOT, 'stories', storyId, 'events.json');
    await writeFile(file, `${JSON.stringify(await page.evaluate(() => window.storyEvents), null, 2)}\n`);
    console.log(file);
  }

  if (command === 'sheet') {
    // default: start, middle and end of every shot
    const times = opt('at', '') ? opt('at').split(',').map(Number) : timing.shots.flatMap((s) => {
      const first = Math.round(s.start * fps), last = Math.round(s.end * fps) - 1;
      return [first, Math.round((first + last) / 2), last].map((f) => f / fps);
    });
    const cols = Number(opt('cols', 3));
    // thumbnails keep the video's shape, 640 px on the long side
    const scale = 640 / Math.max(width, height);
    const w = Math.round(width * scale), h = Math.round(height * scale);
    const perPage = cols * (height > width ? 10 : 8); // rows that stay readable when the page is viewed
    const pages = Math.ceil(times.length / perPage);
    const name = opt('name', 'contact');
    const dir = path.join(outDir, 'stills');
    await mkdir(dir, { recursive: true });
    for (const old of await readdir(dir)) { // pages left over from a longer or shorter story
      if (old.startsWith(name) && /^(-\d+)?\.png$/.test(old.slice(name.length))) await rm(path.join(dir, old));
    }
    for (let n = 0; n < pages; n++) {
      const url = await page.evaluate(async ({ times, cols, w, h }) => {
        const sheet = document.createElement('canvas');
        sheet.width = w * cols;
        sheet.height = h * Math.ceil(times.length / cols);
        const g = sheet.getContext('2d');
        for (const [i, t] of times.entries()) {
          const img = new Image();
          img.src = window.capture(t);
          await img.decode();
          const x = (i % cols) * w, y = Math.floor(i / cols) * h;
          g.drawImage(img, x, y, w, h);
          g.fillStyle = '#000';
          g.fillRect(x, y, 84, 26);
          g.fillStyle = '#fff';
          g.font = '18px monospace';
          g.fillText(t.toFixed(2), x + 6, y + 19);
          g.strokeStyle = '#fff';
          g.strokeRect(x, y, w, h);
        }
        return sheet.toDataURL('image/png');
      }, { times: times.slice(n * perPage, (n + 1) * perPage), cols, w, h });
      const file = path.join(dir, pages > 1 ? `${name}-${n + 1}.png` : `${name}.png`);
      await writeFile(file, Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
      console.log(file);
    }
  }

  if (command === 'check') {
    const times = opt('at', '') ? opt('at').split(',').map(Number)
      : timing.shots.map((s) => Math.round((s.start + 0.6 * (s.end - s.start)) * fps) / fps);
    const first = new Map();
    for (const t of times) first.set(t, sha(await grab(page, t)));
    let ok = true;
    const compare = async (p, label) => {
      for (const t of [...times].reverse()) {
        await grab(p, (t + 13.37) % story.voice.duration); // seek elsewhere first
        const a = sha(await grab(p, t));
        const b = sha(await grab(p, t));
        const same = a === first.get(t) && b === a;
        ok &&= same;
        console.log(`${label} t=${t}: first ${first.get(t)} again ${a} twice ${b} ${same ? 'OK' : 'DIFFERENT'}`);
      }
    };
    await compare(page, 'same browser ');
    const fresh = await openStage();
    await compare(fresh.page, 'fresh browser');
    await fresh.browser.close();
    console.log(ok ? 'deterministic: PASS' : 'deterministic: FAIL');
    if (!ok) process.exitCode = 1;
  }
  if (errors.length) throw new Error(errors.join('\n'));
} finally {
  await browser.close();
  server.close();
}
