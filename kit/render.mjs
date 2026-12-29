// Frame renderer: drives headless Chrome, calls window.seek(t), captures the canvas.
//
//   node kit/render.mjs <story> stills --at 1.5,9,20 [--names a,b,c]
//   node kit/render.mjs <story> clip --from 0 --to 2 [--name clip] [--audio]
//   node kit/render.mjs <story> check [--at ...] (determinism test; default: one time in every shot)
//   node kit/render.mjs <story> sheet [--at ...] [--cols 3] [--name contact]  (labelled contact sheet)
//   node kit/render.mjs <story> events           (write stories/<story>/events.json for the sound step)
import http from 'node:http';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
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
const opt = (name, fallback) => {
  const i = rest.indexOf(`--${name}`);
  return i < 0 ? fallback : rest[i + 1];
};

const story = JSON.parse(await readFile(path.join(ROOT, 'stories', storyId, 'story.json')));
const { width, height, fps } = story;
const outDir = path.join(ROOT, 'out', storyId);
const timing = JSON.parse(await readFile(path.join(ROOT, 'stories', storyId, 'timing.json')));

const server = http.createServer(async (req, res) => {
  const file = path.join(ROOT, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!file.startsWith(ROOT + path.sep)) return res.writeHead(403).end();
  try {
    const body = await readFile(file);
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
    const file = path.join(outDir, 'clips', `${opt('name', `clip_${from}-${to}`)}.mp4`);
    await mkdir(path.dirname(file), { recursive: true });
    const audio = rest.includes('--audio')
      ? ['-ss', String(from), '-t', String(to - from), '-i', path.join(ROOT, 'stories', storyId, 'audio', 'narration.wav')]
      : [];
    const ffmpeg = spawn('ffmpeg', [
      '-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-i', '-', ...audio,
      '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
      '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
      '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
      ...(audio.length ? ['-c:a', 'aac', '-b:a', '192k'] : []),
      '-movflags', '+faststart', file,
    ], { stdio: ['pipe', 'inherit', 'inherit'] });
    const done = once(ffmpeg, 'close');
    const start = performance.now();
    for (let f = 0; f < frames; f++) {
      const png = await grab(page, from + f / fps);
      if (!ffmpeg.stdin.write(png)) await once(ffmpeg.stdin, 'drain');
    }
    ffmpeg.stdin.end();
    const [code] = await done;
    if (code !== 0) throw new Error(`ffmpeg exited ${code}`);
    console.log(`${frames} frames, ${((performance.now() - start) / 1000 / frames).toFixed(3)} s/frame -> ${file}`);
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
    const url = await page.evaluate(async ({ times, cols }) => {
      const w = 360, h = 640, sheet = document.createElement('canvas');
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
    }, { times, cols });
    const file = path.join(outDir, 'stills', `${opt('name', 'contact')}.png`);
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(file, Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
    console.log(file);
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
