// Word-timed captions painted over the 3D frame. Style and line breaks live in the story config
// (story.captions); word times come from audio/narration.json.
import { clamp } from './util.js';

export async function createCaptions({ story, timing, narration }) {
  const style = story.captions;
  const face = new FontFace('CaptionFont', `url(/${style.font})`, { weight: '700' });
  document.fonts.add(await face.load());

  const chunks = [];
  narration.lines.forEach((line, i) => {
    const phrases = style.chunks[i];
    if (phrases.join(' ') !== line.text) throw new Error(`caption chunks of shot ${line.shot} differ from the script`);
    let next = 0;
    for (const phrase of phrases) {
      const count = phrase.split(' ').length;
      chunks.push({ shot: line.shot, words: line.words.slice(next, next += count) });
    }
  });
  chunks.forEach((c, i) => {
    const shot = timing.shots.find((s) => s.shot === c.shot);
    c.start = c.words[0].start - 0.04; // never earlier than the shot itself
    c.end = Math.min(shot.end - 0.002, c.words.at(-1).end + 0.4, (chunks[i + 1]?.words[0].start ?? 1e9) - 0.04);
  });

  const { width, height } = story;
  return (ctx, t) => {
    const chunk = chunks.find((c) => t >= c.start && t < c.end);
    if (!chunk) return;
    ctx.save();
    ctx.font = `700 ${style.size}px CaptionFont`;
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    // break into lines that fit
    const space = ctx.measureText(' ').width * 1.15;
    const lines = [{ words: [], width: 0 }];
    for (const w of chunk.words) {
      const size = ctx.measureText(w.word).width;
      let line = lines.at(-1);
      if (line.words.length && line.width + space + size > width * style.maxWidth) lines.push(line = { words: [], width: 0 });
      line.width += (line.words.length ? space : 0) + size;
      line.words.push({ ...w, size });
    }
    const current = chunk.words.findLast((w) => t >= w.start - 0.02) ?? chunk.words[0];
    const pop = clamp((t - chunk.start) / 0.12);
    const scale = 0.86 + 0.14 * (1 - (1 - pop) ** 3);
    const step = style.size * style.lineHeight;
    ctx.translate(width * style.x, height * (style.shotY[chunk.shot] ?? style.y));
    ctx.scale(scale, scale);
    lines.forEach((line, row) => {
      let x = -line.width / 2;
      const y = (row - (lines.length - 1) / 2) * step;
      for (const w of line.words) {
        ctx.shadowColor = 'rgba(4,6,24,0.65)';
        ctx.shadowBlur = 18;
        ctx.shadowOffsetY = 8;
        ctx.strokeStyle = style.outline;
        ctx.lineWidth = style.outlineWidth;
        ctx.strokeText(w.word, x, y);
        ctx.shadowColor = 'transparent';
        const member = story.voice.cast?.[w.speaker]; // so that a muted video still shows who speaks
        ctx.fillStyle = w.start === current.start ? member?.highlight ?? style.highlight : member?.color ?? style.color;
        ctx.fillText(w.word, x, y);
        x += w.size + space;
      }
    });
    ctx.restore();
  };
}
