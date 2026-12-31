// Deterministic helpers. Nothing here reads a clock or Math.random.
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, k) => a + (b - a) * k;
export const smooth = (a, b, x) => {
  const k = clamp((x - a) / (b - a));
  return k * k * (3 - 2 * k);
};
export const mix = (a, b, k) => a.map((x, i) => lerp(x, b[i], k));
/** Who is speaking at time t ("narrator" or a voice.cast name), or null in a silence. Needs the voxcpm2 voice. */
export const speakerAt = (narration, t) =>
  narration.lines.flatMap((l) => l.parts ?? []).find((p) => t >= p.start && t < p.end)?.speaker ?? null;
/** Piecewise eased keyframes: [[time, value], ...]. */
export const keys = (s, list) => {
  if (s <= list[0][0]) return list[0][1];
  for (let i = 1; i < list.length; i++) {
    const [b, y] = list[i], [a, x] = list[i - 1];
    if (s <= b) return lerp(x, y, smooth(a, b, s));
  }
  return list.at(-1)[1];
};
/** Knocking: hand distance from the door (draws back, lands exactly on each instant) and time since the last hit. */
export const knock = (s, times, reach = 0.17, swing = 0.15) => {
  const away = Math.min(1, ...times.map((k) => Math.abs(s - k) / swing));
  const since = Math.min(9, ...times.filter((k) => s >= k - 0.001).map((k) => s - k));
  return { away, since, gap: smooth(0, 1, away) * reach };
};
