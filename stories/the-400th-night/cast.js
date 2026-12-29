// Everything that is only about "The 400th Night": its robots, houses and street.
export const HIM = { head: 'box', body: 0xe0a23c, trim: 0x8d5a2b, accent: 0xc2412f, eye: 0x4ff0ff };  // cool cyan eyes, scarf
export const HER = { head: 'dome', body: 0xa9a0d8, trim: 0x6d63a8, accent: 0xf08d93, eye: 0xffa52e }; // warm amber eyes, bow

export const DOOR = { x: -0.95, w: 1.12, h: 2.05 };
export const WINDOW = { x: 0.82, y: 1.5, w: 1.5, h: 1.5 };
export const HOUSE = { doorAt: DOOR, windowAt: WINDOW, frame: 0xead9bd, bars: false, socket: true };
export const HER_HOUSE = { wall: 0xa8605f, roof: 0x3b3f6e, door: 0x2f5a66 };
export const HIS_HOUSE = { wall: 0x5f8578, roof: 0x45406a, door: 0x6b4560 };

export const STREET = {
  drifts: [[2.6, 0.2, 0.85, 0.42, 0.6], [1.9, -0.1, 0.55, 0.3, 0.45], [-2.75, 0.15, 0.6, 0.34, 0.5], [-7.4, 0.3, 1.1, 0.5, 0.7]],
  pines: [[2.75, -0.7, 1.05], [3.7, -1.6, 1.35], [-7.9, -0.8, 1.2], [-2.65, -2.6, 1.5]],
};

export const SLEEP_ZS = [1.19, 1.66, -0.45];
