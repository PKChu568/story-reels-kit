// "The 400th Night": set dressing and per-shot staging. update(t) sets everything from t.
import * as THREE from 'three';
import { createRobot } from '/kit/web/props/robot.js';
import { createHouse } from '/kit/web/props/house.js';
import { createBatteryBox } from '/kit/web/props/box.js';
import { createSnow } from '/kit/web/props/snow.js';
import { createOutdoors, createLamp } from '/kit/web/props/environment.js';
import { createCable, createGroundGlow, createHalo, createSled, createZs } from '/kit/web/props/extras.js';
import { clay, glow, setGlow, mesh, rbox, tube, ball } from '/kit/web/props/materials.js';
import { rng, lerp, smooth, clamp, mix, keys, knock } from '/kit/web/util.js';
import { createView, shotAt, eventTime } from '/kit/web/camera.js';
import { HIM, HER, HOUSE, HER_HOUSE, HIS_HOUSE, STREET, DOOR, WINDOW, SLEEP_ZS } from './cast.js';

// ---- story beats, in seconds from the start of their shot (the sound step reads them via events) ----
const KNOCKS = [0.14, 0.46, 0.78, 1.72, 2.04, 2.36]; // shot 1
const PLUG_IN = 1.05;                                 // shot 4
const FIRST_PULSE = 1.2, PULSE_GAP = 0.45;            // shot 4
const FLICKERS = [[0.35, 0.09], [0.55, 0.05], [1.45, 0.16], [1.75, 0.07]]; // shot 5: [start, length]
const WEAK_KNOCKS = [2.75, 3.3, 3.85];                // shot 5
const WINDOW_LIGHT = 0.4, HER_EYES = 0.75;            // shot 6
const DOOR_OPEN = [0.35, 1.45];                       // shot 7
const SLED_MOVES = [0.0, 1.75];                       // shot 8
const BOX_GRAB = 2.25, BOX_LIFT = [2.3, 2.95];        // shot 8
const RETURN_KNOCKS = [0.35, 0.67, 0.99];             // shot 9

const HIS_HOUSE_X = -5.6;
const SOCKET = new THREE.Vector3(DOOR.x + 0.86, 0.55, 0.16);
const BOX_AT_DOOR = [-1.32, 0.08, 0.5];
const BOX_PLUGGED = [-0.62, 0.0, 1.02]; // while he plugs it in
const BOX_WAITING = [0.3, 0.0, 0.95]; // moved aside so he can reach the door
const KNOCK_AT = new THREE.Vector3(DOOR.x + 0.02, 1.02, 0.2);

const v = (x, y, z) => new THREE.Vector3(x, y, z);
const breathe = (t, rate = 2.1, phase = 0) => Math.sin(t * rate + phase);

export function create({ story, timing }) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, story.width / story.height, 0.1, 100);
  const night = createOutdoors({ seed: story.seed, ...STREET });
  scene.add(night.root);
  const discHome = night.disc.position.clone();

  const herHouse = createHouse({ ...HOUSE, ...HER_HOUSE });
  const hisHouse = createHouse({ ...HOUSE, ...HIS_HOUSE });
  hisHouse.position.x = HIS_HOUSE_X;
  scene.add(herHouse, hisHouse);

  const lamp = createLamp();
  scene.add(lamp.root);

  const him = createRobot(HIM);
  const her = createRobot(HER);
  const box = createBatteryBox();
  const sled = createSled();
  const snow = createSnow({ seed: story.seed + 1 });
  scene.add(him.root, her.root, box.root, sled.root, snow.root);

  // ---- footprints ----
  const random = rng(story.seed + 2);
  const trail = new THREE.CatmullRomCurve3([
    [HIS_HOUSE_X + DOOR.x, 0.6], [-4.9, 1.7], [-2.7, 2.1], [-0.9, 1.9], [-0.35, 0.9],
  ].map(([x, z]) => v(x, 0.012, z)));
  const footGeometry = new THREE.CircleGeometry(0.058, 16);
  const layPrints = (material, { count = 46, shift = 0, from = 0 } = {}) => {
    const group = new THREE.Group();
    for (let i = 0; i < count; i++) {
      const u = from + (1 - from) * (i / count), at = trail.getPointAt(u), dir = trail.getTangentAt(u), side = i % 2 ? 1 : -1;
      const foot = mesh(footGeometry, material, { parent: group, cast: false });
      foot.position.set(at.x - dir.z * (side * 0.13 + shift), 0.012, at.z + dir.x * (side * 0.13 + shift) + random() * 0.03);
      foot.rotation.set(-Math.PI / 2, 0, Math.atan2(dir.x, dir.z));
      foot.scale.set(0.9, 1.35, 1);
    }
    scene.add(group);
    return group;
  };
  const print = clay(0x93a7d8);
  layPrints(print);
  // older nights, half filled with fresh snow (only shown in the wide shot)
  const oldTrails = [0.42, -0.38, 0.75].map((shift) => {
    const material = clay(0x93a7d8, { transparent: true, opacity: 0 });
    return { material, group: layPrints(material, { shift, count: 40 }) };
  });
  // many nights of walking: worn trails across the foreground, for the wide shot only
  const wornMat = clay(0x6a80c4);
  const worn = new THREE.Group();
  [
    [[-8.6, 1.5], [-6.4, 3.0], [-3.6, 3.5], [-1.6, 2.7], [-0.6, 1.2]],
    [[-7.4, 2.0], [-5.0, 2.5], [-3.2, 4.4], [-1.0, 3.6], [-0.2, 1.3]],
    [[-6.9, 1.2], [-4.4, 2.9], [-1.9, 4.0], [0.3, 2.8], [-0.1, 1.2]],
  ].forEach((points) => {
    const curve = new THREE.CatmullRomCurve3(points.map(([x, z]) => v(x, 0.012, z)));
    const count = Math.round(curve.getLength() / 0.24);
    for (let i = 0; i < count; i++) {
      const at = curve.getPointAt(i / count), dir = curve.getTangentAt(i / count), side = i % 2 ? 1 : -1;
      const foot = mesh(footGeometry, wornMat, { parent: worn, cast: false });
      foot.position.set(at.x - dir.z * side * 0.13, 0.016, at.z + dir.x * side * 0.13);
      foot.rotation.set(-Math.PI / 2, 0, Math.atan2(dir.x, dir.z));
      foot.scale.set(1.25, 1.85, 1);
    }
  });
  scene.add(worn);

  // her footsteps up to his door, the mirror of his at hers
  const herPrints = layPrints(print, { from: 0.72, count: 14 });
  herPrints.position.x = HIS_HOUSE_X;

  // tracks the sled leaves on the way home
  const sledTracks = new THREE.Group();
  for (const z of [1.55, 1.95]) {
    mesh(new THREE.PlaneGeometry(1, 0.05), print, { rot: [-Math.PI / 2, 0, 0], at: [0, 0.013, z], parent: sledTracks, cast: false });
  }
  scene.add(sledTracks);

  // ---- her room, seen through the window ----
  const room = new THREE.Group();
  scene.add(room);
  const wood = clay(0x6d4a45), cream = clay(0xead9bd);
  mesh(rbox(3.4, 0.1, 1.7, 0.03), clay(0x5a4460), { at: [0, 0.02, -1.05], parent: room });
  mesh(rbox(0.95, 0.12, 0.6, 0.05), wood, { at: [WINDOW.x, 0.48, -0.95], parent: room });
  for (const s of [-1, 1]) mesh(tube(0.05, 0.05, 0.45), wood, { at: [WINDOW.x + s * 0.38, 0.23, -0.9], parent: room });
  // chair back, shelf with a plant and books
  mesh(rbox(0.86, 0.95, 0.1, 0.05), wood, { at: [WINDOW.x, 0.95, -1.42], parent: room });
  mesh(rbox(0.6, 0.07, 0.25, 0.02), wood, { at: [0.33, 1.86, -1.7], parent: room });
  mesh(tube(0.08, 0.06, 0.16), clay(0x3f8f86), { at: [0.16, 1.98, -1.7], parent: room });
  mesh(ball(0.11), clay(0x4f7d5a), { at: [0.16, 2.13, -1.7], parent: room });
  [0xc2412f, 0xead9bd, 0x3f8f86].forEach((c, i) => mesh(rbox(0.07, 0.24 - i * 0.03, 0.18, 0.01), clay(c), { at: [0.38 + i * 0.09, 2.01 - i * 0.015, -1.7], parent: room }));
  // a picture of the two of them
  mesh(rbox(0.5, 0.4, 0.05, 0.02), cream, { at: [1.38, 1.98, -1.8], parent: room });
  mesh(rbox(0.42, 0.32, 0.02, 0.01), clay(0x2c3452), { at: [1.38, 1.98, -1.76], parent: room });
  mesh(rbox(0.11, 0.11, 0.02, 0.03), clay(0xe0a23c), { at: [1.29, 1.95, -1.74], parent: room });
  mesh(ball(0.065), clay(0xa9a0d8), { at: [1.47, 1.95, -1.74], scale: [1, 1, 0.3], parent: room });
  // curtains drawn back to the sides
  const curtain = clay(0x8f4f7a);
  for (const s of [-1, 1]) {
    for (let i = 0; i < 3; i++) {
      mesh(tube(0.035, 0.065, 1.5, 12), curtain, { at: [WINDOW.x + s * (0.77 - i * 0.065), 1.47, -0.36 - (i % 2) * 0.04], parent: room, cast: false });
    }
    mesh(rbox(0.22, 0.06, 0.1, 0.02), cream, { at: [WINDOW.x + s * 0.7, 1.13, -0.34], parent: room, cast: false });
  }
  const lampShade = glow(0xffc478, 0.1);
  mesh(new THREE.ConeGeometry(0.2, 0.24, 24, 1, true), lampShade, { at: [1.55, 2.6, -1.25], parent: room, cast: false });
  mesh(tube(0.01, 0.01, 0.3), wood, { at: [1.55, 2.85, -1.25], parent: room, cast: false });
  const zs = createZs({ at: SLEEP_ZS });
  scene.add(zs.root);

  // ---- lights of the two interiors ----
  const point = (color, distance, at, shadows = true) => {
    const l = new THREE.PointLight(color, 0, distance, 2);
    l.position.set(...at);
    l.castShadow = shadows;
    l.shadow.bias = -0.002;
    scene.add(l);
    return l;
  };
  // cool moon fill while she sleeps, warm lamp once she wakes
  const fill = point(0x7f9cff, 2.6, [WINDOW.x - 0.6, 2.25, -0.45]);
  const warm = point(0xff9b45, 3.2, [1.45, 2.3, -0.9]);
  const hall = point(0xffa04a, 3.4, [DOOR.x + 0.25, 1.9, -1.3]);
  // soft warm patches of light lying on the snow
  const windowGlow = createGroundGlow({ x: WINDOW.x - 0.25, near: 0.12, far: 2.7, nearWidth: 1.3, farWidth: 2.4, skew: -0.25 });
  const doorGlow = createGroundGlow({ x: DOOR.x, near: 0.1, far: 2.9, nearWidth: 0.95, farWidth: 2.2, skew: 0.15 });
  scene.add(windowGlow.root, doorGlow.root);

  // thin additive pane: what makes the window itself read as lit
  const paneMat = new THREE.MeshBasicMaterial({ color: 0xff8a30, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
  mesh(new THREE.PlaneGeometry(WINDOW.w - 0.02, WINDOW.h - 0.02), paneMat,
    { at: [WINDOW.x, WINDOW.y, -0.2], parent: scene, cast: false, receive: false });

  // golden room behind her, a halo round the opening, and light thrown onto his face
  const backGlow = createHalo({
    width: 2.2, height: 2.1, at: [WINDOW.x, 1.45, -1.83], color: 0xffa424,
    draw: (g) => {
      const r = g.createRadialGradient(128, 120, 20, 128, 128, 150);
      r.addColorStop(0, '#fff'); r.addColorStop(0.55, '#aaa'); r.addColorStop(1, '#222');
      g.fillStyle = r; g.fillRect(0, 0, 256, 256);
    },
  });
  const rimGlow = createHalo({
    width: 2.6, height: 2.6, at: [WINDOW.x, WINDOW.y, 0.13], color: 0xff9a22,
    draw: (g) => { // a soft arch just outside the opening
      const k = 256 / 2.6, r = (WINDOW.w / 2 + 0.07) * k, top = 128 - (WINDOW.h / 2) * k + r, bottom = 128 + (WINDOW.h / 2) * k;
      g.filter = 'blur(17px)';
      g.strokeStyle = '#fff'; g.lineWidth = 24;
      g.beginPath();
      g.moveTo(128 - r, bottom - 8); g.lineTo(128 - r, top); g.arc(128, top, r, Math.PI, 0); g.lineTo(128 + r, bottom - 8);
      g.stroke();
    },
  });
  // painted solid onto the back wall, so furniture stands out against it
  Object.assign(backGlow.root.material, { blending: THREE.NormalBlending, transparent: false, alphaMap: null });
  const wallGlow = backGlow.root.material.userData.base;
  scene.add(backGlow.root, rimGlow.root);
  const faceLight = new THREE.SpotLight(0xffb04a, 0, 4, 0.55, 0.9, 1.2);
  faceLight.position.set(0.55, 1.75, 0.2);
  faceLight.target.position.set(-0.52, 1.2, 1.0);
  scene.add(faceLight, faceLight.target);

  // ---- cables and the energy that runs along them ----
  const chestCable = createCable({ color: 0x20222f });
  const boxCable = createCable({ color: 0x20222f });
  const rope = createCable({ color: 0xead9bd, radius: 0.016 });
  const plug = mesh(rbox(0.12, 0.12, 0.11, 0.03), clay(0xead9bd), { parent: scene });
  const pulseMat = glow(0x7ff6ff, 1.7);
  const pulses = [...Array(8)].map(() => mesh(ball(0.048, 16, 10), pulseMat, { parent: scene, cast: false }));
  const socketGlow = mesh(new THREE.TorusGeometry(0.09, 0.016, 8, 32), glow(0x7ff6ff, 1.15), { at: [SOCKET.x, SOCKET.y, SOCKET.z + 0.04], parent: scene, cast: false });

  /** Cords from his chest to the box, and from the box to the plug. */
  function wire(boxAt, plugAt, via) {
    const chest = him.portAt();
    const [bx, by, bz] = boxAt;
    const inlet = v(bx + 0.3, by + 0.22, bz), outlet = v(bx + 0.02, by + 0.22, bz - 0.19);
    const mid = chest.clone().lerp(inlet, 0.5);
    mid.y = Math.max(0.05, Math.min(chest.y, inlet.y) - 0.18);
    mid.z += 0.12;
    const a = chestCable.set([chest, ...(via ?? [mid]), inlet]);
    const low = outlet.clone().lerp(plugAt, 0.5);
    low.y = Math.max(0.05, Math.min(outlet.y, plugAt.y) - 0.16);
    low.z += 0.06;
    const b = boxCable.set([outlet, low, plugAt.clone().add(v(0, 0, 0.07))]);
    plug.visible = true;
    plug.position.copy(plugAt).add(v(0, 0, 0.02));
    return [a, b];
  }
  /** One pulse launched at each instant, travelling him -> box -> socket. */
  function flow([a, b], s, starts, travel = 1.0) {
    starts.forEach((start, i) => {
      const k = (s - start) / travel;
      if (k <= 0 || k >= 1 || !pulses[i]) return;
      pulses[i].visible = true;
      pulses[i].position.copy(k < 0.5 ? a.getPointAt(k * 2) : b.getPointAt(k * 2 - 1));
      pulses[i].scale.setScalar(0.8 + 0.5 * Math.sin(Math.PI * k));
    });
  }

  scene.add(chestCable.root, boxCable.root, rope.root);

  // ---- little strokes that show a knock landing ----
  const marks = new THREE.Group();
  const markMat = glow(0xfff1d0, 1.3);
  for (const a of [1.15, 1.95, 2.75]) {
    mesh(new THREE.CapsuleGeometry(0.014, 0.09, 4, 8), markMat,
      { at: [Math.cos(a) * 0.23, Math.sin(a) * 0.23, 0.03], rot: [0, 0, a - Math.PI / 2], parent: marks, cast: false });
  }
  scene.add(marks);
  const showMarks = (since, x = 0, strength = 1) => {
    marks.visible = since < 0.16;
    marks.position.set(KNOCK_AT.x + x, KNOCK_AT.y, KNOCK_AT.z);
    marks.scale.setScalar((0.8 + since * 2.5) * strength);
  };

  const view = createView(camera);

  /** Her, asleep in her chair. */
  const sleeping = (t) => her.pose({
    at: [WINDOW.x, 0, -0.9], sit: -0.3, yaw: -0.05, lean: 0.14, bob: 0.008 * breathe(t, 1.6),
    headPitch: 0.36 + 0.025 * breathe(t, 1.6), headRoll: 0.34, headYaw: -0.12, eyes: 0, asleep: true,
    legL: -1.4, legR: -1.4,
  });

  function reset(t) {
    marks.visible = plug.visible = socketGlow.visible = false;
    for (const p of pulses) p.visible = false;
    chestCable.hide(); boxCable.hide(); rope.hide();
    her.root.visible = him.root.visible = true;
    sled.root.visible = sledTracks.visible = herPrints.visible = worn.visible = false;
    for (const o of oldTrails) o.group.visible = false;
    fill.intensity = warm.intensity = hall.intensity = 0;
    windowGlow.set(0); doorGlow.set(0);
    backGlow.set(0); rimGlow.set(0);
    faceLight.intensity = 0;
    fill.position.set(WINDOW.x - 0.6, 2.25, -0.45);
    print.color.set(0x93a7d8);
    paneMat.opacity = 0;
    setGlow(lampShade, 0.1);
    herHouse.userData.door.rotation.y = 0;
    lamp.root.position.set(-2.45, 0, 0.95);
    snow.root.position.set(0, 0, 0);
    night.disc.position.copy(discHome);
    night.disc.scale.setScalar(1);
    night.moon.intensity = 1.7;
    night.hemi.intensity = 1.25;
    zs.set(t, 0);
    sleeping(t);
  }

  /** Warm light in her house: window, room lamp, patch on the snow. */
  function homeLights(k) {
    warm.intensity = 2.8 * k;
    windowGlow.set(0.85 * k);
    paneMat.opacity = 0.08 * k;
    setGlow(lampShade, 0.1 + 1.3 * k);
  }

  // Shot 1 and its mirror (shot 9) share this staging; `x` moves it to the other house.
  function knockingAtDoor(t, s, knocker, x, times, eyes) {
    const k = knock(s, times);
    knocker.pose({
      at: [x - 0.36, 0.02, 0.66], yaw: -2.45, headYaw: 1.32 + 0.03 * breathe(s, 1.7), headPitch: 0.04 + 0.05 * (1 - k.away),
      headRoll: -0.06, lean: 0.05 * (1 - k.away), bob: 0.006 * breathe(s, 2.4), eyes,
      left: [x + KNOCK_AT.x + k.gap * 0.4, KNOCK_AT.y - k.gap * 0.25, KNOCK_AT.z + 0.01 + k.gap],
    });
    showMarks(k.since, x);
  }

  // Each shot gets `s` (seconds into the shot), `u` (0..1 through it) and the global `t`.
  const shots = {
    1(s, u, t) {
      knockingAtDoor(t, s, him, 0, KNOCKS, 0.85);
      box.set({ at: BOX_AT_DOOR, yaw: 0.2, charge: 0.67 });
      her.root.visible = false; // the window stays dark until shot 3
      const focus = view([-0.6, 1.14, 0.35], -0.33, 0.75, lerp(7.8, 7.25, smooth(0, 1, u)));
      return { focus, dof: 14 };
    },

    2(s, u, t) {
      // the wide street: the moon crosses the sky night after night, old tracks surface in the snow
      knockingAtDoor(t, s, him, 0, [0.5, 0.85, 1.75, 2.1, 3.0, 3.35], 0.85);
      marks.visible = false;
      box.set({ at: BOX_AT_DOOR, yaw: 0.2, charge: 0.67 });
      her.root.visible = false;
      oldTrails.forEach((o, i) => {
        o.group.visible = true;
        o.material.opacity = smooth(0.1 + i * 0.8, 0.7 + i * 0.8, s);
        o.material.color.set(0x6478bc);
      });
      print.color.set(0x6a80c4);
      worn.visible = true;
      const target = [-2.35, 1.45, 0.9], azimuth = lerp(0.84, 0.76, smooth(0, 1, u));
      const focus = view(target, azimuth, 3.5, lerp(15.6, 14.8, u), 34);
      // three nights: each "Same" starts a new arc of the moon
      const beats = [0, 1.19, 2.13, u > 1 ? 4 : 3.75];
      let i = 0;
      while (i < 2 && s >= beats[i + 1]) i++;
      const k = clamp((s - beats[i]) / (beats[i + 1] - beats[i]));
      const forward = v(-Math.sin(azimuth), 0, -Math.cos(azimuth)), side = v(Math.cos(azimuth), 0, -Math.sin(azimuth));
      night.disc.position.copy(camera.position).addScaledVector(forward, 45)
        .addScaledVector(side, lerp(-10.5, 10.5, k));
      night.disc.position.y = camera.position.y - 3.4 + 2.2 * Math.sin(Math.PI * k);
      night.disc.scale.setScalar(0.55);
      const dim = 0.55 + 0.45 * Math.sin(Math.PI * k) ** 0.5;
      night.moon.intensity = 2.1 * dim;
      night.hemi.intensity = 1.45 * (0.7 + 0.3 * dim);
      return { focus, dof: 7, exposure: 1.12 };
    },

    3(s, u, t) {
      him.pose({
        at: [-0.2, 0, 0.8], yaw: 2.35, headYaw: -0.78, headPitch: -0.02 + 0.03 * breathe(s, 1.3), headRoll: -0.1 * smooth(0.6, 2.2, s),
        bob: 0.008 * breathe(s, 2.2), lean: 0.06 * smooth(0.3, 1.8, s), eyes: 0.65, eyeCast: 0,
        // one hand comes up to the sill
        right: mix([0.3, 0.36, 0.72], [0.3, 0.86, 0.42], smooth(0.9, 2.0, s)),
      });
      box.set({ at: [0.78, 0, 1.15], yaw: -0.35, charge: 0.67 });
      fill.intensity = 3.6;
      zs.set(t, 1);
      const focus = view([0.5, 1.34, -0.5], -0.05, 0.35, lerp(9.0, 8.0, smooth(0, 1, u)));
      return { focus, dof: 10, exposure: 1.15 };
    },

    4(s, u) {
      const push = keys(s, [[0, 0], [0.45, -0.35], [0.8, 0.3], [PLUG_IN, 1]]); // pull back, then in
      const held = v(0.2, 0.62, 0.38);
      const plugAt = held.clone().lerp(SOCKET, push);
      const drain = smooth(FIRST_PULSE, 3.4, s);
      const since = s - FIRST_PULSE;
      const beat = since > 0 && since < 2.4 ? Math.exp(-((since % PULSE_GAP) * 9)) : 0;
      const eyes = lerp(0.85, 0.34, drain) - 0.08 * beat;
      him.pose({
        at: [0.5, 0, 0.58], yaw: -1.35, headYaw: 0.85, headPitch: 0.06 + 0.16 * drain, headRoll: -0.08 * drain,
        lean: 0.1 * push + 0.08 * drain, sit: 0.03 * drain, bob: 0.006 * breathe(s, 2.3), eyes,
        antenna: eyes - 0.1 * beat, chest: lerp(0.9, 0.35, drain) + 0.5 * beat,
        right: [plugAt.x + 0.08, plugAt.y, plugAt.z + 0.08],
      });
      box.set({ at: BOX_PLUGGED, yaw: -0.12, charge: s > FIRST_PULSE && beat > 0.45 ? 1 : 0.67 });
      // the plug stays in the hand until it clicks home
      const tip = s < PLUG_IN ? him.handAt(1).add(v(-0.09, 0, -0.02)).lerp(SOCKET, smooth(0.8, PLUG_IN, s)) : SOCKET.clone();
      const paths = wire(BOX_PLUGGED, tip);
      flow(paths, s, [...Array(6)].map((_, i) => FIRST_PULSE + i * PULSE_GAP), 0.9);
      socketGlow.visible = s >= PLUG_IN;
      socketGlow.scale.setScalar(1 + 0.35 * beat + 0.7 * Math.exp(-Math.max(0, s - PLUG_IN) * 6));
      // each pulse that arrives stirs a faint warmth inside the house
      const arrived = s - FIRST_PULSE - 0.9;
      if (arrived > 0) homeLights(0.16 * Math.exp(-(arrived % PULSE_GAP) * 6) + 0.05 * smooth(0, 2, arrived));
      her.root.visible = false;
      const focus = view([-0.12, 0.92, 0.5], lerp(-0.42, -0.36, u), 0.55, lerp(7.9, 7.1, smooth(0, 1, u)));
      return { focus, dof: 12, bloom: 0.55, exposure: 1.1 };
    },

    5(s, u, t) {
      const out = FLICKERS.some(([a, d]) => s >= a && s < a + d);
      const tired = smooth(0, 2.0, s);
      const eyes = (out ? 0.03 : lerp(0.42, 0.24, tired) + 0.04 * Math.sin(s * 13) * (1 - smooth(2.2, 2.8, s)));
      const sway = Math.sin(s * 2.6) * keys(s, [[0, 0.02], [1.2, 0.09], [2.0, 0.03], [4.2, 0.02]]);
      const k = knock(s, WEAK_KNOCKS, 0.13, 0.24);
      const raise = smooth(1.95, 2.55, s);
      const tremble = raise * 0.012 * Math.sin(s * 34);
      const rest = v(-0.62, 0.34, 0.72);
      const hit = v(KNOCK_AT.x + k.gap * 0.4, KNOCK_AT.y - 0.04 - k.gap * 0.3 + tremble, KNOCK_AT.z + 0.01 + k.gap);
      const hand = rest.clone().lerp(hit, raise);
      him.pose({
        at: [-0.36, 0.0, 0.66], yaw: -2.45, roll: sway, lean: 0.05 + 0.06 * tired + 0.04 * (1 - k.away) * raise,
        headYaw: 1.38 - 0.25 * smooth(2.0, 2.7, s), headPitch: keys(s, [[0, 0.06], [1.6, 0.34], [2.0, 0.34], [2.7, 0.1]]),
        headRoll: -0.06 - sway * 0.8, sit: 0.035 * tired, eyes, open: lerp(0.75, 0.55, tired), antenna: eyes * 0.7,
        left: hand.toArray(),
      });
      box.set({ at: BOX_WAITING, yaw: -0.12, charge: 0.34 });
      // the cord drops from his chest to the snow and trails round to the box
      const front = v(-0.64, 0, -0.77), right = v(0.77, 0, -0.64);
      const low = him.portAt().addScaledVector(front, 0.12).setY(0.24);
      wire(BOX_WAITING, SOCKET.clone(), [low, low.clone().addScaledVector(right, 0.36).setY(0.05)]);
      socketGlow.visible = true;
      socketGlow.scale.setScalar(0.85);
      her.root.visible = false;
      showMarks(k.since, 0, 0.75);
      const focus = view([-0.5, 1.2, 0.5], -0.32, 0.25, lerp(4.9, 4.2, smooth(0, 1, u)));
      return { focus, dof: 14, exposure: 1.1 };
    },

    6(s, u, t) {
      const flick = s > WINDOW_LIGHT - 0.2 && s < WINDOW_LIGHT - 0.12 ? 0.25 : 0; // the bulb catches
      const wake = Math.max(flick, smooth(WINDOW_LIGHT, WINDOW_LIGHT + 0.3, s));
      const eyesOn = smooth(HER_EYES, HER_EYES + 0.12, s);
      const blink = 1 - 0.9 * Math.max(0, 1 - Math.abs(s - 1.2) / 0.08);
      const rise = smooth(HER_EYES - 0.05, 1.5, s);
      const sag = smooth(0.5, 2.0, s);
      him.pose({
        at: [-0.52, 0.0, 1.0], yaw: 1.55, headYaw: -0.95, headPitch: 0.06 + 0.2 * sag, headRoll: 0.1,
        lean: 0.05 + 0.08 * sag, sit: 0.05 * sag, eyes: lerp(0.24, 0.07, sag), open: lerp(0.55, 0.3, sag),
      });
      box.set({ at: BOX_WAITING, yaw: -0.15, charge: 0.34 });
      wire(BOX_WAITING, SOCKET.clone());
      flow([chestCable.curve, boxCable.curve], s, [-0.7, -0.35, 0.0], 1.0); // the last of it
      her.pose({
        at: [WINDOW.x + 0.03, 0.02, -0.82], sit: -0.3, yaw: -0.3, legL: -1.4, legR: -1.4,
        headYaw: -0.12 - 0.22 * rise, headPitch: lerp(0.36, 0.06, rise), headRoll: lerp(0.34, -0.06, rise),
        lean: lerp(0.14, 0.02, rise), eyes: eyesOn, eyeCast: 0.12, open: blink, asleep: eyesOn < 0.02,
      });
      homeLights(wake);
      backGlow.root.visible = wake > 0.01;
      backGlow.root.material.color.copy(wallGlow).multiplyScalar(1.1 * wake);
      rimGlow.set(0.55 * wake, 1.2);
      windowGlow.set(1.0 * wake);
      paneMat.opacity = 0.07 * wake;
      warm.intensity = 3.2 * wake;
      faceLight.intensity = 16 * wake;
      night.moon.intensity = lerp(1.7, 1.25, wake); // the night steps back
      const focus = view([0.3, 1.22, 0.3], -0.12, 1.3, lerp(8.5, 7.8, smooth(0, 1, u)));
      return { focus, dof: 8, bloom: 0.62 };
    },

    7(s, u, t) {
      const open = smooth(...DOOR_OPEN, s);
      herHouse.userData.door.rotation.y = -1.9 * open;
      homeLights(1);
      windowGlow.set(0.4);
      hall.intensity = 4.5;
      doorGlow.set(0.66 * open);
      const see = smooth(1.5, 2.2, s); // she notices him
      her.pose({
        at: [DOOR.x - 0.02, 0.06, lerp(-0.62, -0.42, smooth(1.0, 2.2, s))], yaw: 0.12,
        headYaw: 0.3 * see, headPitch: 0.02 + 0.3 * see, headRoll: 0.1 * smooth(2.1, 3.0, s),
        lean: 0.09 * see, bob: 0.006 * breathe(s, 2.0), eyes: 1, eyeCast: open,
        open: 1 - 0.9 * Math.max(0, 1 - Math.abs(s - 2.7) / 0.09),
        left: mix([DOOR.x + 0.4, 0.34, -0.45], [DOOR.x + 0.1, 0.74, -0.08], smooth(1.8, 2.5, s)),
      });
      him.pose({
        at: [0.0, 0.0, 1.15], yaw: -0.6, sit: 0.2, legL: -1.45, legR: -1.3, lean: 0.14,
        headPitch: 0.42, headRoll: 0.24, headYaw: -0.12, eyes: 0,
        left: [0.34, 0.09, 1.28], right: [-0.42, 0.09, 1.35],
      });
      box.set({ at: [0.52, 0, 0.62], yaw: -0.3, charge: 0.34 });
      wire([0.52, 0, 0.62], SOCKET.clone());
      const focus = view([-0.3, 1.0, 0.35], -0.1, 1.0, lerp(8.8, 8.3, smooth(0, 1, u)));
      return { focus, dof: 10, exposure: 1.02 };
    },

    8(s, u, t) {
      her.root.visible = him.root.visible = sled.root.visible = true;
      sledTracks.visible = true;
      homeLights(1);
      return s < SLED_MOVES[1] ? pulling(s) : liftingBox(s - SLED_MOVES[1]);
    },

    9(s, u, t) {
      const x = HIS_HOUSE_X;
      knockingAtDoor(t, s, her, x, RETURN_KNOCKS, 0.95);
      // he sits inside his own dark window, propped up high enough to be seen over her
      him.pose({
        at: [x + WINDOW.x + 0.16, 0, -0.55], sit: -0.46, yaw: -0.3, lean: 0.06, legL: -1.4, legR: -1.4,
        headPitch: 0.36, headRoll: 0.3, headYaw: -0.08, eyes: 0,
      });
      fill.position.set(x + WINDOW.x - 0.3, 2.2, -0.05);
      fill.intensity = 3.0;
      box.set({ at: [x + BOX_AT_DOOR[0], BOX_AT_DOOR[1], BOX_AT_DOOR[2]], yaw: 0.2, charge: 0.34 });
      lamp.root.position.x += x;
      snow.root.position.x = x;
      herPrints.visible = true;
      // pull back to exactly where shot 1 starts, so the reel loops
      const back = smooth(0.5, 1, u); // start favouring the window, settle on shot 1's framing
      const focus = view([x - lerp(0.3, 0.6, back), 1.14 + 0.1 * (1 - back), 0.35], lerp(-0.05, -0.33, back), lerp(1.15, 0.75, back), lerp(8.55, 7.8, back));
      return { focus, dof: 14 };
    },
  };

  // ---- shot 8, first half: she pulls him home ----
  function pulling(s) {
    const x = -1.9 - 1.05 * s - 0.12 * smooth(0, 0.4, s); // her position
    const z = 1.75;
    const start = smooth(0, 0.35, s);
    const phase = s * Math.PI * 2 * 2.0;
    const swing = 0.5 * Math.sin(phase);
    her.pose({
      at: [x, 0, z], yaw: -Math.PI / 2, lean: 0.14 + 0.08 * start, bob: 0.02 * Math.abs(Math.cos(phase)),
      legL: swing, legR: -swing, liftL: 0.06 * Math.max(0, -Math.cos(phase)), liftR: 0.06 * Math.max(0, Math.cos(phase)),
      headPitch: 0.08, headYaw: 0.55, roll: 0.035 * Math.sin(phase), eyes: 1,
      left: [x + 0.34, 0.47, z + 0.27], right: [x + 0.34, 0.47, z - 0.27],
    });
    const sx = x + 1.45;
    const jolt = 0.008 * Math.abs(Math.sin(phase));
    sled.set([sx, 0, z], -Math.PI / 2);
    him.pose({
      at: [sx + 0.08, 0.14 + jolt, z], yaw: -Math.PI / 2, sit: 0.2, legL: -1.45, legR: -1.35, lean: -0.06,
      headPitch: 0.34 + 0.04 * Math.sin(phase - 1.2), headRoll: 0.24 + 0.05 * Math.sin(phase / 2 - 1), headYaw: 0.55, eyes: 0,
    });
    rope.set([her.handAt(0), v(x + 0.6, 0.27, z + 0.27), v(sx - 0.6, 0.15, z + 0.2)]);
    box.set({ at: [sx + 0.55, 0.14 + jolt, z], yaw: -Math.PI / 2, charge: 0.34 });
    const len = (-1.9 + 1.45) - sx + 0.4;
    sledTracks.scale.x = len;
    sledTracks.position.set(sx + len / 2 + 0.4, 0, 0); // all three axes: the second half moves it
    const focus = view([x + 0.72, 0.9, z], 0.1 - 0.05 * s, 1.5, 10.6 - 0.25 * s);
    return { focus, dof: 9, exposure: 1.1 };
  }

  // ---- shot 8, second half: at his door she takes up the box ----
  function liftingBox(s) {
    const x = HIS_HOUSE_X;
    const grab = BOX_GRAB - SLED_MOVES[1], a = BOX_LIFT[0] - SLED_MOVES[1], b = BOX_LIFT[1] - SLED_MOVES[1];
    const bend = keys(s, [[0, 0.04], [0.1, -0.04], [grab, 0.42], [a, 0.42], [b, -0.03], [b + 0.3, 0.02]]);
    const lift = smooth(a, b, s);
    const hx = x - 0.62, hz = 1.02;
    const boxAt = [hx, 0.02 + 0.4 * lift, hz + 0.72 - 0.08 * lift];
    const reach = smooth(0.05, grab, s);
    const hold = (side) => mix([hx + side * 0.42, 0.34, hz + 0.1], [boxAt[0] + side * 0.36, boxAt[1] + 0.24, boxAt[2]], reach);
    her.pose({
      at: [hx, 0, hz], yaw: 0.05, lean: bend, headPitch: 0.1 + bend * 0.35 - 0.1 * lift, headYaw: 0.5 * smooth(b, b + 0.35, s),
      headRoll: 0.08 * smooth(b, b + 0.4, s), eyes: 1, eyeCast: 0.25, left: hold(1), right: hold(-1),
    });
    box.set({ at: boxAt, yaw: 0.05, charge: 0.34 });
    sled.set([x + 0.55, 0, 0.9], -Math.PI / 2);
    him.pose({
      at: [x + 0.62, 0.14, 0.9], yaw: -0.55, sit: 0.2, legL: -1.45, legR: -1.35, lean: -0.08,
      headPitch: 0.4, headRoll: 0.26, headYaw: 0.1, eyes: 0,
    });
    sledTracks.scale.x = 6;
    sledTracks.position.set(x + 4.2, 0, -0.85);
    const focus = view([x - 0.08, 0.86, 1.1], -0.08, 1.1, 8.3 - 0.45 * smooth(0, 1.85, s));
    return { focus, dof: 11, exposure: 1.1 };
  }

  // ---- event times for the sound step ----
  const at = eventTime(timing);
  const events = [
    ...KNOCKS.map((k) => ({ t: at(1, k), type: 'knock', by: 'him' })),
    { t: at(4, PLUG_IN), type: 'plug-in' },
    ...[...Array(6)].map((_, i) => ({ t: at(4, FIRST_PULSE + i * PULSE_GAP), type: 'energy-pulse' })),
    ...FLICKERS.map(([s, d]) => ({ t: at(5, s), type: 'power-flicker', length: d })),
    ...WEAK_KNOCKS.map((k) => ({ t: at(5, k), type: 'knock-weak', by: 'him' })),
    { t: at(6, WINDOW_LIGHT), type: 'window-light' },
    { t: at(6, HER_EYES), type: 'her-power-on' },
    { t: at(7, DOOR_OPEN[0]), type: 'door-open', length: DOOR_OPEN[1] - DOOR_OPEN[0] },
    { t: at(8, SLED_MOVES[0]), type: 'sled', length: SLED_MOVES[1] },
    { t: at(8, BOX_GRAB), type: 'box-grab' },
    { t: at(8, BOX_LIFT[0]), type: 'box-lift', length: BOX_LIFT[1] - BOX_LIFT[0] },
    ...RETURN_KNOCKS.map((k) => ({ t: at(9, k), type: 'knock', by: 'her' })),
  ].sort((a, b) => a.t - b.t);

  return {
    scene,
    camera,
    events: { story: story.id, duration: timing.duration, shots: timing.shots, events },
    update(t) {
      const { shot, s, u } = shotAt(timing, t);
      reset(t);
      snow.update(t);
      return shots[shot](s, u, t);
    },
  };
}
