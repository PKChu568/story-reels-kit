// Template story: "The Little Gardener". Four shots. update(t) sets everything from t alone:
// never use Math.random, clocks or values remembered from the previous frame.
import * as THREE from 'three';
import { createRobot } from '/kit/web/props/robot.js';
import { createOutdoors } from '/kit/web/props/environment.js';
import { clay, mesh, rbox, ball, tube } from '/kit/web/props/materials.js';
import { lerp, smooth, speakerAt } from '/kit/web/util.js';
import { createView, shotAt, eventTime } from '/kit/web/camera.js';
import { GARDENER, MEADOW, CUP_COLOR, SOIL_COLOR } from './cast.js';

// story beats, in seconds from the start of their shot
const STEP = 0.3125;                  // shot 1: one footfall every STEP seconds
const DRIPS = [0.35, 0.6, 0.85, 1.1]; // shot 3
const FALL = 0.4;                     // time a drop takes to land
const SPROUT = 0.6, HELLO = 1.3;      // shot 4

const PATCH = [0.45, 0, 0.75];        // the patch of dirt

export function create({ story, timing, narration }) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, story.width / story.height, 0.1, 100);
  const view = createView(camera);
  const outdoors = createOutdoors({ seed: story.seed, ...MEADOW });
  const robot = createRobot(GARDENER);
  scene.add(outdoors.root, robot.root);

  mesh(ball(0.42), clay(SOIL_COLOR), { at: PATCH, scale: [1.15, 0.22, 0.9], parent: scene });
  for (let i = 0; i < 9; i++) { // pebbles
    const a = i * 2.4, r = 0.28 + (i % 3) * 0.12;
    mesh(ball(0.035), clay(0xb9a58c), { at: [PATCH[0] + Math.cos(a) * r, 0.06, PATCH[2] + Math.sin(a) * r * 0.7], parent: scene });
  }

  const cup = new THREE.Group();
  mesh(tube(0.11, 0.085, 0.2), clay(CUP_COLOR), { parent: cup });
  mesh(tube(0.095, 0.095, 0.01), clay(0x6fc3ff, { roughness: 0.3 }), { at: [0, 0.1, 0], parent: cup });
  scene.add(cup);

  const water = clay(0x6fc3ff, { roughness: 0.2, emissive: 0x1d5f99 });
  const drops = DRIPS.map(() => mesh(ball(0.045), water, { scale: [1, 1.35, 1], parent: scene }));

  const sprout = new THREE.Group();
  const green = clay(0x6fdc4f, { emissive: 0x1f5a12 });
  mesh(tube(0.025, 0.035, 0.34), green, { at: [0, 0.17, 0], parent: sprout });
  for (const s of [-1, 1]) mesh(ball(0.13), green, { at: [s * 0.11, 0.37, 0], rot: [0, 0, s * 0.5], scale: [1.1, 0.35, 0.7], parent: sprout });
  sprout.position.set(PATCH[0], 0.07, PATCH[2]);
  scene.add(sprout);

  /** Stand the robot at x, holding the cup in its right hand at `hand`. */
  const stand = (x, hand, pose = {}) => {
    robot.pose({ at: [x, 0, 0.75], yaw: Math.PI / 2 - 0.75, right: hand, eyes: 0.9, ...pose });
    cup.position.set(hand[0] + 0.05, hand[1] + 0.07, hand[2] + 0.06);
  };

  const shots = {
    1(s, u) { // walking up with the cup
      const x = lerp(-1.5, -0.45, u);
      const phase = (s / STEP) * Math.PI;
      const swing = 0.45 * Math.sin(phase) * (1 - smooth(0.85, 1, u));
      stand(x, [x + 0.36, 0.52, 1.0], { legL: swing, legR: -swing, bob: 0.02 * Math.abs(Math.sin(phase)), headYaw: 0.25 });
      return { focus: view([x + 0.3, 0.85, 0.75], 0.18, 0.9, lerp(8.2, 7.4, smooth(0, 1, u))), dof: 10, bloom: 0.2, exposure: 0.95 };
    },
    2(s, u) { // only dirt
      stand(-0.45, [-0.09, 0.52, 1.0], { headPitch: 0.38 * smooth(0.1, 0.9, s), headYaw: 0.3, headRoll: 0.12 * smooth(1, 1.6, s) });
      return { focus: view([-0.05, 0.68, 0.75], 0.05, 1.6, lerp(7.6, 6.8, smooth(0, 1, u))), dof: 12, bloom: 0.2, exposure: 0.95 };
    },
    3(s, u, talking) { // pouring, and a word to the seed
      const tip = smooth(0.05, 0.4, s);
      const hand = [lerp(-0.09, 0.23, tip), lerp(0.52, 0.66, tip), lerp(1.0, 0.77, tip)];
      // the one who speaks nods and its eyes brighten, so it reads with the sound off
      stand(-0.4, hand, { headPitch: 0.34 + (talking ? 0.1 * Math.sin(s * 11) : 0), lean: 0.14 * tip, headYaw: 0.2,
        eyes: talking ? 1.35 : 0.9 });
      cup.rotation.z = -1.5 * tip;
      DRIPS.forEach((start, i) => {
        const k = (s - start) / FALL;
        drops[i].visible = k > 0 && k < 1;
        drops[i].position.set(PATCH[0] + (i % 2) * 0.03 - 0.03, lerp(cup.position.y - 0.04, 0.12, k * k), PATCH[2] + 0.06);
      });
      return { focus: view([0.0, 0.72, 0.75], -0.15, 0.8, lerp(6.4, 5.9, smooth(0, 1, u))), dof: 14, bloom: 0.2, exposure: 0.95 };
    },
    4(s, u) { // hello
      const grow = smooth(SPROUT, SPROUT + 0.8, s);
      sprout.visible = grow > 0;
      sprout.scale.setScalar(grow * (1 + 0.15 * Math.sin(Math.PI * grow)));
      sprout.rotation.z = 0.12 * Math.sin((s - HELLO) * 7) * smooth(HELLO, HELLO + 0.2, s) * (1 - smooth(2.2, 2.8, s));
      const joy = smooth(HELLO, HELLO + 0.25, s);
      const hop = 0.14 * Math.abs(Math.sin((s - HELLO) * 7)) * joy * (1 - smooth(2.0, 2.4, s));
      stand(-0.45, [-0.09, 0.52 + hop, 1.0], {
        headPitch: lerp(0.34, 0.2, joy), headYaw: 0.25, headRoll: -0.14 * joy, bob: hop, eyes: 0.9 + 0.4 * joy,
        left: joy > 0 ? [-0.2, lerp(0.4, 0.95, joy) + hop, 0.35] : undefined,
      });
      return { focus: view([0.0, 0.7, 0.75], 0.12, 1.0, lerp(6.4, 7.4, smooth(0.4, 1, u))), dof: 12, bloom: 0.25 };
    },
  };

  const at = eventTime(timing);
  const walk = timing.shots[0].end - timing.shots[0].start;
  const events = [
    ...[...Array(Math.floor((walk * 0.9) / STEP))].map((_, i) => ({ t: at(1, STEP * (i + 0.5)), type: 'footstep' })),
    ...DRIPS.map((d) => ({ t: at(3, d + FALL), type: 'drip' })),
    { t: at(4, SPROUT), type: 'sprout' },
    { t: at(4, HELLO), type: 'hello' },
  ];

  return {
    scene,
    camera,
    events: { story: story.id, duration: timing.duration, shots: timing.shots, events },
    update(t) {
      const { shot, s, u } = shotAt(timing, t);
      // reset anything only some shots change
      cup.rotation.set(0, 0, 0);
      sprout.visible = false;
      for (const d of drops) d.visible = false;
      return shots[shot](s, u, speakerAt(narration, t) === 'Gardener');
    },
  };
}
