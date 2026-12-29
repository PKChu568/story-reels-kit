// Reusable toy robots. Local axes: +z is forward, +y up, +x the robot's left. Feet at y = 0.
import * as THREE from 'three';
import { clay, glow, setGlow, mesh, rbox, ball, tube, capsule, contactShadow } from './materials.js';

const UP = new THREE.Vector3(0, 1, 0);

// A robot is described by: head ('box' = square head, antenna and scarf; 'dome' = round head,
// ear cups, bow and bell body) and four colours. Each story keeps its own robots (see cast.js).
export const DEFAULT_ROBOT = { head: 'box', body: 0x9aa3b5, trim: 0x5c6478, accent: 0x3f7fbf, eye: 0xffffff };

/** Oval patch lying just above a round head, so the visor has a clean edge. */
function visorCap(radius) {
  const g = new THREE.SphereGeometry(1, 72, 16, 0, Math.PI * 2, 0, 0.75);
  g.rotateX(Math.PI / 2);
  const p = g.attributes.position, v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    v.set(v.x * 1.3, v.y * 0.82 - 0.07 * v.z, v.z).setLength(radius);
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return g;
}

export function createRobot(config = {}) {
  const p = { ...DEFAULT_ROBOT, ...config };
  const root = new THREE.Group();
  const skin = clay(p.body), trim = clay(p.trim), accent = clay(p.accent);
  const dark = clay(0x14182c, { roughness: 0.35 });
  const eyeMat = glow(p.eye, 1);
  const lens = clay(0x56648f, { roughness: 0.34 }); // what is left when an eye is off

  const contact = contactShadow(0.55);
  contact.position.y = 0.012;
  root.add(contact);

  const hips = new THREE.Group(); // bob and lean
  root.add(hips);

  const legs = [1, -1].map((side) => { // [left, right], swinging from the hip
    const leg = new THREE.Group();
    leg.position.set(side * 0.17, 0.3, 0);
    mesh(capsule(0.085, 0.14), trim, { at: [0, -0.07, 0], parent: leg });
    mesh(rbox(0.23, 0.14, 0.32, 0.065), skin, { at: [side * 0.01, -0.23, 0.04], parent: leg });
    hips.add(leg);
    return leg;
  });

  const boxy = p.head === 'box';
  if (boxy) {
    mesh(rbox(0.64, 0.52, 0.46, 0.15), skin, { at: [0, 0.56, 0], parent: hips });
    mesh(rbox(0.3, 0.2, 0.05, 0.04), trim, { at: [0, 0.52, 0.23], parent: hips });
    mesh(ball(0.032), accent, { at: [-0.06, 0.52, 0.262], parent: hips });
    mesh(ball(0.032), trim, { at: [0.06, 0.52, 0.262], parent: hips });
  } else {
    const profile = [[0, 0.27], [0.36, 0.28], [0.395, 0.33], [0.37, 0.4], [0.28, 0.58], [0.21, 0.75], [0.17, 0.82], [0, 0.84]]
      .map(([x, y]) => new THREE.Vector2(x, y));
    mesh(new THREE.LatheGeometry(profile, 40), skin, { parent: hips });
    mesh(new THREE.TorusGeometry(0.37, 0.035, 12, 40), trim, { at: [0, 0.37, 0], rot: [Math.PI / 2, 0, 0], parent: hips });
  }

  const head = new THREE.Group();
  head.position.set(0, 0.84, 0);
  hips.add(head);

  if (boxy) {
    mesh(new THREE.TorusGeometry(0.19, 0.075, 14, 32), accent, { at: [0, 0.83, 0], rot: [Math.PI / 2, 0, 0], parent: hips });
    mesh(rbox(0.14, 0.34, 0.07, 0.03), accent, { at: [0.17, 0.66, 0.255], rot: [0, 0, 0.12], parent: hips });
    mesh(rbox(0.94, 0.68, 0.66, 0.2), skin, { at: [0, 0.4, 0], parent: head });
    mesh(rbox(0.76, 0.45, 0.08, 0.15), dark, { at: [0, 0.39, 0.31], parent: head, cast: false });
    mesh(tube(0.022, 0.022, 0.22, 10), trim, { at: [0.14, 0.83, 0], rot: [0, 0, -0.18], parent: head });
    for (const s of [-1, 1]) {
      mesh(tube(0.115, 0.115, 0.09), trim, { at: [s * 0.49, 0.38, 0], rot: [0, 0, Math.PI / 2], parent: head });
    }
  } else {
    mesh(ball(0.43, 48, 32), skin, { at: [0, 0.4, 0], scale: [1.06, 0.98, 0.98], parent: head });
    mesh(visorCap(0.437), dark, { at: [0, 0.4, 0], scale: [1.06, 0.98, 0.98], parent: head, cast: false });
    for (const s of [-1, 1]) {
      mesh(ball(0.15), trim, { at: [s * 0.45, 0.4, 0], scale: [0.6, 1, 1], parent: head });
      mesh(ball(0.07), accent, { at: [s * 0.53, 0.4, 0], scale: [0.6, 1, 1], parent: head });
      mesh(new THREE.ConeGeometry(0.11, 0.21, 20), accent,
        { at: [0.19 + s * 0.11, 0.8, 0.08], rot: [0, 0, s * Math.PI / 2], parent: head });
    }
    mesh(ball(0.06), accent, { at: [0.19, 0.8, 0.09], parent: head });
  }

  const tipMat = glow(p.eye, 3);
  if (boxy) mesh(ball(0.065), tipMat, { at: [0.162, 0.95, 0], parent: head, cast: false });

  const eyes = [-1, 1].map((s) => {
    const eye = new THREE.Group();
    eye.position.set(s * (boxy ? 0.185 : 0.14), boxy ? 0.4 : 0.38, boxy ? 0.352 : 0.418);
    head.add(eye);
    const off = mesh(ball(0.1), lens, { scale: [1, 1.2, 0.22], parent: eye, cast: false });
    const on = mesh(ball(0.1), eyeMat, { at: [0, 0, 0.012], scale: [0.9, 1.1, 0.24], parent: eye, cast: false });
    return { eye, on, off };
  });

  // closed lids, for sleeping
  const lidMat = glow(0xaab8f0, 0.55);
  const lids = eyes.map(({ eye }) => {
    const lid = mesh(new THREE.TorusGeometry(0.075, 0.014, 8, 24, Math.PI), lidMat,
      { at: [eye.position.x, eye.position.y + 0.01, eye.position.z + 0.04], rot: [0, 0, Math.PI], parent: head, cast: false });
    return lid;
  });

  // charging port on the chest, lit while energy leaves or enters
  const portMat = glow(p.eye, 1);
  const port = mesh(ball(0.07), portMat, { at: [0, 0.52, boxy ? 0.27 : 0.26], scale: [1, 1, 0.5], parent: hips, cast: false });

  const eyeLight = new THREE.PointLight(p.eye, 0, 2.6, 2);
  eyeLight.position.set(0, 0.2, 1.0);
  head.add(eyeLight);

  // Arms: two-bone, posed by pointing the hand at a target.
  const UPPER = 0.35, FORE = 0.35;
  const arms = [1, -1].map((side) => { // [left, right]
    const shoulder = new THREE.Vector3(side * (boxy ? 0.36 : 0.23), boxy ? 0.68 : 0.7, 0);
    mesh(ball(0.085), trim, { at: shoulder.toArray(), parent: hips });
    const upper = mesh(capsule(0.06, UPPER - 0.04), trim, { parent: hips });
    const fore = mesh(capsule(0.06, FORE - 0.04), skin, { parent: hips });
    const hand = mesh(ball(0.105), skin, { parent: hips });
    return { side, shoulder, upper, fore, hand };
  });

  const place = (limb, a, b, length) => {
    const dir = b.clone().sub(a);
    limb.position.copy(a).addScaledVector(dir, 0.5);
    limb.scale.set(1, dir.length() / length, 1);
    limb.quaternion.setFromUnitVectors(UP, dir.normalize());
  };

  /** Put a hand at a point given in hips space. */
  function setHand(index, target) {
    const arm = arms[index];
    const d = target.clone().sub(arm.shoulder);
    const dist = Math.min(d.length(), UPPER + FORE - 0.001);
    d.normalize();
    const hand = arm.shoulder.clone().addScaledVector(d, dist);
    const along = dist / 2;
    const bend = Math.sqrt(Math.max(0, UPPER * UPPER - along * along));
    const pole = new THREE.Vector3(arm.side * 0.6, -1, -0.3);
    pole.addScaledVector(d, -pole.dot(d)).normalize();
    const elbow = arm.shoulder.clone().addScaledVector(d, along).addScaledVector(pole, bend);
    place(arm.upper, arm.shoulder, elbow, UPPER);
    place(arm.fore, elbow, hand, FORE);
    arm.hand.position.copy(hand);
  }

  const restHand = (index) => {
    const a = arms[index];
    return a.shoulder.clone().add(new THREE.Vector3(a.side * 0.19, -0.45, 0.07));
  };

  /** Set the whole pose; anything omitted returns to rest, so no state carries over. */
  function pose({ at = [0, 0, 0], yaw = 0, headYaw = 0, headPitch = 0, headRoll = 0,
    lean = 0, sit = 0, bob = 0, roll = 0, eyes: level = 1, open = 1, antenna, asleep = false, chest = 0,
    legL = 0, legR = 0, liftL = 0, liftR = 0, eyeCast = 1, left, right } = {}) {
    root.position.set(...at);
    root.rotation.set(0, yaw, 0);
    hips.position.set(0, bob - sit, 0);
    hips.rotation.set(lean, 0, roll);
    [[legL, liftL], [legR, liftR]].forEach(([angle, lift], i) => {
      legs[i].rotation.x = angle;
      legs[i].position.y = 0.3 + lift;
    });
    for (const lid of lids) lid.visible = asleep;
    for (const e of eyes) e.off.visible = !asleep;
    port.visible = chest > 0.01;
    setGlow(portMat, 0.2 + 1.8 * chest);
    head.rotation.set(headPitch, headYaw, headRoll, 'YXZ');
    root.updateMatrixWorld(true);
    [left, right].forEach((target, i) => {
      setHand(i, target ? hips.worldToLocal(new THREE.Vector3(...target)) : restHand(i));
    });
    const lit = level > 0.02;
    for (const e of eyes) {
      e.on.visible = lit;
      e.eye.scale.y = Math.max(0.08, open);
      e.on.scale.set(0.9 * (0.75 + 0.25 * level), 1.1 * (0.75 + 0.25 * level), 0.24);
    }
    setGlow(eyeMat, 0.18 + 0.95 * level);
    setGlow(tipMat, 0.05 + 1.55 * (antenna ?? level));
    eyeLight.intensity = 0.6 * level * open * eyeCast; // it casts no shadow: dim it behind walls
    contact.position.y = 0.012 - at[1];
  }

  pose();
  const world = (object) => object.getWorldPosition(new THREE.Vector3());
  /** World positions after pose(), for cables and props. */
  const handAt = (i) => { root.updateMatrixWorld(true); return world(arms[i].hand); };
  const portAt = () => { root.updateMatrixWorld(true); return world(port); };
  const headAt = () => { root.updateMatrixWorld(true); return head.localToWorld(new THREE.Vector3(0, 0.4, 0)); };
  return { root, pose, handAt, portAt, headAt };
}
