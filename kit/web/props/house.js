// A toy house front. Origin: centre of the front wall at ground level; front faces +z.
import * as THREE from 'three';
import { clay, mesh, rbox, ball, tube } from './materials.js';

// Where the door and window sit on the wall (x = sideways from the centre, y = height).
export const DEFAULT_DOOR = { x: -0.9, w: 1.1, h: 2.0 };
export const DEFAULT_WINDOW = { x: 0.85, y: 1.5, w: 1.4, h: 1.4 };

function archPath(path, x, y, w, h) {
  const r = w / 2;
  path.moveTo(x - r, y);
  path.lineTo(x + r, y);
  path.lineTo(x + r, y + h - r);
  path.absarc(x, y + h - r, r, 0, Math.PI, false);
  path.lineTo(x - r, y);
  return path;
}

export function createHouse({
  wall = 0x9c8f86, roof = 0x4a5060, door = 0x56606e, frame = 0xe8e2d4, bars = true, socket: withSocket = false,
  doorAt: DOOR = DEFAULT_DOOR, windowAt: WINDOW = DEFAULT_WINDOW,
} = {}) {
  const house = new THREE.Group();
  const wallMat = clay(wall), roofMat = clay(roof), doorMat = clay(door), frameMat = clay(frame);
  const snow = clay(0xdfe8ff, { roughness: 0.95 });
  const brass = clay(0xd8a24a, { roughness: 0.4, metalness: 0.4 });
  const W = 3.8, H = 3.0, sill = WINDOW.y - WINDOW.h / 2;

  // front wall with real openings, so the inside can be seen and light can get out
  const shape = new THREE.Shape();
  shape.moveTo(-W / 2, 0);
  shape.lineTo(W / 2, 0);
  shape.lineTo(W / 2, H);
  shape.lineTo(0, H + 1.25);
  shape.lineTo(-W / 2, H);
  shape.lineTo(-W / 2, 0);
  shape.holes.push(archPath(new THREE.Path(), WINDOW.x, sill, WINDOW.w, WINDOW.h));
  shape.holes.push(archPath(new THREE.Path(), DOOR.x, 0.1, DOOR.w - 0.04, DOOR.h - 0.11));
  mesh(new THREE.ExtrudeGeometry(shape, {
    depth: 0.18, bevelEnabled: true, bevelSize: 0.04, bevelThickness: 0.04, bevelSegments: 3, curveSegments: 32,
  }), wallMat, { at: [0, 0, -0.22], parent: house });

  // roof slabs with rounded snow on top
  const slope = Math.atan2(1.25, W / 2), len = Math.hypot(1.25, W / 2) + 0.32;
  for (const s of [-1, 1]) {
    const g = new THREE.Group();
    g.position.set(s * (W / 4 + 0.07), H + 0.64, -0.55);
    g.rotation.z = -s * slope;
    mesh(rbox(len, 0.17, 1.45, 0.06), roofMat, { parent: g });
    mesh(rbox(len * 0.99, 0.19, 1.5, 0.095), snow, { at: [0, 0.15, 0], parent: g });
    for (let i = 0; i < 6; i++) {
      mesh(ball(0.085 + (i % 3) * 0.018), snow, { at: [-len / 2 + 0.2 + i * len / 6.2, 0.085, 0.71], scale: [1.3, 0.9, 0.8], parent: g });
    }
    house.add(g);
  }
  mesh(rbox(0.42, 0.95, 0.42, 0.06), roofMat, { at: [1.1, H + 1.1, -0.75], parent: house });
  mesh(rbox(0.52, 0.16, 0.52, 0.07), snow, { at: [1.1, H + 1.62, -0.75], parent: house });

  // body behind the facade: side walls, back and ceiling make a room
  for (const x of [-W / 2 + 0.08, W / 2 - 0.08]) mesh(rbox(0.16, H, 1.7, 0.04), wallMat, { at: [x, H / 2, -1.05], parent: house });
  mesh(rbox(W, H, 0.12, 0.04), clay(0x4a3f66), { at: [0, H / 2, -1.9], parent: house });
  mesh(rbox(W, 0.12, 1.8, 0.04), wallMat, { at: [0, H, -1.05], parent: house });
  // plinth in two pieces, leaving the doorway clear
  for (const [a, b] of [[-W / 2 - 0.07, DOOR.x - DOOR.w / 2 - 0.03], [DOOR.x + DOOR.w / 2 + 0.03, W / 2 + 0.07]]) {
    mesh(rbox(b - a, 0.2, 0.34, 0.08), clay(0x6b6488), { at: [(a + b) / 2, 0.06, -0.08], parent: house });
  }

  // door on top of the wall, hinged on its left edge so it can swing inwards
  const hinge = new THREE.Group();
  hinge.position.set(DOOR.x - DOOR.w / 2, 0, 0.04);
  house.add(hinge);
  const leaf = new THREE.Group();
  leaf.position.set(-hinge.position.x, 0, -hinge.position.z);
  hinge.add(leaf);
  const doorShape = archPath(new THREE.Shape(), DOOR.x, 0, DOOR.w, DOOR.h);
  mesh(new THREE.ExtrudeGeometry(doorShape, {
    depth: 0.06, bevelEnabled: true, bevelSize: 0.025, bevelThickness: 0.025, bevelSegments: 3, curveSegments: 32,
  }), doorMat, { at: [0, 0.02, 0.01], parent: leaf });
  for (const dx of [-0.19, 0.19]) mesh(rbox(0.25, 0.55, 0.05, 0.02), doorMat, { at: [DOOR.x + dx, 0.5, 0.1], parent: leaf });
  mesh(rbox(0.66, 0.5, 0.05, 0.02), doorMat, { at: [DOOR.x, 1.22, 0.1], parent: leaf });
  mesh(ball(0.065), brass, { at: [DOOR.x + 0.4, 0.95, 0.15], parent: leaf });
  house.userData.door = hinge;

  const archTrim = (x, y, w, h, t) => {
    const s = archPath(new THREE.Shape(), x, y - t, w + 2 * t, h + 2 * t);
    s.holes.push(archPath(new THREE.Path(), x, y, w, h));
    return new THREE.ExtrudeGeometry(s, {
      depth: 0.09, bevelEnabled: true, bevelSize: 0.022, bevelThickness: 0.022, bevelSegments: 2, curveSegments: 32,
    });
  };
  mesh(archTrim(DOOR.x, 0.02, DOOR.w + 0.04, DOOR.h + 0.02, 0.11), frameMat, { at: [0, 0, 0], parent: house });
  mesh(archTrim(WINDOW.x, sill, WINDOW.w - 0.04, WINDOW.h - 0.02, 0.12), frameMat, { at: [0, 0, -0.01], parent: house });
  // glazing bars sit high and to the sides so they do not hide a face behind them
  if (bars) {
    mesh(rbox(WINDOW.w * 0.68, 0.05, 0.05, 0.02), frameMat, { at: [WINDOW.x, sill + WINDOW.h - 0.2, -0.06], parent: house });
    mesh(rbox(0.05, 0.2, 0.05, 0.02), frameMat, { at: [WINDOW.x, sill + WINDOW.h - 0.1, -0.06], parent: house });
  }
  mesh(rbox(WINDOW.w + 0.42, 0.13, 0.36, 0.05), frameMat, { at: [WINDOW.x, sill - 0.07, 0.07], parent: house });
  mesh(rbox(WINDOW.w + 0.38, 0.1, 0.33, 0.05), snow, { at: [WINDOW.x, sill + 0.025, 0.09], parent: house });

  // little porch hood over the door
  mesh(rbox(1.6, 0.13, 0.55, 0.05), roofMat, { at: [DOOR.x, DOOR.h + 0.36, 0.2], rot: [0.2, 0, 0], parent: house });
  mesh(rbox(1.56, 0.13, 0.52, 0.065), snow, { at: [DOOR.x, DOOR.h + 0.47, 0.2], rot: [0.2, 0, 0], parent: house });
  // step, and optionally a power socket beside the door
  mesh(rbox(1.45, 0.12, 0.5, 0.05), clay(0x8d86a8), { at: [DOOR.x, 0.02, 0.22], parent: house });
  if (withSocket) {
    const socket = new THREE.Vector3(DOOR.x + 0.86, 0.55, 0.07);
    mesh(rbox(0.19, 0.19, 0.07, 0.03), frameMat, { at: socket.toArray(), parent: house });
    for (const dx of [-0.035, 0.035]) mesh(ball(0.017), clay(0x20222f), { at: [socket.x + dx, socket.y, socket.z + 0.04], parent: house });
  }
  return house;
}
