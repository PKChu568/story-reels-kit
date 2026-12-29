// Outdoor setting: sky, sun or moon, ground, trees, distant houses, lights, street lamp.
// The defaults make a snowy night. Pass other colours for day, sunset, meadow, desert and so on.
import * as THREE from 'three';
import { clay, glow, mesh, rbox, ball, tube, contactShadow } from './materials.js';
import { rng } from '../util.js';

export function createOutdoors({
  seed = 1,
  sky: skyColors = [[0.10, 0.15, 0.36], [0.024, 0.036, 0.12], [0.006, 0.008, 0.035]], // horizon, middle, top (0..1)
  stars: starCount = 420,
  ground: groundColor = 0xc4d3f4,
  drifts = [],          // mounds of ground: [x, z, width, height, depth]
  pines = [],           // placed trees: [x, z, size]
  treeLine = 26,        // trees along the horizon
  treeColor = 0x23504f,
  treeCaps = true,      // ground-coloured (snow) caps on the trees
  farHouses = 9,
  orb = { color: 0xdfe8ff, intensity: 1.15, at: [-9, 17, -34], size: 1.7 }, // the moon or sun you see
  hemisphere = [0x5670c8, 0x252348, 1.25], // light from sky, from ground, strength
  sunlight = [0x8fadff, 1.7],              // main shadow-casting light: colour, strength
} = {}) {
  const random = rng(seed);
  const group = new THREE.Group();
  const snow = clay(groundColor, { roughness: 0.96 });
  const [horizon, middle, top] = skyColors.map((c) => `vec3(${c.map((x) => x.toFixed(4)).join(', ')})`);

  const sky = new THREE.Mesh(new THREE.SphereGeometry(60, 48, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    vertexShader: 'varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
    fragmentShader: /* glsl */`
      varying vec3 vDir;
      void main() {
        float h = max(vDir.y, 0.0);
        vec3 c = mix(${horizon}, ${middle}, smoothstep(0.0, 0.3, h));
        c = mix(c, ${top}, smoothstep(0.3, 0.9, h));
        gl_FragColor = vec4(c, 1.0);
      }`,
  }));
  group.add(sky);

  const starPos = [];
  for (let i = 0; i < starCount; i++) {
    const a = random() * Math.PI * 2, e = 0.06 + random() * 1.2;
    starPos.push(55 * Math.cos(e) * Math.sin(a), 55 * Math.sin(e), 55 * Math.cos(e) * Math.cos(a));
  }
  const stars = new THREE.BufferGeometry();
  stars.setAttribute('position', new THREE.Float32BufferAttribute(starPos, 3));
  group.add(new THREE.Points(stars, new THREE.PointsMaterial({ color: 0x9fb4ff, size: 2.4, sizeAttenuation: false })));

  // ground with gentle drifts, flat where the action is
  const ground = new THREE.PlaneGeometry(90, 90, 300, 300);
  ground.rotateX(-Math.PI / 2);
  const p = ground.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), z = p.getZ(i);
    const away = THREE.MathUtils.smoothstep(Math.abs(z - 1.2), 1.6, 5);
    p.setY(i, (Math.sin(x * 0.9 + z * 0.4) * Math.cos(z * 0.7 - x * 0.3) * 0.16 + 0.12) * away
      + Math.sin(x * 4.1) * Math.sin(z * 3.7) * 0.006 - 0.01);
  }
  ground.computeVertexNormals();
  mesh(ground, snow, { parent: group, cast: false });

  const drift = (x, z, sx, sy, sz) => mesh(ball(1), snow, { at: [x, -sy * 0.45, z], scale: [sx, sy, sz], parent: group });
  for (const d of drifts) drift(...d);

  const pine = (x, z, s) => {
    const tree = new THREE.Group();
    tree.position.set(x, 0, z);
    tree.scale.setScalar(s);
    mesh(tube(0.1, 0.13, 0.5), clay(0x5b4033), { at: [0, 0.25, 0], parent: tree });
    const green = clay(treeColor);
    [[0.78, 0.9, 0.85], [0.62, 0.8, 1.35], [0.44, 0.7, 1.82]].forEach(([r, h, y]) => {
      mesh(new THREE.ConeGeometry(r, h, 24), green, { at: [0, y, 0], parent: tree });
      if (treeCaps) mesh(new THREE.ConeGeometry(r * 0.55, h * 0.5, 24), snow, { at: [0, y + h * 0.27, 0], parent: tree });
    });
    group.add(tree);
  };
  for (const at of pines) pine(...at);
  for (let i = 0; i < treeLine; i++) pine(-20 + i * 1.6 + random(), -9 - random() * 5, 1 + random() * 1.1);

  // far houses with a few lit windows
  const lit = glow(0xffa64d, 1.7);
  for (let i = 0; i < farHouses; i++) {
    const h = new THREE.Group();
    h.position.set(-16 + i * 4 + random() * 1.5, 0, -12 - random() * 4);
    const w = 1.6 + random(), ht = 1.3 + random() * 0.9;
    mesh(rbox(w, ht, 1.4, 0.12), clay(0x39406b), { at: [0, ht / 2, 0], parent: h });
    mesh(new THREE.ConeGeometry(w * 0.82, 0.9, 4), snow, { at: [0, ht + 0.42, 0], rot: [0, Math.PI / 4, 0], parent: h });
    if (random() < 0.7) mesh(rbox(0.3, 0.36, 0.05, 0.02), lit, { at: [(random() - 0.5) * (w - 0.6), ht * 0.5, 0.72], parent: h, cast: false });
    group.add(h);
  }

  const disc = mesh(ball(orb.size), glow(orb.color, orb.intensity), { at: orb.at, parent: group, cast: false, receive: false });

  const hemi = new THREE.HemisphereLight(...hemisphere);
  const moon = new THREE.DirectionalLight(...sunlight);
  moon.position.set(-6, 8, 6);
  moon.target.position.set(-2, 0, 0);
  moon.castShadow = true;
  moon.shadow.mapSize.set(4096, 4096);
  moon.shadow.radius = 5;
  moon.shadow.bias = -0.0004;
  moon.shadow.normalBias = 0.02;
  Object.assign(moon.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 30 });
  group.add(hemi, moon, moon.target);
  return { root: group, hemi, moon, disc };
}

/** Warm street lamp: the only warmth on the street before the window wakes. */
export function createLamp() {
  const lamp = new THREE.Group();
  const iron = clay(0x252a48);
  mesh(tube(0.045, 0.06, 2.5), iron, { at: [0, 1.25, 0], parent: lamp });
  mesh(rbox(0.3, 0.36, 0.3, 0.06), glow(0xffb45e, 2.2), { at: [0, 2.68, 0], parent: lamp, cast: false });
  mesh(new THREE.ConeGeometry(0.3, 0.2, 4), iron, { at: [0, 2.96, 0], rot: [0, Math.PI / 4, 0], parent: lamp });
  mesh(ball(0.15), clay(0xdfe8ff), { at: [0, 3.05, 0], scale: [1.2, 0.45, 1.2], parent: lamp });
  const light = new THREE.PointLight(0xff9a3c, 4.5, 7, 2);
  light.position.set(0, 2.6, 0.2);
  lamp.add(light);
  const shadow = contactShadow(0.3);
  shadow.position.y = 0.01;
  lamp.add(shadow);
  return { root: lamp, light };
}
