// Small reusable props: cables, patches of light on the ground, a sled, sleeping "z"s.
import * as THREE from 'three';
import { clay, mesh, rbox, tube, contactShadow } from './materials.js';

/** A cord through the given points; set() rebuilds it from scratch, so no state carries over. */
export function createCable({ color, radius = 0.022 }) {
  const root = mesh(new THREE.BufferGeometry(), clay(color), {});
  root.frustumCulled = false;
  const cable = {
    root,
    curve: null,
    set(points) {
      cable.curve = new THREE.CatmullRomCurve3(points.map((p) => p.clone()));
      root.geometry.dispose();
      root.geometry = new THREE.TubeGeometry(cable.curve, 40, radius, 8);
      root.visible = true;
      if (!root.parent) throw new Error('add cable.root to the scene');
      return cable.curve;
    },
    hide() { root.visible = false; },
  };
  return cable;
}

/** Soft-edged warm light lying on the snow, fanning out from a door or window (+z). */
export function createGroundGlow({ x, near, far, nearWidth, farWidth, skew = 0, color = 0xffa21c }) {
  const size = 256, c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  const span = Math.max(nearWidth, farWidth) + Math.abs(skew) * 2 + 0.9, length = far - near + 0.4;
  const px = (wx) => (wx / span + 0.5) * size, py = (z) => ((z - near + 0.2) / length) * size;
  g.filter = 'blur(16px)';
  const grad = g.createLinearGradient(0, py(near), 0, py(far));
  grad.addColorStop(0, '#fff');
  grad.addColorStop(0.45, '#bbb');
  grad.addColorStop(1, '#000');
  g.fillStyle = grad;
  g.beginPath();
  g.moveTo(px(-nearWidth / 2), py(near));
  g.lineTo(px(nearWidth / 2), py(near));
  g.lineTo(px(skew + farWidth / 2), py(far - 0.15));
  g.lineTo(px(skew - farWidth / 2), py(far - 0.15));
  g.fill();
  const flat = document.createElement('canvas'); // grey on black, as an alpha map needs
  flat.width = flat.height = size;
  const f = flat.getContext('2d');
  f.fillStyle = '#000';
  f.fillRect(0, 0, size, size);
  f.drawImage(c, 0, 0);
  const alphaMap = new THREE.CanvasTexture(flat);
  const uniforms = { map: { value: alphaMap }, strength: { value: 0 }, tint: { value: new THREE.Color(color) } };
  const layer = (fragment, src, dst) => new THREE.ShaderMaterial({
    uniforms, transparent: true, depthWrite: false,
    blending: THREE.CustomBlending, blendSrc: src, blendDst: dst,
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
    fragmentShader: `uniform sampler2D map; uniform float strength; uniform vec3 tint; varying vec2 vUv;
      void main(){ float a = clamp(texture2D(map, vUv).g * strength, 0.0, 1.0); ${fragment} }`,
  });
  const geometry = new THREE.PlaneGeometry(span, length);
  const root = new THREE.Group();
  root.add(new THREE.Mesh(geometry, layer('gl_FragColor = vec4(mix(vec3(1.0), vec3(1.0, 0.62, 0.22), min(1.0, a * 1.5)), 1.0);',
    THREE.ZeroFactor, THREE.SrcColorFactor)));
  root.add(new THREE.Mesh(geometry, layer('gl_FragColor = vec4(tint * a * 0.6, 1.0);', THREE.OneFactor, THREE.OneFactor)));
  root.children.forEach((m, i) => { m.rotation.x = -Math.PI / 2; m.renderOrder = i + 1; });
  root.position.set(x, 0.018, near - 0.2 + length / 2);
  return { root, set(opacity) { uniforms.strength.value = opacity; root.visible = opacity > 0.001; } };
}

/** Soft additive light in a vertical plane: a glow painted by `draw` on a square canvas. */
export function createHalo({ width, height, at, color, draw }) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, 256, 256);
  draw(g);
  const material = new THREE.MeshBasicMaterial({
    color, alphaMap: new THREE.CanvasTexture(c), transparent: true, opacity: 0,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  material.userData.base = new THREE.Color(color);
  const root = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
  root.position.set(...at);
  return {
    root,
    set(opacity, boost = 1) {
      material.opacity = opacity;
      material.color.copy(material.userData.base).multiplyScalar(boost);
      root.visible = opacity > 0.001;
    },
  };
}

/** Little wooden sled; local +z is the front. */
export function createSled() {
  const root = new THREE.Group();
  const wood = clay(0x9a5f45), runner = clay(0xc2412f);
  for (let i = -1; i <= 1; i++) mesh(rbox(0.19, 0.05, 1.05, 0.02), wood, { at: [i * 0.21, 0.12, 0], parent: root });
  for (const s of [-1, 1]) {
    mesh(rbox(0.06, 0.06, 1.15, 0.03), runner, { at: [s * 0.3, 0.03, 0], parent: root });
    mesh(new THREE.TorusGeometry(0.09, 0.03, 8, 20, Math.PI), runner,
      { at: [s * 0.3, 0.11, 0.57], rot: [0, -Math.PI / 2, -Math.PI / 2], parent: root });
    for (const z of [-0.35, 0.35]) mesh(tube(0.025, 0.025, 0.09), runner, { at: [s * 0.3, 0.07, z], parent: root });
  }
  const shadow = contactShadow(0.65);
  shadow.position.y = 0.01;
  root.add(shadow);
  return {
    root,
    set(at, yaw = 0) {
      root.position.set(...at);
      root.rotation.y = yaw;
    },
  };
}

/** Three "z"s drifting up from a sleeper at `at`; position and fade depend only on t. */
export function createZs({ at: [ax, ay, az] = [0, 1.6, 0] } = {}) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  g.strokeStyle = '#cfdcff';
  g.lineWidth = 17;
  g.lineJoin = g.lineCap = 'round';
  g.beginPath();
  g.moveTo(32, 32); g.lineTo(96, 32); g.lineTo(32, 96); g.lineTo(96, 96);
  g.stroke();
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  const root = new THREE.Group();
  const zs = [0, 1, 2].map(() => {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false }));
    root.add(sprite);
    return sprite;
  });
  return {
    root,
    set(t, strength) {
      root.visible = strength > 0;
      zs.forEach((z, i) => {
        const k = (t * 0.42 + i / 3) % 1;
        z.position.set(ax + 0.2 * k + 0.05 * Math.sin(k * 9), ay + 0.48 * k, az);
        z.scale.setScalar(0.09 + 0.12 * k);
        z.material.opacity = strength * Math.sin(Math.PI * k);
      });
    },
  };
}
