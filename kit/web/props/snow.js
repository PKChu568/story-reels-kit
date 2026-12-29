// Falling snow. Every flake's position is a pure function of (seed, t).
import * as THREE from 'three';
import { rng } from '../util.js';

export function createSnow({ seed = 1, count = 1500, min = [-7, -0.1, -5], max = [5, 7, 7], size = 0.035 } = {}) {
  const random = rng(seed);
  const span = max.map((v, i) => v - min[i]);
  const base = [], extra = [];
  for (let i = 0; i < count; i++) {
    base.push(min[0] + random() * span[0], random() * span[1], min[2] + random() * span[2]);
    // fall speed, sway phase, sway rate, relative size
    extra.push(0.28 + random() * 0.35, random() * 6.283, 0.6 + random() * 1.1, 0.45 + random() * random() * 1.1);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(base, 3));
  geometry.setAttribute('extra', new THREE.Float32BufferAttribute(extra, 4));
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: {
      t: { value: 0 }, floor: { value: min[1] }, height: { value: span[1] },
      scale: { value: size }, viewport: { value: 1920 },
    },
    vertexShader: /* glsl */`
      attribute vec4 extra;
      uniform float t, floor, height, scale, viewport;
      varying float vAlpha;
      void main() {
        vec3 p = position;
        p.y = floor + mod(position.y - t * extra.x, height);
        p.x += sin(t * extra.z + extra.y) * 0.13 + t * 0.03;
        p.z += cos(t * extra.z * 0.8 + extra.y) * 0.09;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        float px = scale * extra.w * projectionMatrix[1][1] * viewport * 0.5 / -mv.z;
        gl_PointSize = min(px, 34.0);
        vAlpha = 0.85 * smoothstep(1.2, 3.0, -mv.z); // no giant blobs on the lens
      }`,
    fragmentShader: /* glsl */`
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        float a = (1.0 - smoothstep(0.35, 1.0, d)) * vAlpha;
        if (a < 0.01) discard;
        gl_FragColor = vec4(vec3(0.78, 0.85, 1.0), a);
      }`,
  });
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  return { root: points, update: (t) => { material.uniforms.t.value = t; } };
}
