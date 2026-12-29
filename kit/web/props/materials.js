// Matte "clay" materials and a few shape helpers shared by all props.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export const clay = (color, extra = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness: 0.86, metalness: 0, ...extra });

/** Unlit colour pushed above 1.0 so the bloom pass picks it up. */
export const glow = (color, intensity = 3) => {
  const m = new THREE.MeshBasicMaterial({ color });
  m.userData.base = new THREE.Color(color);
  m.color.multiplyScalar(intensity);
  return m;
};
export const setGlow = (material, intensity) =>
  material.color.copy(material.userData.base).multiplyScalar(intensity);

export function mesh(geometry, material, { at, rot, scale, cast = true, receive = true, parent } = {}) {
  const m = new THREE.Mesh(geometry, material);
  if (at) m.position.set(...at);
  if (rot) m.rotation.set(...rot);
  if (scale) m.scale.set(...scale);
  m.castShadow = cast;
  m.receiveShadow = receive;
  parent?.add(m);
  return m;
}

export const rbox = (w, h, d, r = 0.08) =>
  new RoundedBoxGeometry(w, h, d, 4, Math.min(r, w / 2.01, h / 2.01, d / 2.01));
export const ball = (r, w = 32, h = 20) => new THREE.SphereGeometry(r, w, h);
export const tube = (rt, rb, h, seg = 24) => new THREE.CylinderGeometry(rt, rb, h, seg);
export const capsule = (r, len) => new THREE.CapsuleGeometry(r, len, 8, 20);

/** Soft round dark patch that grounds an object on the snow. */
export function contactShadow(radius, opacity = 0.45) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(64, 64, 8, 64, 64, 64);
  grad.addColorStop(0, `rgba(8,12,40,${opacity})`);
  grad.addColorStop(1, 'rgba(8,12,40,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(radius * 2, radius * 2),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  return m;
}
