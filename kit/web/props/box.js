// The battery box: carried by its handle, shows its charge as glowing cells.
import * as THREE from 'three';
import { clay, glow, setGlow, mesh, rbox, contactShadow } from './materials.js';

export function createBatteryBox() {
  const box = new THREE.Group();
  mesh(rbox(0.56, 0.4, 0.34, 0.07), clay(0x3f8f86), { at: [0, 0.2, 0], parent: box });
  mesh(rbox(0.6, 0.09, 0.38, 0.04), clay(0x2c625f), { at: [0, 0.4, 0], parent: box });
  mesh(new THREE.TorusGeometry(0.15, 0.028, 10, 24, Math.PI), clay(0xead9bd), { at: [0, 0.43, 0], parent: box });
  mesh(rbox(0.4, 0.17, 0.03, 0.03), clay(0x14182c, { roughness: 0.4 }), { at: [0, 0.2, 0.17], parent: box, cast: false });
  const cells = [-1, 0, 1].map((i) => {
    const m = glow(0x4ff0ff, 1.3);
    mesh(rbox(0.09, 0.11, 0.02, 0.01), m, { at: [i * 0.115, 0.2, 0.19], parent: box, cast: false });
    return m;
  });
  const shadow = contactShadow(0.42);
  shadow.position.y = 0.008;
  box.add(shadow);
  return {
    root: box,
    set({ at = [0, 0, 0], yaw = 0, charge = 1 } = {}) {
      box.position.set(...at);
      box.rotation.set(0, yaw, 0);
      shadow.position.y = 0.008 - at[1];
      cells.forEach((m, i) => setGlow(m, charge * 3 >= i + 0.5 ? 1.3 : 0.08));
    },
  };
}
