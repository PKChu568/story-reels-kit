// Camera and shot helpers shared by stories.
import * as THREE from 'three';

/** Returns view(target, azimuth, height, distance, fov) which aims the camera and gives the focus distance. */
export const createView = (camera) => (target, azimuth, height, distance, fov = 30) => {
  camera.fov = fov;
  camera.updateProjectionMatrix();
  camera.position.set(target[0] + Math.sin(azimuth) * distance, target[1] + height, target[2] + Math.cos(azimuth) * distance);
  camera.lookAt(...target);
  return camera.position.distanceTo(new THREE.Vector3(...target));
};

/** The shot playing at time t, seconds into it (s) and progress through it (u, 0..1). */
export function shotAt(timing, t) {
  const shot = [...timing.shots].reverse().find((x) => t >= x.start - 0.001) ?? timing.shots[0];
  const s = t - shot.start;
  return { shot: shot.shot, s, u: Math.min(1, s / (shot.end - shot.start)) };
}

/** Turns "s seconds into shot N" into video time, for sound events. */
export const eventTime = (timing) => (shot, s) => Number((timing.shots.find((x) => x.shot === shot).start + s).toFixed(3));
