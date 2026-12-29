// Shared stage: loads a story, owns the renderer, exposes a deterministic seek(t).
//
// A story's scene.js exports `create(context)` returning
//   { scene, camera, update(t) -> {focus, dof, bloom, exposure}, overlay?(ctx2d, t) }
// update() must set every animated value from t alone.
import * as THREE from 'three';
import { createPipeline } from './post.js';
import { createCaptions } from './captions.js';

const id = new URLSearchParams(location.search).get('story');
const load = async (name) => (await fetch(`/stories/${id}/${name}`)).json();
const [story, timing, narration] = await Promise.all(
  [load('story.json'), load('timing.json'), load('audio/narration.json')]);
const { width, height } = story;

const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(1);
renderer.setSize(width, height);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

// All drawing ends up on this 2D canvas so captions can be painted over the 3D frame.
const out = document.createElement('canvas');
out.width = width;
out.height = height;
const ctx = out.getContext('2d', { willReadFrequently: true });
document.body.appendChild(out);

const module = await import(`/stories/${id}/scene.js`);
const world = module.create({ story, timing, narration });
const captions = story.captions && await createCaptions({ story, timing, narration });
const pipeline = createPipeline(renderer, world.scene, world.camera, width, height);

window.seek = (t) => {
  const look = world.update(t);
  pipeline.render(look);
  ctx.drawImage(renderer.domElement, 0, 0);
  world.overlay?.(ctx, t);
  captions?.(ctx, t);
};
window.capture = (t) => {
  window.seek(t);
  return out.toDataURL('image/png');
};

const gl = renderer.getContext();
const info = gl.getExtension('WEBGL_debug_renderer_info');
window.gpuName = gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
window.storyEvents = world.events;
window.seek(0);
window.stageReady = true;
