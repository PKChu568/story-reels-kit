// Post chain: scene (MSAA + depth) -> depth of field -> bloom -> tone map -> grade.
// No pass keeps state between frames.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

const vertexShader = /* glsl */`
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

class SceneDofPass extends Pass {
  constructor(scene, camera, width, height) {
    super();
    this.scene = scene;
    this.camera = camera;
    this.needsSwap = true;
    this.target = new THREE.WebGLRenderTarget(width, height, {
      type: THREE.HalfFloatType, samples: 4,
      depthTexture: new THREE.DepthTexture(width, height, THREE.FloatType),
    });
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tColor: { value: this.target.texture }, tDepth: { value: this.target.depthTexture },
        texel: { value: new THREE.Vector2(1 / width, 1 / height) },
        near: { value: 0.1 }, far: { value: 100 }, focus: { value: 8 }, strength: { value: 14 },
      },
      vertexShader,
      fragmentShader: /* glsl */`
        uniform sampler2D tColor, tDepth;
        uniform vec2 texel;
        uniform float near, far, focus, strength;
        varying vec2 vUv;
        float depthAt(vec2 uv) {
          float d = texture2D(tDepth, uv).x;
          return (near * far) / (far - d * (far - near));
        }
        float coc(float z) { return clamp(abs(z - focus) / z - 0.06, 0.0, 1.0) * strength; }
        void main() {
          float z0 = depthAt(vUv);
          float r0 = coc(z0);
          vec3 sum = texture2D(tColor, vUv).rgb;
          float total = 1.0;
          for (int i = 1; i < 48; i++) {
            float r = sqrt(float(i) / 48.0) * strength;
            float a = float(i) * 2.39996323;
            vec2 uv = vUv + vec2(cos(a), sin(a)) * r * texel;
            float z = depthAt(uv);
            // a sample spreads here only if its own blur (or ours, if behind) reaches this far
            float reach = z > z0 ? min(coc(z), r0) : coc(z);
            float w = smoothstep(r - 1.0, r + 1.0, reach);
            sum += texture2D(tColor, uv).rgb * w;
            total += w;
          }
          gl_FragColor = vec4(sum / total, 1.0);
        }`,
    });
    this.quad = new FullScreenQuad(this.material);
  }

  render(renderer, writeBuffer) {
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(this.scene, this.camera);
    this.material.uniforms.near.value = this.camera.near;
    this.material.uniforms.far.value = this.camera.far;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.quad.render(renderer);
  }
}

const Grade = {
  uniforms: { tDiffuse: { value: null }, vignette: { value: 0.34 } },
  vertexShader,
  fragmentShader: /* glsl */`
    uniform sampler2D tDiffuse;
    uniform float vignette;
    varying vec2 vUv;
    float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
    void main() {
      vec3 c = texture2D(tDiffuse, vUv).rgb;
      float luma = dot(c, vec3(0.299, 0.587, 0.114));
      c = mix(vec3(luma), c, 1.08);
      vec2 d = (vUv - vec2(0.5, 0.52)) * vec2(1.15, 0.85);
      c *= 1.0 - vignette * smoothstep(0.25, 0.75, length(d));
      c += (hash(gl_FragCoord.xy) - 0.5) / 255.0; // fixed dither against banding in the night sky
      gl_FragColor = vec4(c, 1.0);
    }`,
};

export function createPipeline(renderer, scene, camera, width, height) {
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const composer = new EffectComposer(renderer);
  const dof = new SceneDofPass(scene, camera, width, height);
  const bloom = new UnrealBloomPass(new THREE.Vector2(width, height), 0.5, 0.55, 0.9);
  composer.addPass(dof);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());
  composer.addPass(new ShaderPass(Grade));
  return {
    render({ focus = 8, dof: strength = 12, bloom: glow = 0.5, exposure = 1 } = {}) {
      dof.material.uniforms.focus.value = focus;
      dof.material.uniforms.strength.value = strength;
      bloom.strength = glow;
      renderer.toneMappingExposure = exposure;
      composer.render(0);
    },
  };
}
