import * as THREE from 'three';
import { Reflector } from 'three/addons/objects/Reflector.js';
import type { GeneratorCtx } from './types';
import { named, p } from './types';

/**
 * Wall mirror: a glass sheet whose front is a true planar reflection
 * (three's Reflector renders the scene from the mirrored camera).
 *
 * Params: w, h (sheet size), t (glass thickness), tint (0..1, how much light
 * the silvering returns; real mirrors are ~0.9).
 * Frame: origin at the bottom-centre of the back face; the mirror faces +z.
 *
 * The reflection target is sized to the drawing buffer by the viewer
 * (see Viewer.resize), so the reflection is as sharp as the screen.
 */
/** Custom reflector shader: linear HDR-safe tint + 9-tap Gaussian softening to remove pixelation. */
const SmoothReflectorShader = {
  name: 'SmoothReflectorShader',
  uniforms: {
    color: { value: null },
    tDiffuse: { value: null },
    textureMatrix: { value: null },
    uTexelSize: { value: new THREE.Vector2(1 / 512, 1 / 512) },
    uBlurRadius: { value: 1.35 },
  },
  vertexShader: /* glsl */ `
    uniform mat4 textureMatrix;
    varying vec4 vUv;
    #include <common>
    #include <logdepthbuf_pars_vertex>
    void main() {
      vUv = textureMatrix * vec4( position, 1.0 );
      gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
      #include <logdepthbuf_vertex>
    }`,
  fragmentShader: /* glsl */ `
    uniform vec3 color;
    uniform sampler2D tDiffuse;
    uniform vec2 uTexelSize;
    uniform float uBlurRadius;
    varying vec4 vUv;
    #include <common>
    #include <logdepthbuf_pars_fragment>
    void main() {
      #include <logdepthbuf_fragment>
      vec2 uv = vUv.xy / vUv.w;
      vec2 step = uTexelSize * uBlurRadius;

      // 9-tap Gaussian kernel (center 4/16, cardinal 2/16, diagonal 1/16)
      vec3 sum = texture2D( tDiffuse, uv ).rgb * 0.25;
      sum += texture2D( tDiffuse, uv + vec2( step.x, 0.0 ) ).rgb * 0.125;
      sum += texture2D( tDiffuse, uv - vec2( step.x, 0.0 ) ).rgb * 0.125;
      sum += texture2D( tDiffuse, uv + vec2( 0.0, step.y ) ).rgb * 0.125;
      sum += texture2D( tDiffuse, uv - vec2( 0.0, step.y ) ).rgb * 0.125;
      sum += texture2D( tDiffuse, uv + vec2( step.x, step.y ) ).rgb * 0.0625;
      sum += texture2D( tDiffuse, uv + vec2( -step.x, step.y ) ).rgb * 0.0625;
      sum += texture2D( tDiffuse, uv + vec2( step.x, -step.y ) ).rgb * 0.0625;
      sum += texture2D( tDiffuse, uv + vec2( -step.x, -step.y ) ).rgb * 0.0625;

      gl_FragColor = vec4( sum * color, 1.0 );
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
};

export function mirror({ params, materials }: GeneratorCtx): THREE.Object3D {
  const w = p(params, 'w', 0.6);
  const h = p(params, 'h', 1.2);
  const t = p(params, 't', 0.005);
  const tint = p(params, 'tint', 0.9);

  const out = new THREE.Group();

  // Glass edge and back (only the edges are ever seen).
  const edgeMat = named(materials, 'mirrorEdge', { base: '#9fb5ad', rough: 0.15, clearcoat: 1, clearcoatRough: 0.05 });
  const slab = new THREE.Mesh(new THREE.BoxGeometry(w, h, t), edgeMat);
  slab.position.set(0, h / 2, t / 2);
  slab.castShadow = true;
  slab.receiveShadow = true;
  out.add(slab);

  // Reflecting face, slightly in front of the glass to avoid depth fighting.
  const c = Math.round(255 * tint);
  const face = new Reflector(new THREE.PlaneGeometry(w, h), {
    color: new THREE.Color(`rgb(${c},${c},${Math.min(255, c + 2)})`),
    textureWidth: 512,
    textureHeight: 512,
    clipBias: 0.0005,
    multisample: 2,
    shader: SmoothReflectorShader,
  });
  face.position.set(0, h / 2, t + 0.001);
  face.name = 'reflector';
  face.userData.mirrorDirty = true;
  // Skip the reflection pass for the room's reflection probe (a CubeCamera
  // would otherwise re-render the scene once per cube face per mirror),
  // orthographic plan views, override passes, and idle frames where neither
  // the camera nor the room lighting/animation changed.
  const reflect = face.onBeforeRender.bind(face);
  const lastCamWorld = new Float32Array(16);
  const lastCamProj = new Float32Array(16);
  let hasRendered = false;
  face.onBeforeRender = (renderer, scene, camera, ...rest) => {
    if (scene.overrideMaterial) return;
    if (scene.userData.renderingReflection) return;
    if (camera.parent instanceof THREE.CubeCamera) return;
    if ((camera as THREE.OrthographicCamera).isOrthographicCamera) return;

    const cw = camera.matrixWorld.elements;
    const cp = camera.projectionMatrix.elements;
    let moved = !hasRendered || !!face.userData.mirrorDirty;
    if (!moved) {
      for (let i = 0; i < 16; i++) {
        if (Math.abs(cw[i] - lastCamWorld[i]) > 1e-5 || Math.abs(cp[i] - lastCamProj[i]) > 1e-5) {
          moved = true;
          break;
        }
      }
    }
    if (!moved) return;

    lastCamWorld.set(cw);
    lastCamProj.set(cp);
    face.userData.mirrorDirty = false;
    hasRendered = true;
    scene.userData.renderingReflection = true;
    try {
      reflect(renderer, scene, camera, ...rest);
    } finally {
      scene.userData.renderingReflection = false;
    }
  };
  out.add(face);
  return out;
}
