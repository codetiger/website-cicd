import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

/** Bloom is wide and low-frequency: computed from a half-resolution copy it looks the same. */
const BLOOM_SCALE = 0.5;

/**
 * The view's post-processing, in three steps:
 *
 * 1. the scene into one HDR MSAA target,
 * 2. bloom from it, into a small texture of its own,
 * 3. one full-screen pass that adds the bloom, tone maps, dithers and writes the canvas.
 *
 * While the camera is still, the viewer draws jittered frames (`render(..., true)`):
 * each one is averaged into an RGBA16F history (a running mean, ping-ponged), and the
 * bloom and output read the mean instead of the scene target. A moving frame skips
 * all of that, so it costs what it did before.
 *
 * (EffectComposer + UnrealBloomPass instead blended the bloom back into the MSAA
 * target, a second full-resolution MSAA draw and resolve every frame, and the
 * composer kept a second full-size MSAA target that nothing drew into.)
 *
 * The HDR target is R11G11B10 float where the GPU can render to it: half the bytes
 * of RGBA16F per sample, which matters for the MSAA store and resolve; alpha is unused.
 */
export class PostPipeline {
  readonly target: THREE.WebGLRenderTarget;
  private bloom = new BloomPass(new THREE.Vector2(1, 1), 0.12, 0.35, 1.6);
  private output = new OutputPass();
  private size = new THREE.Vector2(1, 1);
  private pixelRatio = 1;
  /** The running mean of the still frames, and the buffer the next one is written to. */
  private history = [historyTarget(0), historyTarget(1)];
  private historyAt = 0;
  private accumulate = new FullScreenQuad(
    new THREE.ShaderMaterial({
      name: 'PostPipeline.accumulate',
      uniforms: { tFrame: { value: null }, tMean: { value: null }, weight: { value: 1 } },
      vertexShader: 'varying vec2 vUv;\nvoid main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: [
        'uniform sampler2D tFrame;',
        'uniform sampler2D tMean;',
        'uniform float weight;',
        'varying vec2 vUv;',
        'void main() {',
        '  vec3 frame = texture2D(tFrame, vUv).rgb;',
        // the first frame replaces whatever the buffer held (it may be uninitialised)
        '  gl_FragColor = vec4(weight >= 1.0 ? frame : mix(texture2D(tMean, vUv).rgb, frame, weight), 1.0);',
        '}',
      ].join('\n'),
      depthTest: false,
      depthWrite: false,
    }),
  );
  /** Frames in the running mean; 0 after a frame drawn without accumulating. */
  accumulated = 0;

  constructor(private renderer: THREE.WebGLRenderer, samples: number) {
    const small = renderer.extensions.has('EXT_color_buffer_float');
    this.target = new THREE.WebGLRenderTarget(1, 1, {
      type: small ? THREE.UnsignedInt101111Type : THREE.HalfFloatType,
      format: small ? THREE.RGBFormat : THREE.RGBAFormat,
      samples,
    });
    this.target.texture.name = 'PostPipeline.scene';

    this.output.renderToScreen = true;
    this.output.uniforms.tBloom = { value: null };
    const m = this.output.material;
    m.fragmentShader = replaceOnce(m.fragmentShader, 'uniform sampler2D tDiffuse;', 'uniform sampler2D tDiffuse;\nuniform sampler2D tBloom;');
    m.fragmentShader = replaceOnce(
      m.fragmentShader,
      'gl_FragColor = texture2D( tDiffuse, vUv );',
      'gl_FragColor = texture2D( tDiffuse, vUv );\n\t\t\tgl_FragColor.rgb += texture2D( tBloom, vUv ).rgb;',
    );
    // Dither after the sRGB encode: triangular noise of ±1 code value, fixed per pixel
    // (a still image stays still), hides the banding of dark gradients in 8 bits.
    const end = m.fragmentShader.lastIndexOf('}');
    m.fragmentShader =
      m.fragmentShader.slice(0, end) +
      '\tgl_FragColor.rgb += (ditherHash( gl_FragCoord.xy ) + ditherHash( gl_FragCoord.xy + 71.3 ) - 1.0) / 255.0;\n\t\t}' +
      m.fragmentShader.slice(end + 1);
    m.fragmentShader = replaceOnce(
      m.fragmentShader,
      'varying vec2 vUv;',
      'varying vec2 vUv;\n\t\tfloat ditherHash( vec2 p ) { return fract( 52.9829189 * fract( dot( p, vec2( 0.06711056, 0.00583715 ) ) ) ); }',
    );
  }

  get samples() {
    return this.target.samples;
  }

  /** CSS size and pixel ratio of the view. */
  setSize(width: number, height: number, pixelRatio = this.pixelRatio) {
    this.size.set(width, height);
    this.pixelRatio = pixelRatio;
    const w = Math.max(1, Math.round(width * pixelRatio));
    const h = Math.max(1, Math.round(height * pixelRatio));
    this.target.setSize(w, h);
    for (const t of this.history) t.setSize(w, h);
    this.accumulated = 0;
    this.bloom.setSize(Math.max(1, Math.round(w * BLOOM_SCALE)), Math.max(1, Math.round(h * BLOOM_SCALE)));
  }

  setPixelRatio(pixelRatio: number) {
    this.setSize(this.size.x, this.size.y, pixelRatio);
  }

  setSamples(samples: number) {
    if (this.target.samples === samples) return;
    this.target.samples = samples;
    this.target.dispose(); // reallocated on next use
  }

  /**
   * Draws a frame. With `accumulate` it is added to the running mean of the still
   * frames, which is what's shown; without, the mean starts over.
   */
  render(scene: THREE.Scene, camera: THREE.Camera, accumulate = false) {
    const r = this.renderer;
    r.setRenderTarget(this.target);
    r.render(scene, camera);
    let shown = this.target;
    if (accumulate) {
      const mean = this.history[this.historyAt];
      const next = this.history[1 - this.historyAt];
      const u = (this.accumulate.material as THREE.ShaderMaterial).uniforms;
      u.tFrame.value = this.target.texture;
      u.tMean.value = mean.texture;
      u.weight.value = 1 / (this.accumulated + 1);
      r.setRenderTarget(next);
      this.accumulate.render(r);
      this.historyAt = 1 - this.historyAt;
      this.accumulated++;
      shown = next;
    } else {
      this.accumulated = 0;
    }
    this.output.uniforms.tBloom.value = this.bloom.renderBloom(r, shown.texture);
    // renderToScreen: draws to the canvas; the write buffer is unused
    this.output.render(r, null as unknown as THREE.WebGLRenderTarget, shown, 0, false);
  }
}

/**
 * UnrealBloomPass up to the bloom texture: high pass, blurred mips, mips composited.
 * The final step of its own render(), the additive blend over the input, is left to
 * the output pass.
 */
class BloomPass extends UnrealBloomPass {
  private quad = new FullScreenQuad();
  private oldClearColor = new THREE.Color();

  renderBloom(renderer: THREE.WebGLRenderer, input: THREE.Texture): THREE.Texture {
    renderer.getClearColor(this.oldClearColor);
    const oldClearAlpha = renderer.getClearAlpha();
    const oldAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setClearColor(this.clearColor, 0);
    const pass = (material: THREE.Material, target: THREE.WebGLRenderTarget) => {
      this.quad.material = material;
      renderer.setRenderTarget(target);
      renderer.clear();
      this.quad.render(renderer);
    };

    const high = this.highPassUniforms as Record<string, THREE.IUniform>;
    high.tDiffuse.value = input;
    high.luminosityThreshold.value = this.threshold;
    pass(this.materialHighPassFilter, this.renderTargetBright);

    let src = this.renderTargetBright;
    for (let i = 0; i < this.nMips; i++) {
      const blur = this.separableBlurMaterials[i];
      blur.uniforms.colorTexture.value = src.texture;
      blur.uniforms.direction.value = BLUR_X;
      pass(blur, this.renderTargetsHorizontal[i]);
      blur.uniforms.colorTexture.value = this.renderTargetsHorizontal[i].texture;
      blur.uniforms.direction.value = BLUR_Y;
      pass(blur, this.renderTargetsVertical[i]);
      src = this.renderTargetsVertical[i];
    }

    const c = this.compositeMaterial.uniforms;
    c.bloomStrength.value = this.strength;
    c.bloomRadius.value = this.radius;
    c.bloomTintColors.value = this.bloomTintColors;
    pass(this.compositeMaterial, this.renderTargetsHorizontal[0]);

    renderer.setClearColor(this.oldClearColor, oldClearAlpha);
    renderer.autoClear = oldAutoClear;
    return this.renderTargetsHorizontal[0].texture;
  }

  override dispose() {
    super.dispose();
    this.quad.dispose();
  }
}

/** RGBA16F: R11G11B10 would round each step of the mean. Nearest: read 1:1 with the scene. */
function historyTarget(i: number) {
  const t = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: false,
  });
  t.texture.name = `PostPipeline.history${i}`;
  return t;
}

const BLUR_X = new THREE.Vector2(1, 0);
const BLUR_Y = new THREE.Vector2(0, 1);

function replaceOnce(src: string, from: string, to: string): string {
  const at = src.indexOf(from);
  if (at < 0 || src.indexOf(from, at + 1) >= 0) throw new Error(`[room] post-processing patch: expected one "${from}"`);
  return src.slice(0, at) + to + src.slice(at + from.length);
}
