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
 * 3. one full-screen pass that adds the bloom, tone maps and writes the canvas.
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

  render(scene: THREE.Scene, camera: THREE.Camera) {
    const r = this.renderer;
    r.setRenderTarget(this.target);
    r.render(scene, camera);
    this.output.uniforms.tBloom.value = this.bloom.renderBloom(r, this.target.texture);
    // renderToScreen: draws to the canvas; the write buffer is unused
    this.output.render(r, null as unknown as THREE.WebGLRenderTarget, this.target, 0, false);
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

const BLUR_X = new THREE.Vector2(1, 0);
const BLUR_Y = new THREE.Vector2(0, 1);

function replaceOnce(src: string, from: string, to: string): string {
  const at = src.indexOf(from);
  if (at < 0 || src.indexOf(from, at + 1) >= 0) throw new Error(`[room] post-processing patch: expected one "${from}"`);
  return src.slice(0, at) + to + src.slice(at + from.length);
}
