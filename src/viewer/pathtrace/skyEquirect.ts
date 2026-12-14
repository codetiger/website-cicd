import * as THREE from 'three';
import type { Sky } from 'three/addons/objects/Sky.js';
import { replaceOnce } from '../shaderUtils';

/**
 * Renders the viewer's sky dome (three's Sky, a WebGL shader) into an
 * equirectangular float texture the path tracer can light the room with.
 *
 * The Sky shader is reused as is (with the viewer's interior exposure patch)
 * but drawn on a full-screen quad: each pixel's view direction comes from its
 * equirect uv instead of the dome's world position. The pixels are read back to
 * the CPU, so the result is a plain DataTexture that any renderer can upload.
 */
export class SkyEquirect {
  readonly texture: THREE.DataTexture;
  private target: THREE.WebGLRenderTarget;
  private quadScene = new THREE.Scene();
  private quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private geometry: THREE.PlaneGeometry;
  private material: THREE.ShaderMaterial;
  private pixels: Float32Array;

  constructor(
    private renderer: THREE.WebGLRenderer,
    sky: Sky,
    private width = 512,
    private height = 256,
  ) {
    const src = sky.material;
    const vs = replaceOnce(
      src.vertexShader,
      'gl_Position.z = gl_Position.w; // set z to camera.far',
      'gl_Position = vec4( position.xy, 0.0, 1.0 ); vEqUv = uv;',
      'SkyEquirect vertex shader',
    );
    const fs = replaceOnce(
      src.fragmentShader,
      'vec3 direction = normalize( vWorldPosition - cameraPosition );',
      // three's equirect convention: u = atan(z, x) / 2pi + 0.5, v = asin(y) / pi + 0.5
      `float eqPhi = ( vEqUv.x - 0.5 ) * 2.0 * pi;
      float eqTheta = ( vEqUv.y - 0.5 ) * pi;
      vec3 direction = vec3( cos( eqTheta ) * cos( eqPhi ), sin( eqTheta ), cos( eqTheta ) * sin( eqPhi ) );`,
      'SkyEquirect fragment shader',
    );
    this.material = new THREE.ShaderMaterial({
      name: 'SkyEquirect',
      uniforms: src.uniforms, // shared: follows the viewer's sun position
      vertexShader: `varying vec2 vEqUv;\n${vs}`,
      fragmentShader: `varying vec2 vEqUv;\n${fs}`,
      depthTest: false,
      depthWrite: false,
    });
    this.geometry = new THREE.PlaneGeometry(2, 2);
    const quad = new THREE.Mesh(this.geometry, this.material);
    quad.frustumCulled = false;
    this.quadScene.add(quad);

    this.target = new THREE.WebGLRenderTarget(width, height, { type: THREE.FloatType, depthBuffer: false });
    this.pixels = new Float32Array(width * height * 4);
    this.texture = new THREE.DataTexture(this.pixels, width, height, THREE.RGBAFormat, THREE.FloatType);
    this.texture.mapping = THREE.EquirectangularReflectionMapping;
    this.texture.colorSpace = THREE.LinearSRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
  }

  /**
   * Redraws the texture: the sky when it is up (`daylight`), otherwise the
   * flat background colour the viewer shows at night.
   */
  update(skyVisible: boolean, background: THREE.Color) {
    const px = this.pixels;
    if (skyVisible) {
      const r = this.renderer;
      const prevTarget = r.getRenderTarget();
      r.setRenderTarget(this.target);
      r.render(this.quadScene, this.quadCamera);
      r.readRenderTargetPixels(this.target, 0, 0, this.width, this.height, px);
      r.setRenderTarget(prevTarget);
    } else {
      for (let i = 0; i < px.length; i += 4) {
        px[i] = background.r;
        px[i + 1] = background.g;
        px[i + 2] = background.b;
        px[i + 3] = 1;
      }
    }
    // a new version: the path tracer hashes textures by uuid and version
    this.texture.needsUpdate = true;
  }

  dispose() {
    this.target.dispose();
    this.geometry.dispose();
    this.material.dispose();
    this.texture.dispose();
  }
}
