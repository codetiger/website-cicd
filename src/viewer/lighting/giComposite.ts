import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { MAX_GI_GROUPS } from './volumeGi';
import type { RoomShaderUniforms } from './roomShaders';

const COMPOSITE_VERT = /* glsl */ `
void main() {
  gl_Position = vec4( position.xy * 2.0, 0.0, 1.0 );
}
`;

const COMPOSITE_FRAG = /* glsl */ `
precision highp float;
precision mediump sampler2DArray;
uniform mediump sampler2DArray uGiAtlas;
uniform float uRoomGiSkyWeight;
uniform float uRoomGiWeights[ ${MAX_GI_GROUPS} ];
uniform float uRoomGiGroupCount;
uniform vec4 uRoomGiSunLayer;
uniform vec4 uRoomGiSunWeight;
uniform vec3 uRoomGiSunColor;
uniform float uRoomGiIntensity;
out vec4 outColor;

void main() {
  ivec2 t = ivec2( gl_FragCoord.xy );
  vec3 gi = texelFetch( uGiAtlas, ivec3( t, 0 ), 0 ).rgb * uRoomGiSkyWeight;
  int groups = int( uRoomGiGroupCount + 0.5 );
  for ( int g = 0; g < ${MAX_GI_GROUPS}; g++ ) {
    if ( g >= groups ) break;
    if ( uRoomGiWeights[ g ] > 0.0 ) {
      gi += texelFetch( uGiAtlas, ivec3( t, 1 + g ), 0 ).rgb * uRoomGiWeights[ g ];
    }
  }
  if ( uRoomGiSunLayer.x >= 0.0 ) {
    vec3 sun = texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.x + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.x
      + texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.y + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.y
      + texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.z + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.z
      + texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.w + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.w;
    gi += sun * uRoomGiSunColor;
  }
  outColor = vec4( gi * uRoomGiIntensity, 1.0 );
}
`;

/**
 * Composites the active layers of the bounced-light atlas (sky + enabled light groups +
 * 4 sun-grid layers) into a single 2D RGBA16F texture whenever lighting weights change.
 * The room fragment shader then does 1 texture2D lookup per pixel instead of up to 10
 * sampler2DArray lookups.
 */
export class GiAtlasCompositor {
  private target: THREE.WebGLRenderTarget;
  private material: THREE.ShaderMaterial;
  private quad: FullScreenQuad;

  constructor(size: number, uniforms: RoomShaderUniforms) {
    this.target = new THREE.WebGLRenderTarget(size, size, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.target.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.target.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.target.texture.colorSpace = THREE.NoColorSpace;
    this.target.texture.name = 'GiAtlasCompositor.result';

    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        uGiAtlas: { value: null },
        uRoomGiSkyWeight: uniforms.uRoomGiSkyWeight,
        uRoomGiWeights: uniforms.uRoomGiWeights,
        uRoomGiGroupCount: uniforms.uRoomGiGroupCount,
        uRoomGiSunLayer: uniforms.uRoomGiSunLayer,
        uRoomGiSunWeight: uniforms.uRoomGiSunWeight,
        uRoomGiSunColor: uniforms.uRoomGiSunColor,
        uRoomGiIntensity: uniforms.uRoomGiIntensity,
      },
      vertexShader: COMPOSITE_VERT,
      fragmentShader: COMPOSITE_FRAG,
      depthTest: false,
      depthWrite: false,
    });
    this.quad = new FullScreenQuad(this.material);
  }

  get texture(): THREE.Texture {
    return this.target.texture;
  }

  render(renderer: THREE.WebGLRenderer, atlas: THREE.DataArrayTexture) {
    this.material.uniforms.uGiAtlas.value = atlas;
    const prev = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    this.quad.render(renderer);
    renderer.setRenderTarget(prev);
  }

  dispose() {
    this.target.dispose();
    this.material.dispose();
    this.quad.dispose();
  }
}

const GI_L0_SH = 0.886227;

/**
 * Composites the active L0 blocks (light groups + 4 sun-grid layers) of the 3D GI volume
 * into a single block (block 4) alongside the 4 sky L1 blocks (blocks 0..3).
 * Cuts per-pixel 3D trilinear texture fetches on curved/moving/character surfaces from
 * up to 13 down to 5 (daytime) or 1 (night), and reduces 3D texture VRAM ~8x.
 */
export class GiVolumeCompositor {
  readonly texture: THREE.Data3DTexture;
  private outData: Uint16Array;
  private voxelCount: number;
  private l0Slices: number;
  /** Decoded RGB float32 for blocks 4..(blocks-1), packed as [slice][voxel * 3]. */
  private l0Rgb: Float32Array;
  /** Reusable RGB scratch buffer for the composited L0 block. */
  private sumRgb: Float32Array;

  constructor(giVolData: Uint16Array, dims: [number, number, number], blocks: number) {
    const [gx, gy, gz] = dims;
    const voxelCount = gx * gy * gz;
    this.voxelCount = voxelCount;
    this.l0Slices = Math.max(0, blocks - 4);

    // Output 3D texture: 5 blocks (0..3 sky L1, 4 combined L0 of groups + sun)
    const blockU16 = voxelCount * 4;
    this.outData = new Uint16Array(blockU16 * 5);
    // Copy sky L1 blocks (0..3) directly — they never change
    this.outData.set(giVolData.subarray(0, Math.min(giVolData.length, blockU16 * 4)), 0);

    // Decode L0 blocks (4..blocks-1) once into Float32 RGB for fast summing on light changes
    this.l0Rgb = new Float32Array(this.l0Slices * voxelCount * 3);
    for (let s = 0; s < this.l0Slices; s++) {
      const srcOff = (4 + s) * blockU16;
      const dstOff = s * voxelCount * 3;
      for (let v = 0; v < voxelCount; v++) {
        const si = srcOff + v * 4;
        const di = dstOff + v * 3;
        this.l0Rgb[di] = THREE.DataUtils.fromHalfFloat(giVolData[si]);
        this.l0Rgb[di + 1] = THREE.DataUtils.fromHalfFloat(giVolData[si + 1]);
        this.l0Rgb[di + 2] = THREE.DataUtils.fromHalfFloat(giVolData[si + 2]);
      }
    }
    this.sumRgb = new Float32Array(voxelCount * 3);

    const tex = new THREE.Data3DTexture(this.outData, gx, gy, gz * 5);
    tex.format = THREE.RGBAFormat;
    tex.type = THREE.HalfFloatType;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
    tex.unpackAlignment = 1;
    tex.colorSpace = THREE.NoColorSpace;
    tex.needsUpdate = true;
    this.texture = tex;
  }

  update(uniforms: RoomShaderUniforms) {
    const sum = this.sumRgb;
    sum.fill(0);
    const n = this.voxelCount * 3;
    const l0 = this.l0Rgb;

    // 1. Active switchable light groups (slices 0..groupCount-1)
    const groups = Math.min(this.l0Slices, Math.round(uniforms.uRoomGiGroupCount.value));
    const weights = uniforms.uRoomGiWeights.value;
    for (let g = 0; g < groups; g++) {
      const w = weights[g] * GI_L0_SH;
      if (w <= 0) continue;
      const off = g * n;
      for (let i = 0; i < n; i++) sum[i] += l0[off + i] * w;
    }

    // 2. Active 4 sun-grid layers (atlas layer L -> volume block L + 3 -> L0 slice L - 1)
    const sl = uniforms.uRoomGiSunLayer.value;
    if (sl.x >= 0) {
      const sw = uniforms.uRoomGiSunWeight.value;
      const sc = uniforms.uRoomGiSunColor.value;
      const sr = sc.r * GI_L0_SH;
      const sg = sc.g * GI_L0_SH;
      const sb = sc.b * GI_L0_SH;
      if (sr > 0 || sg > 0 || sb > 0) {
        const layers = [sl.x, sl.y, sl.z, sl.w];
        const lWeights = [sw.x, sw.y, sw.z, sw.w];
        for (let k = 0; k < 4; k++) {
          const w = lWeights[k];
          const slice = Math.round(layers[k]) - 1;
          if (w <= 0 || slice < 0 || slice >= this.l0Slices) continue;
          const off = slice * n;
          const wr = w * sr, wg = w * sg, wb = w * sb;
          for (let i = 0; i < n; i += 3) {
            sum[i] += l0[off + i] * wr;
            sum[i + 1] += l0[off + i + 1] * wg;
            sum[i + 2] += l0[off + i + 2] * wb;
          }
        }
      }
    }

    // Encode combined L0 into block 4 of the 3D texture
    const dstBase = 4 * this.voxelCount * 4;
    const out = this.outData;
    const oneHalf = THREE.DataUtils.toHalfFloat(1);
    for (let v = 0; v < this.voxelCount; v++) {
      const si = v * 3;
      const di = dstBase + v * 4;
      out[di] = THREE.DataUtils.toHalfFloat(sum[si]);
      out[di + 1] = THREE.DataUtils.toHalfFloat(sum[si + 1]);
      out[di + 2] = THREE.DataUtils.toHalfFloat(sum[si + 2]);
      out[di + 3] = oneHalf;
    }
    this.texture.needsUpdate = true;
  }

  dispose() {
    this.texture.dispose();
  }
}
