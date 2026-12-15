import * as THREE from 'three';
import { named, p, type GeneratorCtx } from './types';

interface BallMaps {
  map: THREE.DataTexture;
  bumpMap: THREE.DataTexture;
  roughnessMap: THREE.DataTexture;
}

let cachedMaps: BallMaps | null = null;

/** Fast deterministic 3D integer hash returning [0, 1) for each component. */
function hash3(ix: number, iy: number, iz: number): [number, number, number] {
  let h = (ix * 374761393 + iy * 668265263 + iz * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  const a = ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  h = Math.imul(h ^ (h >>> 13), 1597334677);
  const b = ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  h = Math.imul(h ^ (h >>> 13), 2246822519);
  const c = ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  return [a, b, c];
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Generates equirectangular albedo, bump, and roughness maps for an eight-panel
 * pebbled basketball in 3D sphere coordinates (no polar pinching or seam distortion).
 */
function buildBallMaps(r: number, seam: number, baseColor: THREE.Color): BallMaps {
  if (cachedMaps) return cachedMaps;
  const W = 1024;
  const H = 512;
  const colorData = new Uint8Array(W * H * 4);
  const bumpData = new Uint8Array(W * H * 4);
  const roughData = new Uint8Array(W * H * 4);

  // sRGB base orange and dark rubber channel
  const baseSrgb = baseColor.clone().convertLinearToSRGB();
  const br = baseSrgb.r * 255;
  const bg = baseSrgb.g * 255;
  const bb = baseSrgb.b * 255;
  const sr = 22, sg = 17, sb = 14; // #16110e

  // Implicit constants for the two curved side-rib loops: (ny/0.62)^2 + (nz/0.95)^2 = (nx/0.78)^2
  const ca = 1 / (0.62 * 0.62);
  const cb = 1 / (0.95 * 0.95);
  const cc = 1 / (0.78 * 0.78);
  const halfW = (seam * 0.5) / r; // channel half-width in radians
  const edgeW = halfW * 0.35; // bevelled lip width
  const pebbleFreq = 68; // ~3.5 mm pebbled rubber grain across the 24 cm ball

  for (let py = 0; py < H; py++) {
    const v = (py + 0.5) / H;
    const theta = (1 - v) * Math.PI;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    const ny = cosT;

    for (let px = 0; px < W; px++) {
      const u = (px + 0.5) / W;
      const phi = u * Math.PI * 2;
      const nx = -Math.cos(phi) * sinT;
      const nz = Math.sin(phi) * sinT;

      // Angular distance to the 4 channels: x-y great circle, y-z great circle, and ±x curved loops
      const f = ca * ny * ny + cb * nz * nz - cc * nx * nx;
      const gx = -2 * cc * nx;
      const gy = 2 * ca * ny;
      const gz = 2 * cb * nz;
      const gDotN = 2 * f;
      const surfGrad = Math.sqrt(Math.max(1e-8, gx * gx + gy * gy + gz * gz - gDotN * gDotN));
      const dCurve = Math.abs(f) / surfGrad;
      const dSeam = Math.min(Math.abs(nz), Math.abs(nx), dCurve);

      // 0 inside the channel, 1 on the rubber panel
      const panel = smoothstep(halfW - edgeW, halfW + edgeW, dSeam);

      // 3D cellular pebble dome height (Worley F1 distance in 3D -> isotropic everywhere on the sphere)
      const qx = nx * pebbleFreq;
      const qy = ny * pebbleFreq;
      const qz = nz * pebbleFreq;
      const ix = Math.floor(qx);
      const iy = Math.floor(qy);
      const iz = Math.floor(qz);
      let minD2 = 9;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const [ox, oy, oz] = hash3(ix + dx, iy + dy, iz + dz);
            const rx = ix + dx + 0.15 + ox * 0.7 - qx;
            const ry = iy + dy + 0.15 + oy * 0.7 - qy;
            const rz = iz + dz + 0.15 + oz * 0.7 - qz;
            const d2 = rx * rx + ry * ry + rz * rz;
            if (d2 < minD2) minD2 = d2;
          }
        }
      }
      // Dome profile: 1 at pebble crown, 0 in valley between pebbles
      const pebble = 1 - smoothstep(0.04, 0.36, minD2);

      // Height: recessed groove (0..0.35) + raised rubber panel (0.68..1.0 with pebble domes)
      const grooveDepth = smoothstep(0, halfW + edgeW, dSeam);
      const height = panel * (0.68 + 0.32 * pebble) + (1 - panel) * (0.08 + 0.18 * grooveDepth);

      // Subtle micro-occlusion in pebble valleys so grain reads even in soft diffuse light
      const shade = 0.86 + 0.14 * pebble;
      const idx = (py * W + px) * 4;
      colorData[idx] = Math.round(sr + (br * shade - sr) * panel);
      colorData[idx + 1] = Math.round(sg + (bg * shade - sg) * panel);
      colorData[idx + 2] = Math.round(sb + (bb * shade - sb) * panel);
      colorData[idx + 3] = 255;

      const bVal = Math.round(height * 255);
      bumpData[idx] = bumpData[idx + 1] = bumpData[idx + 2] = bVal;
      bumpData[idx + 3] = 255;

      // Pebble crowns catch a slightly satin grip highlight (~0.52); valleys (~0.84) and channels (~0.62) are rougher
      const rough = panel * (0.84 - 0.32 * pebble) + (1 - panel) * 0.62;
      const rVal = Math.round(rough * 255);
      roughData[idx] = roughData[idx + 1] = roughData[idx + 2] = rVal;
      roughData[idx + 3] = 255;
    }
  }

  const makeTex = (data: Uint8Array, srgb: boolean) => {
    const tex = new THREE.DataTexture(data, W, H);
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.generateMipmaps = true;
    tex.anisotropy = 8;
    tex.needsUpdate = true;
    return tex;
  };

  cachedMaps = {
    map: makeTex(colorData, true),
    bumpMap: makeTex(bumpData, false),
    roughnessMap: makeTex(roughData, false),
  };
  return cachedMaps;
}

/**
 * A size 7 basketball (75 cm round, 24 cm across): orange pebbled rubber with
 * black channels, all baked into equirectangular albedo, bump, and roughness
 * maps on a single sphere mesh.
 *
 * Params: r (radius), seam (channel width).
 * Frame: origin on the floor under the ball's centre.
 */
export function basketball({ params, materials }: GeneratorCtx): THREE.Object3D {
  const r = p(params, 'r', 0.1194);
  const seam = p(params, 'seam', 0.006);
  const rubber = named(materials, 'ballRubber', { base: '#c4561f', rough: 0.78 }) as THREE.MeshStandardMaterial;

  if (typeof document !== 'undefined' && !rubber.map) {
    const maps = buildBallMaps(r, seam, rubber.color);
    rubber.map = maps.map;
    rubber.bumpMap = maps.bumpMap;
    rubber.bumpScale = 0.003;
    rubber.roughnessMap = maps.roughnessMap;
    rubber.roughness = 1; // roughnessMap carries the exact roughness values
    rubber.color.set('#ffffff');
    rubber.needsUpdate = true;
  }

  const g = new THREE.Group();
  const ball = new THREE.Mesh(new THREE.SphereGeometry(r, 32, 20), rubber);
  ball.position.y = r;
  ball.castShadow = true;
  ball.receiveShadow = true;
  g.add(ball);
  return g;
}
