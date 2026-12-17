import * as THREE from 'three';
import type { TextureDef } from '../../room/schema';
import { PATTERN_PROCS, patternSize, patternValue, type PatternProc } from '../../builder/textures/pixels';

/** Plain data sent to bake workers; the matrix is the same UV transform as the raster material. */
export interface BakeTexture {
  base: string;
  color2: string;
  texture: TextureDef;
  uvMatrix: number[];
}

const fract = (x: number) => x - Math.floor(x);

/** Surface reflectance at a GI hit, in linear RGB. Browser and Node evaluate identical inputs. */
export function sampleBakeTexture(def: BakeTexture, uv: THREE.Vector2): THREE.Color {
  const m = def.uvMatrix;
  const u = fract(m[0] * uv.x + m[3] * uv.y + m[6]);
  const v = fract(m[1] * uv.x + m[4] * uv.y + m[7]);
  const t = def.texture;
  let blend = 0;
  if (PATTERN_PROCS.has(t.proc)) {
    const proc = t.proc as PatternProc;
    const size = patternSize(proc);
    const x = Math.min(size - 1, Math.floor(u * size));
    const y = Math.min(size - 1, Math.floor((1 - v) * size));
    blend = patternValue(proc, size, x, y);
  } else if (t.proc === 'checker') {
    blend = (Math.floor(u * 8) + Math.floor((1 - v) * 8)) % 2;
  } else if (t.proc === 'grid') {
    const x = Math.floor(u * 512), y = Math.floor((1 - v) * 512);
    for (let k = 0; k < 10; k++) {
      const p = k * 51.2, w = k % 5 === 0 ? 4 : 2;
      if ((x >= p && x < p + w) || (y >= p && y < p + w)) {
        blend = 1;
        break;
      }
    }
  }
  // The canvas and procedural generators draw grout on the tile edges.
  if (t.grout) {
    const scale = typeof t.scale === 'number' ? t.scale : t.scale?.[0] ?? 0.5;
    const edge = t.grout.width / (2 * scale);
    if (u < edge || u > 1 - edge || v < edge || v > 1 - edge) return new THREE.Color(t.grout.color);
  }
  // The source generators blend sRGB channel values before upload. Convert the
  // resulting colour to linear, rather than blending already-linear colours.
  const a = new THREE.Color(def.base).convertLinearToSRGB();
  const b = new THREE.Color(def.color2).convertLinearToSRGB();
  return a.lerp(b, blend).convertSRGBToLinear();
}
