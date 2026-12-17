import * as THREE from 'three';
import type { MaterialDef, TextureDef } from '../room/schema';
import { TextureGenerator, type PixelMaps } from './textures/generate';
import { BRANCHES_NORMAL, BRANCHES_SIZE, PATTERN_PROCS, patternNormal, patternSize, type PatternProc, type Rgb } from './textures/pixels';

interface TextureBundle {
  map: THREE.Texture;
  roughnessMap?: THREE.Texture;
  normalMap?: THREE.Texture;
  normalScale?: number;
}

/** Creates three.js materials from schema definitions, with procedural textures. */
export class MaterialLibrary {
  private named = new Map<string, THREE.Material>();
  private textures = new Map<string, TextureBundle>();
  private all = new Set<THREE.Material>();
  private generator: TextureGenerator | null = null;
  private pending: Promise<void>[] = [];
  private disposed = false;

  constructor(private defs: Record<string, MaterialDef>) {}

  has(name: string) {
    return name in this.defs;
  }

  /** Takes ownership of a material made outside the library (e.g. a per-circuit clone), for dispose(). */
  adopt(m: THREE.Material) {
    this.all.add(m);
  }

  get(ref: string | MaterialDef | undefined): THREE.Material {
    if (ref === undefined) return this.get({});
    if (typeof ref === 'string') {
      let m = this.named.get(ref);
      if (!m) {
        const def = this.defs[ref];
        if (!def) throw new Error(`unknown material "${ref}"`);
        m = this.create(def);
        m.name = ref;
        this.named.set(ref, m);
      }
      return m;
    }
    const key = JSON.stringify(ref);
    let m = this.named.get(key);
    if (!m) {
      m = this.create(ref);
      this.named.set(key, m);
    }
    return m;
  }

  /**
   * Resolves once every texture made so far has its pixels (the noise-based ones
   * are generated in workers). Never rejects: a failed texture is logged and
   * stays blank.
   */
  ready(): Promise<void> {
    return Promise.all(this.pending).then(() => undefined);
  }

  dispose() {
    this.disposed = true;
    this.all.forEach((m) => m.dispose());
    this.textures.forEach((b) => {
      b.map.dispose();
      b.roughnessMap?.dispose();
      b.normalMap?.dispose();
    });
  }

  private create(d: MaterialDef): THREE.Material {
    // Low clearcoat (< 0.5: satin doors, UPVC, fluted panel) is approximated via tightened roughness
    // on MeshStandardMaterial, reserving dual-lobe MeshPhysicalMaterial clearcoat for glossy hero surfaces.
    const useClearcoat = (d.clearcoat ?? 0) >= 0.5;
    const physical =
      (d.transmission ?? 0) > 0 ||
      d.ior !== undefined ||
      useClearcoat ||
      (d.sheen ?? 0) > 0;
    const baseRough = d.rough ?? 0.7;
    const params: THREE.MeshPhysicalMaterialParameters = {
      color: new THREE.Color(d.base ?? '#cccccc'),
      roughness: !useClearcoat && (d.clearcoat ?? 0) > 0 ? baseRough * 0.92 : baseRough,
      metalness: d.metal ?? 0,
      side: d.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
    };
    if (d.opacity !== undefined && d.opacity < 1) {
      params.transparent = true;
      params.opacity = d.opacity;
      params.depthWrite = false;
    }
    if (d.emissive) {
      params.emissive = new THREE.Color(d.emissive);
      params.emissiveIntensity = d.emissiveIntensity ?? 1;
    }
    if (d.texture) {
      const bundle = this.texture(d.texture, d.base ?? '#cccccc', params.roughness ?? baseRough);
      params.map = bundle.map;
      if (bundle.roughnessMap) {
        params.roughnessMap = bundle.roughnessMap;
        params.roughness = 1; // roughnessMap carries the actual roughness values
      }
      if (bundle.normalMap) {
        params.normalMap = bundle.normalMap;
        const s = bundle.normalScale ?? 0.5;
        params.normalScale = new THREE.Vector2(s, s);
      }
      if (d.emissive) params.emissiveMap = bundle.map;
      // map already carries colour; keep base white so it isn't tinted twice
      params.color = new THREE.Color('#ffffff');
    }
    let m: THREE.MeshStandardMaterial;
    if (physical) {
      const pm = new THREE.MeshPhysicalMaterial(params);
      if (d.transmission !== undefined) pm.transmission = d.transmission;
      if (d.ior !== undefined) pm.ior = d.ior;
      if (d.thickness !== undefined) pm.thickness = d.thickness;
      if (d.clearcoat !== undefined) pm.clearcoat = d.clearcoat;
      if (d.clearcoatRough !== undefined) pm.clearcoatRoughness = d.clearcoatRough;
      if (d.sheen !== undefined) {
        pm.sheen = d.sheen;
        pm.sheenColor = new THREE.Color(d.sheenColor ?? d.base ?? '#ffffff');
        pm.sheenRoughness = 0.8;
      }
      m = pm;
    } else {
      m = new THREE.MeshStandardMaterial(params);
    }
    m.userData.boxUV = d.texture && (d.texture.mapping ?? 'box') === 'box';
    // The lighting baker runs in Node too, where browser texture pixels do not exist.
    // Keep the source definition so both paths can evaluate the same albedo at GI hits.
    m.userData.bakeTexture = d.texture
      ? { base: d.base ?? '#cccccc', color2: d.texture.color2 ?? shade(d.base ?? '#cccccc', d.texture.proc), texture: d.texture }
      : undefined;
    m.userData.glass = (d.transmission ?? 0) > 0 || (d.opacity ?? 1) < 1;
    this.all.add(m);
    return m;
  }

  private texture(t: TextureDef, base: string, baseRough: number): TextureBundle {
    const key = JSON.stringify([t, base, baseRough]);
    const cached = this.textures.get(key);
    if (cached) return cached;
    const a = new THREE.Color(base), b = new THREE.Color(t.color2 ?? shade(base, t.proc));
    const configure = <T extends THREE.Texture>(tex: T, srgb: boolean): T => {
      tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      tex.anisotropy = 8;
      if ((t.mapping ?? 'box') === 'box') {
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        const [su, sv] = scaleOf(t);
        tex.repeat.set(1 / su, 1 / sv);
        if (t.offset) tex.offset.set(t.offset[0], t.offset[1]);
        if (t.rotate) tex.rotation = THREE.MathUtils.degToRad(t.rotate);
      }
      return tex;
    };

    if (typeof document === 'undefined') return { map: configure(new THREE.Texture(), true) }; // headless build and bake

    let bundle: TextureBundle;
    if (t.proc === 'image') {
      // A picture from public/ (the printed résumé). Like the worker textures, the
      // viewer waits for ready() before showing the room, so it never pops in.
      const map = configure(new THREE.Texture(), true);
      if (t.src) {
        this.pending.push(
          new THREE.TextureLoader().loadAsync(`${import.meta.env?.BASE_URL ?? '/'}${t.src}`).then(
            (img) => {
              if (this.disposed) return;
              map.image = img.image;
              map.needsUpdate = true;
            },
            (err) => console.warn(`[room] texture image "${t.src}" failed`, err),
          ),
        );
      }
      bundle = { map };
    } else if (t.proc === 'branches' || PATTERN_PROCS.has(t.proc)) {
      // Pixels come from workers. The textures exist now at their final size (so the
      // materials and shaders are final) and are uploaded once filled; the viewer
      // waits for ready() before showing the room.
      const n = t.proc === 'branches' ? BRANCHES_SIZE : patternSize(t.proc as PatternProc);
      const dataTexture = (srgb: boolean, format: THREE.PixelFormat = THREE.RGBAFormat) => {
        const tex = new THREE.DataTexture(null, n, n, format);
        // as CanvasTexture had them (DataTexture defaults to nearest, no mipmaps)
        tex.magFilter = THREE.LinearFilter;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.generateMipmaps = true;
        tex.unpackAlignment = format === THREE.RGBAFormat ? 4 : 2;
        return configure(tex, srgb);
      };
      // Three.js roughnessMap reads the G channel: RGFormat halves roughness VRAM vs RGBA.
      const map = dataTexture(true), roughnessMap = dataTexture(false, THREE.RGFormat), normalMap = dataTexture(false);
      bundle = {
        map,
        roughnessMap,
        normalMap,
        normalScale: t.proc === 'branches' ? BRANCHES_NORMAL.scale : patternNormal(t.proc as PatternProc).scale,
      };
      const A = srgbOf(a), B = srgbOf(b);
      this.generator ??= new TextureGenerator();
      const pixels: Promise<PixelMaps> =
        t.proc === 'branches'
          ? this.generator.branches(A, B, baseRough)
          : this.generator.pattern(t.proc as PatternProc, A, B, baseRough, t.grout && {
              width: (t.grout.width / scaleOf(t)[0]) * n,
              color: hexBytes(t.grout.color),
            });
      this.pending.push(
        pixels.then(
          (px) => {
            if (this.disposed) return;
            const roughRg = new Uint8Array((px.roughness.length / 4) * 2);
            for (let i = 0, j = 0; i < px.roughness.length; i += 4, j += 2) {
              const g = px.roughness[i + 1];
              roughRg[j] = g;
              roughRg[j + 1] = g;
            }
            for (const [tex, data] of [[map, px.albedo], [roughnessMap, roughRg], [normalMap, px.normal]] as const) {
              tex.image.data = data;
              tex.needsUpdate = true;
            }
          },
          (err) => console.warn(`[room] texture "${t.proc}" failed`, err),
        ),
      );
    } else {
      bundle = { map: configure(new THREE.CanvasTexture(drawCanvasTexture(t, a, b)), true) };
    }
    this.textures.set(key, bundle);
    return bundle;
  }
}

/** sRGB bytes of a colour, as the canvas fillStyle `#rrggbb` gave them. */
function hexBytes(color: string): [number, number, number] {
  const hex = new THREE.Color(color).getHex();
  return [(hex >> 16) & 255, (hex >> 8) & 255, hex & 255];
}

/** sRGB components of a (linear) THREE.Color, as the pixel generators take them. */
function srgbOf(c: THREE.Color): Rgb {
  const s = c.clone().convertLinearToSRGB();
  return { r: s.r, g: s.g, b: s.b };
}

function scaleOf(t: TextureDef): [number, number] {
  const s = t.scale ?? 0.5;
  return typeof s === 'number' ? [s, s] : s;
}

function shade(hex: string, proc: TextureDef['proc']): string {
  const c = new THREE.Color(hex);
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  c.setHSL(hsl.h, hsl.s, Math.max(0, hsl.l * (proc === 'screen' ? 3 : 0.72)));
  return `#${c.getHexString()}`;
}

/**
 * Rewrites UVs as a box projection in object space (metres), so texture
 * scale is consistent across differently sized parts.
 */
export function applyBoxUV(geom: THREE.BufferGeometry) {
  const pos = geom.getAttribute('position');
  const nor = geom.getAttribute('normal');
  if (!pos || !nor) return;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const ax = Math.abs(nor.getX(i)), ay = Math.abs(nor.getY(i)), az = Math.abs(nor.getZ(i));
    let u: number, v: number;
    if (ay >= ax && ay >= az) { u = x; v = z; }      // top/bottom: grain along x
    else if (ax >= az) { u = z; v = y; }
    else { u = x; v = y; }
    uv[i * 2] = u;
    uv[i * 2 + 1] = v;
  }
  geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
}

// ---------------------------------------------------------------- procedural textures

const SIZE = 512;

/** Textures drawn with canvas 2D (fast; colour only). */
function drawCanvasTexture(t: TextureDef, a: THREE.Color, b: THREE.Color): HTMLCanvasElement {
  if (t.proc === 'cuttingMat') return drawCuttingMat(a, b);
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext('2d')!;
  if (t.proc === 'screen') {
    drawScreen(canvas, ctx, a, b);
  } else if (t.proc === 'grid') {
    // cutting-mat style: fine lines every cell, heavier every 5 cells
    ctx.fillStyle = `#${a.getHexString()}`;
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.fillStyle = `#${b.getHexString()}`;
    const cell = SIZE / 10;
    for (let k = 0; k < 10; k++) {
      const w = k % 5 === 0 ? 4 : 2;
      ctx.fillRect(k * cell, 0, w, SIZE);
      ctx.fillRect(0, k * cell, SIZE, w);
    }
  } else {
    // checker
    const n = 8, s = SIZE / n;
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        ctx.fillStyle = `#${((x + y) % 2 ? b : a).getHexString()}`;
        ctx.fillRect(x * s, y * s, s, s);
      }
  }
  if (t.grout) {
    // joints on the tile edges; half on each side so repeats line up
    const n = canvas.width;
    const w = Math.max(1, (t.grout.width / scaleOf(t)[0]) * n);
    ctx.fillStyle = `#${new THREE.Color(t.grout.color).getHexString()}`;
    ctx.fillRect(0, 0, w / 2, n);
    ctx.fillRect(n - w / 2, 0, w / 2, n);
    ctx.fillRect(0, 0, n, w / 2);
    ctx.fillRect(0, n - w / 2, n, w / 2);
  }
  return canvas;
}

/**
 * Printed face of an A3 (450 x 300 mm) self-healing cutting mat: 1 cm grid,
 * edge rulers in cm, a label block, angle guides and a circle/square template.
 * `a` = mat colour, `b` = print colour.
 *
 * Mapping: use box mapping with scale [0.30, 0.45] and offset [0.5, 0.5] on a
 * mat lying flat with its long side along z. The label corner ends up far-left
 * for a viewer standing at -x looking towards +x (and reads correctly).
 */
function drawCuttingMat(a: THREE.Color, b: THREE.Color): HTMLCanvasElement {
  const PX = 40; // pixels per cm
  const W = 45 * PX, H = 30 * PX;
  const land = document.createElement('canvas');
  land.width = W;
  land.height = H;
  const c = land.getContext('2d')!;
  const ink = `#${b.getHexString()}`;
  c.fillStyle = `#${a.getHexString()}`;
  c.fillRect(0, 0, W, H);
  c.strokeStyle = ink;
  c.fillStyle = ink;
  const m = 1 * PX; // ruler border
  // 1 cm grid with half-cm ticks
  for (let i = 0; i <= 43; i++) {
    const x = m + i * PX;
    c.globalAlpha = i % 5 === 0 ? 0.75 : 0.5;
    c.lineWidth = i % 5 === 0 ? 2 : 1.2;
    c.beginPath(); c.moveTo(x, m); c.lineTo(x, H - m); c.stroke();
  }
  for (let j = 0; j <= 28; j++) {
    const y = m + j * PX;
    c.globalAlpha = j % 5 === 0 ? 0.75 : 0.5;
    c.lineWidth = j % 5 === 0 ? 2 : 1.2;
    c.beginPath(); c.moveTo(m, y); c.lineTo(W - m, y); c.stroke();
  }
  c.globalAlpha = 0.35;
  for (let i = 0; i < 43; i++)
    for (let j = 0; j < 28; j++) c.fillRect(m + (i + 0.5) * PX - 1, m + (j + 0.5) * PX - 1, 2, 2);
  // rulers
  c.globalAlpha = 0.9;
  c.font = `${Math.round(PX * 0.42)}px sans-serif`;
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  for (let i = 1; i <= 43; i++) {
    c.fillText(String(i), m + i * PX, m / 2);
    c.fillText(String(i), m + i * PX, H - m / 2);
  }
  for (let j = 1; j <= 28; j++) {
    c.fillText(String(j), m / 2, m + j * PX);
    c.fillText(String(j), W - m / 2, m + j * PX);
  }
  // label block, top-left
  c.fillStyle = `#${a.getHexString()}`;
  c.globalAlpha = 1;
  c.fillRect(m + 1, m + 1, 5 * PX - 2, 4 * PX - 2);
  c.fillStyle = ink;
  c.lineWidth = 2;
  c.strokeRect(m, m, 5 * PX, 4 * PX);
  c.textAlign = 'left';
  c.font = `${Math.round(PX * 0.9)}px sans-serif`;
  c.fillText('A3', m + 3.2 * PX, m + 1.2 * PX);
  c.font = `${Math.round(PX * 0.42)}px sans-serif`;
  c.fillText('450 X 300MM', m + 0.4 * PX, m + 2.5 * PX);
  c.fillText('Cutting Mat', m + 0.4 * PX, m + 3.3 * PX);
  // angle guides from the bottom-left grid corner
  const ox = m, oy = H - m;
  c.globalAlpha = 0.8;
  c.lineWidth = 1.6;
  for (const deg of [15, 30, 45, 60, 75]) {
    const r = (deg * Math.PI) / 180;
    const len = Math.min((W - 2 * m) / Math.cos(r), (H - 2 * m) / Math.sin(r));
    c.beginPath(); c.moveTo(ox, oy); c.lineTo(ox + Math.cos(r) * len, oy - Math.sin(r) * len); c.stroke();
    c.fillText(`${deg}°`, ox + Math.cos(r) * 6 * PX + 4, oy - Math.sin(r) * 6 * PX - 8);
  }
  // circle and square template, bottom-right
  c.globalAlpha = 0.9;
  let x = W - m - 16 * PX;
  for (let k = 2; k <= 13; k++) {
    const d = (k / 10) * PX * 1.2;
    c.beginPath(); c.arc(x + d / 2, H - m - 3.2 * PX, d / 2, 0, Math.PI * 2); c.fill();
    c.fillRect(x, H - m - 1.4 * PX - d / 2, d, d);
    c.font = `${Math.round(PX * 0.3)}px sans-serif`;
    c.fillText(String(k), x, H - m - 2.3 * PX);
    x += d + 0.35 * PX;
  }
  // rotate into box-UV orientation: landscape top edge -> canvas right, left edge -> canvas bottom
  const out = document.createElement('canvas');
  out.width = H;
  out.height = W;
  const o = out.getContext('2d')!;
  o.setTransform(0, -1, -1, 0, H, W);
  o.drawImage(land, 0, 0);
  return out;
}

/** A fake code editor, for monitor screens. */
function drawScreen(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D, bg: THREE.Color, fg: THREE.Color) {
  ctx.fillStyle = `#${bg.getHexString()}`;
  ctx.fillRect(0, 0, SIZE, SIZE);
  const palette = ['#7aa2f7', '#9ece6a', '#e0af68', '#bb9af7', '#7dcfff', `#${fg.getHexString()}`];
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  ctx.fillStyle = '#ffffff10';
  ctx.fillRect(0, 0, 70, SIZE);
  for (let line = 0; line < 30; line++) {
    const y = 14 + line * 16.5;
    let x = 84 + Math.floor(rnd() * 4) * 18;
    const words = 1 + Math.floor(rnd() * 6);
    for (let w = 0; w < words && x < SIZE - 20; w++) {
      const len = 18 + rnd() * 70;
      ctx.fillStyle = palette[Math.floor(rnd() * palette.length)];
      ctx.fillRect(x, y, len, 7);
      x += len + 9;
    }
    ctx.fillStyle = '#ffffff30';
    ctx.fillRect(22, y, 28, 6);
  }
  return canvas;
}
