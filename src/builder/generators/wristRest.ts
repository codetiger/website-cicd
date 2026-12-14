import * as THREE from 'three';
import type { GeneratorCtx } from './types';
import { named, p } from './types';
import { footprintSlab, loft, type Section } from './helpers/loft';

/**
 * Gel memory foam wrist rest (Tukzer set), after the product photo:
 * a domed fabric pillow on a thin stitched lip and a rubber base.
 * shape 0 = keyboard rest: long pill, rounded ends, straight sides.
 * shape 1 = mouse rest: kidney bean, convex at the back, concave towards the user.
 *
 * Frame: origin on the surface at the centre of the footprint; x = length,
 * +z towards the user. Fitted exactly to l x w x h.
 */
export function wristRest({ params, materials }: GeneratorCtx): THREE.Object3D {
  const l = p(params, 'l', 0.4318);
  const w = p(params, 'w', 0.0864);
  const h = p(params, 'h', 0.0254);
  const bean = p(params, 'shape', 0) >= 0.5;

  const fabric = named(materials, 'restFabric', { base: '#151517', rough: 0.85 });
  const lipMat = named(materials, 'restLip', { base: '#0f0f11', rough: 0.8 });
  const rubber = named(materials, 'restRubber', { base: '#0a0a0a', rough: 0.9 });

  // Working units: mm. Built with the length along z (loft frame), then turned.
  const L = l * 1000, W = w * 1000, H = h * 1000;
  const baseT = 1.5, lipH = 2.5, lipOut = 1.8;
  const a0 = bean ? W * 0.39 : W / 2 - lipOut;
  const r = bean ? a0 : a0 * 0.85; // end radius in plan
  const bow = bean ? W * 0.2 : 0; // bean: centreline bows towards the back (+x here)

  const section = (u: number): Section => {
    const d = Math.min(u, 1 - u) * L;
    const t = Math.min(d / r, 1);
    const e = Math.sqrt(Math.max(0, 1 - (1 - t) * (1 - t)));
    const v = 2 * u - 1;
    const a = a0 * e;
    return { cx: bow * (1 - v * v), aL: a, aR: a, h: (H - baseT) * Math.pow(e, 0.5), k: 0 };
  };
  const n = bean ? 64 : 96;
  const sections = Array.from({ length: n + 1 }, (_, i) => {
    const u = 0.5 - 0.5 * Math.cos((Math.PI * i) / n);
    return { z: -L / 2 + u * L, s: section(u) };
  });

  const inner = new THREE.Group();
  const [shell, bottom] = loft(sections, 40);
  bottom.dispose();
  shell.translate(0, baseT, 0);
  const base = footprintSlab(sections, lipOut, 0, baseT);
  const lip = footprintSlab(sections, lipOut - 0.3, baseT, lipH);
  inner.add(new THREE.Mesh(shell, fabric), new THREE.Mesh(lip, lipMat), new THREE.Mesh(base, rubber));

  // Fit to w (x here) x h x l (z here), centred on the footprint.
  const box = new THREE.Box3();
  for (const g of [shell, base, lip]) {
    g.computeBoundingBox();
    box.union(g.boundingBox!);
  }
  const size = box.getSize(new THREE.Vector3());
  const k = new THREE.Vector3(w / size.x, h / size.y, l / size.z);
  inner.scale.copy(k);
  inner.position.set(-((box.min.x + box.max.x) / 2) * k.x, -box.min.y * k.y, -((box.min.z + box.max.z) / 2) * k.z);

  const out = new THREE.Group();
  const turn = new THREE.Group();
  turn.rotation.y = Math.PI / 2; // loft z (length) -> x; loft +x (back) -> -z
  turn.add(inner);
  out.add(turn);
  out.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return out;
}
