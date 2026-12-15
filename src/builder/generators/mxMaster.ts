import * as THREE from 'three';
import type { GeneratorCtx } from './types';
import { named, p } from './types';
import { EX, interp, loft, sectionNorm, sectionPoint, type Pt, type Section } from './helpers/loft';

/**
 * Logitech MX Master 3S (right-handed ergonomic mouse), built from lofted
 * cross-sections and fitted exactly to the given length / width / height.
 *
 * Frame: origin on the surface at the centre of the footprint; the front
 * (buttons, wheel) points -z, the palm end +z, x = the user's right.
 *
 * Working units below are millimetres along u (0 = front tip, 1 = back).
 * The plan outline is traced from Logitech's top view (see mxMaster below).
 * - main body: a superellipse arch per slice between the traced left and
 *   right edges, its crest leaning to the left (the hand rests tilted right);
 * - thumb rest: a lower flared shelf on the left, from a third of the way back
 *   to the palm end, its outer edge lower;
 * - a light grey band round the foot;
 * - MagSpeed wheel between the buttons, button seams, mode shift
 *   button behind the wheel; thumb wheel and back/forward buttons on the left.
 */

export function mxMaster({ params, materials }: GeneratorCtx): THREE.Object3D {
  const L = p(params, 'l', 0.1249);
  const W = p(params, 'w', 0.0843);
  const H = p(params, 'h', 0.051);

  const shellMat = named(materials, 'mouseShell', { base: '#2d2e31', rough: 0.55 });
  const baseMat = named(materials, 'mouseBase', { base: '#141416', rough: 0.7 });
  const wheelMat = named(materials, 'mouseWheel', { base: '#9a9ca0', metal: 1, rough: 0.35 });
  const gapMat = named(materials, 'mouseGap', { base: '#0b0b0c', rough: 0.8 });
  const buttonMat = named(materials, 'mouseButton', { base: '#38393d', rough: 0.5 });

  const bandMat = named(materials, 'mouseBand', { base: '#8b8d91', rough: 0.45, metal: 0.3 });

  const len = 124.9; // nominal mm; the result is scaled to L x W x H at the end
  const zOf = (u: number) => -len / 2 + u * len;

  // Plan outline traced from Logitech's top view (about 0.075 mm per pixel):
  // u = 0 at the button tips, 1 at the palm end; x in mm, + = the user's right.
  // The front is broad and nearly flat (the right button's tip slants back),
  // the body sits right of centre, the thumb rest flares out to the left from
  // a third of the way back, and the back is broadly rounded, cut diagonally
  // on the left.
  const mainRight: Pt[] = [[0, 9], [0.015, 17], [0.04, 27], [0.07, 33.5], [0.17, 36.2], [0.35, 38.4], [0.53, 40.7], [0.68, 41.8], [0.8, 39.9], [0.89, 35.4], [0.96, 25], [0.99, 15], [1, 9]];
  const mainLeft: Pt[] = [[0, -12], [0.015, -15.5], [0.04, -16.8], [0.3, -17], [0.45, -19], [0.6, -21], [0.72, -24], [0.82, -29], [0.9, -29], [0.95, -22], [0.985, -10], [1, -2]];
  const mainH: Pt[] = [[0, 11], [0.02, 19], [0.06, 25], [0.15, 31], [0.3, 39], [0.45, 46.5], [0.6, 51], [0.72, 50], [0.84, 43], [0.92, 33], [0.97, 22], [1, 13]];
  const T0 = 0.3, T1 = 0.99;
  const thumbLeft: Pt[] = [[T0, -17], [0.34, -21.5], [0.38, -27.5], [0.42, -33], [0.47, -38.5], [0.53, -41], [0.7, -41.5], [0.82, -41.5], [0.86, -40.5], [0.9, -37], [0.94, -31], [0.975, -22], [T1, -16]];
  const thumbH: Pt[] = [[T0, 15], [0.36, 22], [0.45, 26], [0.6, 27], [0.75, 26.5], [0.88, 24], [0.95, 19], [T1, 10]];

  const span = (xl: number, xr: number, h: number, k: number): Section => ({ cx: (xl + xr) / 2, aL: (xr - xl) / 2, aR: (xr - xl) / 2, h, k });
  // main body: crest leans left (the hand rests tilted to the right)
  const main = (u: number) => span(interp(mainLeft, u), interp(mainRight, u), interp(mainH, u), 0.16);
  // thumb rest: inner side buried in the body, outer edge low
  const thumb = (u: number) => span(interp(thumbLeft, u), -8, interp(thumbH, u), -0.6);

  const steps = (n: number, a: number, b: number) =>
    Array.from({ length: n + 1 }, (_, i) => a + (b - a) * (0.5 - 0.5 * Math.cos((Math.PI * i) / n)));
  const mainSections = steps(32, 0, 1).map((u) => ({ z: zOf(u), s: main(u) }));
  const thumbSections = steps(24, T0, T1).map((u) => ({ z: zOf(u), s: thumb(u) }));

  const inner = new THREE.Group();
  const [mainShell, mainBottom] = loft(mainSections, 20);
  const [thumbShell, thumbBottom] = loft(thumbSections, 16);
  thumbBottom.translate(0, 0.2, 0);
  inner.add(new THREE.Mesh(mainShell, shellMat), new THREE.Mesh(mainBottom, baseMat));
  inner.add(new THREE.Mesh(thumbShell, shellMat), new THREE.Mesh(thumbBottom, baseMat));

  // Light grey band round the foot (seen at the back and the thumb side).
  const band = (sections: { z: number; s: Section }[]) => {
    const pts: THREE.Vector2[] = [];
    const n = sections.length;
    sections.forEach(({ z, s }, j) => pts.push(new THREE.Vector2(s.cx + s.aR + 0.3, -(z + (j === 0 ? -0.3 : j === n - 1 ? 0.3 : 0)))));
    for (let j = n - 1; j >= 0; j--) {
      const { z, s } = sections[j];
      pts.push(new THREE.Vector2(s.cx - s.aL - 0.3, -(z + (j === 0 ? -0.3 : j === n - 1 ? 0.3 : 0))));
    }
    const g = new THREE.ExtrudeGeometry(new THREE.Shape(pts), { depth: 3.2, bevelEnabled: false });
    g.rotateX(-Math.PI / 2); // shape (x, -z) -> floor plane, extruded up
    return g;
  };
  const bands = [band(mainSections), band(thumbSections)];
  for (const g of bands) inner.add(new THREE.Mesh(g, bandMat));

  // Surface helpers.
  const topY = (sec: (u: number) => Section, u: number, x: number) => {
    const s = sec(u);
    const xn = Math.min(1, Math.abs(x - s.cx) / s.aR);
    const c = Math.pow(xn, 1 / EX) * (x >= s.cx ? 1 : -1);
    return sectionPoint(s, Math.acos(c), sectionNorm(s))[1];
  };
  const leftX = (u: number, y: number) => {
    const s = main(u);
    const norm = sectionNorm(s);
    let lo = Math.PI / 2, hi = Math.PI;
    for (let i = 0; i < 40; i++) {
      const mid = (lo + hi) / 2;
      if (sectionPoint(s, mid, norm)[1] > y) lo = mid;
      else hi = mid;
    }
    return sectionPoint(s, lo, norm)[0];
  };
  const onTop = (u: number, x: number) => new THREE.Vector3(x, topY(main, u, x) + 0.1, zOf(u));
  const seam = (pts: THREE.Vector3[]) => {
    const tube = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), pts.length * 3, 0.45, 6, false);
    inner.add(new THREE.Mesh(tube, gapMat));
  };
  const line = (n: number, f: (t: number) => [number, number]) => seam(Array.from({ length: n + 1 }, (_, i) => onTop(...f(i / n))));

  // Buttons: split at x = 10 from the tip to the wheel slot; the slot and the
  // channel behind it (x 3..17) down to the buttons' back edges, which slant
  // back towards both sides.
  const xs = 10, c0 = 3, c1 = 17, uSlot = 0.105, uBack = 0.375;
  line(8, (t) => [0.004 + (uSlot - 0.004) * t, xs]);
  line(6, (t) => [uSlot, c0 + (c1 - c0) * t]);
  line(14, (t) => [uSlot + (uBack - uSlot) * t, c0]);
  line(14, (t) => [uSlot + (uBack - uSlot) * t, c1]);
  line(16, (t) => {
    const x = interp(mainLeft, 0.4) + 1.5 + (c0 - interp(mainLeft, 0.4) - 1.5) * t;
    return [0.4 - 0.025 * t, x];
  });
  line(16, (t) => {
    const x = c1 + (interp(mainRight, 0.43) - 1.5 - c1) * t;
    return [uBack + 0.055 * t, x];
  });

  // MagSpeed wheel and the mode shift button behind it.
  const uWheel = 0.215;
  const wheel = new THREE.Mesh(new THREE.CylinderGeometry(11.5, 11.5, 8, 48), wheelMat);
  wheel.rotation.z = Math.PI / 2;
  wheel.position.set(xs, topY(main, uWheel, xs) - 11.5 + 4, zOf(uWheel));
  inner.add(wheel);
  const uMode = 0.335;
  const mode = new THREE.Mesh(new THREE.BoxGeometry(5, 2, 6), buttonMat);
  mode.position.set(xs, topY(main, uMode, xs) - 0.5, zOf(uMode));
  inner.add(mode);

  // Thumb wheel on the left side (rim facing up and out) and the back / forward buttons below it.
  const uThumb = 0.455, yThumb = 30;
  const tw = new THREE.Mesh(new THREE.CylinderGeometry(10, 10, 5, 40), wheelMat);
  tw.rotation.z = -1.0;
  tw.position.set(leftX(uThumb, yThumb) + 6.5, yThumb - 3, zOf(uThumb));
  inner.add(tw);
  for (const u of [0.585, 0.645]) {
    const b = new THREE.Mesh(new THREE.BoxGeometry(3, 5, 7), buttonMat);
    b.position.set(leftX(u, 29) + 1.2, 29, zOf(u));
    b.rotation.z = -0.3;
    inner.add(b);
  }
  // Gesture button mark on the thumb rest.
  const gx = -36, gu = 0.6;
  const gesture = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1, 5), gapMat);
  gesture.position.set(gx, topY(thumb, gu, gx), zOf(gu));
  inner.add(gesture);

  // Fit the shell exactly to L x W x H (metres).
  const box = new THREE.Box3();
  for (const g of [mainShell, thumbShell, ...bands]) {
    g.computeBoundingBox();
    box.union(g.boundingBox!);
  }
  const size = box.getSize(new THREE.Vector3());
  const k = new THREE.Vector3(W / size.x, H / size.y, L / size.z);
  inner.scale.copy(k);
  inner.position.set(-((box.min.x + box.max.x) / 2) * k.x, -box.min.y * k.y, -((box.min.z + box.max.z) / 2) * k.z);

  const out = new THREE.Group();
  out.add(inner);
  out.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return out;
}
