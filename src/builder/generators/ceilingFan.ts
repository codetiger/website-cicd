import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { GeneratorCtx } from './types';
import { named, p } from './types';

/**
 * Ceiling fan modelled after the Atomberg Renesa (BLDC, 3 blades, 1200 mm sweep,
 * Matte Brown & Black). Product photos show:
 *  - A deep, globular black ceiling canopy (widest just under the ceiling, tapering
 *    to a small collar and cap at the bottom) on a slim black downrod
 *  - A compact black motor: a flared bell from the rod down to a short cylindrical
 *    drum, with a shallow domed lens at the bottom carrying six blue speed LEDs
 *  - Three flat, straight matte-brown aluminium blades, constant width, with a
 *    rounded root tab (two pairs of screws) and an angled, rounded tip, mounted
 *    just above the drum top
 *
 * Params: sweep (blade tip diameter), drop (ceiling to the top of the housing),
 * hubR (housing radius), hubH (housing height), pitch (blade angle, degrees),
 * turn (rotation of the blade set about the axis, degrees).
 * Frame: origin on the ceiling at the fan's axis; the fan hangs down -y.
 */
export function ceilingFan({ params, materials }: GeneratorCtx): THREE.Object3D {
  const sweep = p(params, 'sweep', 1.2);
  const drop = p(params, 'drop', 0.28);
  const hubR = p(params, 'hubR', 0.0775);
  const hubH = p(params, 'hubH', 0.112);
  const pitch = THREE.MathUtils.degToRad(p(params, 'pitch', 11));
  const turn = THREE.MathUtils.degToRad(p(params, 'turn', 20));

  const body = named(materials, 'fanBody', { base: '#6a4a3e', rough: 0.62 });
  const accent = named(materials, 'fanAccent', { base: '#242427', rough: 0.5, metal: 0.08 });
  const ring = named(materials, 'fanRing', { base: '#3a3b40', metal: 0.6, rough: 0.3 });
  const lensMat = named(materials, 'fanLens', { base: '#3c3d41', rough: 0.42 });
  const led = named(materials, 'fanLed', { base: '#8fc2ff', emissive: '#3d7dff', emissiveIntensity: 1.6, rough: 0.25 });

  const out = new THREE.Group();
  const add = (m: THREE.Mesh, castShadow = true) => {
    m.castShadow = castShadow;
    m.receiveShadow = true;
    out.add(m);
    return m;
  };
  // LatheGeometry gives outward normals when the profile runs bottom to top, so
  // accept either order and flip descending profiles.
  const lathe = (pts: [number, number][], mat: THREE.Material, segs = 64) => {
    const ordered = pts[0][1] > pts[pts.length - 1][1] ? [...pts].reverse() : pts;
    return add(new THREE.Mesh(new THREE.LatheGeometry(ordered.map(([r, y]) => new THREE.Vector2(r, y)), segs), mat));
  };

  const rodR = 0.0095;

  // 1. Ceiling canopy: a deep black globe, widest a little below the ceiling,
  //    closing in to a small collar and cap where the downrod enters.
  const canopyR = 0.0725;
  const globeCy = -0.35 * canopyR; // sphere centre, giving a bulged globe
  const globeBottomY = globeCy - 0.968 * canopyR;
  // Start just above the ceiling plane so there is no light gap and no z-fighting.
  const canopyPts: [number, number][] = [
    [0.001, 0.0005],
    [0.937 * canopyR, 0.0005],
  ];
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;
    const y = -0.0015 - (-globeBottomY - 0.0015) * t;
    const r = canopyR * Math.sqrt(Math.max(0, 1 - ((y - globeCy) / canopyR) ** 2));
    canopyPts.push([Math.max(0.001, r), y]);
  }
  canopyPts.push([0.0172, globeBottomY - 0.0005]);
  canopyPts.push([0.019, globeBottomY - 0.0035]); // collar flange
  canopyPts.push([0.019, globeBottomY - 0.0115]);
  canopyPts.push([0.0155, globeBottomY - 0.014]);
  canopyPts.push([rodR + 0.0006, globeBottomY - 0.015]);
  lathe(canopyPts, accent);

  // 2. Slim downrod.
  const rodTop = -0.109;
  const rodBot = -drop + 0.006;
  const rod = add(new THREE.Mesh(new THREE.CylinderGeometry(rodR, rodR, Math.max(0.04, rodTop - rodBot), 24), accent));
  rod.position.y = (rodTop + rodBot) / 2;

  // 3. Motor housing. The top of the housing sits at -drop.
  const top = -drop;
  const bellH = hubH * 0.31; // flared bell from rod to drum
  const drumTop = top - bellH;
  const drumBot = top - hubH * 0.86;
  const lensBot = top - hubH;

  // Flared bell: a narrow cuff at the rod opening out smoothly to the drum rim.
  const bellPts: [number, number][] = [
    [rodR + 0.004, top + 0.003],
    [0.0185, top - 0.001],
    [0.019, top - 0.007],
    [0.0182, top - 0.0095],
  ];
  for (let i = 1; i <= 10; i++) {
    const t = i / 10;
    const r = 0.0182 + (hubR - 0.003 - 0.0182) * Math.pow(t, 0.7);
    bellPts.push([r, top - 0.0095 - (bellH - 0.0095) * t]);
  }
  lathe(bellPts, accent);

  // Drum: short cylinder with a softly rounded top rim, a fine seam groove under
  // it, and straight sides.
  lathe(
    [
      [hubR - 0.007, drumTop + 0.002],
      [hubR - 0.002, drumTop + 0.0006],
      [hubR, drumTop - 0.0032],
      [hubR, drumTop - 0.0085],
      [hubR - 0.0022, drumTop - 0.0105], // seam groove
      [hubR - 0.0022, drumTop - 0.0135],
      [hubR, drumTop - 0.0155],
      [hubR, drumBot],
      [hubR - 0.0015, drumBot - 0.0015],
    ],
    accent,
  );

  // Seam ring where the drum meets the domed lens.
  lathe(
    [
      [hubR - 0.0015, drumBot - 0.0015],
      [hubR - 0.004, drumBot - 0.004],
      [hubR - 0.009, drumBot - 0.0045],
    ],
    ring,
  );

  // Domed bottom lens (front face of the LED indicator).
  const lensR = hubR - 0.009;
  const lensRimY = drumBot - 0.0035;
  const lensPts: [number, number][] = [];
  for (let i = 0; i <= 10; i++) {
    const t = i / 10;
    const r = Math.max(0.001, lensR * t);
    const y = lensRimY - (lensRimY - lensBot) * Math.sqrt(Math.max(0, 1 - t * t));
    lensPts.push([r, y]);
  }
  lathe(lensPts, lensMat);

  // 4. Six blue speed-indicator LEDs in a ring on the lens.
  const ledRing = 0.0225;
  const lensAt = (r: number) => {
    const t = Math.min(1, r / lensR);
    return lensRimY - (lensRimY - lensBot) * Math.sqrt(Math.max(0, 1 - t * t));
  };
  // Each dot has its own material (fanLed0..5) so the viewer can light as many
  // as the speed step; that also keeps them out of the static merge.
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2 + Math.PI / 6;
    const lx = Math.cos(a) * ledRing;
    const lz = Math.sin(a) * ledRing;
    const dotMat = led.clone();
    dotMat.name = `fanLed${k}`;
    materials.adopt(dotMat);
    const dot = add(new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 0.0012, 14), dotMat), false);
    dot.name = `fanLed${k}`;
    dot.position.set(lx, lensAt(ledRing) - 0.0004, lz);
  }

  // 5. Three flat matte-brown blades with rounded root tabs and angled tips.
  const R = sweep / 2;
  const r0 = hubR - 0.014;
  const chord = 0.1;
  const tipCut = 0.028; // angled tip: the leading corner is longer than the trailing one
  const yBlade = drumTop + 0.0025;

  // Helper: a polygon with rounded corners, for the blade planform.
  const roundedShape = (pts: THREE.Vector2[], radii: number[]) => {
    const s = new THREE.Shape();
    const n = pts.length;
    const starts: THREE.Vector2[] = [];
    const ends: THREE.Vector2[] = [];
    for (let i = 0; i < n; i++) {
      const P = pts[i];
      const A = pts[(i - 1 + n) % n];
      const B = pts[(i + 1) % n];
      const u = P.clone().sub(A).normalize();
      const v = B.clone().sub(P).normalize();
      const r = radii[i];
      starts.push(P.clone().addScaledVector(u, -Math.min(r, P.distanceTo(A) * 0.45)));
      ends.push(P.clone().addScaledVector(v, Math.min(r, B.distanceTo(P) * 0.45)));
    }
    s.moveTo(starts[0].x, starts[0].y);
    for (let i = 0; i < n; i++) {
      s.quadraticCurveTo(pts[i].x, pts[i].y, ends[i].x, ends[i].y);
      s.lineTo(starts[(i + 1) % n].x, starts[(i + 1) % n].y);
    }
    s.closePath();
    return s;
  };

  // Shape coords: x = outward from the axis, y = chord (becomes -z after the rotate).
  const plan = roundedShape(
    [
      new THREE.Vector2(r0, -chord / 2),
      new THREE.Vector2(R - tipCut, -chord / 2),
      new THREE.Vector2(R, chord / 2),
      new THREE.Vector2(r0, chord / 2),
    ],
    [0.028, 0.018, 0.018, 0.028],
  );
  const bladeT = 0.0032;
  const bladeGeo = new THREE.ExtrudeGeometry(plan, {
    depth: bladeT,
    bevelEnabled: true,
    bevelThickness: 0.0006,
    bevelSize: 0.0007,
    bevelSegments: 1,
    curveSegments: 10,
  });
  bladeGeo.translate(0, 0, -bladeT / 2);
  bladeGeo.rotateX(-Math.PI / 2);

  // Two pairs of screw heads on each blade root.
  const screwGeo = new THREE.CylinderGeometry(0.0031, 0.0031, 0.0012, 10);

  // The three blades are one rigid rotor so a future on/off switch can spin
  // them. Keep the rotor out of the static merge (`userData.animated`) and
  // merge its three arms into two meshes here, so it still costs two draws.
  const rotor = new THREE.Group();
  rotor.name = 'fanRotor';
  rotor.userData.animated = true;
  const bladeParts: THREE.BufferGeometry[] = [];
  const screwParts: THREE.BufferGeometry[] = [];
  for (let k = 0; k < 3; k++) {
    const arm = new THREE.Matrix4()
      .makeTranslation(0, yBlade, 0)
      .multiply(new THREE.Matrix4().makeRotationY(turn + (k * Math.PI * 2) / 3))
      .multiply(new THREE.Matrix4().makeRotationX(pitch));
    bladeParts.push(bladeGeo.clone().applyMatrix4(arm));
    for (const sx of [0.092, 0.128]) {
      for (const sz of [-0.022, 0.022]) {
        const at = arm.clone().multiply(new THREE.Matrix4().makeTranslation(sx, bladeT / 2 + 0.0004, sz));
        screwParts.push(screwGeo.clone().applyMatrix4(at));
      }
    }
  }
  const blades = mergeGeometries(bladeParts, false);
  const screws = mergeGeometries(screwParts, false);
  for (const g of [...bladeParts, ...screwParts]) g.dispose();
  bladeGeo.dispose();
  screwGeo.dispose();
  if (!blades || !screws) throw new Error('could not merge the fan rotor geometry');

  const bladeMesh = new THREE.Mesh(blades, body);
  bladeMesh.castShadow = true;
  bladeMesh.receiveShadow = true;
  rotor.add(bladeMesh);
  const screwMesh = new THREE.Mesh(screws, accent);
  screwMesh.receiveShadow = true;
  rotor.add(screwMesh);
  out.add(rotor);

  return out;
}
