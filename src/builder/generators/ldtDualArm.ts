import * as THREE from 'three';
import { bezier, box, cylinder, placed, rod, roundRect, sweep, Y, yawBox } from './helpers/parts';
import { named, p, type GeneratorCtx } from './types';

/**
 * LUMI LDT52-C024 dual-monitor gas spring arm (sold in India by Jin Office
 * Solutions), built to the datasheet drawing:
 *
 *   post spacing 92 mm · lower arm 170 mm reach (post axis to elbow axis)
 *   forearm 235-290 mm elbow axis to head axis (290 when level)
 *   head axis to VESA face 54 mm · VESA plate 115 mm, holes 75 / 100
 *   VESA centre 255-550 mm above the desk · clamp/grommet 10-45 mm
 *
 * Parts: clamp base (plate with two USB ports on the front, post housing, rear
 * hex-key holder, C-clamp), and per arm: post knuckle, S-shaped cast lower arm
 * with a cable channel underneath, elbow knuckle, gas spring parallelogram
 * forearm (silver links, faceted black top cover, chrome pivot pins, cable clip),
 * head knuckle, tilt clevis with tension screws, rotation hub, quick-release
 * carrier with thumb screw, and the VESA plate.
 *
 * Origin: centre of the posts on the desk surface. -x faces the user, +x is the
 * desk's back edge, -z is the left arm. The VESA plates face -x.
 *
 * Solving: the head knuckle sits `head` behind each VESA plate. The forearm's
 * tilt follows from the plate height, which fixes its horizontal length; the
 * elbow is then where the lower arm's circle meets the forearm's circle. Of the
 * two solutions, the one that keeps the elbow off the wall, behind the monitor,
 * on its own side and within the head's swivel range wins. Anything the real
 * arm cannot do is reported as a warning.
 */
export function ldtDualArm({ params, materials, warn }: GeneratorCtx): THREE.Object3D {
  const frame = named(materials, 'armFrame', { base: '#7d8086', metal: 0.55, rough: 0.38 });
  const cover = named(materials, 'armCover', { base: '#1b1c1f', rough: 0.5 });
  const plateMat = named(materials, 'armPlate', { base: '#c5c8cc', metal: 0.7, rough: 0.32 });
  const chrome = named(materials, 'armChrome', { base: '#d8dadd', metal: 1, rough: 0.18 });
  const rubber = named(materials, 'armRubber', { base: '#121212', rough: 0.85 });
  const cableMat = named(materials, 'cable', { base: '#141414', rough: 0.6 });

  const edge = p(params, 'edge', 0.059);
  const wall = p(params, 'wall', edge + 0.012);
  const ply = p(params, 'ply', 0.018);
  const postGap = p(params, 'postGap', 0.092);
  const r1 = p(params, 'r1', 0.17);
  const l2 = p(params, 'l2', 0.29);
  const head = p(params, 'head', 0.054);
  const headRise = p(params, 'headRise', 0.03);
  const pivotH = p(params, 'pivotH', 0.372);
  const maxTilt = THREE.MathUtils.degToRad(p(params, 'maxTilt', 36));

  const g = new THREE.Group();
  const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

  // ------------------------------------------------------------------ base
  const plateT = 0.017, padT = 0.0015, plateD = 0.13, plateW = 0.17;
  const barT = 0.006;
  const plateTop = padT + plateT;
  const housingH = 0.04, housingD = 0.09, housingW = 0.15;
  const baseTop = plateTop + housingH;
  // The clamp bar hangs behind the desk edge, so the plate's back edge is there.
  const plateX = edge + barT - plateD / 2;
  g.add(box(V(plateX, padT / 2, 0), [plateD - 0.004, padT, plateW - 0.004], rubber, 0.0005));
  g.add(box(V(plateX, padT + plateT / 2, 0), [plateD, plateT, plateW], frame, 0.004));
  g.add(box(V(0, plateTop + housingH / 2 - 0.001, 0), [housingD, housingH + 0.002, housingW], frame, 0.011));
  // USB-A ports on the front of the plate (the XMA-09U kit plugs in here)
  for (const z of [0.022, 0.044]) {
    g.add(box(V(plateX - plateD / 2 - 0.0002, padT + plateT / 2, z), [0.0016, 0.0064, 0.0145], chrome, 0.0005));
    g.add(box(V(plateX - plateD / 2 - 0.0006, padT + plateT / 2, z), [0.0016, 0.0048, 0.0128], rubber, 0.0003));
  }
  // rear tool holder: a hex key in a groove behind each post
  for (const s of [-1, 1]) {
    const kz = s * postGap / 2, kx = housingD / 2 + 0.0018;
    g.add(rod(V(kx, plateTop + 0.006, kz), V(kx, baseTop - 0.003, kz), 0.0021, rubber, 6));
    g.add(rod(V(kx + 0.0005, baseTop - 0.003, kz), V(kx - 0.024, baseTop - 0.003, kz), 0.0021, rubber, 6));
  }
  // C-clamp: bar down the back edge, jaw under the desk with a rubber pad, bolts
  const barX = edge + barT / 2;
  const jawT = 0.006, jawY = -ply - 0.004 - jawT / 2;
  const barBottom = jawY - jawT / 2;
  g.add(box(V(barX, (plateTop + barBottom) / 2, 0), [barT, plateTop - barBottom, 0.07], frame, 0.0015));
  g.add(box(V(edge - 0.04 + barT, jawY, 0), [0.08, jawT, 0.07], frame, 0.0015));
  g.add(box(V(edge - 0.04, -ply - 0.002, 0), [0.07, 0.004, 0.062], rubber, 0.001));
  for (const z of [-0.02, 0.02]) g.add(cylinder(V(edge + barT + 0.0015, plateTop / 2, z), 0.0045, 0.003, chrome, 'x', 6));

  // ------------------------------------------------------------------ arms
  // Each arm is a chain of rigid parts ("bones", see ARM_BONES). They are built
  // in the generator frame at the solved pose, then re-parented under bone
  // groups whose transforms are that pose, so the runtime can drag a monitor
  // and re-solve the chain with the same `solveArm` / `armFrames`.
  const cfg: ArmCfg = { r1, l2, head, headRise, pivotH, maxTilt, wall, baseTop, postGap };
  const sides = [
    { s: -1, t: V(p(params, 'lx', -0.3), p(params, 'ly', 0.33), p(params, 'lz', -0.3)), name: 'left' },
    { s: 1, t: V(p(params, 'rx', -0.3), p(params, 'ry', 0.35), p(params, 'rz', 0.3)), name: 'right' },
  ];
  const rig: ArmRig = { cfg, arms: [] };
  let into: THREE.Object3D = g;
  const add = (o: THREE.Object3D) => into.add(o);

  for (const { s, t: want, name } of sides) {
    const sol = solveArm(cfg, s, want);
    for (const m of sol.clamped) warn(`${name} monitor is ${m}`);
    if (sol.bad.length) warn(`${name} monitor position is not reachable cleanly: ${sol.bad.join('; ')}`);
    const { t, E, dy } = sol;
    const P = V(0, baseTop, s * postGap / 2);
    const K = V(t.x + head, 0, t.z); // head axis (xz)

    const bones = {} as Record<ArmBone, THREE.Object3D>;
    for (const b of ARM_BONES) {
      const bone = new THREE.Group();
      bone.name = `${name}-${b}`;
      bone.userData.movable = true;
      bone.userData.collider = 'none';
      bones[b] = bone;
      g.add(bone);
    }
    // post sleeve ring: stays on the post
    g.add(cylinder(V(P.x, P.y + 0.0015, P.z), knuckleR + 0.0008, 0.003, rubber));
    const channel = buildLowerArm(P, E, bones);
    const forearmCable = buildForearmAndHead(E, K, dy, t, bones);
    into = g;

    // rebase every part onto its bone's rest frame
    const frames = armFrames(cfg, s, sol);
    for (const b of ARM_BONES) {
      const F = frames[b];
      const inv = F.clone().invert();
      for (const c of bones[b].children) c.applyMatrix4(inv);
      F.decompose(bones[b].position, bones[b].quaternion, bones[b].scale);
    }
    rig.arms.push({ s, name, bones, t: t.clone(), E: E.clone() });

    if (p(params, 'cables', 1)) {
      // monitor -> under the forearm -> down the elbow -> inside the lower arm's
      // channel -> behind the base -> down behind the desk's back edge. It bends
      // with the arm: each point belongs to a part, and the cord blends between them.
      const pts: [THREE.Vector3, ArmBone | null][] = [
        ...forearmCable,
        [V(E.x, pivotH - 0.06, E.z).add(channel.back.clone().multiplyScalar(knuckleR + 0.006)), 'lower'],
        ...channel.points.map((q): [THREE.Vector3, ArmBone] => [q, 'lower']),
        [V(P.x, P.y + 0.05, P.z).add(V(knuckleR + 0.008, 0, 0)), null],
        [V(housingD / 2 + 0.008, baseTop + 0.004, s * 0.03), null],
        [V(edge + barT + 0.006, plateTop - 0.002, s * 0.034), null],
        [V(edge + barT + 0.006, -0.06, s * 0.036), null],
        [V(edge + barT + 0.006, -0.45, s * 0.04), null],
      ];
      const curve = new THREE.CatmullRomCurve3(pts.map(([q]) => q), false, 'centripetal');
      const segs = 200, nRad = 8;
      const tube = new THREE.TubeGeometry(curve, segs, 0.0035, nRad, false);
      const boneList: THREE.Object3D[] = [g, ...ARM_BONES.map((b) => bones[b])];
      const boneIdx = (b: ArmBone | null) => (b ? ARM_BONES.indexOf(b) + 1 : 0);
      // arc position of each point (monotonic search along the tube's rings)
      const us: number[] = [];
      const q = new THREE.Vector3();
      let from = 0;
      for (const [pt] of pts) {
        let best = from, bestD = Infinity;
        for (let k = from; k <= segs; k++) {
          const d = curve.getPointAt(k / segs, q).distanceToSquared(pt);
          if (d < bestD) {
            bestD = d;
            best = k;
          }
        }
        us.push(best);
        from = best;
      }
      const count = tube.getAttribute('position').count;
      const idx = new Uint16Array(count * 4);
      const wt = new Float32Array(count * 4);
      for (let v = 0; v < count; v++) {
        const ring = Math.floor(v / (nRad + 1));
        let k = 0;
        while (k < us.length - 2 && us[k + 1] <= ring) k++;
        const span = us[k + 1] - us[k];
        const f = span > 0 ? THREE.MathUtils.clamp((ring - us[k]) / span, 0, 1) : 0;
        idx[v * 4] = boneIdx(pts[k][1]);
        idx[v * 4 + 1] = boneIdx(pts[k + 1][1]);
        wt[v * 4] = 1 - f;
        wt[v * 4 + 1] = f;
      }
      tube.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idx, 4));
      tube.setAttribute('skinWeight', new THREE.Float32BufferAttribute(wt, 4));
      const cable = new THREE.Mesh(tube, cableMat);
      cable.userData.skinBones = boneList;
      cable.userData.movable = true;
      cable.userData.collider = 'none';
      g.add(cable);
    }
  }
  armRigs.set(g, rig);

  function buildLowerArm(P: THREE.Vector3, E: THREE.Vector3, bones: Record<ArmBone, THREE.Object3D>) {
    into = bones.lower;
    const dir = V(E.x - P.x, 0, E.z - P.z).normalize();
    const side = new THREE.Vector3().crossVectors(dir, Y).normalize();
    // post knuckle
    const k0 = P.y + 0.003, k1 = P.y + 0.068;
    add(cylinder(V(P.x, (k0 + k1) / 2, P.z), knuckleR, k1 - k0, frame, 'y', 40));
    add(cylinder(V(P.x, k1 + 0.001, P.z), knuckleR - 0.004, 0.002, frame, 'y', 40));
    dot(V(P.x, k0 + 0.02, P.z), dir.clone().negate(), knuckleR);
    // S-shaped casting: up out of the knuckle, diagonal, up into the elbow
    const y0 = k1 - 0.03, y1 = pivotH - 0.105;
    const at = (u: number, y: number) => V(P.x, y, P.z).addScaledVector(dir, u);
    const path = bezier(at(0, y0), at(0, y0 + 0.085), at(r1, y1 - 0.085), at(r1, y1), 32);
    add(sweep(path, side, roundRect(0.04, 0.038, 0.012), frame));
    // cable channel cover under the diagonal; the cable runs inside it
    const under = (d: number) => path.map((v, i) => {
      const tng = path[Math.min(i + 1, path.length - 1)].clone().sub(path[Math.max(i - 1, 0)]).normalize();
      return v.clone().addScaledVector(new THREE.Vector3().crossVectors(side, tng).normalize(), -d);
    });
    add(sweep(under(0.0185).slice(9, 24), side, roundRect(0.03, 0.006, 0.0025), cover));
    // elbow knuckle, ring
    const e0 = y1 - 0.03, e1 = pivotH - 0.046;
    add(cylinder(V(E.x, (e0 + e1) / 2, E.z), knuckleR - 0.001, e1 - e0, frame, 'y', 40));
    add(cylinder(V(E.x, e1 + 0.002, E.z), knuckleR - 0.0005, 0.004, rubber, 'y', 40));
    dot(V(E.x, e0 + 0.02, E.z), dir, knuckleR - 0.001);
    // cable path, elbow to base, hidden inside the channel
    const points = under(0.011).slice(9, 25).filter((_, i) => i % 3 === 0).reverse();
    return { points, back: dir.clone().negate() };
  }

  function buildForearmAndHead(
    E: THREE.Vector3, K: THREE.Vector3, dy: number, t: THREE.Vector3, bones: Record<ArmBone, THREE.Object3D>,
  ): [THREE.Vector3, ArmBone][] {
    const fd = V(K.x - E.x, 0, K.z - E.z).normalize();
    const side = new THREE.Vector3().crossVectors(fd, Y).normalize();
    const Eu = V(E.x, pivotH, E.z), El = Eu.clone().add(V(0, -linkGap, 0));
    const Fu = V(K.x, pivotH + dy, K.z), Fl = Fu.clone().add(V(0, -linkGap, 0));
    const along = Fu.clone().sub(Eu); // tilted forearm vector
    const ax = along.clone().normalize();
    const up = new THREE.Vector3().crossVectors(side, ax).normalize();

    // end blocks stay upright (parallelogram), with their pivot pins
    const blockH = 0.062;
    const pins = (a: THREE.Vector3) => add(rod(a.clone().addScaledVector(side, -0.026), a.clone().addScaledVector(side, 0.026), 0.0055, chrome, 16));
    into = bones.rear;
    add(yawBox(V(E.x, pivotH - linkGap / 2, E.z), [0.046, blockH, 0.047], fd, frame, 0.012));
    pins(Eu);
    pins(El);
    into = bones.front;
    add(yawBox(V(K.x, pivotH + dy - linkGap / 2, K.z), [0.04, blockH - 0.004, 0.045], fd, frame, 0.011));
    pins(Fu);
    pins(Fl);

    // lower link (silver), with the cable clip under it
    into = bones.link;
    add(beamAlong(El, Fl, 0.034, 0.016, frame));
    const c0 = El.clone().addScaledVector(along, 0.45).addScaledVector(up, -0.014);
    const c1 = El.clone().addScaledVector(along, 0.62).addScaledVector(up, -0.014);
    add(beamAlong(c0, c1, 0.03, 0.005, cover));
    for (const sd of [-1, 1]) {
      add(beamAlong(c0.clone().addScaledVector(side, sd * 0.0135).addScaledVector(up, 0.006),
        c1.clone().addScaledVector(side, sd * 0.0135).addScaledVector(up, 0.006), 0.003, 0.012, cover));
    }

    // upper body and its faceted black top cover: side profile extruded across, chamfered edges
    into = bones.upper;
    add(beamAlong(Eu.clone().addScaledVector(up, 0.004), Fu.clone().addScaledVector(up, 0.004), 0.048, 0.034, frame));
    const len = l2 - 0.05;
    const prof = new THREE.Shape();
    prof.moveTo(0, 0);
    prof.lineTo(len, 0);
    prof.lineTo(len, 0.016);
    prof.lineTo(len - 0.016, 0.026);
    prof.lineTo(0.05, 0.026);
    prof.lineTo(0, 0.01);
    prof.closePath();
    const bev = 0.003, cw = 0.058;
    const coverGeo = new THREE.ExtrudeGeometry(prof, {
      depth: cw - 2 * bev, bevelEnabled: true, bevelThickness: bev, bevelSize: bev, bevelSegments: 1, curveSegments: 1,
    });
    coverGeo.translate(0, 0, -(cw - 2 * bev) / 2);
    const coverAt = Eu.clone().addScaledVector(ax, 0.028).addScaledVector(up, 0.003);
    add(placed(coverGeo, cover, coverAt, ax, up, side)); // ax x up = side

    // gas spring between the links: black body on the lower link, chrome rod
    // on the upper one; the rod runs on into the body as the arm tilts
    const { gs0, gs1 } = gasEnds(El, Eu, along, ax, up);
    const gsMid = gs0.clone().lerp(gs1, 0.58);
    into = bones.gasBody;
    add(rod(gs0, gsMid, 0.0095, rubber, 16));
    into = bones.gasRod;
    add(rod(gsMid.clone().lerp(gs0, 0.35), gs1, 0.0042, chrome, 12));

    // head knuckle (swivel axis) rising out of the front block
    into = bones.head;
    const h0 = Fu.y - 0.01, h1 = t.y + 0.022;
    add(cylinder(V(K.x, (h0 + h1) / 2, K.z), 0.017, h1 - h0, frame, 'y', 36));
    add(cylinder(V(K.x, h1 + 0.0015, K.z), 0.0155, 0.003, cover, 'y', 36));

    // neck to the tilt clevis, tilt pin with tension screws
    const tiltX = t.x + 0.026;
    add(box(V((K.x + tiltX) / 2, t.y, t.z), [K.x - tiltX, 0.03, 0.026], frame, 0.008));
    for (const sd of [-1, 1]) add(box(V(t.x + 0.024, t.y, t.z + sd * 0.0175), [0.03, 0.042, 0.005], frame, 0.0022));
    add(cylinder(V(tiltX, t.y, t.z), 0.011, 0.04, frame, 'z', 24));
    add(cylinder(V(tiltX, t.y, t.z - 0.0215), 0.0068, 0.003, chrome, 'z', 6)); // hex tension screw
    add(cylinder(V(tiltX, t.y, t.z + 0.0215), 0.0062, 0.003, chrome, 'z', 24));

    // rotation hub, quick-release carrier, thumb screw
    add(cylinder(V(t.x + 0.0115, t.y, t.z), 0.024, 0.007, frame, 'x', 40));
    add(box(V(t.x + 0.0055, t.y, t.z), [0.004, 0.084, 0.058], frame, 0.003));
    add(box(V(t.x + 0.0065, t.y + 0.043, t.z), [0.008, 0.006, 0.03], frame, 0.0015)); // hook lip
    add(rod(V(t.x + 0.004, t.y + 0.046, t.z), V(t.x + 0.004, t.y + 0.058, t.z), 0.0022, chrome, 10));
    add(cylinder(V(t.x + 0.004, t.y + 0.062, t.z), 0.0072, 0.009, cover, 'y', 12));

    // VESA plate: outline extruded towards the arm (+x), faces the monitor at x = t.x
    const vesa = new THREE.ExtrudeGeometry(vesaShape(), { depth: 0.0025, bevelEnabled: false, curveSegments: 10 });
    add(placed(vesa, plateMat, V(t.x, t.y, t.z), V(0, 0, -1), V(0, 1, 0), V(1, 0, 0)));

    // cable points from the monitor's ports to under the forearm's rear block
    return [
      [V(t.x - 0.006, t.y - 0.09, t.z), 'head'],
      [V(t.x + 0.022, t.y - 0.08, t.z), 'head'],
      [V(K.x, Fl.y - 0.03, K.z), 'front'],
      [c1.clone().addScaledVector(up, -0.002), 'link'],
      [c0.clone().addScaledVector(up, -0.002), 'link'],
      [V(E.x, El.y - 0.03, E.z).addScaledVector(fd, 0.03), 'rear'],
    ];
  }

  /** Rounded bar from a to b, its height measured in the vertical plane through a-b. */
  function beamAlong(a: THREE.Vector3, b: THREE.Vector3, w: number, h: number, mat: THREE.Material) {
    const x = b.clone().sub(a).normalize();
    const z = new THREE.Vector3().crossVectors(x, Y).normalize();
    const y = new THREE.Vector3().crossVectors(z, x).normalize();
    const m = box(new THREE.Vector3(), [a.distanceTo(b), h, w], mat, Math.min(w, h) * 0.35);
    m.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
    m.position.copy(a).add(b).multiplyScalar(0.5);
    return m;
  }

  /** A small dark screw hole on a knuckle's surface, facing `dir`. */
  function dot(at: THREE.Vector3, dir: THREE.Vector3, r: number) {
    const n = dir.clone().setY(0).normalize();
    add(rod(at.clone().addScaledVector(n, r - 0.0008), at.clone().addScaledVector(n, r + 0.0004), 0.0026, rubber, 8));
  }

  g.traverse((o) => { o.castShadow = o.receiveShadow = true; });
  return g;
}

/** 115 mm VESA plate: concave sides between four lobes, 75/100 holes, two hook slots. */
function vesaShape(): THREE.Shape {
  const H = 0.0575, c = 0.023, dip = 0.017, r = 0.006;
  const sh = new THREE.Shape();
  // counter-clockwise from the bottom side: concave side, then a rounded corner lobe
  sh.moveTo(-H + c, -H);
  sh.quadraticCurveTo(0, -H + 2 * dip, H - c, -H);
  sh.lineTo(H - r, -H); sh.absarc(H - r, -H + r, r, -Math.PI / 2, 0, false); sh.lineTo(H, -H + c);
  sh.quadraticCurveTo(H - 2 * dip, 0, H, H - c);
  sh.lineTo(H, H - r); sh.absarc(H - r, H - r, r, 0, Math.PI / 2, false); sh.lineTo(H - c, H);
  sh.quadraticCurveTo(0, H - 2 * dip, -H + c, H);
  sh.lineTo(-H + r, H); sh.absarc(-H + r, H - r, r, Math.PI / 2, Math.PI, false); sh.lineTo(-H, H - c);
  sh.quadraticCurveTo(-H + 2 * dip, 0, -H, -H + c);
  sh.lineTo(-H, -H + r); sh.absarc(-H + r, -H + r, r, Math.PI, Math.PI * 1.5, false); sh.closePath();
  const sides: [number, number][] = [[1, -1], [1, 1], [-1, 1], [-1, -1]];
  for (const o of [0.0375, 0.05]) {
    for (const [sx, sy] of sides) {
      const hole = new THREE.Path();
      hole.absarc(sx * o, sy * o, 0.0028, 0, Math.PI * 2, true);
      sh.holes.push(hole);
    }
  }
  for (const sx of [-1, 1]) {
    const slot = new THREE.Path();
    const x = sx * 0.014, w = 0.0035, h = 0.024;
    slot.moveTo(x + w, -h);
    slot.absarc(x, h, w, 0, Math.PI, false);
    slot.absarc(x, -h, w, Math.PI, Math.PI * 2, false);
    sh.holes.push(slot);
  }
  return sh;
}

const fmt = (m: number) => `${Math.round(m * 1000)} mm`;

// ---------------------------------------------------------------- rig

/** Parallelogram: upper to lower pivot. */
const linkGap = 0.028;
const knuckleR = 0.021;

/** The arm's rigid parts, in chain order. */
export const ARM_BONES = ['lower', 'rear', 'link', 'upper', 'gasBody', 'gasRod', 'front', 'head'] as const;
export type ArmBone = (typeof ARM_BONES)[number];

export interface ArmCfg {
  r1: number;
  l2: number;
  head: number;
  headRise: number;
  pivotH: number;
  maxTilt: number;
  wall: number;
  baseTop: number;
  postGap: number;
}

export interface ArmRig {
  cfg: ArmCfg;
  /** left (s = -1), then right (s = 1); `t` is the VESA plate centre, `E` the elbow (generator frame). */
  arms: { s: number; name: string; bones: Record<ArmBone, THREE.Object3D>; t: THREE.Vector3; E: THREE.Vector3 }[];
}

/** The rig of each built arm (keyed by the generator's root object). */
export const armRigs = new WeakMap<THREE.Object3D, ArmRig>();

export interface ArmSolution {
  /** VESA plate centre, moved into the arm's reach if it was out of it. */
  t: THREE.Vector3;
  /** Elbow axis (xz; y = 0). */
  E: THREE.Vector3;
  /** Forearm rise from the elbow to the head pivots. */
  dy: number;
  /** How the target was out of reach (then moved into it). */
  clamped: string[];
  /** What the real arm could not do at this pose. */
  bad: string[];
}

/**
 * Solves one arm (s = -1 left, 1 right) for a VESA plate centre `want`
 * (generator frame). The head knuckle sits `head` behind the plate; the
 * forearm's tilt follows from the plate height, which fixes its horizontal
 * length; the elbow is where the lower arm's circle meets the forearm's. Of the
 * two solutions, the one that keeps the elbow off the wall, behind the monitor,
 * on its own side and within the head's swivel range wins (and, when dragging,
 * the one nearer `prevE`, so the arm doesn't flip).
 */
export function solveArm(cfg: ArmCfg, s: number, want: THREE.Vector3, prevE?: THREE.Vector3, stick = 4): ArmSolution {
  const { r1, l2, head, headRise, pivotH, maxTilt, wall, baseTop, postGap } = cfg;
  const t = want.clone();
  const clamped: string[] = [];
  const P = new THREE.Vector3(0, baseTop, (s * postGap) / 2);

  let dy = t.y - headRise - pivotH;
  const dyMax = l2 * Math.sin(maxTilt);
  if (Math.abs(dy) > dyMax) {
    clamped.push(`${dy > 0 ? 'above' : 'below'} the arm's height range ` +
      `(VESA centre ${fmt(t.y)} above the desk; the arm reaches ${fmt(pivotH + headRise - dyMax)}-${fmt(pivotH + headRise + dyMax)})`);
    dy = Math.sign(dy) * dyMax;
    t.y = pivotH + headRise + dy;
  }
  const reach = Math.sqrt(l2 * l2 - dy * dy); // forearm, horizontal

  // elbow: circle(P, r1) ∩ circle(K, reach)
  let ex = t.x + head - P.x, ez = t.z - P.z;
  let D = Math.hypot(ex, ez);
  const dMax = r1 + reach - 1e-5, dMin = Math.abs(r1 - reach) + 1e-5;
  if (D > dMax || D < dMin) {
    clamped.push(`${D > dMax ? 'out of reach' : 'too close to the base'} ` +
      `(head axis ${fmt(D)} from the post; the arm covers ${fmt(dMin)}-${fmt(dMax)} at this height)`);
    const k = (D > dMax ? dMax : dMin) / Math.max(D, 1e-6);
    ex *= k;
    ez *= k;
    D = Math.hypot(ex, ez);
    t.x = P.x + ex - head;
    t.z = P.z + ez;
  }
  const a = (r1 * r1 - reach * reach + D * D) / (2 * D);
  const h = Math.sqrt(Math.max(0, r1 * r1 - a * a));
  const cands: { E: THREE.Vector3; bad: string[]; cost: number }[] = [];
  for (const sg of [-1, 1]) {
    const E = new THREE.Vector3(P.x + (a * ex - sg * h * ez) / D, 0, P.z + (a * ez + sg * h * ex) / D);
    const bad: string[] = [];
    let cost = 0;
    const wallGap = wall - (E.x + knuckleR + 0.002);
    if (wallGap < 0) { bad.push(`the elbow would be ${fmt(-wallGap)} into the wall`); cost += 10 - wallGap * 100; }
    const behind = E.x - knuckleR - t.x;
    if (behind < 0.005) { bad.push(`the elbow would hit the monitor's back (${fmt(0.005 - behind)} short)`); cost += 10 + (0.005 - behind) * 100; }
    if (s * E.z < 0.01) { bad.push('the elbow would cross the other arm'); cost += 10; }
    const fdx = t.x + head - E.x, fdz = t.z - E.z;
    const swivel = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(-fdx / Math.hypot(fdx, fdz), -1, 1)));
    if (swivel > 90) { bad.push(`the head would need ${swivel.toFixed(0)}° of swivel (max 90°)`); cost += 5 + (swivel - 90) / 10; }
    cost += swivel / 180; // prefer the forearm pointing at the screen
    if (prevE) cost += E.distanceTo(prevE) * stick;
    cands.push({ E, bad, cost });
  }
  cands.sort((u, v) => u.cost - v.cost);
  return { t, E: cands[0].E, dy, clamped, bad: cands[0].bad };
}

/** Where the gas spring is fixed on the lower link (gs0) and the upper body (gs1). */
function gasEnds(El: THREE.Vector3, Eu: THREE.Vector3, along: THREE.Vector3, ax: THREE.Vector3, up: THREE.Vector3) {
  return {
    gs0: El.clone().addScaledVector(ax, 0.045).addScaledVector(up, 0.006),
    gs1: Eu.clone().addScaledVector(along, 0.72).addScaledVector(up, -0.006),
  };
}

/** Each bone's frame (generator frame) for a solved pose. */
export function armFrames(cfg: ArmCfg, s: number, sol: ArmSolution): Record<ArmBone, THREE.Matrix4> {
  const { pivotH, head, baseTop, postGap } = cfg;
  const { t, E, dy } = sol;
  const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  const basis = (o: THREE.Vector3, x: THREE.Vector3, y: THREE.Vector3, z: THREE.Vector3) =>
    new THREE.Matrix4().makeBasis(x, y, z).setPosition(o);
  const P = V(0, baseTop, (s * postGap) / 2);
  const K = V(t.x + head, 0, t.z);
  const dir = V(E.x - P.x, 0, E.z - P.z).normalize();
  const fd = V(K.x - E.x, 0, K.z - E.z).normalize();
  const side = new THREE.Vector3().crossVectors(fd, Y).normalize();
  const Eu = V(E.x, pivotH, E.z), El = Eu.clone().add(V(0, -linkGap, 0));
  const Fu = V(K.x, pivotH + dy, K.z);
  const along = Fu.clone().sub(Eu);
  const ax = along.clone().normalize();
  const up = new THREE.Vector3().crossVectors(side, ax).normalize();
  const { gs0, gs1 } = gasEnds(El, Eu, along, ax, up);
  const gx = gs1.clone().sub(gs0).normalize();
  const gy = new THREE.Vector3().crossVectors(side, gx).normalize();
  return {
    lower: basis(P, dir, Y, new THREE.Vector3().crossVectors(dir, Y)),
    rear: basis(Eu, fd, Y, side),
    link: basis(El, ax, up, side),
    upper: basis(Eu, ax, up, side),
    gasBody: basis(gs0, gx, gy, side),
    gasRod: basis(gs1, gx, gy, side),
    front: basis(Fu, fd, Y, side),
    head: new THREE.Matrix4().makeTranslation(t.x, t.y, t.z),
  };
}
