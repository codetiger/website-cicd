import * as THREE from 'three';
import type { GeneratorCtx } from './types';
import { named, p } from './types';
import { bezier, box, cylinder, placed, rod, sweep } from './helpers/parts';
import { interp, type Pt } from './helpers/loft';
import { clustered, cornerInset, ensureOutward, loftRings, sheet, spow, squircle } from './helpers/rings';

/**
 * The Sleep Company Stylux ergonomic office chair (high back, Black & Grey).
 *
 * Sizes from the product's dimension chart: headrest 24 x 15 cm, backrest
 * 46 cm wide x 56 cm high, arms 62 cm outside to outside, arm pads 24 x 9 cm,
 * seat 51 cm wide x 48 cm deep, seat height 43-49 cm (Class 4 gas lift),
 * wheelbase 64 cm, 60 mm casters, recline 90-120 degrees.
 *
 * Shapes traced from the product photos (front, back, side, three-quarter):
 *  - light grey nylon back frame, a trapezoid that narrows from 46 cm at the top
 *    to about 36 cm over its lower half, bowed in plan (sides forward), with a
 *    side profile that bulges forward at the lumbar and leans back at the top;
 *    grey woven mesh stretched inside it (see-through);
 *  - on the back: a lower cover with a small dark mesh window, the SpinePro
 *    lumbar unit (wings, spine and a round knob) and the headrest sleeve; in
 *    front, a mesh-covered lumbar cushion;
 *  - a curved headrest: grey mesh cushion with a concave front in a white
 *    shell that narrows to a neck, on a stem down into the sleeve;
 *  - a J-shaped grey bracket from the bottom of the back forward under the seat;
 *  - a thick black fabric seat cushion (SmartGRID inside) with rounded front
 *    corners, a slight dish and a waterfall front edge, on a black pan;
 *  - black 4D arms: a bracket under the seat bending up into a post that leans
 *    forward, a support block and a flat pad;
 *  - black tilt mechanism with the height lever on the sitter's right and the
 *    recline lock knob on the left, a black gas lift with a dust collar;
 *  - a polished chrome five-star base (tapering legs with rounded tips) and
 *    black twin-wheel casters, each swivelled at random.
 *
 * Params: seatH (seat top above the floor), recline (degrees past upright,
 * 0-30), headLift (headrest raised above its lowest setting), armH (arm pad top
 * above the seat), and the chart sizes seatW, seatD, backW, backH, headW,
 * headH, armSpan, padL, padW, baseD, caster.
 * Frame: origin on the floor at the gas lift axis; the sitter faces +z,
 * +x = the sitter's left. Children `base` (hub, star, casters) and `swivel`
 * (the rest) are movable, so the room's physics can roll and turn them.
 */

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const X = V(1, 0, 0);

export function styluxChair({ params, materials, rng, warn }: GeneratorCtx): THREE.Object3D {
  const S = p(params, 'seatH', 0.46);
  const recline = p(params, 'recline', 0);
  const headLift = p(params, 'headLift', 0);
  const armH = p(params, 'armH', 0.19);
  const seatW = p(params, 'seatW', 0.51);
  const seatD = p(params, 'seatD', 0.48);
  const backW = p(params, 'backW', 0.46);
  const backH = p(params, 'backH', 0.56);
  const headW = p(params, 'headW', 0.24);
  const headH = p(params, 'headH', 0.15);
  const armSpan = p(params, 'armSpan', 0.62);
  const padL = p(params, 'padL', 0.24);
  const padW = p(params, 'padW', 0.09);
  const baseD = p(params, 'baseD', 0.64);
  const casterD = p(params, 'caster', 0.06);

  if (S < 0.43 - 1e-6 || S > 0.49 + 1e-6) warn(`seat height ${(S * 100).toFixed(1)} cm is outside the gas lift's 43-49 cm range`);
  if (recline < 0 || recline > 30) warn(`recline ${recline}° is outside the mechanism's 0-30° (90-120°) range`);
  if (headLift < 0 || headLift > 0.08) warn(`headLift ${(headLift * 100).toFixed(1)} cm is outside 0-8 cm (114-120 cm overall height)`);

  const frameMat = named(materials, 'chairFrame', { base: '#d8d9db', rough: 0.45 });
  const meshMat = (named(materials, 'chairMesh', { base: '#c8cacc', rough: 0.85 }) as THREE.MeshStandardMaterial).clone();
  meshMat.alphaMap = weave();
  meshMat.transparent = true;
  meshMat.depthWrite = false;
  meshMat.side = THREE.DoubleSide;
  materials.adopt(meshMat);
  const meshDark = named(materials, 'chairMeshDark', { base: '#8e9194', rough: 0.85 });
  const padMat = named(materials, 'chairPad', { base: '#c2c4c7', rough: 0.9 });
  const seatMat = named(materials, 'chairSeat', { base: '#1b1b1d', rough: 0.9 });
  const nylon = named(materials, 'chairNylon', { base: '#1d1d1f', rough: 0.55 });
  const armPad = named(materials, 'chairArmPad', { base: '#18181a', rough: 0.7 });
  const chrome = named(materials, 'chairChrome', { base: '#e6e8ea', metal: 1, rough: 0.18 });
  const liftMat = named(materials, 'chairLift', { base: '#121214', rough: 0.3, metal: 0.2 });
  const casterMat = named(materials, 'chairCaster', { base: '#141416', rough: 0.5 });

  // Two rigid parts, so the chair can roll and swivel at runtime: `base` (hub,
  // star and casters) and `swivel` (gas lift and everything above it), which
  // turns about the gas lift axis (y through the origin).
  const out = new THREE.Group();
  const baseG = new THREE.Group();
  baseG.name = 'base';
  const swivel = new THREE.Group();
  swivel.name = 'swivel';
  baseG.userData.movable = swivel.userData.movable = true;
  out.add(baseG, swivel);
  const add = (m: THREE.Object3D, parent: THREE.Object3D = swivel) => {
    parent.add(m);
    return m;
  };
  const solid = (g: THREE.BufferGeometry, m: THREE.Material, parent: THREE.Object3D = swivel) => add(new THREE.Mesh(g, m), parent) as THREE.Mesh;

  // ------------------------------------------------------------------ seat
  // Seat centre a little ahead of the gas lift (side photo); cushion 8.5 cm on a pan.
  const seatZ = 0.015;
  const zr = seatZ - seatD / 2; // seat rear edge
  const cushionT = 0.085;
  const slab = (
    c: THREE.Vector3, a: number, b: number, df: number, dr: number, eF: number, eR: number, eV: number,
    deform?: (rx: number, rz: number, up: number) => number,
  ) => {
    const rings: THREE.Vector3[][] = [];
    const nPhi = 28, nTh = 72;
    for (let j = 0; j <= nPhi; j++) {
      const ph = -Math.PI / 2 + (Math.PI * j) / nPhi;
      const cv = spow(Math.cos(ph), eV), sv = spow(Math.sin(ph), eV);
      const ring: THREE.Vector3[] = [];
      for (let i = 0; i < nTh; i++) {
        const th = (2 * Math.PI * i) / nTh;
        const front = Math.sin(th) >= 0;
        const e = front ? eF : eR, d = front ? df : dr;
        const x = a * cv * spow(Math.cos(th), e);
        const z = d * cv * spow(Math.sin(th), e);
        const y = b * sv + (deform ? deform(x / a, z / d, sv) : 0);
        ring.push(V(c.x + x, c.y + y, c.z + z));
      }
      rings.push(ring);
    }
    return loftRings(rings);
  };
  // Squarish plan with rounder front corners, softly rounded edges; the top
  // dishes slightly, rolls down at the front (waterfall) and rises a little at the back.
  solid(
    slab(V(0, S - cushionT / 2, seatZ), seatW / 2, cushionT / 2, seatD / 2, seatD / 2, 0.42, 0.3, 0.32, (rx, rz, up) =>
      up <= 0 ? 0 : up * (-0.008 * (1 - rx * rx) * (1 - rz * rz) - 0.009 * Math.pow(Math.max(0, rz), 4) + 0.006 * Math.pow(Math.max(0, -rz), 2)),
    ),
    seatMat,
  );
  solid(slab(V(0, S - cushionT - 0.005, seatZ - 0.005), seatW / 2 - 0.018, 0.0075, seatD / 2 - 0.02, seatD / 2 - 0.02, 0.4, 0.4, 0.5), nylon);

  // ------------------------------------------------------------- mechanism
  const mechBot = S - 0.135;
  add(box(V(0, S - 0.1, 0), [0.24, 0.008, 0.3], nylon, 0.003)); // seat plate
  add(box(V(0, S - 0.116, -0.01), [0.17, 0.038, 0.22], nylon, 0.008)); // tilt housing
  add(box(V(0, S - 0.122, 0.09), [0.09, 0.03, 0.06], nylon, 0.01)); // front nose
  // Height lever, sitter's right: a rod out to a flat paddle.
  add(rod(V(-0.085, S - 0.118, -0.03), V(-0.2, S - 0.124, -0.05), 0.005, nylon));
  const paddle = box(V(-0.235, S - 0.126, -0.056), [0.075, 0.007, 0.024], nylon, 0.003);
  paddle.rotation.y = -0.17;
  add(paddle);
  // Recline lock, sitter's left: a rod to a knob angled down and forward.
  const lockA = V(0.152, S - 0.122, 0.055);
  add(rod(V(0.085, S - 0.118, 0.03), lockA, 0.005, nylon));
  add(rod(lockA, lockA.clone().add(V(0, -0.042, 0.035)), 0.013, nylon));

  // --------------------------------------------------------- gas lift, base
  add(cylinder(V(0, 0.1375, 0), 0.024, 0.125, liftMat)); // body, through the hub
  add(cylinder(V(0, 0.2025, 0), 0.028, 0.025, liftMat)); // dust collar
  add(cylinder(V(0, (0.215 + mechBot) / 2, 0), 0.0145, Math.max(0.01, mechBot - 0.215), liftMat)); // piston
  const hub = new THREE.LatheGeometry(
    ([[0.026, 0.112], [0.044, 0.112], [0.05, 0.118], [0.05, 0.158], [0.046, 0.166], [0.026, 0.166]] as const).map(([r, y]) => new THREE.Vector2(r, y)),
    48,
  );
  solid(hub, chrome, baseG);

  const rTip = baseD / 2 - 0.05;
  const legTop = (t: number) => 0.162 - 0.054 * t + 0.006 * Math.sin(Math.PI * t);
  const legH = (t: number) => 0.036 - 0.014 * t;
  const legW = (t: number) => 0.05 - 0.016 * t;
  const tipBottom = legTop(1) - legH(1);
  const wr = casterD / 2;
  for (let k = 0; k < 5; k++) {
    const al = (2 * Math.PI * k) / 5; // one leg straight ahead
    const d = V(Math.sin(al), 0, Math.cos(al));
    const sd = V(Math.cos(al), 0, -Math.sin(al));
    const ring = (r: number, t: number, sc: number) =>
      squircle(24, (legW(t) / 2) * sc, (legH(t) / 2) * sc, 0.45).map(([a, b]) =>
        d.clone().multiplyScalar(r).addScaledVector(sd, a).add(V(0, legTop(t) - legH(t) / 2 + b, 0)),
      );
    const rings = [ring(0.02, 0, 0)];
    for (let i = 0; i <= 20; i++) {
      const t = i / 20;
      rings.push(ring(0.025 + (rTip - 0.025) * t, t, 1));
    }
    for (let i = 1; i <= 6; i++) {
      const a = (Math.PI / 2) * (i / 6); // rounded nose past the caster
      rings.push(ring(rTip + 0.02 * Math.sin(a), 1, Math.cos(a)));
    }
    solid(loftRings(rings), chrome, baseG);

    // Twin-wheel caster: socket, body, hood over two wheels trailing behind the stem.
    const c = new THREE.Group();
    c.position.copy(d.clone().multiplyScalar(rTip));
    c.rotation.y = rng() * Math.PI * 2;
    const trail = -0.025;
    add(cylinder(V(0, (wr * 2.4 + tipBottom + 0.002) / 2, 0), 0.012, tipBottom + 0.002 - wr * 2.4, casterMat), c);
    add(box(V(0, wr * 2.05, trail / 2), [0.026, 0.024, 0.042], casterMat, 0.006), c);
    const hood = new THREE.CylinderGeometry(wr + 0.004, wr + 0.004, 0.026, 24, 1, false, 0, Math.PI);
    hood.rotateZ(Math.PI / 2);
    hood.translate(0, wr, trail);
    solid(hood, casterMat, c);
    for (const sx of [-1, 1]) {
      add(cylinder(V(sx * 0.0215, wr, trail), wr, 0.016, casterMat, 'x', 28), c);
      add(cylinder(V(sx * 0.0302, wr, trail), wr * 0.4, 0.0018, liftMat, 'x', 20), c);
    }
    add(c, baseG);
  }

  // ----------------------------------------------------------------- back
  // Built upright in chair coordinates, then turned about the mechanism's rear
  // pivot by `recline`. The back is a surface F(x, v): v = 0 bottom .. 1 top.
  const pivot = V(0, S - 0.122, -0.09);
  const backPivot = new THREE.Group();
  backPivot.position.copy(pivot);
  backPivot.rotation.x = -THREE.MathUtils.degToRad(recline);
  const back = new THREE.Group();
  back.position.copy(pivot).negate();
  backPivot.add(back);
  swivel.add(backPivot);

  const kH = backH / 0.573, kW = backW / 0.46;
  const yb = -0.103 * kH; // bottom of the back below the seat top
  // Side profile, traced from the side photo: front edge of the side rails,
  // (height above the seat top, forward of the seat's rear edge).
  const sideZ: Pt[] = ([[-0.103, -0.047], [0, -0.022], [0.138, 0.046], [0.267, 0.022], [0.397, -0.013], [0.47, -0.043]] as Pt[]).map(([y, z]) => [y * kH, z]);
  // Half width, traced from the back photo: 46 cm at the top narrowing to 36 cm.
  const widthAt: Pt[] = ([[0, 0.18], [0.4, 0.18], [0.72, 0.207], [1, 0.23]] as Pt[]).map(([v, w]) => [v, w * kW]);
  const bow = 0.03; // centre sits this far behind the side rails (curved in plan)
  const rTopC = 0.04, rBotC = 0.06;
  const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
  const hw = (v: number) => interp(widthAt, v) - Math.max(cornerInset((1 - v) * backH, rTopC), cornerInset(v * backH, rBotC));
  const F = (x: number, v: number) => {
    const y = yb + v * backH;
    const q = Math.min(1, Math.abs(x) / hw(clamp01(v)));
    return V(x, S + y, zr + interp(sideZ, y) - 0.015 - bow * (1 - q * q));
  };
  const N = (x: number, v: number) => {
    const e = 1e-3;
    const fx = F(x + e, v).sub(F(x - e, v));
    const fv = F(x, clamp01(v + e)).sub(F(x, clamp01(v - e)));
    return fx.cross(fv).normalize(); // points forward, towards the sitter
  };

  // Frame rail round the outline (mesh edge at the rail's centre).
  const loop: [number, number][] = [];
  const vs = clustered(48);
  for (const v of vs) loop.push([-hw(v), v]);
  for (const s of clustered(16).slice(1, -1)) loop.push([-hw(1) + 2 * hw(1) * s, 1]);
  for (const v of [...vs].reverse()) loop.push([hw(v), v]);
  for (const s of clustered(12).slice(1, -1)) loop.push([hw(0) - 2 * hw(0) * s, 0]);
  const railProfile = squircle(16, 0.014, 0.015, 0.5);
  const railRings = loop.map(([x, v], i) => {
    const P = F(x, v);
    const [xp, vp] = loop[(i - 1 + loop.length) % loop.length];
    const [xn, vn] = loop[(i + 1) % loop.length];
    const T = F(xn, vn).sub(F(xp, vp)).normalize();
    const B = T.clone().cross(N(x, v)).normalize();
    const Nn = B.clone().cross(T).normalize();
    return railProfile.map(([a, b]) => P.clone().addScaledVector(B, a).addScaledVector(Nn, b));
  });
  solid(loftRings(railRings, { closed: true }), frameMat, back);

  // Woven mesh: a double-sided see-through sheet, 7 mm weave repeat.
  const cl = (t: number) => 0.5 - 0.5 * Math.cos(Math.PI * t);
  const meshGeo = sheet(
    40, 56,
    (s, t) => F((2 * s - 1) * hw(cl(t)), cl(t)),
    (s, t) => [((2 * s - 1) * hw(cl(t))) / 0.007, (cl(t) * backH) / 0.007],
  );
  const mesh = solid(meshGeo, meshMat, back);
  mesh.castShadow = false;

  // Curved plates on the back surface, between offsets off0 and off1 along the
  // surface normal (negative = behind the mesh). `half` gives the half width at
  // (t, v); `pillow` rounds the off1 face down to the edges (cushions).
  type Plate = {
    cx?: number; half: (t: number, v: number) => number; v0: number | ((s: number) => number); v1: number;
    off0: number; off1: number; pillow?: boolean; nu?: number; nv?: number;
  };
  const plate = ({ cx = 0, half, v0, v1, off0, off1, pillow, nu = 20, nv = 14 }: Plate) => {
    const ss = clustered(nu, -1, 1);
    const rings = clustered(nv).map((t) => {
      const front: THREE.Vector3[] = [], rear: THREE.Vector3[] = [];
      for (const s of ss) {
        const vb = typeof v0 === 'number' ? v0 : v0(s);
        const v = vb + t * (v1 - vb);
        const x = cx + s * half(t, v);
        const P = F(x, v), n = N(x, v);
        let o1 = off1;
        if (pillow) {
          const e = Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(s), 6))) * Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(2 * t - 1), 6)));
          o1 = off0 + (off1 - off0) * (0.3 + 0.7 * e);
        }
        front.push(P.clone().addScaledVector(n, o1));
        rear.push(P.clone().addScaledVector(n, off0));
      }
      return [...front, ...rear.reverse()];
    });
    return loftRings(rings, { start: 'strip', end: 'strip' });
  };
  /** Half width w with rounded corners of radius r at both ends of v0..v1. */
  const rounded = (w: number, v0: number, v1: number, r: number) => (t: number) =>
    w - Math.max(cornerInset((1 - t) * (v1 - v0) * backH, r), cornerInset(t * (v1 - v0) * backH, r));

  // Lower cover on the back, the full width up to 35% of the height, with a
  // small dark mesh window (straight top, curved bottom).
  solid(plate({ half: (_t, v) => hw(v) - 0.002, v0: 0, v1: 0.35, off0: -0.03, off1: -0.014, nu: 24, nv: 12 }), frameMat, back);
  solid(plate({ half: () => 0.125 * kW, v0: (s) => 0.12 + 0.04 * s * s, v1: 0.253, off0: -0.0318, off1: -0.0302, nv: 6 }), meshDark, back);
  // SpinePro lumbar unit on the back: wings, spine, round knob with a bright ring.
  solid(plate({ half: rounded(0.135 * kW, 0.36, 0.556, 0.03), v0: 0.36, v1: 0.556, off0: -0.042, off1: -0.03 }), frameMat, back);
  solid(plate({ half: rounded(0.035, 0.3, 0.6, 0.015), v0: 0.3, v1: 0.6, off0: -0.052, off1: -0.03, nu: 10 }), frameMat, back);
  {
    const n = N(0, 0.42).negate(); // knob axis, pointing back
    const z = X.clone().cross(n).normalize();
    const xb = n.clone().cross(z).normalize();
    const c0 = F(0, 0.42).addScaledVector(n, 0.056);
    add(placed(new THREE.CylinderGeometry(0.019, 0.019, 0.01, 32), frameMat, c0, xb, n, z), back);
    const ring = placed(new THREE.TorusGeometry(0.019, 0.0032, 10, 40), chrome, c0.clone().addScaledVector(n, 0.004), xb, z.clone().negate(), n);
    add(ring, back);
  }
  // Mesh-covered lumbar cushion in front of the mesh.
  solid(plate({ half: rounded(0.14 * kW, 0.31, 0.52, 0.04), v0: 0.31, v1: 0.52, off0: 0.012, off1: 0.045, pillow: true }), padMat, back);
  // Headrest sleeve, top centre on the back (shows through the mesh from the front).
  solid(plate({ half: rounded(0.035, 0.8, 0.96, 0.008), v0: 0.8, v1: 0.96, off0: -0.042, off1: -0.016, nu: 10, nv: 8 }), frameMat, back);

  // J bracket: from inside the bottom of the back, down and forward under the seat to the mechanism.
  {
    const p0 = F(0, 0.07).addScaledVector(N(0, 0.07), -0.022);
    const path = bezier(p0, p0.clone().add(V(0, -0.06, 0)), V(0, S - 0.125, zr + 0.02), V(0, S - 0.122, -0.08), 24);
    const j = sweep(path, X, squircle(20, 0.07, 0.013, 0.5), frameMat);
    ensureOutward(j.geometry);
    add(j, back);
  }

  // Headrest: curved mesh cushion (concave front) in a shell that narrows to a
  // neck, tilted slightly forward, on a stem into the sleeve.
  {
    const top = F(0, 1);
    const up0 = top.clone().sub(F(0, 0.98)).normalize();
    const n0 = N(0, 0.999);
    const tilt = THREE.MathUtils.degToRad(10);
    const U = up0.clone().multiplyScalar(Math.cos(tilt)).addScaledVector(n0, Math.sin(tilt)).normalize();
    const Fw = X.clone().cross(U).normalize();
    const O = top.clone().addScaledVector(up0, headLift + 0.012).addScaledVector(n0, 0.028);
    const at = (x: number, y: number, z: number) => O.clone().addScaledVector(X, x).addScaledVector(U, y).addScaledVector(Fw, z);
    const surf = (x: number, y: number) => (x * x) / (2 * 0.28) + 1.2 * (y - 0.075) * (y - 0.075);
    const head = (half: (t: number) => number, h: number, y0: number, o0: number, o1: number, pillow: boolean) => {
      const ss = clustered(20, -1, 1);
      const rings = clustered(16).map((t) => {
        const front: THREE.Vector3[] = [], rear: THREE.Vector3[] = [];
        for (const s of ss) {
          const x = s * half(t);
          const y = y0 + t * (h - 0.012 * (1 - s * s)); // top edge dips a little in the middle
          const z = surf(x, y);
          let f = o1;
          if (pillow) {
            const e = Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(s), 6))) * Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(2 * t - 1), 6)));
            f = o0 + (o1 - o0) * (0.3 + 0.7 * e);
          }
          front.push(at(x, y, z + f));
          rear.push(at(x, y, z + o0));
        }
        return [...front, ...rear.reverse()];
      });
      return loftRings(rings, { start: 'strip', end: 'strip' });
    };
    const cushion = (t: number) => headW / 2 - Math.max(cornerInset((1 - t) * headH, 0.035), cornerInset(t * headH, 0.05));
    solid(head(cushion, headH, 0, 0.004, 0.042, true), padMat, back);
    const shellW: Pt[] = [[0, 0.045], [0.3, 0.095], [0.6, (headW / 2) + 0.004], [1, headW / 2 + 0.004]];
    const shell = (t: number) => interp(shellW, t) - cornerInset((1 - t) * (headH + 0.015), 0.045);
    solid(head(shell, headH + 0.015, -0.008, -0.012, 0.004, false), frameMat, back);
    // Stem from the shell's neck down into the sleeve.
    const a = at(0, 0.03, surf(0, 0.03) - 0.012);
    const b = F(0, 0.9).addScaledVector(N(0, 0.9), -0.03);
    const dir = b.clone().sub(a);
    const len = dir.length();
    dir.normalize();
    const zz = X.clone().cross(dir).normalize();
    const xx = dir.clone().cross(zz).normalize();
    add(placed(new THREE.BoxGeometry(0.032, len, 0.011), frameMat, a.clone().add(b).multiplyScalar(0.5), xx, dir, zz), back);
  }

  // ----------------------------------------------------------------- arms
  // 4D arms: bracket under the seat bending up into a post that leans forward,
  // a support block and a flat pad; pads 62 cm across the outside.
  const px = armSpan / 2 - padW / 2 + 0.004;
  for (const sg of [-1, 1]) {
    const a0 = V(sg * 0.07, S - 0.113, -0.03), a1 = V(sg * 0.2, S - 0.113, -0.03);
    const a2 = V(sg * px, S - 0.055, -0.034), a3 = V(sg * px, S + armH - 0.036, 0);
    const path: THREE.Vector3[] = [];
    for (let i = 0; i < 6; i++) path.push(a0.clone().lerp(a1, i / 6));
    path.push(...bezier(a1, a1.clone().add(V(sg * 0.05, 0, 0)), a2.clone().add(V(0, -0.035, 0)), a2, 12));
    for (let i = 1; i <= 8; i++) path.push(a2.clone().lerp(a3, i / 8));
    const arm = sweep(path, V(0, 0, 1), squircle(16, 0.022, 0.016, 0.5), nylon);
    ensureOutward(arm.geometry);
    add(arm);
    add(box(V(sg * px, S + armH - 0.036, 0.004), [0.052, 0.024, 0.11], nylon, 0.006));
    add(box(V(sg * px, S + armH - 0.013, 0.01), [padW, 0.026, padL], armPad, 0.011));
  }

  out.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) {
      if (o !== mesh) o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return out;
}

/** Alpha pattern of the woven back mesh: opaque threads round see-through cells (two cells per repeat). */
let weaveTex: THREE.DataTexture | undefined;
function weave(): THREE.DataTexture {
  if (weaveTex) return weaveTex;
  const n = 16;
  const data = new Uint8Array(n * n * 4);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const a = x % 8 < 3 || y % 8 < 3 ? 255 : 40;
      const i = (y * n + x) * 4;
      data[i] = data[i + 1] = data[i + 2] = a;
      data[i + 3] = 255;
    }
  }
  const t = new THREE.DataTexture(data, n, n);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  weaveTex = t;
  return t;
}
