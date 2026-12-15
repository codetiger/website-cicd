import * as THREE from 'three';
import { num, type Scope } from '../room/expr';
import type { ResolvedRoomDef } from '../room/schema';
import type { BuildIssue, YPath } from './build';
import { buildGeometry } from './geometry';
import type { MaterialLibrary } from './materials';

/**
 * Power cords from `electrical.cables`: a plug in the supply socket (its frame:
 * +z out of the face, +y up; the cord leaves the plug downwards), a smooth cord
 * through the `via` points, and a strain relief where it enters the appliance
 * (the `to` node's +z points along the cord as it leaves).
 */
export function buildCables(
  def: ResolvedRoomDef,
  root: THREE.Object3D,
  registry: Map<string, THREE.Object3D>,
  lib: MaterialLibrary,
  scope: Scope,
  issues: BuildIssue[],
) {
  const cables = def.electrical?.cables;
  if (!cables?.length) return;
  const group = new THREE.Group();
  group.name = 'cables';
  group.userData.path = 'cables';
  group.userData.collider = 'none'; // too thin to bump into
  const rootInv = root.matrixWorld.clone().invert();
  const cordMat = {
    black: lib.get({ base: '#151517', rough: 0.55 }),
    white: lib.get({ base: '#eeede8', rough: 0.45 }),
  };
  const plugMat = {
    black: lib.get({ base: '#1b1c1e', rough: 0.4 }),
    white: lib.get({ base: '#f3f2ee', rough: 0.3, clearcoat: 0.4 }),
  };
  const plugGeo = buildGeometry({ roundedBox: { size: [0.036, 0.046, 0.026], radius: 0.005 } }, { scope: {}, curveSegments: 12, bevelSegments: 1 });
  const reliefGeo = new THREE.CylinderGeometry(0.0042, 0.0055, 0.016, 8);
  let usedPlug = false;
  let usedRelief = false;
  const evalN = (v: Parameters<typeof num>[0]) => num(v, scope);
  const at = (frame: THREE.Object3D, x: number, y: number, z: number) =>
    new THREE.Vector3(x, y, z).applyMatrix4(frame.matrixWorld).applyMatrix4(rootInv);
  const place = (mesh: THREE.Mesh, frame: THREE.Object3D, local: THREE.Matrix4) => {
    mesh.matrixAutoUpdate = true;
    new THREE.Matrix4().multiplyMatrices(rootInv, frame.matrixWorld).multiply(local).decompose(mesh.position, mesh.quaternion, mesh.scale);
    group.add(mesh);
  };

  cables.forEach((c, i) => {
    const yp: YPath = ['electrical', 'cables', i];
    const from = registry.get(c.from);
    const to = registry.get(c.to);
    if (!from || !to) return; // reported by checkElectrical
    const color = c.color ?? 'black';
    let r = 0.0035;
    const via: THREE.Vector3[] = [];
    try {
      if (c.r !== undefined) r = evalN(c.r);
      c.via?.forEach((v) => via.push(new THREE.Vector3(evalN(v[0]), evalN(v[1]), evalN(v[2])).applyMatrix4(rootInv)));
    } catch (e) {
      issues.push({ level: 'error', message: (e as Error).message, path: yp });
      return;
    }
    // plug: body standing off the socket face, strain relief and cord leaving downwards
    const plugZ = 0.0015 + 0.013;
    usedPlug = true;
    usedRelief = true;
    place(new THREE.Mesh(plugGeo, plugMat[color]), from, new THREE.Matrix4().makeTranslation(0, -0.004, plugZ));
    place(new THREE.Mesh(reliefGeo, cordMat[color]), from, new THREE.Matrix4().makeTranslation(0, -0.004 - 0.023 - 0.007, plugZ));
    // appliance end: a short strain relief along the cord
    const mover = movingAncestor(to);
    const endRelief = new THREE.Mesh(mover ? reliefGeo.clone() : reliefGeo, cordMat[color]);
    place(endRelief, to, new THREE.Matrix4().makeRotationX(Math.PI / 2).premultiply(new THREE.Matrix4().makeTranslation(0, 0, 0.006)));
    if (mover) {
      // rides on what it is plugged into (the viewer's merge skins it to that bone)
      const n = endRelief.geometry.getAttribute('position').count;
      endRelief.geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
      const w = new Float32Array(n * 4);
      for (let v = 0; v < n; v++) w[v * 4] = 1;
      endRelief.geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(w, 4));
      endRelief.userData.skinBones = [mover];
      endRelief.userData.movable = true;
    }
    const pts = [at(from, 0, -0.036, plugZ), at(from, 0, -0.042, plugZ), ...via, at(to, 0, 0, 0.02), at(to, 0, 0, 0.004)];
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    const len = curve.getLength();
    const segs = Math.max(12, Math.ceil(len / 0.012));
    const tube = new THREE.TubeGeometry(curve, segs, r, 6, false);
    const mesh = new THREE.Mesh(tube, cordMat[color]);
    mesh.name = `cable_${i}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
    // A cord to something that moves at runtime (a monitor on its arm) bends
    // with it: from the last fixed point before it, the cord blends over to
    // the moving part (skin weights, applied by the viewer's merge).
    if (mover) {
      const startPt = pts[Math.max(0, pts.length - 4)];
      const u0 = nearestU(curve, startPt, segs);
      const nRad = 9; // TubeGeometry: (radialSegments + 1) vertices per ring
      const count = tube.getAttribute('position').count;
      const idx = new Uint16Array(count * 4);
      const wt = new Float32Array(count * 4);
      for (let v = 0; v < count; v++) {
        const u = Math.floor(v / nRad) / segs;
        const t = THREE.MathUtils.smoothstep(u, u0, 1);
        idx[v * 4] = 0;
        idx[v * 4 + 1] = 1;
        wt[v * 4] = 1 - t;
        wt[v * 4 + 1] = t;
      }
      tube.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idx, 4));
      tube.setAttribute('skinWeight', new THREE.Float32BufferAttribute(wt, 4));
      mesh.userData.skinBones = [root, mover];
      mesh.userData.movable = true;
    }
  });
  if (!usedPlug) plugGeo.dispose();
  if (!usedRelief) reliefGeo.dispose();
  group.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  root.add(group);
  root.updateMatrixWorld(true);
}

/** The nearest ancestor (or the node itself) that moves at runtime. */
function movingAncestor(o: THREE.Object3D): THREE.Object3D | null {
  for (let a: THREE.Object3D | null = o; a; a = a.parent) if (a.userData.movable || a.userData.animated) return a;
  return null;
}

/** Arc-length parameter (0..1, in `segs` steps) of the curve point nearest to `p`. */
function nearestU(curve: THREE.Curve<THREE.Vector3>, p: THREE.Vector3, segs: number) {
  let best = 0,
    bestD = Infinity;
  const q = new THREE.Vector3();
  for (let k = 0; k <= segs; k++) {
    const d = curve.getPointAt(k / segs, q).distanceToSquared(p);
    if (d < bestD) {
      bestD = d;
      best = k / segs;
    }
  }
  return best;
}
