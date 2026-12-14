import * as THREE from 'three';
import { BOX_FACES } from '../room/constants';
import type { AlignDef, ClothDef, DeviceDef, LightDef, NodeDef, Num, PlaceDef, ResolvedRoomDef, Vec3 } from '../room/schema';
import { num, type Scope } from '../room/expr';
import { buildGeometry, type GeoCtx } from './geometry';
import { MaterialLibrary, applyBoxUV } from './materials';
import { generators, hashString, rngFrom } from './generators/index';

export type YPath = (string | number)[];
export interface BuildIssue {
  level: 'error' | 'warning';
  message: string;
  /** Path into the YAML document, used to report line numbers. */
  path: YPath;
}

export interface ResolvedCamera {
  fov: number;
  mode: 'walk' | 'fly';
  speed: number;
  eyeHeight: number;
  radius: number;
  pitchMin: number;
  pitchMax: number;
  start: { position: THREE.Vector3; lookAt: THREE.Vector3 };
  bounds: THREE.Box3;
}

export interface BuiltRoom {
  def: ResolvedRoomDef;
  root: THREE.Group;
  camera: ResolvedCamera;
  registry: Map<string, THREE.Object3D>;
  issues: BuildIssue[];
  /** Resolves when every procedural texture has its pixels (generated in workers; never rejects). */
  texturesReady: Promise<void>;
  dispose(): void;
}

const DEG = Math.PI / 180;

class NodeError extends Error {
  constructor(message: string, public path: YPath) {
    super(message);
  }
}

export function buildRoom(def: ResolvedRoomDef): BuiltRoom {
  const issues: BuildIssue[] = [];
  const registry = new Map<string, THREE.Object3D>();
  const materials = new MaterialLibrary(def.materials ?? {});
  const root = new THREE.Group();
  root.name = def.name ?? 'room';
  const curveSegments = def.quality?.curveSegments ?? 32;
  const bevelSegments = def.quality?.bevelSegments ?? 3;
  const bevel = def.quality?.bevel ?? 0.003;
  const seed = def.seed ?? 1;

  // ------------------------------------------------------------ variables
  const globals: Record<string, number> = {};
  for (const [k, v] of Object.entries(def.vars ?? {})) {
    try {
      globals[k] = num(v, globals);
    } catch (e) {
      issues.push({ level: 'error', message: (e as Error).message, path: ['vars', k] });
    }
  }

  const evalParams = (params: Record<string, Num> | undefined, scope: Scope, yp: YPath) => {
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(params ?? {})) {
      try {
        out[k] = num(v, { ...scope, ...out });
      } catch (e) {
        throw new NodeError((e as Error).message, [...yp, 'params', k]);
      }
    }
    return out;
  };
  const vec = (v: Vec3, s: Scope) => new THREE.Vector3(num(v[0], s), num(v[1], s), num(v[2], s));

  function resolveRef(ref: string, fromPath: string): THREE.Object3D | undefined {
    const segs = fromPath ? fromPath.split('/') : [];
    for (let i = segs.length; i >= 0; i--) {
      const hit = registry.get([...segs.slice(0, i), ref].join('/'));
      if (hit) return hit;
    }
    return undefined;
  }

  // ------------------------------------------------------------ nodes

  function buildNode(node: NodeDef, parent: THREE.Object3D, parentPath: string, index: number, scope: Scope, yp: YPath, depth: number) {
    if (depth > 48) throw new NodeError('nesting too deep (recursive component?)', yp);

    // Expand components (a component may itself `use` another one).
    let cur: NodeDef = node;
    let s: Scope = scope;
    let children: { node: NodeDef; yp: YPath }[] = [];
    let guard = 0;
    // An instance's own transform (at, rot, scale, array, place) is evaluated in
    // the parent's scope plus the instance params, not the component's defaults.
    let outer: Scope | null = null;
    const fixed = new Set<string>(); // params set by an outer level win over inner defaults
    while (cur.use) {
      if (++guard > 16) throw new NodeError(`component "${node.use}" expands recursively`, yp);
      const comp = def.components?.[cur.use];
      if (!comp) throw new NodeError(`unknown component "${cur.use}"`, [...yp, 'use']);
      const compYp: YPath = ['components', cur.use];
      const { use: _u, params, children: instChildren, ...rest } = cur;
      const instance = evalParams(params, s, yp);
      const defaults = evalParams(comp.params, s, compYp);
      for (const k of fixed) delete defaults[k];
      for (const k of [...Object.keys(instance), ...Object.keys(defaults)]) fixed.add(k);
      outer ??= { ...s, ...instance };
      s = { ...s, ...defaults, ...instance };
      children = [
        ...(comp.children ?? []).map((n, i) => ({ node: n, yp: [...compYp, 'children', i] })),
        ...children,
        ...(instChildren ?? []).map((n, i) => ({ node: n, yp: [...yp, 'children', i] })),
      ];
      cur = { ...comp, params: undefined, children: undefined, ...rest };
      if (!rest.id) cur.id = undefined; // component-level ids would collide between instances
    }
    if (guard === 0) {
      s = { ...s, ...evalParams(cur.params, s, yp) };
      children = (cur.children ?? []).map((n, i) => ({ node: n, yp: [...yp, 'children', i] }));
    }

    // `array` rebuilds the node per copy with $i in scope, so expressions and
    // generators can vary per copy. Copy 0 keeps the id; others get id_1, id_2...
    const ps = outer ?? s;
    if (!cur.array) {
      instantiate(cur, children, parent, parentPath, index, s, ps, yp, depth, 0, node.use);
      return;
    }
    let count: number, step: THREE.Vector3;
    try {
      count = Math.round(num(cur.array.count, ps));
      step = vec(cur.array.step, ps);
    } catch (e) {
      throw new NodeError((e as Error).message, [...yp, 'array']);
    }
    if (count < 1 || count > 512) throw new NodeError('array.count must be 1..512', [...yp, 'array', 'count']);
    for (let i = 0; i < count; i++) {
      const copies = instantiate(cur, children, parent, parentPath, index, { ...s, i }, { ...ps, i }, yp, depth, i, node.use);
      for (const c of copies) {
        c.position.addScaledVector(step, i);
        c.updateMatrixWorld(true);
      }
    }
  }

  /** Creates one object (plus mirrored copies) for an expanded node. Returns all created roots. */
  function instantiate(
    cur: NodeDef,
    children: { node: NodeDef; yp: YPath }[],
    parent: THREE.Object3D,
    parentPath: string,
    index: number,
    s: Scope,
    ps: Scope, // scope for this object's own transform
    yp: YPath,
    depth: number,
    copy: number,
    component?: string,
  ): THREE.Object3D[] {
    const id = cur.id && copy > 0 ? `${cur.id}_${copy}` : cur.id;
    const seg = id ?? (copy > 0 ? `#${index}_${copy}` : `#${index}`);
    const path = parentPath ? `${parentPath}/${seg}` : seg;

    // Object
    let obj: THREE.Object3D;
    if (cur.geo && cur.generator) throw new NodeError('use either geo or generator, not both', yp);
    if (cur.geo) {
      const gctx: GeoCtx = { scope: s, curveSegments, bevelSegments, bevel };
      let geometry: THREE.BufferGeometry;
      try {
        geometry = buildGeometry(cur.geo, gctx);
      } catch (e) {
        throw new NodeError((e as Error).message, [...yp, 'geo']);
      }
      let material: THREE.Material;
      try {
        material = materials.get(cur.mat);
      } catch (e) {
        throw new NodeError((e as Error).message, [...yp, 'mat']);
      }
      let meshMaterial: THREE.Material | THREE.Material[] = material;
      if (cur.faces) {
        if (!cur.geo.box || cur.geo.subtract || cur.geo.union || cur.geo.intersect) {
          throw new NodeError('faces only works with box geometry', [...yp, 'faces']);
        }
        meshMaterial = BOX_FACES.map((f) => {
          try {
            return cur.faces![f] !== undefined ? materials.get(cur.faces![f]) : material;
          } catch (e) {
            throw new NodeError((e as Error).message, [...yp, 'faces', f]);
          }
        });
      }
      if ([meshMaterial].flat().some((m) => m.userData.boxUV)) applyBoxUV(geometry);
      const mesh = new THREE.Mesh(geometry, meshMaterial);
      if (cur.castShadow !== undefined) {
        mesh.castShadow = cur.castShadow;
      } else if (material.userData.glass) {
        mesh.castShadow = false;
      } else {
        geometry.computeBoundingBox();
        const sz = geometry.boundingBox?.getSize(new THREE.Vector3());
        mesh.castShadow = !sz || Math.max(sz.x, sz.y, sz.z) >= 0.04;
      }
      mesh.receiveShadow = cur.receiveShadow ?? true;
      obj = mesh;
    } else if (cur.generator) {
      const gen = generators[cur.generator];
      if (!gen) {
        throw new NodeError(`unknown generator "${cur.generator}" (known: ${Object.keys(generators).join(', ')})`, [...yp, 'generator']);
      }
      obj = gen({
        params: s,
        rng: rngFrom(seed ^ hashString(path)),
        materials,
        warn: (message) => issues.push({ level: 'warning', message: `${path}: ${message}`, path: [...yp, 'generator'] }),
      });
    } else {
      obj = new THREE.Group();
    }

    obj.name = id ?? '';
    let interact: Record<string, unknown> | undefined;
    if (cur.interact) {
      const { travel, pull, back, swing, ...rest } = cur.interact;
      interact = { ...rest };
      for (const [key, v] of [['travel', travel], ['pull', pull], ['back', back], ['swing', swing]] as const) {
        if (v === undefined) continue;
        try {
          interact[key] = num(v, s);
        } catch (e) {
          throw new NodeError((e as Error).message, [...yp, 'interact', key]);
        }
      }
    }
    obj.userData = {
      path,
      ...(component && { component }),
      ...(interact && { interact }),
      ...(cur.collider && { collider: cur.collider }),
      ...(cur.cloth && { cloth: cur.cloth }),
      // a cloth mesh is simulated at runtime, so it moves like any other movable part
      // (`cloth` on a plain group, e.g. a curtain instance, only lists colliders)
      ...((cur.movable || (cur.cloth && (cur.geo || cur.generator))) && { movable: cur.movable ?? true }),
      ...(cur.device && { device: cur.device }),
      ...(cur.physics && { physics: cur.physics, movable: true }),
      ...(cur.link && { link: cur.link }),
      ...(cur.model && { model: cur.model }),
    };
    if (cur.visible === false) obj.visible = false;
    try {
      if (cur.at) obj.position.copy(vec(cur.at, ps));
      if (cur.rot) {
        const r = vec(cur.rot, ps);
        obj.rotation.set(r.x * DEG, r.y * DEG, r.z * DEG);
      }
      if (cur.scale !== undefined) {
        if (Array.isArray(cur.scale)) obj.scale.copy(vec(cur.scale, ps));
        else obj.scale.setScalar(num(cur.scale, ps));
      }
    } catch (e) {
      throw new NodeError((e as Error).message, yp);
    }

    parent.add(obj);
    if (id) {
      if (registry.has(path)) {
        issues.push({ level: 'warning', message: `duplicate id path "${path}"; references will use the first`, path: [...yp, 'id'] });
      } else {
        registry.set(path, obj);
      }
    }

    if (cur.light) {
      try {
        obj.add(createLight(cur.light, s));
      } catch (e) {
        throw new NodeError((e as Error).message, [...yp, 'light']);
      }
    }

    children.forEach((c, i) => safeBuild(c.node, obj, path, i, s, c.yp, depth + 1));

    if (cur.place) applyPlace(obj, cur.place, parentPath, ps, [...yp, 'place']);

    const copies: THREE.Object3D[] = [obj];
    for (const axis of cur.mirror ?? []) {
      const m = new THREE.Matrix4().makeScale(axis === 'x' ? -1 : 1, axis === 'y' ? -1 : 1, axis === 'z' ? -1 : 1);
      for (const o of [...copies]) {
        const c = o.clone(true);
        c.applyMatrix4(m); // reflect across the parent's plane through its origin
        parent.add(c);
        copies.push(c);
      }
    }
    return copies;
  }

  function safeBuild(node: NodeDef, parent: THREE.Object3D, parentPath: string, index: number, scope: Scope, yp: YPath, depth: number) {
    try {
      buildNode(node, parent, parentPath, index, scope, yp, depth);
    } catch (e) {
      const path = e instanceof NodeError ? e.path : yp;
      issues.push({ level: 'error', message: (e as Error).message, path });
    }
  }

  // ------------------------------------------------------------ placement

  function applyPlace(obj: THREE.Object3D, place: PlaceDef, parentPath: string, s: Scope, yp: YPath) {
    const target = resolveRef(place.ref, parentPath);
    if (!target) {
      throw new NodeError(`place.ref "${place.ref}" not found (it must be defined before this object)`, [...yp, 'ref']);
    }
    let a: THREE.Object3D | null = obj;
    while (a) {
      if (a === target) throw new NodeError('cannot place an object relative to itself or its parent', [...yp, 'ref']);
      a = a.parent;
    }
    root.updateMatrixWorld(true);
    const nb = new THREE.Box3().setFromObject(obj);
    const tb = new THREE.Box3().setFromObject(target);
    if (nb.isEmpty()) throw new NodeError('object has no geometry to place', yp);
    if (tb.isEmpty()) throw new NodeError(`"${place.ref}" has no geometry to place against`, [...yp, 'ref']);

    const side = place.side ?? 'top';
    const gap = place.gap !== undefined ? num(place.gap, s) : 0;
    const sideAxis = { top: 'y', bottom: 'y', left: 'x', right: 'x', front: 'z', back: 'z', center: null }[side] as 'x' | 'y' | 'z' | null;
    const positive = side === 'top' || side === 'right' || side === 'front';
    const defaults: Record<'x' | 'y' | 'z', AlignDef> =
      sideAxis === 'y' || sideAxis === null
        ? { x: 'center', y: 'center', z: 'center' }
        : sideAxis === 'x'
          ? { x: 'center', y: 'keep', z: 'center' }
          : { x: 'center', y: 'keep', z: 'center' };

    const delta = new THREE.Vector3();
    const nc = nb.getCenter(new THREE.Vector3());
    const tc = tb.getCenter(new THREE.Vector3());
    for (const ax of ['x', 'y', 'z'] as const) {
      if (ax === sideAxis) {
        delta[ax] = positive ? tb.max[ax] + gap - nb.min[ax] : tb.min[ax] - gap - nb.max[ax];
        continue;
      }
      const al = normAlign(place.align?.[ax] ?? defaults[ax]);
      if (al === 'center') delta[ax] = tc[ax] - nc[ax];
      else if (al === 'min') delta[ax] = tb.min[ax] - nb.min[ax];
      else if (al === 'max') delta[ax] = tb.max[ax] - nb.max[ax];
    }
    if (place.offset) delta.add(vec(place.offset, s));

    const world = obj.getWorldPosition(new THREE.Vector3()).add(delta);
    obj.position.copy(obj.parent!.worldToLocal(world));
    obj.updateMatrixWorld(true);
  }

  // ------------------------------------------------------------ build

  def.scene.forEach((n, i) => safeBuild(n, root, '', i, globals, ['scene', i], 0));
  root.updateMatrixWorld(true);
  orientLights(root);
  checkElectrical(def, registry, issues);
  isolateRuntimeMaterials(def, registry, materials);
  resolveClothColliders(root, registry, resolveRef, issues);
  resolveArmHolds(root, registry, resolveRef, issues);
  buildCables(def, root, registry, materials, globals, issues);

  const camera = resolveCamera(def, globals, issues);

  return {
    def,
    root,
    camera,
    registry,
    issues,
    texturesReady: materials.ready(),
    dispose() {
      root.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) (o as THREE.Mesh).geometry.dispose();
        // planar mirrors (generators/mirror.ts) own a render target and material
        if ((o as { isReflector?: boolean }).isReflector) (o as unknown as { dispose(): void }).dispose();
        if ((o as THREE.Light).isLight) (o as THREE.Light).dispose();
      });
      materials.dispose();
    },
  };
}

function normAlign(a: AlignDef): 'min' | 'center' | 'max' | 'keep' {
  if (a === 'left' || a === 'bottom' || a === 'back') return 'min';
  if (a === 'right' || a === 'top' || a === 'front') return 'max';
  return a;
}

// ------------------------------------------------------------ lights

function createLight(d: LightDef, s: Scope): THREE.Light {
  const color = new THREE.Color(d.color ?? '#ffffff');
  let light: THREE.Light;
  if (d.type === 'point') {
    light = new THREE.PointLight(color, d.intensity ?? 10, d.distance ?? 0, d.decay ?? 2);
  } else if (d.type === 'spot') {
    light = new THREE.SpotLight(color, d.intensity ?? 20, d.distance ?? 0, ((d.angle ?? 60) / 2) * DEG, d.penumbra ?? 0.4, d.decay ?? 2);
    light.position.set(0, 0, 0); // three starts a spot light 1 m up (Object3D.DEFAULT_UP): the node's `at` places it
  } else {
    const [w, h] = d.size ? [num(d.size[0], s), num(d.size[1], s)] : [0.5, 0.5];
    light = new THREE.RectAreaLight(color, d.intensity ?? 5, w, h);
  }
  if (d.type !== 'point') {
    light.userData.lightDir = d.dir
      ? new THREE.Vector3(num(d.dir[0], s), num(d.dir[1], s), num(d.dir[2], s)).normalize()
      : new THREE.Vector3(0, -1, 0);
  }
  if (d.castShadow && !(light as THREE.RectAreaLight).isRectAreaLight) {
    light.castShadow = true;
    const shadow = (light as THREE.PointLight | THREE.SpotLight).shadow;
    shadow.mapSize.set(512, 512);
    shadow.bias = -0.0005;
    shadow.normalBias = 0.025;
    shadow.radius = 4;
    shadow.camera.near = 0.05;
    shadow.camera.far = d.distance && d.distance > 0 ? d.distance : 8;
  }
  light.visible = d.on ?? true;
  light.userData.isRoomLight = true;
  light.userData.giGroup = d.giGroup ?? 'interior';
  light.userData.baseIntensity = light.intensity;
  return light;
}

/** Points spot and rect-area lights along their local `dir` (runs after cloning/mirroring). */
function orientLights(root: THREE.Object3D) {
  root.traverse((o) => {
    const dir = o.userData.lightDir as THREE.Vector3 | undefined;
    if (!dir) return;
    if ((o as THREE.SpotLight).isSpotLight) {
      const spot = o as THREE.SpotLight;
      const target = new THREE.Object3D();
      target.position.copy(dir);
      spot.add(target);
      spot.target = target;
    } else if ((o as THREE.RectAreaLight).isRectAreaLight) {
      // Face along `dir` (a rect light emits along its local -z), keeping its width
      // on the node's local x (or z when x is the direction), so a strip
      // `size: [length, across]` lies along x whichever way it faces.
      const z = dir.clone().negate();
      const x = new THREE.Vector3(1, 0, 0);
      if (Math.abs(x.dot(z)) > 0.99) x.set(0, 0, 1);
      x.addScaledVector(z, -x.dot(z)).normalize();
      const y = new THREE.Vector3().crossVectors(z, x);
      o.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
    }
  });
  root.updateMatrixWorld(true);
}

// ------------------------------------------------------------ camera

function resolveCamera(
  def: ResolvedRoomDef,
  s: Scope,
  issues: BuildIssue[],
): ResolvedCamera {
  const c = def.camera;
  const v = (x: Vec3, p: YPath) => {
    try {
      return new THREE.Vector3(num(x[0], s), num(x[1], s), num(x[2], s));
    } catch (e) {
      issues.push({ level: 'error', message: (e as Error).message, path: p });
      return new THREE.Vector3();
    }
  };
  const bounds = new THREE.Box3(v(c.bounds.min, ['camera', 'bounds', 'min']), v(c.bounds.max, ['camera', 'bounds', 'max']));
  for (const ax of ['x', 'y', 'z'] as const) {
    if (bounds.min[ax] > bounds.max[ax]) {
      issues.push({ level: 'error', message: `bounds.min.${ax} is greater than bounds.max.${ax}`, path: ['camera', 'bounds'] });
    }
  }
  const position = v(c.start.position, ['camera', 'start', 'position']);
  const lookAt = v(c.start.lookAt, ['camera', 'start', 'lookAt']);
  if (!bounds.containsPoint(position)) {
    issues.push({ level: 'warning', message: 'start.position is outside the bounds; it will be clamped', path: ['camera', 'start', 'position'] });
    bounds.clampPoint(position, position);
  }
  let eyeHeight = position.y;
  if (c.eyeHeight !== undefined) {
    try {
      eyeHeight = num(c.eyeHeight, s);
    } catch (e) {
      issues.push({ level: 'error', message: (e as Error).message, path: ['camera', 'eyeHeight'] });
    }
  }

  const [pMin, pMax] = c.pitch ?? [-75, 75];
  return {
    fov: c.fov ?? 75,
    mode: c.mode ?? 'walk',
    speed: c.speed ?? 1.4,
    eyeHeight,
    radius: c.radius ?? 0.2,
    pitchMin: pMin * DEG,
    pitchMax: pMax * DEG,
    start: { position, lookAt },
    bounds,
  };
}

// ------------------------------------------------------------ runtime-controlled materials

const isLit = (m: THREE.Material) => {
  const sm = m as THREE.MeshStandardMaterial;
  return !!sm.emissive && sm.emissiveIntensity > 0 && sm.emissive.getHex() !== 0;
};

/**
 * The viewer switches lights, indicators and screens by changing their
 * materials, and the static merge combines meshes by material. So every lit
 * material under a circuit's loads and switches gets its own copy per circuit,
 * and every lit or screen material under a device its own copy per device
 * (the dressing table and headrest LED strips share `ledWarm`, the two monitors
 * share `screen`). Runs in the builder so the bake sees the same meshes.
 */
function isolateRuntimeMaterials(def: ResolvedRoomDef, registry: Map<string, THREE.Object3D>, lib: MaterialLibrary) {
  const clones = new Map<string, THREE.Material>();
  const isolate = (node: THREE.Object3D, key: string, pick: (mesh: THREE.Mesh, m: THREE.Material) => boolean) => {
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh || Array.isArray(mesh.material) || !pick(mesh, mesh.material)) return;
      const k = `${key}|${mesh.material.uuid}`;
      let c = clones.get(k);
      if (!c) {
        c = mesh.material.clone();
        c.name = `${mesh.material.name || 'mat'}@${key}`;
        lib.adopt(c);
        clones.set(k, c);
      }
      mesh.material = c;
    });
  };
  for (const [name, c] of Object.entries(def.electrical?.circuits ?? {})) {
    for (const p of [...(c.loads ?? []), ...(c.switches ?? [])]) {
      const n = registry.get(p);
      if (n) isolate(n, name, (_, m) => isLit(m));
    }
  }
  for (const [path, node] of registry) {
    const dev = node.userData.device as DeviceDef | undefined;
    if (!dev) continue;
    const screen = dev.screen ? registry.get(`${path}/${dev.screen}`) : undefined;
    const inScreen = (o: THREE.Object3D) => {
      for (let a: THREE.Object3D | null = o; a && screen; a = a.parent) if (a === screen) return true;
      return false;
    };
    isolate(node, path, (mesh, m) => isLit(m) || inScreen(mesh));
  }
}

/** Turns `cloth.colliders` refs into node paths (stored as `userData.clothColliders`). */
function resolveClothColliders(
  root: THREE.Object3D,
  registry: Map<string, THREE.Object3D>,
  resolveRef: (ref: string, fromPath: string) => THREE.Object3D | undefined,
  issues: BuildIssue[],
) {
  root.traverse((o) => {
    const cloth = o.userData.cloth as ClothDef | undefined;
    if (!cloth?.colliders) return;
    const path = o.userData.path as string;
    const parentPath = path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '';
    const out: string[] = [];
    for (const ref of cloth.colliders) {
      const hit = resolveRef(ref, parentPath);
      if (hit && registry.get(hit.userData.path) === hit) out.push(hit.userData.path);
      else issues.push({ level: 'error', message: `${path}: cloth collider "${ref}" not found`, path: [] });
    }
    o.userData.clothColliders = out;
  });
}

/** Turns an arm's `interact.holds` refs into node paths (stored as `userData.armHolds`). */
function resolveArmHolds(
  root: THREE.Object3D,
  registry: Map<string, THREE.Object3D>,
  resolveRef: (ref: string, fromPath: string) => THREE.Object3D | undefined,
  issues: BuildIssue[],
) {
  root.traverse((o) => {
    const it = o.userData.interact as { action?: string; holds?: string[] } | undefined;
    if (it?.action !== 'arm') return;
    const path = o.userData.path as string;
    const parentPath = path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '';
    const out: string[] = [];
    for (const ref of it.holds ?? []) {
      const hit = resolveRef(ref, parentPath);
      if (hit && registry.get(hit.userData.path) === hit) {
        out.push(hit.userData.path);
        if (!hit.userData.movable) issues.push({ level: 'warning', message: `${path}: "${ref}" is held by the arm but not movable`, path: [] });
      } else issues.push({ level: 'error', message: `${path}: arm holds "${ref}", which was not found`, path: [] });
    }
    o.userData.armHolds = out;
  });
}

// ------------------------------------------------------------ cables

/**
 * Power cords from `electrical.cables`: a plug in the supply socket (its frame:
 * +z out of the face, +y up; the cord leaves the plug downwards), a smooth cord
 * through the `via` points, and a strain relief where it enters the appliance
 * (the `to` node's +z points along the cord as it leaves).
 */
function buildCables(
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
  const plugGeo = buildGeometry({ roundedBox: { size: [0.036, 0.046, 0.026], radius: 0.005 } }, { scope: {}, curveSegments: 16, bevelSegments: 3 });
  const reliefGeo = new THREE.CylinderGeometry(0.0042, 0.0055, 0.016, 12);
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
      if (c.r !== undefined) r = num(c.r, scope);
      c.via?.forEach((v) => via.push(new THREE.Vector3(num(v[0], scope), num(v[1], scope), num(v[2], scope)).applyMatrix4(rootInv)));
    } catch (e) {
      issues.push({ level: 'error', message: (e as Error).message, path: yp });
      return;
    }
    // plug: body standing off the socket face, strain relief and cord leaving downwards
    const plugZ = 0.0015 + 0.013;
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
    const pts = [
      at(from, 0, -0.036, plugZ),
      at(from, 0, -0.042, plugZ),
      ...via,
      at(to, 0, 0, 0.02),
      at(to, 0, 0, 0.004),
    ];
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    const len = curve.getLength();
    const segs = Math.max(8, Math.ceil(len / 0.006));
    const tube = new THREE.TubeGeometry(curve, segs, r, 8, false);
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
  let best = 0, bestD = Infinity;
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

/**
 * The wiring record (`electrical:`) refers to built nodes by path: every path
 * must exist, and a switch may belong to one circuit only.
 */
function checkElectrical(def: ResolvedRoomDef, registry: Map<string, THREE.Object3D>, issues: BuildIssue[]) {
  const e = def.electrical;
  if (!e) return;
  const check = (path: string, yp: YPath) => {
    if (!registry.has(path)) issues.push({ level: 'error', message: `electrical: "${path}" not found`, path: yp });
  };
  const owner = new Map<string, string>();
  for (const [name, c] of Object.entries(e.circuits)) {
    const yp: YPath = ['electrical', 'circuits', name];
    c.switches?.forEach((p, i) => {
      check(p, [...yp, 'switches', i]);
      const prev = owner.get(p);
      if (prev) issues.push({ level: 'error', message: `switch "${p}" is in circuits "${prev}" and "${name}"`, path: [...yp, 'switches', i] });
      else owner.set(p, name);
    });
    if (c.regulator) check(c.regulator, [...yp, 'regulator']);
    c.loads?.forEach((p, i) => check(p, [...yp, 'loads', i]));
  }
  for (const [src, to] of Object.entries(e.feeds ?? {})) {
    const yp: YPath = ['electrical', 'feeds', src];
    check(src, yp);
    if (Array.isArray(to)) to.forEach((p, i) => check(p, [...yp, i]));
    else check(to, yp);
  }
  // every cable should follow a feed: from (or under) a supply, to (or under) what it supplies
  const under = (p: string, base: string) => p === base || p.startsWith(`${base}/`);
  e.cables?.forEach((c, i) => {
    const yp: YPath = ['electrical', 'cables', i];
    check(c.from, [...yp, 'from']);
    check(c.to, [...yp, 'to']);
    const follows = Object.entries(e.feeds ?? {}).some(
      ([src, to]) => under(c.from, src) && [to].flat().some((t) => under(c.to, t)),
    );
    if (!follows) issues.push({ level: 'warning', message: `cable ${c.from} -> ${c.to} does not follow any feed`, path: yp });
  });
}
