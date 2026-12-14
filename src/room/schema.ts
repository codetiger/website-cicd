/**
 * Room definition schema.
 *
 * Everything is in metres and degrees. Any numeric field may be an expression
 * string such as "$deskH - 0.02" that references `vars` or component `params`.
 *
 * This module must stay free of three.js / DOM imports so it can be used by
 * the JSON Schema generator (scripts/gen-schema.ts) under Node.
 */
import { z } from 'zod';
import type { FaceName } from './constants';

export { BOX_FACES, type FaceName } from './constants';

// ---------------------------------------------------------------- primitives

export type Num = number | string;
export type Vec2 = [Num, Num];
export type Vec3 = [Num, Num, Num];
export type Axis = 'x' | 'y' | 'z';

export const NumS = z
  .union([z.number(), z.string()])
  .describe('Number in metres/degrees, or an expression such as "$h / 2", "15ft 9in", "$W - 24in"');
export const Vec2S = z.tuple([NumS, NumS]);
export const Vec3S = z.tuple([NumS, NumS, NumS]);
export const ColorS = z
  .string()
  .regex(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i, 'expected a hex colour like "#a0b1c2"');
const AxisS = z.enum(['x', 'y', 'z']);
const Count = z.number().int().min(1).max(512);

// ---------------------------------------------------------------- materials

export const TextureS = z.strictObject({
  proc: z.enum(['wood', 'marble', 'noise', 'fabric', 'checker', 'grid', 'cuttingMat', 'leather', 'screen', 'stripes', 'branches', 'image']).describe('Procedural texture generator (stripes: two equal bands per tile along u, lines along v; branches: color2 embroidered bare tree branches on a woven base, growing towards +v; image: the picture at src, not procedural)'),
  src: z.string().optional().describe('image: path of the picture under public/ (e.g. screens/resume.jpg). Usually with mapping: native'),
  color2: ColorS.optional().describe('Secondary colour (grain, weave, checks)'),
  scale: z
    .union([z.number().positive(), z.tuple([z.number().positive(), z.number().positive()])])
    .optional()
    .describe('Tile size in metres (box mapping), or [u, v]. Default 0.5. grid: 10 cells per tile'),
  offset: z.tuple([z.number(), z.number()]).optional().describe('Texture offset in tiles, e.g. [0.5, 0.5] centres one tile on the object'),
  rotate: z.number().optional().describe('Rotation in degrees (box mapping), e.g. 90 for vertical wood grain on an upright face'),
  grout: z
    .strictObject({ color: ColorS, width: z.number().positive().describe('Joint width in metres') })
    .optional()
    .describe('Tile joints along the texture tile edges (set scale to the tile size)'),
  mapping: z
    .enum(['box', 'native'])
    .optional()
    .describe('box = world-scale box projection (default), native = geometry UVs 0..1'),
});

export const MaterialS = z.strictObject({
  base: ColorS.optional().describe('Base colour, default #cccccc'),
  rough: z.number().min(0).max(1).optional(),
  metal: z.number().min(0).max(1).optional(),
  opacity: z.number().min(0).max(1).optional(),
  transmission: z.number().min(0).max(1).optional().describe('Glass-like transmission'),
  ior: z.number().min(1).max(2.5).optional(),
  thickness: z.number().min(0).optional(),
  clearcoat: z.number().min(0).max(1).optional(),
  clearcoatRough: z.number().min(0).max(1).optional(),
  sheen: z.number().min(0).max(1).optional(),
  sheenColor: ColorS.optional(),
  emissive: ColorS.optional(),
  emissiveIntensity: z.number().min(0).optional(),
  doubleSided: z.boolean().optional(),
  texture: TextureS.optional(),
});
export type MaterialDef = z.infer<typeof MaterialS>;
export type TextureDef = z.infer<typeof TextureS>;

// ---------------------------------------------------------------- 2D shapes

export interface Shape2DDef {
  rect?: Vec2;
  roundedRect?: [Num, Num, Num];
  circle?: Num;
  polygon?: Vec2[];
  at?: Vec2;
  holes?: Shape2DDef[];
}

const SHAPE_KINDS = ['rect', 'roundedRect', 'circle', 'polygon'] as const;

export const Shape2DS: z.ZodType<Shape2DDef> = z.lazy(() =>
  z
    .strictObject({
      rect: Vec2S.optional().describe('[width, height], centred'),
      roundedRect: z.tuple([NumS, NumS, NumS]).optional().describe('[width, height, cornerRadius]'),
      circle: NumS.optional().describe('radius'),
      polygon: z.array(Vec2S).min(3).optional(),
      at: Vec2S.optional().describe('2D offset (useful for holes)'),
      holes: z.array(Shape2DS).optional(),
    })
    .superRefine((v, ctx) => exactlyOne(v, SHAPE_KINDS, ctx, 'shape')),
);

// ---------------------------------------------------------------- geometry

export interface GeoDef {
  box?: { size: Vec3; bevel?: Num };
  roundedBox?: { size: Vec3; radius: Num; segments?: number };
  cylinder?: { r?: Num; rTop?: Num; rBottom?: Num; h: Num; segments?: number; open?: boolean };
  cone?: { r: Num; h: Num; segments?: number };
  sphere?: { r: Num; segments?: number };
  capsule?: { r: Num; h: Num; segments?: number };
  torus?: { r: Num; tube: Num; arc?: Num; segments?: number };
  plane?: { size: Vec2; segments?: [number, number] };
  extrude?: { shape: Shape2DDef; depth: Num; bevel?: Num; axis?: Axis };
  lathe?: { profile: Vec2[]; segments?: number; arc?: Num };
  tube?: { points: Vec3[]; r: Num; closed?: boolean; segments?: number };
  union?: GeoDef[];
  subtract?: GeoDef[];
  intersect?: GeoDef[];
  at?: Vec3;
  rot?: Vec3;
  scale?: Vec3;
}

export const GEO_KINDS = [
  'box', 'roundedBox', 'cylinder', 'cone', 'sphere', 'capsule', 'torus', 'plane',
  'extrude', 'lathe', 'tube', 'union', 'subtract', 'intersect',
] as const;

export const GeoS: z.ZodType<GeoDef> = z.lazy(() =>
  z
    .strictObject({
      box: z
        .strictObject({
          size: Vec3S.describe('[x, y, z] size, centred'),
          bevel: NumS.optional().describe('Edge radius (m) of the rounded edges, drawn by shading only (the outline stays sharp). 0 = sharp. Default quality.bevel'),
        })
        .optional(),
      roundedBox: z
        .strictObject({ size: Vec3S, radius: NumS, segments: Count.optional() })
        .optional(),
      cylinder: z
        .strictObject({
          r: NumS.optional(),
          rTop: NumS.optional(),
          rBottom: NumS.optional(),
          h: NumS,
          segments: Count.optional(),
          open: z.boolean().optional(),
        })
        .optional()
        .describe('Y-up cylinder, centred'),
      cone: z.strictObject({ r: NumS, h: NumS, segments: Count.optional() }).optional(),
      sphere: z.strictObject({ r: NumS, segments: Count.optional() }).optional(),
      capsule: z.strictObject({ r: NumS, h: NumS, segments: Count.optional() }).optional(),
      torus: z
        .strictObject({ r: NumS, tube: NumS, arc: NumS.optional(), segments: Count.optional() })
        .optional()
        .describe('Ring in the XY plane; arc in degrees'),
      plane: z
        .strictObject({ size: Vec2S, segments: z.tuple([Count, Count]).optional() })
        .optional()
        .describe('XY plane facing +z'),
      extrude: z
        .strictObject({
          shape: Shape2DS,
          depth: NumS,
          bevel: NumS.optional(),
          axis: AxisS.optional().describe('Extrusion axis, default z. Result is centred on that axis.'),
        })
        .optional(),
      lathe: z
        .strictObject({
          profile: z.array(Vec2S).min(2).describe('[radius, y] points revolved around Y'),
          segments: Count.optional(),
          arc: NumS.optional(),
        })
        .optional(),
      tube: z
        .strictObject({
          points: z.array(Vec3S).min(2),
          r: NumS,
          closed: z.boolean().optional(),
          segments: Count.optional(),
        })
        .optional()
        .describe('Tube along a smooth curve through the points'),
      union: z.array(GeoS).min(1).optional(),
      subtract: z.array(GeoS).min(2).optional().describe('First operand minus all others'),
      intersect: z.array(GeoS).min(2).optional(),
      at: Vec3S.optional().describe('Geometry offset'),
      rot: Vec3S.optional().describe('Geometry rotation, degrees'),
      scale: Vec3S.optional(),
    })
    .superRefine((v, ctx) => exactlyOne(v, GEO_KINDS, ctx, 'geometry')),
);

// ---------------------------------------------------------------- placement

const AlignS = z.enum(['min', 'center', 'max', 'keep', 'left', 'right', 'bottom', 'top', 'back', 'front']);
export type AlignDef = z.infer<typeof AlignS>;
export const SideS = z.enum(['top', 'bottom', 'left', 'right', 'front', 'back', 'center']);
export type SideDef = z.infer<typeof SideS>;

export const PlaceS = z
  .strictObject({
    ref: z.string().describe('id or path (e.g. "desk/top") of an object built earlier'),
    side: SideS.optional().describe('Which side of ref to sit against. Default top.'),
    align: z
      .strictObject({ x: AlignS.optional(), y: AlignS.optional(), z: AlignS.optional() })
      .optional()
      .describe('Alignment on the other axes (world axes). min/max = left/right, bottom/top, back/front'),
    gap: NumS.optional().describe('Distance from the side, default 0'),
    offset: Vec3S.optional().describe('Extra world-space offset applied last'),
  })
  .describe('Place this object relative to another object\'s bounding box (world axes)');
export type PlaceDef = z.infer<typeof PlaceS>;

// ---------------------------------------------------------------- lights

export const LightS = z.strictObject({
  type: z.enum(['point', 'spot', 'rectArea']),
  color: ColorS.optional(),
  intensity: z.number().min(0).optional(),
  distance: z.number().min(0).optional(),
  decay: z.number().min(0).optional(),
  angle: z.number().min(1).max(179).optional().describe('Spot cone angle (full), degrees'),
  penumbra: z.number().min(0).max(1).optional(),
  dir: Vec3S.optional().describe('Local direction for spot/rectArea, default [0,-1,0]'),
  size: Vec2S.optional().describe('rectArea width/height; width lies along the node\'s local x (z if x is the direction)'),
  castShadow: z.boolean().optional(),
  on: z.boolean().optional().describe('Initial state, default true'),
  giGroup: z
    .string()
    .optional()
    .describe('Switch group for baked GI (e.g. "ceiling"); lights in the same group share one bounce volume'),
});
export type LightDef = z.infer<typeof LightS>;

// ---------------------------------------------------------------- nodes

const InteractS = z.strictObject({
  action: z
    .string()
    .describe('What a click does, handled by the viewer: board (opens the switchboard panel), drawer (slides the movable node or children by travel or pull), door (swings the movable node about its local y by swing), curtain (draws a cloth half open/closed), arm (an ldtDualArm whose monitors can be dragged; see holds)'),
  hint: z.string().optional().describe('Label shown when pointing at it, e.g. "E1 · Dressing table"'),
  target: z.string().optional(),
  url: z.string().optional(),
  travel: NumS.optional().describe('drawer: how far the modelled position is pulled out; closing slides the movable children back by this much along local -z'),
  pull: NumS.optional().describe('drawer, instead of travel: the modelled position is closed, and opening slides it out by this much along local +z'),
  back: NumS.optional().describe('drawer with pull: how far another sliding door can push it back past closed, along local -z (a middle door on a two-track wardrobe)'),
  swing: NumS.optional().describe('door: degrees it opens about its local y axis from the modelled (closed) position; the sign gives the direction. Put the node\'s origin on the hinge line'),
  holds: z
    .array(z.string())
    .optional()
    .describe('arm: ids or paths of the monitors on its left and right arms (in that order). They follow the arm\'s VESA plates when dragged, so mark them movable'),
});
const ColliderS = z
  .enum(['box', 'hull', 'mesh', 'none'])
  .describe('Physics collider for this subtree when it does not move: box = one box round all of it (in its own frame), hull = its convex hull, mesh = its triangles, none = nothing collides with it. Without it, every mesh is a box in its own frame');
const PhysicsS = z.strictObject({
  body: z.enum(['dynamic']).describe('dynamic = a rigid body that falls, rolls, can be pushed, grabbed and thrown'),
  mass: z.number().positive().describe('kg'),
  shape: z
    .enum(['sphere', 'hull', 'parts'])
    .optional()
    .describe('sphere = a ball round its meshes; hull = their convex hull (a pillow, thin at its seam); parts (default) = a box per mesh, in the mesh\'s own frame'),
  carry: z
    .boolean()
    .optional()
    .describe('Dragged, it is picked up and can be thrown; clicked, tossed (default: only a sphere). Otherwise it is pushed along the floor'),
  friction: z.number().min(0).optional().describe('default 0.6'),
  restitution: z.number().min(0).max(1).optional().describe('bounciness, default 0.1'),
  damping: z.number().min(0).optional().describe('linear damping (rolling resistance), default 0.05'),
  angularDamping: z.number().min(0).optional().describe('default 0.1'),
  planar: z
    .boolean()
    .optional()
    .describe('Rolls on the floor and turns about the vertical only (a chair on casters): it never tips or lifts'),
  swivel: z
    .boolean()
    .optional()
    .describe('With planar: the children named "base" and "swivel" (from the generator) move as one body, but the base keeps its heading while the seat turns'),
  hint: z.string().optional().describe('Label shown when pointing at it'),
});
const ClothS = z.strictObject({
  pinned: z.array(z.enum(['top', 'bottom', 'left', 'right'])).optional(),
  stiffness: z.number().min(0).max(1).optional(),
  colliders: z
    .array(z.string())
    .optional()
    .describe('ids or paths of objects the cloth collides with (as boxes in their own frame), e.g. "headrest". Set on an ancestor (e.g. a curtain instance), they apply to every cloth below it. The wall behind is always a collider'),
});
const DeviceS = z.strictObject({
  kind: z
    .enum(['tv', 'monitor', 'ac', 'stabiliser', 'ups', 'computer'])
    .describe('How the viewer animates it when its power changes (see electrical feeds)'),
  label: z.string().optional().describe('Short name shown on the switchboard panel, e.g. "TV"'),
  screen: z.string().optional().describe('id of the child whose material lights up when on (black when off)'),
  image: z.string().optional().describe('Still image shown on the screen when on, path under public/ (e.g. screens/screensaver.svg)'),
});

const LinkS = z.strictObject({
  href: z.string().describe('Where it leads, e.g. /blog/'),
  title: z.string().describe('Name shown when pointing at it and as the title of its popover, e.g. "Blog"'),
  text: z.string().optional().describe('One or two lines in the popover about where it leads'),
  cta: z.string().optional().describe('Text of the popover\'s button, default "Open <title>"'),
});

const MatRefS = z.union([z.string(), MaterialS]);

export interface NodeDef {
  id?: string;
  note?: string;
  use?: string;
  params?: Record<string, Num>;
  at?: Vec3;
  rot?: Vec3;
  scale?: Num | Vec3;
  geo?: GeoDef;
  mat?: string | MaterialDef;
  faces?: Partial<Record<FaceName, string | MaterialDef>>;
  children?: NodeDef[];
  place?: PlaceDef;
  array?: { count: Num; step: Vec3 };
  mirror?: Axis[];
  generator?: string;
  light?: LightDef;
  castShadow?: boolean;
  receiveShadow?: boolean;
  visible?: boolean;
  interact?: z.infer<typeof InteractS>;
  collider?: z.infer<typeof ColliderS>;
  cloth?: z.infer<typeof ClothS>;
  movable?: boolean | number;
  device?: z.infer<typeof DeviceS>;
  physics?: z.infer<typeof PhysicsS>;
  link?: z.infer<typeof LinkS>;
  model?: string;
}
export type InteractDef = z.infer<typeof InteractS>;
export type ClothDef = z.infer<typeof ClothS>;
export type DeviceDef = z.infer<typeof DeviceS>;
export type PhysicsDef = z.infer<typeof PhysicsS>;
export type LinkDef = z.infer<typeof LinkS>;

/** Fields of a scene node; shared by NodeS and ComponentFileS. */
const nodeFields = () => ({
    id: z
      .string()
      .regex(/^[A-Za-z_][\w-]*$/, 'ids may contain letters, digits, _ and -')
      .optional(),
    note: z.string().optional().describe('Free-form comment'),
    use: z.string().optional().describe('Instantiate a component by name'),
    params: z.record(z.string(), NumS).optional().describe('Variables for this node and its children'),
    at: Vec3S.optional().describe('Local position'),
    rot: Vec3S.optional().describe('Local rotation, degrees (XYZ order)'),
    scale: z.union([NumS, Vec3S]).optional(),
    geo: GeoS.optional(),
    mat: z.union([z.string(), MaterialS]).optional().describe('Material name or inline material'),
    children: z.array(NodeS).optional(),
    place: PlaceS.optional(),
    array: z
      .strictObject({ count: NumS, step: Vec3S })
      .optional()
      .describe('Build count copies, each offset by step (local) with $i = copy index in scope'),
    mirror: z.array(AxisS).optional().describe('Add mirrored copies across the parent\'s axis planes'),
    generator: z.string().optional().describe('Name of a registered TypeScript generator'),
    light: LightS.optional(),
    castShadow: z.boolean().optional(),
    receiveShadow: z.boolean().optional(),
    visible: z.boolean().optional(),
    interact: InteractS.optional(),
    collider: ColliderS.optional(),
    faces: z
      .strictObject({
        right: MatRefS.optional(),
        left: MatRefS.optional(),
        top: MatRefS.optional(),
        bottom: MatRefS.optional(),
        front: MatRefS.optional(),
        back: MatRefS.optional(),
      })
      .optional()
      .describe('Per-face materials for a box (local axes: right +x, left -x, top +y, bottom -y, front +z, back -z); other faces use mat'),
    cloth: ClothS.optional(),
    movable: z
      .union([z.boolean(), z.number().min(0).max(1)])
      .optional()
      .describe('Moves at runtime (rocker, drawer, vane): kept out of the static mesh merge and the surface bake (uses volume AO). In a drawer, a number is the fraction of the drawer travel it follows (0.5 for a middle slide member)'),
    device: DeviceS.optional().describe('An appliance powered through electrical feeds; the viewer switches it on and off'),
    physics: PhysicsS.optional().describe('A loose object moved by the physics simulation (it is kept out of the static merge and the bake)'),
    link: LinkS.optional().describe('A link to another page: a click opens a popover with a button that goes there. Works on fixed things and on the monitors on the arm (they can still be dragged)'),
    model: z
      .string()
      .optional()
      .describe('Make and model shown when pointing at it, e.g. "Logitech MX Keys S". The smallest thing with a model round the point wins, so a webcam on a monitor shows its own'),
});

export const NodeS: z.ZodType<NodeDef> = z.lazy(() => z.strictObject(nodeFields()));

// ---------------------------------------------------------------- component files

/** `components:` entry: a path to a component file (relative to the file that lists it), or an inline node. */
export const ComponentRefS = z.union([
  z.string().regex(/\.ya?ml$/, 'expected a path to a .yaml component file').describe('Component file, relative to this file'),
  NodeS,
]);

export interface ComponentFileDef extends NodeDef {
  component: string;
  materials?: Record<string, MaterialDef>;
  components?: Record<string, string | NodeDef>;
}

/**
 * One component per file (room/components/*.yaml). The file is a node (the
 * component's root) plus the materials it needs and the components it uses.
 * Its `params` are the defaults an instance can override.
 */
export const ComponentFileS: z.ZodType<ComponentFileDef> = z.lazy(() =>
  z.strictObject({
    component: z.string().regex(/^[A-Za-z_]\w*$/).describe('Component name, used with `use:`; must match the name it is listed under'),
    ...nodeFields(),
    materials: z.record(z.string(), MaterialS).optional().describe('Materials this component needs; the room file can override them by name'),
    components: z.record(z.string(), ComponentRefS).optional().describe('Components this one uses, by name'),
  }),
);

// ---------------------------------------------------------------- camera

export const CameraS = z.strictObject({
  fov: z
    .number()
    .min(20)
    .max(120)
    .optional()
    .describe('Field of view in degrees across the longer screen axis (horizontal on landscape), default 75. Narrow portrait screens (phones) widen it so ~50° fits across, up to 90° tall'),
  mode: z
    .enum(['walk', 'fly'])
    .optional()
    .describe('walk = fixed eye height, fly = free vertical movement (Q/E)'),
  speed: z.number().positive().optional().describe('Metres per second, default 1.4'),
  eyeHeight: NumS.optional().describe('Walk mode eye height, default start.position y'),
  radius: z.number().min(0.05).optional().describe('Radius of the walker\'s body (a capsule from the floor to just above eye height) that collides with the room, default 0.2'),
  pitch: z.tuple([z.number(), z.number()]).optional().describe('[min, max] look pitch, degrees'),
  start: z.strictObject({ position: Vec3S, lookAt: Vec3S }),
  bounds: z
    .strictObject({ min: Vec3S, max: Vec3S })
    .describe('Axis-aligned box the camera position must stay inside (a safety limit; walls and furniture are physics colliders)'),
});
export type CameraDef = z.infer<typeof CameraS>;

// ---------------------------------------------------------------- environment

export const EnvironmentS = z.strictObject({
  exposure: z.number().positive().optional(),
  background: ColorS.optional().describe('Daytime sky colour'),
  nightBackground: ColorS.optional(),
  ambient: z
    .strictObject({ sky: ColorS.optional(), ground: ColorS.optional(), intensity: z.number().min(0).optional() })
    .optional(),
  reflections: z.number().min(0).optional().describe('Environment reflection intensity'),
  sun: z
    .strictObject({
      lat: z.number().min(-90).max(90),
      lon: z.number().min(-180).max(180),
      utcOffset: z.number().min(-12).max(14).describe('Hours: the room\'s timezone, where the sun is for a time on the slider'),
      northOffsetDeg: z.number().optional().describe('Compass bearing the room\'s -z axis faces'),
      time: z
        .string()
        .regex(/^(now|\d{1,2}:\d{2})$/)
        .optional()
        .describe('"now" (the visitor\'s clock, in the browser\'s timezone) or "HH:MM"'),
      date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
      intensity: z.number().min(0).optional(),
      shadowMapSize: z.number().int().min(256).max(8192).optional(),
    })
    .optional(),
});
export type EnvironmentDef = z.infer<typeof EnvironmentS>;

// ---------------------------------------------------------------- electrical

const NodePathS = z
  .string()
  .describe('Build path of a node, ids joined by "/", e.g. "dressingBoard/main/fan" or "ceilingLights/white"');

export const CircuitS = z.strictObject({
  note: z.string().optional(),
  label: z.string().optional().describe('Short name shown on the switchboard panel, e.g. "Ceiling lights"'),
  on: z.boolean().optional().describe('Initial state, default false (the viewer remembers changes)'),
  kind: z
    .enum(['light', 'fan', 'power', 'signal', 'spare'])
    .describe('light/fan = switched fixtures, power = switched sockets, signal = TV/phone outlets, spare = switch wired to nothing'),
  switches: z
    .array(NodePathS)
    .optional()
    .describe('Switch modules that control the circuit; two or more are wired two-way, so any one of them toggles it'),
  regulator: NodePathS.optional().describe('Fan speed regulator module'),
  loads: z
    .array(NodePathS)
    .optional()
    .describe('What it powers or serves: light nodes (every light under them), the fan, socket or jack modules'),
});
export type CircuitDef = z.infer<typeof CircuitS>;

export const CableS = z.strictObject({
  note: z.string().optional(),
  from: NodePathS.describe('Supply end: a socket module (a plug is drawn in it, cord leaving downwards) or an outlet marker'),
  to: NodePathS.describe('Appliance end, usually a powerIn marker node in the appliance component'),
  via: z.array(Vec3S).optional().describe('Room-space points the cord passes through, in order (it runs smoothly through them)'),
  color: z.enum(['black', 'white']).optional().describe('Default black'),
  r: NumS.optional().describe('Cord radius, default 3.5 mm'),
});
export type CableDef = z.infer<typeof CableS>;

export const ElectricalS = z.strictObject({
  circuits: z.record(z.string().regex(/^[A-Za-z_]\w*$/), CircuitS).describe('Circuits by name'),
  feeds: z
    .record(z.string(), z.union([NodePathS, z.array(NodePathS)]))
    .optional()
    .describe('What is plugged in: socket, jack or appliance path -> the appliance(s) it supplies'),
  cables: z.array(CableS).optional().describe('Visible power cords, each following a feed'),
});
export type ElectricalDef = z.infer<typeof ElectricalS>;

// ---------------------------------------------------------------- room

export const RoomS = z.strictObject({
  version: z.literal(1),
  name: z.string().optional(),
  units: z.literal('m').optional(),
  seed: z.number().int().optional(),
  quality: z
    .strictObject({
      curveSegments: Count.optional().describe('Segments for round shapes, default 32'),
      bevelSegments: Count.optional().describe('Segments for bevels/rounded corners, default 3'),
      bevel: z
        .number()
        .min(0)
        .optional()
        .describe('Edge radius (m) every box gets unless it sets its own bevel, drawn by shading only. Default 0.003'),
    })
    .optional(),
  vars: z.record(z.string(), NumS).optional().describe('Global variables, referenced as $name'),
  materials: z.record(z.string(), MaterialS).optional(),
  components: z
    .record(z.string(), ComponentRefS)
    .optional()
    .describe('Reusable parametric objects: name -> component file path (or an inline node)'),
  environment: EnvironmentS.optional(),
  camera: CameraS,
  scene: z.array(NodeS),
  electrical: ElectricalS.optional().describe('Wiring: which switch controls what, and what is plugged in where'),
});
export type RoomDef = z.infer<typeof RoomS>;
/** A room after its component files are loaded: every component is a node. */
export type ResolvedRoomDef = Omit<RoomDef, 'components'> & { components?: Record<string, NodeDef> };

// ---------------------------------------------------------------- helpers

function exactlyOne(
  v: Record<string, unknown>,
  keys: readonly string[],
  ctx: z.RefinementCtx,
  what: string,
) {
  const present = keys.filter((k) => v[k] !== undefined);
  if (present.length !== 1) {
    ctx.addIssue({
      code: 'custom',
      message:
        present.length === 0
          ? `${what} needs one of: ${keys.join(', ')}`
          : `${what} has more than one kind (${present.join(', ')}); use exactly one`,
    });
  }
}
