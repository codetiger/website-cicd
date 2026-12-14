# Room file format

The room is [`room.yaml`](room.yaml) plus one file per component in
[`components/`](components). `src/room/schema.ts` (Zod) is the source of truth for the format;
`npm run schema` regenerates the `*.schema.json` files that give editors autocomplete.

## Definition format

Units are metres and degrees. Axes: `+x` right, `+y` up, `-z` toward the back wall.
Any number may be an expression string that references `vars`, component `params`
or `$i` inside an `array`: `"$W / 2 - 0.25"`, `"max($w, 0.4)"`.
Lengths can carry units: `"15ft 9in"`, `"26in"`, `"30cm"` (a bare number is metres).
Expressions support `+ - * / %`, parentheses, `min max abs floor ceil round sqrt sin cos` (degrees) and `pi`.

### Top level

| key | purpose |
|---|---|
| `version` | always `1` |
| `vars` | global variables (room measurements) |
| `materials` | named materials |
| `components` | reusable parametric objects, instantiated with `use:`: name -> component file path (or an inline node) |
| `environment` | exposure, sky colours, ambient light, reflections, sun |
| `camera` | start pose, movement mode, **bounds** and exclusion zones |
| `scene` | the object tree |
| `electrical` | wiring: which switch controls which lights, fan or sockets, and what is plugged in where |

### Nodes

```yaml
- id: lamp                     # referable as "lamp" or by path "desk/lamp"
  use: someComponent           # optional: instantiate a component
  params: { w: 0.7 }           # variables for this node and its children
  geo: { ... }                 # one geometry (see below), or:
  generator: books             # a registered TypeScript generator
  mat: oak                     # material name or inline { base: "#hex", ... }
  at: [x, y, z]                # local position
  rot: [x, y, z]               # degrees
  scale: 1 | [x, y, z]
  place: { ref: top, side: top, align: { x: left, z: back }, gap: 0, offset: [0.1, 0, 0.08] }
  array: { count: 5, step: [0, 0.37, 0] }   # rebuilt per copy with $i
  mirror: [x, z]               # mirrored copies across the parent's axis planes
  light: { type: spot, intensity: 3, angle: 85, dir: [0.3, -1, 0.3], castShadow: true }
  interact: { action: board, hint: "E1 · Dressing table" }   # click target (see Interaction)
  movable: true                # moves at runtime: not surface-baked, merged as a skinned part (0..1 = drawer share)
  device: { kind: tv, label: TV, screen: screen, image: screens/screensaver.svg }  # an appliance
  collider: box                # physics shape of this subtree: box | hull | mesh | none (default: a box per mesh)
  physics: { body: dynamic, mass: 0.62, shape: sphere, restitution: 0.8 }   # a loose object (see Interaction)
  cloth: { pinned: [top], colliders: [headrest] }   # simulated cloth (on a plain group: colliders only)
  link: { href: /blog/, title: Blog, text: "...", cta: Open the blog }   # a click offers to go to another page (see Interaction)
  children: [ ... ]
```

**Placement** (`place`) is the main way to position things. The node's bounding box is
moved against a side of `ref`'s bounding box (world axes):

- `side`: `top` (default), `bottom`, `left`, `right`, `front`, `back`, `center`
- `align` per other axis: `center`, `min`/`max` (aliases `left`/`right`, `bottom`/`top`,
  `back`/`front`), or `keep` to leave the `at` value. Top/bottom default to centring on x and z.
  Sides default to centring horizontally and keeping y.
- `ref` must be defined earlier. It resolves relative to the current component/parent
  first, then globally.

### Component files

Each component lives in its own file and is listed by name in the room file. Paths
are relative to the file that lists them:

```yaml
# room.yaml
components:
  desk: components/desk.yaml
  monitor: components/monitor.yaml
```

A component file is the component's root node plus its name, the materials it
needs and the components it uses itself:

```yaml
# yaml-language-server: $schema=../component.schema.json
component: desk                 # must match the name it is listed under
note: Plywood desk ...          # what it is, with its item ID
params:                         # defaults; an instance overrides them with `params:`
  length: "47in"
  depth: "24in"
materials:                      # added to the room's library
  laminate: { base: "#AB9B91", rough: 0.55 }
components:                     # components this one uses, relative to this file
  drawerKnob: drawerKnob.yaml
children: [ ... ]               # or geo / generator, like any node
```

Instantiate it like any component, and give it an `id`, its own `at`/`rot`, `params`
and extra `children`:

```yaml
- id: desk
  use: desk
  params: { length: $deskLen }
  at: [...]
  children: [ ... ]             # built inside the desk's frame and scope
```

Rules:
- Component materials share one library. A material of the same name in the room file
  overrides the component's, so the room can re-colour a component without editing it.
  Two component files defining one name differently is an error.
- Inside a component, use its `params` (and `$i`), not room `vars`, so the file stands
  on its own. Room `vars` are visible, but the room passes values in through `params`.
- An instance's `at`, `rot`, `scale`, `array` and `place` are evaluated in the parent's
  scope plus the instance params, so `$h` in a webcam's `at` is the monitor's height
  even if the webcam component has an `h` param of its own.
- When a component uses another (`use:` at its root), the outer level's params win
  over the inner one's defaults.
- Each file says what its local frame is (origin and facing) in its header comment.

### Geometry

| kind | fields |
|---|---|
| `box` | `size: [x, y, z]`, `bevel` (edge radius in metres, default `quality.bevel` = 3 mm; `0` = sharp) |
| `roundedBox` | `size`, `radius` |
| `cylinder` | `r` or `rTop`/`rBottom`, `h`, `open` |
| `cone`, `sphere`, `capsule`, `torus` | `r`, `h`, `tube`, `arc` as applicable |
| `plane` | `size: [w, h]`, `segments` (faces +z) |
| `extrude` | `shape` (`rect`, `roundedRect`, `circle`, `polygon`, with `holes`), `depth`, `bevel`, `axis` |
| `lathe` | `profile: [[r, y], ...]` revolved around Y |
| `tube` | `points: [[x, y, z], ...]`, `r` |
| `union` / `subtract` / `intersect` | list of geometries (each may have `at`/`rot`) |

### Materials

glTF-style PBR fields: `base`, `rough`, `metal`, `opacity`, `transmission`, `ior`,
`thickness` (glass), `clearcoat`, `sheen`, `emissive`, `emissiveIntensity`, `doubleSided`,
and `texture: { proc: wood | marble | noise | fabric | checker | grid | cuttingMat | leather | screen | image, color2, scale, offset, rotate, mapping, grout }`.
`proc: image` shows the picture at `src` (a path under `public/`, e.g. `screens/resume.jpg`), usually with `mapping: native`; the viewer waits for it before showing the room.
`rotate` turns the texture in degrees, e.g. `90` for vertical wood grain on a door.
`scale` may be `[u, v]` for non-square prints (the cutting mat uses `[0.30, 0.45]` with `offset: [0.5, 0.5]`).
For tiles, set `scale` to the tile size and add `grout: { color, width }` (metres).

Box edges are rounded by shading alone: near an edge the normal bends towards the next face,
so edges catch a thin highlight while the outline and the bake's flat faces stay as they are.
Untextured materials (except glass) also get a faint variation in colour and roughness.

A box can take a different material per face with `faces: { top, bottom, left, right, front, back }`
(local axes: right = +x, top = +y, front = +z); faces not listed use `mat`.

Glossy surfaces reflect the room itself: the viewer captures a reflection probe from the room
centre and refreshes it when the time of day changes. `environment.reflections` sets its strength.

### Camera

```yaml
camera:
  mode: walk              # walk = fixed eye height, fly = Q/E vertical
  fov: 75                 # degrees across the longer screen axis (horizontal on landscape)
  eyeHeight: 1.6
  start: { position: [x, y, z], lookAt: [x, y, z] }
  pitch: [-70, 70]
  radius: 0.2             # the walker's body: a capsule from the floor to just above the eyes
  bounds:
    min: [x, y, z]        # the camera position is also clamped to this box
    max: [x, y, z]
```

The walker collides with the room through the physics (see Interaction): walls and furniture
stop it, so there are no hand-made exclusion zones.

### Electrical

Switches and sockets are ordinary nodes (`switchPlate` with `switchModule`,
`socketModule`, ... children). The wiring refers to them by path, which is the ids
joined by `/`. Array copies are named `id_1`, `id_2`, and so on. The build reports
any path that doesn't exist, and any switch listed in two circuits.

```yaml
electrical:
  circuits:
    fan:
      label: Fan               # name on the switchboard panel
      on: false                # initial state (the viewer then remembers changes)
      kind: fan                # light | fan | power | signal | spare
      switches: [dressingBoard/main/fan, wardrobeBoard/fan]   # two or more = two-way
      regulator: dressingBoard/main/fanSpeed
      loads: [ceilingFan]      # light nodes, the fan, socket or jack modules
  feeds:                       # what is plugged in: source -> appliance(s)
    tvBoard/main/socket2: tv
    stabiliser: ac             # devices can pass power on (stabiliser, UPS)
  cables:                      # power cords, each along a feed (checked)
    - from: tvBoard/main/socket2   # a plug is drawn in it; the cord leaves it downwards
      to: tv/powerIn               # marker node in the appliance; its +z runs along the cord
      via: [[3.337, 0.80, 2.99], [3.346, 1.00, 3.042]]   # room coordinates the cord runs through
      color: black                 # black | white
```

Lit materials under a circuit's loads and switches, and under each `device`, get their own
copy per circuit or device at build time, so switching one never dims another that
happened to share the material (and the bake sees the same meshes as the viewer).

Errors and warnings appear in the top-right panel and the console with the YAML line.
A definition that fails validation keeps the previous room on screen.

## Interaction

Everything is driven from the room files; `src/interaction/` has no room ids in it.

- **Switchboards**: a node with `interact: { action: board, hint }`. Pointing at it lights
  a frame round the plates; clicking opens a panel floating next to it with its modules left
  to right as on the wall: switches (with what they control, two-way partners and what is
  plugged in), the fan speed regulator and info rows for TV cable or phone jacks. Rockers and
  the regulator knob move on the wall (`movable` in `switchModule.yaml`/`regulatorModule.yaml`).
  Switch positions are saved in `localStorage` (`voxelroom:electrical:v1`; clear it to go back
  to the `on:` values).
- **Circuits**: `light` circuits fade their lights (and the baked GI) and the lit materials
  under their loads; `fan` spins the fan's `fanRotor` up and down at the regulator's speed and
  lights that many speed dots; a switch's own lit parts (the AC switch LED) follow its circuit.
- **Devices** (`device:`) get power through `feeds`: `tv` and `monitor` light their `screen`
  child (`image` shows a still picture; black when off), `stabiliser` waits a few seconds
  before passing power on, `ups` passes it on, `ac` beeps, lights its `display` and swings its
  `vane` open.
- **Links**: `link: { href, title, text, cta }` on a node makes it lead to another page. Pointing at it
  shows its title; a click opens a popover over it with `text` and a button (`cta`, default
  "Open <title>") that opens `href` in a new tab (the room stays where it was); Enter follows it
  and Esc closes it. The popover looks like the
  switchboard panel but is plain DOM kept over the thing as the view moves, not a CSS 3D panel:
  Safari hit-tests CSS 3D elements in the wrong place, so the browser clicks the link natively
  (with the mouse captured, a click at the crosshair presses what is under it). It works on things that don't move (found through a box round them,
  like the boards) and on the monitors on the arm (found through their colliders): a click on a
  monitor opens its link and a drag still moves it. On the site, the left monitor links to `/blog/`,
  the right one to `/projects/` (their `device.image` is a screenshot of each page) and the printed
  résumé on the desk (F33) to the static résumé page `/resume/resume` (not the game at `/resume/`).
- **Drawer**: `interact: { action: drawer, travel }` on a drawer modelled pulled out (F19, the
  keyboard drawer) slides it (the node itself if it is `movable`, else its `movable` children)
  back by `travel` along its local -z; `{ action: drawer, pull }` on one modelled closed slides it
  out by `pull` along its local +z. A number `movable` follows that share (e.g. 0.5 for a middle
  slide member). A click opens or closes it on a spring, with a bump at the end stops; R puts it
  back as modelled. The desk's three drawers (`desk.yaml`), the TV unit's three and the dressing
  table's two (`tvUnit.yaml`) are each an empty white box behind the front, sliding out by
  three quarters of its depth; things kept in one go in its `box`.
  Sliding doors are drawers too: a `movable` node turned so its local +z points along the track
  (`rot: [0, 90, 0]`, its door turned back inside it), as the F9 wardrobe's three (`wardrobe.yaml`).
  Before anything slides, it checks what it would run into, by the boxes of their meshes (meshes
  under `collider: none` don't count: the outer doors' fins, which the middle door passes over).
  Something that slides the same way (the other door on its track) is pushed shut along with it.
  Anything else (an open drawer behind a closing sliding door), or something that can't be pushed
  far enough, stops it: it slides up to it, bumps and goes back. The wardrobe's three drawers
  sit behind its doors, one per area, between packers that keep them clear of the door edges.
- **Doors**: `interact: { action: door, swing }` on a hinged door swings it (the node itself if it is
  `movable`, else its `movable` children) about its local y axis by `swing` degrees from the closed,
  modelled position; the sign gives the direction. Put the node's origin on the hinge line. A click
  opens or closes it on a spring, with a hinge click and a soft-close shut; R closes it. Its collider
  follows it, so it pushes loose things, and listed in a curtain's `cloth.colliders` it pushes the
  cloth too. The F11 wall cupboard (`wallCupboard.yaml`) has one per `bay`: each bay is the
  cupboard behind its door, so things kept in it belong under that bay. Its right door is hinged
  on its right and swings into the W2 curtain, which it presses back against the wall.
  The F10 loft (`loft.yaml`) has six, opening in pairs to 90° (further, neighbours would meet),
  in front of one open space with no partitions (`inside`), a 3" stopper along its top and 3"
  dividers behind the seams that hold a pair's hinges; its leftmost door, hinged at the left
  wall, opens 33° before it meets the W1 curtain rail's end cap (`swingFirst` in `room.yaml`).
- **Curtains**: `interact: { action: curtain }` on a cloth half. A click draws it open or
  closed: the hooks slide along the rail and the cloth is simulated (it cannot stretch, it
  swings, and it settles into the generator's folds), colliding with the wall and the boxes of
  the objects in `cloth.colliders` (on the half or an ancestor). A collider that is `movable`
  (a door) is followed as it moves, and the cloth stays on the side of it it came from. The cloth
  is never pushed out of a box towards the wall, so a curtain that starts out dipping into one
  (W1's drawn-back stack over the headrest) settles in front of it when the room opens. It
  sleeps once it has kept within 1 mm of where it came to rest for half a second. Closing
  curtains dims the baked skylight.
- **Physics** (`src/physics/`, [Jolt Physics](https://github.com/jrouwe/JoltPhysics) as
  [jolt-physics](https://github.com/jrouwe/JoltPhysics.js) WebAssembly, loaded after the first frame):
  - Every static mesh is a box collider in its own frame; `collider:` on a node replaces its
    subtree with one `box`, a convex `hull` or a triangle `mesh`, or `none` (cords). The node
    `floor` is its own group, so a chair's casters roll on it without friction. Each static
    collider is its own body, filtered by group and mask (Jolt's object layers).
  - Things that move by themselves (drawer, fan rotor, AC vane, rockers, monitors, doors) are
    kinematic bodies that follow them, so they push loose things.
  - `physics: { body: dynamic, mass, ... }` makes a loose object: a ball (`shape: sphere`), its
    meshes' convex hull (`hull`, a pillow) or a box per mesh (`parts`).
    `carry` (default for a sphere) makes it one you pick up and throw rather than push. `planar` keeps it upright on the floor, turning about the vertical
    only (a chair on casters); with `swivel` the generator's `base` child keeps its heading
    while the `swivel` child (the seat) turns with the body. `damping` is its rolling resistance.
  - The walker is a capsule moved by a virtual character (`CharacterVirtual`): it slides
    along walls and furniture and pushes loose things. Curtains give way to the walker and to loose objects.
  - Holding: press and drag a loose object, a monitor or a curtain (or hold the button / finger
    still for a moment). A loose object is pulled by a spring at the point you hold (a chair
    follows the pointer across the floor); a ball (by its centre) or a pillow (`carry`,
    hanging from where you took it) is carried and keeps its speed when you let go. A click kicks the ball and tosses a pillow.
    Impacts make sounds (a pillow only a soft one).
  - **Monitor arm**: `interact: { action: arm, holds: [monitorLeft, monitorRight] }` on an
    `ldtDualArm` instance; the held monitors must be `movable`. Dragging a monitor moves its
    VESA plate; the arm is re-solved with the generator's own solver (`solveArm`), so it stays
    within the real arm's range, and the monitor's box stops it against the wall, the desk, the
    cupboard and the other monitor. The cords that end on it bend with it.
  - Positions are saved in `localStorage` (`voxelroom:physics:v1`), ignored when the room file
    moves things; the HUD's ↺ button (or `R`) puts them back. `B` draws the colliders.
- Sounds are synthesized (Web Audio) and positioned in the room; they start after the first
  click or key.

Moving parts are left out of the surface bake (they use the volume AO, plus a sphere of
ambient occlusion each for the chair, the ball and the monitors since the bake can't know where
they are) and are merged into one skinned mesh per material: every moving object is a bone,
so the whole room still draws in a few calls. Adding `movable`, `physics` or cables changes
the bake: re-run `npm run bake`. The bake file records a hash of what it was baked from;
if the room no longer matches, the viewer says so in the console and bakes live instead.

## Generators

Things that are awkward to describe declaratively are TypeScript generators, one module each
in `src/builder/generators/` and registered in `index.ts`. A node uses one with
`generator: <name>` and `params`; a component file can wrap it to hold its default params
and materials (see `room/components/monitorArm.yaml`):

- `basketball`: size 7 basketball (orange pebbled rubber, black channels).
- `ceilingFan`: Atomberg Renesa 3-blade BLDC ceiling fan.
- `cushion`: domed velvet headrest cushion.
- `ldtDualArm`: the LUMI LDT52-C024 dual gas-spring monitor arm, built to its datasheet. Give it
  the VESA plate targets (`lx ly lz`, `rx ry rz`, relative to the base) and it solves the forearm
  tilt and elbow position to reach them. If the real arm could not (out of its height range or
  reach, elbow in the wall or the monitor, arms crossing, head past its 90° swivel), it draws the
  closest pose and reports a warning. Each arm is a chain of bones (lower arm, elbow block,
  links, gas spring, head) so the viewer can re-pose it at runtime (`armRigs`, `armFrames`).
- `mirror`: planar reflection mirror.
- `mxMaster`: sculpted Logitech MX Master 3S mouse.
- `styluxChair`: The Sleep Company Stylux ergonomic office chair (mesh back, headrest, 4D arms,
  chrome five-star base). Takes the seat height, recline, headrest lift and arm height; warns
  outside the product's ranges. Its `base` and `swivel` children move separately.
- `wristRest`: domed pill and kidney-bean gel wrist rests.

A generator gets its params, a seeded `rng`, the material library and `warn(message)`;
warnings show in the overlay and in `npm run check`.
