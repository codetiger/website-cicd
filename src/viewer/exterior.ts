import * as THREE from 'three';
import { CityExterior } from './cityExterior';
import { replaceOnce, stripInteriorLights } from './shaderUtils';

/**
 * Exterior architecture and ground environment seen through the room's windows.
 *
 * Kept strictly outside `room.root` so it does not expand the room's bounding box,
 * sun shadow frustum, lightmap UV2 atlas, 3D GI/AO volumes, or plan view.
 *
 * Coordinate system (matches room/room.yaml):
 *   Origin (0, 0, 0) = Unit 02 Bedroom 1 NW corner at 13th-floor finish level.
 *   +x = East, +z = South, -z = North, -x = West, +y = Up.
 *
 * Building layout (from 02 series + 01 series architectural floor plans & key plan):
 *   - Stilt (3.8 m) + Ground + 15 residential floors (3.0 m floor-to-floor).
 *   - Our room is Unit 02 Bedroom 1 (11'0" x 15'9") on the 13th floor (f = 0).
 *     Floors 14 & 15 + terrace parapet rise above; 13 floors + stilt drop below.
 *   - Facade: slightly darker warm cream plaster with sand-taupe slab bands.
 *   - West window (W1): completely open outside; oblique view of Balcony 2 &
 *     Bedroom 3 to the North, campus ground ~42.8 m below, and horizon sky.
 *   - South window (W2): overlooks the West-facing courtyard between 02 and 01:
 *       * East side (center area): Lift shaft in the center (solid, no windows)
 *         flanked on North and South by steps-walkway bays, each with a window
 *         recessed 1.5' (0.457 m) deep from the outer wall and positioned midway
 *         between floors (+1.5 m half-floor offset from room windows).
 *       * South side (across courtyard): Unit 01 North facade — only its Wash /
 *         Kitchen wall (10'9" wide) and single kitchen/wash window are visible;
 *         Unit 01's Living room to the East is screened by the center core.
 *       * South-West edge: open vertical strip of sky and ground beyond 01's NW corner.
 */

// Room dimensions (meters, matching room/room.yaml)
const ROOM_W = 11 * 0.3048; // 3.3528 m
const ROOM_L = (15 + 9 / 12) * 0.3048; // 4.8006 m
const WALL_T = 6 * 0.0254; // 0.1524 m
const WIN_W = 48 * 0.0254; // 1.2192 m
const WIN_H = 54 * 0.0254; // 1.3716 m
const WIN_SILL = 36 * 0.0254; // 0.9144 m
const W1_Z = (26 + 24) * 0.0254; // 1.27 m
const W2_X = ROOM_W - (24 + 24) * 0.0254; // 2.1336 m

// Vertical structure: Stilt + Ground + 15 floors, our room is floor 13 (f = 0)
const FLOOR_H = 3.0;
const FLOOR_MIN = -13; // Ground floor (13 levels below 13th floor)
const FLOOR_MAX = 2; // 15th floor (2 levels above 13th floor)
const STILT_H = 3.8;
export const GROUND_Y = FLOOR_MIN * FLOOR_H - STILT_H; // -42.8 m

// Outer faces of Bedroom 1 (small clearance so nothing ever clips into room.root)
const WEST_FACE = -(WALL_T + 0.004); // -0.1564 m
const SOUTH_FACE = ROOM_L + WALL_T + 0.004; // 4.957 m

// Courtyard & center-core geometry (calibrated directly from key plan & 01/02 plans)
// Scale reference: Unit 02 Bedroom 1 outer width = 3.661 m (x = -0.156 .. 3.505)
const UNIT01_NORTH_Z = 19.0; // North outer wall of Unit 01 Wash/Kitchen (14.04 m South of 02)
const UNIT01_WEST_X = WEST_FACE; // -0.1564 m, aligned with Unit 02 Bedroom 1 West wall
const UNIT01_KITCHEN_W = (10 + 9 / 12) * 0.3048 + 2 * WALL_T; // 10'9" + walls ≈ 3.58 m
const UNIT01_KITCHEN_EAST_X = UNIT01_WEST_X + UNIT01_KITCHEN_W; // ≈ 3.425 m

// Exact stepped West profile of the center area between Unit 02 (z=4.96) and Unit 01 (z=19.00):
//   [4.96 .. 6.55]   North air gap (1.60 m wide, open East to x = 8.36 m)
//   [6.55 .. 10.28]  North steps-walkway block (outer West face x = 3.505 m, 1.5' recessed window)
//   [10.28 .. 12.01] Center upper indent (West face recessed to x = 5.50 m)
//   [12.01 .. 14.41] Center lower step / lift shaft (West face at x = 4.57 m)
//   [14.41 .. 17.47] South steps-walkway block (outer West face x = 3.505 m, 1.5' recessed window)
//   [17.47 .. 19.00] South air gap (1.53 m wide, open East to x = 8.43 m)
const GAP_BACK_X = 8.4; // East wall closing the North & South air-gap slots
const CORE_OUTER_X = ROOM_W + WALL_T; // 3.5052 m (aligned with Bedroom 1's East outer wall)
const CORE_RECESS_DEPTH = 1.5 * 0.3048; // 1.5' = 0.4572 m deep window recess
const CORE_WINDOW_X = CORE_OUTER_X + CORE_RECESS_DEPTH; // 3.9624 m
const CORE_INDENT_N_X = 5.5;
const CORE_INDENT_S_X = 4.57;
const CORE_BACK_X = 11.2;

const STAIR_N_Z0 = 6.55;
const STAIR_N_Z1 = 10.28;
const INDENT_N_Z0 = 10.28;
const INDENT_N_Z1 = 12.01;
const INDENT_S_Z0 = 12.01;
const INDENT_S_Z1 = 14.41;
const STAIR_S_Z0 = 14.41;
const STAIR_S_Z1 = 17.47;

const STAIR_WIN_W = 1.15;
const STAIR_WIN_H = 1.35;
const STAIR_RECESS_PAD_SIDE = 1.0 * 0.3048; // 1' expansion on either side of the window
const STAIR_RECESS_PAD_BELOW = 4.0 * 0.3048; // 4' expansion below the window
const STAIR_N_WIN_Z = (STAIR_N_Z0 + STAIR_N_Z1) * 0.5; // 8.415 m
const STAIR_S_WIN_Z = (STAIR_S_Z0 + STAIR_S_Z1) * 0.5; // 15.94 m
// Mid-landing vertical offset: half a floor (+1.5 m) above floor slab,
// so window spans [f*FLOOR_H + 2.40 .. f*FLOOR_H + 3.75] (midway between room windows)
const STAIR_WIN_Y_OFFSET = FLOOR_H * 0.5 + 0.9; // sill at +2.40 m relative to floor f

interface BoxSpec {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  z0: number;
  z1: number;
  tint?: number;
}

interface WindowSpec {
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  facing: 'N' | 'S' | 'W' | 'E';
  chajja?: boolean;
  /** Staircase/corridor light stays warmly lit at night; apartments vary deterministically. */
  kind: 'room' | 'kitchen' | 'stair';
  seed: number;
  ao: number;
}

interface BalconySpec {
  x0: number;
  x1: number;
  y: number;
  z0: number;
  z1: number;
  openW?: boolean;
  openN?: boolean;
  ao: number;
}

export class ExteriorScene {
  readonly root = new THREE.Group();
  private geometries: THREE.BufferGeometry[] = [];
  private materials: THREE.Material[] = [];
  private textures: THREE.Texture[] = [];

  private litWindowMat!: THREE.MeshBasicMaterial;
  private litWindowWarmMat!: THREE.MeshBasicMaterial;
  private stairLightMat!: THREE.MeshBasicMaterial;
  private stiltLampMat!: THREE.MeshBasicMaterial;
  private city = new CityExterior(GROUND_Y);
  private lastDaylight = 1;
  private groundUniforms!: {
    uHorizonColor: { value: THREE.Color };
    uDaylight: { value: number };
    uSunDir: { value: THREE.Vector3 };
    uSunColor: { value: THREE.Color };
  };

  constructor() {
    this.root.name = 'exterior';
    this.buildMaterialsAndScene();
    this.root.add(this.city.root);
  }

  /** Loads the map-based blocky city exterior around Jones Blazia asynchronously. */
  loadCity(onReady?: () => void) {
    void this.city.load(() => {
      this.city.update(this.lastDaylight);
      onReady?.();
    });
  }

  /** Update exterior lighting/haze/night windows for the current time of day. */
  update(daylight: number, sunDir: THREE.Vector3, sunColor: THREE.Color, horizonColor: THREE.Color) {
    this.lastDaylight = daylight;
    this.city.update(daylight);
    const nightGlow = THREE.MathUtils.smoothstep(1 - daylight, 0.35, 0.92);
    this.litWindowMat.color.setRGB(
      0.06 + nightGlow * 0.92,
      0.07 + nightGlow * 0.7,
      0.09 + nightGlow * 0.42,
    );
    this.litWindowWarmMat.color.setRGB(
      0.06 + nightGlow * 0.85,
      0.07 + nightGlow * 0.78,
      0.09 + nightGlow * 0.62,
    );
    // Staircase walkway lights: soft cool-warm hallway glow at night
    this.stairLightMat.color.setRGB(
      0.09 + nightGlow * 0.58,
      0.10 + nightGlow * 0.54,
      0.11 + nightGlow * 0.44,
    );
    this.stiltLampMat.color.setRGB(
      0.12 + nightGlow * 1.1,
      0.12 + nightGlow * 0.88,
      0.10 + nightGlow * 0.55,
    );

    if (this.groundUniforms) {
      this.groundUniforms.uHorizonColor.value.copy(horizonColor);
      this.groundUniforms.uDaylight.value = daylight;
      this.groundUniforms.uSunDir.value.copy(sunDir);
      this.groundUniforms.uSunColor.value.copy(sunColor);
    }
  }

  dispose() {
    this.city.dispose();
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    for (const t of this.textures) t.dispose();
    this.geometries.length = 0;
    this.materials.length = 0;
    this.textures.length = 0;
  }

  private trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    this.geometries.push(g);
    return g;
  }

  private trackMat<T extends THREE.Material>(m: T): T {
    this.materials.push(m);
    return m;
  }

  private trackTex<T extends THREE.Texture>(t: T): T {
    this.textures.push(t);
    return t;
  }

  private buildMaterialsAndScene() {
    const plasterTex = this.trackTex(createPlasterTexture());

    const creamMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshLambertMaterial({
          color: '#ffffff',
          map: plasterTex,
        }),
      ),
    );
    applyWorldSpaceWallMapping(creamMat, 0.35);

    const bandMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshLambertMaterial({
          color: '#ffffff',
          map: plasterTex,
        }),
      ),
    );
    applyWorldSpaceWallMapping(bandMat, 0.35);
    const chajjaMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshLambertMaterial({
          color: '#ffffff',
        }),
      ),
    );
    const frameMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshLambertMaterial({
          color: '#ecebe4',
        }),
      ),
    );
    const glassMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshPhongMaterial({
          color: '#2c3d4a',
          specular: '#8ea8ba',
          shininess: 110,
          transparent: true,
          opacity: 0.56,
        }),
      ),
    );
    const darkRoomMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshLambertMaterial({
          color: '#171b21',
        }),
      ),
    );
    this.litWindowMat = this.trackMat(new THREE.MeshBasicMaterial({ color: '#14171d' }));
    this.litWindowWarmMat = this.trackMat(new THREE.MeshBasicMaterial({ color: '#14171d' }));
    this.stairLightMat = this.trackMat(new THREE.MeshBasicMaterial({ color: '#1c2026' }));
    this.stiltLampMat = this.trackMat(new THREE.MeshBasicMaterial({ color: '#24221d' }));

    const railMetalMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshPhongMaterial({
          color: '#34363a',
          specular: '#6c7078',
          shininess: 35,
        }),
      ),
    );
    const railGlassMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshPhongMaterial({
          color: '#4e6872',
          specular: '#9ab4bf',
          shininess: 90,
          transparent: true,
          opacity: 0.42,
        }),
      ),
    );
    const ductMat = this.trackMat(
      stripInteriorLights(
        new THREE.MeshLambertMaterial({
          color: '#b8b0a3',
        }),
      ),
    );

    const wallBoxes: BoxSpec[] = [];
    const bandBoxes: BoxSpec[] = [];
    const chajjaBoxes: BoxSpec[] = [];
    const ductBoxes: BoxSpec[] = [];
    const windows: WindowSpec[] = [];
    const balconies: BalconySpec[] = [];

    // Single uniform slightly darker warm cream color across all walls
    const creamBase = new THREE.Color('#d7c8ae');
    const bandBase = new THREE.Color('#bda98d');
    const chajjaBase = new THREE.Color('#cfc0a5');

    const floorAo = (f: number) => {
      const t = THREE.MathUtils.clamp((f - FLOOR_MIN) / (FLOOR_MAX - FLOOR_MIN), 0, 1);
      return 0.56 + 0.44 * Math.pow(t, 0.7);
    };

    // -------------------------------------------------------------------------
    // 1. IMMEDIATE EXTERIOR DETAILS ON OUR OWN FLOOR (f = 0)
    // -------------------------------------------------------------------------
    // Exterior AC ODU ledge on Bedroom 1's left wall (South of W1)
    chajjaBoxes.push({
      x0: WEST_FACE - 0.52,
      x1: WEST_FACE,
      y0: 0.85,
      y1: 0.95,
      z0: 2.55,
      z1: 3.65,
      tint: 0.95,
    });

    // -------------------------------------------------------------------------
    // 2. REPEATED FLOORS: Ground (f = -13) through 15th floor (f = +2)
    // -------------------------------------------------------------------------
    const totalBotY = FLOOR_MIN * FLOOR_H; // -39.0 m
    const roofY = (FLOOR_MAX + 1) * FLOOR_H; // +9.0 m

    for (let f = FLOOR_MIN; f <= FLOOR_MAX; f++) {
      const y0 = f * FLOOR_H;
      const y1 = y0 + FLOOR_H;
      const ao = floorAo(f);

      // --- A. Unit 02: Bedroom 1 stack (floors above & below ours; skip f = 0) ---
      if (f !== 0) {
        wallBoxes.push({
          x0: WEST_FACE,
          x1: ROOM_W + WALL_T,
          y0,
          // Keep floor below (f = -1) clear of Bedroom 1's floor slab (y = -0.04 .. 0)
          y1: f === -1 ? -0.06 : y1,
          z0: -WALL_T,
          z1: SOUTH_FACE,
          tint: ao,
        });
        windows.push(
          {
            x: WEST_FACE,
            y: y0 + WIN_SILL + WIN_H / 2,
            z: W1_Z,
            w: WIN_W,
            h: WIN_H,
            facing: 'W',
            chajja: false,
            kind: 'room',
            seed: f * 31 + 1,
            ao,
          },
          {
            x: W2_X,
            y: y0 + WIN_SILL + WIN_H / 2,
            z: SOUTH_FACE,
            w: WIN_W,
            h: WIN_H,
            facing: 'S',
            chajja: false,
            kind: 'room',
            seed: f * 31 + 2,
            ao,
          },
        );
      }

      // --- B. Unit 02 North of Bedroom 1: Balcony 2 & Bedroom 3 (oblique W1) ---
      balconies.push({
        x0: WEST_FACE,
        x1: 1.55,
        y: y0,
        z0: -3.0,
        z1: -0.16,
        openW: true,
        ao,
      });
      wallBoxes.push(
        { x0: 1.55, x1: 3.6, y0, y1, z0: -3.0, z1: -0.16, tint: ao * 0.92 },
        { x0: WEST_FACE - 0.95, x1: 4.0, y0, y1, z0: -8.6, z1: -3.0, tint: ao },
      );
      windows.push({
        x: WEST_FACE - 0.95,
        y: y0 + WIN_SILL + WIN_H / 2,
        z: -6.4,
        w: 1.35,
        h: WIN_H,
        facing: 'W',
        chajja: false,
        kind: 'room',
        seed: f * 31 + 4,
        ao,
      });

      // --- C. Unit 02 East of Bedroom 1: Toilet 1 recessed shaft + Kitchen/Wash ---
      wallBoxes.push(
        { x0: ROOM_W + WALL_T + 0.01, x1: 5.1, y0, y1, z0: -0.15, z1: 2.85, tint: ao * 0.84 },
        { x0: 5.1, x1: 8.6, y0, y1, z0: -0.15, z1: SOUTH_FACE, tint: ao * 0.96 },
      );
      ductBoxes.push({
        x0: 4.65,
        x1: 5.05,
        y0,
        y1,
        z0: 2.85,
        z1: 3.25,
        tint: ao * 0.78,
      });

      // --- D. CENTER AREA: North Gap + North Steps + Stepped Lift Indent + South Steps + South Gap ---
      // 0) Back wall closing the North (4.96..6.55) & South (17.47..19.00) air-gap slots at x = 8.4 m
      wallBoxes.push(
        { x0: GAP_BACK_X, x1: CORE_BACK_X, y0, y1, z0: SOUTH_FACE, z1: STAIR_N_Z0, tint: ao * 0.82 },
        { x0: GAP_BACK_X, x1: CORE_BACK_X, y0, y1, z0: STAIR_S_Z1, z1: UNIT01_NORTH_Z, tint: ao * 0.82 },
      );

      // 1) Stepped center lift / service indent between the two steps-walkway blocks (no windows)
      wallBoxes.push(
        { x0: CORE_INDENT_N_X, x1: CORE_BACK_X, y0, y1, z0: INDENT_N_Z0, z1: INDENT_N_Z1, tint: ao * 0.86 },
        { x0: CORE_INDENT_S_X, x1: CORE_BACK_X, y0, y1, z0: INDENT_S_Z0, z1: INDENT_S_Z1, tint: ao * 0.92 },
      );

      // 2) Inner backing wall behind the 1.5' deep steps-walkway recesses (North & South blocks)
      wallBoxes.push(
        { x0: CORE_WINDOW_X, x1: CORE_BACK_X, y0, y1, z0: STAIR_N_Z0, z1: STAIR_N_Z1, tint: ao * 0.86 },
        { x0: CORE_WINDOW_X, x1: CORE_BACK_X, y0, y1, z0: STAIR_S_Z0, z1: STAIR_S_Z1, tint: ao * 0.86 },
      );

      // 3) Outer 1.5' (0.457 m) deep piers flanking each expanded steps-walkway alcove
      //    Recess expands 1' on either side of the window and 4' below the window.
      const addRecessPiers = (bayZ0: number, bayZ1: number, winZ: number) => {
        const alcZ0 = winZ - STAIR_WIN_W / 2 - STAIR_RECESS_PAD_SIDE;
        const alcZ1 = winZ + STAIR_WIN_W / 2 + STAIR_RECESS_PAD_SIDE;
        // North pier
        wallBoxes.push({
          x0: CORE_OUTER_X,
          x1: CORE_WINDOW_X,
          y0,
          y1,
          z0: bayZ0,
          z1: alcZ0,
          tint: ao * 0.95,
        });
        // South pier
        wallBoxes.push({
          x0: CORE_OUTER_X,
          x1: CORE_WINDOW_X,
          y0,
          y1,
          z0: alcZ1,
          z1: bayZ1,
          tint: ao * 0.95,
        });
      };
      addRecessPiers(STAIR_N_Z0, STAIR_N_Z1, STAIR_N_WIN_Z);
      addRecessPiers(STAIR_S_Z0, STAIR_S_Z1, STAIR_S_WIN_Z);

      // 4) Mid-level steps-walkway windows (offset by +0.5 floor = +1.5 m!)
      //    Window spans [y0 + 2.40 .. y0 + 3.75]; the 1.5'-deep alcove expands
      //    4' (1.219 m) below the window sill ([y0 + 1.18 .. y0 + 3.75]) and 1' on each side,
      //    leaving a ~0.43 m spandrel beam between consecutive floors' alcoves.
      const winBot = y0 + STAIR_WIN_Y_OFFSET; // y0 + 2.40
      const winTop = winBot + STAIR_WIN_H; // y0 + 3.75
      const alcBot = Math.max(totalBotY, winBot - STAIR_RECESS_PAD_BELOW);
      const prevAlcTop = f === FLOOR_MIN ? totalBotY : (f - 1) * FLOOR_H + STAIR_WIN_Y_OFFSET + STAIR_WIN_H;

      const addStairSpandrelAndWindow = (winZ: number, seedOffset: number) => {
        const alcZ0 = winZ - STAIR_WIN_W / 2 - STAIR_RECESS_PAD_SIDE;
        const alcZ1 = winZ + STAIR_WIN_W / 2 + STAIR_RECESS_PAD_SIDE;
        // Solid 1.5' deep spandrel beam between previous alcove top and this alcove bottom
        if (alcBot > prevAlcTop + 0.01) {
          wallBoxes.push({
            x0: CORE_OUTER_X,
            x1: CORE_WINDOW_X,
            y0: prevAlcTop,
            y1: Math.min(alcBot, roofY),
            z0: alcZ0,
            z1: alcZ1,
            tint: ao * 0.94,
          });
        }
        // Only place the mid-landing window if it stays below the roof slab (f < FLOOR_MAX)
        if (winTop <= roofY + 0.05) {
          // Recessed mid-landing staircase window at x = CORE_WINDOW_X (1.5' deep from outer wall)
          windows.push({
            x: CORE_WINDOW_X,
            y: (winBot + winTop) * 0.5,
            z: winZ,
            w: STAIR_WIN_W,
            h: STAIR_WIN_H,
            facing: 'W',
            chajja: false,
            kind: 'stair',
            seed: f * 31 + seedOffset,
            ao: ao * 0.86,
          });
        } else if (roofY > prevAlcTop + 0.01) {
          // Topmost floor closes cleanly up to the roof slab
          wallBoxes.push({
            x0: CORE_OUTER_X,
            x1: CORE_WINDOW_X,
            y0: prevAlcTop,
            y1: roofY,
            z0: alcZ0,
            z1: alcZ1,
            tint: ao * 0.95,
          });
        }
      };

      addStairSpandrelAndWindow(STAIR_N_WIN_Z, 11);
      addStairSpandrelAndWindow(STAIR_S_WIN_Z, 12);

      // --- E. UNIT 01 (South-West wing, directly across courtyard from W2) ---
      // From 01 floor plan:
      //   North-West: WASH (10'9" x 3'5") + KITCHEN (10'9" x 9'6") -> x ∈ [-0.156 .. 3.425]
      //               with ONE kitchen/wash window on the North wall (with chajja).
      //   North-East: LIVING (16'3" x 13'3") -> x ∈ [3.425 .. 8.70], screened behind the
      //               center core (which projects to x = 3.65), so ONLY the kitchen/wash
      //               window of Unit 01 is visible from W2!
      wallBoxes.push(
        // Unit 01 Wash + Kitchen + Dining + Bedrooms main block (West-aligned with 02)
        {
          x0: UNIT01_WEST_X,
          x1: 8.7,
          y0,
          y1,
          z0: UNIT01_NORTH_Z,
          z1: UNIT01_NORTH_Z + 14.5,
          tint: ao,
        },
      );

      // The ONE visible window on Unit 01's North face: Wash / Kitchen window
      // 3' (0.9144 m) tall, 2 half sliding sashes, no sun shade
      const kitchenWinX = (UNIT01_WEST_X + UNIT01_KITCHEN_EAST_X) * 0.5;
      const kitchenWinH = 3 * 0.3048; // 3' = 0.9144 m
      windows.push({
        x: kitchenWinX,
        y: y0 + 1.25 + kitchenWinH / 2, // counter-height sill ~1.25 m, 3' tall
        z: UNIT01_NORTH_Z,
        w: 1.55,
        h: kitchenWinH,
        facing: 'N',
        chajja: false,
        kind: 'kitchen',
        seed: f * 31 + 21,
        ao,
      });

      // Unit 01's West-facing Balcony 1 (4'3" x 11'4", South of Kitchen — only obliquely visible)
      balconies.push({
        x0: UNIT01_WEST_X - 0.02,
        x1: UNIT01_WEST_X + 1.3,
        y: y0,
        z0: UNIT01_NORTH_Z + 4.1,
        z1: UNIT01_NORTH_Z + 7.55,
        openW: true,
        ao,
      });
    }

    // -------------------------------------------------------------------------
    // 3. TERRACE PARAPET & LIFT MACHINE ROOM (above 15th floor, y = 9.0 m)
    // -------------------------------------------------------------------------
    const parapetH = 1.25;
    wallBoxes.push(
      // Unit 02 South & West parapets
      { x0: WEST_FACE, x1: 8.6, y0: roofY, y1: roofY + parapetH, z0: SOUTH_FACE - 0.25, z1: SOUTH_FACE, tint: 1.0 },
      { x0: WEST_FACE, x1: WEST_FACE + 0.25, y0: roofY, y1: roofY + parapetH, z0: -8.6, z1: SOUTH_FACE, tint: 1.0 },
      // Center core West parapets following the exact stepped profile
      { x0: CORE_OUTER_X, x1: CORE_OUTER_X + 0.28, y0: roofY, y1: roofY + parapetH, z0: STAIR_N_Z0, z1: STAIR_N_Z1, tint: 1.0 },
      { x0: CORE_OUTER_X, x1: GAP_BACK_X, y0: roofY, y1: roofY + parapetH, z0: STAIR_N_Z0, z1: STAIR_N_Z0 + 0.28, tint: 1.0 },
      { x0: CORE_INDENT_N_X, x1: CORE_INDENT_N_X + 0.28, y0: roofY, y1: roofY + parapetH, z0: INDENT_N_Z0, z1: INDENT_N_Z1, tint: 1.0 },
      { x0: CORE_INDENT_S_X, x1: CORE_INDENT_S_X + 0.28, y0: roofY, y1: roofY + parapetH, z0: INDENT_S_Z0, z1: INDENT_S_Z1, tint: 1.0 },
      { x0: CORE_OUTER_X, x1: CORE_OUTER_X + 0.28, y0: roofY, y1: roofY + parapetH, z0: STAIR_S_Z0, z1: STAIR_S_Z1, tint: 1.0 },
      { x0: CORE_OUTER_X, x1: GAP_BACK_X, y0: roofY, y1: roofY + parapetH, z0: STAIR_S_Z1 - 0.28, z1: STAIR_S_Z1, tint: 1.0 },
      // Unit 01 North & West parapets
      { x0: UNIT01_WEST_X, x1: 8.7, y0: roofY, y1: roofY + parapetH, z0: UNIT01_NORTH_Z, z1: UNIT01_NORTH_Z + 0.28, tint: 1.0 },
      { x0: UNIT01_WEST_X, x1: UNIT01_WEST_X + 0.28, y0: roofY, y1: roofY + parapetH, z0: UNIT01_NORTH_Z, z1: UNIT01_NORTH_Z + 14.5, tint: 1.0 },
      // Lift machine room / staircase headroom rising above the center lift core
      { x0: CORE_INDENT_S_X, x1: 9.2, y0: roofY, y1: roofY + 3.4, z0: INDENT_N_Z0, z1: INDENT_S_Z1, tint: 0.99 },
    );
    bandBoxes.push(
      { x0: UNIT01_WEST_X - 0.05, x1: 8.7, y0: roofY + parapetH, y1: roofY + parapetH + 0.1, z0: UNIT01_NORTH_Z - 0.05, z1: UNIT01_NORTH_Z + 0.32, tint: 1.0 },
      { x0: CORE_OUTER_X - 0.04, x1: CORE_OUTER_X + 0.32, y0: roofY + parapetH, y1: roofY + parapetH + 0.1, z0: STAIR_N_Z0, z1: STAIR_N_Z1, tint: 1.0 },
      { x0: CORE_OUTER_X - 0.04, x1: CORE_OUTER_X + 0.32, y0: roofY + parapetH, y1: roofY + parapetH + 0.1, z0: STAIR_S_Z0, z1: STAIR_S_Z1, tint: 1.0 },
      { x0: CORE_INDENT_S_X - 0.08, x1: 9.28, y0: roofY + 3.35, y1: roofY + 3.52, z0: INDENT_N_Z0 - 0.08, z1: INDENT_S_Z1 + 0.08, tint: 1.0 },
    );

    // -------------------------------------------------------------------------
    // 4. STILT FLOOR (y = GROUND_Y to -39.0 m, open RCC columns + recessed lobby)
    // -------------------------------------------------------------------------
    const stiltTop = FLOOR_MIN * FLOOR_H; // -39.0 m
    const stiltY0 = GROUND_Y; // -42.8 m
    const stiltAo = 0.45;
    wallBoxes.push(
      { x0: 1.2, x1: 9.8, y0: stiltY0, y1: stiltTop, z0: -6.5, z1: 3.8, tint: stiltAo * 0.85 },
      { x0: CORE_INDENT_S_X, x1: 10.5, y0: stiltY0, y1: stiltTop, z0: STAIR_N_Z0, z1: STAIR_S_Z1, tint: stiltAo * 0.88 },
      { x0: 1.2, x1: 8.2, y0: stiltY0, y1: stiltTop, z0: UNIT01_NORTH_Z + 1.0, z1: UNIT01_NORTH_Z + 13.5, tint: stiltAo * 0.85 },
    );

    const colPositions: [number, number][] = [
      [WEST_FACE + 0.25, -8.2],
      [WEST_FACE + 0.25, -3.2],
      [WEST_FACE + 0.25, 0.2],
      [WEST_FACE + 0.25, 4.7],
      [3.1, 4.7],
      [CORE_OUTER_X + 0.25, STAIR_N_Z0 + 0.3],
      [CORE_OUTER_X + 0.25, STAIR_N_Z1 - 0.3],
      [CORE_OUTER_X + 0.25, STAIR_S_Z0 + 0.3],
      [CORE_OUTER_X + 0.25, STAIR_S_Z1 - 0.3],
      [UNIT01_WEST_X + 0.25, UNIT01_NORTH_Z + 0.25],
      [3.2, UNIT01_NORTH_Z + 0.25],
      [UNIT01_WEST_X + 0.25, UNIT01_NORTH_Z + 7.5],
      [UNIT01_WEST_X + 0.25, UNIT01_NORTH_Z + 14.0],
    ];
    for (const [cx, cz] of colPositions) {
      bandBoxes.push({
        x0: cx - 0.25,
        x1: cx + 0.25,
        y0: stiltY0,
        y1: stiltTop,
        z0: cz - 0.25,
        z1: cz + 0.25,
        tint: stiltAo * 1.1,
      });
    }

    // Subtle stilt/courtyard ground light strips (visible down in the lightwell at night)
    const lampGeo = this.trackGeo(new THREE.BoxGeometry(0.6, 0.14, 0.6));
    const lampPositions: [number, number, number][] = [
      [2.0, stiltTop - 0.2, 5.2],
      [3.2, stiltTop - 0.2, 9.8],
      [1.8, stiltTop - 0.2, 14.2],
      [-2.8, stiltY0 + 3.2, 2.0],
      [-6.5, stiltY0 + 3.2, 10.5],
    ];
    const lampInst = new THREE.InstancedMesh(lampGeo, this.stiltLampMat, lampPositions.length);
    const dummy = new THREE.Object3D();
    lampPositions.forEach(([x, y, z], i) => {
      dummy.position.set(x, y, z);
      dummy.scale.set(1, 1, 1);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      lampInst.setMatrixAt(i, dummy.matrix);
    });
    lampInst.instanceMatrix.needsUpdate = true;
    this.root.add(lampInst);

    // -------------------------------------------------------------------------
    // 5. EMIT INSTANCED MESHES
    // -------------------------------------------------------------------------
    const unitBox = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    this.addInstancedBoxes(unitBox, creamMat, wallBoxes, creamBase, creamBase);
    this.addInstancedBoxes(unitBox, bandMat, bandBoxes, bandBase, bandBase);
    this.addInstancedBoxes(unitBox, chajjaMat, chajjaBoxes, chajjaBase, chajjaBase);
    this.addInstancedBoxes(unitBox, ductMat, ductBoxes, new THREE.Color('#b8b0a3'), new THREE.Color('#9f978b'));

    this.addInstancedWindows(unitBox, windows, frameMat, glassMat, darkRoomMat, chajjaMat, chajjaBase);
    this.addInstancedBalconies(unitBox, balconies, bandMat, railMetalMat, railGlassMat, bandBase);

    // -------------------------------------------------------------------------
    // 6. GROUND PLANE & APARTMENT CAMPUS BASE (at GROUND_Y = -42.8 m)
    // -------------------------------------------------------------------------
    this.buildGroundAndCampus();

    // Render exterior after opaque room walls (renderOrder 0) so hardware Early-Z
    // discards pixels occluded by the room's interior walls.
    this.root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) o.renderOrder = 10;
    });
  }

  private addInstancedBoxes(
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    specs: BoxSpec[],
    baseColor: THREE.Color,
    altColor: THREE.Color,
  ) {
    if (specs.length === 0) return;
    const mesh = new THREE.InstancedMesh(geo, mat, specs.length);
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    for (let i = 0; i < specs.length; i++) {
      const b = specs[i];
      const sx = Math.max(0.001, b.x1 - b.x0);
      const sy = Math.max(0.001, b.y1 - b.y0);
      const sz = Math.max(0.001, b.z1 - b.z0);
      dummy.position.set((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5, (b.z0 + b.z1) * 0.5);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(sx, sy, sz);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      const tint = b.tint ?? 1;
      color.copy(tint < 0.88 ? altColor : baseColor).multiplyScalar(tint);
      mesh.setColorAt(i, color);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.root.add(mesh);
  }

  private addInstancedWindows(
    unitBox: THREE.BufferGeometry,
    windows: WindowSpec[],
    frameMat: THREE.Material,
    glassMat: THREE.Material,
    darkRoomMat: THREE.Material,
    chajjaMat: THREE.Material,
    chajjaColor: THREE.Color,
  ) {
    if (windows.length === 0) return;

    const frameParts: { pos: [number, number, number]; scale: [number, number, number]; rotY: number }[] = [];
    const glassParts: { pos: [number, number, number]; scale: [number, number, number]; rotY: number }[] = [];
    const darkBacks: { pos: [number, number, number]; scale: [number, number, number]; rotY: number }[] = [];
    const litBacks: { pos: [number, number, number]; scale: [number, number, number]; rotY: number }[] = [];
    const litWarmBacks: { pos: [number, number, number]; scale: [number, number, number]; rotY: number }[] = [];
    const stairBacks: { pos: [number, number, number]; scale: [number, number, number]; rotY: number }[] = [];
    const chajjaParts: { pos: [number, number, number]; scale: [number, number, number]; rotY: number; ao: number }[] = [];

    const frameT = 0.065;
    const frameD = 0.08;

    for (const w of windows) {
      let rotY = 0;
      let nx = 0;
      let nz = 0;
      if (w.facing === 'S') {
        rotY = 0;
        nz = 1;
      } else if (w.facing === 'N') {
        rotY = Math.PI;
        nz = -1;
      } else if (w.facing === 'W') {
        rotY = -Math.PI / 2;
        nx = -1;
      } else {
        rotY = Math.PI / 2;
        nx = 1;
      }

      const tx = nz;
      const tz = -nx;
      const place = (alongT: number, alongY: number, alongN: number): [number, number, number] => [
        w.x + tx * alongT + nx * alongN,
        w.y + alongY,
        w.z + tz * alongT + nz * alongN,
      ];

      // Outer UPVC frame rails
      frameParts.push(
        { pos: place(0, w.h / 2 - frameT / 2, 0.015), scale: [w.w, frameT, frameD], rotY },
        { pos: place(0, -w.h / 2 + frameT / 2, 0.015), scale: [w.w, frameT, frameD], rotY },
        { pos: place(-w.w / 2 + frameT / 2, 0, 0.015), scale: [frameT, w.h, frameD], rotY },
        { pos: place(w.w / 2 - frameT / 2, 0, 0.015), scale: [frameT, w.h, frameD], rotY },
      );

      if (w.kind === 'kitchen' || w.kind === 'stair') {
        // Two-track half-sliding sashes (outer left sash + inner right sash, no horizontal split)
        const innerW = w.w - frameT * 2;
        const innerH = w.h - frameT * 2;
        const sashW = innerW * 0.5 + 0.025;
        const sashBar = 0.045;
        const sashD = 0.032;
        const leftCx = -innerW * 0.25 + 0.012;
        const rightCx = innerW * 0.25 - 0.012;
        for (const [cx, trackN] of [
          [leftCx, 0.028],
          [rightCx, 0.008],
        ] as [number, number][]) {
          frameParts.push(
            { pos: place(cx, innerH / 2 - sashBar / 2, trackN), scale: [sashW, sashBar, sashD], rotY },
            { pos: place(cx, -innerH / 2 + sashBar / 2, trackN), scale: [sashW, sashBar, sashD], rotY },
            { pos: place(cx - sashW / 2 + sashBar / 2, 0, trackN), scale: [sashBar, innerH, sashD], rotY },
            { pos: place(cx + sashW / 2 - sashBar / 2, 0, trackN), scale: [sashBar, innerH, sashD], rotY },
          );
          glassParts.push({
            pos: place(cx, 0, trackN),
            scale: [sashW - sashBar * 1.6, innerH - sashBar * 1.6, 0.01],
            rotY,
          });
        }
      } else {
        // Room windows: two-panel sliding with center meeting stile
        frameParts.push({
          pos: place(0, 0, 0.015),
          scale: [frameT * 0.75, w.h - frameT * 2, frameD * 0.8],
          rotY,
        });
        glassParts.push({
          pos: place(0, 0, 0.02),
          scale: [w.w - frameT * 1.6, w.h - frameT * 1.6, 0.012],
          rotY,
        });
      }

      const back = {
        pos: place(0, 0, 0.008),
        scale: [w.w - frameT * 1.5, w.h - frameT * 1.5, 0.012] as [number, number, number],
        rotY,
      };
      if (w.kind === 'stair') {
        stairBacks.push(back);
      } else {
        const h = hash01(w.seed);
        if (h < 0.25) litBacks.push(back);
        else if (h < 0.38) litWarmBacks.push(back);
        else darkBacks.push(back);
      }

      if (w.chajja) {
        chajjaParts.push(
          {
            pos: place(0, w.h / 2 + 0.08, 0.22),
            scale: [w.w + 0.22, 0.09, 0.44],
            rotY,
            ao: w.ao,
          },
          {
            pos: place(0, -w.h / 2 - 0.025, 0.045),
            scale: [w.w + 0.1, 0.05, 0.09],
            rotY,
            ao: w.ao,
          },
        );
      }
    }

    const emit = (
      parts: { pos: [number, number, number]; scale: [number, number, number]; rotY: number; ao?: number }[],
      mat: THREE.Material,
      tintBase?: THREE.Color,
    ) => {
      if (parts.length === 0) return;
      const inst = new THREE.InstancedMesh(unitBox, mat, parts.length);
      const dummy = new THREE.Object3D();
      const c = new THREE.Color();
      for (let i = 0; i < parts.length; i++) {
        const p = parts[i];
        dummy.position.set(...p.pos);
        dummy.rotation.set(0, p.rotY, 0);
        dummy.scale.set(...p.scale);
        dummy.updateMatrix();
        inst.setMatrixAt(i, dummy.matrix);
        if (tintBase) {
          c.copy(tintBase).multiplyScalar(p.ao ?? 1);
          inst.setColorAt(i, c);
        }
      }
      inst.instanceMatrix.needsUpdate = true;
      if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
      this.root.add(inst);
    };

    emit(frameParts, frameMat);
    emit(glassParts, glassMat);
    emit(darkBacks, darkRoomMat);
    emit(litBacks, this.litWindowMat);
    emit(litWarmBacks, this.litWindowWarmMat);
    emit(stairBacks, this.stairLightMat);
    emit(chajjaParts, chajjaMat, chajjaColor);
  }

  private addInstancedBalconies(
    unitBox: THREE.BufferGeometry,
    balconies: BalconySpec[],
    slabMat: THREE.Material,
    metalMat: THREE.Material,
    glassMat: THREE.Material,
    slabColor: THREE.Color,
  ) {
    if (balconies.length === 0) return;
    const slabs: BoxSpec[] = [];
    const metals: BoxSpec[] = [];
    const glasses: BoxSpec[] = [];

    const railH = 1.05;
    const slabT = 0.18;

    for (const b of balconies) {
      slabs.push({
        x0: b.x0,
        x1: b.x1,
        y0: b.y - slabT,
        y1: b.y,
        z0: b.z0,
        z1: b.z1,
        tint: b.ao * 0.92,
      });

      if (b.openW) {
        slabs.push({ x0: b.x0, x1: b.x0 + 0.1, y0: b.y, y1: b.y + 0.22, z0: b.z0, z1: b.z1, tint: b.ao });
        metals.push(
          { x0: b.x0 + 0.02, x1: b.x0 + 0.07, y0: b.y + railH - 0.04, y1: b.y + railH, z0: b.z0, z1: b.z1 },
          { x0: b.x0 + 0.02, x1: b.x0 + 0.06, y0: b.y + 0.22, y1: b.y + 0.25, z0: b.z0, z1: b.z1 },
        );
        const nPosts = Math.max(2, Math.round((b.z1 - b.z0) / 1.1) + 1);
        for (let i = 0; i < nPosts; i++) {
          const pz = THREE.MathUtils.lerp(b.z0 + 0.04, b.z1 - 0.04, i / (nPosts - 1));
          metals.push({ x0: b.x0 + 0.02, x1: b.x0 + 0.06, y0: b.y + 0.22, y1: b.y + railH, z0: pz - 0.02, z1: pz + 0.02 });
        }
        glasses.push({
          x0: b.x0 + 0.035,
          x1: b.x0 + 0.05,
          y0: b.y + 0.25,
          y1: b.y + railH - 0.05,
          z0: b.z0 + 0.04,
          z1: b.z1 - 0.04,
        });
      }

      if (b.openN) {
        slabs.push({ x0: b.x0, x1: b.x1, y0: b.y, y1: b.y + 0.22, z0: b.z0, z1: b.z0 + 0.1, tint: b.ao });
        metals.push(
          { x0: b.x0, x1: b.x1, y0: b.y + railH - 0.04, y1: b.y + railH, z0: b.z0 + 0.02, z1: b.z0 + 0.07 },
          { x0: b.x0, x1: b.x1, y0: b.y + 0.22, y1: b.y + 0.25, z0: b.z0 + 0.02, z1: b.z0 + 0.06 },
        );
        const nPosts = Math.max(2, Math.round((b.x1 - b.x0) / 1.1) + 1);
        for (let i = 0; i < nPosts; i++) {
          const px = THREE.MathUtils.lerp(b.x0 + 0.04, b.x1 - 0.04, i / (nPosts - 1));
          metals.push({ x0: px - 0.02, x1: px + 0.02, y0: b.y + 0.22, y1: b.y + railH, z0: b.z0 + 0.02, z1: b.z0 + 0.06 });
        }
        glasses.push({
          x0: b.x0 + 0.04,
          x1: b.x1 - 0.04,
          y0: b.y + 0.25,
          y1: b.y + railH - 0.05,
          z0: b.z0 + 0.035,
          z1: b.z0 + 0.05,
        });
      }
    }

    this.addInstancedBoxes(unitBox, slabMat, slabs, slabColor, slabColor);
    this.addInstancedBoxes(unitBox, metalMat, metals, new THREE.Color('#ffffff'), new THREE.Color('#ffffff'));
    this.addInstancedBoxes(unitBox, glassMat, glasses, new THREE.Color('#ffffff'), new THREE.Color('#ffffff'));
  }

  private buildGroundAndCampus() {
    this.groundUniforms = {
      uHorizonColor: { value: new THREE.Color('#b8d1e8') },
      uDaylight: { value: 1 },
      uSunDir: { value: new THREE.Vector3(0.4, 0.7, 0.3) },
      uSunColor: { value: new THREE.Color('#fff6e8') },
    };

    const groundGeo = this.trackGeo(new THREE.CircleGeometry(1350, 64));
    groundGeo.rotateX(-Math.PI / 2);

    const groundMat = this.trackMat(
      new THREE.ShaderMaterial({
        name: 'ExteriorGround',
        uniforms: this.groundUniforms,
        vertexShader: `
          varying vec3 vWorldPos;
          void main() {
            vec4 wp = modelMatrix * vec4(position, 1.0);
            vWorldPos = wp.xyz;
            gl_Position = projectionMatrix * viewMatrix * wp;
          }
        `,
        fragmentShader: `
          uniform vec3 uHorizonColor;
          uniform float uDaylight;
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          varying vec3 vWorldPos;

          float hash21(vec2 p) {
            p = fract(p * vec2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
          }

          float vnoise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = hash21(i);
            float b = hash21(i + vec2(1.0, 0.0));
            float c = hash21(i + vec2(0.0, 1.0));
            float d = hash21(i + vec2(1.0, 1.0));
            return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
          }

          void main() {
            vec2 xz = vWorldPos.xz;
            float dist = length(xz);

            float n1 = vnoise(xz * 0.015);
            float n2 = vnoise(xz * 0.055 + 17.3);
            float patchMix = smoothstep(0.25, 0.75, n1 * 0.65 + n2 * 0.35);

            vec3 foliage = vec3(0.11, 0.16, 0.09);
            vec3 urban = vec3(0.17, 0.16, 0.145);
            vec3 base = mix(foliage, urban, patchMix);

            float sunElev = clamp(uSunDir.y, 0.0, 1.0);
            vec3 lit = base * (0.28 + 0.95 * uDaylight * (0.35 + 0.65 * sunElev) * uSunColor);
            lit = mix(vec3(0.012, 0.016, 0.024), lit, 0.15 + 0.85 * uDaylight);

            float fog = 1.0 - exp(-pow(dist / 780.0, 1.55));
            vec3 col = mix(lit, uHorizonColor, clamp(fog, 0.0, 1.0));
            gl_FragColor = vec4(col, 1.0);
          }
        `,
        depthWrite: true,
      }),
    );

    const groundMesh = new THREE.Mesh(groundGeo, groundMat);
    groundMesh.position.set(0, GROUND_Y, 0);
    this.root.add(groundMesh);

    // Merge all 7 campus apron/driveway/lawn/curb boxes into 1 instanced draw call.
    const campusMat = this.trackMat(stripInteriorLights(new THREE.MeshLambertMaterial({ color: '#ffffff' })));
    const campusGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    const campusBoxes: Array<[number, number, number, number, number, string]> = [
      // Podium apron under and around the tower
      [-3.5, 14.5, -12.0, 36.0, 0.14, '#6d6961'],
      // Internal driveway loop on the West & South sides
      [-11.5, -3.5, -16.0, 40.0, 0.08, '#46484b'],
      [-11.5, 18.0, 36.0, 43.5, 0.08, '#46484b'],
      // Landscaped courtyard strip between Unit 02 and Unit 01
      [-2.6, 3.2, 5.8, 18.0, 0.22, '#3c5433'],
      // West lawn strip beyond driveway
      [-24.0, -11.5, -18.0, 43.5, 0.18, '#3c5433'],
      // Driveway curbs
      [-3.65, -3.45, -12.0, 36.0, 0.24, '#b4ab9c'],
      [-11.65, -11.45, -16.0, 40.0, 0.24, '#b4ab9c'],
    ];
    const campusInst = new THREE.InstancedMesh(campusGeo, campusMat, campusBoxes.length);
    const dummy = new THREE.Object3D();
    const tmpCol = new THREE.Color();
    for (let i = 0; i < campusBoxes.length; i++) {
      const [x0, x1, z0, z1, h, hex] = campusBoxes[i];
      dummy.position.set((x0 + x1) * 0.5, GROUND_Y + h * 0.5, (z0 + z1) * 0.5);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(x1 - x0, h, z1 - z0);
      dummy.updateMatrix();
      campusInst.setMatrixAt(i, dummy.matrix);
      campusInst.setColorAt(i, tmpCol.set(hex));
    }
    campusInst.instanceMatrix.needsUpdate = true;
    if (campusInst.instanceColor) campusInst.instanceColor.needsUpdate = true;
    this.root.add(campusInst);
  }
}

/**
 * Patches a MeshStandardMaterial so its diffuse `map` uses seamless world-space
 * box-projected UVs across all instanced wall boxes (zero UV stretching or seams).
 */
function applyWorldSpaceWallMapping(mat: THREE.MeshLambertMaterial, scale: number) {
  const prevKey = mat.customProgramCacheKey.bind(mat);
  const prevCompile = mat.onBeforeCompile;
  mat.customProgramCacheKey = () => `${prevKey()}|ext-world-wall-${scale}`;
  mat.onBeforeCompile = (shader, renderer) => {
    prevCompile?.call(mat, shader, renderer);
    shader.vertexShader = replaceOnce(
      shader.vertexShader,
      '#include <common>',
      '#include <common>\nvarying vec3 vExtWorldPos;\nvarying vec3 vExtWorldNormal;',
      'Exterior wall VS common',
    );
    shader.vertexShader = replaceOnce(
      shader.vertexShader,
      '#include <worldpos_vertex>',
      `#include <worldpos_vertex>
      vec4 extWp = vec4( transformed, 1.0 );
      #ifdef USE_INSTANCING
        extWp = instanceMatrix * extWp;
      #endif
      extWp = modelMatrix * extWp;
      vExtWorldPos = extWp.xyz;
      vec3 extN = objectNormal;
      #ifdef USE_INSTANCING
        extN = mat3( instanceMatrix ) * extN;
      #endif
      vExtWorldNormal = normalize( mat3( modelMatrix ) * extN );`,
      'Exterior wall VS worldpos',
    );
    shader.fragmentShader = replaceOnce(
      shader.fragmentShader,
      '#include <common>',
      '#include <common>\nvarying vec3 vExtWorldPos;\nvarying vec3 vExtWorldNormal;',
      'Exterior wall FS common',
    );
    shader.fragmentShader = replaceOnce(
      shader.fragmentShader,
      '#include <map_fragment>',
      `#ifdef USE_MAP
        vec3 extAn = abs( vExtWorldNormal );
        vec2 extUv = extAn.x > 0.5 ? vExtWorldPos.zy : ( extAn.z > 0.5 ? vExtWorldPos.xy : vExtWorldPos.xz );
        vec4 sampledDiffuseColor = texture2D( map, extUv * ${scale.toFixed(4)} );
        diffuseColor *= sampledDiffuseColor;
      #endif`,
      'Exterior wall FS map',
    );
  };
}

function hash01(seed: number): number {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function createPlasterTexture(): THREE.DataTexture {
  const size = 128;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n1 = hash01(x * 13.7 + y * 57.3);
      const n2 = hash01(Math.floor(x / 4) * 7.1 + Math.floor(y / 4) * 29.3);
      const streak = Math.sin((y / size) * Math.PI * 6) * 0.015;
      const v = THREE.MathUtils.clamp(0.92 + (n1 - 0.5) * 0.07 + (n2 - 0.5) * 0.05 + streak, 0.78, 1.0);
      const byte = Math.round(v * 255);
      const idx = (y * size + x) * 4;
      data[idx] = byte;
      data[idx + 1] = byte;
      data[idx + 2] = byte;
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
