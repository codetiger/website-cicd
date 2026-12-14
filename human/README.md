# human/: parametric, rigged humans from a YAML file

A person is a short YAML file (`people/*.yaml`). `humangen` turns it into a rigged,
skinned glTF (`.glb`) with 52 facial-expression morph targets, plus a measurement report.
Every parameter the body model has is exposed in the config: **631 numbers** in all.
The same parameters are one flat, differentiable vector, ready to be fitted to
reference images later.

Nothing is sculpted here. The body model is **[Anny](https://github.com/naver/anny)**
(NAVER LABS Europe, 2025): MakeHuman's base mesh and targets, rigged, as a PyTorch model.

| Part | Licence |
| --- | --- |
| Anny code (the `anny` package) | Apache-2.0 |
| Mesh, targets, rigs, textures (`anny/data/mpfb2`, from MPFB2 / MakeHuman) | CC0 1.0 |
| Anny's SMPL/SMPL-X converters (`anny/paths.py` downloads them on demand) | **non-commercial**: never used here |

Generated `.glb` files carry this in `asset.extras.licence`.

## Setup and commands

```sh
cd human
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch etc., ~1 GB
.venv/bin/python -m humangen build people/example.yaml   # -> out/example.glb + out/example.report.yaml
.venv/bin/python -m humangen catalog                     # regenerate catalog.yaml + params.schema.json
.venv/bin/python -m humangen check                       # the tests (~3 s)
```

The first run per rig builds Anny's cache (~25 s); later runs take about a second. `out/`
and `.venv/` are not committed. Run `catalog` and `check` after upgrading `anny` (it is
pinned in `requirements.txt`): its label lists define the config keys and the vector order.

## The config

```yaml
# yaml-language-server: $schema=../params.schema.json
version: 1
rig: anny            # anny (104 bones) | makehuman | game_engine | mixamo | cmu_mb
phenotype: { gender: 0.15, age: 0.62, muscle: 0.65, height: 0.42 }
shape: { measure-upperleg-height-incr: 0.3, nose-scale-horiz-incr: -0.2 }
expression: { mouthSmileLeft: 0.35, mouthSmileRight: 0.35 }
pose: { upperarm01.L: [0, 38, 0], upperarm01.R: [0, -38, 0] }
export: { expressions: morphs, influences: 4, skin: "#b98262", eyes: "#3b2a1c", ragdoll: false }
```

Every section is optional and sparse: a missing parameter keeps its default.
[`catalog.yaml`](catalog.yaml) lists all of them with their range and meaning (it is
generated, and is itself a valid person). Errors give the file, the line, and a
"did you mean" suggestion.

| Section | Count | Range (default) | What it is |
| --- | --- | --- | --- |
| `phenotype` | 11 | 0..1 (0.5); `age` −1/3..1 | MakeHuman macros: gender, age, muscle, weight, height, proportions, cupsize, firmness, ancestry blend (african/asian/caucasian) |
| `shape` | 256 | −1..1 (0) | MakeHuman's local targets: head, forehead, eyebrows, eyes, nose, mouth, ears, chin, cheeks, neck, torso, hips, stomach, buttocks, breasts, limbs (`l-`/`r-` separately), and 20 `measure-*` lengths and circumferences |
| `expression` | 52 | 0..1 (0) | ARKit facial blendshapes (`jawOpen`, `mouthSmileLeft`, ...) |
| `pose` | 104 × 3 | −180..180° (0) | Per-bone rotation, see below |

**Phenotype scales are Anny's, not real-world units.** For example, `height: 0.5` is
1.63 m at the default age and 1.84 m at `age: 0.67`. The build report gives the
measured height, waist, volume, mass, BMI and limb segment lengths. Bone lengths
follow the shape: the skeleton is regressed from the mesh, so
`measure-upperleg-height-incr` lengthens both the thigh mesh and the thigh bone.

**Pose** is in degrees, measured from the rest pose (Anny's A-pose). Each bone turns
about body-aligned axes at its joint, and the joint stays put. The rotation is
right-handed, applied as intrinsic XYZ Euler angles:

- **x**, the body's left-right axis: +x bends what is above the joint forward and swings
  what hangs below it backward. So `spine03: [20, 0, 0]` leans forward, and
  `upperleg01.L: [-60, 0, 0]` lifts the left thigh forward.
- **y**, the front-back axis: +y swings what hangs below toward the body's right. So
  `upperarm01.L: [0, 40, 0]` lowers the left arm and `upperarm01.R: [0, -40, 0]` the right.
- **z**, vertical: +z turns toward the body's left, e.g. `neck02: [0, 0, 20]`.

An empty pose is exactly the rest shape. Bone names come from the rig: those in
`catalog.yaml` are the `anny` rig's.

**Export**:

- `expressions: morphs` (the default) keeps the mesh neutral and writes the 52
  expressions as morph targets, weighted by the `expression` values (re-weightable in a
  viewer). `bake` applies them to the mesh instead.
- `influences` is the number of bones per vertex: 4 for three.js, which reads no more,
  or 8 for Blender and engines.
- `skin` sets the skin colour and `eyes` the iris colour.
- `ragdoll: true` (needs `rig: mixamo`) adds the person's ragdoll, see below.

## The ragdoll (the room's character)

[`people/buddy.yaml`](people/buddy.yaml) is the room's character: 1.778 m (5'10") and 87 kg, on
the Mixamo skeleton (52 `mixamorig:*` bones), so Mixamo clips play on it. With
`export: { ragdoll: true }` the .glb also carries `asset.extras.ragdoll`, which the room
builds a Jolt `Ragdoll` from (`src/physics/ragdoll.ts`). [`ragdoll.yaml`](ragdoll.yaml) holds its
parts:

- 16 body parts (pelvis, abdomen, chest, head, and per side upper arm, forearm, hand, thigh,
  shin, foot), each with the Mixamo bones that move with it.
- Masses are each part's share of the measured body mass, from de Leva (1996).
- Shapes are fitted to the rest-pose vertices each part's bones move most: capsules along the
  limbs, across the trunk and up the head and neck, and a box under each foot.
- Joint limits are written in body terms (flex, abduct, twist, or a hinge's bend from
  straight, in degrees). The build turns them into Jolt swing-twist frames and angles. `.L`
  parts are mirrored to `.R`.

The site's copy is `public/humans/buddy.glb` (2.2 MB). It is committed because CI has no
Python, so rebuild it after changing `buddy.yaml`, `ragdoll.yaml` or the generator:

```sh
.venv/bin/python -m humangen build people/buddy.yaml -o ../public/humans/buddy.glb
```

The build is deterministic. `asset.extras.hash` covers the Anny version, the person file and
`ragdoll.yaml`. `check` tests the ragdoll too.

### Mixamo clips

The character stands in Mixamo's "Breathing Idle", flails in "Falling Idle" when picked up
or thrown, gets up with the two "Getting Up" clips (from back, from stomach), and turns to
face you with "Left Turn 90" and "Right Turn 90", and walks with "Walking" (not "In Place":
the script measures its speed from how far it goes). `npm run motions` (in the repo root, `scripts/motions.ts`) retargets them onto
the ragdoll as joint targets per part per frame, into `public/humans/buddy.motions.json`,
which is committed. The raw clips live in `human/clips/`, which git ignores: Mixamo's licence
lets the site use the motion but not hand out the files. To rebuild, download each clip from
mixamo.com (an Adobe sign-in; FBX Binary, Without Skin, 30 fps) as the file `CLIPS` names in
the script. Run it again after rebuilding `buddy.glb` too: the targets depend on its rest pose.

## Clothes

`outfit: { tshirt: "#4a3222", pants: "#2b4263" }` dresses a person in the T-shirt and jeans
under `assets/clothes/` (MakeHuman `.mhclo` garments, fitted onto any body by
`humangen/clothing.py`; `harishankar.yaml` wears them). The room moves them as cloth, so the
build also writes, for each garment, a coarse **cloth proxy** (`humangen/drape.py`, read by
`src/character/garment.ts`):

- nodes about 2.5 cm apart, each bound to a skin triangle (its point and offset in the
  triangle's frame), with how far it may wander (pinned at the collar and waistband, loose at
  the hems), how hard it is pulled back, and how close it may come to the skin;
- links between neighbouring nodes and nodes two apart;
- per garment vertex, the four nodes it follows (`_CLOTH_NODES`, `_CLOTH_WEIGHTS`).

They live in `asset.extras.cloth`, as accessors. The build also culls the skin the clothes
cover (it could only poke through), keeping a margin around the openings, pushes the
T-shirt out over the jeans where the two overlap, and draws the jeans single-sided: they are
a closed shell with an outer and an inner layer, which double-sided would z-fight. `check`
tests that the binding gives back every node at rest.

## The output

- **Units and axes**: metres, Y up, facing +z, the character's left on +x, soles on
  y = 0, root bone over the origin. This matches the room's "bottom centre" convention.
- **Mesh**: 14,898 vertices (MakeHuman's 13,718, split along UV seams). It has
  normals, UVs (for future skin textures) and vertex colours that paint the irises
  and pupils. There are 4 primitives: `skin`, `eye`, `cavity` (eye sockets, mouth)
  and `tongue`.
- **Skeleton**: one node per bone, holding the posed TRS. The inverse bind matrices
  are those of the rest pose, so a viewer can re-pose or animate the bones.
- **Skin weights**: the 4 or 8 strongest of Anny's 9 per vertex. The `check` command
  compares the exported skinning with Anny's own posed mesh. With 8 influences they
  match to 0.01 mm. With 4 the mean error is 0.09 mm: 32 of the 14,898 vertices are
  more than 5 mm off (at most 14 mm), around the spine, neck and shoulders.
- **Morph targets**: rest-space deltas stored as sparse accessors, named in
  `mesh.extras.targetNames`. The neutral `example.glb` is 2.2 MB.
- **`asset.extras`**: source file, hash of the config and the Anny version, the
  parameters, the measurements and the licence, and the ragdoll if asked for. The
  measurement report goes to `out/<name>.report.yaml`, wherever the .glb goes.

three.js `GLTFLoader` loads it as a `SkinnedMesh` per primitive sharing one `Skeleton`,
with `morphTargetDictionary` filled in.

## Fitting to reference images (not built yet)

The code a fitter needs is in place. `humangen.space.ParamSpace` provides:

```python
from humangen.model import load_model
from humangen.space import ParamSpace
from humangen.config import dump

space = ParamSpace(load_model("anny"))
x = space.vector(values)                       # config values -> (631,) tensor; missing = default
out = space.forward(x)                         # differentiable: vertices, bone_poses, rest_*, ...
free = space.mask("phenotype", "shape")        # e.g. fit identity, keep pose and expression fixed
x = space.clamp(x)                             # keep within each parameter's range
space.labels()                                 # "shape.nose-scale-horiz-incr", "pose.head.x", ...
print(dump(space.values(x)))                   # vector -> sparse person YAML, ready for `build`
```

The pose sits in the vector as radians and phenotype, shape and expression in their
config units, so the scales are comparable. `check` verifies that gradients reach
every section. A fitting loop would add these pieces, all open source:

- 2D keypoints and face landmarks from MediaPipe (Apache-2.0). Anny ships a COCO
  keypoint regressor (`anny.KeypointsRegressor`).
- Silhouettes from SAM 2 (Apache-2.0).
- A differentiable renderer: PyTorch3D (BSD) or Mitsuba 3 (BSD).
- Per-image camera and pose, with identity (phenotype + shape) shared across all
  images.
- Priors: stay near the defaults, plus joint limits on the pose.

Anny's `AnnyInverter` (mesh → parameters) helps when a 3D scan is the reference.
