# `human/` — Mixamo Character Pipeline

Packages the Mixamo-rigged character (`harishankar`) into `public/humans/harishankar.glb` with clean standard UVs, separate PBR materials, and a Jolt ragdoll.

## Layout

- `harishankar/` (git-ignored) — source backup for the final GLB:
  - `harishankar_meshy.glb` — the raw Meshy export (615k tris, one 2048 PNG atlas, grey hair): the master source
  - `harishankar_clean.glb` — the split mesh after the lossless cleanup (`mesh_cleanup.py`)
  - `harishankar_reduced.glb` — the clean mesh at 50% triangles, importance-weighted (`mesh_reduce.py`)
  - `harishankar_reduced20.glb` — the clean mesh reduced to 20% (123k tris): what ships
  - `new-rigg.fbx` — Mixamo's rig of the 50% mesh (`harishankar_reduced_obj.zip` uploaded once): the rig template
  - `harishankar_rigged.glb` — the 20% mesh with `new-rigg.fbx`'s skeleton and weights carried over (`rig_transfer.py`)
  - `harishankar_reduced_obj.zip` — the same as OBJ + MTL + PNGs, for upload to Mixamo (`glb_to_obj.py`)
  - `harishankar_split.glb` & `split/` — the Meshy mesh at full poly count, split into 6 materials with clean UVs and lossless PNGs (`meshy_split.py`)
  - `harishankar_mixamo.glb` & `albedo.jpg` — the old Mixamo-rigged base GLB and texture (previous pipeline; `rig_transfer.py --rig` also accepts it)
  - `refs/` — T-pose reference sheets (`tpose_front.png`, `tpose_back.png`, `tpose_left.png`, `sheet_tpose_3view.png`, `meshy_tpose_preview.jpg`)
  - `textures/` — baked clean-UV textures (`{skin,hair,eye,tshirt,pants,shoes}_albedo.jpg`)
- `clips/` (git-ignored) — Mixamo FBX motion clips used by `npm run motions`
- `ragdoll.yaml` — Mixamo body-part shapes, mass shares, and Jolt joint limits
- `scripts/fbx_to_glb.py` — converts a Mixamo FBX download to an animation-free T-pose `.glb`
- `scripts/meshy_split.py` — splits the raw Meshy export, before decimation or rigging: welds, normalises to 1.72 m, segments into the 6 materials, cuts side seams, unwraps (head 1.5× texel density), bakes the atlas into per-material PNGs, recolours the hair black, and checks every face's colour against the source
- `scripts/mesh_cleanup.py` — error-bounded lossless cleanup of the split mesh: merges near-coincident vertices and removes vertices on flat patches only while surface distance, texture shift and normal change stay within limits (defaults 0.01 mm, 0.05 texel, 0.1°); kept vertices keep their original normals
- `scripts/mesh_reduce.py` — importance-weighted reduction with meshoptimizer (venv): attribute-aware edge collapse that only removes vertices, so kept ones keep their exact UV and normal and seams can't tear; each region (`face`, `hands`, `hair`, `tshirt`, `pants`, `shoes`) gets error budget weight × E, and E is searched for `--ratio`
- `scripts/mesh_compare.py` — measures a processed GLB against its reference per material (Blender, for its BVH): surface distance, texture shift, colour change, normal change
- `scripts/rig_transfer.py` — copies the skeleton and skin weights of a rigged GLB or Mixamo FBX onto a new mesh of the same body (venv, no Blender): weights from the nearest same-facing point on the old surface, 4 largest kept; `--check` poses both and measures the gap
- `scripts/fbx_io.py` — minimal binary-FBX reader (pure Python): meshes, skin clusters, BindPose
- `scripts/glb_to_obj.py` — a GLB as a zip of OBJ + MTL + textures (exact positions/UVs/normals; seam copies welded so the mesh stays connected)
- `scripts/glb_io.py` — the numpy GLB reader/writer the two above share
- `scripts/reuv_split.py` — welds UV-seam splits, segments into 6 materials (`skin`, `hair`, `eye`, `tshirt`, `pants`, `shoes`), unwraps standard continuous UVs, and Cycles-bakes per-material textures
- `scripts/wrap_ragdoll.py` — normalises Mixamo bone names/scale/origin and injects `asset.extras.ragdoll`

## Rebuild Pipeline

New pipeline (in progress): split at the Meshy level first, then decimate, then rig.

```sh
# 0. Split the raw Meshy export into 6 materials with clean UVs (~2.5 min)
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python \
  human/scripts/meshy_split.py -- \
  --in human/harishankar/harishankar_meshy.glb \
  --out human/harishankar/harishankar_split.glb \
  --tex-dir human/harishankar/split
```

```sh
# 1. Lossless cleanup (~35 s). Looser, visually lossless: --max-dist 0.05 --max-texel 0.25 --max-angle 1
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python \
  human/scripts/mesh_cleanup.py -- \
  --in human/harishankar/harishankar_split.glb \
  --out human/harishankar/harishankar_clean.glb
```

```sh
# 2. Reduce to 20% of the triangles where it costs least (~22 s), then check it (~25 s).
#    (The 50% mesh, --ratio 0.5 -> harishankar_reduced.glb, is what Mixamo rigged.)
human/.venv/bin/python human/scripts/mesh_reduce.py human/harishankar/harishankar_clean.glb \
  -o human/harishankar/harishankar_reduced20.glb --ratio 0.2
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python \
  human/scripts/mesh_compare.py -- human/harishankar/harishankar_clean.glb human/harishankar/harishankar_reduced20.glb
```

```sh
# 3. Carry Mixamo's rig over (~1 min; --check adds ~2.5 min), then wrap the ragdoll as before
human/.venv/bin/python human/scripts/rig_transfer.py human/harishankar/harishankar_reduced20.glb \
  --rig human/harishankar/new-rigg.fbx -o human/harishankar/harishankar_rigged.glb --check
human/.venv/bin/python human/scripts/wrap_ragdoll.py human/harishankar/harishankar_rigged.glb -o public/humans/harishankar.glb
npm run motions -- harishankar
```

Only when the body changes: package a mesh as OBJ, rig it once in Mixamo (T-pose, export
"FBX Binary" with skin) and save it as the new rig template (~4 s)

```sh
human/.venv/bin/python human/scripts/glb_to_obj.py human/harishankar/harishankar_reduced.glb \
  -o human/harishankar/harishankar_reduced_obj.zip --name harishankar
```

Previous pipeline (from the decimated Mixamo GLB):

```sh
# 1. Split materials, unwrap standard UVs, and bake per-material textures in Blender
/Applications/Blender.app/Contents/MacOS/Blender --background --python \
  human/scripts/reuv_split.py -- \
  --in human/harishankar/harishankar_mixamo.glb \
  --out /tmp/harishankar_clean.glb \
  --tex-dir human/harishankar/textures

# 2. Normalise scale/origin and inject Jolt ragdoll into public/humans/harishankar.glb
human/.venv/bin/python human/scripts/wrap_ragdoll.py /tmp/harishankar_clean.glb -o public/humans/harishankar.glb

# 3. Retarget Mixamo motion clips onto the wrapped ragdoll
npm run motions -- harishankar
```
