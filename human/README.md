# `human/` — Mixamo Character Pipeline

Packages the Mixamo-rigged character (`harishankar`) into `public/humans/harishankar.glb` with clean standard UVs, separate PBR materials, and a Jolt ragdoll.

## Layout

- `harishankar/` (git-ignored) — source backup for the final GLB:
  - `harishankar_mixamo.glb` & `albedo.jpg` — Mixamo-rigged base GLB and original texture
  - `refs/` — T-pose reference sheets (`tpose_front.png`, `tpose_back.png`, `tpose_left.png`, `sheet_tpose_3view.png`, `meshy_tpose_preview.jpg`)
  - `textures/` — baked clean-UV textures (`{skin,hair,eye,tshirt,pants,shoes}_albedo.jpg`)
- `clips/` (git-ignored) — Mixamo FBX motion clips used by `npm run motions`
- `ragdoll.yaml` — Mixamo body-part shapes, mass shares, and Jolt joint limits
- `scripts/fbx_to_glb.py` — converts a Mixamo FBX download to an animation-free T-pose `.glb`
- `scripts/reuv_split.py` — welds UV-seam splits, segments into 6 materials (`skin`, `hair`, `eye`, `tshirt`, `pants`, `shoes`), unwraps standard continuous UVs, and Cycles-bakes per-material textures
- `scripts/wrap_ragdoll.py` — normalises Mixamo bone names/scale/origin and injects `asset.extras.ragdoll`

## Rebuild Pipeline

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
