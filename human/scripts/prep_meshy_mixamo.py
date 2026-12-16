"""Cleanly reduce Meshy T-pose .glb polygons in Blender, darken gray hair to rich black
with subtle salt-and-pepper gray at the temples, export a Mixamo-ready OBJ+MTL+texture ZIP,
and render a 3-view verification preview.

Run:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python human/scripts/prep_meshy_mixamo.py -- \
        human/harishankar/pixar_tpose/meshy.glb human/harishankar/pixar_tpose 32000
"""
from __future__ import annotations

import math
import sys
import time
import zipfile
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


def _parse_args() -> tuple[Path, Path, int]:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    if len(argv) < 2:
        raise SystemExit("Usage: blender --background --python prep_meshy_mixamo.py -- <meshy.glb> <out_dir> [target_tris=32000]")
    return Path(argv[0]).resolve(), Path(argv[1]).resolve(), int(argv[2]) if len(argv) > 2 else 32000


def _select_only(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _normalize_mesh(obj: bpy.types.Object, target_height: float = 1.72) -> None:
    _select_only(obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bb = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    min_x, max_x = min(v.x for v in bb), max(v.x for v in bb)
    min_y, max_y = min(v.y for v in bb), max(v.y for v in bb)
    min_z, max_z = min(v.z for v in bb), max(v.z for v in bb)
    s = target_height / max(max_z - min_z, 1e-6)
    cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * s
        v.co.y = (v.co.y - cy) * s
        v.co.z = (v.co.z - min_z) * s
    obj.data.update()


def _darken_hair_texture(obj: bpy.types.Object, img: bpy.types.Image, out_jpg: Path) -> None:
    """Darken gray hair in UV space using 3D vertex positions (so skin/eyes/clothes stay untouched),
    leaving subtle natural salt-and-pepper gray highlights at the temples/sides.
    """
    w, h = img.size[0], img.size[1]
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    rgb = px[..., :3].copy()

    # Build a 512x512 3D-position map from the mesh UVs (Blender UV v=0 is bottom, matching img.pixels row 0!)
    ms = 512
    pos_map = np.zeros((ms, ms, 3), dtype=np.float32)
    has_pos = np.zeros((ms, ms), dtype=bool)

    mesh = obj.data
    uv_layer = mesh.uv_layers.active.data
    verts = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.vertices], dtype=np.float32)

    for poly in mesh.polygons:
        if len(poly.loop_indices) < 3:
            continue
        # Triangulate fan
        l0 = poly.loop_indices[0]
        for k in range(1, len(poly.loop_indices) - 1):
            l1, l2 = poly.loop_indices[k], poly.loop_indices[k + 1]
            u0, v0 = uv_layer[l0].uv.x * (ms - 1), uv_layer[l0].uv.y * (ms - 1)
            u1, v1 = uv_layer[l1].uv.x * (ms - 1), uv_layer[l1].uv.y * (ms - 1)
            u2, v2 = uv_layer[l2].uv.x * (ms - 1), uv_layer[l2].uv.y * (ms - 1)
            p0 = verts[mesh.loops[l0].vertex_index]
            p1 = verts[mesh.loops[l1].vertex_index]
            p2 = verts[mesh.loops[l2].vertex_index]
            # Fast centroid + vertex splat (32k tris covers 512x512 densely)
            us = np.clip(np.array([u0, u1, u2, (u0 + u1 + u2) / 3.0, 0.5 * (u0 + u1), 0.5 * (u1 + u2), 0.5 * (u2 + u0)]), 0, ms - 1).astype(np.int32)
            vs = np.clip(np.array([v0, v1, v2, (v0 + v1 + v2) / 3.0, 0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v2 + v0)]), 0, ms - 1).astype(np.int32)
            ps = np.array([p0, p1, p2, (p0 + p1 + p2) / 3.0, 0.5 * (p0 + p1), 0.5 * (p1 + p2), 0.5 * (p2 + p0)])
            pos_map[vs, us] = ps
            has_pos[vs, us] = True

    # Dilate pos_map to fill any gaps between triangle samples
    for _ in range(8):
        miss = ~has_pos
        if not miss.any():
            break
        acc = np.zeros_like(pos_map)
        cnt = np.zeros((ms, ms), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(np.roll(has_pos, dy, axis=0), dx, axis=1)
            sp = np.roll(np.roll(pos_map, dy, axis=0), dx, axis=1)
            acc += sp * sm[..., None]
            cnt += sm
        fill = miss & (cnt > 0)
        pos_map[fill] = acc[fill] / cnt[fill, None]
        has_pos[fill] = True

    # Upsample 512 -> (h, w) via nearest/repeat (2048 = 4 * 512)
    scale_y, scale_x = h // ms, w // ms
    if scale_y * ms == h and scale_x * ms == w:
        pm = np.repeat(np.repeat(pos_map, scale_y, axis=0), scale_x, axis=1)
    else:
        yi = np.clip((np.arange(h) * ms) // h, 0, ms - 1)
        xi = np.clip((np.arange(w) * ms) // w, 0, ms - 1)
        pm = pos_map[yi[:, None], xi[None, :]]

    # Hair mask in 3D + color space:
    # - In head region (z > 1.38 m), excluding the lower face/eyeballs:
    #   either high on crown/top (z > 1.56), back of head (y > 0.01 & z > 1.38), or sides/temples (|x| > 0.068 & z > 1.44)
    # - Color is achromatic/grayish (low saturation: max-min < 0.13) and not bright white sclera (lum < 0.62)
    px_x, px_y, px_z = pm[..., 0], pm[..., 1], pm[..., 2]
    in_hair_3d = (
        (px_z > 1.555)
        | ((px_y > 0.005) & (px_z > 1.39))
        | ((np.abs(px_x) > 0.068) & (px_y > -0.065) & (px_z > 1.43))
    )
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = cmax - cmin
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    is_gray_hair = in_hair_3d & (sat < 0.13) & (lum < 0.65)

    # Subtle salt-and-pepper gray zone at the temples/sides (|x| > 0.072, -0.05 < y < 0.05, 1.44 < z < 1.56)
    in_temple = (np.abs(px_x) > 0.070) & (px_y > -0.055) & (px_y < 0.055) & (px_z > 1.435) & (px_z < 1.565)
    # Preserve a subtle 30% of the lighter temple streaks as salt-and-pepper gray; darken the rest to deep rich black!
    rng = np.random.default_rng(42)
    fine_noise = rng.uniform(0.0, 1.0, (h // 2, w // 2))
    fine_noise = np.repeat(np.repeat(fine_noise, 2, axis=0), 2, axis=1)
    gray_fleck = in_temple & (lum > 0.20) & (fine_noise > 0.72)

    # Rich natural black (not flat 0.0 so hair clumps keep shading!)
    black_target = np.clip(rgb * 0.24 + np.array([0.015, 0.013, 0.012], dtype=np.float32), 0.012, 0.14)
    temple_gray_target = np.clip(rgb * 0.62 + np.array([0.04, 0.04, 0.04], dtype=np.float32), 0.06, 0.36)

    out_rgb = rgb.copy()
    pure_black_mask = is_gray_hair & (~gray_fleck)
    fleck_mask = is_gray_hair & gray_fleck
    out_rgb[pure_black_mask] = black_target[pure_black_mask]
    out_rgb[fleck_mask] = temple_gray_target[fleck_mask]

    print(f"  Darkened {int(pure_black_mask.sum())} hair px to rich black, kept {int(fleck_mask.sum())} subtle temple gray px")

    px[..., :3] = np.clip(out_rgb, 0.0, 1.0)
    img.pixels[:] = px.ravel()
    img.filepath_raw = str(out_jpg)
    img.file_format = "JPEG"
    img.save()


def _render_preview(obj: bpy.types.Object, out_path: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 540
    scene.render.resolution_y = 640
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92

    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.78, 0.77, 0.75, 1.0)
        bg.inputs[1].default_value = 0.85

    def _add_light(name, loc, rot_deg, energy, size=1.8):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)

    _add_light("Key", (1.6, -2.5, 2.2), (62, 0, 34), 130, 1.8)
    _add_light("Fill", (-1.8, -1.8, 1.5), (70, 0, -45), 60, 2.2)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 55
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    panels = []
    target = mathutils.Vector((0.0, 0.0, 0.90))
    dist = 3.2
    for tag, yaw_deg in (("front", 0.0), ("34", 35.0), ("side", 88.0)):
        a = math.radians(yaw_deg)
        cam.location = (math.sin(a) * dist, -math.cos(a) * dist, 0.96)
        direction = target - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        p = out_path.parent / f"_tmp_{tag}.jpg"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        panels.append(p)

    imgs = [bpy.data.images.load(str(p)) for p in panels]
    w, h = imgs[0].size[0], imgs[0].size[1]
    arrs = [np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4) for im in imgs]
    stitched = np.concatenate(arrs, axis=1)
    out_img = bpy.data.images.new("Preview", width=w * len(imgs), height=h, alpha=False)
    out_img.pixels[:] = stitched.ravel()
    out_img.filepath_raw = str(out_path)
    out_img.file_format = "JPEG"
    out_img.save()
    for p in panels:
        p.unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    src, out_dir, target_tris = _parse_args()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))
    obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    obj.name = "HarishankarTPose"
    _normalize_mesh(obj, target_height=1.72)
    print(f"Imported: {len(obj.data.vertices)} verts, {len(obj.data.polygons)} polys")

    # 1. Clean mesh: keep largest connected shell, merge doubles, fix normals
    _select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    visited: set[int] = set()
    comps: list[list[int]] = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp, stack = [], [v]
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur.index)
            for e in cur.link_edges:
                oth = e.other_vert(cur)
                if oth.index not in visited:
                    visited.add(oth.index)
                    stack.append(oth)
        comps.append(comp)
    if len(comps) > 1:
        keep = set(max(comps, key=len))
        drop = [v for v in bm.verts if v.index not in keep]
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
        print(f"  Removed {len(comps) - 1} floating island(s) ({len(drop)} verts)")
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # 2. Clean Decimate preserving original UVs (615k -> ~32k tris) + Triangulate
    ratio = min(1.0, target_tris / max(len(obj.data.polygons), 1))
    dec = obj.modifiers.new(name="Decimate", type="DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = ratio
    dec.use_symmetry = True
    bpy.ops.object.modifier_apply(modifier=dec.name)

    tri = obj.modifiers.new(name="Triangulate", type="TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier=tri.name)

    _select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.dissolve_degenerate(threshold=1e-5)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.validate(verbose=False)
    bpy.ops.object.shade_smooth()
    print(f"Reduced: {len(obj.data.vertices)} verts, {len(obj.data.polygons)} tris")

    # 3. Darken gray hair on the 2048x2048 texture -> albedo.jpg
    albedo_path = out_dir / "albedo.jpg"
    img = bpy.data.images[0]
    _darken_hair_texture(obj, img, albedo_path)

    # 4. Export clean OBJ + MTL + albedo.jpg zipped for Mixamo!
    obj_path = out_dir / "harishankar_tpose.obj"
    mtl_path = out_dir / "harishankar_tpose.mtl"
    _select_only(obj)
    bpy.ops.wm.obj_export(
        filepath=str(obj_path),
        export_selected_objects=True,
        export_uv=True,
        export_normals=True,
        export_materials=True,
        export_triangulated_mesh=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
    )
    # Write a clean, simple Mixamo-compatible MTL pointing directly to albedo.jpg
    mat_name = obj.data.materials[0].name if obj.data.materials else "mat0"
    mtl_text = (
        f"newmtl {mat_name}\n"
        "Ka 1.000 1.000 1.000\n"
        "Kd 1.000 1.000 1.000\n"
        "Ks 0.000 0.000 0.000\n"
        "d 1.0\n"
        "illum 1\n"
        "map_Kd albedo.jpg\n"
    )
    mtl_path.write_text(mtl_text)

    zip_path = out_dir / "harishankar_tpose_mixamo.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(obj_path, "harishankar_tpose.obj")
        zf.write(mtl_path, "harishankar_tpose.mtl")
        zf.write(albedo_path, "albedo.jpg")

    # 5. Render 3-view studio preview to verify hair color & clean mesh!
    prev_path = out_dir / "meshy_tpose_preview.jpg"
    _render_preview(obj, prev_path)

    print(
        f"Done in {time.time() - t0:.1f}s!\n"
        f"  Mixamo ZIP: {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  OBJ:        {obj_path} ({obj_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Preview:    {prev_path}"
    )


if __name__ == "__main__":
    main()
