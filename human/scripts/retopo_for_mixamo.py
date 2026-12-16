"""Blender headless retopology + texture baking pipeline for Mixamo & WebGL.

Takes a dense Image-to-3D .glb (e.g. 886k triangles with non-manifold geometry) and:
  1. Normalises height to 1.72 m, soles at Z = 0, centered on X/Y, facing -Y (glTF/FBX +Z).
  2. Voxel-remeshes into a 100% watertight solid (removing internal shells & shards).
  3. Runs Quadriflow quad retopology (~14k clean symmetric quads = ~28k triangles).
  4. Shrinkwraps cleanly onto the high-poly sculpt and runs Smart UV Project.
  5. Bakes 2048x2048 Diffuse Color (albedo), Tangent Normal, and Roughness via Cycles.
  6. Exports Mixamo-ready FBX (embedded textures), clean static GLB, and a 3-view preview.

Run:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python human/scripts/retopo_for_mixamo.py -- \
        human/harishankar/pixar_ref/mesh.glb human/harishankar/pixar_ref
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import bpy
import mathutils


def _parse_args() -> tuple[Path, Path, int, int]:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    if len(argv) < 2:
        raise SystemExit("Usage: blender --background --python retopo_for_mixamo.py -- <input.glb> <out_dir> [target_quads=14000] [tex_size=2048]")
    src = Path(argv[0]).resolve()
    out_dir = Path(argv[1]).resolve()
    target_quads = int(argv[2]) if len(argv) > 2 else 14000
    tex_size = int(argv[3]) if len(argv) > 3 else 2048
    return src, out_dir, target_quads, tex_size


def _select_only(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _normalize_mesh(obj: bpy.types.Object, target_height: float = 1.72) -> None:
    _select_only(obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bb = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    min_x = min(v.x for v in bb)
    max_x = max(v.x for v in bb)
    min_y = min(v.y for v in bb)
    max_y = max(v.y for v in bb)
    min_z = min(v.z for v in bb)
    max_z = max(v.z for v in bb)
    h = max_z - min_z
    s = target_height / max(h, 1e-6)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    # Shift soles to Z=0, center X/Y, scale to target height
    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * s
        v.co.y = (v.co.y - cy) * s
        v.co.z = (v.co.z - min_z) * s
    obj.data.update()


def _bake_image(
    high: bpy.types.Object,
    low: bpy.types.Object,
    mat: bpy.types.Material,
    bake_type: str,
    name: str,
    size: int,
    colorspace: str,
    cage_extrusion: float = 0.018,
) -> bpy.types.Image:
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False)
    img.colorspace_settings.name = colorspace
    nt = mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    for n in nt.nodes:
        n.select = False
    tex_node.select = True
    nt.nodes.active = tex_node

    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low

    scene = bpy.context.scene
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage_extrusion
    scene.render.bake.max_ray_distance = 0.05
    scene.render.bake.margin = 16
    if bake_type == "DIFFUSE":
        scene.render.bake.use_pass_direct = False
        scene.render.bake.use_pass_indirect = False
        scene.render.bake.use_pass_color = True
    elif bake_type == "NORMAL":
        scene.render.bake.normal_space = "TANGENT"

    t0 = time.time()
    bpy.ops.object.bake(type=bake_type)
    print(f"  baked {bake_type} ({size}x{size}) in {time.time() - t0:.1f}s")
    nt.nodes.remove(tex_node)
    return img


def _render_preview(low: bpy.types.Object, out_path: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 540
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92

    # Neutral light studio world
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.78, 0.77, 0.75, 1.0)
        bg.inputs[1].default_value = 0.9

    # Key & fill area lights
    def _add_light(name, loc, rot_deg, energy, size=1.5):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)

    _add_light("Key", (1.6, -2.4, 2.2), (62, 0, 34), 180, 1.8)
    _add_light("Fill", (-1.8, -1.8, 1.5), (70, 0, -45), 75, 2.2)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 65
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Render front, 3/4, and side and stitch with PIL (or bpy.data.images)
    panels = []
    target = mathutils.Vector((0.0, 0.0, 0.88))
    dist = 3.1
    for tag, yaw_deg in (("front", 0.0), ("34", 35.0), ("side", 88.0)):
        a = math.radians(yaw_deg)
        cam.location = (math.sin(a) * dist, -math.cos(a) * dist, 0.96)
        direction = target - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        p = out_path.parent / f"_tmp_{tag}.jpg"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        panels.append(p)

    # Stitch horizontally using Blender's image API (no external PIL needed)
    imgs = [bpy.data.images.load(str(p)) for p in panels]
    w, h = imgs[0].size[0], imgs[0].size[1]
    import numpy as np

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
    t_start = time.time()
    src, out_dir, target_quads, tex_size = _parse_args()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[1/6] Importing {src} ...")
    bpy.ops.import_scene.gltf(filepath=str(src))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes found in {src}")
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    high = meshes[0]
    high.name = "HighPoly"
    _normalize_mesh(high, target_height=1.72)
    print(f"  HighPoly: {len(high.data.vertices)} verts, {len(high.data.polygons)} polys")

    # Duplicate for retopology
    print(f"[2/6] Watertight voxel remesh -> Quadriflow ({target_quads} quads) ...")
    _select_only(high)
    bpy.ops.object.duplicate()
    low = bpy.context.active_object
    low.name = "HarishankarPixar"
    low.data.materials.clear()

    # Step 2a: Voxel remesh (5.0 mm) to fuse internal shells/holes into a clean watertight solid
    rem = low.modifiers.new(name="VoxelRemesh", type="REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = 0.0050
    rem.adaptivity = 0.0
    rem.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rem.name)
    print(f"  After VoxelRemesh: {len(low.data.vertices)} verts, {len(low.data.polygons)} polys")

    # Step 2a-clean: Keep only the main connected body shell, remove non-manifold edges & fix normals
    import bmesh

    _select_only(low)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(low.data)
    bm.verts.ensure_lookup_table()
    # Find largest connected component via BFS
    visited: set[int] = set()
    components: list[list[int]] = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur.index)
            for e in cur.link_edges:
                oth = e.other_vert(cur)
                if oth.index not in visited:
                    visited.add(oth.index)
                    stack.append(oth)
        components.append(comp)
    if len(components) > 1:
        keep = set(max(components, key=len))
        drop_verts = [v for v in bm.verts if v.index not in keep]
        bmesh.ops.delete(bm, geom=drop_verts, context="VERTS")
        print(f"  Removed {len(components) - 1} floating island(s) ({len(drop_verts)} verts)")
    bmesh.update_edit_mesh(low.data)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    # Fix any pinched non-manifold vertices so QuadriFlow accepts it cleanly
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_non_manifold()
    bpy.ops.mesh.fill_holes(sides=8)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Step 2b: Quadriflow clean quad retopology
    _select_only(low)
    bpy.ops.object.quadriflow_remesh(
        use_mesh_symmetry=True,
        use_preserve_sharp=False,
        use_preserve_boundary=False,
        preserve_attributes=False,
        smooth_normals=True,
        mode="FACES",
        target_faces=target_quads,
    )
    print(f"  After Quadriflow: {len(low.data.vertices)} verts, {len(low.data.polygons)} polys")

    # Fallback: if QuadriFlow still skipped (rare), clean collapse decimate to target_quads * 2 tris
    if len(low.data.polygons) > target_quads * 2.5:
        ratio = (target_quads * 1.8) / len(low.data.polygons)
        print(f"  QuadriFlow skipped -> applying clean Decimate (ratio={ratio:.4f}) ...")
        dec = low.modifiers.new(name="Decimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        dec.use_symmetry = True
        bpy.ops.object.modifier_apply(modifier=dec.name)
        print(f"  After Decimate: {len(low.data.vertices)} verts, {len(low.data.polygons)} polys")

    # Step 2c: Shrinkwrap tightly back onto HighPoly so silhouette & facial features stay crisp
    sw = low.modifiers.new(name="Shrinkwrap", type="SHRINKWRAP")
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    sw.target = high
    bpy.ops.object.modifier_apply(modifier=sw.name)

    # Validate & clean any degenerate edges/faces so FBX/Mixamo/glTF export with zero warnings
    _select_only(low)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.mesh.dissolve_degenerate(threshold=1e-5)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    low.data.validate(verbose=False)
    bpy.ops.object.shade_smooth()

    # Step 3: Clean Smart UV Project
    print("[3/6] Smart UV Project ...")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Step 4: Cycles Selected-to-Active Texture Baking
    print(f"[4/6] Baking {tex_size}x{tex_size} textures (Albedo, Normal, Roughness) ...")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8

    # Ensure HighPoly has clean principled material (metallic=0 so Diffuse bake isn't darkened by metallic=1)
    for m in high.data.materials:
        if m and m.use_nodes:
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and not bsdf.inputs["Metallic"].is_linked:
                bsdf.inputs["Metallic"].default_value = 0.0

    mat = bpy.data.materials.new(name="HarishankarPixarMat")
    mat.use_nodes = True
    low.data.materials.append(mat)

    albedo_img = _bake_image(high, low, mat, "DIFFUSE", "albedo", tex_size, "sRGB")
    normal_img = _bake_image(high, low, mat, "NORMAL", "normal", tex_size, "Non-Color")
    rough_img = _bake_image(high, low, mat, "ROUGHNESS", "roughness", tex_size, "Non-Color")

    # Save baked textures to disk & wire into Principled BSDF
    albedo_path = out_dir / "retopo_albedo.jpg"
    normal_path = out_dir / "retopo_normal.jpg"
    rough_path = out_dir / "retopo_roughness.png"

    albedo_img.filepath_raw = str(albedo_path)
    albedo_img.file_format = "JPEG"
    albedo_img.save()

    normal_img.filepath_raw = str(normal_path)
    normal_img.file_format = "JPEG"
    normal_img.save()

    rough_img.filepath_raw = str(rough_path)
    rough_img.file_format = "PNG"
    rough_img.save()

    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Metallic"].default_value = 0.0

    n_alb = nt.nodes.new("ShaderNodeTexImage")
    n_alb.image = albedo_img
    nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])

    n_rgh = nt.nodes.new("ShaderNodeTexImage")
    n_rgh.image = rough_img
    nt.links.new(n_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    n_nrm_tex = nt.nodes.new("ShaderNodeTexImage")
    n_nrm_tex.image = normal_img
    n_nrm_map = nt.nodes.new("ShaderNodeNormalMap")
    n_nrm_map.inputs["Strength"].default_value = 0.75
    nt.links.new(n_nrm_tex.outputs["Color"], n_nrm_map.inputs["Color"])
    nt.links.new(n_nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Remove HighPoly before exporting & previewing
    bpy.data.objects.remove(high, do_unlink=True)

    # Step 5: Export Mixamo-ready FBX (embedded textures) + clean static GLB
    print("[5/6] Exporting harishankar_retopo.fbx and harishankar_retopo.glb ...")
    _select_only(low)
    fbx_path = out_dir / "harishankar_retopo.fbx"
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_path),
        use_selection=True,
        apply_scale_options="FBX_SCALE_ALL",
        path_mode="COPY",
        embed_textures=True,
        mesh_smooth_type="FACE",
        use_tspace=True,
    )
    glb_path = out_dir / "harishankar_retopo.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        use_selection=True,
        export_format="GLB",
        export_image_format="JPEG",
        export_jpeg_quality=90,
    )

    # Step 6: Render 3-view studio preview to verify retopo & baked textures visually
    print("[6/6] Rendering 3-view preview ...")
    prev_path = out_dir / "retopo_preview.jpg"
    _render_preview(low, prev_path)

    print(
        f"Done in {time.time() - t_start:.1f}s!\n"
        f"  FBX (upload to Mixamo): {fbx_path} ({fbx_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  GLB (static preview):   {glb_path} ({glb_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Preview image:          {prev_path}"
    )


if __name__ == "__main__":
    main()
